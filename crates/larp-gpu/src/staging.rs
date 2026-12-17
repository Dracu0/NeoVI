//! Upload memory for bytes the CPU sends to buffers and textures in the
//! card's memory.
//!
//! Each user cuts aligned pieces from fixed-size arenas, writes the bytes
//! into the returned mapping, and keeps the cut alive until a GPU submission
//! takes it ([`Staging::taken`] for lock-guarded writers; [`PinnedStaging::submitted`]
//! plus lock-free RAII [`Pin`]s for concurrent readers/writers). An arena is
//! reused once nothing waits in it (`waiting == 0`), no [`Pin`] references it,
//! and the highest submission that took a piece from it has finished
//! (`sent_in <= finished`). A piece exceeding the arena threshold, or whose
//! arena allocation fails, gets an upload buffer of its own, which the caller
//! retires after its copy is queued.
//!
//! Callers keep locks only around ring metadata: host D3D12 allocations and
//! redundant/trimmed buffer drops happen with locks released.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of a standard [`Staging`] upload arena.
const ARENA: u64 = 32 << 20;
/// A [`Staging`] upload over this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 16 << 20;
/// Dedicated-VRAM threshold (`6656 MiB` / ~6.5 GiB) below which upload arenas
/// stay in system `UPLOAD` memory (and halve in size on `<= 16 GiB` host RAM).
const SMALL_VRAM_THRESHOLD: u64 = 6656 << 20;
const LOW_SYSTEM_RAM_THRESHOLD: u64 = 16 << 30;
/// Maximum number of idle spare arenas retained per ring after each sweep (#1403).
const MAX_IDLE_ARENAS: usize = 2;
/// Default idle retention window for spare upload arenas (15 s, avoiding
/// churn during brief pauses; `LARP_STAGING_IDLE_MS` overrides).
pub(crate) const IDLE_MS: u64 = 15_000;

fn allow_card_mapped(card_mapped: bool, dedicated_vram: u64) -> bool {
    card_mapped && !(dedicated_vram != 0 && dedicated_vram <= SMALL_VRAM_THRESHOLD)
}

fn effective_arena_sizing(arena_bytes: u64, own_limit: u64, dedicated_vram: u64, total_ram: u64) -> (u64, u64) {
    let small_vram = dedicated_vram != 0 && dedicated_vram <= SMALL_VRAM_THRESHOLD;
    let low_ram = total_ram != 0 && total_ram <= LOW_SYSTEM_RAM_THRESHOLD;
    if small_vram && low_ram {
        let half = (arena_bytes / 2).max(1);
        (half, own_limit.min(half / 2).max(1))
    } else {
        (arena_bytes, own_limit)
    }
}

#[cfg(windows)]
fn total_physical_ram() -> u64 {
    static TOTAL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TOTAL.get_or_init(|| {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain data filled in by `GlobalMemoryStatusEx`.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: sized `MEMORYSTATUSEX` output pointer.
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 { m.ullTotalPhys } else { 0 }
    })
}

#[cfg(not(windows))]
fn total_physical_ram() -> u64 {
    0
}

fn pressure_active() -> bool {
    crate::cardmem::under_pressure() || crate::heaps::low_ram()
}

fn trim_keep(pressure: bool, over_target: bool) -> usize {
    if pressure {
        0
    } else if over_target {
        1
    } else {
        MAX_IDLE_ARENAS
    }
}

fn parse_idle_ms(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map(|ms| ms.clamp(1_000, 600_000))
        .unwrap_or(IDLE_MS)
}

fn idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| parse_idle_ms(std::env::var("LARP_STAGING_IDLE_MS").ok().as_deref()))
}

fn upload_tails_enabled() -> bool {
    static TAILS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TAILS.get_or_init(|| std::env::var_os("LARP_UPLOAD_TAILS").is_some_and(|v| v == "1"))
}

/// Atomic pin counter operations for Release/Acquire synchronization.
trait PinWord {
    fn new(value: usize) -> Self;
    fn acquire(&self);
    fn release(&self);
    fn load_acquire(&self) -> usize;
}

impl PinWord for AtomicUsize {
    fn new(value: usize) -> Self {
        Self::new(value)
    }

    fn acquire(&self) {
        self.fetch_add(1, Ordering::Relaxed);
    }

    fn release(&self) {
        // Release: pairs with the Acquire load in `PinWord::load_acquire`
        // (via `Arena::reusable`), ensuring all CPU writes and reads under
        // this pin happen-before arena reuse or release.
        self.fetch_sub(1, Ordering::Release);
    }

    fn load_acquire(&self) -> usize {
        // Acquire: pairs with the Release fetch_sub in `PinWord::release` /
        // `Pin::drop` so prior writes and reads complete before reuse.
        self.load(Ordering::Acquire)
    }
}

/// Shared pin-count gate guarding one arena against premature reuse or trim.
struct PinGate<W: PinWord>(Arc<W>);

impl<W: PinWord> PinGate<W> {
    fn new() -> Self {
        Self(Arc::new(W::new(0)))
    }

    fn is_pinned(&self) -> bool {
        self.0.load_acquire() != 0
    }
}

impl PinGate<AtomicUsize> {
    fn issue(&self) -> Pin {
        self.0.acquire();
        Pin(Arc::clone(&self.0))
    }
}

/// Lock-free RAII pin keeping an arena alive while CPU writers or readers
/// hold unsubmitted cuts from it.
pub(crate) struct Pin(Arc<AtomicUsize>);

impl Clone for Pin {
    fn clone(&self) -> Self {
        // Relaxed: the cloned `Pin` already keeps the refcount above zero.
        self.0.acquire();
        Self(Arc::clone(&self.0))
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        // Release: pairs with the Acquire load in `Arena::reusable` so all
        // CPU writes and reads under this pin happen-before reuse or drop.
        self.0.release();
    }
}

/// One upload arena in a [`RingCore`].
struct Arena<B, W: PinWord = AtomicUsize> {
    buffer: B,
    data: *mut u8,
    used: u64,
    waiting: u32,
    sent_in: u64,
    idle_since: Option<u64>,
    pins: PinGate<W>,
}

// SAFETY: `Arena::data` points to mapped upload memory owned by `Arena::buffer`
// whose suballocated slices are written only by the cutting thread and kept
// unrecycled by `waiting > 0`, `Pin`, or `sent_in > finished`.
unsafe impl<B: Send, W: PinWord + Send + Sync> Send for Arena<B, W> {}

impl<B, W: PinWord> Arena<B, W> {
    fn new(buffer: B, data: *mut u8) -> Self {
        Self {
            buffer,
            data,
            used: 0,
            waiting: 0,
            sent_in: 0,
            idle_since: None,
            pins: PinGate::new(),
        }
    }

    fn reusable(&self, finished: u64) -> bool {
        // Acquire: pairs with `Pin::drop` Release via `PinGate::is_pinned` so
        // prior writes/reads complete before resetting `used` or releasing.
        self.waiting == 0 && !self.pins.is_pinned() && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64) -> bool {
        if self.reusable(finished) {
            let since = *self.idle_since.get_or_insert(now);
            now.saturating_sub(since) >= idle_ms()
        } else {
            self.idle_since = None;
            false
        }
    }
}

/// Upload memory cut for one transfer from a [`RingCore`].
pub(crate) struct Cut<B> {
    /// Backing upload resource (arena or dedicated own buffer).
    pub(crate) buffer: B,
    /// Byte offset of this cut within `buffer`.
    pub(crate) offset: u64,
    /// Mapped CPU pointer at `offset`.
    pub(crate) data: *mut u8,
    /// Index of the owning arena in [`RingCore`], or `None` for an own buffer.
    pub(crate) arena: Option<usize>,
    /// RAII pin keeping the owning arena alive when `pinned == true`.
    pub(crate) pin: Option<Pin>,
}

/// Convenience alias for D3D12 [`PinnedStaging`] cuts.
pub(crate) type PinnedCut = Cut<ID3D12Resource>;

// SAFETY: `Cut::data` points within the mapped `Cut::buffer` kept alive by
// `Cut::buffer` and protected from reuse/drop by `Cut::pin` or `waiting`.
unsafe impl<B: Send> Send for Cut<B> {}

/// Upload allocation request returned when [`RingCore::cut`] must allocate
/// without holding the user's lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WantKind {
    /// Request exceeds `own_limit`; allocate a dedicated buffer of `u64` bytes.
    Own(u64),
    /// Allocate a fixed-size arena, carrying requested `u64` bytes for
    /// exact-sized fallback if arena allocation fails.
    Arena(u64),
}

/// Newly created upload memory passed into [`RingCore::cut_with`].
enum MadeKind<B> {
    /// Dedicated own buffer, mapped pointer, and byte capacity.
    Own(B, *mut u8, u64),
    /// New fixed-size arena buffer and mapped base pointer.
    Arena(B, *mut u8),
}

/// Win32-free core ring managing reusable upload arenas and dedicated buffers.
struct RingCore<B> {
    arena_bytes: u64,
    own_limit: u64,
    align: u64,
    arenas: Vec<Option<Arena<B>>>,
    current: Option<usize>,
    made_arenas: u64,
    reused_arenas: u64,
    made_own: u64,
}

impl<B: Clone> RingCore<B> {
    const fn new(arena_bytes: u64, own_limit: u64, align: u64) -> Self {
        Self {
            arena_bytes,
            own_limit,
            align: if align == 0 { 1 } else { align },
            arenas: Vec::new(),
            current: None,
            made_arenas: 0,
            reused_arenas: 0,
            made_own: 0,
        }
    }

    fn arena_piece(&self, len: u64) -> Option<u64> {
        if len > self.own_limit {
            return None;
        }
        let piece = len.max(1).checked_next_multiple_of(self.align)?;
        (piece <= self.arena_bytes).then_some(piece)
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| {
            self.arenas[i]
                .as_ref()
                .is_some_and(|a| a.used.checked_add(piece).is_some_and(|end| end <= self.arena_bytes))
        })
    }

    /// Selects the tightest unused tail (when `tails` is set) or rewinds the
    /// first reusable arena in one pass.
    fn next_arena(&mut self, piece: u64, finished: u64, tails: bool) -> Option<usize> {
        let mut free = None;
        let mut best = None;
        for (i, slot) in self.arenas.iter().enumerate() {
            let Some(a) = slot else { continue };
            if a.reusable(finished) {
                free.get_or_insert(i);
                if !tails {
                    break;
                }
            } else if tails
                && a.used.checked_add(piece).is_some_and(|end| end <= self.arena_bytes)
                && best.is_none_or(|(_, used)| a.used >= used)
            {
                best = Some((i, a.used));
            }
        }
        if let Some((i, _)) = best {
            return Some(i);
        }
        let i = free?;
        let arena = self.arenas[i].as_mut().expect("reusable slot exists");
        arena.used = 0;
        arena.idle_since = None;
        self.reused_arenas += 1;
        Some(i)
    }

    fn cut(
        &mut self,
        len: u64,
        finished: impl FnOnce() -> u64,
        tails: bool,
        pinned: bool,
    ) -> Result<Cut<B>, WantKind> {
        let Some(piece) = self.arena_piece(len) else {
            return Err(WantKind::Own(len));
        };
        if !self.has_room(piece) {
            let Some(i) = self.next_arena(piece, finished(), tails) else {
                return Err(WantKind::Arena(len));
            };
            self.current = Some(i);
        }
        Ok(self.cut_current(piece, pinned))
    }

    fn cut_with(
        &mut self,
        len: u64,
        made: MadeKind<B>,
        finished: impl FnOnce() -> u64,
        keep_spare: bool,
        tails: bool,
        pinned: bool,
    ) -> Result<(Cut<B>, Option<MadeKind<B>>), MadeKind<B>> {
        match made {
            MadeKind::Own(buffer, data, capacity) => {
                if capacity < len {
                    return Err(MadeKind::Own(buffer, data, capacity));
                }
                if !keep_spare
                    && len <= self.own_limit
                    && let Ok(cut) = self.cut(len, finished, tails, pinned)
                {
                    return Ok((cut, Some(MadeKind::Own(buffer, data, capacity))));
                }
                self.made_own += 1;
                Ok((Cut { buffer, offset: 0, data, arena: None, pin: None }, None))
            }
            MadeKind::Arena(buffer, data) => {
                let Some(piece) = self.arena_piece(len) else {
                    return Err(MadeKind::Arena(buffer, data));
                };
                if !keep_spare
                    && let Ok(cut) = self.cut(len, finished, tails, pinned)
                {
                    return Ok((cut, Some(MadeKind::Arena(buffer, data))));
                }
                let slot = Arena::new(buffer, data);
                let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
                if i == self.arenas.len() {
                    self.arenas.push(Some(slot));
                } else {
                    self.arenas[i] = Some(slot);
                }
                self.made_arenas += 1;
                if !self.has_room(piece) {
                    self.current = Some(i);
                }
                Ok((self.cut_current(piece, pinned), None))
            }
        }
    }

    fn cut_current(&mut self, piece: u64, pinned: bool) -> Cut<B> {
        let i = self.current.expect("current arena selected");
        let a = self.arenas[i].as_mut().expect("current slot present");
        let at = a.used;
        debug_assert!(at + piece <= self.arena_bytes);
        a.used += piece;
        a.idle_since = None;
        let pin = if pinned {
            Some(a.pins.issue())
        } else {
            a.waiting += 1;
            None
        };
        // SAFETY: `[at, at + piece)` lies within `a.buffer`'s mapped `arena_bytes`.
        let data = unsafe { a.data.add(at as usize) };
        Cut { buffer: a.buffer.clone(), offset: at, data, arena: Some(i), pin }
    }

    fn shared(&mut self, arena: Option<usize>) {
        if let Some(i) = arena
            && let Some(Some(a)) = self.arenas.get_mut(i)
        {
            a.waiting += 1;
        }
    }

    fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena
            && let Some(Some(a)) = self.arenas.get_mut(i)
        {
            a.waiting = a.waiting.saturating_sub(1);
            a.sent_in = a.sent_in.max(number);
            a.idle_since = None;
        }
    }

    fn submitted(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena
            && let Some(Some(a)) = self.arenas.get_mut(i)
        {
            a.sent_in = a.sent_in.max(number);
            a.idle_since = None;
        }
    }

    fn trim(&mut self, finished: u64, now: u64) -> Vec<B> {
        let over_target = crate::cardmem::figures().is_some_and(|f| f.used >= f.target());
        let keep = trim_keep(pressure_active(), over_target);
        self.trim_with(finished, now, keep)
    }

    fn trim_with(&mut self, finished: u64, now: u64, keep: usize) -> Vec<B> {
        let mut idle = 0usize;
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            let Some(arena) = slot.as_mut() else { continue };
            if arena.reusable(finished) {
                let is_current = Some(i) == self.current;
                if arena.expired(finished, now) || keep == 0 || (!is_current && idle >= keep) {
                    if is_current {
                        self.current = None;
                    }
                    released.push(slot.take().expect("slot checked Some").buffer);
                } else if !is_current {
                    idle += 1;
                }
            } else {
                arena.idle_since = None;
            }
        }
        while self.arenas.last().is_some_and(Option::is_none) {
            self.arenas.pop();
        }
        if self.arenas.is_empty() && self.arenas.capacity() > MAX_IDLE_ARENAS {
            self.arenas.shrink_to_fit();
        }
        released
    }

    fn apply_sizing(&mut self, arena_bytes: u64, own_limit: u64) {
        debug_assert!(self.arenas.is_empty());
        self.arena_bytes = arena_bytes;
        self.own_limit = own_limit;
    }

    fn stats(&self) -> (u64, u64, u64) {
        (self.made_arenas, self.reused_arenas, self.made_own)
    }
}

/// Lock-free cumulative upload ring counters (`made_arenas`, `reused_arenas`,
/// `made_own`), updated only on arena transitions or dedicated own cuts.
pub(crate) struct UploadStats([AtomicU64; 3]);

impl UploadStats {
    pub(crate) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 3])
    }

    fn add_delta(&self, before: (u64, u64, u64), after: (u64, u64, u64)) {
        if after.0 > before.0 {
            self.0[0].fetch_add(after.0 - before.0, Relaxed);
        }
        if after.1 > before.1 {
            self.0[1].fetch_add(after.1 - before.1, Relaxed);
        }
        if after.2 > before.2 {
            self.0[2].fetch_add(after.2 - before.2, Relaxed);
        }
    }

    /// Returns `(made_arenas, reused_arenas, made_own)`.
    pub(crate) fn snapshot(&self) -> (u64, u64, u64) {
        (self.0[0].load(Relaxed), self.0[1].load(Relaxed), self.0[2].load(Relaxed))
    }
}

/// Throttled periodic report helper reading [`UploadStats`] without locking.
pub(crate) struct UploadReport {
    stats: &'static UploadStats,
    last: [AtomicU64; 3],
    next_ms: AtomicU64,
}

impl UploadReport {
    pub(crate) const fn new(stats: &'static UploadStats) -> Self {
        Self {
            stats,
            last: [const { AtomicU64::new(0) }; 3],
            next_ms: AtomicU64::new(0),
        }
    }

    /// Formats a periodic upload-arena report line at most once per `every_ms`
    /// when any counter moved since the previous report.
    pub(crate) fn take_line(&self, subject: &str, now_ms: u64, every_ms: u64) -> Option<String> {
        let snap = self.stats.snapshot();
        if snap == (0, 0, 0) {
            return None;
        }
        let next = self.next_ms.load(Relaxed);
        if now_ms < next
            || self
                .next_ms
                .compare_exchange(next, now_ms.saturating_add(every_ms), Relaxed, Relaxed)
                .is_err()
        {
            return None;
        }
        let delta = (
            snap.0.saturating_sub(self.last[0].swap(snap.0, Relaxed)),
            snap.1.saturating_sub(self.last[1].swap(snap.1, Relaxed)),
            snap.2.saturating_sub(self.last[2].swap(snap.2, Relaxed)),
        );
        (delta != (0, 0, 0)).then(|| format_upload_line(subject, delta, snap))
    }
}

fn format_upload_line(subject: &str, delta: (u64, u64, u64), total: (u64, u64, u64)) -> String {
    format!(
        "{subject}: upload arenas since the last line: {} arenas made ({} total), {} reused ({} total), \
         {} dedicated own ({} total)",
        delta.0, total.0, delta.1, total.1, delta.2, total.2
    )
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

impl From<Cut<ID3D12Resource>> for Piece {
    fn from(cut: Cut<ID3D12Resource>) -> Self {
        Self { buffer: cut.buffer, offset: cut.offset, data: cut.data, arena: cut.arena }
    }
}

/// A lock-guarded user's arenas (`shadow`, `heapfeed`).
pub(crate) struct Staging {
    core: RingCore<ID3D12Resource>,
    sized: bool,
    name: &'static str,
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of `Staging`
// behind its user lock; D3D12 objects are free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { core: RingCore::new(ARENA, ARENA_PIECE_MOST, 16), sized: false, name, made }
    }

    fn ensure_sizing(&mut self) {
        if self.sized || !self.core.arenas.is_empty() {
            return;
        }
        let Some(h) = host() else { return };
        let (arena_bytes, own_limit) =
            effective_arena_sizing(self.core.arena_bytes, self.core.own_limit, h.adapter_memory(), total_physical_ram());
        self.core.apply_sizing(arena_bytes, own_limit);
        self.sized = true;
    }

    /// Cuts `len` bytes from an arena, or requests an allocation ([`Want`])
    /// to be made with the user's lock released and installed via
    /// [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        self.ensure_sizing();
        let arena_bytes = self.core.arena_bytes;
        self.core
            .cut(len, crate::host::finished, upload_tails_enabled(), false)
            .map(Piece::from)
            .map_err(|kind| Want { kind, arena_bytes, name: self.name, made: self.made })
    }

    /// Cuts `len` bytes from `made` allocated outside the user's lock,
    /// returning any redundant arena as `Some(Made)` for unlocked drop.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<(Piece, Option<Made>), Made> {
        self.ensure_sizing();
        self.core
            .cut_with(len, made.0, crate::host::finished, false, upload_tails_enabled(), false)
            .map(|(cut, spare)| (Piece::from(cut), spare.map(Made)))
            .map_err(Made)
    }

    /// [`Staging::cut_with`] of `made` when `Some` and large enough, else
    /// [`Staging::cut`]. Unused `made` remains in `*made` for unlocked drop.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok((piece, spare))) => {
                *made = spare;
                Ok(piece)
            }
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    /// Counts an additional queued send sharing a cut from `arena`
    /// (e.g. multiple changed-page runs sliced out of one staging piece).
    pub(crate) fn shared(&mut self, arena: Option<usize>) {
        self.core.shared(arena);
    }

    /// Records that a cut from `arena` was queued in submission `number`.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        self.core.taken(arena, number);
    }

    /// Releases spare arenas beyond [`MAX_IDLE_ARENAS`] or reusable arenas
    /// (including `current`) idle past [`IDLE_MS`] (or immediately when card
    /// or RAM pressure is active) for unlocked drop.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let released = self.core.trim(finished, now);
        if !released.is_empty() {
            tracing::debug!(arenas = released.len(), name = self.name, "staging: trimmed idle upload arenas");
        }
        released
    }
}

/// Upload memory a [`Staging::cut`] wants made.
pub(crate) struct Want {
    kind: WantKind,
    arena_bytes: u64,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    #[cfg(test)]
    fn bytes(&self) -> u64 {
        match self.kind {
            WantKind::Own(len) => len,
            WantKind::Arena(_) => self.arena_bytes,
        }
    }

    #[cfg(test)]
    fn is_own(&self) -> bool {
        matches!(self.kind, WantKind::Own(_))
    }

    /// A close must capture the bytes now, before the caller reuses them.
    /// If a whole arena fails, falls back to an exact-sized dedicated buffer
    /// outside the lock.
    pub(crate) fn make_for_close(self) -> Option<Made> {
        #[cfg(all(test, windows))]
        if let WantKind::Arena(len) = self.kind
            && crate::shadow::first_upload_tests::refuse_close_arena()
        {
            return make_d3d12_upload(WantKind::Own(len), self.arena_bytes, true, self.name, self.made).map(Made);
        }
        self.make()
    }

    /// Makes it on the host with no lock held.
    pub(crate) fn make(self) -> Option<Made> {
        make_d3d12_upload(self.kind, self.arena_bytes, true, self.name, self.made).map(Made)
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made(MadeKind<ID3D12Resource>);

/// Fence- and pin-tracked upload arena ring (`pieces`, `texevents`) whose cuts
/// outlive the ring lock until submitted or dropped.
pub(crate) struct PinnedStaging {
    core: RingCore<ID3D12Resource>,
    sized: bool,
    card_mapped: bool,
    name: &'static str,
    made: fn(bool, u64),
    stats: Option<&'static UploadStats>,
}

// SAFETY: D3D12 resources are free-threaded; cuts keep arenas alive via `Pin`
// and only the cutting thread writes a cut's suballocated range.
unsafe impl Send for PinnedStaging {}

impl PinnedStaging {
    /// Creates an empty pinned upload ring with configurable arena size,
    /// own-buffer threshold, alignment, placement mode, and optional stats sink.
    pub(crate) const fn new(
        arena_bytes: u64,
        own_limit: u64,
        align: u64,
        card_mapped: bool,
        name: &'static str,
        made: fn(bool, u64),
        stats: Option<&'static UploadStats>,
    ) -> Self {
        Self {
            core: RingCore::new(arena_bytes, own_limit, align),
            sized: false,
            card_mapped,
            name,
            made,
            stats,
        }
    }

    fn ensure_sizing(&mut self) {
        if self.sized || !self.core.arenas.is_empty() {
            return;
        }
        let Some(h) = host() else { return };
        let (arena_bytes, own_limit) =
            effective_arena_sizing(self.core.arena_bytes, self.core.own_limit, h.adapter_memory(), total_physical_ram());
        self.core.apply_sizing(arena_bytes, own_limit);
        self.sized = true;
    }

    /// Cuts `len` bytes from the current or a reusable arena, returning a
    /// pinned [`PinnedCut`] or an allocation request [`PinnedWant`].
    pub(crate) fn cut(&mut self, len: u64, finished: u64) -> Result<PinnedCut, PinnedWant> {
        self.ensure_sizing();
        let before = self.core.stats();
        let res = self.core.cut(len, || finished, false, true);
        if let Some(stats) = self.stats {
            stats.add_delta(before, self.core.stats());
        }
        res.map_err(|kind| PinnedWant {
            kind,
            arena_bytes: self.core.arena_bytes,
            card_mapped: self.card_mapped,
            name: self.name,
            made: self.made,
        })
    }

    /// Completes a cut using `made` allocated outside the ring lock, returning
    /// any redundant buffer as `Some(PinnedMade)` for unlocked drop.
    pub(crate) fn cut_with(
        &mut self,
        len: u64,
        made: PinnedMade,
        finished: u64,
    ) -> Result<(PinnedCut, Option<PinnedMade>), PinnedMade> {
        self.ensure_sizing();
        let before = self.core.stats();
        let res = self.core.cut_with(len, made.0, || finished, false, false, true);
        if let Some(stats) = self.stats {
            stats.add_delta(before, self.core.stats());
        }
        res.map(|(cut, spare)| (cut, spare.map(PinnedMade)))
            .map_err(PinnedMade)
    }

    /// Marks `arena` as referenced by GPU submission `number`.
    /// Must be called under the ring lock before dropping the cut's [`Pin`].
    pub(crate) fn submitted(&mut self, arena: Option<usize>, number: u64) {
        self.core.submitted(arena, number);
    }

    /// Releases unpinned, GPU-finished arenas beyond [`MAX_IDLE_ARENAS`] or
    /// reusable arenas (including `current`) past [`IDLE_MS`] (or immediately
    /// when card or RAM pressure is active) for unlocked drop.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        self.core.trim(finished, now)
    }

    /// Returns `(made_arenas, reused_arenas, made_own)`.
    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        self.core.stats()
    }
}

/// Upload memory a [`PinnedStaging::cut`] wants made unlocked.
pub(crate) struct PinnedWant {
    kind: WantKind,
    arena_bytes: u64,
    card_mapped: bool,
    name: &'static str,
    made: fn(bool, u64),
}

impl PinnedWant {
    /// Allocates the requested upload memory without holding any ring lock.
    pub(crate) fn make(self) -> Option<PinnedMade> {
        make_d3d12_upload(self.kind, self.arena_bytes, self.card_mapped, self.name, self.made).map(PinnedMade)
    }
}

/// Newly created upload memory passed into [`PinnedStaging::cut_with`].
pub(crate) struct PinnedMade(MadeKind<ID3D12Resource>);

/// Where a card-mapped-capable upload allocation was placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Placement {
    CardMapped = 0,
    UploadFallback = 1,
    UploadOverBudget = 2,
}

#[repr(align(64))]
struct PaddedCounter(AtomicU64);

static PLACEMENTS: [PaddedCounter; 3] = [const { PaddedCounter(AtomicU64::new(0)) }; 3];
static PLACEMENT_LOGGED: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

fn record_placement(counts: &[PaddedCounter; 3], placement: Placement) {
    counts[placement as usize].0.fetch_add(1, Relaxed);
}

fn should_log_once(flags: &[AtomicBool; 3], placement: Placement) -> bool {
    let flag = &flags[placement as usize];
    !flag.load(Relaxed) && !flag.swap(true, Relaxed)
}

fn log_placement_once(placement: Placement, bytes: u64) {
    if !should_log_once(&PLACEMENT_LOGGED, placement) {
        return;
    }
    match placement {
        Placement::CardMapped => {
            tracing::info!(bytes, "staging: upload arenas placed in card-mapped memory (said once)");
        }
        Placement::UploadFallback => {
            tracing::info!(
                bytes,
                "staging: card-mapped upload allocation unavailable; fell back to host UPLOAD memory (said once)"
            );
        }
        Placement::UploadOverBudget => {
            tracing::info!(
                bytes,
                "staging: local card memory near budget; routing upload allocation to host UPLOAD memory (said once)"
            );
        }
    }
}

fn drain_placements(counts: &[PaddedCounter; 3]) -> [u64; 3] {
    [
        counts[Placement::CardMapped as usize].0.swap(0, Relaxed),
        counts[Placement::UploadFallback as usize].0.swap(0, Relaxed),
        counts[Placement::UploadOverBudget as usize].0.swap(0, Relaxed),
    ]
}

/// Drains per-placement staging allocation counters since the last report:
/// `[card_mapped, upload_fallback, upload_over_budget]`.
pub(crate) fn take_placement_counts() -> [u64; 3] {
    drain_placements(&PLACEMENTS)
}

/// Allocates CPU-written (write-combined), GPU-read staging memory across
/// native Windows and Wine/Proton.
///
/// While local card memory stays within the placeable budget (`reserve_budget`
/// returns `Some(token)`), prefers a card-mapped buffer
/// (`D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR or NVAPI CVV). If card-mapped
/// allocation fails, refunds the reservation via `release_budget` before
/// falling back to a standard `UPLOAD` buffer.
fn allocate_staging<T, R>(
    reserve_budget: impl FnOnce() -> Option<R>,
    release_budget: impl FnOnce(R),
    try_card: impl FnOnce() -> Option<T>,
    try_upload: impl FnOnce() -> Option<T>,
) -> Option<(T, Placement)> {
    if let Some(reservation) = reserve_budget() {
        if let Some(buf) = try_card() {
            Some((buf, Placement::CardMapped))
        } else {
            release_budget(reservation);
            try_upload().map(|buf| (buf, Placement::UploadFallback))
        }
    } else {
        try_upload().map(|buf| (buf, Placement::UploadOverBudget))
    }
}

/// Pure allocation strategy: allocates a dedicated `Own` buffer when
/// `want_own` is true, or attempts an `arena_bytes` arena and falls back to an
/// exact-sized `len.max(1)` `Own` buffer if arena allocation fails.
fn make_upload_with<B>(
    want_own: bool,
    len: u64,
    arena_bytes: u64,
    alloc_arena: impl FnOnce(u64) -> Option<(B, *mut u8)>,
    alloc_own: impl FnOnce(u64) -> Option<(B, *mut u8)>,
) -> Option<MadeKind<B>> {
    let own_bytes = len.max(1);
    if want_own {
        let (buffer, data) = alloc_own(own_bytes)?;
        return Some(MadeKind::Own(buffer, data, own_bytes));
    }
    if let Some((buffer, data)) = alloc_arena(arena_bytes) {
        return Some(MadeKind::Arena(buffer, data));
    }
    let (buffer, data) = alloc_own(own_bytes)?;
    Some(MadeKind::Own(buffer, data, own_bytes))
}

/// Shared D3D12 allocation helper used by both [`Staging`] and [`PinnedStaging`].
fn make_d3d12_upload(
    want: WantKind,
    arena_bytes: u64,
    card_mapped: bool,
    name: &'static str,
    made: fn(bool, u64),
) -> Option<MadeKind<ID3D12Resource>> {
    let host = host()?;
    let use_card_mapped = allow_card_mapped(card_mapped, host.adapter_memory());
    if card_mapped && !use_card_mapped {
        static SAID_SMALL_VRAM: std::sync::Once = std::sync::Once::new();
        SAID_SMALL_VRAM.call_once(|| {
            tracing::info!(
                "staging: <= 6.5 GiB adapter; placing upload arenas in system UPLOAD heap instead of card-mapped VRAM (said once)"
            );
        });
    }
    let alloc = |bytes: u64| -> Option<(ID3D12Resource, *mut u8)> {
        if use_card_mapped {
            let ((buffer, data), placement) = allocate_staging(
                || crate::cardmem::reserve_place(bytes),
                crate::cardmem::release_place,
                || host.card_mapped_buffer(crate::hostmem::Pool::Upload, bytes),
                || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
            )?;
            record_placement(&PLACEMENTS, placement);
            log_placement_once(placement, bytes);
            Some((buffer, data))
        } else {
            // `texevents` / `mips::level_image` (`Got::Upload`) reads
            // `*const u8` from the CPU via `tight`; keeping `card_mapped = false`
            // avoids write-combined `GPU_UPLOAD` VRAM CPU reads stalling over PCIe.
            host.upload_buffer(crate::hostmem::Pool::Upload, bytes)
        }
    };
    let (want_own, len) = match want {
        WantKind::Own(len) => (true, len),
        WantKind::Arena(len) => (false, len),
    };
    let out = make_upload_with(want_own, len, arena_bytes, alloc, alloc)?;
    match &out {
        MadeKind::Arena(buffer, _) => {
            crate::host::name(buffer, || name.into());
            made(true, arena_bytes);
        }
        MadeKind::Own(_, _, bytes) => {
            made(false, *bytes);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ARENA: u64 = 1024;
    const TEST_OWN: u64 = 256;

    fn make_ring(align: u64) -> RingCore<u64> {
        RingCore::new(TEST_ARENA, TEST_OWN, align)
    }

    fn arena(id: u64, backing: &mut [u8]) -> MadeKind<u64> {
        MadeKind::Arena(id, backing.as_mut_ptr())
    }

    fn test_arena(id: usize, left: u64, waiting: u32, sent_in: u64) -> Option<Arena<usize>> {
        let mut a = Arena::new(id, std::ptr::null_mut());
        a.used = ARENA - left;
        a.waiting = waiting;
        a.sent_in = sent_in;
        Some(a)
    }

    #[test]
    fn tightest_busy_tail_preserves_the_prefix_and_spares_the_free_arena() {
        let mut core = RingCore {
            arena_bytes: ARENA,
            own_limit: ARENA_PIECE_MOST,
            align: 16,
            arenas: vec![
                test_arena(0, 0, 0, 8),
                None,
                test_arena(2, 128, 1, 7),
                test_arena(3, 48, 0, 10),
            ],
            current: Some(0),
            made_arenas: 0,
            reused_arenas: 0,
            made_own: 0,
        };
        let i = core.next_arena(32, 8, true).unwrap();
        assert_eq!(i, 3);
        core.current = Some(i);
        let c0 = core.cut_current(32, false);
        let c1 = core.cut_current(16, false);
        assert_eq!(c0.offset, ARENA - 48);
        assert_eq!(c1.offset, ARENA - 16);
        let tail = core.arenas[i].as_ref().unwrap();
        assert_eq!(tail.used, ARENA);
        assert_eq!(tail.waiting, 2);
        assert_eq!(tail.sent_in, 10);
        assert_eq!(core.arenas[0].as_ref().unwrap().used, ARENA);
        assert_eq!(core.next_arena(128, 8, true), Some(2));
        assert_eq!(core.next_arena(128, 8, false), Some(0));
        assert_eq!(core.arenas[0].as_ref().unwrap().used, 0);
    }

    #[test]
    fn tail_miss_only_rewinds_the_first_free_slot_and_ties_keep_the_last_fit() {
        let mut core = RingCore {
            arena_bytes: ARENA,
            own_limit: ARENA_PIECE_MOST,
            align: 16,
            arenas: vec![
                None,
                test_arena(1, 8, 0, 2),
                test_arena(2, 32, 0, 4),
                test_arena(3, 64, 0, 1),
                test_arena(4, 32, 1, 0),
            ],
            current: None,
            made_arenas: 0,
            reused_arenas: 0,
            made_own: 0,
        };
        assert_eq!(core.next_arena(32, 2, true), Some(4));
        assert_eq!(core.arenas[1].as_ref().unwrap().used, ARENA - 8);
        assert_eq!(core.next_arena(48, 2, true), Some(1));
        assert_eq!(core.arenas[1].as_ref().unwrap().used, 0);
        for (i, left) in [(2, 32), (3, 64), (4, 32)] {
            assert_eq!(core.arenas[i].as_ref().unwrap().used, ARENA - left);
        }
    }

    #[test]
    fn tail_waits_for_all_cuts_and_the_highest_fence_before_rewind_or_trim() {
        let mut core = RingCore {
            arena_bytes: ARENA,
            own_limit: ARENA_PIECE_MOST,
            align: 16,
            arenas: vec![test_arena(0, 32, 1, 12)],
            current: None,
            made_arenas: 0,
            reused_arenas: 0,
            made_own: 0,
        };
        assert_eq!(core.next_arena(32, 12, true), Some(0));
        core.current = Some(0);
        let c = core.cut_current(32, false);
        assert_eq!(c.offset, ARENA - 32);
        core.current = None;
        core.taken(Some(0), 16);
        assert_eq!(core.next_arena(16, 12, true), None);
        assert!(core.trim(12, 0).is_empty());
        core.taken(Some(0), 14);
        assert_eq!(core.next_arena(16, 15, true), None);
        let limit = idle_ms();
        assert!(core.trim(15, limit).is_empty());
        assert_eq!(core.arenas[0].as_ref().unwrap().used, ARENA);
        assert_eq!(core.next_arena(16, 16, true), Some(0));
        core.current = Some(0);
        let c2 = core.cut_current(16, false);
        assert_eq!(c2.offset, 0);
        core.current = None;
        core.taken(Some(0), 17);
        assert!(core.trim(17, limit).is_empty());
        assert_eq!(core.trim(17, 2 * limit), [0]);
    }

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut slot = Arena::<u64>::new(1, std::ptr::null_mut());
        slot.waiting = 1;
        slot.sent_in = 12;
        assert!(!slot.expired(12, 0));
        slot.waiting = 0;
        assert!(!slot.expired(11, 0));
        assert!(!slot.expired(12, 100));
        let limit = idle_ms();
        assert!(!slot.expired(12, 100 + limit - 1));
        assert!(slot.expired(12, 100 + limit));
    }

    #[test]
    fn parse_idle_ms_clamps_and_defaults() {
        assert_eq!(parse_idle_ms(None), IDLE_MS);
        assert_eq!(parse_idle_ms(Some("")), IDLE_MS);
        assert_eq!(parse_idle_ms(Some("bogus")), IDLE_MS);
        assert_eq!(parse_idle_ms(Some("0")), 1_000);
        assert_eq!(parse_idle_ms(Some("500")), 1_000);
        assert_eq!(parse_idle_ms(Some("5000")), 5_000);
        assert_eq!(parse_idle_ms(Some(" 60000 ")), 60_000);
        assert_eq!(parse_idle_ms(Some("9999999")), 600_000);
    }

    #[test]
    fn trim_evicts_excess_idle_arenas_and_pops_trailing_none() {
        let limit = idle_ms();
        let make_arena = |id: usize, waiting: u32, sent_in: u64, idle_since: Option<u64>| {
            let mut a = Arena::new(id, std::ptr::null_mut());
            a.used = ARENA;
            a.waiting = waiting;
            a.sent_in = sent_in;
            a.idle_since = idle_since;
            Some(a)
        };
        let mut core = RingCore {
            arena_bytes: ARENA,
            own_limit: ARENA_PIECE_MOST,
            align: 16,
            arenas: vec![
                None,
                make_arena(1, 1, 5, Some(0)),
                make_arena(2, 0, 11, Some(0)),
                make_arena(3, 0, 5, Some(0)),
                make_arena(4, 0, 5, Some(0)),
                make_arena(5, 0, 5, Some(limit)),
                make_arena(6, 0, 5, Some(limit)),
                make_arena(7, 0, 5, Some(limit)),
                make_arena(8, 0, 5, Some(limit)),
                make_arena(9, 0, 5, Some(limit)),
                make_arena(10, 0, 5, Some(limit)),
                None,
            ],
            current: Some(3),
            made_arenas: 0,
            reused_arenas: 0,
            made_own: 0,
        };
        let released = core.trim_with(10, limit + 1, MAX_IDLE_ARENAS);
        assert_eq!(released, vec![3, 4, 7, 8, 9, 10]);
        assert_eq!(core.current, None);
        assert_eq!(core.arenas.len(), 7);
        assert!(core.arenas[0].is_none());
        assert!(core.arenas[3].is_none());
        assert!(core.arenas[4].is_none());
    }

    #[test]
    fn allocate_staging_prefers_card_mapped_within_budget_and_falls_back_to_upload() {
        let mut fallback_called = false;
        let mut released = None;
        let got = allocate_staging(
            || Some(42u32),
            |token| released = Some(token),
            || Some("card_mapped"),
            || {
                fallback_called = true;
                Some("upload")
            },
        );
        assert_eq!(got, Some(("card_mapped", Placement::CardMapped)));
        assert!(!fallback_called);
        assert_eq!(released, None);

        let mut released = None;
        let got = allocate_staging(|| Some(7u32), |token| released = Some(token), || None, || Some("upload"));
        assert_eq!(got, Some(("upload", Placement::UploadFallback)));
        assert_eq!(released, Some(7));

        let mut released = None;
        let got: Option<(&str, Placement)> =
            allocate_staging(|| Some(9u32), |token| released = Some(token), || None, || None);
        assert_eq!(got, None);
        assert_eq!(released, Some(9));

        let mut card_called = false;
        let mut released_over = false;
        let got = allocate_staging(
            || None::<u32>,
            |_| released_over = true,
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some(("upload", Placement::UploadOverBudget)));
        assert!(!card_called);
        assert!(!released_over);
    }

    #[test]
    fn staging_cut_requests_32mib_arenas_and_16mib_piece_threshold() {
        assert_eq!(ARENA, 32 << 20);
        assert_eq!(ARENA_PIECE_MOST, 16 << 20);
        let dedicated = host().map_or(0, |h| h.adapter_memory());
        let (expected_arena, expected_piece) =
            effective_arena_sizing(ARENA, ARENA_PIECE_MOST, dedicated, total_physical_ram());
        let mut staging = Staging::new("test upload", |_, _| {});

        let Err(arena_edge) = staging.cut(expected_piece) else {
            panic!("empty staging must request an arena at expected_piece");
        };
        assert!(!arena_edge.is_own());
        assert_eq!(arena_edge.bytes(), expected_arena);

        let Err(own_edge) = staging.cut(expected_piece + 1) else {
            panic!("staging must request its own buffer above expected_piece");
        };
        assert!(own_edge.is_own());
        assert_eq!(own_edge.bytes(), expected_piece + 1);

        // <= 6656 MiB adapters route upload arenas to system UPLOAD heap and halve on <= 16 GiB RAM.
        assert!(!allow_card_mapped(true, 6 << 30));
        assert!(!allow_card_mapped(true, SMALL_VRAM_THRESHOLD));
        assert!(allow_card_mapped(true, SMALL_VRAM_THRESHOLD + 1));
        assert!(allow_card_mapped(true, 8 << 30));
        assert!(allow_card_mapped(true, 0));
        assert!(!allow_card_mapped(false, 8 << 30));

        assert_eq!(effective_arena_sizing(ARENA, ARENA_PIECE_MOST, 6 << 30, 16 << 30), (16 << 20, 8 << 20));
        assert_eq!(effective_arena_sizing(ARENA, ARENA_PIECE_MOST, 6 << 30, 32 << 30), (ARENA, ARENA_PIECE_MOST));
        assert_eq!(effective_arena_sizing(ARENA, ARENA_PIECE_MOST, 8 << 30, 16 << 30), (ARENA, ARENA_PIECE_MOST));
        assert_eq!(effective_arena_sizing(ARENA, 8 << 20, 6 << 30, 16 << 30), (16 << 20, 8 << 20));
    }

    #[test]
    fn record_placement_counts_and_drains_each_variant() {
        assert!(std::mem::align_of::<PaddedCounter>() >= 64);
        assert!(std::mem::size_of::<PaddedCounter>() >= 64);
        let counts: [PaddedCounter; 3] = [const { PaddedCounter(AtomicU64::new(0)) }; 3];
        record_placement(&counts, Placement::CardMapped);
        record_placement(&counts, Placement::CardMapped);
        record_placement(&counts, Placement::UploadFallback);
        record_placement(&counts, Placement::UploadOverBudget);
        assert_eq!(drain_placements(&counts), [2, 1, 1]);
        assert_eq!(drain_placements(&counts), [0, 0, 0]);
    }

    #[test]
    fn should_log_once_stays_latched_after_drain() {
        let counts: [PaddedCounter; 3] = [const { PaddedCounter(AtomicU64::new(0)) }; 3];
        let logged: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

        record_placement(&counts, Placement::CardMapped);
        assert!(should_log_once(&logged, Placement::CardMapped));
        assert!(!should_log_once(&logged, Placement::CardMapped));
        assert_eq!(drain_placements(&counts), [1, 0, 0]);

        record_placement(&counts, Placement::CardMapped);
        assert!(!should_log_once(&logged, Placement::CardMapped));
        assert!(should_log_once(&logged, Placement::UploadFallback));
        assert!(!should_log_once(&logged, Placement::UploadFallback));
        assert!(should_log_once(&logged, Placement::UploadOverBudget));
    }

    #[test]
    fn suballocates_with_exact_16_and_512_byte_alignments() {
        let mut mem16 = vec![0u8; TEST_ARENA as usize];
        let mut r16 = make_ring(16);
        assert_eq!(r16.cut(1, || 0, false, true).err(), Some(WantKind::Arena(1)));
        let (c0, spare) = r16.cut_with(1, arena(1, &mut mem16), || 0, false, false, true).ok().unwrap();
        assert!(spare.is_none());
        assert_eq!(c0.offset, 0);
        let c1 = r16.cut(17, || 0, false, true).ok().unwrap();
        assert_eq!(c1.offset, 16);
        let c2 = r16.cut(0, || 0, false, true).ok().unwrap();
        assert_eq!(c2.offset, 48);

        let mut mem512 = vec![0u8; TEST_ARENA as usize];
        let mut r512 = make_ring(512);
        let (p0, _) = r512.cut_with(100, arena(10, &mut mem512), || 0, false, false, true).ok().unwrap();
        let p1 = r512.cut(100, || 0, false, true).ok().unwrap();
        assert_eq!(p0.offset, 0);
        assert_eq!(p1.offset, 512);
        assert_eq!(r512.cut(100, || 0, false, true).err(), Some(WantKind::Arena(100)));
    }

    #[test]
    fn reuses_arena_only_after_submitted_finished_and_all_pins_dropped() {
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let (c0, _) = r.cut_with(256, arena(1, &mut m1), || 0, false, false, true).ok().unwrap();
        let c1 = r.cut(256, || 0, false, true).ok().unwrap();
        assert_eq!(r.cut(256, || 0, false, true).err(), Some(WantKind::Arena(256)));

        let extra_pin = c1.pin.clone();
        r.submitted(c0.arena, 5);
        r.submitted(c1.arena, 5);
        drop(c0);
        drop(c1);

        assert_eq!(r.cut(256, || 5, false, true).err(), Some(WantKind::Arena(256)));
        drop(extra_pin);
        assert_eq!(r.cut(256, || 4, false, true).err(), Some(WantKind::Arena(256)));
        let (c2, _) = r.cut_with(256, arena(2, &mut m2), || 4, false, false, true).ok().unwrap();
        let c3 = r.cut(256, || 4, false, true).ok().unwrap();
        assert_eq!(c2.buffer, 2);
        r.submitted(c2.arena, 6);
        r.submitted(c3.arena, 6);
        drop((c2, c3));

        let recycled = r.cut(256, || 5, false, true).ok().unwrap();
        assert_eq!(recycled.buffer, 1);
        assert_eq!(recycled.offset, 0);
        assert_eq!(r.stats(), (2, 1, 0));
    }

    #[test]
    fn dropping_pin_without_submit_unblocks_arena_reuse() {
        let mut mem = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let c0 = r.cut_with(256, arena(1, &mut mem), || 0, false, false, true).ok().unwrap().0;
        let c1 = r.cut(256, || 0, false, true).ok().unwrap();
        drop((c0, c1));
        let next = r.cut(256, || 0, false, true).ok().unwrap();
        assert_eq!(next.buffer, 1);
        assert_eq!(next.offset, 0);
        assert_eq!(r.stats(), (1, 1, 0));
    }

    #[test]
    fn concurrent_cut_with_returns_redundant_arena_as_spare() {
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let _c0 = r.cut_with(256, arena(1, &mut m1), || 0, false, false, true).ok().unwrap().0;
        let (c1, spare) = r.cut_with(256, arena(2, &mut m2), || 0, false, false, true).ok().unwrap();
        assert_eq!(c1.buffer, 1);
        assert!(matches!(spare, Some(MadeKind::Arena(2, _))));
        assert_eq!(r.stats(), (1, 0, 0));
    }

    #[test]
    fn oversized_requests_bypass_arenas_and_validate_capacity() {
        let mut own = vec![0u8; 512];
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(16);
        assert_eq!(r.cut(TEST_OWN + 1, || 0, false, true).err(), Some(WantKind::Own(TEST_OWN + 1)));
        assert!(r.cut_with(TEST_OWN + 1, arena(1, &mut m1), || 0, false, false, true).is_err());
        assert!(
            r.cut_with(TEST_OWN + 2, MadeKind::Own(99, own.as_mut_ptr(), TEST_OWN + 1), || 0, false, false, true)
                .is_err()
        );
        let (cut, spare) = r
            .cut_with(TEST_OWN + 1, MadeKind::Own(99, own.as_mut_ptr(), TEST_OWN + 1), || 0, false, false, true)
            .ok()
            .unwrap();
        assert!(spare.is_none());
        assert_eq!((cut.buffer, cut.offset, cut.arena), (99, 0, None));
        assert!(cut.pin.is_none());
        assert_eq!(r.stats(), (0, 0, 1));
    }

    #[test]
    fn arena_fallback_to_exact_sized_own_when_arena_allocation_fails() {
        let mut own = vec![0u8; 256];
        let mut r = make_ring(16);
        assert_eq!(r.cut(256, || 0, false, true).err(), Some(WantKind::Arena(256)));

        let mut arena_asked = None;
        let mut own_asked = None;
        let made = make_upload_with(
            false,
            256,
            TEST_ARENA,
            |bytes| {
                arena_asked = Some(bytes);
                None
            },
            |bytes| {
                own_asked = Some(bytes);
                Some((77u64, own.as_mut_ptr()))
            },
        );
        assert_eq!(arena_asked, Some(TEST_ARENA));
        assert_eq!(own_asked, Some(256));
        let Some(made @ MadeKind::Own(77, _, 256)) = made else {
            panic!("failed arena allocation must fall back to exact-sized 256-byte Own");
        };

        let (cut, spare) = r.cut_with(256, made, || 0, false, false, true).ok().unwrap();
        assert!(spare.is_none());
        assert_eq!((cut.buffer, cut.offset, cut.arena), (77, 0, None));
        assert!(cut.pin.is_none());
        assert_eq!(r.stats(), (0, 0, 1));

        let mut arena_mem = vec![0u8; TEST_ARENA as usize];
        let _active = r.cut_with(256, arena(1, &mut arena_mem), || 0, false, false, true).ok().unwrap();
        let redundant = MadeKind::Own(88u64, own.as_mut_ptr(), 256);
        let (reused_cut, spare_own) = r.cut_with(256, redundant, || 0, false, false, true).ok().unwrap();
        assert_eq!(reused_cut.buffer, 1);
        assert!(matches!(spare_own, Some(MadeKind::Own(88, _, 256))));
        assert_eq!(r.stats(), (1, 0, 1));
    }

    #[test]
    fn arena_fallback_own_covers_padded_detile_slice_for_short_last_row() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT,
        };

        const ARENA_BYTES: u64 = 64 << 10;
        const OWN_LIMIT: u64 = 16 << 10;

        for (id, width, height, footprints_bytes, expected_bytes) in [
            (101u64, 1u32, 1u32, 4u64, 256u64),
            (102u64, 32u32, 32u32, 8_064u64, 8_192u64),
        ] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width,
                height,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            })
            .expect("valid linear layout");
            let tiled = vec![0x3Cu8; layout.size as usize];
            let part = crate::texture::Part {
                mip: 0,
                slice: 0,
                footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { RowPitch: 256, Depth: 1, ..Default::default() },
                },
                rows: height,
            };
            let padded = crate::texture::part_slice_bytes(&part.footprint, part.rows).expect("padded slice");
            let upload_bytes =
                crate::texture::detile_upload_bytes(footprints_bytes, std::slice::from_ref(&part)).expect("upload bytes");
            assert_eq!((padded, upload_bytes), (expected_bytes, expected_bytes));

            let mut r = RingCore::<u64>::new(ARENA_BYTES, OWN_LIMIT, 512);
            assert_eq!(r.cut(upload_bytes, || 0, false, true).err(), Some(WantKind::Arena(upload_bytes)));

            let mut own_buf = Vec::new();
            let made = make_upload_with(
                false,
                upload_bytes,
                ARENA_BYTES,
                |_| None,
                |bytes| {
                    own_buf = vec![0u8; bytes as usize];
                    Some((id, own_buf.as_mut_ptr()))
                },
            )
            .expect("falls back to Own when arena allocation fails");
            assert!(own_buf.len() as u64 >= padded);

            let (cut, spare) = r.cut_with(upload_bytes, made, || 0, false, false, true).ok().unwrap();
            assert!(spare.is_none());
            assert_eq!((cut.buffer, cut.offset, cut.arena), (id, 0, None));
            assert!(crate::texture::detile_into(&layout, &tiled, cut.data, &[part]));
            let row_bytes = width as usize * 4;
            for row in 0..height as usize {
                let start = row * 256;
                assert!(own_buf[start..start + row_bytes].iter().all(|&b| b == 0x3C));
            }
        }
    }

    #[test]
    fn trim_expires_idle_current_and_spares_and_reuses_slots() {
        let limit = idle_ms();
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut m3 = vec![0u8; TEST_ARENA as usize];
        let mut m4 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);

        let c0 = r.cut_with(256, arena(1, &mut m1), || 0, false, false, true).ok().unwrap().0;
        let c1 = r.cut(256, || 0, false, true).ok().unwrap();
        r.submitted(c0.arena, 10);
        r.submitted(c1.arena, 10);
        drop((c0, c1));

        let c2 = r.cut_with(256, arena(2, &mut m2), || 9, false, false, true).ok().unwrap().0;
        let c3 = r.cut(256, || 9, false, true).ok().unwrap();
        r.submitted(c2.arena, 11);
        r.submitted(c3.arena, 11);
        drop((c2, c3));

        assert!(r.trim_with(9, 1_000, MAX_IDLE_ARENAS).is_empty());
        assert!(r.trim_with(10, 2_000, MAX_IDLE_ARENAS).is_empty());
        assert!(r.trim_with(10, 2_000 + limit - 1, MAX_IDLE_ARENAS).is_empty());
        assert_eq!(r.trim_with(10, 2_000 + limit, MAX_IDLE_ARENAS), vec![1]);

        assert!(r.trim_with(11, 2_000 + limit * 3, MAX_IDLE_ARENAS).is_empty());
        assert!(r.trim_with(11, 2_000 + limit * 4 - 1, MAX_IDLE_ARENAS).is_empty());
        assert_eq!(r.trim_with(11, 2_000 + limit * 4, MAX_IDLE_ARENAS), vec![2]);
        assert_eq!(r.current, None);
        assert!(r.arenas.is_empty());

        let c4 = r.cut_with(256, arena(3, &mut m3), || 11, false, false, true).ok().unwrap().0;
        assert_eq!(c4.arena, Some(0));
        assert_eq!(r.current, Some(0));
        let c5 = r.cut(256, || 11, false, true).ok().unwrap();
        let _c6 = r.cut_with(256, arena(4, &mut m4), || 11, false, false, true).ok().unwrap().0;
        r.submitted(c5.arena, 12);
        drop(c5);
        assert!(r.trim_with(12, 50_000, MAX_IDLE_ARENAS).is_empty());
        drop(c4);
        let t_unpinned = 50_000 + limit - 1;
        assert!(r.trim_with(12, t_unpinned, MAX_IDLE_ARENAS).is_empty());
        assert!(r.trim_with(12, t_unpinned + limit - 1, MAX_IDLE_ARENAS).is_empty());
        assert_eq!(r.trim_with(12, t_unpinned + limit, MAX_IDLE_ARENAS), vec![3]);
    }

    #[test]
    fn trim_keep_tightens_under_target_and_pressure() {
        assert_eq!(trim_keep(false, false), MAX_IDLE_ARENAS);
        assert_eq!(trim_keep(false, true), 1);
        assert_eq!(trim_keep(true, false), 0);
        assert_eq!(trim_keep(true, true), 0);
    }

    #[test]
    fn trim_with_zero_keep_drops_reusable_current_and_spares_and_skips_pinned() {
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut m3 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);

        let c0 = r.cut_with(256, arena(1, &mut m1), || 0, false, false, true).ok().unwrap().0;
        let c1 = r.cut(256, || 0, false, true).ok().unwrap();
        r.submitted(c0.arena, 5);
        r.submitted(c1.arena, 5);
        drop((c0, c1));

        let c2 = r.cut_with(256, arena(2, &mut m2), || 4, false, false, true).ok().unwrap().0;
        let c3 = r.cut(256, || 4, false, true).ok().unwrap();
        r.submitted(c2.arena, 6);
        r.submitted(c3.arena, 6);
        drop((c2, c3));

        // Unfinished current arena stays until GPU reaches its fence; idle spare drops immediately.
        assert_eq!(r.trim_with(5, 1_000, 0), vec![1]);
        assert_eq!(r.current, Some(1));
        assert_eq!(r.trim_with(6, 1_001, 0), vec![2]);
        assert_eq!(r.current, None);
        assert!(r.arenas.is_empty());

        // Cutting after `current` was dropped allocates cleanly into slot 0.
        let c4 = r.cut_with(256, arena(3, &mut m3), || 6, false, false, true).ok().unwrap().0;
        assert_eq!(r.current, Some(0));
        assert!(r.trim_with(10, 2_000, 0).is_empty());
        drop(c4);
        assert_eq!(r.trim_with(10, 2_001, 0), vec![3]);
        assert_eq!(r.current, None);
    }

    #[test]
    fn reusing_idling_spare_clears_stale_idle_timestamp() {
        let limit = idle_ms();
        let mut m1 = vec![0u8; TEST_ARENA as usize];
        let mut m2 = vec![0u8; TEST_ARENA as usize];
        let mut m3 = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);

        let c0 = r.cut_with(256, arena(1, &mut m1), || 0, false, false, true).ok().unwrap().0;
        let c1 = r.cut(256, || 0, false, true).ok().unwrap();
        r.submitted(c0.arena, 1);
        r.submitted(c1.arena, 1);
        drop((c0, c1));

        let c2 = r.cut_with(256, arena(2, &mut m2), || 0, false, false, true).ok().unwrap().0;
        let c3 = r.cut(256, || 0, false, true).ok().unwrap();
        r.submitted(c2.arena, 4);
        r.submitted(c3.arena, 4);
        drop((c2, c3));

        assert!(r.trim(1, 1_000).is_empty());
        let r0 = r.cut(256, || 1, false, true).ok().unwrap();
        assert_eq!(r0.buffer, 1);
        let r1 = r.cut(256, || 1, false, true).ok().unwrap();
        r.submitted(r0.arena, 3);
        r.submitted(r1.arena, 3);
        drop((r0, r1));
        let _c4 = r.cut_with(256, arena(3, &mut m3), || 2, false, false, true).ok().unwrap().0;

        assert!(r.trim(3, 1_000 + limit).is_empty());
        assert!(r.trim(3, 1_000 + limit * 2 - 1).is_empty());
        assert_eq!(r.trim(3, 1_000 + limit * 2), vec![1]);
    }

    #[test]
    fn cross_thread_pin_blocks_reuse_and_trim_until_reader_drops_pin() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct NotifyOnDrop(Option<mpsc::Sender<()>>);
        impl NotifyOnDrop {
            fn send(&mut self) {
                if let Some(tx) = self.0.take() {
                    tx.send(()).expect("worker awaits release signal");
                }
            }
        }
        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        let mut backing = vec![0u8; TEST_ARENA as usize];
        let mut r = make_ring(512);
        let c0 = r.cut_with(256, arena(1, &mut backing), || 0, false, false, true).ok().unwrap().0;
        let c1 = r.cut(256, || 0, false, true).ok().unwrap();
        // SAFETY: c0 owns [0, 256) inside `backing`.
        unsafe { std::ptr::write_bytes(c0.data, 0x5A, 256) };
        let reader_pin = c0.pin.clone().expect("arena cut carries pin");
        let ptr_val = c0.data as usize;
        r.submitted(c0.arena, 7);
        r.submitted(c1.arena, 7);
        drop((c0, c1));

        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let wait = Duration::from_secs(5);
        std::thread::scope(|s| {
            let mut notify = NotifyOnDrop(Some(done_tx));
            s.spawn(move || {
                // SAFETY: `reader_pin` keeps `backing` unrecycled while reading.
                let slice = unsafe { std::slice::from_raw_parts(ptr_val as *const u8, 256) };
                assert!(slice.iter().all(|&b| b == 0x5A));
                tx.send(()).expect("main awaits worker read");
                assert_eq!(done_rx.recv_timeout(wait), Ok(()));
                drop(reader_pin);
            });
            assert_eq!(rx.recv_timeout(wait), Ok(()));
            assert_eq!(r.cut(256, || 7, false, true).err(), Some(WantKind::Arena(256)));
            assert!(r.trim(7, 100_000).is_empty());
            notify.send();
        });

        let reused = r.cut(256, || 7, false, true).ok().unwrap();
        assert_eq!((reused.buffer, reused.offset), (1, 0));
    }

    #[test]
    fn upload_report_tracks_deltas_and_throttles() {
        static STATS: UploadStats = UploadStats::new();
        static REPORT: UploadReport = UploadReport::new(&STATS);

        assert_eq!(REPORT.take_line("pieces", 1_000, 60_000), None);
        STATS.add_delta((0, 0, 0), (2, 1, 3));
        let first = REPORT.take_line("pieces", 1_000, 60_000).expect("activity emits line");
        assert!(first.contains("2 arenas made (2 total)"), "{first}");
        assert!(first.contains("1 reused (1 total)"), "{first}");
        assert!(first.contains("3 dedicated own (3 total)"), "{first}");

        STATS.add_delta((2, 1, 3), (3, 5, 3));
        assert_eq!(REPORT.take_line("pieces", 30_000, 60_000), None);
        assert_eq!(REPORT.take_line("pieces", 60_999, 60_000), None);

        let second = REPORT.take_line("pieces", 61_000, 60_000).expect("due interval emits delta");
        assert!(second.contains("1 arenas made (3 total)"), "{second}");
        assert!(second.contains("4 reused (5 total)"), "{second}");
        assert!(second.contains("0 dedicated own (3 total)"), "{second}");
        assert_eq!(REPORT.take_line("pieces", 200_000, 60_000), None);
    }
}
