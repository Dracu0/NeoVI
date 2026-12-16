//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too. Those two never move and lie in small card
//! heaps of their own ([`Kind::CardTilesFixed`], [`FIXED_TILE_HEAP`]).
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers (uploads keep a bounded burst reserve): made and let go every frame, they would
//! otherwise make and release a heap at the boundary. When memory use
//! reaches the target on any card, the sweep can release each
//! idle card spare. Past the budget, it shortens the wait on any card.
//! A heap's number stays
//! its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` is sharded per [`Kind`] so allocations and returns
//! across card, upload, read-back, shared and fixed-tile heaps do not contend.
//! The driver call that makes a heap is made outside the pool lock; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Let buffers made every frame keep reusing the spare under pressure.
const SPARE_IDLE_MS: u64 = 5_000;
/// VGLALALA's vodka-rdna 9cd83d07: one sweep interval past the budget.
const OVER_BUDGET_IDLE_MS: u64 = 1_000;

/// A heap's size for [`Kind::CardTilesFixed`]. Port of the standalone
/// fixed-heap sizing of LarpCity PR #5692 (commit `15e0c686`), without the
/// PR's chunk moves. Its chunks are the ray tracing structures' single
/// tiles (`crate::rt` `BLOCK_CHUNK`, 64 KiB) and the positions' pool's
/// 1 MiB (`crate::rt` `POOL_CHUNK`), let go in no order and never moved, so
/// a heap goes back only once its last chunk does. Among the frame's
/// buffers in the card's [`HEAP`]s they kept those from emptying; in heaps
/// of 16 MiB of their own a 6 GB card still kept 13 of them with 125-145 MB
/// free after the world loaded. In 4 MiB heaps: 39 heaps holding 15-38 MB
/// free, about 90 MB back to the texture streamer, fps unchanged (#5692).
const FIXED_TILE_HEAP: u64 = 4 << 20;
/// A heap's size for [`Kind::CardGeomTiles`] on `<= 6656 MiB` adapters:
/// isolates long-lived streamed geometry sparse chunks (`<= 4 MiB`) from
/// general 16 MiB [`Kind::Card`] heaps.
const GEOM_TILE_HEAP: u64 = 4 << 20;
const GEOM_TILE_MAX_CHUNK: u64 = 4 << 20;

/// Where a buffer's memory is and how it is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// The card's memory for [`Tiles`] of chunks that never move: ray
    /// tracing's structures and positions' pool (`crate::sparse`), in heaps
    /// of [`FIXED_TILE_HEAP`] apart from the buffers a frame makes (LarpCity
    /// #5692). Chosen by [`tiles`] only; callers ask for [`Kind::Card`].
    CardTilesFixed = 4,
    /// The card's memory for streamed geometry [`Tiles`] (`<= 4 MiB` chunks)
    /// on `<= 6656 MiB` adapters, in dedicated 8 MiB heaps ([`GEOM_TILE_HEAP`])
    /// so long-lived geometry chunks never pin general 32 MiB [`Kind::Card`]
    /// heaps. Chosen by [`tiles`] only; callers ask for [`Kind::Card`].
    CardGeomTiles = 5,
}

/// How many [`Kind`]s there are.
const KINDS: usize = 6;
const CARD_KINDS: [Kind; 3] = [Kind::Card, Kind::CardTilesFixed, Kind::CardGeomTiles];
const HOST_KINDS: [Kind; 2] = [Kind::ReadBack, Kind::Shared];
/// Idle retention window for empty `ReadBack` and `Shared` spare heaps when RAM is healthy.
const HOST_SPARE_IDLE_MS: u64 = 12_000;

/// A heap's size on a card with under [`SMALL_CARD`] of its own memory. A
/// heap goes back only when every piece of it is free, and the buffers a
/// frame makes come and go a few megabytes at a time: half the size lets a
/// heap empty sooner, and the spare kept empty is half as large.
/// On `<= 6656 MiB` (~6.5 GiB) adapters ([`TINY_CARD`]), shrink to
/// [`TINY_CARD_HEAP`] (16 MiB) to curb stranded `free_in_layer_heaps_mb`
/// while leaving `>= 8 GB` cards untouched; allocations `> 16 MiB` fall back
/// to committed as usual.
/// (LarpCity PR #5691.)
const TINY_CARD_HEAP: u64 = 16 << 20;
const TINY_CARD: u64 = 6656 << 20;
const SMALL_CARD_HEAP: u64 = 64 << 20;
const SMALL_CARD: u64 = 10 << 30;

/// The heap size for a card of `dedicated` bytes of its own memory (0:
/// unknown).
/// (LarpCity PR #5691.)
fn heap_size_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated <= TINY_CARD {
        TINY_CARD_HEAP
    } else if dedicated != 0 && dedicated < SMALL_CARD {
        SMALL_CARD_HEAP
    } else {
        HEAP
    }
}

/// The heaps' size for the run, by the adapter's memory at the first heap.
/// (LarpCity PR #5691.)
fn heap_size() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&size) = SIZE.get() {
        return size;
    }
    // Before the host is made the default, not kept: each heap keeps its own size.
    let Some(host) = crate::host::host() else { return HEAP };
    *SIZE.get_or_init(|| heap_size_for(host.adapter_memory()))
}

// Isolate the buffer part of iguessrob's LarpCity #4574, following Fr4nzz's
// #5100. Preserve MOST even with a 32 MiB heap so the same buffers stay
// placed in both runs. Smaller heaps could not fit the largest piece.
fn card_heap_override(raw: &str) -> Option<u64> {
    match raw.trim() {
        "32" => Some(32 << 20),
        "64" => Some(64 << 20),
        "128" => Some(128 << 20),
        _ => None,
    }
}

fn selected_heap_size(kind: Kind, automatic: impl FnOnce() -> u64, card: Option<u64>) -> u64 {
    match kind {
        Kind::CardTilesFixed => FIXED_TILE_HEAP,
        Kind::CardGeomTiles => GEOM_TILE_HEAP,
        Kind::Card => card.unwrap_or_else(automatic),
        Kind::Upload | Kind::ReadBack | Kind::Shared => automatic(),
    }
}

fn heap_size_of(kind: Kind) -> u64 {
    static CARD: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let card = if kind == Kind::Card {
        *CARD.get_or_init(|| {
            let raw = std::env::var("LARP_CARD_HEAP_MB").ok()?;
            let size = card_heap_override(&raw);
            if let Some(bytes) = size {
                tracing::info!("card buffer heap override: {} MiB", bytes >> 20);
            } else {
                tracing::warn!("LARP_CARD_HEAP_MB expects 32, 64 or 128, using automatic sizing");
            }
            size
        })
    } else {
        None
    };
    selected_heap_size(kind, heap_size, card)
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self.on_card() { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// Whether its heaps are in the card's own memory.
    fn on_card(self) -> bool {
        matches!(self, Kind::Card | Kind::CardTilesFixed | Kind::CardGeomTiles)
    }
}

struct Heap {
    heap: ID3D12Heap,
    /// Its size ([`heap_size_of`] its kind).
    size: u64,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// When a heap became completely free, cleared on reuse.
    empty_since: Option<u64>,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    growth: Growth,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
enum Growth {
    #[default]
    Ready,
    RetryAfter(u64),
    Unsupported,
}

impl Growth {
    fn allowed(self, now: u64) -> bool {
        match self {
            Self::Ready => true,
            Self::RetryAfter(deadline) => now >= deadline,
            Self::Unsupported => false,
        }
    }

    fn failed(self, error: Option<HRESULT>, now: u64) -> Self {
        if self != Self::Unsupported && error == Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            Self::RetryAfter(now.saturating_add(1_000))
        } else {
            Self::Unsupported
        }
    }
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: [Mutex<Pool>; KINDS] = [
    const { Mutex::new(Pool { heaps: Vec::new(), growth: Growth::Ready }) };
    KINDS
];

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pool(kind: Kind) -> std::sync::MutexGuard<'static, Pool> {
    POOLS[kind as usize].lock().unwrap_or_else(|e| e.into_inner())
}

// Adapted from iPixzl/larp's upload burst handling. Keep the layer's
// five independent heap kinds, variable sizes and card pressure policy.
static GROWTH: [Mutex<()>; KINDS] = [const { Mutex::new(()) }; KINDS];
// Foreground uploads and the speculative worker share one bounded gate.
// It is independent of the texture arena, which itself needs upload heaps.
static UPLOAD_GROWTH: crate::refill::Refill = crate::refill::Refill::new();
const UPLOAD_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
const UPLOAD_LIMIT: usize = 8;
const UPLOAD_IDLE_MS: u64 = 10_000;
// Publish the entire reserve policy at once to growth and return paths.
static UPLOAD_SPARES: AtomicUsize = AtomicUsize::new(UPLOAD_LIMIT);
static LOW_RAM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn low_ram() -> bool {
    LOW_RAM.load(Ordering::Relaxed)
}

// Adapted from JamesCicada's #1675. The arena and upload reserve share
// one sample and stay lean until both commit and physical RAM recover.
fn ram_pressure(previous: bool, headroom: Option<(u64, u64)>) -> bool {
    let Some((commit, physical)) = headroom else { return previous };
    commit.min(physical) < if previous { 3 << 30 } else { 2 << 30 }
}

fn upload_spares(ram: bool, headroom: Option<(u64, u64)>, video: Option<[u64; 4]>, previous: usize) -> usize {
    if video.is_some_and(|[_, _, budget, used]| budget > 0 && used > budget / 4 * 3) {
        return 0; // Preserve the shared video memory budget guard.
    }
    if !ram {
        return UPLOAD_LIMIT;
    }
    // Match the pipeline workers' critical floor. A failed sample must
    // not relax an existing critical limit.
    headroom.map_or(previous.min(1), |(commit, physical)| usize::from(commit.min(physical) >= 1 << 30))
}

fn upload_growth_allowed() -> bool {
    UPLOAD_SPARES.load(Ordering::Relaxed) == UPLOAD_LIMIT
}

fn upload_prefill_floor(heap_size: u64) -> u64 {
    (2 * MOST).min(heap_size / 2)
}

fn upload_chunk_size(heap_size: u64) -> u64 {
    MOST.min(heap_size / 2).max(STEP)
}

fn needs_chunks<'a>(
    heaps: impl IntoIterator<Item = (u64, &'a BTreeMap<u64, u64>)>,
    heap_size: u64,
) -> bool {
    let chunk = upload_chunk_size(heap_size);
    let target_chunks = (upload_prefill_floor(heap_size) / chunk).max(1);
    let mut chunks = 0u64;
    for (free_bytes, free) in heaps {
        if free_bytes < chunk {
            continue;
        }
        for &n in free.values() {
            chunks += n / chunk;
            if chunks >= target_chunks {
                return false;
            }
        }
    }
    true
}

fn needs_room_for(pool: &Pool, heap_size: u64) -> bool {
    if pool.growth != Growth::Ready || !upload_growth_allowed() {
        return false;
    }
    needs_chunks(
        pool.heaps.iter().flatten().map(|h| (h.free_bytes, &h.free)),
        heap_size,
    )
}

fn needs_room(pool: &Pool) -> bool {
    needs_room_for(pool, heap_size_of(Kind::Upload))
}

fn should_prefill_upload(one: bool, kind: Kind, pool: &Pool) -> bool {
    one && kind == Kind::Upload && needs_room(pool)
}

fn request_growth(device: &ID3D12Device) {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        let device = device.clone();
        let work = move || {
            while rx.recv().is_ok() {
                let Some(_growth) = UPLOAD_GROWTH.begin(UPLOAD_WAIT) else { continue };
                let needed = needs_room(&pool(Kind::Upload));
                if needed {
                    let _ = grow(&device, Kind::Upload, 0);
                }
            }
        };
        std::thread::Builder::new().name("larp-upload-heaps".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(());
    }
}

fn trim_upload(empty: usize, since: Option<u64>, now: u64, limit: usize, newest: bool) -> bool {
    match limit {
        0 => true,
        1 => !newest || since.is_none_or(|t| now.saturating_sub(t) >= UPLOAD_IDLE_MS),
        _ => empty > 1 && since.is_some_and(|t| now.saturating_sub(t) >= UPLOAD_IDLE_MS),
    }
}

fn trim_host_spare(ram: bool, empty: bool, empty_since: Option<u64>, now: u64, excess: bool) -> bool {
    empty && (ram || excess || empty_since.is_some_and(|since| now.saturating_sub(since) >= HOST_SPARE_IDLE_MS))
}

/// Trim one cold upload spare per tick (or all under critical pressure),
/// plus idle/excess `ReadBack` and `Shared` spares (none under low RAM).
/// Freeing a heap can enter the driver, so release after unlocking the table.
pub(crate) fn second() {
    let headroom = crate::pipeline::avail_memory_headroom();
    let ram = ram_pressure(low_ram(), headroom);
    LOW_RAM.store(ram, Ordering::Relaxed);
    crate::pager::reclaim_idle(ram);
    let video = crate::host::host().and_then(|h| h.video_memory());
    let limit = upload_spares(ram, headroom, video, UPLOAD_SPARES.load(Ordering::Relaxed));
    UPLOAD_SPARES.store(limit, Ordering::Relaxed);
    crate::detile_gpu::trim_idle();
    crate::cardzones::trim_idle();
    crate::ownedslab::trim_idle();
    let pressure = limit < UPLOAD_LIMIT;
    let trim_uploads = pressure || crate::perf_flags::upload_heap_retain();
    let now = crate::host::now_ms();
    let mut retired = Vec::new();
    if trim_uploads {
        let mut pool = pool(Kind::Upload);
        let empties = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
            h.as_ref().filter(|h| h.empty()).map(|h| (i, h.empty_since))
        });
        let empty = empties.clone().count();
        let newest = empties.max_by_key(|&(_, since)| since).map(|(i, _)| i);
        for (i, slot) in pool.heaps.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|h| h.empty() && trim_upload(empty, h.empty_since, now, limit, newest == Some(i))) {
                if let Some(heap) = slot.take() {
                    retired.push((Kind::Upload, heap));
                }
                if !pressure {
                    break;
                }
            }
        }
    }
    for kind in HOST_KINDS {
        let mut pool = pool(kind);
        let newest = pool
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| h.as_ref().filter(|h| h.empty()).map(|h| (i, h.empty_since)))
            .max_by_key(|&(_, since)| since)
            .map(|(i, _)| i);
        for (i, slot) in pool.heaps.iter_mut().enumerate() {
            let excess = newest.is_some() && newest != Some(i);
            if slot.as_ref().is_some_and(|h| trim_host_spare(ram, h.empty(), h.empty_since, now, excess))
                && let Some(heap) = slot.take()
            {
                retired.push((kind, heap));
            }
        }
    }
    if !retired.is_empty() {
        retire_heaps(retired);
    }
}

// Charge the entire batch, including the one in the driver, until destruction
// finishes. A queue slot alone can hold several 128 MiB heaps.
const MAX_DEFERRED_BYTES: u64 = 256 << 20;

struct DeferredBytes<'a> {
    pending: &'a AtomicU64,
    bytes: u64,
}

fn reserve_release(
    pending: &AtomicU64,
    bytes: u64,
    upload_limit: usize,
    card: Option<crate::cardmem::Figures>,
) -> Option<DeferredBytes<'_>> {
    if upload_limit < UPLOAD_LIMIT || card.is_some_and(|f| f.budget != 0 && f.used >= f.target()) {
        return None;
    }
    pending.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
        used.checked_add(bytes).filter(|&total| total <= MAX_DEFERRED_BYTES)
    }).ok()?;
    Some(DeferredBytes { pending, bytes })
}

impl Drop for DeferredBytes<'_> {
    fn drop(&mut self) {
        self.pending.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct ReleaseBatch {
    heaps: Vec<(Kind, Heap)>,
    reservation: Option<DeferredBytes<'static>>,
}

impl Drop for ReleaseBatch {
    fn drop(&mut self) {
        for (kind, heap) in self.heaps.drain(..) {
            release(kind, Some(heap));
        }
        // The reservation drops after every driver release, including on
        // worker startup failure, queue overflow or disconnection.
    }
}

/// WDDM destruction can block a translator for tens of milliseconds. Defer
/// only while there is headroom. Every fallback drops the batch off-lock.
fn retire_heaps(heaps: Vec<(Kind, Heap)>) {
    use std::sync::{OnceLock, mpsc};
    const REAPER_QUEUE: usize = 8;
    static REAPER: OnceLock<Option<mpsc::SyncSender<ReleaseBatch>>> = OnceLock::new();
    static PENDING: AtomicU64 = AtomicU64::new(0);
    let bytes = heaps.iter().map(|(_, heap)| heap.size).sum();
    let reservation = reserve_release(&PENDING, bytes, UPLOAD_SPARES.load(Ordering::Relaxed), crate::cardmem::figures());
    let batch = ReleaseBatch { heaps, reservation };
    if batch.reservation.is_none() {
        return;
    }
    let worker = REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(REAPER_QUEUE);
        std::thread::Builder::new().name("larp-heap-release".into()).spawn(move || {
            // SAFETY: lowers only this background reaper thread's priority so
            // WDDM teardown never preempts title or list-translator threads.
            unsafe {
                use windows::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            rx.into_iter().for_each(drop);
        }).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(batch);
    }
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made outside the pool lock, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Only misses serialize, and only within the same kind.
fn cut_free(pool: &mut Pool, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let fullest = pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (&at, &n) = h.free.iter().find(|&(_, &n)| n >= len)?;
            Some((h.free_bytes, i, at, n))
        })
        .min_by_key(|&(free, ..)| free);
    let (_, i, at, n) = fullest?;
    let h = pool.heaps[i].as_mut()?;
    h.free.remove(&at);
    if n > len {
        h.free.insert(at + len, n - len);
    }
    h.free_bytes -= len;
    h.empty_since = None;
    Some((h.heap.clone(), i, at))
}

#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let one = crate::perf_flags::heap_grow_one();
    // Some(None) is a refusal, not a request for more space.
    let available = || {
        let mut pool = pool(kind);
        if let Some(result) = cut_free(&mut pool, len) {
            // Trigger background upload refill for any allocation size so small
            // command-list scratch chunks cannot drain the pool to zero and hit
            // a synchronous 128 MiB CreateHeap stall on a translator thread.
            let ahead = should_prefill_upload(one, kind, &pool);
            return Some(Some((result, ahead)));
        }
        (pool.growth != Growth::Ready && !pool.growth.allowed(crate::host::now_ms())).then_some(None)
    };
    let make = || {
        let made = grow(device, kind, len)?;
        let size = heap_size_of(kind);
        let ahead = one && kind == Kind::Upload && size.saturating_sub(len) < upload_prefill_floor(size);
        Some((made, ahead))
    };
    let (piece, ahead) = take_or_grow(kind, one, available, make)?;
    if ahead && upload_growth_allowed() {
        request_growth(device);
    }
    Some(piece)
}

fn take_or_grow<T>(
    kind: Kind,
    one: bool,
    available: impl Fn() -> Option<Option<T>>,
    make: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if !one {
        available().unwrap_or_else(make)
    } else if kind == Kind::Upload {
        UPLOAD_GROWTH.get_or_grow(UPLOAD_WAIT, available, make)
    } else {
        available().unwrap_or_else(|| {
            let _growth = GROWTH[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
            available().unwrap_or_else(make)
        })
    }
}

// DRED can report released heaps alongside live ones. Pool slots are reused,
// so give each named heap a generation shared across all kinds and devices.
fn heap_name(kind: Kind, size: u64) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let generation = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("placed buffer heap {kind:?} gen={generation} bytes={size}")
}

// A zero reservation installs a whole spare. Failure to make a speculative
// heap must never blacklist normal allocations.
fn grow(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let size = heap_size_of(kind);
    let free_bytes = size.checked_sub(len)?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card | Kind::CardTilesFixed | Kind::CardGeomTiles => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let error = made.as_ref().err().map(|e| e.code());
    let Some(heap) = made.ok().and(heap) else {
        if len == 0 {
            return None;
        }
        let mut pool = pool(kind);
        let previous = pool.growth;
        pool.growth = previous.failed(error, crate::host::now_ms());
        let state = pool.growth;
        drop(pool);
        if previous == Growth::Ready || (previous != state && state == Growth::Unsupported) {
            tracing::warn!(kind = kind as usize, ?error, ?state, "heap growth failed, falling back to committed buffers");
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::host::name(&heap, || heap_name(kind, size));
    let priority = match kind {
        Kind::CardTilesFixed => crate::residency::Priority::Critical,
        Kind::Card | Kind::CardGeomTiles => crate::residency::Priority::Elevated,
        Kind::Upload | Kind::ReadBack | Kind::Shared => crate::residency::Priority::Low,
    };
    crate::residency::set_heap_tiered(device, &heap, priority);
    let mut free = BTreeMap::new();
    if free_bytes > 0 {
        free.insert(len, free_bytes);
    }
    let made = Heap { heap: heap.clone(), size, free, free_bytes, empty_since: (len == 0).then(crate::host::now_ms) };
    let mut pool = pool(kind);
    // A sweep may have run while a speculative CreateHeap was in the driver.
    if len == 0 && kind == Kind::Upload && !upload_growth_allowed() {
        drop(pool);
        release(kind, Some(made));
        return None;
    }
    // A buffer may have returned (or another heap been installed) during CreateHeap.
    if len != 0 && let Some(piece) = cut_free(&mut pool, len) {
        drop(pool);
        release(kind, Some(made));
        return Some(piece);
    }
    if len != 0 && matches!(pool.growth, Growth::RetryAfter(_)) {
        pool.growth = Growth::Ready;
    }
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: Kind, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

// At moderate pressure keep the newly emptied heap in preference to a
// colder spare. A burst ending just before the sweep still gets reused.
fn retire_on_return(limit: usize, returned: usize, mut others: impl Iterator<Item = usize>) -> Option<usize> {
    match limit {
        0 => Some(returned),
        1 => others.next(),
        _ => others.nth(limit - 1).map(|_| returned),
    }
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: Kind, heap: usize, mut at: u64, mut len: u64) {
    let retain = kind == Kind::Upload && crate::perf_flags::upload_heap_retain();
    let released = {
        let mut pool = pool(kind);
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free_bytes += len;
        if let Some((&before, &n)) = h.free.range(..at).next_back()
            && before + n == at
        {
            h.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = h.free.get(&(at + len)) {
            h.free.remove(&(at + len));
            len += n;
        }
        h.free.insert(at, len);
        if !h.empty() {
            return;
        }
        h.empty_since = Some(crate::host::now_ms());
        let mut others = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
            (i != heap && h.as_ref().is_some_and(Heap::empty)).then_some(i)
        });
        let limit = UPLOAD_SPARES.load(Ordering::Relaxed);
        let retire = if kind == Kind::Upload && (retain || limit < UPLOAD_LIMIT) {
            retire_on_return(limit, heap, others)
        } else {
            others.next().map(|_| heap)
        };
        retire.and_then(|i| pool.heaps[i].take())
    };
    // The pool lock is gone before either deferred or immediate destruction.
    if let Some(heap) = released {
        retire_heaps(vec![(kind, heap)]);
    }
}

fn release(kind: Kind, released: Option<Heap>) {
    if let Some(h) = released {
        crate::hostmem::heap_of_pieces_gone(kind.place(), h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

fn card_spare_idle_ms_for(
    f: crate::cardmem::Figures,
    small_vram: bool,
    over_placement_cap: bool,
) -> Option<u64> {
    if f.over_budget() || (small_vram && over_placement_cap) {
        Some(OVER_BUDGET_IDLE_MS)
    } else if f.budget != 0 && f.used >= f.target() {
        Some(SPARE_IDLE_MS)
    } else {
        None
    }
}

fn card_spare_idle_ms(f: crate::cardmem::Figures) -> Option<u64> {
    card_spare_idle_ms_for(
        f,
        f.budget != 0 && f.budget <= (6 << 30),
        crate::cardmem::over_placement_cap(f),
    )
}

// Adapted from hodenbaer's VODKA #1541. A pool that cannot grow may
// still be able to serve the next allocation from its spare.
fn trim_card_spare(growth: Growth, empty: bool, empty_since: Option<u64>, now: u64, idle_ms: u64) -> bool {
    empty && growth.allowed(now) && empty_since.is_some_and(|since| now.saturating_sub(since) >= idle_ms)
}

/// Releases cold, fully empty DEFAULT heaps under local memory pressure.
/// The pool lock covers the age check and removal, so a racing allocation
/// either gets the heap and clears its age or searches for another one.
pub(crate) fn trim_idle_card_spare() {
    let Some(f) = crate::cardmem::figures() else { return };
    let Some(idle_ms) = card_spare_idle_ms(f) else { return };
    let now = crate::host::now_ms();
    let released = CARD_KINDS.map(|kind| {
        let mut pool = pool(kind);
        let growth = pool.growth;
        let spare = pool.heaps.iter_mut()
            .find(|h| h.as_ref().is_some_and(|h| trim_card_spare(growth, h.empty(), h.empty_since, now, idle_ms)))
            .and_then(Option::take);
        (kind, spare)
    });
    // This sweep only runs at or above target. Reclaim before returning,
    // even if the next memory sample would allow deferral again.
    for (kind, spare) in released {
        release(kind, spare);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_release_charges_batches_through_destruction_and_never_exceeds_256_mib() {
        let pending = AtomicU64::new(0);
        let reserve = |bytes| reserve_release(&pending, bytes, UPLOAD_LIMIT, None);
        let in_driver = reserve(HEAP).unwrap();
        let queued = reserve(2 * SMALL_CARD_HEAP).unwrap();
        assert_eq!(pending.load(Ordering::Relaxed), 256 << 20);
        assert!(reserve(FIXED_TILE_HEAP).is_none());
        assert!(reserve(u64::MAX).is_none());
        drop(in_driver);
        assert_eq!(pending.load(Ordering::Relaxed), HEAP);
        drop(queued);
        assert!(reserve(3 * HEAP).is_none());
        assert_eq!(pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn deferred_release_bypasses_card_and_system_memory_pressure() {
        use crate::cardmem::Figures;
        let pending = AtomicU64::new(0);
        let f = Figures { budget: 8 << 30, system: 12 << 30, used: 0 };
        let reserve = |limit, used| reserve_release(&pending, HEAP, limit, Some(Figures { used, ..f }));
        assert!(reserve(UPLOAD_LIMIT, f.target() - 1).is_some());
        for used in [f.target(), f.budget, f.budget + 1] {
            assert!(reserve(UPLOAD_LIMIT, used).is_none());
        }
        for limit in [0, 1] {
            assert!(reserve(limit, 0).is_none());
        }
        assert_eq!(pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn heap_names_distinguish_kinds_and_reused_slots() {
        let mut generations = std::collections::HashSet::new();
        for (kind, label, size) in [
            (Kind::Card, "Card", HEAP),
            (Kind::Upload, "Upload", HEAP),
            (Kind::ReadBack, "ReadBack", HEAP),
            (Kind::Shared, "Shared", HEAP),
            (Kind::CardTilesFixed, "CardTilesFixed", FIXED_TILE_HEAP),
            (Kind::CardGeomTiles, "CardGeomTiles", GEOM_TILE_HEAP),
            (Kind::Card, "Card", HEAP), // A replacement in the same slot.
        ] {
            let name = heap_name(kind, size);
            let (prefix, rest) = name.split_once(" gen=").unwrap();
            assert_eq!(prefix, format!("placed buffer heap {label}"));
            let (generation, bytes) = rest.split_once(" bytes=").unwrap();
            assert_eq!(bytes.parse::<u64>().unwrap(), size);
            assert!(generations.insert(generation.parse::<u64>().unwrap()));
        }
    }

    #[test]
    fn upload_growth_does_not_gate_other_heap_kinds_or_uncoordinated_requests() {
        let result = take_or_grow(Kind::Upload, true, || None, || {
            // Simulate a driver callback while the upload heap is being created.
            assert_eq!(take_or_grow(Kind::Upload, true, || None, || Some(0)), None);
            assert_eq!(take_or_grow(Kind::Upload, false, || None, || Some(1)), Some(1));
            for kind in [
                Kind::ReadBack,
                Kind::Card,
                Kind::Shared,
                Kind::CardTilesFixed,
                Kind::CardGeomTiles,
            ] {
                assert_eq!(take_or_grow(kind, true, || None, || Some(2)), Some(2));
            }
            Some(3)
        });
        assert_eq!(result, Some(3));
    }

    #[test]
    fn transient_memory_pressure_does_not_disable_a_pool_for_the_session() {
        let oom = Some(HRESULT(crate::object::E_OUTOFMEMORY));
        let cooling = Growth::Ready.failed(oom, 100);
        assert!(!cooling.allowed(1099));
        assert!(cooling.allowed(1100));
        let unsupported = cooling.failed(None, 1100);
        assert!(!unsupported.allowed(u64::MAX));
        assert_eq!(unsupported.failed(oom, 1200), Growth::Unsupported);
    }

    #[test]
    fn upload_bursts_hold_spares_only_while_useful() {
        assert!(!trim_upload(3, Some(20), UPLOAD_IDLE_MS + 19, UPLOAD_LIMIT, false));
        assert!(trim_upload(3, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, false));
        assert!(trim_upload(2, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, false));
        assert!(!trim_upload(1, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, false));
        assert!(trim_upload(1, Some(20), 20, 0, true));
        assert!(trim_upload(2, Some(20), 20, 1, false));
        assert!(!trim_upload(2, Some(20), 20, 1, true));
        assert!(trim_upload(1, Some(20), UPLOAD_IDLE_MS + 20, 1, true));
        assert_eq!(retire_on_return(1, 4, [2].into_iter()), Some(2));
        assert_eq!(retire_on_return(UPLOAD_LIMIT, 8, 0..8), Some(8));
        assert_eq!(retire_on_return(UPLOAD_LIMIT, 7, 0..7), None);
    }

    #[test]
    fn repeated_upload_bursts_reuse_one_spare_unless_ram_is_critical() {
        let gib = 1 << 30;
        let allocations = |sample| {
            let ram = ram_pressure(false, Some(sample));
            let limit = upload_spares(ram, Some(sample), None, UPLOAD_LIMIT);
            let mut made = 0;
            let mut spare = None;
            for burst in 0..20 {
                let now = burst * 1000;
                let heap = take_or_grow(Kind::Upload, false, || spare.map(Some), || {
                    made += 1;
                    Some(made)
                }).unwrap();
                // Each burst returns its last piece, then crosses a sweep
                // before the next allocation. No two bursts overlap.
                spare = retire_on_return(limit, heap, std::iter::empty()).is_none().then_some(heap);
                if spare.is_some() && trim_upload(1, Some(now), now + 999, limit, true) {
                    spare = None;
                }
            }
            made
        };
        for (free, expected) in [(gib, 1), (gib - 1, 20)] {
            assert_eq!(allocations((free, 8 * gib)), expected);
            assert_eq!(allocations((8 * gib, free)), expected);
        }
    }

    #[test]
    fn ram_pressure_requires_both_headrooms_to_recover() {
        let gib = 1 << 30;
        for sample in [(gib, 8 * gib), (8 * gib, gib)] {
            assert!(ram_pressure(false, Some(sample)));
        }
        assert!(!ram_pressure(false, Some((2 * gib, 2 * gib))));
        assert!(ram_pressure(true, Some((3 * gib, 3 * gib - 1))));
        assert!(!ram_pressure(true, Some((3 * gib, 3 * gib))));
        for previous in [true, false] {
            assert_eq!(ram_pressure(previous, None), previous);
        }
        assert_eq!(upload_spares(true, None, None, 0), 0);
        assert_eq!(upload_spares(true, None, None, 1), 1);
        assert_eq!(upload_spares(false, None, Some([0, 0, 100, 76]), 1), 0);
        assert_eq!(upload_spares(false, None, Some([0, 0, 100, 75]), 1), UPLOAD_LIMIT);
        assert_eq!(upload_spares(false, None, Some([0, 0, 0, 76]), 1), UPLOAD_LIMIT);
    }

    #[test]
    fn host_spares_trim_under_low_ram_excess_or_idle_timeout() {
        assert!(!trim_host_spare(true, false, Some(0), HOST_SPARE_IDLE_MS, true));
        assert!(trim_host_spare(true, true, Some(100), 100, false));
        assert!(trim_host_spare(true, true, None, 100, false));
        assert!(trim_host_spare(false, true, Some(100), 100, true));
        assert!(!trim_host_spare(false, true, None, HOST_SPARE_IDLE_MS, false));
        assert!(!trim_host_spare(false, true, Some(100), 100 + HOST_SPARE_IDLE_MS - 1, false));
        assert!(trim_host_spare(false, true, Some(100), 100 + HOST_SPARE_IDLE_MS, false));
    }

    #[test]
    fn only_over_budget_cards_use_the_short_spare_timeout() {
        use crate::cardmem::Figures;
        for budget in [7_u64 << 30, 16 << 30] {
            let f = Figures { budget, system: budget, used: 0 };
            assert_eq!(card_spare_idle_ms(Figures { used: f.target() - 1, ..f }), None);
            assert_eq!(card_spare_idle_ms(Figures { used: f.target(), ..f }), Some(SPARE_IDLE_MS));
            assert_eq!(card_spare_idle_ms(Figures { used: budget, ..f }), Some(SPARE_IDLE_MS));
            assert_eq!(card_spare_idle_ms(Figures { used: budget + 1, ..f }), Some(OVER_BUDGET_IDLE_MS));
        }
        assert_eq!(card_spare_idle_ms(Figures { budget: 0, system: 0, used: 1 }), None);
        // On <= 6656 MiB adapters, trim idle empty card spares after 1s once past placement_cap.
        let small = Figures { budget: 5226 << 20, system: 5226 << 20, used: 4000 << 20 };
        assert_eq!(card_spare_idle_ms_for(small, true, false), None);
        assert_eq!(card_spare_idle_ms_for(small, true, true), Some(OVER_BUDGET_IDLE_MS));
        assert_eq!(card_spare_idle_ms_for(small, false, true), None);
    }

    #[test]
    fn trim_requires_a_continuously_empty_spare_and_a_pool_that_can_grow() {
        for kind in [
            Kind::Card,
            Kind::Upload,
            Kind::ReadBack,
            Kind::Shared,
            Kind::CardTilesFixed,
            Kind::CardGeomTiles,
        ] {
            assert_eq!(CARD_KINDS.contains(&kind), kind.on_card());
        }
        for idle in [SPARE_IDLE_MS, OVER_BUDGET_IDLE_MS] {
            let cold = 1_000 + idle;
            let trim = |growth, empty, since, now| trim_card_spare(growth, empty, since, now, idle);
            assert!(!trim(Growth::Ready, true, None, 20_000));
            assert!(!trim(Growth::Ready, true, Some(1_000), 999));
            assert!(!trim(Growth::Ready, true, Some(1_000), cold - 1));
            assert!(trim(Growth::Ready, true, Some(1_000), cold));
            assert!(!trim(Growth::Ready, false, Some(1_000), cold));
            assert!(!trim(Growth::Ready, true, Some(cold), cold));
            assert!(!trim(Growth::Unsupported, true, Some(1_000), cold));
            assert!(!trim(Growth::RetryAfter(cold + 1), true, Some(1_000), cold));
            assert!(trim(Growth::RetryAfter(cold), true, Some(1_000), cold));
        }
    }

    #[test]
    fn fixed_chunks_have_small_card_heaps_of_their_own() {
        assert!(Kind::CardTilesFixed.on_card() && Kind::CardGeomTiles.on_card() && Kind::Card.on_card());
        assert!(!Kind::Upload.on_card() && !Kind::ReadBack.on_card() && !Kind::Shared.on_card());
        assert!(matches!(Kind::CardTilesFixed.place(), crate::hostmem::Place::Card));
        assert!(matches!(Kind::CardGeomTiles.place(), crate::hostmem::Place::Card));
        assert_eq!(Kind::CardGeomTiles as usize, KINDS - 1);
        assert_eq!(heap_size_of(Kind::CardTilesFixed), FIXED_TILE_HEAP);
        assert_eq!(heap_size_of(Kind::CardGeomTiles), GEOM_TILE_HEAP);
        assert_eq!(selected_heap_size(Kind::Card, heap_size, None), heap_size());
        // (LarpCity PR #5691: HEAP on a large card, SMALL_CARD_HEAP under 10 GiB, TINY_CARD_HEAP <= 6.5 GiB.)
        assert!(heap_size() == HEAP || heap_size() == SMALL_CARD_HEAP || heap_size() == TINY_CARD_HEAP);
        // The fixed chunks (a structure's 64 KiB tile, the positions' pool's 1 MiB) fit,
        // several of the largest to a heap.
        assert!(FIXED_TILE_HEAP < HEAP && FIXED_TILE_HEAP.is_multiple_of(STEP));
        assert!(FIXED_TILE_HEAP >= 4 * (1 << 20));
        assert!(GEOM_TILE_HEAP < HEAP && GEOM_TILE_HEAP.is_multiple_of(STEP));
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::CardTilesFixed);
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 64 << 10), Kind::CardTilesFixed);
        // Geometry's chunks keep the card's buffer heaps on >= 8 GB cards (or when unknown),
        // and route into dedicated 8 MiB heaps for <= 4 MiB chunks on <= 6656 MiB adapters.
        assert_eq!(fixed_kind_for(Kind::Card, crate::hostmem::Pool::Geometry, 4 << 20, 0), Kind::Card);
        assert_eq!(fixed_kind_for(Kind::Card, crate::hostmem::Pool::Geometry, 4 << 20, 8 << 30), Kind::Card);
        assert_eq!(fixed_kind_for(Kind::Card, crate::hostmem::Pool::Geometry, 4 << 20, TINY_CARD + 1), Kind::Card);
        assert_eq!(fixed_kind_for(Kind::Card, crate::hostmem::Pool::Geometry, 4 << 20, TINY_CARD), Kind::CardGeomTiles);
        assert_eq!(fixed_kind_for(Kind::Card, crate::hostmem::Pool::Geometry, 1 << 20, 6 << 30), Kind::CardGeomTiles);
        assert_eq!(fixed_kind_for(Kind::Card, crate::hostmem::Pool::Geometry, 8 << 20, 6 << 30), Kind::Card);
        assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 8 << 20), Kind::Card);
        assert_eq!(fixed_kind(Kind::Upload, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::Upload);
    }

    #[test]
    fn buffer_heap_override_preserves_placement_and_other_pools() {
        for automatic in [heap_size_for(0), heap_size_for(6 << 30), heap_size_for(12 << 30)] {
            for (raw, mb) in [(" 32 ", 32), ("64", 64), ("128", 128)] {
                let card = card_heap_override(raw);
                assert_eq!(card, Some(mb << 20));
                let size = selected_heap_size(Kind::Card, || panic!("no adapter query needed"), card);
                assert_eq!(size, mb << 20);
                assert!(size >= MOST && size.is_multiple_of(STEP));
                assert_eq!(selected_heap_size(Kind::CardTilesFixed, || unreachable!(), card), FIXED_TILE_HEAP);
                assert_eq!(selected_heap_size(Kind::CardGeomTiles, || unreachable!(), card), GEOM_TILE_HEAP);
                for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
                    assert_eq!(selected_heap_size(kind, || automatic, card), automatic);
                }
            }
        }
        assert_eq!(card_heap_override("32"), Some(MOST));
    }

    #[test]
    #[ignore = "requires a D3D12 device and a fresh process for the global heap pool"]
    fn card_heap_places_largest_buffer_and_reuses_its_space() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: create the default device with a live output slot.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12 device");
        let device = device.expect("device");
        let place = |bytes| {
            buffer(
                &device, Kind::Card, crate::hostmem::Pool::Geometry, bytes,
                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE,
            )
        };
        let snapshot = || {
            let pool = pool(Kind::Card);
            let mut heaps = pool.heaps.iter().flatten();
            let h = heaps.next().expect("one card heap");
            assert!(heaps.next().is_none());
            (h.heap.clone(), h.size, h.free_bytes, h.free.clone())
        };
        let size = heap_size_of(Kind::Card);
        let max_placed = MOST.min(size);
        eprintln!("card heap {} MiB, placement {} MiB", size >> 20, max_placed >> 20);
        assert!(place(max_placed + 1).is_none());
        let first = place(max_placed).expect("largest placed buffer");
        let occupied = snapshot();
        assert_eq!((occupied.1, occupied.2), (size, size - max_placed));
        if size == max_placed {
            assert!(occupied.3.is_empty());
        }
        drop(first);
        let free = snapshot();
        assert_eq!(free.2, size);
        assert_eq!(free.3, BTreeMap::from([(0, size)]));
        let second = place(max_placed).expect("reuse");
        assert_eq!(snapshot(), occupied);
        drop(second);
        assert_eq!(snapshot(), free);
    }

    #[test]
    fn unsafe_or_invalid_buffer_heap_sizes_keep_automatic_sizing() {
        for raw in ["", "0", "16", "31", "33", "129", "-32", "32MB", "18446744073709551616"] {
            let card = card_heap_override(raw);
            assert_eq!(card, None);
            for dedicated in [0, 6 << 30, 12 << 30] {
                let auto = heap_size_for(dedicated);
                assert_eq!(selected_heap_size(Kind::Card, || auto, card), auto);
            }
        }
    }

    #[test]
    fn small_upload_allocations_still_trigger_proactive_refill_when_room_is_low() {
        let empty = Pool { heaps: Vec::new(), growth: Growth::Ready };
        assert!(should_prefill_upload(true, Kind::Upload, &empty));
        assert!(!should_prefill_upload(false, Kind::Upload, &empty));
        assert!(!should_prefill_upload(true, Kind::Card, &empty));
        let cooling = Pool { heaps: Vec::new(), growth: Growth::RetryAfter(100) };
        assert!(!should_prefill_upload(true, Kind::Upload, &cooling));
    }

    #[test]
    fn small_cards_get_smaller_buffer_heaps_that_still_hold_the_largest_buffer() {
        // (LarpCity PR #5691 + 6 GB Wave C sizing.)
        assert_eq!(heap_size_for(6 << 30), TINY_CARD_HEAP);
        assert_eq!(heap_size_for(TINY_CARD), TINY_CARD_HEAP);
        assert_eq!(heap_size_for(TINY_CARD + 1), SMALL_CARD_HEAP);
        assert_eq!(heap_size_for(8 << 30), SMALL_CARD_HEAP);
        assert_eq!(heap_size_for(12 << 30), HEAP);
        assert_eq!(heap_size_for(0), HEAP);
        assert_eq!(TINY_CARD_HEAP, 16 << 20);
        assert_eq!(GEOM_TILE_HEAP, 4 << 20);
        assert!(TINY_CARD_HEAP >= 2 * (8 << 20));
        assert_eq!(TINY_CARD_HEAP % STEP, 0);
        assert!(SMALL_CARD_HEAP >= 2 * MOST);
        assert_eq!(SMALL_CARD_HEAP % STEP, 0);
    }

    #[test]
    fn small_upload_heap_does_not_prefill_a_second_heap_while_one_chunk_remains() {
        assert_eq!(upload_prefill_floor(SMALL_CARD_HEAP), MOST);
        assert_eq!(upload_prefill_floor(HEAP), 2 * MOST);

        let one_small_alloc = BTreeMap::from([(STEP, SMALL_CARD_HEAP - STEP)]);
        assert!(!needs_chunks([(SMALL_CARD_HEAP - STEP, &one_small_alloc)], SMALL_CARD_HEAP));
        assert!(needs_chunks([(SMALL_CARD_HEAP - STEP, &one_small_alloc)], HEAP));

        let half_used = BTreeMap::from([(MOST, MOST)]);
        assert!(!needs_chunks([(MOST, &half_used)], SMALL_CARD_HEAP));

        let below_one_chunk = BTreeMap::from([(MOST + STEP, MOST - STEP)]);
        assert!(needs_chunks([(MOST - STEP, &below_one_chunk)], SMALL_CARD_HEAP));

        let fragmented = BTreeMap::from([(0, 20 << 20), (32 << 20, 20 << 20)]);
        assert!(needs_chunks([(40 << 20, &fragmented)], SMALL_CARD_HEAP));

        let one_small_alloc_large_heap = BTreeMap::from([(STEP, HEAP - STEP)]);
        assert!(!needs_chunks([(HEAP - STEP, &one_small_alloc_large_heap)], HEAP));
        assert!(needs_chunks([(MOST, &half_used)], HEAP));

        // First `grow()` on a 64 MiB heap never triggers an immediate second prefill.
        for len in [STEP, MOST] {
            assert!(SMALL_CARD_HEAP.saturating_sub(len) >= upload_prefill_floor(SMALL_CARD_HEAP));
        }

        // 16 MiB tiny heaps use an 8 MiB chunk size so <= 8 MiB allocations don't loop-prefill.
        assert_eq!(upload_prefill_floor(TINY_CARD_HEAP), 8 << 20);
        assert_eq!(upload_chunk_size(TINY_CARD_HEAP), 8 << 20);
        let tiny_half = BTreeMap::from([(8 << 20, 8 << 20)]);
        assert!(!needs_chunks([(8 << 20, &tiny_half)], TINY_CARD_HEAP));
        let tiny_low = BTreeMap::from([(8 << 20, (8 << 20) - STEP)]);
        assert!(needs_chunks([((8 << 20) - STEP, &tiny_low)], TINY_CARD_HEAP));
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST.min(heap_size_of(kind)) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // Counted while `Piece` lives so `Piece::release` balances `hostmem` and
    // `COUNT[0]`/`COUNT[1]` even when attaching private data fails.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // Destroy the unpublished buffer before releasing `unknown` so
        // `Piece::release` cannot return `[at, at + len)` while `buffer` lives.
        drop(buffer);
        drop(unknown);
        return None;
    }
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let kind = fixed_kind(kind, pool, len);
    if len > heap_size_of(kind) {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// The kind a chunk of `len` bytes for `pool` asked of `kind` is taken from: the card's
/// chunks of ray tracing (the structures' and positions' pool's, `crate::sparse`, which never
/// move) go to heaps of their own of [`FIXED_TILE_HEAP`] (LarpCity #5692, `15e0c686`); on
/// `<= 6656 MiB` adapters (`TINY_CARD`), streamed geometry chunks (`<= 4 MiB`) go to dedicated
/// 8 MiB heaps ([`Kind::CardGeomTiles`]); the rest as asked.
fn fixed_kind_for(kind: Kind, pool: crate::hostmem::Pool, len: u64, dedicated: u64) -> Kind {
    match kind {
        Kind::Card if matches!(pool, crate::hostmem::Pool::RayTracing) && len <= FIXED_TILE_HEAP => {
            Kind::CardTilesFixed
        }
        Kind::Card
            if matches!(pool, crate::hostmem::Pool::Geometry)
                && len <= GEOM_TILE_MAX_CHUNK
                && dedicated != 0
                && dedicated <= TINY_CARD =>
        {
            Kind::CardGeomTiles
        }
        kind => kind,
    }
}

fn fixed_kind(kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Kind {
    let dedicated = crate::host::host().map_or(0, |h| h.adapter_memory());
    fixed_kind_for(kind, pool, len, dedicated)
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = POOLS
        .iter()
        .map(|p| p.lock().unwrap_or_else(|e| e.into_inner()).heaps.iter().flatten().count() as u64)
        .sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}
