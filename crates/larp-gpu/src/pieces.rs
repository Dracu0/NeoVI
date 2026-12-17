//! Buffers of streamed memory on the card: pieces of the layer's own
//! buffers, named by addresses of the layer's.
//!
//! **What the title does.** A buffer object (`rage_gpu_buffer`) holds its
//! CPU memory at +0x18 and the address the GPU reads at +0x38 (for bind & 4
//! a constant-view record made from it). The title's `gbuf_create_resource`
//! is the one writer of both for the buffers it creates and those placed in
//! a streamed resource; on the console the two are the same bytes. The
//! streaming allocator's arena (`crate::pager`) holds the system copy of
//! every streamed buffer: the bytes the loader read, final from the place
//! to the release (`crate::streamed`), and a vertex copy's bytes, written
//! at each of its fills.
//!
//! **What is done with it.** The front end replaces `gbuf_create_resource`
//! (`apps/larp` `pieces.rs`): a buffer whose memory lies in the arena
//! gets a piece here ([`make`]), its +0x18 stays the system copy and its
//! +0x38 is the piece's address, and the title's readers of +0x38 as a GPU
//! address (the root view setters, the ray-tracing geometry, its views and
//! resource objects, made from it by the title's own callers) name the
//! piece. Its readers of +0x18 as one are rewritten to read +0x38.
//!
//! - **The address.** A range the front end reserves beside the arena at
//!   start-up, by the same call, and never backs with memory ([`open`]): a
//!   piece's address is a number under the title's 40 bits, held wherever
//!   the title and the layer hold a title address (views, records, the
//!   raw-view directory), told apart by a range test ([`holds`]), and a CPU
//!   access through one faults at once. Each [`LARGE`] bytes of the range
//!   is a slot: a large buffer's, or one of an own buffer's.
//! - **The buffers.** Large buffers: buffers on the card of [`LARGE`]
//!   bytes (one raw-view section, `crate::memory`), which shaders may write
//!   (the compute graph's constants are written by programs), made as they
//!   are needed; pieces take their first [`LARGE`] - [`TAIL`] bytes, so a
//!   read rounded up past a piece at the end (a constant view's size to
//!   256, the packed indices' estimate) stays inside the buffer. A piece
//!   over half of one gets a committed buffer of its own, of its size and
//!   the tail.
//! - **A large buffer's memory** is where its pieces lie. The buffer is a
//!   reserved one (`crate::sparse`, class `Geometry`), its memory mapped in
//!   chunks of [`DEFAULT_CHUNK`] (or `LARP_SPARSE_CHUNK_KB`): a piece holds the chunks it lies on from its
//!   making until its space is free again, and a chunk no piece holds is
//!   unmapped after the reserved buffers' idle time. So the card holds the
//!   pieces' bytes on [`DEFAULT_CHUNK`], not [`LARGE`] bytes a buffer: a drive as a
//!   Series S had 611 MB of pieces in four large buffers, 1,024 MB. Pieces
//!   are placed first fit, which keeps them low and the chunks few. Where
//!   the host cannot do it (`crate::sparse` has from which tier and why)
//!   the buffer is committed whole.
//! - **A piece** is a range of one: on 256 bytes (a constant view's
//!   alignment), its length the buffer's count times stride rounded up to
//!   256. Free space per large buffer: a first-fit list in 256-byte units.
//! - **Bytes up.** At the making the system copy's bytes are read into
//!   upload memory on the making thread (a placed buffer's are final then);
//!   a vertex copy's go up again at each fill ([`filled`]). The copies go
//!   to the copy queue ahead of the next host submission, which runs behind
//!   them (`Host::pieces_send`, [`take`]). Upload bytes waiting are bounded
//!   ([`MOST`]): a making past the bound waits for a submission to take
//!   them, at most a second. The table's lock protects the table: upload
//!   memory is made with no lock held and installed under the lock
//!   afterwards ([`upload`]).
//! - **A piece lives as long as its buffer object.** It is made where the
//!   title makes the object's resource (`gbuf_create_resource`) and
//!   released where the title ends it: `gbuf_release`, which every buffer
//!   class's destructor reaches while the object has memory or a resource,
//!   and which the title also calls on an object it will make again
//!   ([`ended`], told by the front end's detour). Some placed objects the
//!   title never ends: their headers are file data in a chunk, gone when
//!   the chunk is used again.
//!   Those are released
//!   with the system copy: every piece whose system range meets memory the
//!   streaming allocator takes back, a block or a small page's slots
//!   (`crate::pager`, [`released`]), whatever the memory was handed out
//!   for. A released piece's space, and an own buffer's slots, are free
//!   again once the host submissions started before the release have
//!   finished. The title releases memory and waits for no GPU work, and
//!   nothing of its ties a release to the lists that name the buffer:
//!   a list it recorded before a release and sends after the rest reads
//!   what the space holds by then, as the console's card reads memory the
//!   title has freed.
//! - **Several buffer objects over the same bytes.** The title makes more
//!   than one buffer object over one range, or over a part of another's (a
//!   geometry's vertex buffer and its meshlet descriptors' buffers; the
//!   instance lists of map data, each a part of the data another object
//!   holds). Each object has a piece of its own, with the bytes as they
//!   are at its making: nothing is concluded from two objects' addresses
//!   meeting, as nothing tells whether the earlier one is still the
//!   title's. The title's CPU code writes no placed buffer's bytes after
//!   the load, so the copies are equal; a program's write through one
//!   object is not seen through another (the compute graph's constants,
//!   the one place the title does that, name their source's piece:
//!   [`alias_source`]). The makings over bytes a live piece has are
//!   counted, with those bytes.
//! - **Found** by address (a bind; the layer's reads, [`system`]), by
//!   system range (the release, the fills) and by buffer object (the
//!   compute graph's constants, [`alias_source`]).
//!
//! **A bind.** Each large or own buffer has one host copy object
//! (`Shadow::pieces`), owned (the card's memory is the only holder) and
//! never refreshed; `crate::shadow` `found` answers an address in the range
//! with it ([`answer`]) before anything else, so every path that reaches
//! the card through a title address serves pieces with no change. Shader
//! writes declared into one mark the piece ([`gpu_written`]): it is the
//! GPU's from then on, and nothing is copied back.
//!
//! **Where the layer itself reads or writes memory at an address it was
//! given**, a piece's address is not memory. A read goes to the piece's
//! system copy ([`readable`]), counted when a program was declared to
//! write the piece; a write is refused and counted ([`refused`]); none is
//! expected. A copy to or from a piece is made on the card (`crate::list`
//! `copy_owned`).
//!
//! Diagnostics builds count it in the frame lines ([`report`]), with the
//! title's premises the design rests on.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

/// A large buffer's bytes, and a slot of the address range.
pub(crate) const LARGE: u64 = 256 << 20;
/// The bytes at the end of every buffer no piece takes.
const TAIL: u64 = 1 << 20;
/// A piece's alignment and unit.
const UNIT: u64 = 256;
/// The units of a large buffer pieces may take.
const UNITS: u32 = ((LARGE - TAIL) / UNIT) as u32;
/// A piece over this many bytes gets a buffer of its own.
const OWN: u64 = LARGE / 2;
/// Default bytes of a large buffer that get their memory together: large enough
/// that the pieces made and released each frame map and unmap few of them
/// (a mapping is an operation on the graphics queue, which the copy queue
/// then waits for: `Host::copies_behind_tiles`), small against what a
/// buffer holds. Override for benchmarking with `LARP_SPARSE_CHUNK_KB`
/// (power of 2, `64..=262144`).
const DEFAULT_CHUNK: u64 = 4 << 20;
/// Compact sparse geometry chunk size on `<= 6656 MiB` (~6.5 GiB) adapters
/// to reduce stranded card heap memory without affecting `>= 8 GB` cards.
const SMALL_VRAM_CHUNK: u64 = 2 << 20;
const SMALL_VRAM_THRESHOLD: u64 = 6656 << 20;
const MIN_CHUNK_KB: u64 = 64;
const MAX_CHUNK_KB: u64 = LARGE >> 10;
const _: () = assert!(LARGE % DEFAULT_CHUNK == 0 && DEFAULT_CHUNK % UNIT == 0);
const _: () = assert!(LARGE % SMALL_VRAM_CHUNK == 0 && SMALL_VRAM_CHUNK % UNIT == 0);

fn default_chunk_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated <= SMALL_VRAM_THRESHOLD {
        SMALL_VRAM_CHUNK
    } else {
        DEFAULT_CHUNK
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChunkGeometry {
    bytes: u64,
    units: u32,
    count: usize,
    words: usize,
}

impl ChunkGeometry {
    const fn from_bytes(bytes: u64) -> Self {
        let units = (bytes / UNIT) as u32;
        let count = (LARGE / bytes) as usize;
        Self {
            bytes,
            units,
            count,
            words: count.div_ceil(64),
        }
    }
}

fn parse_sparse_chunk_kb(raw: Option<&str>) -> Option<u64> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return Some(DEFAULT_CHUNK);
    }
    let kb = raw.parse::<u64>().ok()?;
    if !kb.is_power_of_two() || !(MIN_CHUNK_KB..=MAX_CHUNK_KB).contains(&kb) {
        return None;
    }
    let bytes = kb << 10;
    (LARGE % bytes == 0 && bytes % UNIT == 0).then_some(bytes)
}

fn chunk_geometry() -> ChunkGeometry {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&bytes) = BYTES.get() {
        return ChunkGeometry::from_bytes(bytes);
    }
    let env_val = std::env::var("LARP_SPARSE_CHUNK_KB").ok();
    let Some(host) = crate::host::host() else {
        let bytes = env_val
            .as_deref()
            .and_then(|raw| parse_sparse_chunk_kb(Some(raw)))
            .unwrap_or(DEFAULT_CHUNK);
        return ChunkGeometry::from_bytes(bytes);
    };
    let default_bytes = default_chunk_for(host.adapter_memory());
    let bytes = *BYTES.get_or_init(|| match env_val {
        None => {
            if default_bytes != DEFAULT_CHUNK {
                tracing::info!(
                    chunk_kib = default_bytes >> 10,
                    "pieces: using compact sparse geometry chunk size for <= 6.5 GiB adapter"
                );
            }
            default_bytes
        }
        Some(raw) => {
            if raw.trim().is_empty() {
                default_bytes
            } else {
                match parse_sparse_chunk_kb(Some(&raw)) {
                    Some(bytes) => {
                        if bytes != default_bytes {
                            tracing::info!(
                                chunk_kib = bytes >> 10,
                                "pieces: sparse chunk size overridden (LARP_SPARSE_CHUNK_KB)"
                            );
                        }
                        bytes
                    }
                    None => {
                        tracing::warn!(
                            value = %raw,
                            min_kib = MIN_CHUNK_KB,
                            max_kib = MAX_CHUNK_KB,
                            default_kib = default_bytes >> 10,
                            "pieces: ignoring invalid LARP_SPARSE_CHUNK_KB (expected power of 2 in range)"
                        );
                        default_bytes
                    }
                }
            }
        }
    });
    ChunkGeometry::from_bytes(bytes)
}
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const UPLOAD: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// The most upload bytes that wait for a submission before a making waits.
const MOST: u64 = 256 << 20;
/// The arena's bytes one entry of the index by system copy stands for.
const REACH: usize = 1 << 16;

/// The reserved range: start and length (0 before [`open`]).
static RANGE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The address range `[base, base + len)` was reserved for pieces (by the
/// front end, beside the arena, before the title runs).
pub fn open(base: usize, len: usize) {
    let slots = len as u64 / LARGE;
    RANGE[0].store(base as u64, Relaxed);
    RANGE[1].store(slots * LARGE, Relaxed);
    *SHADOWS.write().unwrap_or_else(|e| e.into_inner()) = vec![None; slots as usize];
    SHADOWS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", slots * LARGE),
        slots,
        "pieces: buffers of streamed memory are named by addresses in this range"
    );
}

/// The address range could not be reserved: no buffer gets a piece (said).
pub fn not_reserved(len: usize) {
    tracing::warn!(
        len = format_args!("{len:#x}"),
        "pieces: their address range could not be reserved; streamed buffers are served from title memory"
    );
}

/// Whether `[at, at + len)` starts in the range of pieces' addresses.
#[inline]
pub fn holds(at: u64, len: u64) -> bool {
    let _ = len;
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    at.wrapping_sub(base) < size
}

/// Whether `[start, end)` overlaps the range of pieces' addresses (clancy cfb21b3).
#[inline]
pub(crate) fn meets(start: u64, end: u64) -> bool {
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    size != 0 && start < end && end > base && start < base.saturating_add(size)
}

/// The classes of buffer objects a piece is counted by: the vtables of a
/// buffer placed in a streamed resource (`gbuf_place_from_resource`) and of
/// a vertex buffer (`gbuf_vertex_buffer_create`; in the arena, a vertex
/// copy's). Set by the front end before the title runs.
static CLASSES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub fn classes(placed: usize, vertex: usize) {
    CLASSES[0].store(placed, Relaxed);
    CLASSES[1].store(vertex, Relaxed);
}

/// A piece's kind, by its buffer object's class; for the report only.
/// The class of placed buffers is also that of the title's plain buffer
/// objects whose bind has no vertex, index or constant bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Placed = 0,
    VertexCopy = 1,
    Other = 2,
}

#[cfg(feature = "diagnostics")]
const KINDS: [&str; 3] = ["placed", "vertex copy", "other"];

fn kind_of(vtable: usize) -> Kind {
    if vtable != 0 && vtable == CLASSES[0].load(Relaxed) {
        Kind::Placed
    } else if vtable != 0 && vtable == CLASSES[1].load(Relaxed) {
        Kind::VertexCopy
    } else {
        Kind::Other
    }
}

struct Piece {
    /// Which making this is (a copy queued for an older one is dropped).
    id: u64,
    /// The slot of its buffer, its offset there and its bytes (on 256).
    slot: u32,
    offset: u64,
    len: u64,
    /// The system copy: the buffer object's memory, and the bytes it uses
    /// (count x stride).
    system: usize,
    used: usize,
    object: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: Kind,
    /// A program was declared to write it.
    written: bool,
    /// The chunks of its buffer it lies on, where the buffer is a reserved
    /// one: they keep their memory while this is held.
    span: Option<crate::sparse::Span>,
    /// A bind was answered from it (diagnostics).
    #[cfg(feature = "diagnostics")]
    bound: bool,
}

impl Piece {
    fn meets(&self, a: usize, b: usize) -> bool {
        self.system < b && a < self.system + self.used.max(1)
    }
}

/// A buffer of pieces: a large one (its free units) or one of its own.
struct Buffer {
    resource: ID3D12Resource,
    /// The slots it takes.
    slots: u32,
    /// A large buffer's free units: first unit → units, apart.
    free: Option<BTreeMap<u32, u32>>,
    /// A large buffer that is a reserved one: its memory follows its
    /// pieces' spans.
    sparse: Option<Arc<crate::sparse::Sparse>>,
    /// Live or resting piece count holding each sparse chunk of a large buffer,
    /// mirrored into `mapped_chunks` for fast chunk-aware placement checks.
    /// Empty for own buffers.
    chunk_holders: Box<[u32]>,
    mapped_chunks: Box<[u64]>,
    chunk_units: u32,
}

impl Buffer {
    fn add_holders(&mut self, first: u32, n: u32) {
        if n == 0 || self.chunk_holders.is_empty() {
            return;
        }
        let c0 = (first / self.chunk_units) as usize;
        let c1 = ((first + n - 1) / self.chunk_units) as usize;
        for c in c0..=c1 {
            if self.chunk_holders[c] == 0 {
                self.mapped_chunks[c / 64] |= 1u64 << (c % 64);
            }
            self.chunk_holders[c] = self.chunk_holders[c].saturating_add(1);
        }
    }

    fn remove_holders(&mut self, first: u32, n: u32) {
        if n == 0 || self.chunk_holders.is_empty() {
            return;
        }
        let c0 = (first / self.chunk_units) as usize;
        let c1 = ((first + n - 1) / self.chunk_units) as usize;
        for c in c0..=c1 {
            self.chunk_holders[c] = self.chunk_holders[c].saturating_sub(1);
            if self.chunk_holders[c] == 0 {
                self.mapped_chunks[c / 64] &= !(1u64 << (c % 64));
            }
        }
    }
}

/// What waits for the submissions started at a release to finish.
enum Rest {
    /// Units of a large buffer, with the chunks the piece held: a list
    /// started before the release may still read them.
    Units(u32, u32, u32, Option<crate::sparse::Span>),
    /// An own buffer's slots.
    Own(u32),
}

struct QueuedCopy {
    copy: crate::host::CopyUp,
    arena: Option<usize>,
    pin: Option<crate::staging::Pin>,
}

/// A queued copy handed out at submission ([`take`]).
pub(crate) struct TakenCopy {
    /// Copy parameters (destination resource, upload source, offset, length).
    pub(crate) copy: crate::host::CopyUp,
    /// Whether `copy.from` is a dedicated upload buffer to retire after copy.
    pub(crate) own_upload: bool,
}

struct State {
    /// By first slot.
    buffers: BTreeMap<u32, Buffer>,
    /// Slots taken, by any buffer.
    taken: Vec<bool>,
    /// By address.
    pieces: BTreeMap<u64, Piece>,
    /// By each [`REACH`] bytes of the arena its system copy meets (pieces'
    /// system ranges may meet each other's).
    by_system: HashMap<usize, Vec<u64>>,
    /// A buffer object's piece.
    by_object: HashMap<usize, u64>,
    resting: VecDeque<(u64, Rest)>,
    /// Copies waiting for the next submission, and their bytes.
    copies: Vec<QueuedCopy>,
    bytes: u64,
    uploads: crate::staging::PinnedStaging,
    next_id: u64,
    large_made: u64,
    own_made: u64,
}
// SAFETY: D3D12 objects are free-threaded; the upload mapping is written
// only by the thread that cut its range.
unsafe impl Send for State {}

impl Default for State {
    fn default() -> Self {
        Self {
            buffers: BTreeMap::new(),
            taken: Vec::new(),
            pieces: BTreeMap::new(),
            by_system: HashMap::new(),
            by_object: HashMap::new(),
            resting: VecDeque::new(),
            copies: Vec::new(),
            bytes: 0,
            uploads: crate::staging::PinnedStaging::new(
                UPLOAD,
                OWN_UPLOAD,
                16,
                true,
                "the pieces' upload memory",
                |_, _| {},
                Some(&UPLOAD_STATS),
            ),
            next_id: 0,
            large_made: 0,
            own_made: 0,
        }
    }
}

static UPLOAD_STATS: crate::staging::UploadStats = crate::staging::UploadStats::new();
static UPLOAD_REPORT: crate::staging::UploadReport = crate::staging::UploadReport::new(&UPLOAD_STATS);

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Signalled when a submission took what waited.
static DRAINED: Condvar = Condvar::new();

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The host copy object of each slot (an own buffer's in each of its
/// slots), read at every bind without the state's lock.
static SHADOWS: RwLock<Vec<Option<Arc<Shadow>>>> = RwLock::new(Vec::new());
/// Monotonic generation bumped under `SHADOWS.write()` whenever a slot changes.
/// Lets hot-path readers keep a thread-local `Rc<Arc<Shadow>>` cache with zero
/// `RwLock` and zero atomic `Arc` refcount traffic across worker threads.
static SHADOWS_GEN: AtomicU64 = AtomicU64::new(1);

fn slot_of(address: u64) -> u32 {
    ((address - RANGE[0].load(Relaxed)) / LARGE) as u32
}

fn slot_address(slot: u32) -> u64 {
    RANGE[0].load(Relaxed) + u64::from(slot) * LARGE
}

/// Resources retired by [`State::settle_at`] to be dropped outside `STATE`
/// and `SHADOWS` (dropping spans/sparse buffers locks `crate::sparse`).
#[derive(Default)]
struct Retired {
    spans: Vec<crate::sparse::Span>,
    shadows: Vec<Arc<Shadow>>,
    buffers: Vec<Buffer>,
}

fn is_fully_free(free: &BTreeMap<u32, u32>) -> bool {
    free.len() == 1 && free.get(&0) == Some(&UNITS)
}

/// Returns empty large buffer slots safe to evict (all units free and no
/// remaining `Rest::Units` in `resting`), keeping at most `keep`
/// lowest-numbered idle large buffers.
fn evictable_large_slots<'a>(
    buffers: impl IntoIterator<Item = (&'a u32, Option<&'a BTreeMap<u32, u32>>)>,
    resting: &VecDeque<(u64, Rest)>,
    keep: usize,
) -> Vec<u32> {
    buffers
        .into_iter()
        .filter(|&(slot, free)| {
            free.is_some_and(is_fully_free)
                && !resting.iter().any(|(_, r)| matches!(r, Rest::Units(s, ..) if s == slot))
        })
        .map(|(&slot, _)| slot)
        .skip(keep)
        .collect()
}

impl State {
    /// The piece holding `address`.
    fn at(&self, address: u64) -> Option<(&u64, &Piece)> {
        self.pieces.range(..=address).next_back().filter(|(a, p)| address < **a + p.len.max(UNIT))
    }

    /// Live pieces whose system range meets `[a, b)`, by address.
    fn meeting(&self, a: usize, b: usize) -> Vec<u64> {
        let mut found = Vec::new();
        for part in a / REACH..=(b.max(a + 1) - 1) / REACH {
            let Some(there) = self.by_system.get(&part) else { continue };
            found.extend(there.iter().copied().filter(|address| self.pieces.get(address).is_some_and(|p| p.meets(a, b))));
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// What waited for submissions that have now finished is free again.
    /// Drop the returned [`Retired`] after releasing `STATE`.
    #[must_use]
    fn settle(&mut self) -> Retired {
        self.settle_at(crate::host::submissions().1, crate::cardmem::under_pressure())
    }

    #[must_use]
    fn settle_at(&mut self, finished: u64, under_pressure: bool) -> Retired {
        let mut retired = Retired::default();
        let mut to_clear = Vec::new();
        let mut settled_units = false;
        while self.resting.front().is_some_and(|r| r.0 <= finished) {
            let Some((_, rest)) = self.resting.pop_front() else { break };
            add(SETTLED, 1);
            match rest {
                Rest::Units(slot, first, n, span) => {
                    if let Some(b) = self.buffers.get_mut(&slot)
                        && let Some(free) = b.free.as_mut()
                    {
                        give(free, first, n);
                        b.remove_holders(first, n);
                        settled_units = true;
                    }
                    if let Some(span) = span {
                        retired.spans.push(span);
                    }
                }
                Rest::Own(slot) => {
                    if let Some(b) = self.buffers.remove(&slot) {
                        to_clear.push((slot, b.slots));
                        retired.buffers.push(b);
                    }
                }
            }
        }
        if !self.buffers.is_empty() && (settled_units || under_pressure) {
            let keep = usize::from(!under_pressure);
            let evict = evictable_large_slots(
                self.buffers.iter().map(|(slot, b)| (slot, b.free.as_ref())),
                &self.resting,
                keep,
            );
            for slot in evict {
                debug_assert!(!self.pieces.values().any(|p| p.slot == slot));
                if let Some(b) = self.buffers.remove(&slot) {
                    debug_assert!(b.mapped_chunks.iter().all(|&w| w == 0));
                    to_clear.push((slot, b.slots));
                    retired.buffers.push(b);
                }
            }
        }
        if !to_clear.is_empty() {
            let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
            for (slot, slots) in to_clear {
                for s in slot..slot + slots {
                    if let Some(t) = self.taken.get_mut(s as usize) {
                        *t = false;
                    }
                    if let Some(e) = shadows.get_mut(s as usize)
                        && let Some(shadow) = e.take()
                    {
                        retired.shadows.push(shadow);
                    }
                }
                // Views staged there answer no more.
                let start = slot_address(slot);
                crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
            }
            SHADOWS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        retired
    }

    /// The first run of `n` free slots.
    fn free_slots(&self, n: u32) -> Option<u32> {
        let mut run = 0;
        for (i, &t) in self.taken.iter().enumerate() {
            run = if t { 0 } else { run + 1 };
            if run == n {
                return Some(i as u32 + 1 - n);
            }
        }
        None
    }

    /// A buffer of `slots` slots, `size` bytes, its host copy over its
    /// slots' addresses; `large` with all its units free.
    fn new_buffer(&mut self, slots: u32, size: u64, large: bool) -> Option<u32> {
        if self.taken.is_empty() {
            self.taken = vec![false; (RANGE[1].load(Relaxed) / LARGE) as usize];
        }
        let Some(slot) = self.free_slots(slots) else {
            add(NO_SLOT, 1);
            said_once(&SAID_SLOTS, "pieces: their address range is full; buffers made from now on are served from title memory (said once; counted)");
            return None;
        };
        let host = crate::host::host()?;
        let geom = chunk_geometry();
        // A large buffer is a reserved one where the host can (module
        // comment): in the common state, as a committed one is.
        let sparse = if large {
            let sparse = crate::sparse::Sparse::new(
                size,
                geom.bytes,
                windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                crate::sparse::Class::Geometry,
            );
            if sparse.is_none() {
                crate::sparse::whole(crate::sparse::Class::Geometry);
            }
            sparse
        } else {
            None
        };
        let resource = match &sparse {
            Some(s) => {
                crate::host::note_buffer("streamed geometry's pieces, reserved", s.resource(), size);
                Some(s.resource().clone())
            }
            None => host.uav_buffer(crate::hostmem::Pool::Geometry, size),
        };
        let Some(resource) = resource else {
            add(NO_BUFFER, 1);
            said_once(&SAID_BUFFER, "pieces: no buffer on the card for more pieces; buffers made from now on are served from title memory (said once; counted)");
            return None;
        };
        let start = slot_address(slot);
        crate::host::name(&resource, || {
            format!("pieces {start:#x}+{size:#x}, {}", if large { "large" } else { "a piece's own" })
        });
        let shadow = Arc::new(Shadow::pieces(resource.clone(), start, size));
        {
            let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
            for s in slot..slot + slots {
                self.taken[s as usize] = true;
                if let Some(e) = shadows.get_mut(s as usize) {
                    *e = Some(shadow.clone());
                }
            }
            SHADOWS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
        }
        let free = large.then(|| BTreeMap::from([(0, UNITS)]));
        let (chunk_holders, mapped_chunks, chunk_units) = if large {
            (
                vec![0u32; geom.count].into_boxed_slice(),
                vec![0u64; geom.words].into_boxed_slice(),
                geom.units,
            )
        } else {
            (Box::default(), Box::default(), 0)
        };
        self.buffers.insert(
            slot,
            Buffer {
                resource,
                slots,
                free,
                sparse,
                chunk_holders,
                mapped_chunks,
                chunk_units,
            },
        );
        if large {
            self.large_made += 1;
            add(LARGE_MADE, 1);
        } else {
            self.own_made += 1;
            add(OWN_MADE, 1);
        }
        Some(slot)
    }

    /// Room for a piece of `len` bytes: its slot and offset, and the chunks
    /// it holds of a reserved buffer. `None` too (counted with no buffer)
    /// where the card has no memory for a chunk it needs.
    fn room(&mut self, len: u64) -> Option<(u32, u64, Option<crate::sparse::Span>)> {
        if len > OWN {
            let size = (len + TAIL).next_multiple_of(1 << 16);
            let slot = self.new_buffer(size.div_ceil(LARGE) as u32, size, false)?;
            return Some((slot, 0, None));
        }
        let n = (len / UNIT) as u32;
        let mut best: Option<(u32, UnitFit)> = None;
        for (&slot, b) in &self.buffers {
            let Some(free) = b.free.as_ref() else { continue };
            let mapped = b.sparse.is_some().then_some(b.mapped_chunks.as_ref());
            let Some(fit) = find_units_mapped(free, n, mapped, b.chunk_units) else { continue };
            if best.is_none_or(|(_, cur)| fit.rank() < cur.rank()) {
                best = Some((slot, fit));
                if fit.new_chunks == 0 && fit.fit_len == n {
                    break;
                }
            }
        }
        let (slot, first) = match best {
            Some((slot, fit)) => {
                let free = self.buffers.get_mut(&slot)?.free.as_mut()?;
                take_range(free, fit.run_start, fit.pos, n);
                (slot, fit.pos)
            }
            None => {
                let slot = self.new_buffer(1, LARGE, true)?;
                let free = self.buffers.get_mut(&slot)?.free.as_mut()?;
                let first = take_units(free, n)?;
                (slot, first)
            }
        };
        let offset = u64::from(first) * UNIT;
        let b = self.buffers.get_mut(&slot)?;
        let span = match &b.sparse {
            Some(sparse) => match sparse.span(offset, len) {
                Some(span) => Some(span),
                None => {
                    if let Some(free) = b.free.as_mut() {
                        give(free, first, n);
                    }
                    add(NO_BUFFER, 1);
                    return None;
                }
            },
            None => None,
        };
        b.add_holders(first, n);
        Some((slot, offset, span))
    }

    /// The piece at `address` is released: its space rests until the
    /// submissions started now have finished, and the staged views' entries
    /// of the views the title made of it end
    /// (`crate::descriptor::stage::left`).
    fn release(&mut self, address: u64) {
        let Some(p) = self.pieces.remove(&address) else { return };
        crate::descriptor::stage::left(address, address + p.len.max(1));
        for part in p.system / REACH..=(p.system + p.used.max(1) - 1) / REACH {
            if let Some(there) = self.by_system.get_mut(&part) {
                there.retain(|&a| a != address);
                if there.is_empty() {
                    self.by_system.remove(&part);
                }
            }
        }
        if self.by_object.get(&p.object) == Some(&address) {
            self.by_object.remove(&p.object);
        }
        let started = crate::host::submissions().0;
        let own = self.buffers.get(&p.slot).is_some_and(|b| b.free.is_none());
        let rest = if own { Rest::Own(p.slot) } else { Rest::Units(p.slot, (p.offset / UNIT) as u32, (p.len / UNIT) as u32, p.span) };
        self.resting.push_back((started, rest));
    }

}

/// `len` bytes of upload memory: the cut from the ring, or a buffer of its
/// own over [`OWN_UPLOAD`]. `STATE` protects the table only: memory to be
/// made is created outside `STATE` and installed under `STATE` afterwards,
/// dropping any redundant allocation outside `STATE`.
fn upload(len: u64) -> Option<crate::staging::PinnedCut> {
    let finished = crate::host::finished();
    let want = {
        let mut g = state();
        match g.get_or_insert_with(State::default).uploads.cut(len, finished) {
            Ok(cut) => return Some(cut),
            Err(want) => want,
        }
    };
    let made = want.make()?;
    let finished = crate::host::finished();
    let mut g = state();
    let (cut, spare) = match g
        .get_or_insert_with(State::default)
        .uploads
        .cut_with(len, made, finished)
    {
        Ok(res) => res,
        Err(rejected) => {
            drop(g);
            drop(rejected);
            return None;
        }
    };
    drop(g);
    drop(spare);
    Some(cut)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UnitFit {
    run_start: u32,
    pos: u32,
    new_chunks: u32,
    fit_len: u32,
}

impl UnitFit {
    fn rank(self) -> (u32, u32, u32) {
        (self.new_chunks, self.fit_len, self.pos)
    }
}

fn word_range_mask(lo_bit: u32, hi_bit: u32) -> u64 {
    debug_assert!(lo_bit <= hi_bit && hi_bit < 64);
    let count = hi_bit - lo_bit + 1;
    let bits = if count >= 64 { u64::MAX } else { (1u64 << count) - 1 };
    bits << lo_bit
}

fn count_unmapped_chunks(mapped: &[u64], first: u32, n: u32, chunk_units: u32) -> u32 {
    debug_assert!(n > 0);
    let c0 = (first / chunk_units) as usize;
    let c1 = ((first + n - 1) / chunk_units) as usize;
    let mut new_chunks = 0u32;
    for w in (c0 / 64)..=(c1 / 64) {
        let lo = if w == c0 / 64 { (c0 % 64) as u32 } else { 0 };
        let hi = if w == c1 / 64 { (c1 % 64) as u32 } else { 63 };
        let mask = word_range_mask(lo, hi);
        new_chunks += (mask & !mapped[w]).count_ones();
    }
    new_chunks
}

/// Finds the best placement for `n` units in `free`, strongly preferring
/// contiguous sub-runs wholly inside already-mapped sparse chunks
/// (`new_chunks == 0`) with best-fit packing before touching unmapped chunks.
/// `mapped == None` treats the whole buffer as mapped (non-sparse fallback).
fn find_units_mapped(
    free: &BTreeMap<u32, u32>,
    n: u32,
    mapped: Option<&[u64]>,
    chunk_units: u32,
) -> Option<UnitFit> {
    if n == 0 {
        return None;
    }
    let Some(mapped) = mapped else {
        let mut best: Option<UnitFit> = None;
        for (&start, &len) in free {
            if len < n {
                continue;
            }
            let cand = UnitFit {
                run_start: start,
                pos: start,
                new_chunks: 0,
                fit_len: len,
            };
            if best.is_none_or(|cur| cand.rank() < cur.rank()) {
                best = Some(cand);
                if len == n {
                    return best;
                }
            }
        }
        return best;
    };
    let mut best: Option<UnitFit> = None;
    for (&start, &len) in free {
        if len < n {
            continue;
        }
        let end = start + len;
        let c_first = (start / chunk_units) as usize;
        let c_last = ((end - 1) / chunk_units) as usize;
        debug_assert!(c_last / 64 < mapped.len());
        let mut open: Option<(usize, usize)> = None;
        let mut eval_span = |c_lo: usize, c_hi: usize| {
            let sub_start = start.max((c_lo as u32) * chunk_units);
            let sub_end = end.min((c_hi as u32) * chunk_units);
            let sub_len = sub_end.saturating_sub(sub_start);
            if sub_len >= n {
                let cand = UnitFit {
                    run_start: start,
                    pos: sub_start,
                    new_chunks: 0,
                    fit_len: sub_len,
                };
                if best.is_none_or(|cur| cand.rank() < cur.rank()) {
                    best = Some(cand);
                }
            }
        };
        for w in (c_first / 64)..=(c_last / 64) {
            let lo = if w == c_first / 64 { (c_first % 64) as u32 } else { 0 };
            let hi = if w == c_last / 64 { (c_last % 64) as u32 } else { 63 };
            let mut bits = mapped[w] & word_range_mask(lo, hi);
            while bits != 0 {
                let bit_lo = bits.trailing_zeros();
                let span_chunks = (bits >> bit_lo).trailing_ones();
                let seg_lo = w * 64 + bit_lo as usize;
                let seg_hi = seg_lo + span_chunks as usize;
                match open {
                    Some((o_lo, o_hi)) if seg_lo == o_hi => open = Some((o_lo, seg_hi)),
                    Some((o_lo, o_hi)) => {
                        eval_span(o_lo, o_hi);
                        open = Some((seg_lo, seg_hi));
                    }
                    None => open = Some((seg_lo, seg_hi)),
                }
                bits &= !word_range_mask(bit_lo, bit_lo + span_chunks - 1);
            }
        }
        if let Some((o_lo, o_hi)) = open {
            eval_span(o_lo, o_hi);
        }
        if best.is_some_and(|cur| cur.new_chunks == 0 && cur.fit_len == n) {
            return best;
        }
        // Only evaluate unmapped-chunk fallback if no mapped placement exists yet.
        // Also check the next chunk boundary inside the run when it fits, to avoid
        // straddling an unmapped leading partial chunk.
        if best.is_none_or(|cur| cur.new_chunks > 0) {
            let mut consider = |pos: u32| {
                let new_chunks = count_unmapped_chunks(mapped, pos, n, chunk_units);
                let cand = UnitFit {
                    run_start: start,
                    pos,
                    new_chunks,
                    fit_len: len,
                };
                if best.is_none_or(|cur| cand.rank() < cur.rank()) {
                    best = Some(cand);
                }
            };
            consider(start);
            let aligned = start.next_multiple_of(chunk_units);
            if aligned > start && aligned.saturating_add(n) <= end {
                consider(aligned);
            }
        }
    }
    best
}

/// Removes `[pos, pos + n)` from the free run beginning at `run_start`.
fn take_range(free: &mut BTreeMap<u32, u32>, run_start: u32, pos: u32, n: u32) {
    let Some(len) = free.remove(&run_start) else { return };
    debug_assert!(pos >= run_start && pos + n <= run_start + len);
    if pos > run_start {
        free.insert(run_start, pos - run_start);
    }
    let after = pos + n;
    let end = run_start + len;
    if after < end {
        free.insert(after, end - after);
    }
}

/// `n` units from the first free run that has them (used for fresh buffers).
fn take_units(free: &mut BTreeMap<u32, u32>, n: u32) -> Option<u32> {
    let (&first, &_len) = free.iter().find(|&(_, &len)| len >= n)?;
    take_range(free, first, first, n);
    Some(first)
}

/// Units `[first, first + n)` free again, joined with their neighbours.
fn give(free: &mut BTreeMap<u32, u32>, mut first: u32, mut n: u32) {
    if let Some((&a, &len)) = free.range(..first).next_back()
        && a + len == first
    {
        free.remove(&a);
        first = a;
        n += len;
    }
    if let Some(&len) = free.get(&(first + n)) {
        free.remove(&(first + n));
        n += len;
    }
    free.insert(first, n);
}

static SAID_SLOTS: std::sync::Once = std::sync::Once::new();
static SAID_BUFFER: std::sync::Once = std::sync::Once::new();
static SAID_UPLOAD: std::sync::Once = std::sync::Once::new();

fn said_once(once: &'static std::sync::Once, text: &'static str) {
    once.call_once(|| tracing::warn!("{text}"));
}

/// The title creates buffer object `object` (its vtable `vtable`, bind
/// `bind`) over `len` bytes of memory at `system` (`gbuf_create_resource`,
/// replaced by the front end). Memory in the arena gets a piece: its
/// address, which the object's +0x38 holds from now on, its bytes as they
/// are now on their way up. None for memory outside the arena, and
/// (counted) when the card or the range has no room: the buffer is then
/// served from title memory as any other.
pub fn make(object: usize, vtable: usize, system: usize, len: usize, bind: u16) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !crate::pager::in_arena(system, len.max(1)) {
        // The object was made before, over memory in the arena, and not
        // ended since: that piece is not its any more.
        if let Some(s) = state().as_mut()
            && let Some(old) = s.by_object.get(&object).copied()
        {
            s.release(old);
            add(REMADE, 1);
        }
        return None;
    }
    let _zone = larp_tracy::zone!("pieces: made");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let kind = kind_of(vtable);
    let plen = (len as u64).max(1).next_multiple_of(UNIT);
    let retired;
    let (address, id) = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        retired = s.settle();
        // The same object made again with no end between: its piece is
        // not the title's any more.
        if let Some(&old) = s.by_object.get(&object) {
            s.release(old);
            add(REMADE, 1);
        }
        let meeting = s.meeting(system, system + len.max(1));
        let over = !meeting.is_empty();
        if over {
            add(OVER_LIVE, 1);
            let twice: usize = meeting
                .iter()
                .filter_map(|a| s.pieces.get(a))
                .map(|p| (system + len).min(p.system + p.used).saturating_sub(system.max(p.system)))
                .max()
                .unwrap_or(0);
            add(OVER_BYTES, twice as u64);
            #[cfg(feature = "diagnostics")]
            for old in &meeting {
                if let Some(p) = s.pieces.get(old) {
                    made_over(*old, p, s.next_id, object, vtable, system, len, bind);
                }
            }
        }
        let Some((slot, offset, span)) = s.room(plen) else {
            add(REFUSED, 1);
            drop(g);
            drop(retired);
            return None;
        };
        let address = slot_address(slot) + offset;
        s.next_id += 1;
        let id = s.next_id;
        s.pieces.insert(
            address,
            Piece {
                id,
                slot,
                offset,
                len: plen,
                system,
                used: len,
                object,
                bind,
                kind,
                written: false,
                span,
                #[cfg(feature = "diagnostics")]
                bound: false,
            },
        );
        for part in system / REACH..=(system + len.max(1) - 1) / REACH {
            s.by_system.entry(part).or_default().push(address);
        }
        s.by_object.insert(object, address);
        (address, id)
    };
    drop(retired);
    add(MADE + kind as usize, 1);
    #[cfg(feature = "diagnostics")]
    made_bind(bind, kind, vtable);
    go_up(address, id, system, len, 0);
    add(MADE_BYTES, len as u64);
    #[cfg(feature = "diagnostics")]
    add(MADE_US, began.elapsed().as_micros() as u64);
    Some(address)
}

/// The piece made at `address` was not used after all (the title's
/// creation failed after it): released at once.
pub fn unmade(address: u64) {
    let mut g = state();
    if let Some(s) = g.as_mut() {
        s.release(address);
    }
}

/// The title ends buffer object `object`, whose memory is at `system`
/// (`gbuf_release`, before it runs): its piece is released. An object in
/// the arena with no piece is counted (one refused a piece, or one over a
/// piece's address: the compute graph's).
pub fn ended(object: usize, system: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    match s.by_object.get(&object).copied() {
        Some(address) => {
            s.release(address);
            add(ENDED, 1);
        }
        None if crate::pager::in_arena(system, 1) => add(ENDED_NO_PIECE, 1),
        None => {}
    }
}

/// Fills `into` with `read_all`, zeroing and copying readable pages via
/// `copy_partial` on failure so recycled arenas never expose stale bytes.
fn fill_piece_upload(
    into: &mut [u8],
    read_all: impl FnOnce(&mut [u8]) -> bool,
    copy_partial: impl FnOnce(&mut [u8]),
) -> bool {
    if read_all(into) {
        return true;
    }
    into.fill(0);
    copy_partial(into);
    false
}

/// `len` bytes of the system copy at `system` go up to `at` bytes into the
/// piece `id` at `address`, queued for the next submission; dropped if the
/// piece is gone by then.
fn go_up(address: u64, id: u64, system: usize, len: usize, at: u64) {
    if len == 0 {
        return;
    }
    wait_for_room(len as u64);
    let Some(cut) = upload(len as u64) else {
        add(NO_UPLOAD, 1);
        said_once(&SAID_UPLOAD, "pieces: no upload memory; a piece's bytes did not go up (said once; counted)");
        release_room(state(), len as u64);
        return;
    };
    // SAFETY: the upload memory cut for these `len` bytes.
    let into = unsafe { std::slice::from_raw_parts_mut(cut.data, len) };
    if !fill_piece_upload(
        into,
        |buf| crate::host::read_title(system as *const u8, buf),
        |buf| crate::host::copy_mapped(buf.as_mut_ptr(), system as *const u8, len, false),
    ) {
        add(UNREADABLE, 1);
    }
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    let Some(to) = s.pieces.get(&address).filter(|p| p.id == id).and_then(|p| Some((s.buffers.get(&p.slot)?.resource.clone(), p.offset)))
    else {
        release_room(g, len as u64);
        return;
    };
    let (to, offset_in) = to;
    s.copies.push(QueuedCopy {
        copy: crate::host::CopyUp {
            class: crate::host::CopyClass::Pieces,
            to,
            from: cut.buffer,
            offset: cut.offset,
            at: offset_in + at,
            len: len as u64,
        },
        arena: cut.arena,
        pin: cut.pin,
    });
}

/// Waits up to a second for room, then reserves `len` through preparation
/// and queueing until the copy is taken or cancelled.
fn wait_for_room(len: u64) {
    let mut g = state();
    let busy = |g: &Option<State>| g.as_ref().is_some_and(|s| s.bytes > 0 && s.bytes + len > MOST);
    if busy(&g) {
        add(WAITS, 1);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while busy(&g) {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                add(WAIT_TIMEOUTS, 1);
                break;
            }
            g = DRAINED.wait_timeout(g, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
    g.get_or_insert_with(State::default).bytes += len;
}

fn release_room(mut g: std::sync::MutexGuard<'_, Option<State>>, len: u64) {
    if let Some(s) = g.as_mut() {
        s.bytes = s.bytes.saturating_sub(len);
        drop(g);
        DRAINED.notify_all();
    }
}

/// The copies waiting for the submission `number` (`Host::pieces_send`,
/// ahead of its lists), with each upload arena marked submitted.
pub(crate) fn take(number: u64) -> Vec<TakenCopy> {
    let retired;
    let copies = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return Vec::new() };
        retired = s.settle();
        let queued = std::mem::take(&mut s.copies);
        let mut copies = Vec::with_capacity(queued.len());
        for q in queued {
            // Record `sent_in` while holding `STATE` before dropping the pin.
            s.uploads.submitted(q.arena, number);
            s.bytes = s.bytes.saturating_sub(q.copy.len);
            copies.push(TakenCopy { copy: q.copy, own_upload: q.arena.is_none() });
            drop(q.pin);
        }
        copies
    };
    drop(retired);
    if !copies.is_empty() {
        DRAINED.notify_all();
    }
    copies
}

/// Settles retired piece buffers and drops empty buffers and idle spare
/// upload arenas outside `STATE`.
pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let (retired, released, stats) = match STATE.try_lock() {
        Ok(mut g) => {
            let Some(s) = g.as_mut() else { return };
            let retired = s.settle();
            let released = s.uploads.trim(finished, now);
            let stats = s.uploads.stats();
            (retired, released, stats)
        }
        Err(_) => return,
    };
    let buffers = retired.buffers.len();
    if buffers != 0 {
        crate::renderopt::reap_boxed(Box::new(retired));
    }
    if !released.is_empty() {
        tracing::debug!(
            arenas = released.len(),
            made = stats.0,
            reused = stats.1,
            own = stats.2,
            "pieces: released idle upload arenas"
        );
        crate::renderopt::reap_any(released);
    }
    if buffers != 0 {
        tracing::debug!(buffers, "pieces: released empty piece buffers");
    }
}

/// Logs periodic upload-arena allocation, reuse, and dedicated-own fallback
/// counts without locking `STATE`.
pub(crate) fn line() {
    const EVERY_MS: u64 = 60_000;
    if let Some(text) = UPLOAD_REPORT.take_line("pieces", crate::host::now_ms(), EVERY_MS) {
        tracing::info!("{text}");
    }
}

/// The title finished writing a vertex copy whose vertex buffer uses `len`
/// bytes at `system` (`crate::streamed::filled`): those bytes of its pieces
/// go up again.
pub(crate) fn filled(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 || len == 0 {
        return;
    }
    let found: Vec<(u64, u64, usize, usize, u64)> = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let (a, b) = (system, system + len);
        let meeting = s.meeting(a, b);
        meeting
            .into_iter()
            .filter_map(|address| {
                let p = s.pieces.get_mut(&address)?;
                #[cfg(feature = "diagnostics")]
                if p.bound {
                    add(FILLED_BOUND, 1);
                    p.bound = false;
                }
                let from = a.max(p.system);
                let to = b.min(p.system + p.used);
                (to > from).then(|| (address, p.id, from, to - from, (from - p.system) as u64))
            })
            .collect()
    };
    if found.is_empty() {
        add(FILLS_NO_PIECE, 1);
    }
    for (address, id, from, n, at) in found {
        go_up(address, id, from, n, at);
        add(FILLS, 1);
        add(FILL_BYTES, n as u64);
    }
}

/// The streaming allocator takes the memory `[system, system + len)` back
/// (`crate::pager`): the pieces whose system copies meet it are released.
pub(crate) fn released(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    for address in s.meeting(system, system + len.max(1)) {
        s.release(address);
        add(RELEASED, 1);
    }
}

/// Thread-local 8-slot MRU cache of `pieces::SHADOWS` entries (release builds).
/// Eliminates both `SHADOWS.read()` RwLock acquisitions and `Arc::clone`/`Arc::drop`
/// atomic refcount contention across parallel command-list recording threads.
#[cfg(not(feature = "diagnostics"))]
struct PieceCache {
    epoch: u64,
    count: usize,
    slots: [u32; 8],
    shadows: [Option<std::rc::Rc<Arc<Shadow>>>; 8],
}

#[cfg(not(feature = "diagnostics"))]
impl PieceCache {
    const fn new() -> Self {
        Self {
            epoch: 0,
            count: 0,
            slots: [0; 8],
            shadows: [const { None }; 8],
        }
    }

    fn clear(&mut self, epoch: u64) {
        for s in &mut self.shadows[..self.count] {
            *s = None;
        }
        self.count = 0;
        self.epoch = epoch;
    }
}

#[cfg(not(feature = "diagnostics"))]
thread_local! {
    static PIECE_CACHE: std::cell::RefCell<PieceCache> = const { std::cell::RefCell::new(PieceCache::new()) };
}

/// Fast thread-local lookup of the host copy object holding piece `address`
/// without `SHADOWS.read()` or `Arc` atomic refcount traffic on cache hits.
#[cfg(not(feature = "diagnostics"))]
pub(crate) fn answer_rc(address: u64) -> Option<std::rc::Rc<Arc<Shadow>>> {
    if !holds(address, 1) {
        return None;
    }
    let slot = slot_of(address);
    let epoch = SHADOWS_GEN.load(std::sync::atomic::Ordering::Acquire);
    PIECE_CACHE.with_borrow_mut(|cache| {
        if cache.epoch != epoch {
            cache.clear(epoch);
        }
        for i in 0..cache.count {
            if cache.slots[i] == slot {
                if i != 0 {
                    cache.slots.swap(0, i);
                    cache.shadows.swap(0, i);
                }
                return cache.shadows[0].as_ref().map(std::rc::Rc::clone);
            }
        }
        let shadow = SHADOWS.read().unwrap_or_else(|e| e.into_inner()).get(slot as usize)?.clone()?;
        let rc = std::rc::Rc::new(shadow);
        let limit = cache.count.min(7);
        if cache.count < 8 {
            cache.count += 1;
        }
        for j in (1..=limit).rev() {
            cache.slots[j] = cache.slots[j - 1];
            cache.shadows.swap(j - 1, j);
        }
        cache.slots[0] = slot;
        cache.shadows[0] = Some(std::rc::Rc::clone(&rc));
        Some(rc)
    })
}

/// The host copy object of the buffer that holds `address`, a piece's
/// address (`crate::shadow` `found`, before anything else); None outside the
/// range or in a slot with no buffer.
#[cfg(feature = "diagnostics")]
#[track_caller]
pub(crate) fn answer(address: u64) -> Option<Arc<Shadow>> {
    if !holds(address, 1) {
        return None;
    }
    let shadow = SHADOWS.read().unwrap_or_else(|e| e.into_inner()).get(slot_of(address) as usize)?.clone();
    #[cfg(feature = "diagnostics")]
    {
        ANSWERED.note(std::panic::Location::caller(), 1);
        if let Some(s) = state().as_mut()
            && let Some(address) = s.at(address).map(|(a, _)| *a)
            && let Some(p) = s.pieces.get_mut(&address)
        {
            p.bound = true;
        }
    }
    shadow
}

/// Diagnostics: an address of the arena reached the card with no piece
/// behind it (`crate::shadow` `found`): answered as any title memory, and
/// counted with its asker.
#[cfg(feature = "diagnostics")]
pub(crate) fn arena_asked(address: u64, at: &'static std::panic::Location<'static>) {
    ARENA_ASKERS.note(at, 1);
    let mut first = FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner());
    if first.len() < 8 && !first.contains(&(address >> 16)) {
        first.push(address >> 16);
    }
}

/// The system copy of piece address `address`: where the CPU finds the
/// bytes the piece was made from. None for an address with no live piece.
pub fn system(address: u64) -> Option<u64> {
    if !holds(address, 1) {
        return None;
    }
    let g = state();
    let (a, p) = g.as_ref()?.at(address)?;
    Some(p.system as u64 + (address - a))
}

/// Who reads at an address it was given ([`readable`]).
#[derive(Clone, Copy)]
pub(crate) enum Reader {
    /// A fill of constants or of a list's scratch memory (`HostList::defer_fill`).
    Fill = 0,
    /// A table's constant view off 256 bytes inside a piece (`crate::draw`).
    Constants = 1,
    /// Rectangle expansion (`crate::draw`).
    Rects = 2,
    /// The ray-tracing input's vertex header (`crate::rt`).
    Header = 3,
    /// The packed indices of format 53 (`crate::bvh`).
    PackedIndices = 4,
    /// A `Map` of a resource object at a piece (`crate::resource`).
    Map = 5,
}

#[cfg(feature = "diagnostics")]
const READERS: [&str; 6] = ["fills", "constant views", "rectangles", "vertex headers", "packed indices", "maps"];

/// Where the layer reads `[at, at + len)` (an address it was given): a
/// piece's system copy for a piece's address (counted by reader, and apart
/// where a program was declared to write the piece: its bytes on the card
/// are not the system copy's), else `at`.
pub(crate) fn readable(at: u64, len: u64, reader: Reader) -> u64 {
    readable_piece(at, len, reader).0
}

/// The identity behind a system address recorded for a later CPU read.
#[derive(Clone, Copy)]
pub(crate) struct PieceRead {
    base: u64,
    id: u64,
}

impl PieceRead {
    /// Leases the recorded bytes for the copy only. The pager calls
    /// [`released`] under its own lock before returning even a single slot.
    /// The copy must not take the pager lock or wait for a mapping change.
    pub(crate) fn with_source<T>(self, from: usize, len: usize, copy: impl FnOnce() -> Option<T>) -> Option<T> {
        let g = state();
        let p = g.as_ref()?.pieces.get(&self.base)?;
        // The aligned GPU allocation can extend past the actual system copy.
        if p.id != self.id || from.checked_sub(p.system)?.checked_add(len)? > p.used {
            return None;
        }
        let result = copy();
        drop(g);
        result
    }
}

/// Like [`readable`], also recording the piece identity in the same lookup.
pub(crate) fn readable_piece(at: u64, len: u64, reader: Reader) -> (u64, Option<PieceRead>) {
    if !holds(at, len) {
        return (at, None);
    }
    let g = state();
    let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
        add(READ_NO_PIECE, 1);
        return (at, None);
    };
    add(READS + reader as usize, 1);
    if p.written {
        add(READS_WRITTEN + reader as usize, 1);
    }
    (p.system as u64 + (at - a), Some(PieceRead { base: *a, id: p.id }))
}

/// [`readable`] for a piece no program was declared to write: None for
/// the address of one that was (its bytes on the card are not the system
/// copy's).
pub(crate) fn readable_unwritten(at: u64, len: u64, reader: Reader) -> Option<u64> {
    if !holds(at, len) {
        return Some(at);
    }
    let g = state();
    let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
        add(READ_NO_PIECE, 1);
        return Some(at);
    };
    if p.written {
        return None;
    }
    add(READS + reader as usize, 1);
    Some(p.system as u64 + (at - a))
}

/// Shaders were declared to write `[address, address + len)`, piece
/// addresses (`Shadow::gpu_writes`): the piece is the GPU's from now on.
/// Counted by asker, kind and bind.
#[track_caller]
pub(crate) fn gpu_written(address: u64, len: u64) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    let Some(a) = s.at(address).map(|(a, _)| *a) else {
        add(WRITES_NO_PIECE, 1);
        return;
    };
    let Some(p) = s.pieces.get_mut(&a) else { return };
    p.written = true;
    #[cfg(feature = "diagnostics")]
    {
        WRITERS.note(std::panic::Location::caller(), 1);
        add(WRITES + p.kind as usize, 1);
        add(WRITE_BYTES, len);
        let bind = p.bind;
        drop(g);
        let mut binds = WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner());
        *binds.entry(bind).or_default() += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = len;
}

/// A write the layer would make itself at a piece's address.
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    /// The ray-tracing post-build size (`crate::rt`).
    PostBuild = 0,
    /// A list's write of a value (`crate::list` `defer_write_on`).
    ListWrite = 1,
    /// A title copy made in memory, to or from a piece (`crate::host`
    /// `copy_mapped`).
    TitleCopy = 2,
}

const REFUSALS: [&str; 3] = ["post-build sizes", "list writes", "title copies in memory"];

/// A write at a piece's address is refused: counted, the first of each
/// kind said.
pub(crate) fn refused(what: Refused, at: u64, len: u64) {
    add(REFUSED_WRITES + what as usize, 1);
    static SAID: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
    SAID[what as usize].call_once(|| {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "pieces: a write of the layer's own at a piece's address is refused ({}; said once per kind, counted)",
            REFUSALS[what as usize]
        )
    });
}

/// A write of ours into title memory the layer makes for the card's work.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(crate) enum Ours {
    /// A list's bottom-of-pipe write (`crate::queue`).
    BottomOfPipe = 0,
    /// A title copy carried out in memory (`crate::host` `copy_mapped`).
    TitleCopy = 1,
}

/// Diagnostics: a write of ours into `[at, at + len)` that meets a live
/// piece's system copy is counted (none expected: the piece does not see
/// it).
#[cfg(feature = "diagnostics")]
pub(crate) fn ours(at: usize, len: usize, kind: Ours) {
    if RANGE[1].load(Relaxed) == 0 || !crate::pager::in_arena(at, len.max(1)) {
        return;
    }
    let meets = state().as_ref().is_some_and(|s| !s.meeting(at, at + len.max(1)).is_empty());
    if meets {
        add(OURS + kind as usize, 1);
    }
}

/// The compute graph's source object `object` (`gbuf_uav_alias_slot_create_q`,
/// replaced by the front end) asks for `size` bytes over its buffer: its
/// piece's address, the memory the title's new buffer is made at. None
/// (counted) for a source with no piece; a size past the piece's end is
/// counted and the piece's address given.
pub fn alias_source(object: usize, size: u64) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    let g = state();
    let s = g.as_ref()?;
    let Some(&address) = s.by_object.get(&object) else {
        add(ALIAS_NO_PIECE, 1);
        return None;
    };
    if s.at(address).is_some_and(|(a, p)| address - a + size > p.len) {
        add(ALIAS_PAST_END, 1);
    }
    Some(address)
}

/// Diagnostics: the ray-tracing input reads the 32 bytes before the vertex
/// buffer at `vb` from `header` (`crate::rt`): counted when `vb` is a
/// piece's and the header lies outside that piece (the format's header is
/// shorter than the input reads).
pub(crate) fn header(header: u64, vb: u64) {
    if !holds(vb, 1) {
        return;
    }
    let g = state();
    let Some(s) = g.as_ref() else { return };
    let same = match (s.at(header), s.at(vb)) {
        (Some((a, _)), Some((b, _))) => a == b,
        _ => false,
    };
    if !same {
        add(HEADER_OUTSIDE, 1);
    }
}

// ---- counts (diagnostics) ----

mod at {
    pub(super) const MADE: usize = 0; // by kind, 3
    pub(super) const MADE_BYTES: usize = 3;
    #[cfg(feature = "diagnostics")]
    pub(super) const MADE_US: usize = 4;
    pub(super) const OVER_LIVE: usize = 5;
    pub(super) const REFUSED: usize = 6;
    pub(super) const NO_SLOT: usize = 7;
    pub(super) const NO_BUFFER: usize = 8;
    pub(super) const LARGE_MADE: usize = 9;
    pub(super) const OWN_MADE: usize = 10;
    pub(super) const RELEASED: usize = 11;
    pub(super) const SETTLED: usize = 12;
    pub(super) const FILLS: usize = 13;
    pub(super) const FILL_BYTES: usize = 14;
    pub(super) const FILLS_NO_PIECE: usize = 15;
    #[cfg(feature = "diagnostics")]
    pub(super) const FILLED_BOUND: usize = 16;
    pub(super) const NO_UPLOAD: usize = 17;
    pub(super) const UNREADABLE: usize = 18;
    pub(super) const WAITS: usize = 19;
    pub(super) const WAIT_TIMEOUTS: usize = 20;
    pub(super) const READS: usize = 21; // by reader, 6
    pub(super) const READS_WRITTEN: usize = 27; // by reader, 6
    pub(super) const READ_NO_PIECE: usize = 33;
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITES: usize = 34; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITE_BYTES: usize = 37;
    pub(super) const WRITES_NO_PIECE: usize = 38;
    pub(super) const REFUSED_WRITES: usize = 39; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const OURS: usize = 42; // by kind, 2
    pub(super) const ALIAS_NO_PIECE: usize = 44;
    pub(super) const ALIAS_PAST_END: usize = 45;
    pub(super) const HEADER_OUTSIDE: usize = 46;
    #[cfg(feature = "diagnostics")]
    pub(super) const VERTEX_CONSTANT: usize = 47;
    pub(super) const UPLOADED: usize = 48;
    pub(super) const UPLOADED_BYTES: usize = 49;
    pub(super) const REMADE: usize = 50;
    pub(super) const OVER_BYTES: usize = 51;
    pub(super) const ENDED: usize = 52;
    pub(super) const ENDED_NO_PIECE: usize = 53;
    pub(super) const COPY_WAITS: usize = 54;
    pub(super) const RECTS_GONE: usize = 55;
    pub(super) const COUNTS: usize = 56;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The copy queue was told to wait for tile mappings of the pieces'
/// buffers before a submission's copies (`Host::copies_behind_tiles`).
pub(crate) fn copies_waited() {
    add(COPY_WAITS, 1);
}

/// The rectangle expansion found a piece's system copy gone at submission
/// (`crate::draw`): its vertices were zeroed.
pub(crate) fn rects_gone() {
    add(RECTS_GONE, 1);
}

/// The copies a submission sent up (`Host::pieces_send`).
pub(crate) fn sent(copies: &[TakenCopy]) {
    add(UPLOADED, copies.len() as u64);
    add(UPLOADED_BYTES, copies.iter().map(|c| c.copy.len).sum());
}

/// Counts by where in our code they were asked: the place (a `&'static
/// Location` as an address, 0 while free) and its count. No lock.
#[cfg(feature = "diagnostics")]
struct Askers([(AtomicUsize, AtomicU64); 32]);

#[cfg(feature = "diagnostics")]
impl Askers {
    const fn new() -> Askers {
        Askers([const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 32])
    }

    fn note(&self, at: &'static std::panic::Location<'static>, n: u64) {
        let key = std::ptr::from_ref(at) as usize;
        for slot in &self.0 {
            let held = slot.0.load(Relaxed);
            let ours = held == key
                || (held == 0 && slot.0.compare_exchange(0, key, Relaxed, Relaxed).map_or_else(|now| now == key, |_| true));
            if ours {
                slot.1.fetch_add(n, Relaxed);
                return;
            }
        }
    }

    /// The counts since the last take, largest first, as "where n".
    fn take(&self, frames: f64) -> (f64, String) {
        let mut v: Vec<(String, u64)> = self
            .0
            .iter()
            .filter_map(|slot| {
                let (key, n) = (slot.0.load(Relaxed), slot.1.swap(0, Relaxed));
                // SAFETY: a key is the address of the `&'static Location` it was stored from.
                (key != 0 && n > 0).then(|| (unsafe { &*(key as *const std::panic::Location<'static>) }.to_string(), n))
            })
            .collect();
        v.sort_by(|x, y| y.1.cmp(&x.1));
        let all = v.iter().map(|a| a.1).sum::<u64>() as f64 / frames;
        let named = v.iter().take(8).map(|(at, n)| format!("{at} {:.1}", *n as f64 / frames)).collect::<Vec<_>>().join(", ");
        (all, named)
    }
}

#[cfg(feature = "diagnostics")]
static ANSWERED: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static ARENA_ASKERS: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static WRITERS: Askers = Askers::new();
/// The first 64 KiB blocks of the arena asked for with no piece since the
/// last line.
#[cfg(feature = "diagnostics")]
static FIRST_ARENA: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Pieces made by bind bit, since the last line.
#[cfg(feature = "diagnostics")]
static BIND_BITS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Shader writes declared by the piece's bind, since the last line.
#[cfg(feature = "diagnostics")]
static WRITE_BINDS: Mutex<BTreeMap<u16, u64>> = Mutex::new(BTreeMap::new());
/// The classes of the pieces of kind "other" seen, each named once.
#[cfg(feature = "diagnostics")]
static OTHER_CLASSES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Diagnostics, since the start: buffer objects made over bytes of a live
/// piece, by whether the bytes are the first object's exactly or only meet
/// them, and by whether the first object's header is still as it was made.
#[cfg(feature = "diagnostics")]
static OVER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The first of them, named.
#[cfg(feature = "diagnostics")]
static OVER_NAMED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Diagnostics: buffer object `object` is made over bytes of the live
/// piece `old` at `address`: counted by what the two are, the first 24
/// named with the title's chain at the second making. A live piece's
/// object was not ended by the title (`ended`); whether it is still there
/// is read from its header: its memory (+0x18) the piece's system copy
/// and, unless it is a constant buffer (whose +0x38 is a view record), its
/// +0x38 the piece's address. A header that changed is a placed object
/// whose chunk was used again with no end.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
fn made_over(address: u64, old: &Piece, made: u64, object: usize, vtable: usize, system: usize, len: usize, bind: u16) {
    let word = |at: usize| {
        let mut held = [0u8; 8];
        crate::host::read_title((old.object + at) as *const u8, &mut held).then(|| u64::from_le_bytes(held))
    };
    let as_made = word(0x18) == Some(old.system as u64) && (old.bind & 4 != 0 || word(0x38) == Some(address));
    let same_bytes = old.system == system && old.used == len;
    let case = usize::from(!same_bytes) * 2 + usize::from(!as_made);
    OVER[case].fetch_add(1, Relaxed);
    static NAMED: AtomicU64 = AtomicU64::new(0);
    if NAMED.fetch_add(1, Relaxed) < 24 {
        OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner()).push(format!(
            "first: object {:#x} {:?} bind {:#x} memory {:#x}+{:#x} made {} makings ago, its header {}; second: \
             object {object:#x} {:?} bind {bind:#x} memory {system:#x}+{len:#x}; by {}",
            old.object,
            old.kind,
            old.bind,
            old.system,
            old.used,
            made.saturating_sub(old.id),
            if as_made { "as it was made" } else { "changed" },
            kind_of(vtable),
            crate::writers::chain_text(&crate::writers::title_chain()),
        ));
    }
}

/// Diagnostics: a piece made with bind `bind`: counted by bit; one with a
/// vertex or index bit and the constant-buffer bit (its +0x38 a record,
/// which the rewritten loads would bind as an address) is named once; a
/// class of kind "other" is named once.
#[cfg(feature = "diagnostics")]
fn made_bind(bind: u16, kind: Kind, vtable: usize) {
    for (bit, n) in BIND_BITS.iter().enumerate() {
        if bind >> bit & 1 != 0 {
            n.fetch_add(1, Relaxed);
        }
    }
    if bind & 3 != 0 && bind & 4 != 0 {
        add(VERTEX_CONSTANT, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                bind = format_args!("{bind:#x}"),
                vtable = format_args!("{vtable:#x}"),
                "pieces: a buffer with a vertex or index bind and the constant-buffer bit has a piece; its +0x38 is a \
                 view record, which the root view loads take for an address (said once; counted)"
            )
        });
    }
    if kind == Kind::Other {
        let mut seen = OTHER_CLASSES.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&vtable) {
            seen.push(vtable);
            tracing::debug!(
                vtable = format_args!("{vtable:#x}"),
                bind = format_args!("{bind:#x}"),
                "pieces: a piece of a buffer object of another class than placed buffers and vertex buffers (said once \
                 per class)"
            );
        }
    }
}

/// The frame lines (diagnostics), with the range open.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (live, live_bytes, large, own, resting, waiting) = state().as_ref().map_or((0, 0, 0, 0, 0, 0), |s| {
        (
            s.pieces.len(),
            s.pieces.values().map(|p| p.len).sum::<u64>(),
            s.buffers.values().filter(|b| b.free.is_some()).count(),
            s.buffers.values().filter(|b| b.free.is_none()).count(),
            s.resting.len(),
            s.bytes,
        )
    });
    tracing::debug!(
        "  pieces per frame: made {:.2} placed, {:.2} vertex copies, {:.2} other ({:.2} MB, {:.2} ms on the making \
         threads); vertex copies' fills {:.2} ({:.3} MB), fills with no piece {:.2}; copies sent up {:.2} ({:.2} MB); \
         released by the allocator {:.2}, at their object's end {:.2} (ends of objects in the arena with no piece \
         {:.2}), at their object's making again {:.2}; spaces free again once the submissions started at their \
         release finished {:.2}; buffer objects made over bytes a live piece has {:.2} ({:.3} MB of such bytes); large \
         buffers made {:.3}, own buffers made {:.3}; now \
         {live} pieces ({} MB), {large} large buffers, {own} own buffers, {resting} spaces waiting, {:.1} MB up \
         waiting; refused (served from title memory) {}: no slot {}, no buffer {}; upload memory refused {}, reads \
         not all there {}, waits for upload memory {:.2} ({:.2} gave up after 1 s)",
        per(MADE),
        per(MADE + 1),
        per(MADE + 2),
        mb(MADE_BYTES),
        c[MADE_US] as f64 / 1e3 / frames,
        per(FILLS),
        mb(FILL_BYTES),
        per(FILLS_NO_PIECE),
        per(UPLOADED),
        mb(UPLOADED_BYTES),
        per(RELEASED),
        per(ENDED),
        per(ENDED_NO_PIECE),
        per(REMADE),
        per(SETTLED),
        per(OVER_LIVE),
        mb(OVER_BYTES),
        per(LARGE_MADE),
        per(OWN_MADE),
        live_bytes >> 20,
        waiting as f64 / 1e6,
        c[REFUSED],
        c[NO_SLOT],
        c[NO_BUFFER],
        c[NO_UPLOAD],
        c[UNREADABLE],
        per(WAITS),
        per(WAIT_TIMEOUTS),
    );
    let n = crate::sparse::counts(crate::sparse::Class::Geometry);
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    // What the live pieces would hold with memory in steps of each size:
    // the steps any piece lies on (the pieces are in address order).
    const STEPS: [u64; 4] = [64 << 10, 256 << 10, 1 << 20, 4 << 20];
    let on_steps: [u64; 4] = state().as_ref().map_or([0; 4], |s| {
        let mut held = [0u64; 4];
        let mut next = [0u64; 4];
        for (&address, p) in &s.pieces {
            for (i, step) in STEPS.iter().enumerate() {
                let first = (address / step).max(next[i]);
                let end = (address + p.len).div_ceil(*step);
                if end > first {
                    held[i] += (end - first) * step;
                    next[i] = end;
                }
            }
        }
        held
    });
    let geom = chunk_geometry();
    tracing::debug!(
        "  pieces, the large buffers as reserved buffers with memory where pieces lie (tiled resources tier {}; from \
         tier 2, chunk {} KiB): {} alive ({:.0} MB reserved, {:.1} MB with memory in {} chunks mapped); per frame: chunks mapped \
         {:.2}, unmapped {:.2}, the copy queue told to wait for mappings {:.2}; since the start: pieces refused for \
         want of a chunk's memory {} (expected 0), large buffers made whole instead {}; the live pieces lie on {:.0} \
         MB in steps of 64 KiB, {:.0} of 256 KiB, {:.0} of 1 MiB, {:.0} of 4 MiB (own buffers with them)",
        n.tier,
        geom.bytes >> 10,
        n.buffers,
        mib(n.reserved),
        mib(n.held),
        n.mapped,
        n.maps as f64 / frames,
        n.unmaps as f64 / frames,
        per(COPY_WAITS),
        n.refused,
        n.whole,
        mib(on_steps[0]),
        mib(on_steps[1]),
        mib(on_steps[2]),
        mib(on_steps[3]),
    );
    let (answered, answerers) = ANSWERED.take(frames);
    let (arena, arena_askers) = ARENA_ASKERS.take(frames);
    let first: Vec<u64> = std::mem::take(&mut *FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, lookups answered from pieces {answered:.0} ({answerers}; a bind kept by a draw's memo or \
         a staged view asks once); arena addresses with no piece \
         answered as title memory {arena:.1} ({arena_askers}; the first blocks: {})",
        first.iter().map(|b| format!("{:#x}", b << 16)).collect::<Vec<_>>().join(", "),
    );
    let (writes, writers) = WRITERS.take(frames);
    let binds: BTreeMap<u16, u64> = std::mem::take(&mut *WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, shader writes declared into pieces {writes:.2} ({writers}; {:.2} MB), by kind {}, by bind \
         {}; into the range with no piece {:.2}",
        mb(WRITE_BYTES),
        KINDS.iter().enumerate().map(|(i, k)| format!("{k} {:.2}", per(WRITES + i))).collect::<Vec<_>>().join(", "),
        binds.iter().map(|(b, n)| format!("{b:#x} {:.2}", *n as f64 / frames)).collect::<Vec<_>>().join(", "),
        per(WRITES_NO_PIECE),
    );
    tracing::debug!(
        "  pieces per frame, the layer's reads at a piece's address, from its system copy: {}; of pieces a program was \
         declared to write (the card's bytes differ): {}; at an address of the range with no piece {:.2}; rectangles \
         whose system copy was gone at submission (not drawn) {:.2}; writes of ours refused (expected 0): {}; \
         writes of ours into a live piece's system copy (expected 0): bottom-of-pipe \
         {:.2}, title copies {:.2}",
        READERS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(READS + i))).collect::<Vec<_>>().join(", "),
        READERS
            .iter()
            .enumerate()
            .map(|(i, r)| format!("{r} {:.2}", per(READS_WRITTEN + i)))
            .collect::<Vec<_>>()
            .join(", "),
        per(READ_NO_PIECE),
        per(RECTS_GONE),
        REFUSALS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(REFUSED_WRITES + i))).collect::<Vec<_>>().join(", "),
        per(OURS),
        per(OURS + 1),
    );
    let bits: Vec<String> = BIND_BITS
        .iter()
        .enumerate()
        .filter_map(|(bit, n)| {
            let n = n.swap(0, Relaxed);
            (n > 0).then(|| format!("{:#x} {:.2}", 1u32 << bit, n as f64 / frames))
        })
        .collect();
    tracing::debug!(
        "  pieces per frame, the title's premises: pieces made by bind bit {}; with a vertex or index bit and the \
         constant-buffer bit {:.2} (expected 0); vertex copies filled again after a lookup answered from them {:.2} (expected 0); \
         ray-tracing vertex headers outside the vertex buffer's piece {:.2}; compute graph sources with no piece \
         {:.2}, asking past their piece's end {:.2}",
        if bits.is_empty() { "none".to_owned() } else { bits.join(", ") },
        per(VERTEX_CONSTANT),
        per(FILLED_BOUND),
        per(HEADER_OUTSIDE),
        per(ALIAS_NO_PIECE),
        per(ALIAS_PAST_END),
    );
    let over: Vec<u64> = OVER.iter().map(|n| n.load(Relaxed)).collect();
    if over.iter().any(|&n| n > 0) {
        tracing::debug!(
            "  pieces, buffer objects made over bytes of a live piece since the start: over the same bytes, the first \
             object's header as it was made {}, changed {}; over other bytes that meet them, as it was made {}, \
             changed {}",
            over[0],
            over[1],
            over[2],
            over[3],
        );
        for line in std::mem::take(&mut *OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner())).iter() {
            tracing::debug!("  pieces, a buffer object made over bytes of a live piece: {line}");
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    pub(crate) const ADDRESS: u64 = 1 << 46;
    static LOCK: Mutex<()> = Mutex::new(());

    /// A single piece address with real release indexing, without a GPU upload.
    pub(crate) struct PieceRange {
        _lock: std::sync::MutexGuard<'static, ()>,
        #[cfg(feature = "diagnostics")]
        gone: u64,
    }

    impl PieceRange {
        pub(crate) fn new() -> Self {
            let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(RANGE[1].load(Relaxed), 0);
            assert!(state().is_none());
            RANGE[0].store(ADDRESS, Relaxed);
            RANGE[1].store(UNIT, Relaxed);
            Self {
                _lock: lock,
                #[cfg(feature = "diagnostics")]
                gone: FRAME[RECTS_GONE].load(Relaxed),
            }
        }

        pub(crate) fn place(&self, bytes: &[u8]) {
            assert!(!bytes.is_empty());
            let len = (bytes.len() as u64).next_multiple_of(UNIT);
            RANGE[1].store(len, Relaxed);
            let system = bytes.as_ptr() as usize;
            let mut g = state();
            let s = g.get_or_insert_with(State::default);
            s.next_id += 1;
            let piece = Piece {
                id: s.next_id,
                slot: 0,
                offset: 0,
                len,
                system,
                used: bytes.len(),
                object: 0,
                bind: 0,
                kind: Kind::Other,
                written: false,
                span: None,
                #[cfg(feature = "diagnostics")]
                bound: false,
            };
            assert!(s.pieces.insert(ADDRESS, piece).is_none());
            for part in system / REACH..=(system + bytes.len() - 1) / REACH {
                s.by_system.entry(part).or_default().push(ADDRESS);
            }
        }

        #[cfg(feature = "diagnostics")]
        pub(crate) fn gone(&self) -> u64 {
            FRAME[RECTS_GONE].load(Relaxed) - self.gone
        }
    }

    impl Drop for PieceRange {
        fn drop(&mut self) {
            RANGE[1].store(0, Relaxed);
            RANGE[0].store(0, Relaxed);
            *state() = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{ADDRESS, PieceRange};
    use super::*;

    #[test]
    fn deferred_rect_read_holds_release_lock_through_copy_and_rejects_padding() {
        let bytes = [0x11; 64];
        let range = PieceRange::new();
        range.place(&bytes);
        let (from, piece) = readable_piece(ADDRESS + 16, 48, Reader::Rects);
        let piece = piece.expect("a live piece");
        let from = from as usize;
        let blocked = piece.with_source(from, 48, || {
            // A concurrent release must not get past the identity check.
            let probe = std::thread::spawn(|| {
                matches!(STATE.try_lock(), Err(std::sync::TryLockError::WouldBlock))
            });
            Some(probe.join().unwrap())
        });
        assert_eq!(blocked, Some(true));
        assert_eq!(piece.with_source(from, 49, || Some(())), None);
        released(from, 1);
        assert_eq!(piece.with_source(from, 48, || Some(())), None);
    }

    #[test]
    fn fill_piece_upload_zeroes_unreadable_tail_and_preserves_partial_reads() {
        let mut dst = [0xAAu8; 256];
        let readable = [0x5Cu8; 16];

        let ok = fill_piece_upload(
            &mut dst,
            |_| false,
            |buf| buf[..readable.len()].copy_from_slice(&readable),
        );
        assert!(!ok);
        assert_eq!(&dst[..16], &readable);
        assert!(dst[16..].iter().all(|&b| b == 0));

        let full_src = [0x33u8; 256];
        let ok_full = fill_piece_upload(
            &mut dst,
            |buf| {
                buf.copy_from_slice(&full_src);
                true
            },
            |_| panic!("partial fallback must not run when read_all succeeds"),
        );
        assert!(ok_full);
        assert_eq!(dst, full_src);
    }

    #[test]
    fn evictable_large_slots_respects_full_free_resting_and_keep() {
        let mut partial = BTreeMap::new();
        give(&mut partial, 0, 10);
        give(&mut partial, 20, UNITS - 20);
        assert!(!is_fully_free(&partial));

        let mut coalesced = partial.clone();
        give(&mut coalesced, 10, 10);
        assert!(is_fully_free(&coalesced));

        let full = BTreeMap::from([(0, UNITS)]);
        let slots = [0u32, 1, 2, 3, 4, 5];
        let entries = [
            (&slots[0], Some(&full)),
            (&slots[1], Some(&partial)),
            (&slots[2], None),
            (&slots[3], Some(&coalesced)),
            (&slots[4], Some(&full)),
            (&slots[5], Some(&full)),
        ];

        let mut resting = VecDeque::new();
        // Slot 4 still has a Rest::Units entry in flight; Rest::Own on slot 2 must not block others.
        resting.push_back((10, Rest::Units(4, 0, 1, None)));
        resting.push_back((10, Rest::Own(2)));

        // Under VRAM pressure (keep == 0), all eligible empty large buffers are evicted.
        assert_eq!(evictable_large_slots(entries, &resting, 0), vec![0, 3, 5]);
        // Normal mode (keep == 1) keeps the lowest eligible empty large buffer (slot 0) warm.
        assert_eq!(evictable_large_slots(entries, &resting, 1), vec![3, 5]);

        // Once slot 4's Rest::Units retires, it becomes eligible too.
        resting.pop_front();
        assert_eq!(evictable_large_slots(entries, &resting, 0), vec![0, 3, 4, 5]);
        assert_eq!(evictable_large_slots(entries, &resting, 1), vec![3, 4, 5]);
    }

    #[test]
    fn find_units_mapped_prefers_mapped_best_fit_and_preserves_free_list() {
        let cu = ChunkGeometry::from_bytes(DEFAULT_CHUNK).units;
        // Chunk 0 (0..16384): unmapped. Chunk 1 (16384..32768): mapped.
        // Chunk 2 (32768..49152): unmapped. Chunk 3 (49152..65536): mapped.
        let mapped = [(1u64 << 1) | (1u64 << 3)];

        // One coalesced run spans chunk 0 (unmapped) + chunk 1 (mapped, 1000 units)
        // + chunk 2 (unmapped). Chunk 3 has a tighter mapped run of 200 units.
        let mut free = BTreeMap::from([
            (0u32, cu + 1000),
            (3 * cu, 200),
        ]);

        // Small piece (100 units) must pick the tighter mapped run in chunk 3.
        let fit = find_units_mapped(&free, 100, Some(&mapped), cu).unwrap();
        assert_eq!(fit.new_chunks, 0);
        assert_eq!(fit.pos, 3 * cu);
        assert_eq!(fit.fit_len, 200);
        take_range(&mut free, fit.run_start, fit.pos, 100);
        assert_eq!(free.get(&(3 * cu + 100)), Some(&100));

        // 500-unit piece skips unmapped chunk 0 inside the coalesced run and
        // lands at the start of mapped chunk 1, splitting cleanly into two runs.
        let fit = find_units_mapped(&free, 500, Some(&mapped), cu).unwrap();
        assert_eq!(fit.new_chunks, 0);
        assert_eq!(fit.pos, cu);
        take_range(&mut free, fit.run_start, fit.pos, 500);
        assert_eq!(free.get(&0), Some(&cu));
        assert_eq!(free.get(&(cu + 500)), Some(&500));

        // Piece too large for any mapped sub-run falls back to minimum new chunks.
        let fit = find_units_mapped(&free, 800, Some(&mapped), cu).unwrap();
        assert_eq!(fit.new_chunks, 1);
        assert_eq!(fit.pos, 0);
    }

    #[test]
    fn sparse_chunk_kb_override_and_multiword_mapped_spans() {
        assert_eq!(default_chunk_for(0), DEFAULT_CHUNK);
        assert_eq!(default_chunk_for(6 << 30), SMALL_VRAM_CHUNK);
        assert_eq!(default_chunk_for(SMALL_VRAM_THRESHOLD), SMALL_VRAM_CHUNK);
        assert_eq!(default_chunk_for(SMALL_VRAM_THRESHOLD + 1), DEFAULT_CHUNK);
        assert_eq!(default_chunk_for(8 << 30), DEFAULT_CHUNK);
        assert_eq!(parse_sparse_chunk_kb(None), None);
        assert_eq!(parse_sparse_chunk_kb(Some("")), Some(DEFAULT_CHUNK));
        assert_eq!(parse_sparse_chunk_kb(Some("64")), Some(64 << 10));
        assert_eq!(parse_sparse_chunk_kb(Some("512")), Some(512 << 10));
        assert_eq!(parse_sparse_chunk_kb(Some("1024")), Some(1 << 20));
        assert_eq!(parse_sparse_chunk_kb(Some("2048")), Some(2 << 20));
        assert_eq!(parse_sparse_chunk_kb(Some("4096")), Some(4 << 20));
        for bad in ["0", "32", "768", "524288", "nope"] {
            assert_eq!(parse_sparse_chunk_kb(Some(bad)), None, "bad={bad}");
        }

        // 512 KiB chunks -> 8 u64 words; map chunks 63 and 64 across the word boundary.
        let geom = ChunkGeometry::from_bytes(512 << 10);
        assert_eq!((geom.count, geom.words), (512, 8));
        let mut mapped = vec![0u64; geom.words];
        mapped[0] |= 1u64 << 63;
        mapped[1] |= 1u64 << 0;
        let free = BTreeMap::from([(63 * geom.units, geom.units * 2)]);
        let fit = find_units_mapped(&free, geom.units + 100, Some(&mapped), geom.units).unwrap();
        assert_eq!((fit.new_chunks, fit.pos), (0, 63 * geom.units));

        // Unmapped fallback picks chunk-aligned start when it avoids a leading unmapped chunk.
        let mut mapped2 = vec![0u64; geom.words];
        mapped2[0] |= 1u64 << 1;
        let free2 = BTreeMap::from([(geom.units - 100, geom.units * 2 + 100)]);
        let fit2 = find_units_mapped(&free2, geom.units + 500, Some(&mapped2), geom.units).unwrap();
        assert_eq!(fit2.new_chunks, 1);
        assert_eq!(fit2.pos, geom.units);
    }

    #[test]
    fn take_keeps_uploads_still_being_prepared_and_cancel_wakes_waiters() {
        // Reserve directly to simulate in-flight uploads before queuing.
        let prev = state().take();
        wait_for_room(37);
        wait_for_room(19);
        assert!(take(1).is_empty());
        assert_eq!(state().as_ref().unwrap().bytes, 56);
        release_room(state(), 19);
        assert_eq!(state().as_ref().unwrap().bytes, 37);

        wait_for_room(MOST - 37);
        let mut g = state();
        let cancel = std::thread::spawn(|| release_room(state(), MOST - 37));
        let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while g.as_ref().unwrap().bytes == MOST {
            let left = until.saturating_duration_since(std::time::Instant::now());
            let (next, result) = DRAINED.wait_timeout(g, left).unwrap_or_else(|e| e.into_inner());
            g = next;
            assert!(!result.timed_out(), "cancellation did not signal DRAINED");
        }
        assert_eq!(g.as_ref().unwrap().bytes, 37);
        drop(g);
        cancel.join().unwrap();
        release_room(state(), 37);
        assert_eq!(state().as_ref().unwrap().bytes, 0);
        *state() = prev;
    }
}
