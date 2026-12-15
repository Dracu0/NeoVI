//! The memory the layer takes on the host device, by pool: what each pool
//! holds now, in every build, for a log line ([`second`]) and the
//! performance panel (`crate::overlay::perf`).
//!
//! A pool is a purpose, as one tuning memory names it ([`Pool`]); the
//! maker of a resource names the pool, as a parameter of the function that
//! makes it (`Host::uav_buffer` and its kin, `crate::heaps::buffer`). Each
//! count says where the memory lies ([`Place`], from the heap's
//! properties): the card's own memory (heap types DEFAULT and GPU_UPLOAD,
//! a custom heap in pool L1) or the PC's (UPLOAD, READBACK, the custom
//! write-back heap of `Host::shared_buffer`).
//!
//! What is counted, and its bytes:
//! - A committed resource ([`committed`]): a buffer's width on 64 KiB (the
//!   step D3D12 places a buffer on), a texture's `GetResourceAllocationInfo`
//!   size.
//! - A heap used whole by one maker ([`heap`]): its size. A resource placed
//!   in it takes nothing more (`Host::uav_buffer_from`).
//! - A piece of a heap of `crate::heaps`' ([`piece`]): the piece's length,
//!   in the maker's pool; the heaps themselves ([`heap_of_pieces`]) are
//!   counted apart, and what pieces do not take of them is their free
//!   space.
//! - The textures the title places (`crate::texheap`): D3D12 Memory
//!   Allocator's own counts of its heaps and of the pieces taken, read when
//!   the account is read; the pieces are [`Pool::Streamed`], the rest of
//!   those heaps is free space.
//!
//! What is done with the account, the card's budget and what each pool
//! gives up for it, is `crate::cardmem`; its figures end the line.
//!
//! So the pools on the card and the free space of the layer's heaps there
//! are the card's memory the layer took. The system's count of the card's
//! memory in use (`Host::video_memory_groups`) less that is memory nothing
//! here names: the runtime's and the driver's own, DLSS's, the swap chain,
//! pipelines, descriptor and query heaps (not counted: small, and their
//! memory is the host's to lay out).
//!
//! A count ends when the host destroys the object: a private-data object of
//! the resource's or the heap's ([`Tag`]), which the host releases then, as
//! `crate::host`'s `Gone` and `crate::heaps`' pieces are; no release path
//! has to know of the account. A piece of `crate::heaps` is taken out by
//! that module's own private data, so a piece costs two atomic adds and
//! nothing else. The counts are atomics, read without a lock of the
//! layer's by the panel four times a second ([`now`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What memory is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Pool {
    /// The textures the title places in its memory and streams: pieces of
    /// D3D12 Memory Allocator's heaps (`crate::texheap`), the kept mip
    /// textures among them (`crate::mips`).
    Streamed = 0,
    /// The title's texture objects (its render targets and the other
    /// textures it makes as objects, `crate::resource` `host_texture`),
    /// their depth twins and the buffers copies between twins and aliased
    /// textures go through.
    Textures,
    /// Host copies of title memory (`crate::shadow`): buffers on the card,
    /// windows mapped on the card or in the PC's memory, buffer objects'
    /// copies, the hashes of copies' pieces on the card.
    Copies,
    /// The title's graphics heap fed on the card (`crate::heapfeed`,
    /// `Host::uav_buffer_in_heap`).
    FedHeap,
    /// The buffers streamed geometry is cut from (`crate::pieces`).
    Geometry,
    /// Ray tracing (`crate::rt`): structures, scratch, the positions' pool,
    /// decoded inputs, instance arrays, counts.
    RayTracing,
    /// What binding takes: the lists' scratch chunks and constants on the
    /// card, indirect work's budget and arguments, the shift table
    /// (`crate::descriptor::host`), the walks' directory and tables
    /// (`crate::memory`), buffers a list's copy goes through.
    Bind,
    /// Frame generation's own textures (`crate::dlssfg`).
    FrameGen,
    /// The sharpening pass's copy of the upscaled picture (`crate::sharpen`).
    Sharpen,
    /// Ray Reconstruction's guide textures (`crate::rr`).
    RayReconstruction,
    /// Upload and staging memory the CPU fills for the card to read.
    Upload,
    /// Memory the card writes for the CPU to read: read-back buffers,
    /// textures' read-back buffers (`crate::copyback`), what shaders wrote
    /// to copies fetched back, occlusion query results.
    ReadBack,
    /// Diagnostics and timing: time stamps, the pass recorder, captures.
    Diagnostics,
    /// The heaps the title's alias pool's host copies share
    /// (`crate::poolheap`); without sharing those copies are with the
    /// texture objects and the title memory copies.
    AliasPool,
}

/// Every pool, in [`Pool`]'s order.
pub(crate) const POOLS: [Pool; 14] = [
    Pool::Streamed,
    Pool::Textures,
    Pool::Copies,
    Pool::FedHeap,
    Pool::Geometry,
    Pool::RayTracing,
    Pool::Bind,
    Pool::FrameGen,
    Pool::Sharpen,
    Pool::RayReconstruction,
    Pool::Upload,
    Pool::ReadBack,
    Pool::Diagnostics,
    Pool::AliasPool,
];
const N: usize = POOLS.len();

impl Pool {
    /// Its name in the log line and on the panel (20 characters at most).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Pool::Streamed => "streamed textures",
            Pool::Textures => "texture objects",
            Pool::Copies => "title memory copies",
            Pool::FedHeap => "fed graphics heap",
            Pool::Geometry => "geometry pieces",
            Pool::RayTracing => "ray tracing",
            Pool::Bind => "bind scratch, tables",
            Pool::FrameGen => "frame generation",
            Pool::Sharpen => "sharpening",
            Pool::RayReconstruction => "ray reconstruction",
            Pool::Upload => "upload, staging",
            Pool::ReadBack => "read-backs",
            Pool::Diagnostics => "diagnostics",
            Pool::AliasPool => "alias pool, shared",
        }
    }
}

/// Where memory lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Place {
    /// The card's own memory.
    Card = 0,
    /// The PC's memory.
    Pc = 1,
}

/// Where a heap of `heap`'s properties lies.
pub(crate) fn place_of(heap: &D3D12_HEAP_PROPERTIES) -> Place {
    match heap.Type {
        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD => Place::Card,
        D3D12_HEAP_TYPE_CUSTOM if heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 => Place::Card,
        _ => Place::Pc,
    }
}

/// Bytes alive by pool and place: committed resources, heaps used whole,
/// pieces of `crate::heaps`' heaps (not `crate::texheap`'s, read at
/// [`now`]).
static BYTES: [[AtomicU64; 2]; N] = [const { [const { AtomicU64::new(0) }; 2] }; N];
/// `crate::heaps`' heaps by place, and the bytes of their pieces taken.
static HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Objects that took no private data, so are not counted (said once).
static UNTAGGED: AtomicU64 = AtomicU64::new(0);

fn add(pool: Pool, place: Place, bytes: u64) {
    BYTES[pool as usize][place as usize].fetch_add(bytes, Ordering::Relaxed);
}

fn sub(pool: usize, place: usize, bytes: u64) {
    BYTES[pool][place].fetch_sub(bytes, Ordering::Relaxed);
}

/// Normalized, padding-free cache key for `ID3D12Device::GetResourceAllocationInfo`,
/// including the device pointer and every field that affects allocation size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocKey {
    words: [u64; 7],
}

impl AllocKey {
    #[inline]
    fn from_desc(device: usize, desc: &D3D12_RESOURCE_DESC) -> Self {
        Self {
            words: [
                device as u64,
                u64::from(desc.Dimension.0 as u32) | (u64::from(desc.Layout.0 as u32) << 32),
                desc.Alignment,
                desc.Width,
                u64::from(desc.Height)
                    | (u64::from(desc.DepthOrArraySize) << 32)
                    | (u64::from(desc.MipLevels) << 48),
                u64::from(desc.Format.0 as u32) | (u64::from(desc.Flags.0 as u32) << 32),
                u64::from(desc.SampleDesc.Count) | (u64::from(desc.SampleDesc.Quality) << 32),
            ],
        }
    }
}

impl std::hash::Hash for AllocKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for word in self.words {
            state.write_u64(word);
        }
    }
}

/// More shapes than this and the cache starts again (a bound, not a size ever expected).
const ALLOC_CACHE_MOST: usize = 1 << 16;

struct AllocCache {
    most: usize,
    entries: RwLock<Option<crate::host::FastMap<AllocKey, u64>>>,
}

impl AllocCache {
    const fn new(most: usize) -> Self {
        Self {
            most,
            entries: RwLock::new(None),
        }
    }

    fn get_or_insert_with(
        &self,
        device: usize,
        desc: &D3D12_RESOURCE_DESC,
        query: impl FnOnce() -> u64,
    ) -> u64 {
        let key = AllocKey::from_desc(device, desc);
        {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            if let Some(bytes) = guard.as_ref().and_then(|map| map.get(&key).copied()) {
                return bytes;
            }
        }
        let bytes = query();
        if bytes != u64::MAX && self.most > 0 {
            let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
            let map = guard.get_or_insert_with(Default::default);
            if map.len() >= self.most && !map.contains_key(&key) {
                map.clear();
            }
            map.insert(key, bytes);
        }
        bytes
    }
}

/// The bytes the host device gives a resource described by `desc`
/// (`GetResourceAllocationInfo`'s size), remembered by the normalized
/// description and device: the answer is the device's for a description, and
/// the same texture shape is asked about several times as it is placed and
/// counted. `None` without a host device.
pub(crate) fn allocation_bytes(desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    static SIZES: AllocCache = AllocCache::new(ALLOC_CACHE_MOST);
    let host = crate::host::host()?;
    let device = host.device.as_raw() as usize;
    Some(SIZES.get_or_insert_with(device, desc, || {
        // SAFETY: a plain query on a live device.
        unsafe { host.device.GetResourceAllocationInfo(0, &[*desc]).SizeInBytes }
    }))
}

/// `resource`, made committed in a heap of `heap`'s properties, is counted
/// into `pool` until the host destroys it.
pub(crate) fn committed(pool: Pool, heap: &D3D12_HEAP_PROPERTIES, resource: &ID3D12Resource) {
    // SAFETY: a plain query of a live resource.
    let desc = unsafe { resource.GetDesc() };
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width.next_multiple_of(64 << 10)
    } else {
        let Some(bytes) = allocation_bytes(&desc) else { return };
        bytes
    };
    tag(resource, pool, place_of(heap), bytes);
}

/// `heap`, made for `pool` and used whole by it, is counted into it until
/// the host destroys it.
pub(crate) fn heap(pool: Pool, heap: &ID3D12Heap) {
    // SAFETY: a plain query of a live heap.
    let desc = unsafe { heap.GetDesc() };
    tag(heap, pool, place_of(&desc.Properties), desc.SizeInBytes);
}

/// A heap of `crate::heaps`' of `bytes` was made at `place`;
/// [`heap_of_pieces_gone`] when it is released.
pub(crate) fn heap_of_pieces(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A heap [`heap_of_pieces`] counted was released.
pub(crate) fn heap_of_pieces_gone(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// A piece of `bytes` of a heap of `crate::heaps`' at `place` was taken for
/// `pool`; [`piece_back`] when it is given back.
pub(crate) fn piece(pool: Pool, place: Place, bytes: u64) {
    add(pool, place, bytes);
    IN_HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A piece [`piece`] counted was given back.
pub(crate) fn piece_back(pool: Pool, place: Place, bytes: u64) {
    sub(pool as usize, place as usize, bytes);
    IN_HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// Counts `bytes` at `place` into `pool` until the host destroys `object`.
fn tag(object: &ID3D12Object, pool: Pool, place: Place, bytes: u64) {
    let tag = Box::into_raw(Box::new(Tag { methods: &METHODS, refs: AtomicU32::new(1), pool, place, bytes }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    // Counted first: the host may release the tag at once on a refusal.
    add(pool, place, bytes);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own and releases it when it destroys the object.
    if let Err(e) = unsafe { object.SetPrivateDataInterface(&KEY, &unknown) } {
        // `unknown` goes here and takes the bytes out again.
        if UNTAGGED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(error = %e, pool = pool.name(), bytes, "memory account: a host object takes no private data and is not counted (said once; counted)");
        }
    }
}

/// A counted object's pool, place and bytes: private data of the object, a
/// minimal COM object (its first field the table of `IUnknown`'s three
/// methods) whose last release takes the bytes out.
#[repr(C)]
struct Tag {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: Pool,
    place: Place,
    bytes: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Tag::query, add_ref: Tag::add_ref, release: Tag::release };

/// The key of a [`Tag`] in an object's private data.
const KEY: GUID = GUID::from_u128(0x2b7e_41c9_d305_4a86_b1f2_6c0e_93a5_d71b);

impl Tag {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Tag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Tag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        unsafe { &*this.cast::<Tag>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        let left = unsafe { &*this.cast::<Tag>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `tag`.
            let tag = unsafe { Box::from_raw(this.cast::<Tag>()) };
            sub(tag.pool as usize, tag.place as usize, tag.bytes);
        }
        left
    }
}

/// The account as it stands.
pub(crate) struct Account {
    /// Bytes by pool and place.
    pub(crate) pools: [[u64; 2]; N],
    /// The free space of the layer's heaps by place, and of it what is in
    /// the streamed textures' heaps (on the card).
    pub(crate) free: [u64; 2],
    pub(crate) streamed_free: u64,
}

impl Account {
    /// What the layer took at `place`: its pools and its heaps' free space.
    pub(crate) fn total(&self, place: Place) -> u64 {
        self.pools.iter().map(|p| p[place as usize]).sum::<u64>() + self.free[place as usize]
    }

    /// The pools at `place` with bytes, largest first.
    pub(crate) fn largest(&self, place: Place) -> Vec<(Pool, u64)> {
        let mut pools: Vec<(Pool, u64)> =
            POOLS.iter().map(|&p| (p, self.pools[p as usize][place as usize])).filter(|&(_, b)| b > 0).collect();
        pools.sort_by_key(|&(_, b)| std::cmp::Reverse(b));
        pools
    }
}

/// Reads the account: atomics, and D3D12 Memory Allocator's own counts
/// (`crate::texheap::bytes`, under the allocator's budget lock, which it
/// writes only when it asks the system for the budget; no lock of the
/// layer's).
pub(crate) fn now() -> Account {
    let mut pools = [[0u64; 2]; N];
    for (p, bytes) in pools.iter_mut().zip(&BYTES) {
        *p = [0, 1].map(|i| bytes[i].load(Ordering::Relaxed));
    }
    let free_of = |i: usize| HEAPS[i].load(Ordering::Relaxed).saturating_sub(IN_HEAPS[i].load(Ordering::Relaxed));
    let mut free = [free_of(0), free_of(1)];
    let [heaps, taken] = crate::texheap::bytes().unwrap_or_default();
    let streamed_free = heaps.saturating_sub(taken);
    pools[Pool::Streamed as usize][Place::Card as usize] += taken;
    free[Place::Card as usize] += streamed_free;
    Account { pools, free, streamed_free }
}

/// The title's write-combined heap's allocator object, 0 until named
/// ([`title_wc_heap`]).
static TITLE_WC_HEAP: AtomicU64 = AtomicU64::new(0);

/// Names the title's write-combined heap's allocator (the object's address;
/// `larp_game::hooks::Capacities::wc_heap_allocator`), for the line's
/// reading of how full that heap is: the title stops at a break when an
/// allocation finds no room in it.
pub fn title_wc_heap(allocator: usize) {
    TITLE_WC_HEAP.store(allocator as u64, Ordering::Relaxed);
}

/// The title's write-combined heap as its allocator counts it: bytes
/// handed out, the heap's size, and the largest allocation made so far.
/// Zeros before the title made the heap.
fn title_wc_heap_use() -> Option<[u64; 3]> {
    let allocator = TITLE_WC_HEAP.load(Ordering::Relaxed) as usize;
    if allocator == 0 {
        return None;
    }
    // SAFETY: a static object of the title's image, named by the build's
    // table; three aligned u64 fields the title writes under its own lock,
    // read here as figures for a log line.
    Some([88, 48, 128].map(|at| unsafe { ((allocator + at) as *const u64).read_volatile() }))
}

/// How often the line is written.
const EVERY: Duration = Duration::from_secs(30);
/// How often the line is written when `LARP_MEM_LOG=1` is set in release builds.
const EVERY_MEM_LOG: Duration = Duration::from_secs(10);
/// How often the line is written automatically at `INFO` while VRAM stays over
/// budget without `LARP_MEM_LOG=1` (`Darner 7316251ca3`).
const EVERY_OVER: Duration = Duration::from_secs(300);

fn mem_log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MEM_LOG").as_deref() == Ok("1"))
}

/// Returns `Some(as_info)` when `second()` should emit the pool summary now.
fn should_log_summary(force_info: bool, debug: bool, over: bool, passed: bool, now: u64, last: u64) -> Option<bool> {
    if !force_info && !debug && !over {
        return None;
    }
    let every = if force_info {
        EVERY_MEM_LOG
    } else if debug {
        EVERY
    } else {
        EVERY_OVER
    };
    if !passed && now < last.saturating_add(every.as_millis() as u64) {
        return None;
    }
    Some(force_info || over)
}

/// When the line was last written, in milliseconds from [`START`]; whether
/// the card's use was above its budget at the last look.
static START: OnceLock<Instant> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static OVER: AtomicBool = AtomicBool::new(false);

/// Once a second (the frame line's): writes the account's line every
/// [`EVERY`] (at `DEBUG`), every [`EVERY_MEM_LOG`] when `LARP_MEM_LOG=1`
/// (at `INFO`), and automatically at `INFO` whenever `used > budget`
/// (immediately on crossing, then every [`EVERY_OVER`]).
pub(crate) fn second() {
    let force_info = mem_log_enabled();
    let debug = tracing::enabled!(tracing::Level::DEBUG);
    let groups = crate::host::host().and_then(|h| h.video_memory_groups());
    let over = groups.is_some_and(|[own, _]| own[1] > own[0]);
    let was_over = OVER.swap(over, Ordering::Relaxed);
    let passed = over && !was_over;
    if !force_info && !debug && !over {
        return;
    }
    let start = *START.get_or_init(Instant::now);
    let now = start.elapsed().as_millis() as u64;
    let Some(as_info) = should_log_summary(force_info, debug, over, passed, now, WRITTEN.load(Ordering::Relaxed)) else {
        return;
    };
    WRITTEN.store(now, Ordering::Relaxed);
    line(groups, passed, as_info);
}

/// The account's line. The kept mip textures' bytes in it are read under
/// the mip handles' lock (`crate::mips::kept_bytes`): once a line, not by
/// the panel.
fn line(groups: Option<[[u64; 4]; 2]>, passed: bool, as_info: bool) {
    let mb = |b: u64| b >> 20;
    let a = now();
    let kept = crate::mips::kept_bytes();
    let list = |place: Place| {
        a.largest(place)
            .iter()
            .map(|&(p, b)| {
                if p == Pool::Streamed {
                    format!("{} {} (kept mip textures {})", p.name(), mb(b), mb(kept))
                } else {
                    format!("{} {}", p.name(), mb(b))
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let card = a.total(Place::Card);
    let system = groups.map_or_else(
        || "the system reports no figures".to_owned(),
        |[own, shared]| {
            format!(
                "the system's count: the card's own memory in use {} of a budget of {}, the PC's shared with the card in \
                 use {} of {}; on the card and in no pool (the runtime's and the driver's, DLSS's, the swap chain, \
                 pipelines, descriptor heaps): {}",
                mb(own[1]),
                mb(own[0]),
                mb(shared[1]),
                mb(shared[0]),
                (own[1] as i64 - card as i64) / (1 << 20)
            )
        },
    );
    let msg = format!(
        "the layer's memory on the host device, MB{}: on the card {}: {}; free in the layer's heaps there {} (of it in the \
         streamed textures' heaps {}); in the PC's memory {}: {}; free in the layer's heaps there {}; {}{}{}{}",
        if passed { ", as the card's use passes its budget" } else { "" },
        mb(card),
        list(Place::Card),
        mb(a.free[0]),
        mb(a.streamed_free),
        mb(a.total(Place::Pc)),
        list(Place::Pc),
        mb(a.free[1]),
        system,
        match title_wc_heap_use() {
            Some([used, size, largest]) if size > 0 => format!(
                "; the title's write-combined heap: {} of {} handed out, its largest allocation {}{}",
                mb(used),
                mb(size),
                mb(largest),
                match crate::wcdemand::figures() {
                    Some(([now, most, outside, refused], [commits, commit_ms, decommits, decommit_ms])) => format!(
                        ", committed for it {} (at most {}), {outside} pages committed for an access outside an \
                         allocation, {refused} commits refused, {commits:.1} commits ({commit_ms:.3} ms) and \
                         {decommits:.1} decommits ({decommit_ms:.3} ms) a frame",
                        mb(now),
                        mb(most)
                    ),
                    None => ", committed whole".to_owned(),
                }
            ),
            _ => String::new(),
        },
        match UNTAGGED.load(Ordering::Relaxed) {
            0 => String::new(),
            n => format!("; {n} objects not counted (they took no private data)"),
        },
        crate::cardmem::line(&a, kept)
    );
    if as_info {
        tracing::info!("{msg}");
    } else {
        tracing::debug!("{msg}");
    }
}

#[cfg(test)]
mod summary_log_tests {
    use super::should_log_summary;

    #[test]
    fn logs_info_on_budget_crossing_and_every_five_minutes_without_mem_log() {
        assert_eq!(should_log_summary(false, false, false, false, 60_000, 0), None);
        assert_eq!(should_log_summary(false, false, true, true, 12_000, 0), Some(true));
        assert_eq!(should_log_summary(false, false, true, false, 12_000 + 299_999, 12_000), None);
        assert_eq!(should_log_summary(false, false, true, false, 12_000 + 300_000, 12_000), Some(true));
        assert_eq!(should_log_summary(false, true, false, false, 15_000, 0), None);
        assert_eq!(should_log_summary(false, true, false, false, 30_000, 0), Some(false));
        assert_eq!(should_log_summary(false, true, true, false, 30_000, 0), Some(true));
        assert_eq!(should_log_summary(true, false, false, false, 10_000, 0), Some(true));
        assert_eq!(should_log_summary(true, false, false, false, 9_999, 0), None);
    }
}

#[cfg(test)]
mod allocation_cache_tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

    use super::{ALLOC_CACHE_MOST, AllocCache, AllocKey};

    fn sample_desc() -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 65536,
            Width: 1024,
            Height: 512,
            DepthOrArraySize: 4,
            MipLevels: 10,
            Format: DXGI_FORMAT(87),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        }
    }

    fn desc_with_padding(base: &D3D12_RESOURCE_DESC, fill: u8) -> D3D12_RESOURCE_DESC {
        let mut raw = std::mem::MaybeUninit::<D3D12_RESOURCE_DESC>::uninit();
        let ptr = raw.as_mut_ptr();
        // SAFETY: `ptr` points to allocated storage of `D3D12_RESOURCE_DESC`.
        unsafe {
            std::ptr::write_bytes(ptr.cast::<u8>(), fill, size_of::<D3D12_RESOURCE_DESC>());
            (&raw mut (*ptr).Dimension).write(base.Dimension);
            (&raw mut (*ptr).Alignment).write(base.Alignment);
            (&raw mut (*ptr).Width).write(base.Width);
            (&raw mut (*ptr).Height).write(base.Height);
            (&raw mut (*ptr).DepthOrArraySize).write(base.DepthOrArraySize);
            (&raw mut (*ptr).MipLevels).write(base.MipLevels);
            (&raw mut (*ptr).Format).write(base.Format);
            (&raw mut (*ptr).SampleDesc).write(base.SampleDesc);
            (&raw mut (*ptr).Layout).write(base.Layout);
            (&raw mut (*ptr).Flags).write(base.Flags);
            raw.assume_init()
        }
    }

    #[test]
    fn key_normalization_ignores_padding_and_distinguishes_every_field() {
        let base = sample_desc();
        let pad_aa = desc_with_padding(&base, 0xAA);
        let pad_55 = desc_with_padding(&base, 0x55);
        let k_base = AllocKey::from_desc(0x1000, &base);
        assert_eq!(k_base, AllocKey::from_desc(0x1000, &pad_aa));
        assert_eq!(k_base, AllocKey::from_desc(0x1000, &pad_55));

        assert_ne!(k_base, AllocKey::from_desc(0x2000, &base), "device");

        let mut variants = [base; 11];
        variants[0].Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        variants[1].Alignment = 4096;
        variants[2].Width = 2048;
        variants[3].Height = 256;
        variants[4].DepthOrArraySize = 6;
        variants[5].MipLevels = 1;
        variants[6].Format = DXGI_FORMAT(28);
        variants[7].SampleDesc.Count = 4;
        variants[8].SampleDesc.Quality = 2;
        variants[9].Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        variants[10].Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        for (idx, variant) in variants.iter().enumerate() {
            assert_ne!(
                k_base,
                AllocKey::from_desc(0x1000, variant),
                "field variant {idx} must produce a distinct key"
            );
        }
    }

    #[test]
    fn cache_hits_evicts_at_capacity_and_skips_invalid_sentinel() {
        assert_eq!(ALLOC_CACHE_MOST, 1 << 16);
        let cache = AllocCache::new(3);
        let mut d0 = sample_desc();
        let pad0 = desc_with_padding(&d0, 0xCC);
        let mut calls = 0usize;

        let b0 = cache.get_or_insert_with(0x1000, &d0, || {
            calls += 1;
            4096
        });
        assert_eq!((b0, calls), (4096, 1));

        // Same fields with different padding bytes hit without calling `query`.
        let b0_hit = cache.get_or_insert_with(0x1000, &pad0, || {
            calls += 1;
            9999
        });
        assert_eq!((b0_hit, calls), (4096, 1));

        // Different device pointer misses.
        let b_dev2 = cache.get_or_insert_with(0x2000, &d0, || {
            calls += 1;
            8192
        });
        assert_eq!((b_dev2, calls), (8192, 2));

        // `u64::MAX` invalid allocation size is returned without polluting the cache.
        d0.Width = 9999;
        assert_eq!(
            cache.get_or_insert_with(0x1000, &d0, || {
                calls += 1;
                u64::MAX
            }),
            u64::MAX
        );
        assert_eq!(calls, 3);
        assert_eq!(
            cache.get_or_insert_with(0x1000, &d0, || {
                calls += 1;
                16384
            }),
            16384
        );
        assert_eq!(calls, 4);
        assert_eq!(cache.entries.read().unwrap().as_ref().unwrap().len(), 3);

        // Existing entry hit at full capacity does not evict.
        assert_eq!(
            cache.get_or_insert_with(0x1000, &pad0, || {
                calls += 1;
                0
            }),
            4096
        );
        assert_eq!(calls, 4);

        // Inserting a 4th distinct key clears the cache to bound memory at `most`.
        d0.Width = 4096;
        assert_eq!(
            cache.get_or_insert_with(0x1000, &d0, || {
                calls += 1;
                32768
            }),
            32768
        );
        assert_eq!(calls, 5);
        assert_eq!(cache.entries.read().unwrap().as_ref().unwrap().len(), 1);

        // Previously cached key was evicted and queries again.
        assert_eq!(
            cache.get_or_insert_with(0x1000, &pad0, || {
                calls += 1;
                4096
            }),
            4096
        );
        assert_eq!(calls, 6);
    }
}
