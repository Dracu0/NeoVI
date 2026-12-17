//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Uploads>,
    host: Option<crate::host::HostList>,
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    gate: Vec<PendingWait>,
    /// A submission took the host side since the title last reset the
    /// list; then whether what it took did work besides the title's
    /// pipeline syncs (`crate::host::HostList::untouched`).
    taken: std::sync::atomic::AtomicBool,
    worked: std::sync::atomic::AtomicBool,
    /// The title's waits for earlier work (pipeline sync 0x420) recorded
    /// since its last reset ([`sync_wait`]).
    syncs: std::sync::atomic::AtomicU32,
    recorded: RecordedCounts,
    /// With `LARP_DEFER_LISTS=1`/`auto`, of a title's list: its calls written
    /// down ([`thin`]); it has no host list then.
    thin: thin::Front,
}

// Keep the hot counters on the recording list. Only publish at recording
// boundaries, including abandoned recordings and lists released without Close.
#[derive(Default)]
struct RecordedCounts {
    draws: std::sync::atomic::AtomicU64,
    dispatches: std::sync::atomic::AtomicU64,
}

impl RecordedCounts {
    fn publish(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        for (local, total) in [(&self.draws, &DRAWS), (&self.dispatches, &DISPATCHES)] {
            let count = local.swap(0, Relaxed);
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
    }
}

impl Drop for List {
    fn drop(&mut self) {
        self.recorded.publish();
        crate::dlssfg::discard_recording(std::ptr::from_ref(self).cast());
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
struct Part {
    waits: Vec<PendingWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    // A title list written down: the list of ours, its stream translated so far.
    let this = thin::for_external(this);
    if this.is_null() {
        return;
    }
    let ptr = this.cast_mut().cast::<List>();
    // SAFETY: the title passes one of our lists; a command list is recorded
    // by one thread at a time and `host` / `state` are disjoint fields.
    let Some(list) = (unsafe { (*ptr).host.as_ref() }) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if !waits_in(list) {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// The host lists a title list was recorded into, as the addresses the
/// host knows them by: its earlier parts, then the one it records in.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_parts(this: This) -> Vec<usize> {
    use windows::core::Interface;
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    (list.earlier.iter().map(|p| &p.host).chain(list.host.as_ref()))
        .map(|h| h.list.as_raw() as usize)
        .collect()
}

/// The host list behind a title list, if there is a host GPU.
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let this = thin::for_external(this);
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// All the host lists a closed title list was recorded into, in order: its
/// earlier parts (cut at its value writes and waits), then its current
/// one. For a submission that runs them at once, which takes only lists
/// without waits.
pub(crate) fn host_lists_of<'a>(this: This) -> Vec<&'a crate::host::HostList> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    list.earlier.iter().map(|p| &p.host).chain(list.host.as_ref()).collect()
}

/// Whether submission of this title list orders the whole batch behind
/// earlier work on the other host queue.
pub(crate) fn has_setup_sync(this: This) -> bool {
    // SAFETY: the submitter passes a closed title list or null.
    !this.is_null()
        && unsafe { &*this.cast::<List>() }.syncs.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// Runs `f` on the host list and draw state of the title's list `this`, if it is one of
/// ours (its function table is ours) and has a host list: for work of the layer's that a
/// hooked call of the title records in the middle of the list (`crate::rt`).
pub(crate) fn with_recording<R>(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) -> R,
) -> Option<R> {
    // A title list written down (its table is not one of the two below): the list of ours.
    let this = if this.is_null() { this } else { thin::for_external(this) };
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes a command list, ours or not: an object whose first field is
    // its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    if table != LIST_FUNCTIONS.0.as_ptr().cast() && table != NEWER_LIST_FUNCTIONS.0.as_ptr().cast() {
        return None;
    }
    // SAFETY: one of our lists, by its table.
    let list = unsafe { &*this.cast::<List>() };
    let host = list.host.as_ref()?;
    host.note_gpu_work();
    host.bump_indirect_epoch();
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    Some(f(host, &mut state))
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
pub(crate) struct Detached {
    host: crate::host::HostList,
    recording: std::sync::Arc<SplitRecording>,
}

// Each wait can release a different part first. Descriptor slots and upload
// addresses stay live until the last owner retires, in any submission order.
struct SplitRecording {
    state: crate::draw::State,
    _uploads: Uploads,
}

#[derive(Default)]
struct Uploads {
    blocks: Vec<Vec<u8>>,
    cursor: usize,
}

impl Uploads {
    fn allocate(&mut self, size: usize, align: usize) -> *mut u8 {
        const PAGE: usize = 64 * 1024;
        let small = size <= PAGE / 2 && align <= 4096;
        if small && let Some(page) = self.blocks.last_mut() {
            let at = page.as_mut_ptr().wrapping_add(self.cursor);
            let pad = at.align_offset(align);
            if self.cursor + pad + size <= page.len() {
                self.cursor += pad + size;
                return at.wrapping_add(pad);
            }
        }
        let mut block = vec![0; if small { PAGE } else { size + align }];
        let base = block.as_mut_ptr();
        let pad = base.align_offset(align);
        self.cursor = pad + size;
        self.blocks.push(block);
        base.wrapping_add(pad)
    }

    fn push(&mut self, block: Vec<u8>) {
        self.cursor = block.len();
        self.blocks.push(block);
    }
}

impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
unsafe impl Send for Idle {}

/// Host lists that have run, given back (`crate::host::HostList::release`:
/// closed, holding no allocator): the host side of a list a queue held, or
/// of a part of a list cut at a wait, is taken from the title's list at its
/// submission, and the title's list needs another. Each was made new and
/// thrown away after its run: a hundred a frame in gameplay, each two
/// command allocators and two lists, and for four in ten a budget and an
/// argument buffer (one run: "104 host lists made 21.2 ms" a frame, and the
/// graphics kernel's time to free them). Kept by type, graphics then
/// compute (`HostList::compute`): a list is only ever given to a title list
/// of its own type, which is its queue's.
static IDLE: std::sync::Mutex<([Vec<Idle>; 2], u64)> =
    std::sync::Mutex::new(([Vec::new(), Vec::new()], 0));
// Skip releasing a list for the pool when its list count is already full.
// Insertion still checks both limits with IDLE locked.
static IDLE_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps no scratch chunks over a reset). The count is
/// above what a frame's flights hold at once, not a budget: a list dropped
/// here is made again at the next need, with its prelude's list and its
/// budget and argument buffers, and on Microsoft's runtime each
/// of those is an allocation of the graphics kernel's own, mapped into the
/// card's address space and unmapped again (one run, native Windows, at
/// 128: 45 host lists made a frame, 250 allocations a second, the card
/// running packets 8% of the time; under vkd3d-proton they are pieces of
/// larger allocations and 7 lists a frame were made).
const IDLE_MOST: (usize, u64) = (1024, 256 << 20);

/// Keep enough cleared draw states for the observed ~100-list gameplay load,
/// without inheriting the much larger host-list retention ceiling.
const SPARE_STATES_MOST: usize = 128;

const IDLE_TRIM_NORMAL: usize = 96;
const IDLE_TRIM_PRESSURE: usize = 24;
const SPARE_STATES_TRIM_NORMAL: usize = 32;
const SPARE_STATES_TRIM_PRESSURE: usize = 8;

fn split_caps(lens: [usize; 2], total_cap: usize) -> [usize; 2] {
    if lens[0] + lens[1] <= total_cap {
        return lens;
    }
    let half = total_cap / 2;
    if lens[0] <= half {
        [lens[0], (total_cap - lens[0]).min(lens[1])]
    } else if lens[1] <= half {
        [(total_cap - lens[1]).min(lens[0]), lens[1]]
    } else {
        [total_cap - half, half]
    }
}

/// Trims idle host lists and cleared draw states outside their locks, keeping
/// the hottest LIFO tail entries. Called from `host::sweep()`.
pub(crate) fn trim_idle() {
    let pressure = crate::cardmem::under_pressure() || crate::heaps::low_ram();
    let idle_cap = if pressure {
        IDLE_TRIM_PRESSURE
    } else {
        IDLE_TRIM_NORMAL
    };
    let states_cap = if pressure {
        SPARE_STATES_TRIM_PRESSURE
    } else {
        SPARE_STATES_TRIM_NORMAL
    };
    let dropped_idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let lens = [idle.0[0].len(), idle.0[1].len()];
        let total = lens[0] + lens[1];
        if total <= idle_cap {
            Vec::new()
        } else {
            let caps = split_caps(lens, idle_cap);
            let mut dropped = Vec::with_capacity(total - idle_cap);
            let mut freed_bytes = 0u64;
            for (pool, cap) in idle.0.iter_mut().zip(caps) {
                if pool.len() > cap {
                    let excess = pool.len() - cap;
                    for item in pool.drain(..excess) {
                        freed_bytes = freed_bytes.saturating_add(item.1);
                        dropped.push(item);
                    }
                }
            }
            idle.1 = idle.1.saturating_sub(freed_bytes);
            if idle.0[0].len() + idle.0[1].len() < IDLE_MOST.0 {
                IDLE_FULL.store(false, std::sync::atomic::Ordering::Release);
            }
            dropped
        }
    };
    if !dropped_idle.is_empty() {
        crate::renderopt::reap_any(dropped_idle);
    }
    let dropped_states = {
        let mut spare = SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() <= states_cap {
            Vec::new()
        } else {
            let excess = spare.len() - states_cap;
            spare.drain(..excess).collect()
        }
    };
    if !dropped_states.is_empty() {
        crate::renderopt::reap_any(dropped_states);
    }
}

/// Draw states of lists that have run, cleared (`State::clear`), for the
/// title's lists whose state goes with their submission ([`detach`]): a
/// state taken new there grew its vectors and maps again in every
/// recording. At most [`SPARE_STATES_MOST`] of them.
static SPARE_STATES: std::sync::Mutex<Vec<crate::draw::State>> = std::sync::Mutex::new(Vec::new());

/// A cleared draw state ([`SPARE_STATES`]), or a new one.
fn spare_state() -> crate::draw::State {
    let spare = SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner()).pop();
    spare.unwrap_or_default()
}

/// A host list that has run and was given back ([`IDLE`]), if one of the
/// type asked for (`compute`, as `HostList::compute`) is kept.
fn idle_list(compute: bool) -> Option<crate::host::HostList> {
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    let Idle(list, bytes) = idle.0[usize::from(compute)].pop()?;
    if idle.0[0].len() + idle.0[1].len() == IDLE_MOST.0 - 1 {
        IDLE_FULL.store(false, std::sync::atomic::Ordering::Release);
    }
    idle.1 -= bytes;
    Some(list)
}

/// Whether the host lists of a title list of `kind` are compute ones
/// (`HostList::compute`): the type of the queue it is submitted to.
fn compute_for(kind: u32) -> bool {
    crate::queues::allocator_kind(kind == 2) == crate::allocators::COMPUTE
}

/// A host list open for recording on one of this thread's allocators (for
/// the part after a cut), of the type asked for (`compute`, as the part
/// before it): one that has run, or a new one.
fn fresh_list(compute: bool) -> Option<crate::host::HostList> {
    match idle_list(compute) {
        Some(list) => {
            list.open();
            Some(list)
        }
        None => crate::host::host().and_then(|h| h.new_list_for(compute).ok()),
    }
}

/// A closed host list on no allocator, for a title list whose host side a
/// submission takes: the title's next call on its list is a reset, which
/// opens it on the thread that records ([`reset`]). Of the type asked for
/// (`compute`, as the one it replaces); one that has run, or a new one.
fn spare_list(compute: bool) -> Option<crate::host::HostList> {
    idle_list(compute)
        .or_else(|| crate::host::host().and_then(|h| h.new_closed_list_for(compute).ok()))
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are given back
/// (their allocators with them) and kept for [`fresh_list`] and
/// [`spare_list`].
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    let mut ran_bits = [0u64; 4];
    let mut ran_large = false;
    for &idx in ran {
        if idx < 256 {
            ran_bits[idx >> 6] |= 1u64 << (idx & 63);
        } else {
            ran_large = true;
        }
    }
    let was_ran = |i: usize| -> bool {
        if i < 256 {
            (ran_bits[i >> 6] & (1u64 << (i & 63))) != 0
        } else {
            ran_large && ran.contains(&i)
        }
    };
    for (i, Detached { host, recording }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named
        // (the state cleared as dropping it did, and kept for another).
        if let Some(SplitRecording { mut state, .. }) = std::sync::Arc::into_inner(recording) {
            state.clear();
            let mut spare = SPARE_STATES.lock().unwrap_or_else(|e| e.into_inner());
            if spare.len() < SPARE_STATES_MOST {
                spare.push(state);
            }
        }

        if !was_ran(i) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
            continue;
        }
        if IDLE_FULL.load(std::sync::atomic::Ordering::Acquire) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsOver, 1);
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes; and its allocators' leases.
        host.release();
        let bytes = host.scratch_kept();
        let pool = usize::from(host.compute);
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let kept = idle.0[0].len() + idle.0[1].len();
        if kept < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            idle.0[pool].push(Idle(host, bytes));
            idle.1 += bytes;
            if kept + 1 == IDLE_MOST.0 {
                IDLE_FULL.store(true, std::sync::atomic::Ordering::Release);
            }
        } else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::HostListsOver, 1);
        }
    }
}

/// A wait for a memory value recorded into list `this`: the list is cut
/// there (`crate::queue`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
///
/// The host list after a wait begins with no barrier: what another queue
/// wrote before the value, ordered on the console by the signal and the
/// wait alone, ran in an earlier `ExecuteCommandLists` call, whose
/// completion orders it (`crate::barriers`, the module header).
///
/// A bottom-of-pipe value write that a queue may wait for ends its host
/// list too ([`end_at_write`]), so that a waiter goes behind what was
/// recorded before the write and nothing after it.
fn cut(this: This, wait: ValueWait) {
    let wait = PendingWait::new(wait);
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    list.state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .flush_kept(current);
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list(current.compute) else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("command lists: no host list for the part after a wait; the wait moves to the part's start (said once)"));
        list.gate.push(wait);
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(parts = list.earlier.len() + 2, "command lists: a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
        if !open.is_empty() {
            host.note_gpu_work();
        }
        crate::query::take_over(host, open);
    }
}

/// The memory value waits have named, as the 8-byte words they read: a
/// bottom-of-pipe value write into one of them ends its host list
/// ([`end_at_write`]). The title waits for values in slots it keeps for
/// the purpose and writes them every frame (its cross-queue fences), so a
/// slot is named by the first frame's waits; a write into a slot no wait
/// has named yet counts when its flight has run, later than its place,
/// never earlier.
static WAITED: std::sync::Mutex<std::collections::BTreeMap<u64, WaitWord>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[derive(Default)]
struct WaitWord {
    pending: usize,
    retired: bool,
}

/// Moves with the wait from the recording list through submission to the held queue.
/// Reset, cancellation and completion all release the same registration.
#[derive(Debug)]
pub(crate) struct PendingWait(ValueWait);

impl std::ops::Deref for PendingWait {
    type Target = ValueWait;

    fn deref(&self) -> &ValueWait {
        &self.0
    }
}

fn wait_words(address: u64, bytes: usize) -> impl Iterator<Item = u64> {
    (address & !7..address.saturating_add(bytes as u64)).step_by(8)
}

impl PendingWait {
    fn new(wait: ValueWait) -> Self {
        let (address, bytes) = wait.place();
        if address != 0 {
            let mut words = WAITED.lock().unwrap_or_else(|e| e.into_inner());
            for word in wait_words(address as u64, bytes) {
                let entry = words.entry(word).or_default();
                entry.pending += 1;
                entry.retired = false;
            }
        }
        Self(wait)
    }
}

impl Drop for PendingWait {
    fn drop(&mut self) {
        let (address, bytes) = self.place();
        if address == 0 {
            return;
        }
        let mut words = WAITED.lock().unwrap_or_else(|e| e.into_inner());
        for word in wait_words(address as u64, bytes) {
            if let Some(entry) = words.get_mut(&word) {
                entry.pending -= 1;
                if entry.retired && entry.pending == 0 {
                    words.remove(&word);
                }
            }
        }
    }
}

fn waited(address: u64, bytes: usize) -> bool {
    let words = WAITED.lock().unwrap_or_else(|e| e.into_inner());
    wait_words(address, bytes).any(|word| words.contains_key(&word))
}

/// Retire only fully freed words. Pending waits retain the split point until
/// the last one drops, unless a new recording has named the word again.
pub(crate) fn prune_waited(start: u64, end: u64) {
    let end = end & !7;
    if start >= end {
        return;
    }
    let mut words = WAITED.lock().unwrap_or_else(|e| e.into_inner());
    let mut next = start;
    while let Some((&word, entry)) = words.range_mut(next..end).next() {
        next = word + 8;
        if entry.pending == 0 {
            words.remove(&word);
        } else {
            entry.retired = true;
        }
    }
}

#[test]
fn freed_words_keep_pending_waits_until_drop_and_respect_reuse() {
    let address = 0x7ffe_0000_0000;
    let wait = ValueWait { address, comparison: 3, reference: 1, mask: None };
    let a = PendingWait::new(wait);
    let b = PendingWait::new(wait);
    crate::watch::evict_range(address as usize, 65536);
    drop(a);
    assert!(waited(address, 8));
    drop(b);
    assert!(!waited(address, 8));
    let old = PendingWait::new(wait);
    prune_waited(address, address + 8);
    drop(PendingWait::new(wait));
    drop(old);
    assert!(waited(address, 8));
    prune_waited(address, address + 8);
    assert!(!waited(address, 8));
}

/// A bottom-of-pipe value write into memory a value wait has named
/// ([`WAITED`]), recorded into list `this`: on the console it is made when
/// the work recorded before it in the queue has run, and a queue waiting
/// for it goes on from there, while the work recorded after it runs on.
/// So the host list so far takes the write as its last thing, is closed
/// and kept as a part of its own ([`Part`], with no wait before the part
/// after it), and the title's calls record into a new host list from here
/// on, which takes what the title set so far, as at a wait ([`cut`]). The
/// submission sends the lists in groups, a fence signal behind each list
/// that ends at such a write (`crate::host::Host::submit`), and a queue
/// waiting for the value goes behind that signal.
///
/// With nothing recorded since a part that ended at a write, and no wait
/// between, the write joins that part: nothing lies between the two
/// places. Without a new host list the write stays in the host list it was
/// recorded in and counts when that one has run (said once, counted).
fn end_at_write(this: This, address: u64, what: Written, bytes: usize) {
    use crate::queues::{WRITE_ENDED, WRITE_JOINED, WRITE_NO_LIST, write};
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    list.state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .flush_kept(current);
    if list.gate.is_empty()
        && current.untouched()
        && let Some(last) = list.earlier.last()
        && last.host.ends_at_write()
    {
        defer_write_on(&last.host, address, what, bytes);
        write(WRITE_JOINED);
        return;
    }
    defer_write_on(current, address, what, bytes);
    let Some(fresh) = fresh_list(current.compute) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "command lists: no host list for the part after a bottom-of-pipe write; it counts when its list has run \
                 (said once)"
            )
        });
        write(WRITE_NO_LIST);
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    current.end_at_write();
    current.close();
    static ENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(
            parts = list.earlier.len() + 2,
            address = format_args!("{address:#x}"),
            "command lists: a host list ends at a bottom-of-pipe write a queue may wait for"
        );
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
        if !open.is_empty() {
            host.note_gpu_work();
        }
        crate::query::take_over(host, open);
    }
    write(WRITE_ENDED);
}

/// Whether title list `list` recorded a wait for a memory value: then a
/// submission gives it to its queue part by part ([`detach_parts`]).
fn waits_in(list: &List) -> bool {
    !list.gate.is_empty() || list.earlier.iter().any(|p| !p.waits.is_empty())
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    waits_in(unsafe { &*this.cast::<List>() })
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
pub(crate) type Parts = Vec<(Vec<PendingWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has no wait and its host lists are in the entry being filled;
/// otherwise the second naming is dropped (logged once).
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its host lists are (entry, places), or none
    // for a list with a wait.
    let mut seen = crate::host::FastMap::<This, Option<(usize, Vec<usize>)>>::default();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(at) = seen.get(&this) {
            match at {
                Some((entry, places)) if entry + 1 == parts.len() => parts[*entry].2.extend_from_slice(places),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            "command lists: a list named twice by a submission that waits for memory values runs once \
                             (said once)"
                        )
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let compute = list
            .host
            .as_ref()
            .map_or_else(|| compute_for(list.kind), |host| host.compute);
        let Some(fresh) = spare_list(compute) else {
            continue;
        };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        taking(list, list.earlier.first().map_or(&host, |part| &part.host));
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let spare = spare_state();
        let state = std::mem::replace(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()), spare);
        let recording = std::sync::Arc::new(SplitRecording { state, _uploads: uploads });
        let single = gate.is_empty() && earlier.iter().all(|part| part.waits.is_empty());
        let mut pieces: Vec<(Vec<PendingWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        recording: recording.clone(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                recording,
            },
        ));
        let mut places = Vec::new();
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            places.push(place);
        }
        seen.insert(this, single.then(|| (parts.len() - 1, places)));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// A submission takes `host`, the first host list of title list `list`:
/// it is told what the title's list holds that the host lists do not show
/// ([`crate::host::Repeat`]). A list submitted again with no reset since
/// (the title's setup lists, recorded once) has a host side given back by
/// then, holding nothing (it is not run): what its first submission ran is
/// not run again, but its pipeline syncs are ([`crate::host::Host`]'s
/// submission).
fn taking(list: &List, host: &crate::host::HostList) {
    use std::sync::atomic::Ordering::Relaxed;
    let again = list.taken.swap(true, Relaxed);
    if !again {
        list.worked.store(!host.untouched(), Relaxed);
    }
    host.mark(crate::host::Repeat {
        syncs: list.syncs.load(Relaxed) > 0,
        again,
        worked: again && list.worked.load(Relaxed),
    });
}

/// Takes the host sides of submitted lists without waits for memory values
/// (each once, however often the submission names it) and leaves each list
/// a closed host list for its next reset ([`spare_list`]): what was taken,
/// and which of them run in what order. A list cut at its bottom-of-pipe
/// writes ([`end_at_write`]) gives its parts in order, its upload memory and
/// draw state going with the last.
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<Detached> = Vec::new();
    // The lists taken, with the places of their host lists in `taken`.
    let mut seen = crate::host::FastMap::<This, std::ops::Range<usize>>::default();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(places) = seen.get(&this) {
            order.extend(places.clone());
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let compute = list
            .host
            .as_ref()
            .map_or_else(|| compute_for(list.kind), |host| host.compute);
        let Some(fresh) = spare_list(compute) else {
            continue;
        };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        taking(list, list.earlier.first().map_or(&host, |part| &part.host));
        let earlier = std::mem::take(&mut list.earlier);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let spare = spare_state();
        let state = std::mem::replace(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()), spare);
        let recording = std::sync::Arc::new(SplitRecording { state, _uploads: uploads });
        let start = taken.len();
        for part in earlier {
            taken.push(Detached {
                host: part.host,
                recording: recording.clone(),
            });
        }
        taken.push(Detached {
            host,
            recording,
        });
        let places = start..taken.len();
        order.extend(places.clone());
        seen.insert(this, places);
    }
    (taken, order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command lists: console command list made");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command lists: made");
    if thin::on() {
        let mut list = boxed(kind, pipeline, Made::Front);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, Made::Title), iid, &LIST_IIDS, out)
}

/// How a list is made ([`boxed`]).
#[derive(Clone, Copy, PartialEq)]
enum Made {
    /// A title's, recording into a host list.
    Title,
    /// A title's whose calls are written down ([`thin`]): no host list.
    Front,
    /// Ours, that a written-down recording is made on ([`thin`]): a host
    /// list closed, opened by the recording's first call (a reset).
    Back,
}

/// A list of ours for [`thin`] to make recordings on.
fn back_list_boxed(kind: u32) -> Box<List> {
    boxed(kind, std::ptr::null(), Made::Back)
}

fn boxed(kind: u32, pipeline: This, made: Made) -> Box<List> {
    Box::new(List {
        object: match (crate::device::newer(), made == Made::Front) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            (false, true) => Object::new(&THIN_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        host: match made {
            Made::Title => crate::host::host().and_then(|h| match h.new_list_for(kind == 2) {
                Ok(list) => Some(list),
                Err(e) => {
                    tracing::warn!(error = %e, "command lists: no host command list");
                    None
                }
            }),
            Made::Front => None,
            Made::Back => spare_list(compute_for(kind)),
        },
        state: {
            let mut state = crate::draw::State::default();
            state.reset(pipeline);
            std::sync::Mutex::new(state)
        },
        earlier: Vec::new(),
        gate: Vec::new(),
        taken: std::sync::atomic::AtomicBool::new(false),
        worked: std::sync::atomic::AtomicBool::new(false),
        syncs: std::sync::atomic::AtomicU32::new(0),
        recorded: Default::default(),
        thin: thin::Front::default(),
    })
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _zone = larp_tracy::zone!("list: close");
    // SAFETY: Close receives a live title list.
    unsafe { &*this.cast::<List>() }.recorded.publish();
    if let Some(host) = host_list(this) {
        // SAFETY: the title passes one of our lists.
        let state = unsafe { &(*this.cast::<List>()).state };
        state.lock().unwrap_or_else(|e| e.into_inner()).flush_kept(host);
        host.close_title();
    }
    S_OK
}
/// `LARP_RECORD_PRIORITY` (`crate::perf_flags::record_priority`): a thread
/// that resets a command list records the title's frame; raise it to `HIGHEST`
/// (matching the title's job threads) at most once per frame per thread so
/// hot list resets avoid repeated kernel syscalls. Never lowers a priority.
fn raise_recording_thread() {
    #[cfg(windows)]
    {
        use std::cell::Cell;
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        if !crate::perf_flags::record_priority() {
            return;
        }
        thread_local! {
            static LAST_FRAME: Cell<u64> = const { Cell::new(u64::MAX) };
        }
        let frame = crate::frame::current();
        if LAST_FRAME.with(|c| {
            if c.get() == frame {
                true
            } else {
                c.set(frame);
                false
            }
        }) {
            return;
        }
        // SAFETY: the pseudo handle of the calling thread.
        unsafe {
            let me = GetCurrentThread();
            let now = GetThreadPriority(me);
            // `THREAD_PRIORITY_ERROR_RETURN` is `MAXLONG`.
            if now != i32::MAX && now < THREAD_PRIORITY_HIGHEST {
                SetThreadPriority(me, THREAD_PRIORITY_HIGHEST);
            }
        }
    }
}

extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    crate::dlssfg::discard_recording(this);
    larp_tracy::title_thread_name("title: records lists");
    raise_recording_thread();
    let _zone = larp_tracy::zone!("list: reset");
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    *uploads.lock().unwrap_or_else(|e| e.into_inner()) = Uploads::default();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.recorded.publish();
        list.earlier.clear();
        list.gate.clear();
        list.taken.store(false, std::sync::atomic::Ordering::Relaxed);
        list.worked.store(false, std::sync::atomic::Ordering::Relaxed);
        list.syncs.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    with_state(this, |host, state| {
        host.reset();
        crate::cardzones::own(host, crate::cardzones::START);
        state.reset(pipeline);
    });
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far), or is a transition of a texture:
/// recorded here as the texture barrier it stands for
/// (`crate::barriers::title_transition`).
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    // A title texture's host texture is named by enhanced barriers alone
    // (`crate::barriers`): a legacy barrier that names one names no
    // resource on the host, which is every resource. A texture of the
    // layer's own (an object at a loaded handle) is named as it is.
    let host = |r: This| -> Option<This> {
        let copy = crate::resource::host_copy(r)?;
        if copy.rest().is_none() {
            return Some(std::ptr::null());
        }
        // Keep the host resource alive until the command list completes (larpcity/larp#4011, clancy df5c08d).
        list.keep(&copy.texture);
        Some(copy.texture.as_raw().cast_const().cast())
    };
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            if crate::resource::host_copy(b.first).is_some() {
                let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
                crate::barriers::title_transition(list, b.first as usize, subresource, before, b.last as u32);
            }
            None
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write, one of the layer's own.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => {
                        list.keep(twin);
                        twin.as_raw().cast_const().cast()
                    }
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _zone = larp_tracy::zone_fine!("list: barrier");
    thread_local! {
        static LEGACY: std::cell::RefCell<Vec<Barrier>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(list) = host_list(this)
        && !barriers.is_null()
        && count != 0
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        LEGACY.with_borrow_mut(|host| {
            host.clear();
            host.extend(barriers.iter().filter_map(|b| host_barrier(list, b)));
            // Buffers have host copies, not resources the barrier can name:
            // a barrier on one waits for every shader write before it.
            if barriers.iter().any(|b| {
                b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
            }) {
                host.push(UAV_BARRIER);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            if !host.is_empty() {
                list.note_gpu_work();
                list.bump_indirect_epoch();
                #[cfg(feature = "diagnostics")]
                crate::barriers::other_barrier(list);
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
                const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
                // SAFETY: the same layout; borrowed resource pointers, never
                // released through this slice.
                let host = unsafe {
                    std::slice::from_raw_parts(
                        host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                        host.len(),
                    )
                };
                // SAFETY: an open list and live resources.
                unsafe { list.list.ResourceBarrier(host) };
            }
        });
    }
    0
}

/// A command of the title's about to be recorded into the list uses
/// title texture `resource` in a way that needs legacy state `state`
/// (`crate::host::HostList::uses`): nothing for a resource with no host
/// texture.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn uses(list: &crate::host::HostList, resource: This, state: u32) {
    if let Some(copy) = crate::resource::host_copy(resource) {
        list.uses(resource, &copy, state);
    }
}

const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copies: a range reaches outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A GPU copy of the title's, `len` bytes from title address `src` to
/// `dst`, of which a side is memory the GPU owns
/// (`crate::regions::owned`), or whose source lies in a buffer object of
/// `crate::bufobj`'s class: recorded where the list stands, on the card,
/// from the source's host copy into the destination's. A side the GPU does
/// not own is handled as a shader's read or write of its copy: the source
/// brought up to date from title memory before the lists, the destination
/// declared written and put back into title memory after the submission. A
/// buffer object's copy holds the object's bytes as they were at the
/// recording (its first use uploads them; `tex_cmd_copy`'s staging buffer
/// is released right after the copy is recorded). False otherwise: the copy
/// is done in title memory at submission, as before.
fn copy_owned(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> bool {
    let n = len as usize;
    // A buffer object of the class as the destination leaves it first: the
    // copy then finds its mirrored copy.
    crate::bufobj::destination(dst as usize, n);
    // The fed heap (`crate::heapfeed`) as either side: its card buffer holds
    // what the card wrote there, and a copy into it made in title memory
    // would not reach it.
    // A piece (`crate::pieces`) as either side: its bytes are on the card
    // only.
    let owned_side = crate::regions::owned(dst as usize, n)
        || crate::regions::owned(src as usize, n)
        || crate::heapfeed::holds(dst, len)
        || crate::heapfeed::holds(src, len)
        || crate::pieces::holds(dst, len)
        || crate::pieces::holds(src, len);
    if len == 0 || !(owned_side || crate::bufobj::in_one(src as usize, n)) {
        // Partly over a taken buffer (`crate::wcheap`): made in title
        // memory, whose bytes there are not the GPU's (counted).
        if len > 0 && (crate::regions::touches_taken(dst as usize, n) || crate::regions::touches_taken(src as usize, n)) {
            crate::regions::refused(crate::regions::Refused::CopyPart, dst as usize, n);
        }
        return false;
    }
    // A failed initial upload cannot become a deferred title-memory
    // copy. The caller can recycle the source as soon as recording ends.
    // No command was recorded, and the next lookup may try again.
    let Ok(from) = crate::shadow::try_find(src, len) else { return true };
    let Ok(to) = crate::shadow::try_find(dst, len) else { return true };
    let (Some(from), Some(to), Some(host)) = (from, to, crate::host::host()) else {
        // Only a buffer object's source: done in title memory, which holds
        // its bytes.
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    };
    if from.left(src) < len || to.left(dst) < len {
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    }
    from.refresh(list, src, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, len));
    to.refresh(list, dst, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, len));
    to.gpu_writes(list, dst, len);
    let (at, into) = (from.offset(src), to.offset(dst));
    #[cfg(feature = "diagnostics")]
    if owned_side {
        crate::regions::on_card(dst as usize, src as usize, n);
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, memory the GPU owns"));
    } else {
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, from a buffer object's copy"));
    }
    crate::barriers::wait_for_copy(list, crate::barriers::Wait::CopyBefore, &from.buffer, Some(&to.buffer));
    list.note_gpu_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; the ranges lie in the live buffers (checked
    // above), which the list keeps.
    unsafe {
        if std::sync::Arc::ptr_eq(&from, &to) {
            // One buffer: through one of the list's own.
            use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, len) else {
                crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
                return true;
            };
            list.list.CopyBufferRegion(&through, 0, &from.buffer, at, len);
            list.list.ResourceBarrier(&[crate::host::transition(
                &through,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            crate::barriers::wait(list, crate::barriers::Wait::CopyBetween);
            list.list.CopyBufferRegion(&to.buffer, into, &through, 0, len);
            list.keep(&through);
        } else {
            list.list.CopyBufferRegion(&to.buffer, into, &from.buffer, at, len);
        }
    }
    crate::barriers::wait_for_copy(list, crate::barriers::Wait::CopyAfter, &from.buffer, Some(&to.buffer));
    true
}

#[cfg(all(test, windows))]
#[test]
#[ignore = "requires an isolated D3D12 device and queued object uploads"]
fn refused_initial_upload_never_defers_a_recyclable_source() {
    use crate::shadow::{self, first_upload_tests::{refuse_once, with_object}};

    let host = crate::host::host().expect("D3D12 device");
    let list = host.new_list().unwrap();
    with_object(|bytes| {
        let src = bytes.as_ptr() as u64;
        let mut destination = [0u8; 256];
        let dst = destination.as_mut_ptr() as u64;
        assert!(crate::bufobj::in_one(src as usize, destination.len()));
        assert!(!crate::regions::owned(dst as usize, destination.len()));
        // All three recording paths schedule a deferred CPU read on false.
        let handled = refuse_once(|| copy_owned(&list, dst, src, destination.len() as u64));
        assert!(handled, "deferred a read of memory the title is free to recycle");
        assert!(!shadow::owned_sends_waiting());
        bytes.fill(0x79);
        assert_eq!(destination, [0; 256]);
        let copy = shadow::try_find(src, 256).unwrap().unwrap();
        let sends = shadow::owned_sends(0);
        assert_eq!(sends.len(), 1);
        assert!(std::sync::Arc::ptr_eq(&copy, &sends[0].copy));
    });
    list.close();
    list.release();
}

/// Buffer to buffer: both are host memory, copied at submission (on the
/// card where a side is memory the GPU owns, [`copy_owned`]).
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: copy buffer region");
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
        && !crate::rt::size_copied(list, to as usize, from as usize, len)
        && !copy_owned(list, to as u64, from as u64, len)
    {
        list.defer_copy(to, from, len as usize, crate::host::StepFrom::CopyRegion);
    }
}

/// Conversion helpers between title-format textures/footprints and wider host
/// stand-in targets (`crate::resource::StandInMode`).
mod stand_in {
    use std::sync::OnceLock;
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    use windows::core::s;

    use crate::host::HostList;
    use crate::object::This;
    use crate::resource::StandInMode;

    use super::{
        COPY_DEST, COPY_SOURCE, CopyLocation, buffer_range, owned_footprint_source, uses,
        with_state,
    };

    const RESOLVE_DEST: u32 = 0x1000;
    const RESOLVE_SOURCE: u32 = 0x2000;

    // Written for both compilers `D3DCompile` may be: Microsoft's FXC and,
    // under Wine, `vkd3d-shader`. Pure integer bit math for UNORM and R9G9B9E5
    // unpack avoids transcendental / FTZ / `firstbithigh` quirks; 2-texel packing
    // for 16-bit targets makes every UAV store 4-byte aligned and race-free.
    const SHADER: &str = r#"
cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint depth;
    uint mode;
    uint src_row_pitch;
    uint dst_row_pitch;
    uint src_slice_pitch;
    uint dst_slice_pitch;
    uint src_x;
    uint src_y;
    uint src_z;
    uint pad0;
};
ByteAddressBuffer src_bytes : register(t0);
RWByteAddressBuffer dst_bytes : register(u0);

uint unpack_b5g5r5a1(uint v) {
    uint b = ((v & 0x1fu) * 255u + 15u) / 31u;
    uint g = (((v >> 5u) & 0x1fu) * 255u + 15u) / 31u;
    uint r = (((v >> 10u) & 0x1fu) * 255u + 15u) / 31u;
    uint a = (v & 0x8000u) != 0u ? 255u : 0u;
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

uint pack_b5g5r5a1(uint rgba) {
    uint r = ((rgba & 0xffu) * 31u + 127u) / 255u;
    uint g = (((rgba >> 8u) & 0xffu) * 31u + 127u) / 255u;
    uint b = (((rgba >> 16u) & 0xffu) * 31u + 127u) / 255u;
    uint a = ((rgba >> 24u) & 0xffu) >= 128u ? 1u : 0u;
    return b | (g << 5u) | (r << 10u) | (a << 15u);
}

uint unpack_b4g4r4a4(uint v) {
    uint b = (v & 0xfu) * 17u;
    uint g = ((v >> 4u) & 0xfu) * 17u;
    uint r = ((v >> 8u) & 0xfu) * 17u;
    uint a = ((v >> 12u) & 0xfu) * 17u;
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

uint pack_b4g4r4a4(uint rgba) {
    uint r = ((rgba & 0xffu) * 15u + 127u) / 255u;
    uint g = (((rgba >> 8u) & 0xffu) * 15u + 127u) / 255u;
    uint b = (((rgba >> 16u) & 0xffu) * 15u + 127u) / 255u;
    uint a = (((rgba >> 24u) & 0xffu) * 15u + 127u) / 255u;
    return b | (g << 4u) | (r << 8u) | (a << 12u);
}

uint m9_e5_to_f16(uint m, uint e) {
    if (m == 0u) return 0u;
    uint msb = 0u;
    uint t = m;
    if (t >= 256u) { msb += 8u; t >>= 8u; }
    if (t >= 16u)  { msb += 4u; t >>= 4u; }
    if (t >= 4u)   { msb += 2u; t >>= 2u; }
    if (t >= 2u)   { msb += 1u; }
    int exp_val = int(e) - 24 + int(msb);
    if (exp_val < -14) {
        return m << e;
    }
    uint biased = uint(exp_val + 15);
    uint frac = (m & ((1u << msb) - 1u)) << (10u - msb);
    return (biased << 10u) | frac;
}

float f16_to_f32_clamped(uint h) {
    if ((h & 0x8000u) != 0u) return 0.0;
    uint e = (h >> 10u) & 0x1fu;
    uint m = h & 0x03ffu;
    if (e == 31u) return m == 0u ? 65408.0 : 0.0;
    if (e == 0u) return float(m) * asfloat(103u << 23u);
    return min(asfloat(((e + 112u) << 23u) | (m << 13u)), 65408.0);
}

uint2 unpack_r9g9b9e5(uint v) {
    uint e = (v >> 27u) & 0x1fu;
    uint r16 = m9_e5_to_f16(v & 0x1ffu, e);
    uint g16 = m9_e5_to_f16((v >> 9u) & 0x1ffu, e);
    uint b16 = m9_e5_to_f16((v >> 18u) & 0x1ffu, e);
    return uint2(r16 | (g16 << 16u), b16 | (0x3c00u << 16u));
}

uint pack_r9g9b9e5(uint2 rg_ba) {
    float r = f16_to_f32_clamped(rg_ba.x & 0xffffu);
    float g = f16_to_f32_clamped((rg_ba.x >> 16u) & 0xffffu);
    float b = f16_to_f32_clamped(rg_ba.y & 0xffffu);
    float max_c = max(r, max(g, b));
    int exp_shared = 0;
    if (max_c >= asfloat(0x38000000u)) {
        exp_shared = int((asuint(max_c) >> 23u) & 0xffu) - 127 + 16;
    }
    if (exp_shared > 31) exp_shared = 31;
    float denom_inv = asfloat(uint(151 - exp_shared) << 23u);
    uint rm = uint(floor(r * denom_inv + 0.5));
    uint gm = uint(floor(g * denom_inv + 0.5));
    uint bm = uint(floor(b * denom_inv + 0.5));
    if (max(rm, max(gm, bm)) >= 512u && exp_shared < 31) {
        exp_shared += 1;
        denom_inv = asfloat(uint(151 - exp_shared) << 23u);
        rm = uint(floor(r * denom_inv + 0.5));
        gm = uint(floor(g * denom_inv + 0.5));
        bm = uint(floor(b * denom_inv + 0.5));
    }
    rm = min(rm, 511u);
    gm = min(gm, 511u);
    bm = min(bm, 511u);
    return rm | (gm << 9u) | (bm << 18u) | (uint(exp_shared) << 27u);
}

uint load_u16(uint byte_addr) {
    uint word = src_bytes.Load(byte_addr & 0xfffffffcu);
    return (word >> ((byte_addr & 2u) * 8u)) & 0xffffu;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint y = id.y;
    uint z = id.z;
    if (y >= height || z >= depth) return;
    if (mode == 1u || mode == 3u) {
        uint x0 = id.x * 2u;
        if (x0 >= width) return;
        uint src_off = (z + src_z) * src_slice_pitch + (y + src_y) * src_row_pitch + (x0 + src_x) * 4u;
        uint p0 = src_bytes.Load(src_off);
        uint lo = (mode == 1u) ? pack_b5g5r5a1(p0) : pack_b4g4r4a4(p0);
        uint hi = 0u;
        if (x0 + 1u < width) {
            uint p1 = src_bytes.Load(src_off + 4u);
            hi = (mode == 1u) ? pack_b5g5r5a1(p1) : pack_b4g4r4a4(p1);
        }
        uint dst_off = z * dst_slice_pitch + y * dst_row_pitch + x0 * 2u;
        dst_bytes.Store(dst_off, lo | (hi << 16u));
        return;
    }
    uint x = id.x;
    if (x >= width) return;
    if (mode == 0u || mode == 2u) {
        uint src_off = (z + src_z) * src_slice_pitch + (y + src_y) * src_row_pitch + (x + src_x) * 2u;
        uint v = load_u16(src_off);
        uint rgba = (mode == 0u) ? unpack_b5g5r5a1(v) : unpack_b4g4r4a4(v);
        uint dst_off = z * dst_slice_pitch + y * dst_row_pitch + x * 4u;
        dst_bytes.Store(dst_off, rgba);
    } else if (mode == 4u) {
        uint src_off = (z + src_z) * src_slice_pitch + (y + src_y) * src_row_pitch + (x + src_x) * 4u;
        uint v = src_bytes.Load(src_off);
        uint dst_off = z * dst_slice_pitch + y * dst_row_pitch + x * 8u;
        dst_bytes.Store2(dst_off, unpack_r9g9b9e5(v));
    } else if (mode == 5u) {
        uint src_off = (z + src_z) * src_slice_pitch + (y + src_y) * src_row_pitch + (x + src_x) * 8u;
        uint2 v = src_bytes.Load2(src_off);
        uint dst_off = z * dst_slice_pitch + y * dst_row_pitch + x * 4u;
        dst_bytes.Store(dst_off, pack_r9g9b9e5(v));
    }
}
"#;

    struct Pass {
        root: ID3D12RootSignature,
        pipeline: ID3D12PipelineState,
    }

    static PASS: OnceLock<Option<Pass>> = OnceLock::new();

    fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
        PASS.get_or_init(|| {
            let made = make_pass_for(device);
            if let Err(e) = &made {
                tracing::warn!(error = %e, "stand-in format conversion compute pass unavailable; mismatched copies skipped");
            }
            made.ok()
        })
        .as_ref()
    }

    fn make_pass_for(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let params = [
            crate::host::root_param_constants(0, 12),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let root = crate::host::root_signature_from_params(device, &params)?;
        // SAFETY: the compiled bytecode and root signature outlive pipeline creation.
        unsafe {
            let code = crate::host::compile(SHADER, s!("main"), s!("cs_5_1"))?;
            let pipeline = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })?;
            Ok(Pass { root, pipeline })
        }
    }

    pub(super) fn warn_unlike(dst: This, src: This, dst_host: u32, src_host: u32) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                ?dst,
                ?src,
                dst_host,
                src_host,
                "copies: a copy between a stand-in target and title-format texels skipped (said once)"
            )
        });
    }

    fn warn_unsupported(reason: &'static str, dst: This, src: This, mode: StandInMode) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                reason,
                ?dst,
                ?src,
                ?mode,
                "copies: unsupported stand-in format conversion skipped (said once)"
            )
        });
    }

    pub(super) fn mode_for_textures(
        dst: This,
        src: This,
        to: &ID3D12Resource,
        from: &ID3D12Resource,
    ) -> Option<StandInMode> {
        // SAFETY: live D3D12 resources.
        let (dst_host, src_host) =
            unsafe { (to.GetDesc().Format.0 as u32, from.GetDesc().Format.0 as u32) };
        crate::resource::stand_in_mode(
            dst_host,
            src_host,
            crate::resource::own_format(dst),
            crate::resource::own_format(src),
        )
    }

    pub(super) fn subresource_extent(desc: &D3D12_RESOURCE_DESC, sub: u32) -> Option<(u32, u32, u32)> {
        let mips = u32::from(desc.MipLevels).max(1);
        let is_3d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let slices = if is_3d {
            1
        } else {
            u32::from(desc.DepthOrArraySize).max(1)
        };
        let mip = sub % mips;
        let slice = sub / mips;
        if slice >= slices {
            return None;
        }
        let w = (desc.Width.checked_shr(mip)?).max(1);
        let h = (desc.Height.checked_shr(mip)?).max(1);
        let d = if is_3d {
            (u32::from(desc.DepthOrArraySize).checked_shr(mip)?).max(1)
        } else {
            1
        };
        Some((u32::try_from(w).ok()?, h, d))
    }

    fn src_region_from_box(
        full: (u32, u32, u32),
        source_box: Option<[u32; 6]>,
    ) -> Option<([u32; 3], [u32; 3])> {
        match source_box {
            None => (full.0 > 0 && full.1 > 0 && full.2 > 0)
                .then_some(([0, 0, 0], [full.0, full.1, full.2])),
            Some([l, t, f, r, b, k]) => (l < r
                && t < b
                && f < k
                && r <= full.0
                && b <= full.1
                && k <= full.2)
                .then_some(([l, t, f], [r - l, b - t, k - f])),
        }
    }

    fn layout_for_extent(width: u32, height: u32, depth: u32, bpe: u64) -> Option<(u32, u32, u64)> {
        if width == 0 || height == 0 || depth == 0 {
            return None;
        }
        let row_pitch = u64::from(width)
            .checked_mul(bpe)?
            .checked_next_multiple_of(256)?;
        let slice_pitch = row_pitch.checked_mul(u64::from(height))?;
        let total = slice_pitch.checked_mul(u64::from(depth))?;
        let row_pitch = u32::try_from(row_pitch).ok()?;
        let _ = u32::try_from(total).ok()?;
        let slice_pitch = if depth > 1 {
            u32::try_from(slice_pitch).ok()?
        } else {
            u32::try_from(slice_pitch).unwrap_or(0)
        };
        Some((row_pitch, slice_pitch, total))
    }

    fn dispatch_groups(width: u32, height: u32, depth: u32, mode: StandInMode) -> Option<[u32; 3]> {
        if width == 0 || height == 0 || depth == 0 {
            return None;
        }
        let x_items = if mode.two_texels_per_thread() {
            width.div_ceil(2)
        } else {
            width
        };
        let groups = [x_items.div_ceil(8), height.div_ceil(8), depth];
        (groups[0] <= 65535 && groups[1] <= 65535 && groups[2] <= 65535).then_some(groups)
    }

    fn placed_location(
        buf: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
    ) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrows `buf` for the duration of the command recording call.
            pResource: unsafe { std::mem::transmute_copy(buf) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format,
                        Width: width,
                        Height: height,
                        Depth: depth,
                        RowPitch: row_pitch,
                    },
                },
            },
        }
    }

    fn subresource_location(tex: &ID3D12Resource, sub: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrows `tex` for the duration of the command recording call.
            pResource: unsafe { std::mem::transmute_copy(tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub,
            },
        }
    }

    // SAFETY: caller supplies an open list with `src_buf` in SRV/GENERIC_READ
    // and `dst_buf` in UNORDERED_ACCESS, both kept alive through submission.
    unsafe fn dispatch(
        pass: &Pass,
        list: &HostList,
        src_buf: &ID3D12Resource,
        dst_buf: &ID3D12Resource,
        params: &[u32; 12],
        groups: [u32; 3],
    ) {
        unsafe {
            list.list.SetComputeRootSignature(&pass.root);
            list.list.SetPipelineState(&pass.pipeline);
            list.list
                .SetComputeRoot32BitConstants(0, params.len() as u32, params.as_ptr().cast(), 0);
            list.list
                .SetComputeRootShaderResourceView(1, src_buf.GetGPUVirtualAddress());
            list.list
                .SetComputeRootUnorderedAccessView(2, dst_buf.GetGPUVirtualAddress());
            list.list.Dispatch(groups[0], groups[1], groups[2]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_footprint(
        this: This,
        list: &HostList,
        dst: CopyLocation,
        to: &ID3D12Resource,
        x: u32,
        y: u32,
        z: u32,
        src: CopyLocation,
        source_box: *const [u32; 6],
        mode: StandInMode,
    ) {
        if dst.kind != 0 {
            warn_unsupported("destination is not a subresource index", dst.resource, src.resource, mode);
            return;
        }
        let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
            return;
        };
        let Some(pass) = pass(&host.device) else {
            return;
        };
        let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
            return;
        };
        // SAFETY: live destination resource; `source_box` is the title's or null.
        let (to_desc, source_box_val) = unsafe {
            (
                to.GetDesc(),
                (!source_box.is_null()).then(|| *source_box),
            )
        };
        if to_desc.SampleDesc.Count > 1 {
            warn_unsupported("multisampled destination", dst.resource, src.resource, mode);
            return;
        }
        let dst_sub = dst.footprint.offset as u32;
        let Some(dst_ext) = subresource_extent(&to_desc, dst_sub) else {
            return;
        };
        let fp_ext = (
            src.footprint.width(),
            src.footprint.height(),
            src.footprint.depth(),
        );
        let src_row_pitch = src.footprint.row_pitch();
        let src_bpe = mode.src_bpe();
        if fp_ext.0 == 0
            || fp_ext.1 == 0
            || fp_ext.2 == 0
            || !u64::from(src_row_pitch).is_multiple_of(src_bpe)
            || u64::from(src_row_pitch) < u64::from(fp_ext.0).saturating_mul(src_bpe)
        {
            warn_unsupported("invalid source footprint pitch or extent", dst.resource, src.resource, mode);
            return;
        }
        let Some(([sx, sy, sz], [width, height, depth])) = src_region_from_box(fp_ext, source_box_val)
        else {
            return;
        };
        if x.checked_add(width).is_none_or(|e| e > dst_ext.0)
            || y.checked_add(height).is_none_or(|e| e > dst_ext.1)
            || z.checked_add(depth).is_none_or(|e| e > dst_ext.2)
        {
            warn_unsupported("destination box out of bounds", dst.resource, src.resource, mode);
            return;
        }
        if bytes > u64::from(u32::MAX) {
            warn_unsupported("source footprint exceeds 4 GiB", dst.resource, src.resource, mode);
            return;
        }
        let src_slice_pitch = if depth > 1 || sz > 0 {
            let Some(p) = u64::from(src_row_pitch)
                .checked_mul(u64::from(fp_ext.1))
                .and_then(|v| u32::try_from(v).ok())
            else {
                warn_unsupported("source slice pitch exceeds 4 GiB", dst.resource, src.resource, mode);
                return;
            };
            p
        } else {
            0
        };
        let Some((dst_row_pitch, dst_slice_pitch, dst_bytes)) =
            layout_for_extent(width, height, depth, mode.dst_bpe())
        else {
            warn_unsupported("destination staging size overflow", dst.resource, src.resource, mode);
            return;
        };
        let Some(groups) = dispatch_groups(width, height, depth, mode) else {
            warn_unsupported("dispatch dimensions exceed D3D12 limit", dst.resource, src.resource, mode);
            return;
        };
        let Some(padded) = bytes.checked_next_multiple_of(4) else {
            warn_unsupported("source padding size overflow", dst.resource, src.resource, mode);
            return;
        };
        let Some(dst_buf) = host.uav_buffer(crate::hostmem::Pool::Bind, dst_bytes) else {
            return;
        };
        let src_buf = if crate::regions::owned(data as usize, bytes as usize) {
            let Some((owned_buf, owned_off)) =
                owned_footprint_source(list, host, data as u64, bytes)
            else {
                return;
            };
            let Some(buf) = host.uav_buffer(crate::hostmem::Pool::Bind, padded) else {
                return;
            };
            uses(list, dst.resource, COPY_DEST);
            crate::texture::host_written(dst.resource);
            list.flush_pending_barriers();
            // SAFETY: open list; fresh private `buf` transitions COMMON -> COPY_DEST
            // -> NON_PIXEL_SHADER_RESOURCE around the copy from `owned_buf`.
            unsafe {
                list.list.ResourceBarrier(&[crate::host::transition(
                    &buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                list.list
                    .CopyBufferRegion(&buf, 0, &owned_buf, owned_off, bytes);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &buf,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
            }
            list.keep(&owned_buf);
            buf
        } else {
            let Some((buf, staging)) = list.upload(host, padded) else {
                return;
            };
            if padded > bytes {
                // SAFETY: `buf` is mapped for `padded` bytes; `defer_fill` writes only `[0..bytes]`.
                unsafe {
                    std::ptr::write_bytes(staging.add(bytes as usize), 0, (padded - bytes) as usize);
                }
            }
            list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            uses(list, dst.resource, COPY_DEST);
            crate::texture::host_written(dst.resource);
            list.flush_pending_barriers();
            buf
        };
        let params = [
            width,
            height,
            depth,
            mode.shader_id(),
            src_row_pitch,
            dst_row_pitch,
            src_slice_pitch,
            dst_slice_pitch,
            sx,
            sy,
            sz,
            0,
        ];
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: live buffers and destination texture.
            let gpu = unsafe { src_buf.GetGPUVirtualAddress() };
            list.note_read(
                || {
                    format!(
                        "stand-in convert ({mode:?}) to {:?} {}x{} f{} sub {} at {x},{y},{z} from footprint {:?}",
                        dst.resource,
                        to_desc.Width,
                        to_desc.Height,
                        to_desc.Format.0,
                        dst_sub,
                        src.footprint
                    )
                },
                (gpu, bytes),
            );
        }
        // SAFETY: open list; `dst_buf` transitions COMMON -> UAV -> COPY_SOURCE;
        // `src_buf` is in NON_PIXEL_SHADER_RESOURCE or GENERIC_READ; both are kept alive.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            dispatch(pass, list, &src_buf, &dst_buf, &params, groups);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let to_loc = subresource_location(to, dst_sub);
            let from_loc =
                placed_location(&dst_buf, to_desc.Format, width, height, depth, dst_row_pitch);
            list.list
                .CopyTextureRegion(&to_loc, x, y, z, &from_loc, None);
        }
        list.keep(&src_buf);
        list.keep(&dst_buf);
        list.note_gpu_work();
        list.bump_indirect_epoch();
        with_state(this, |list, state| state.after_foreign_compute(list));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_texture_region(
        this: This,
        list: &HostList,
        dst: CopyLocation,
        to: &ID3D12Resource,
        x: u32,
        y: u32,
        z: u32,
        src: CopyLocation,
        from: &ID3D12Resource,
        source_box: *const [u32; 6],
        mode: StandInMode,
    ) {
        if dst.kind != 0 || src.kind != 0 {
            warn_unsupported("unexpected copy location kind", dst.resource, src.resource, mode);
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(pass) = pass(&host.device) else {
            return;
        };
        // SAFETY: live resources; `source_box` is the title's or null.
        let (to_desc, from_desc, source_box_val) = unsafe {
            (
                to.GetDesc(),
                from.GetDesc(),
                (!source_box.is_null()).then(|| *source_box),
            )
        };
        if to_desc.SampleDesc.Count > 1 || from_desc.SampleDesc.Count > 1 {
            warn_unsupported("multisampled texture region copy", dst.resource, src.resource, mode);
            return;
        }
        let dst_sub = dst.footprint.offset as u32;
        let src_sub = src.footprint.offset as u32;
        let (Some(dst_ext), Some(src_ext)) = (
            subresource_extent(&to_desc, dst_sub),
            subresource_extent(&from_desc, src_sub),
        ) else {
            return;
        };
        let Some(([sx, sy, sz], [width, height, depth])) = src_region_from_box(src_ext, source_box_val)
        else {
            return;
        };
        if x.checked_add(width).is_none_or(|e| e > dst_ext.0)
            || y.checked_add(height).is_none_or(|e| e > dst_ext.1)
            || z.checked_add(depth).is_none_or(|e| e > dst_ext.2)
        {
            warn_unsupported("destination box out of bounds", dst.resource, src.resource, mode);
            return;
        }
        let (
            Some((src_row_pitch, src_slice_pitch, src_bytes)),
            Some((dst_row_pitch, dst_slice_pitch, dst_bytes)),
            Some(groups),
        ) = (
            layout_for_extent(width, height, depth, mode.src_bpe()),
            layout_for_extent(width, height, depth, mode.dst_bpe()),
            dispatch_groups(width, height, depth, mode),
        )
        else {
            warn_unsupported("staging layout overflow or dispatch limit", dst.resource, src.resource, mode);
            return;
        };
        let Some(src_buf) = host.uav_buffer(crate::hostmem::Pool::Bind, src_bytes) else {
            return;
        };
        let Some(dst_buf) = host.uav_buffer(crate::hostmem::Pool::Bind, dst_bytes) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src.resource);
        }
        uses(list, dst.resource, COPY_DEST);
        uses(list, src.resource, COPY_SOURCE);
        crate::texture::host_written(dst.resource);
        list.flush_pending_barriers();
        let params = [
            width,
            height,
            depth,
            mode.shader_id(),
            src_row_pitch,
            dst_row_pitch,
            src_slice_pitch,
            dst_slice_pitch,
            0,
            0,
            0,
            0,
        ];
        let src_box = source_box_val.map(|_| D3D12_BOX {
            left: sx,
            top: sy,
            front: sz,
            right: sx + width,
            bottom: sy + height,
            back: sz + depth,
        });
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            format!(
                "stand-in convert ({mode:?}) {src:?} sub {src_sub} to {dst:?} sub {dst_sub} at {x},{y},{z} ({width}x{height}x{depth})",
                src = src.resource,
                dst = dst.resource
            )
        });
        // SAFETY: open list; fresh private buffers transitioned explicitly and kept alive.
        unsafe {
            list.list.ResourceBarrier(&[
                crate::host::transition(
                    &src_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
                crate::host::transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
            let copy_dst_loc =
                placed_location(&src_buf, from_desc.Format, width, height, depth, src_row_pitch);
            let copy_src_loc = subresource_location(from, src_sub);
            list.list.CopyTextureRegion(
                &copy_dst_loc,
                0,
                0,
                0,
                &copy_src_loc,
                src_box.as_ref().map(std::ptr::from_ref),
            );
            list.list.ResourceBarrier(&[crate::host::transition(
                &src_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            dispatch(pass, list, &src_buf, &dst_buf, &params, groups);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let to_loc = subresource_location(to, dst_sub);
            let from_loc =
                placed_location(&dst_buf, to_desc.Format, width, height, depth, dst_row_pitch);
            list.list
                .CopyTextureRegion(&to_loc, x, y, z, &from_loc, None);
        }
        list.keep(&src_buf);
        list.keep(&dst_buf);
        list.note_gpu_work();
        list.bump_indirect_epoch();
        with_state(this, |list, state| state.after_foreign_compute(list));
    }

    struct SubPlan {
        dst_sub: u32,
        src_sub: u32,
        width: u32,
        height: u32,
        depth: u32,
        src_row_pitch: u32,
        src_slice_pitch: u32,
        dst_row_pitch: u32,
        dst_slice_pitch: u32,
        groups: [u32; 3],
        clip: bool,
    }

    pub(super) fn copy_resource(
        this: This,
        list: &HostList,
        dst: This,
        to: &ID3D12Resource,
        src: This,
        from: &ID3D12Resource,
        mode: StandInMode,
    ) {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(pass) = pass(&host.device) else {
            return;
        };
        // SAFETY: live D3D12 resources.
        let (to_desc, from_desc) = unsafe { (to.GetDesc(), from.GetDesc()) };
        if to_desc.SampleDesc.Count > 1 || from_desc.SampleDesc.Count > 1 {
            warn_unsupported("multisampled CopyResource", dst, src, mode);
            return;
        }
        if to_desc.Dimension != from_desc.Dimension {
            warn_unsupported("mismatched texture dimensions", dst, src, mode);
            return;
        }
        let to_mips = u32::from(to_desc.MipLevels).max(1);
        let from_mips = u32::from(from_desc.MipLevels).max(1);
        let mips = to_mips.min(from_mips);
        let is_3d = to_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let slices = if is_3d {
            1
        } else {
            u32::from(to_desc.DepthOrArraySize)
                .min(u32::from(from_desc.DepthOrArraySize))
                .max(1)
        };
        let mut plans = Vec::with_capacity((mips * slices) as usize);
        let mut max_src_bytes = 0u64;
        let mut max_dst_bytes = 0u64;
        for slice in 0..slices {
            for mip in 0..mips {
                let dst_sub = slice * to_mips + mip;
                let src_sub = slice * from_mips + mip;
                let (Some(dst_ext), Some(src_ext)) = (
                    subresource_extent(&to_desc, dst_sub),
                    subresource_extent(&from_desc, src_sub),
                ) else {
                    warn_unsupported("subresource out of bounds", dst, src, mode);
                    return;
                };
                let width = dst_ext.0.min(src_ext.0);
                let height = dst_ext.1.min(src_ext.1);
                let depth = dst_ext.2.min(src_ext.2);
                let (
                    Some((src_row_pitch, src_slice_pitch, src_bytes)),
                    Some((dst_row_pitch, dst_slice_pitch, dst_bytes)),
                    Some(groups),
                ) = (
                    layout_for_extent(width, height, depth, mode.src_bpe()),
                    layout_for_extent(width, height, depth, mode.dst_bpe()),
                    dispatch_groups(width, height, depth, mode),
                )
                else {
                    warn_unsupported("staging layout overflow or dispatch limit", dst, src, mode);
                    return;
                };
                max_src_bytes = max_src_bytes.max(src_bytes);
                max_dst_bytes = max_dst_bytes.max(dst_bytes);
                plans.push(SubPlan {
                    dst_sub,
                    src_sub,
                    width,
                    height,
                    depth,
                    src_row_pitch,
                    src_slice_pitch,
                    dst_row_pitch,
                    dst_slice_pitch,
                    groups,
                    clip: (width, height, depth) != src_ext,
                });
            }
        }
        if plans.is_empty() || max_src_bytes == 0 || max_dst_bytes == 0 {
            return;
        }
        let Some(src_buf) = host.uav_buffer(crate::hostmem::Pool::Bind, max_src_bytes) else {
            return;
        };
        let Some(dst_buf) = host.uav_buffer(crate::hostmem::Pool::Bind, max_dst_bytes) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        uses(list, dst, COPY_DEST);
        uses(list, src, COPY_SOURCE);
        crate::texture::host_written(dst);
        list.flush_pending_barriers();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            format!("stand-in copy resource ({mode:?}) {src:?} to {dst:?} ({} subs)", plans.len())
        });
        for (i, plan) in plans.iter().enumerate() {
            let (src_before, dst_before) = if i == 0 {
                (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COMMON)
            } else {
                (
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )
            };
            let params = [
                plan.width,
                plan.height,
                plan.depth,
                mode.shader_id(),
                plan.src_row_pitch,
                plan.dst_row_pitch,
                plan.src_slice_pitch,
                plan.dst_slice_pitch,
                0,
                0,
                0,
                0,
            ];
            let clip_box = plan.clip.then_some(D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: plan.width,
                bottom: plan.height,
                back: plan.depth,
            });
            // SAFETY: open list; fresh private buffers transitioned explicitly and kept alive.
            unsafe {
                list.list.ResourceBarrier(&[
                    crate::host::transition(&src_buf, src_before, D3D12_RESOURCE_STATE_COPY_DEST),
                    crate::host::transition(
                        &dst_buf,
                        dst_before,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                ]);
                let copy_dst_loc = placed_location(
                    &src_buf,
                    from_desc.Format,
                    plan.width,
                    plan.height,
                    plan.depth,
                    plan.src_row_pitch,
                );
                let copy_src_loc = subresource_location(from, plan.src_sub);
                list.list.CopyTextureRegion(
                    &copy_dst_loc,
                    0,
                    0,
                    0,
                    &copy_src_loc,
                    clip_box.as_ref().map(std::ptr::from_ref),
                );
                list.list.ResourceBarrier(&[crate::host::transition(
                    &src_buf,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
                dispatch(pass, list, &src_buf, &dst_buf, &params, plan.groups);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let to_loc = subresource_location(to, plan.dst_sub);
                let from_loc = placed_location(
                    &dst_buf,
                    to_desc.Format,
                    plan.width,
                    plan.height,
                    plan.depth,
                    plan.dst_row_pitch,
                );
                list.list
                    .CopyTextureRegion(&to_loc, 0, 0, 0, &from_loc, None);
            }
        }
        list.keep(&src_buf);
        list.keep(&dst_buf);
        list.note_gpu_work();
        list.bump_indirect_epoch();
        with_state(this, |list, state| state.after_foreign_compute(list));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve(
        this: This,
        list: &HostList,
        dst: This,
        to: &ID3D12Resource,
        dst_sub: u32,
        src: This,
        from: &ID3D12Resource,
        src_sub: u32,
        mode: StandInMode,
    ) {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(pass) = pass(&host.device) else {
            return;
        };
        // SAFETY: live D3D12 resources.
        let (to_desc, from_desc) = unsafe { (to.GetDesc(), from.GetDesc()) };
        if to_desc.SampleDesc.Count > 1 {
            warn_unsupported("multisampled resolve destination", dst, src, mode);
            return;
        }
        let (Some(dst_ext), Some(src_ext)) = (
            subresource_extent(&to_desc, dst_sub),
            subresource_extent(&from_desc, src_sub),
        ) else {
            return;
        };
        if dst_ext.2 != 1 || src_ext.2 != 1 {
            warn_unsupported("3D resolve subresource", dst, src, mode);
            return;
        }
        let width = dst_ext.0.min(src_ext.0);
        let height = dst_ext.1.min(src_ext.1);
        let (
            Some((src_row_pitch, src_slice_pitch, src_bytes)),
            Some((dst_row_pitch, dst_slice_pitch, dst_bytes)),
            Some(groups),
        ) = (
            layout_for_extent(width, height, 1, mode.src_bpe()),
            layout_for_extent(width, height, 1, mode.dst_bpe()),
            dispatch_groups(width, height, 1, mode),
        )
        else {
            warn_unsupported("staging layout overflow or dispatch limit", dst, src, mode);
            return;
        };
        let msaa_src = from_desc.SampleDesc.Count > 1;
        let clip_resolve = msaa_src && (src_ext.0, src_ext.1) != (width, height);
        let list1: Option<&ID3D12GraphicsCommandList1> =
            clip_resolve.then(|| -> &ID3D12GraphicsCommandList1 { &list.list7 });
        let src_copy = crate::resource::host_copy_made(src);
        let dst_copy = crate::resource::host_copy_made(dst);
        let src_managed = src_copy.as_ref().is_some_and(|c| c.rest().is_none());
        let dst_managed = dst_copy.as_ref().is_some_and(|c| c.rest().is_none());
        let src_bracket = if !msaa_src && src_managed {
            let Some(layout) = src_copy.as_ref().and_then(|c| list.layout_of_now(c, src_sub)) else {
                return;
            };
            (!crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_SOURCE)).then(|| {
                crate::barriers::around(
                    from,
                    [src_sub, 0, 0, 0, 0, 0],
                    layout,
                    crate::barriers::ACCESS_COPY_SOURCE,
                )
            })
        } else {
            None
        };
        let dst_bracket = if dst_managed {
            let Some(layout) = dst_copy.as_ref().and_then(|c| list.layout_of_now(c, dst_sub)) else {
                return;
            };
            (!crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_DEST)).then(|| {
                crate::barriers::around(
                    to,
                    [dst_sub, 0, 0, 0, 0, 0],
                    layout,
                    crate::barriers::ACCESS_COPY_DEST,
                )
            })
        } else {
            None
        };
        let resolved = if msaa_src {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: from_desc.Format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            // SAFETY: plain committed single-sample texture starting in RESOLVE_DEST.
            let made = unsafe {
                host.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                    None,
                    &mut tex,
                )
            };
            let Some(tex) = made.ok().and(tex) else {
                warn_unsupported("failed to create MSAA resolve staging texture", dst, src, mode);
                return;
            };
            crate::hostmem::committed(crate::hostmem::Pool::Bind, &heap, &tex);
            Some(tex)
        } else {
            None
        };
        let Some(src_buf) = host.uav_buffer(crate::hostmem::Pool::Bind, src_bytes) else {
            return;
        };
        let Some(dst_buf) = host.uav_buffer(crate::hostmem::Pool::Bind, dst_bytes) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        uses(list, dst, if dst_managed { RESOLVE_DEST } else { COPY_DEST });
        uses(
            list,
            src,
            if msaa_src || src_managed {
                RESOLVE_SOURCE
            } else {
                COPY_SOURCE
            },
        );
        crate::texture::host_written(dst);
        list.flush_pending_barriers();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            format!("stand-in resolve ({mode:?}) {src:?} sub {src_sub} to {dst:?} sub {dst_sub}")
        });
        let (effective_src, effective_src_sub, clip_box) = if let Some(ref resolved) = resolved {
            // SAFETY: open list; `from` is in RESOLVE_SOURCE and `resolved` starts in RESOLVE_DEST.
            unsafe {
                if let Some(ref list1) = list1 {
                    let rect = RECT {
                        left: 0,
                        top: 0,
                        right: width as i32,
                        bottom: height as i32,
                    };
                    list1.ResolveSubresourceRegion(
                        resolved,
                        0,
                        0,
                        0,
                        from,
                        src_sub,
                        Some(&rect),
                        from_desc.Format,
                        D3D12_RESOLVE_MODE_AVERAGE,
                    );
                } else {
                    list.list
                        .ResolveSubresource(resolved, 0, from, src_sub, from_desc.Format);
                }
                list.list.ResourceBarrier(&[crate::host::transition(
                    resolved,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            (resolved, 0u32, None)
        } else {
            let clip = ((src_ext.0, src_ext.1) != (width, height)).then_some(D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: width,
                bottom: height,
                back: 1,
            });
            (from, src_sub, clip)
        };
        if let Some([to_src, _]) = src_bracket {
            crate::barriers::record_textures(&list.list, &[to_src]);
        } else if resolved.is_none() && src_managed {
            crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
        }
        let params = [
            width,
            height,
            1,
            mode.shader_id(),
            src_row_pitch,
            dst_row_pitch,
            src_slice_pitch,
            dst_slice_pitch,
            0,
            0,
            0,
            0,
        ];
        // SAFETY: open list; staging buffers transitioned explicitly and kept alive.
        unsafe {
            list.list.ResourceBarrier(&[
                crate::host::transition(
                    &src_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
                crate::host::transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
            let copy_dst_loc =
                placed_location(&src_buf, from_desc.Format, width, height, 1, src_row_pitch);
            let copy_src_loc = subresource_location(effective_src, effective_src_sub);
            list.list.CopyTextureRegion(
                &copy_dst_loc,
                0,
                0,
                0,
                &copy_src_loc,
                clip_box.as_ref().map(std::ptr::from_ref),
            );
        }
        if let Some([_, from_src]) = src_bracket {
            crate::barriers::record_textures(&list.list, &[from_src]);
        } else if resolved.is_none() && src_managed {
            crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
        }
        // SAFETY: open list; dispatch reads `src_buf` and writes `dst_buf`.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(
                &src_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            dispatch(pass, list, &src_buf, &dst_buf, &params, groups);
            list.list.ResourceBarrier(&[crate::host::transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        if let Some([to_dst, _]) = dst_bracket {
            crate::barriers::record_textures(&list.list, &[to_dst]);
        } else if dst_managed {
            crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
        }
        // SAFETY: open list; `dst_buf` is in COPY_SOURCE and `to` is in COPY_DEST.
        unsafe {
            let to_loc = subresource_location(to, dst_sub);
            let from_loc =
                placed_location(&dst_buf, to_desc.Format, width, height, 1, dst_row_pitch);
            list.list
                .CopyTextureRegion(&to_loc, 0, 0, 0, &from_loc, None);
        }
        if let Some([_, from_dst]) = dst_bracket {
            crate::barriers::record_textures(&list.list, &[from_dst]);
        } else if dst_managed {
            crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
        }
        if let Some(ref resolved) = resolved {
            list.keep(resolved);
        }
        list.keep(&src_buf);
        list.keep(&dst_buf);
        list.note_gpu_work();
        list.bump_indirect_epoch();
        with_state(this, |list, state| state.after_foreign_compute(list));
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn unpack_b5g5r5a1(v: u32) -> u32 {
            let b = ((v & 0x1f) * 255 + 15) / 31;
            let g = (((v >> 5) & 0x1f) * 255 + 15) / 31;
            let r = (((v >> 10) & 0x1f) * 255 + 15) / 31;
            let a = if (v & 0x8000) != 0 { 255 } else { 0 };
            r | (g << 8) | (b << 16) | (a << 24)
        }

        fn pack_b5g5r5a1(rgba: u32) -> u32 {
            let r = ((rgba & 0xff) * 31 + 127) / 255;
            let g = (((rgba >> 8) & 0xff) * 31 + 127) / 255;
            let b = (((rgba >> 16) & 0xff) * 31 + 127) / 255;
            let a = u32::from(((rgba >> 24) & 0xff) >= 128);
            b | (g << 5) | (r << 10) | (a << 15)
        }

        fn unpack_b4g4r4a4(v: u32) -> u32 {
            let b = (v & 0xf) * 17;
            let g = ((v >> 4) & 0xf) * 17;
            let r = ((v >> 8) & 0xf) * 17;
            let a = ((v >> 12) & 0xf) * 17;
            r | (g << 8) | (b << 16) | (a << 24)
        }

        fn pack_b4g4r4a4(rgba: u32) -> u32 {
            let r = ((rgba & 0xff) * 15 + 127) / 255;
            let g = (((rgba >> 8) & 0xff) * 15 + 127) / 255;
            let b = (((rgba >> 16) & 0xff) * 15 + 127) / 255;
            let a = (((rgba >> 24) & 0xff) * 15 + 127) / 255;
            b | (g << 4) | (r << 8) | (a << 12)
        }

        fn m9_e5_to_f16(m: u32, e: u32) -> u32 {
            if m == 0 {
                return 0;
            }
            let mut msb = 0u32;
            let mut t = m;
            if t >= 256 {
                msb += 8;
                t >>= 8;
            }
            if t >= 16 {
                msb += 4;
                t >>= 4;
            }
            if t >= 4 {
                msb += 2;
                t >>= 2;
            }
            if t >= 2 {
                msb += 1;
            }
            let exp_val = e as i32 - 24 + msb as i32;
            if exp_val < -14 {
                return m << e;
            }
            let biased = (exp_val + 15) as u32;
            let frac = (m & ((1u32 << msb) - 1)) << (10 - msb);
            (biased << 10) | frac
        }

        fn f16_to_f32_clamped(h: u32) -> f32 {
            if (h & 0x8000) != 0 {
                return 0.0;
            }
            let e = (h >> 10) & 0x1f;
            let m = h & 0x03ff;
            if e == 31 {
                return if m == 0 { 65408.0 } else { 0.0 };
            }
            if e == 0 {
                return m as f32 * f32::from_bits(103u32 << 23);
            }
            f32::from_bits(((e + 112) << 23) | (m << 13)).min(65408.0)
        }

        fn unpack_r9g9b9e5(v: u32) -> [u32; 2] {
            let e = (v >> 27) & 0x1f;
            let r16 = m9_e5_to_f16(v & 0x1ff, e);
            let g16 = m9_e5_to_f16((v >> 9) & 0x1ff, e);
            let b16 = m9_e5_to_f16((v >> 18) & 0x1ff, e);
            [r16 | (g16 << 16), b16 | (0x3c00u32 << 16)]
        }

        fn pack_r9g9b9e5(rg_ba: [u32; 2]) -> u32 {
            let r = f16_to_f32_clamped(rg_ba[0] & 0xffff);
            let g = f16_to_f32_clamped((rg_ba[0] >> 16) & 0xffff);
            let b = f16_to_f32_clamped(rg_ba[1] & 0xffff);
            let max_c = r.max(g.max(b));
            let mut exp_shared = 0i32;
            if max_c >= f32::from_bits(0x3800_0000) {
                exp_shared = ((max_c.to_bits() >> 23) & 0xff) as i32 - 127 + 16;
            }
            exp_shared = exp_shared.min(31);
            let mut denom_inv = f32::from_bits(((151 - exp_shared) as u32) << 23);
            let mut rm = (r * denom_inv + 0.5).floor() as u32;
            let mut gm = (g * denom_inv + 0.5).floor() as u32;
            let mut bm = (b * denom_inv + 0.5).floor() as u32;
            if rm.max(gm.max(bm)) >= 512 && exp_shared < 31 {
                exp_shared += 1;
                denom_inv = f32::from_bits(((151 - exp_shared) as u32) << 23);
                rm = (r * denom_inv + 0.5).floor() as u32;
                gm = (g * denom_inv + 0.5).floor() as u32;
                bm = (b * denom_inv + 0.5).floor() as u32;
            }
            rm.min(511) | (gm.min(511) << 9) | (bm.min(511) << 18) | ((exp_shared as u32) << 27)
        }

        fn f16_value(h: u32) -> f32 {
            let e = (h >> 10) & 0x1f;
            let m = h & 0x03ff;
            assert_eq!(h & 0x8000, 0);
            assert_ne!(e, 31);
            if e == 0 {
                m as f32 * 2f32.powi(-24)
            } else {
                (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15)
            }
        }

        #[test]
        fn b5g5r5a1_channel_order_and_round_trip() {
            assert_eq!(unpack_b5g5r5a1(0), 0);
            assert_eq!(pack_b5g5r5a1(0), 0);
            assert_eq!(unpack_b5g5r5a1(0xffff), 0xffff_ffff);
            assert_eq!(pack_b5g5r5a1(0xffff_ffff), 0xffff);
            // DXGI order: bits 0..4=B, 5..9=G, 10..14=R, 15=A -> RGBA8 bytes R,G,B,A.
            assert_eq!(unpack_b5g5r5a1(0x001f), 0x00ff_0000); // B
            assert_eq!(unpack_b5g5r5a1(0x03e0), 0x0000_ff00); // G
            assert_eq!(unpack_b5g5r5a1(0x7c00), 0x0000_00ff); // R
            assert_eq!(unpack_b5g5r5a1(0x8000), 0xff00_0000); // A
            assert_eq!(pack_b5g5r5a1(0x7f00_0000), 0x0000); // A=127 -> 0
            assert_eq!(pack_b5g5r5a1(0x8000_0000), 0x8000); // A=128 -> 1
            for c in 0u32..=31 {
                let p = c | (c << 5) | (c << 10) | ((c & 1) << 15);
                assert_eq!(pack_b5g5r5a1(unpack_b5g5r5a1(p)), p);
                let u = unpack_b5g5r5a1(c);
                let b8 = (u >> 16) & 0xff;
                let err = ((b8 as f64 / 255.0) - (c as f64 / 31.0)).abs();
                assert!(err <= 1.0 / 510.0 + 1e-12);
            }
            // Nearest rounding boundary: 3/31*255 = 24.677 -> 25, 4/255*31 = 0.486 -> 0, 5/255*31 = 0.608 -> 1.
            assert_eq!((unpack_b5g5r5a1(3) >> 16) & 0xff, 25);
            assert_eq!(pack_b5g5r5a1(4 << 16), 0);
            assert_eq!(pack_b5g5r5a1(5 << 16), 1);
        }

        #[test]
        fn b4g4r4a4_channel_order_and_round_trip() {
            assert_eq!(unpack_b4g4r4a4(0), 0);
            assert_eq!(pack_b4g4r4a4(0), 0);
            assert_eq!(unpack_b4g4r4a4(0xffff), 0xffff_ffff);
            assert_eq!(pack_b4g4r4a4(0xffff_ffff), 0xffff);
            // DXGI order: bits 0..3=B, 4..7=G, 8..11=R, 12..15=A.
            assert_eq!(unpack_b4g4r4a4(0x000f), 0x00ff_0000); // B
            assert_eq!(unpack_b4g4r4a4(0x00f0), 0x0000_ff00); // G
            assert_eq!(unpack_b4g4r4a4(0x0f00), 0x0000_00ff); // R
            assert_eq!(unpack_b4g4r4a4(0xf000), 0xff00_0000); // A
            for c in 0u32..=15 {
                let p = c | (c << 4) | (c << 8) | ((15 - c) << 12);
                let u = unpack_b4g4r4a4(p);
                assert_eq!((u >> 16) & 0xff, c * 17);
                assert_eq!((u >> 8) & 0xff, c * 17);
                assert_eq!(u & 0xff, c * 17);
                assert_eq!((u >> 24) & 0xff, (15 - c) * 17);
                assert_eq!(pack_b4g4r4a4(u), p);
            }
            // Nearest rounding boundary: 8/255*15 = 0.471 -> 0, 9/255*15 = 0.529 -> 1.
            assert_eq!(pack_b4g4r4a4(8 << 16), 0);
            assert_eq!(pack_b4g4r4a4(9 << 16), 1);
        }

        #[test]
        fn r9g9b9e5_edges_and_round_trip() {
            // Zero unpacks to (0, 0, 0, 1.0).
            assert_eq!(unpack_r9g9b9e5(0), [0, 0x3c00_0000]);
            assert_eq!(pack_r9g9b9e5([0, 0x3c00_0000]), 0);
            // Smallest positive value: e=0, m=1 -> 2^-24 (fp16 subnormal 0x0001).
            assert_eq!(m9_e5_to_f16(1, 0), 0x0001);
            assert_eq!(pack_r9g9b9e5(unpack_r9g9b9e5(1)), 1);
            // Subnormal/normal boundary: e=1, m=511 -> 0x03fe; e=2, m=256 -> 0x0400.
            assert_eq!(m9_e5_to_f16(511, 1), 0x03fe);
            assert_eq!(m9_e5_to_f16(256, 2), 0x0400);
            // 1.0 = 256 * 2^(16 - 24) -> fp16 0x3c00.
            assert_eq!(m9_e5_to_f16(256, 16), 0x3c00);
            // Max representable: e=31, m=511 -> 65408.0 (fp16 0x7bfc).
            let max_packed = 511 | (511 << 9) | (511 << 18) | (31 << 27);
            assert_eq!(unpack_r9g9b9e5(max_packed), [0x7bfc_7bfc, 0x3c00_7bfc]);
            assert_eq!(pack_r9g9b9e5([0x7bfc_7bfc, 0x3c00_7bfc]), max_packed);
            // Exact numeric round-trip for every 9-bit mantissa across key exponents.
            for e in [0u32, 1, 2, 9, 10, 15, 16, 23, 24, 30, 31] {
                let scale = 2f32.powi(e as i32 - 24);
                for m in 0u32..=511 {
                    let packed = m | (((511 - m) & 0x1ff) << 9) | (((m >> 1) & 0x1ff) << 18) | (e << 27);
                    let unpacked = unpack_r9g9b9e5(packed);
                    assert_eq!((unpacked[1] >> 16) & 0xffff, 0x3c00);
                    assert_eq!(f16_value(unpacked[0] & 0xffff), m as f32 * scale);
                    assert_eq!(f16_value((unpacked[0] >> 16) & 0xffff), (511 - m) as f32 * scale);
                    assert_eq!(f16_value(unpacked[1] & 0xffff), (m >> 1) as f32 * scale);
                    let repacked = pack_r9g9b9e5(unpacked);
                    assert_eq!(unpack_r9g9b9e5(repacked), unpacked);
                }
            }
            // Clamp negative, -0.0, -inf, NaN -> 0; +inf and max finite fp16 (65504.0) -> 65408.0.
            assert_eq!(pack_r9g9b9e5([0x8000_fc00, 0x3c00_7e00]), 0); // -inf, -0, NaN
            assert_eq!(pack_r9g9b9e5([0x7bff_7c00, 0x3c00_7bff]), max_packed); // +inf, 65504, 65504
            // Rounding overflow across shared-exponent boundary:
            // fp16 subnormal 1023 * 2^-24 = 511.5 * 2^-23 rounds up to 256 * 2^-22 = 2^-14 (e=2, m=256).
            let ov = pack_r9g9b9e5([0x03ff_03ff, 0x3c00_03ff]);
            assert_eq!(ov, 256 | (256 << 9) | (256 << 18) | (2 << 27));
            assert_eq!(f16_value(unpack_r9g9b9e5(ov)[0] & 0xffff), 2f32.powi(-14));
        }

        #[test]
        fn mode_and_geometry_helpers() {
            use crate::resource::{StandInMode, stand_in_mode};
            assert_eq!(stand_in_mode(28, 86, 86, 86), Some(StandInMode::UnpackB5G5R5A1));
            assert_eq!(stand_in_mode(86, 28, 86, 86), Some(StandInMode::PackB5G5R5A1));
            assert_eq!(stand_in_mode(28, 115, 115, 115), Some(StandInMode::UnpackB4G4R4A4));
            assert_eq!(stand_in_mode(115, 28, 115, 115), Some(StandInMode::PackB4G4R4A4));
            assert_eq!(stand_in_mode(10, 67, 67, 67), Some(StandInMode::UnpackR9G9B9E5));
            assert_eq!(stand_in_mode(67, 10, 67, 67), Some(StandInMode::PackR9G9B9E5));
            // Mismatched own format or equal host format must not convert.
            assert_eq!(stand_in_mode(28, 28, 86, 86), None);
            assert_eq!(stand_in_mode(28, 115, 86, 115), None);
            assert_eq!(stand_in_mode(28, 86, 28, 86), None);

            assert_eq!(layout_for_extent(1, 1, 1, 2), Some((256, 256, 256)));
            assert_eq!(layout_for_extent(129, 2, 3, 2), Some((512, 1024, 3072)));
            assert_eq!(layout_for_extent(0, 1, 1, 2), None);
            assert_eq!(dispatch_groups(17, 9, 2, StandInMode::PackB5G5R5A1), Some([2, 2, 2]));
            assert_eq!(dispatch_groups(17, 9, 2, StandInMode::UnpackB5G5R5A1), Some([3, 2, 2]));

            let desc3d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                Width: 16,
                Height: 8,
                DepthOrArraySize: 4,
                MipLevels: 4,
                ..Default::default()
            };
            assert_eq!(subresource_extent(&desc3d, 0), Some((16, 8, 4)));
            assert_eq!(subresource_extent(&desc3d, 2), Some((4, 2, 1)));
            assert_eq!(subresource_extent(&desc3d, 3), Some((2, 1, 1)));
            assert_eq!(subresource_extent(&desc3d, 4), None);
            assert_eq!(
                src_region_from_box((16, 8, 4), Some([1, 2, 0, 5, 6, 2])),
                Some(([1, 2, 0], [4, 4, 2]))
            );
            assert_eq!(src_region_from_box((16, 8, 4), Some([5, 2, 0, 5, 6, 2])), None);
            assert_eq!(src_region_from_box((16, 8, 4), Some([0, 0, 0, 17, 1, 1])), None);
        }
    }
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let _zone = larp_tracy::zone_fine!("list: copy resource");
    use windows::core::Interface;
    let Some(list) = host_list(this) else {
        return;
    };
    if let (Some(to), Some(from)) = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    ) {
        // CopyResource of a resource onto itself is a D3D12 error (larpcity/larp#6533).
        if to.as_raw() == from.as_raw() {
            return;
        }
        if crate::resource::stands_in(dst) != crate::resource::stands_in(src) {
            if let Some(mode) = stand_in::mode_for_textures(dst, src, &to, &from) {
                stand_in::copy_resource(this, list, dst, &to, src, &from, mode);
            } else {
                // SAFETY: live D3D12 resources.
                let (d, s) =
                    unsafe { (to.GetDesc().Format.0 as u32, from.GetDesc().Format.0 as u32) };
                stand_in::warn_unlike(dst, src, d, s);
            }
            return;
        }
        // A source the title fills holds what its statements put there
        // (diagnostics: a use before any, counted).
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        uses(list, dst, COPY_DEST);
        uses(list, src, COPY_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
        list.note_gpu_work();
        list.bump_indirect_epoch();
        // SAFETY: an open list and live textures.
        unsafe { list.list.CopyResource(to, from) };
    } else if let (Some((to, a)), Some((from, b))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) && !copy_owned(list, to as u64, from as u64, a.min(b))
    {
        list.defer_copy(to, from, a.min(b) as usize, crate::host::StepFrom::CopyResource);
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
#[cfg(test)]
mod recording_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn upload_pages_are_aligned_disjoint_and_stable_across_growth() {
        let mut uploads = Uploads::default();
        let first = uploads.allocate(33, 256);
        let second = uploads.allocate(4096, 4096);
        assert_eq!(first.align_offset(256), 0);
        assert_eq!(second.align_offset(4096), 0);
        assert!(second as usize >= first as usize + 33);
        assert_eq!(uploads.blocks.len(), 1);
        for _ in 0..10 { uploads.allocate(32768, 16); }
        assert!(uploads.blocks[0].as_ptr_range().contains(&first.cast_const()));
        assert!(uploads.blocks[0].iter().all(|&b| b == 0));
    }

    #[test]
    fn reject_invalid_resolves_and_compare_selected_mips() {
        let mut dst = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 256, Height: 128,
            DepthOrArraySize: 1, MipLevels: 2, ..Default::default()
        };
        dst.SampleDesc.Count = 1;
        let mut src = dst;
        src.SampleDesc.Count = 4;
        src.MipLevels = 1;
        assert_eq!(resolve_extents(&dst,1,&src,0), Some(((128,64,1),(256,128,1))));
        assert!(resolve_extents(&dst,2,&src,0).is_none());
        assert!(resolve_extents(&dst,0,&dst,0).is_none());
        assert!(resolve_extents(&src,0,&dst,0).is_none());
        dst.MipLevels = 64;
        assert!(resolve_extents(&dst,32,&src,0).is_none());
    }

    #[test]
    fn self_copy_rejects_overlap_but_allows_touching_edges() {
        let region = Some([4,8,0,8,16,1]);
        assert!(same_subresource_copy_conflicts([5,9,0],region));
        assert!(same_subresource_copy_conflicts([0;3],None));
        assert!(!same_subresource_copy_conflicts([8,8,0],region));
        assert!(!same_subresource_copy_conflicts([4,0,0],region));
    }
}

fn resolve_extents(
    dst: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC, dst_sub: u32,
    src: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC, src_sub: u32,
) -> Option<((u32,u32,u32), (u32,u32,u32))> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    if dst.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || src.Dimension != dst.Dimension
        || dst.SampleDesc.Count != 1 || src.SampleDesc.Count <= 1 {
        return None;
    }
    Some((stand_in::subresource_extent(dst, dst_sub)?, stand_in::subresource_extent(src, src_sub)?))
}

fn same_subresource_copy_conflicts(dst: [u32;3], region: Option<[u32;6]>) -> bool {
    let Some(region) = region else { return true };
    (0..3).all(|axis| {
        let start = region[axis];
        let end = region[axis + 3];
        end <= start || (dst[axis] < end && dst[axis].saturating_add(end - start) > start)
    })
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _zone = larp_tracy::zone_fine!("list: copy texture region");
    use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    // SAFETY: the title passes both locations (null is tolerated).
    let (Some(list), Some(&dst), Some(&src)) = (host_list(this), unsafe { dst.as_ref() }, unsafe {
        src.as_ref()
    }) else {
        return;
    };
    let Some(to) = crate::resource::host_resource(dst.resource) else {
        // Texture to buffer: a read back. The list copies the texels
        // into a host buffer of ours; once it has run they go to the
        // title's buffer (`HostList::defer_read_back`).
        // The title reads two tiny float targets back every frame (5x1
        // and 1x1 RGBA32F, 80 and 16 bytes: one run), and read a buffer
        // nobody wrote.
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let made = read_back(list, dst, x, y, z, src, source_box);
        if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                return;
            }
            let source = crate::resource::host_resource(src.resource).map(|r| {
                // SAFETY: a live resource.
                let d = unsafe { r.GetDesc() };
                format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
            });
            tracing::debug!(
                copies = n,
                made = ?made,
                source = ?source,
                source_kind = src.kind,
                destination_kind = dst.kind,
                destination_offset = dst.footprint.offset,
                destination_bytes = ?dst.footprint.bytes(),
                "copies: a texture to buffer copy (a read back)"
            );
        }
        return;
    };
    let mut from = src;
    let _upload; // keeps the source alive while this call records it
    #[cfg(feature = "diagnostics")]
    let mut read = None;
    if src.kind == FOOTPRINT {
        if crate::resource::stands_in(dst.resource) {
            // SAFETY: live destination resource.
            let dst_host = unsafe { to.GetDesc() }.Format.0 as u32;
            let src_fmt = crate::resource::pc_format(src.footprint.format());
            if src_fmt != dst_host {
                let dst_own = crate::resource::own_format(dst.resource);
                if let Some(mode) =
                    crate::resource::stand_in_mode(dst_host, src_fmt, dst_own, src_fmt)
                {
                    stand_in::copy_footprint(this, list, dst, &to, x, y, z, src, source_box, mode);
                } else {
                    stand_in::warn_unlike(dst.resource, src.resource, dst_host, src_fmt);
                }
                return;
            }
        }
        let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
            return;
        };
        let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
            return;
        };
        // Memory the GPU owns: from its host copy, on the card.
        let (buffer, offset) = if crate::regions::owned(data as usize, bytes as usize) {
            let Some(placed) = owned_footprint_source(list, host, data as u64, bytes) else {
                return;
            };
            placed
        } else {
            let Some((buffer, staging)) = list.upload(host, bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            (buffer, 0)
        };
        from.resource = buffer.as_raw().cast_const().cast();
        from.footprint.offset = offset;
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: a live buffer.
            read = Some((unsafe { buffer.GetGPUVirtualAddress() } + offset, bytes));
        }
        _upload = buffer;
    } else {
        let Some(texture) = crate::resource::host_resource(src.resource) else {
            return;
        };
        if crate::resource::stands_in(dst.resource) != crate::resource::stands_in(src.resource) {
            if let Some(mode) = stand_in::mode_for_textures(dst.resource, src.resource, &to, &texture)
            {
                stand_in::copy_texture_region(
                    this,
                    list,
                    dst,
                    &to,
                    x,
                    y,
                    z,
                    src,
                    &texture,
                    source_box,
                    mode,
                );
            } else {
                // SAFETY: live D3D12 resources.
                let (d, s) = unsafe {
                    (to.GetDesc().Format.0 as u32, texture.GetDesc().Format.0 as u32)
                };
                stand_in::warn_unlike(dst.resource, src.resource, d, s);
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        if to.as_raw() == texture.as_raw()
            && dst.footprint.offset as u32 == src.footprint.offset as u32
            // SAFETY: optional title source box, as for CopyTextureRegion below.
            && same_subresource_copy_conflicts([x,y,z], unsafe { source_box.as_ref() }.copied())
        {
            return;
        }
        uses(list, src.resource, COPY_SOURCE);
        from.resource = texture.as_raw().cast_const().cast();
    }
    uses(list, dst.resource, COPY_DEST);
    crate::texture::host_written(dst.resource);
    let mut to_location = dst;
    to_location.resource = to.as_raw().cast_const().cast();
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    {
        let text = || {
            // SAFETY: a live texture; the box is the title's or null.
            let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
            format!(
                "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                dst.resource,
                d.Width,
                d.Height,
                d.Format.0,
                dst.kind,
                src.resource,
                src.kind,
                (src.kind == FOOTPRINT).then_some(src.footprint)
            )
        };
        match read {
            Some(range) => list.note_read(text, range),
            None => list.note_op(text),
        }
    }
    const _: () = assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
    list.note_gpu_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; both locations in the host's layout, naming
    // live resources; the box is the title's (same layout).
    unsafe {
        list.list.CopyTextureRegion(
            (&raw const to_location).cast(),
            x,
            y,
            z,
            (&raw const from).cast(),
            host_box,
        )
    };
}

/// The buffer and offset a buffer-to-texture copy reads `bytes` of title
/// memory at `data` from, memory the GPU owns: its host copy, where the
/// offset suits a placed footprint (512 bytes); else a buffer of the list's
/// own the bytes are first copied into on the card. `None` (said once) if
/// there is no host copy.
fn owned_footprint_source(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    data: u64,
    bytes: u64,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    };
    let Some(shadow) = crate::shadow::find(data, bytes).filter(|s| s.left(data) >= bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    shadow.refresh(list, data, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, bytes));
    #[cfg(feature = "diagnostics")]
    crate::regions::on_card(0, data as usize, bytes as usize);
    let at = shadow.offset(data);
    crate::barriers::wait_for_copy(list, crate::barriers::Wait::CopyBefore, &shadow.buffer, None);
    if at.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) {
        return Some((shadow.buffer.clone(), at));
    }
    let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    // SAFETY: an open list; the range lies in the live copy (checked
    // above); `through` is fresh, so in the common state until this copy.
    unsafe {
        list.list.CopyBufferRegion(&through, 0, &shadow.buffer, at, bytes);
        list.list.ResourceBarrier(&[crate::host::transition(
            &through,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    list.keep(&through);
    Some((through, 0))
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    // A buffer object of `crate::bufobj`'s class there leaves it: the texels
    // go to title memory.
    crate::bufobj::destination(data as usize, bytes as usize);
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    // Memory the GPU owns: straight into its host copy, on the card, where
    // the title's rows are pitched as the host's and the offset suits a
    // placed footprint; else not made (said once).
    let owned = if crate::regions::owned(data as usize, bytes as usize) {
        use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        let mut title = dst.footprint;
        title.offset = 0;
        let copy = crate::shadow::find(data as u64, bytes).filter(|s| s.left(data as u64) >= bytes);
        let Some(copy) = copy.filter(|c| {
            title == footprint && c.offset(data as u64).is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
        }) else {
            crate::regions::refused(crate::regions::Refused::ReadBack, data as usize, bytes as usize);
            return Err("into memory the GPU owns, with rows or an offset the host cannot copy to");
        };
        copy.refresh(list, data as u64, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, bytes as u64));
        copy.gpu_writes(list, data as u64, bytes);
        #[cfg(feature = "diagnostics")]
        crate::regions::on_card(data as usize, 0, bytes as usize);
        title.offset = copy.offset(data as u64);
        Some((copy.buffer.clone(), title))
    } else {
        None
    };
    if let Some((buffer, placed)) = owned {
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        let mut from = src;
        from.resource = texture.as_raw().cast_const().cast();
        let mut to = dst;
        to.resource = buffer.as_raw().cast_const().cast();
        to.footprint = placed;
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        list.note_gpu_work();
        list.bump_indirect_epoch();
        crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
        // SAFETY: an open list; both locations in the host's layout, naming
        // a live texture and the live host copy, which the list keeps; the
        // footprint lies in the copy (checked above); the box is the
        // title's.
        unsafe {
            list.list
                .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
        };
        crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
        return Ok(());
    }
    let buffer = host.read_back_buffer(crate::hostmem::Pool::ReadBack, size).ok_or("no read-back buffer")?;
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(src.resource);
    }
    uses(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    list.note_gpu_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

/// The title's copy of a readback item's level, where it states it
/// (`gctx_copy_from_texture_memory_q`, `crate::copyback::buffers`
/// `item_copy`): subresource `subresource` of title texture `resource` into
/// the item's block `buffer` at `footprint`, recorded in title list `this`
/// where it stands, as a read back of [`copy_texture_region`]'s.
/// False if there is no list or host copy.
pub(crate) fn copy_into_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let (Some(list), Some(copy)) = (host_list(this), crate::resource::host_copy(resource)) else {
        return false;
    };
    let texture = &copy.texture;
    // The title's `gctx_copy_from_texture_memory_q` uses `CopyMemoryToMemoryX`
    // on the console and may not transition the texture into a copy-source
    // layout first. For title-managed textures (`rest().is_none()`), bracket
    // with a layout transition to `COPY_SOURCE` (and back) when the texture's
    // current layout does not allow copy reads, or emit a copy-before barrier
    // otherwise so prior GPU writes (and DCC on AMD) are visible to
    // `CopyTextureRegion`. Layer-owned textures (`rest().is_some()`) are
    // transitioned by `uses` via `own_use`.
    // For title-managed textures (`rest().is_none()`), bracket with a layout
    // transition to `COPY_SOURCE` (and back) when the texture's current layout
    // does not allow copy reads, or emit a copy-before barrier otherwise so
    // prior GPU writes (and DCC on AMD) are visible to `CopyTextureRegion`.
    // Fail closed if `subresource` names no subresource of the texture (larpcity/larp#2259).
    let bracket = if copy.rest().is_none() {
        match copy_bracket(list.layout_of_now(&copy, subresource)) {
            CopyBracket::Invalid => return false,
            CopyBracket::Unbracketed => None,
            CopyBracket::Around(l) => Some(crate::barriers::around(
                texture,
                [subresource, 0, 0, 0, 0, 0],
                l,
                crate::barriers::ACCESS_COPY_SOURCE,
            )),
        }
    } else {
        None
    };
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(resource);
    }
    uses(list, resource, COPY_SOURCE);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("copy of {resource:?} sub {subresource} into a readback item's block"));
    if let Some([to_barrier, _]) = bracket {
        crate::barriers::record_textures(&list.list, &[to_barrier]);
    } else if copy.rest().is_none() {
        crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    }
    list.note_gpu_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list; a live texture and our buffer, which the list
    // keeps until it is reset; the footprint lies in the buffer.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    if let Some([_, from_barrier]) = bracket {
        crate::barriers::record_textures(&list.list, &[from_barrier]);
    } else if copy.rest().is_none() {
        crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    }
    list.keep(buffer);
    true
}

/// What a copy of a flattened subresource of a title-managed texture needs
/// from the barriers, by the subresource's current host layout (`None` where
/// the lookup found no such subresource; larpcity/larp#2259).
enum CopyBracket {
    Invalid,
    Unbracketed,
    Around(u32),
}

fn copy_bracket(layout: Option<u32>) -> CopyBracket {
    match layout {
        None => CopyBracket::Invalid,
        Some(l) if crate::barriers::holds(l, crate::barriers::ACCESS_COPY_SOURCE) => CopyBracket::Unbracketed,
        Some(l) => CopyBracket::Around(l),
    }
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve");
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if crate::resource::stands_in(dst) != crate::resource::stands_in(src) {
            if let Some(mode) = stand_in::mode_for_textures(dst, src, &to, &from) {
                stand_in::resolve(this, list, dst, &to, dst_sub, src, &from, src_sub, mode);
            } else {
                // SAFETY: live D3D12 resources.
                let (d, s) =
                    unsafe { (to.GetDesc().Format.0 as u32, from.GetDesc().Format.0 as u32) };
                stand_in::warn_unlike(dst, src, d, s);
            }
            return;
        }
        // SAFETY: live resources held by the title.
        let (a, b) = unsafe { (to.GetDesc(), from.GetDesc()) };
        let Some((dest, source)) = resolve_extents(&a, dst_sub, &b, src_sub) else { return };
        uses(list, dst, RESOLVE_DEST);
        uses(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        list.note_gpu_work();
        list.bump_indirect_epoch();
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if dest == source {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else {
                let list1: &ID3D12GraphicsCommandList1 = &list.list7;
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: dest.0.min(source.0) as i32,
                    bottom: dest.1.min(source.1) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
    else {
        return;
    };
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    // SAFETY: the title passes four floats (null is tolerated).
    let Some(color) = (unsafe { color.as_ref() }) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear colour of {:#x} {}x{} f{} to {color:?}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || format!("colour to {color:?}, {count} rectangles"));
    const RENDER_TARGET: u32 = 0x4;
    let rtv = host.rtv(0, Some(texture), record.desc().as_ref());
    list.note_gpu_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        uses(list, record.resource, RENDER_TARGET);
        list.list.ClearRenderTargetView(rtv, color, rects);
    }
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
    let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
    else {
        return;
    };
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    // Zero depth|stencil bits is a D3D12-invalid no-op drivers have faulted on (larpcity/larp#6533).
    let Some(clear_flags) = dsv_clear_flags(flags) else {
        return;
    };
    let rects = (count > 0 && !rects.is_null()).then(|| {
        // SAFETY: the title passes `count` rectangles, laid out as the host's.
        unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
    });
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear depth of {:#x} {}x{} f{} flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || {
        format!("depth flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles")
    });
    const DEPTH_WRITE: u32 = 0x10;
    uses(list, record.resource, DEPTH_WRITE);
    if crate::resource::depth_and_unordered(record.resource) {
        crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let dsv = host.dsv(texture, record.depth_desc().as_ref());
    list.note_gpu_work();
    list.bump_indirect_epoch();
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        list.list
            .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(clear_flags), depth, stencil, rects)
    };
}

fn dsv_clear_flags(flags: u32) -> Option<i32> {
    let clear = (flags & 3) as i32;
    (clear != 0).then_some(clear)
}

/// `AlignedDestinationBufferOffset` must be 8-byte aligned; `offset + count * elem <= size`, no overflow.
fn resolve_range_fits(offset: u64, count: u64, elem_bytes: u64, size: u64) -> bool {
    offset.is_multiple_of(8)
        && count
            .checked_mul(elem_bytes)
            .and_then(|total| offset.checked_add(total))
            .is_some_and(|end| end <= size)
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: copy memory");
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
        && !copy_owned(list, dst, src, len)
    {
        let len = len as usize;
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

#[cfg(feature = "diagnostics")]
pub(crate) const RECORDING_SHARDS: usize = 32;

/// Recording threads use separate counter shards while the report drains them.
#[cfg(feature = "diagnostics")]
pub(crate) fn recording_shard() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! { static SHARD: usize = NEXT.fetch_add(1, Relaxed) % RECORDING_SHARDS; }
    SHARD.with(|&shard| shard)
}

/// `DispatchX` counts for the title's thread-dimension and wave-size flags,
/// other flag combinations, and the thread and group totals that ran.
#[cfg(feature = "diagnostics")]
#[repr(align(64))]
struct DispatchCounts {
    common: [std::sync::atomic::AtomicU64; 4],
    ran: [std::sync::atomic::AtomicU64; 2],
    other: std::sync::Mutex<std::collections::BTreeMap<u32, u64>>,
}

#[cfg(feature = "diagnostics")]
static DISPATCH_X: [DispatchCounts; RECORDING_SHARDS] = [const {
    DispatchCounts {
        common: [const { std::sync::atomic::AtomicU64::new(0) }; 4],
        ran: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        other: std::sync::Mutex::new(std::collections::BTreeMap::new()),
    }
}; RECORDING_SHARDS];

#[cfg(feature = "diagnostics")]
const DISPATCH_FLAGS: [u32; 4] = [0, USE_THREAD_DIMENSIONS, 0x8000, 0x8000 | USE_THREAD_DIMENSIONS];

/// A `DispatchX` call with [`USE_THREAD_DIMENSIONS`] goes to the host: the
/// threads it asked for and the groups dispatched for it.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch_x(threads: u64, groups: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let counts = &DISPATCH_X[recording_shard()];
    counts.ran[0].fetch_add(threads, Relaxed);
    counts.ran[1].fetch_add(groups, Relaxed);
}

/// The report's line of `DispatchX` calls by flags.
#[cfg(feature = "diagnostics")]
pub(crate) fn dispatch_x_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut by = std::collections::BTreeMap::<u32, u64>::new();
    let mut ran = [0, 0];
    for shard in &DISPATCH_X {
        for (flags, count) in DISPATCH_FLAGS.into_iter().zip(&shard.common) {
            let n = count.swap(0, Relaxed);
            if n != 0 {
                *by.entry(flags).or_default() += n;
            }
        }
        let other = std::mem::take(&mut *shard.other.lock().unwrap_or_else(|e| e.into_inner()));
        for (flags, n) in other {
            *by.entry(flags).or_default() += n;
        }
        for (total, count) in ran.iter_mut().zip(&shard.ran) {
            *total += count.swap(0, Relaxed);
        }
    }
    let by: Vec<String> = by.iter().map(|(flags, n)| format!("{flags:#x}: {:.1}", *n as f64 / frames)).collect();
    let [threads, groups] = ran.map(|n| n as f64 / frames);
    tracing::debug!(
        "  DispatchX calls per frame by their flags: [{}]; those with bit 5 (x y z count threads) that ran asked for \
         {threads:.1} threads and {groups:.1} groups were dispatched (each count divided by the program's group size, \
         rounded up)",
        by.join(", ")
    );
}

/// `COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS` in `DispatchX`'s
/// flags: x, y and z count threads, not thread groups; such a dispatch
/// runs the groups that hold the threads it counts.
const USE_THREAD_DIMENSIONS: u32 = 1 << 5;

/// `DispatchX(x, y, z, flags)`: a dispatch with the hardware's
/// `COMPUTE_DISPATCH_INITIATOR` bits in `flags` (the ray-tracing builder
/// dispatches this way). Of them [`USE_THREAD_DIMENSIONS`] is followed;
/// bit 15, waves of 32 lanes, is the program's own.
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: dispatch");
    #[cfg(feature = "diagnostics")]
    {
        let counts = &DISPATCH_X[recording_shard()];
        if let Some(i) = DISPATCH_FLAGS.iter().position(|&common| common == flags) {
            counts.common[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            *counts.other.lock().unwrap_or_else(|e| e.into_inner()).entry(flags).or_default() += 1;
        }
    }
    state::dispatch_x(this, x, y, z, flags & USE_THREAD_DIMENSIONS != 0);
}

/// `BeginQuery(heap, type, index)`: an occlusion query runs on the host
/// (`crate::query`).
extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    if let Some(host) = host_list(this) {
        if kind == crate::query::OCCLUSION {
            host.note_gpu_work();
        }
        crate::query::begin(host, heap, kind, index);
    }
}

/// `EndQuery(heap, type, index)`, likewise.
extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    if let Some(host) = host_list(this) {
        if kind == crate::query::OCCLUSION {
            host.note_gpu_work();
        }
        crate::query::end(host, heap, kind, index);
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Occlusion
/// counts (0) of an occlusion heap are the answers the host counted
/// (`crate::query`), each as it is when this list has run: the lists that
/// counted them ran before it. Otherwise timestamps (type 2) are the GPU
/// clock then; occlusion counts of a heap the layer does not answer say a
/// million samples passed and binary occlusion (1) visible, so nothing is
/// culled by a query.
/// shortcut: timestamps, binary occlusion and pipeline statistics are not
/// run on the host GPU; their results are plausible values, not measured
/// ones (time spans come out as the submission's length). The title
/// resolves none of them.
extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve queries");
    use crate::query::{BINARY_OCCLUSION as BINARY, OCCLUSION, PIPELINE_STATISTICS, TIMESTAMP};
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    if let Some((answers, at)) = crate::query::resolved(heap, kind, first, count) {
        if !resolve_range_fits(offset, at.len() as u64, 8, size) {
            return;
        }
        if let Some(list) = host_list(this) {
            list.queries().hold(answers);
        }
        for (i, &from) in at.iter().enumerate() {
            // SAFETY: inside the buffer, checked above.
            let to = unsafe { data.add((offset + i as u64 * 8) as usize) };
            defer_write(this, to as u64, Written::Answer(from), 8);
        }
        return;
    }
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if !resolve_range_fits(offset, u64::from(count), bytes, size) {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    let _zone = larp_tracy::zone_fine!("list: set pipeline");
    crate::pipeline::bound(pipeline);
    with_state(this, |_, state| state.set_pipeline(pipeline));
}

/// Pipeline syncs `(flags, control, address, size)`: the cache
/// write-back or invalidate (vt+0x418 on newer lists) and the wait for
/// earlier work (vt+0x420) of the title's setup lists, and one cache action
/// a list after a texture is created.
/// The title orders no shader write before a read with a sync (it
/// uses barriers). The cache action records nothing (the host's barriers
/// make memory visible).
extern "system" fn sync_cache(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    #[cfg(feature = "diagnostics")]
    if let Some(list) = host_list(this) {
        crate::barriers::sync_seen(list, true, flags, control, "nothing recorded");
    }
    let _ = (this, flags, control);
}

/// The wait for earlier work of the pipeline syncs ([`sync_cache`]): a
/// global barrier ALL / COMMON to ALL / COMMON (`crate::barriers::sync_wait`).
extern "system" fn sync_wait(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        unsafe { &*this.cast::<List>() }.syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(list) = host_list(this) {
        #[cfg(feature = "diagnostics")]
        crate::barriers::sync_seen(list, false, flags, control, "a global barrier ALL>ALL access COMMON>COMMON");
        crate::barriers::sync_wait(list);
        #[cfg(feature = "diagnostics")]
        crate::barriers::title_ordered_indirect(list);
    }
    let _ = (this, flags, control);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions and its per-geometry records there and binds
/// them as root views (and wrote through our old `E_NOTIMPL` as a
/// pointer). The block is ours, from our heap: the list's state is told
/// its range, and a root view bound inside it takes the block's bytes
/// (`crate::draw::State::upload_block`).
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let _zone = larp_tracy::zone_fine!("list: allocate upload");
    // (both 32 bits wide: the upper halves of their registers are not the title's)
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    // SAFETY: the title passes one of our lists. The backing blocks are
    // retained across wait splits and never resized while in use.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    let at = uploads.lock().unwrap_or_else(|e| e.into_inner()).allocate(size as usize, align);
    with_state(this, |_, s| s.upload_block(at as u64, size));
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn quad_mask(this: This, mask: u64) {
        with_state(this, |_, s| s.set_quad_mask(mask));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(true, slot, address, false);
        with_state(this, |_, s| s.set_view(true, slot, address, 0));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(false, slot, address, false);
        with_state(this, |_, s| s.set_view(false, slot, address, 0));
    }
    /// The size the engine's setter stored for a root view bound now on
    /// this thread (`crate::rootsize::bound`; 0: none, and always 0 on a
    /// build without the hooks): it goes with the view to the draws that
    /// use it. Diagnostics: the bind is counted, and with
    /// `LARP_WRITERS=1` its binder noted, apart if the hooks are in and
    /// gave no size.
    pub(super) fn root_size(compute: bool, uav: bool, slot: u32, address: u64) -> u64 {
        let size = crate::rootsize::bound(compute, uav, slot, address);
        #[cfg(feature = "diagnostics")]
        {
            let sizeless = crate::rootsize::is_hooked() && address != 0 && size.is_none();
            crate::writers::view(compute, slot, address, sizeless);
        }
        size.unwrap_or(0)
    }
    /// Root shader resource and unordered access views have entries of
    /// their own: bound as the views above, with the size the engine has
    /// for a shader resource view (`crate::rootsize`).
    pub(super) extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(true, false, slot, address);
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(false, false, slot, address);
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(true, true, slot, address);
        with_state(this, |_, s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(false, true, slot, address);
        with_state(this, |_, s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        let _zone = larp_tracy::zone_fine!("list: index buffer");
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        let _zone = larp_tracy::zone_fine!("list: vertex buffers");
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: targets");
        // A copy of the handles, on the stack up to the eight targets a
        // list sets at most.
        let mut fixed = [0u64; 8];
        let more: Vec<u64>;
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            match fixed.get_mut(..count as usize) {
                Some(fixed) => {
                    for (i, h) in fixed.iter_mut().enumerate() {
                        *h = first + 128 * i as u64;
                    }
                    fixed
                }
                None => {
                    more = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                    &more
                }
            }
        } else {
            let given = items(handles, count);
            match fixed.get_mut(..given.len()) {
                Some(fixed) => {
                    fixed.copy_from_slice(given);
                    fixed
                }
                None => {
                    more = given.to_vec();
                    &more
                }
            }
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw(this);
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: dispatch");
        super::count_dispatch(this);
        with_state(this, |list, s| s.dispatch(list, x, y, z, false));
    }
    /// `DispatchX`; `threads`: x, y and z count threads.
    pub(super) fn dispatch_x(this: This, x: u32, y: u32, z: u32, threads: bool) {
        super::count_dispatch(this);
        with_state(this, |list, s| s.dispatch(list, x, y, z, threads));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw(this);
        if y != 1 || z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw(this);
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw(this);
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

fn count_draw(this: This) {
    // SAFETY: the recording method receives a live title list.
    unsafe { &*this.cast::<List>() }.recorded.draws.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::framewaits::happened(crate::framewaits::Then::Draw);
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: ExecuteIndirect");
    count_draw(this);
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let buffer = |resource, offset| {
        crate::resource::buffer_bytes(resource).map(|(p, width)| crate::indirect::Buffer {
            base: p as u64,
            width,
            offset,
        })
    };
    let source = buffer(arguments, offset);
    let counter = buffer(count, count_offset);
    let mut ran = false;
    if let [[kind, ..]] = args {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        let spec = (kind, stride, max);
        let records = source
            .filter(|_| count.is_null() || counter.is_some())
            .and_then(|src| crate::indirect::records(spec, src, counter));
        // A valid zero-count command reads no argument records and cannot
        // affect a query. In particular, offset == width needs no shadow.
        if max == 0 && records.is_some() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        if records.is_none() {
            crate::pipeline::note_why(format!(
                "invalid indirect buffers: kind {kind}, stride {stride}, max {max}, offset {offset}, width {:?}, count offset {count_offset}, count width {:?}",
                source.map(|b| b.width),
                counter.map(|b| b.width),
            ));
        }
        with_state(this, |list, s| {
            ran = records.is_some_and(|r| s.execute_indirect(list, spec, r));
            if kind != DISPATCH {
                s.queried(list, ran);
            }
        });
    }
    if ran {
        return;
    }
    #[cfg(feature = "diagnostics")]
    if !matches!(args, [[_, ..]]) {
        crate::pipeline::note_why(format!("unsupported indirect signature {args:?}"));
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    thread_local! {
        static RECENT: [std::cell::Cell<Option<usize>>; 16] = const { [const { std::cell::Cell::new(None) }; 16] };
    }
    const SEEN_MAX: usize = 1024;
    static SEEN_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<usize>>> = std::sync::Mutex::new(None);
    if SEEN_FULL.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let key = signature as usize;
    let first = RECENT.with(|recent| {
        let index = (((key >> 4) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize;
        let slot = &recent[index];
        if slot.replace(Some(key)) == Some(key) {
            return false;
        }
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        let first = seen.len() < SEEN_MAX && seen.insert(key);
        if seen.len() >= SEEN_MAX {
            SEEN_FULL.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        first
    });
    if first {
        tracing::warn!(
            stride,
            ?args,
            max,
            address = ?source.and_then(|b| b.base.checked_add(b.offset)).map(|a| format!("{a:#x}")),
            width = ?source.map(|b| b.width),
            offset,
            counted = !count.is_null(),
            "indirect execution: dropped (said once per signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch(this: This) {
    // SAFETY: the recording method receives a live title list.
    unsafe { &*this.cast::<List>() }.recorded.dispatches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the value at `address` compares as asked with `reference`. Only
/// 32-bit waits mask the observed word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    mask: Option<u32>,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (several
    /// runs: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in one run found it in this question).
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let (address, bytes) = self.place();
        if address == 0 {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// The raw value at the address now, if the memory is there: for the
    /// stall report.
    pub(crate) fn now(&self) -> Option<u64> {
        let (address, bytes) = self.place();
        let mut raw = [0u8; 8];
        (address != 0 && crate::host::read_into(address as *const u8, &mut raw[..bytes]))
            .then(|| u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.mask.is_some() { 4 } else { 8 })
    }

    /// Whether the wait is met with `value` at its address.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let value = self.mask.map_or(value, |mask| u64::from(value as u32 & mask));
        let reference = self.reference;
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, mask: Option<u32>) {
    let _zone = larp_tracy::zone_fine!("list: wait for a memory value");
    let wait = ValueWait {
        address,
        comparison,
        reference,
        mask,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            ?mask,
            met = wait.met(),
            "command lists: a list waits for a memory value"
        );
    }
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} mask {mask:#x?} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    cut(this, wait);
}
extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    wait_for(this, address, comparison, u64::from(reference), Some(mask));
}
extern "system" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    _flags: u32,
) {
    wait_for(this, address, comparison, reference, None);
}

/// The enhanced barriers `(group count, groups)`: the title's barrier
/// groups, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers,
/// passed to the host: the buffer barriers as global barriers with their
/// syncs and accesses, the texture barriers on the textures' host copies,
/// which are in the layouts the title states (`crate::barriers`).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _zone = larp_tracy::zone_fine!("list: barrier groups");
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0
        && let Some(list) = host_list(this)
    {
        let _orders = crate::barriers::title_groups(list, count, groups);
        #[cfg(feature = "diagnostics")]
        if _orders {
            crate::barriers::title_ordered_indirect(list);
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: made when the work recorded before them has run. Flag 1 writes
/// the GPU timestamp instead (64-bit form), flag 2 the system timestamp.
///
/// A value write into memory a value wait has named ends its host list
/// there ([`end_at_write`]): a queue waiting for it goes on when the work
/// recorded before it has run. Every write is stored in title memory when
/// its flight has run, later than its place and never earlier; for the
/// others that is all there is, which none of their readers can tell: no
/// queue waits for them, and the title's CPU reads them without a fence
/// (the clocks a few frames later for its frame statistics, the
/// watchdog's location markers at a crash).
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    crate::queues::write(crate::queues::WRITE_VALUE32);
    value_written(this, address, u64::from(value));
    write_value(this, address, Written::Value(u64::from(value)), 4);
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    crate::queues::write(match what {
        Written::GpuTimestamp => crate::queues::WRITE_GPU_CLOCK,
        Written::SystemTimestamp => crate::queues::WRITE_SYSTEM_CLOCK,
        _ => crate::queues::WRITE_VALUE64,
    });
    if let Written::Value(value) = what {
        value_written(this, address, value);
        write_value(this, address, what, 8);
    } else {
        defer_write(this, address, what, 8);
    }
}

/// A bottom-of-pipe value write: at its place if a value wait has named
/// its memory ([`end_at_write`]), else when its flight has run. Only where
/// submissions are sent ahead (`crate::host::late`): a submission that
/// runs at once has nothing in the air for a queue to wait behind.
fn write_value(this: This, address: u64, what: Written, bytes: usize) {
    if address != 0 && crate::host::late() && host_list(this).is_some() && waited(address, bytes) {
        crate::queues::write(crate::queues::WRITE_WAITED);
        end_at_write(this, address, what, bytes);
        return;
    }
    defer_write(this, address, what, bytes);
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics).
fn value_written(this: This, address: u64, value: u64) {
    let _zone = larp_tracy::zone_fine!("list: write a value");
    if address == 0 || this.is_null() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = value;
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!("WRITE VALUE at {address:#x} value {value:#x}")
        });
    }
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    if let Some(list) = host_list(this) {
        defer_write_on(list, address, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// [`defer_write`] into host list `list`.
fn defer_write_on(list: &crate::host::HostList, address: u64, what: Written, bytes: usize) {
    // At a piece's address (`crate::pieces`): not memory; refused (counted).
    if crate::pieces::holds(address, bytes as u64) {
        crate::pieces::refused(crate::pieces::Refused::ListWrite, address, bytes as u64);
        return;
    }
    // Into a buffer object of `crate::bufobj`'s class: it leaves the
    // class (the write lands in title memory).
    crate::bufobj::destination(address as usize, bytes);
    // Into memory the GPU owns: its host copy does not see it (said
    // once, counted).
    if crate::regions::touches_owned(address as usize, bytes) {
        crate::regions::refused(crate::regions::Refused::Write, address as usize, bytes);
    }
    list.defer_write(address as *mut u8, what, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_srv as *const ()),        // 0x158 SRV
    (44, state::graphics_srv as *const ()),       // 0x160 SRV
    (45, state::compute_uav as *const ()),        // 0x168 UAV
    (46, state::graphics_uav as *const ()),       // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, begin_query as *const ()),            // 0xe0 BeginQuery
    (29, end_query as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs, 0x408 and 0x410 (0x418 and 0x420 on newer lists):
    // a cache action, a wait for earlier work.
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`:
/// the quad sample mask, sixteen bits of sample enables for each pixel of a
/// 2 x 2 quad, in place of the pipeline's sample mask until the next
/// pipeline set; the title sends it from its state flush before a draw, and
/// fades entities and cross-fades levels of detail with it.
/// Kept by the draw state
/// (`crate::draw::State::set_quad_mask`), which draws with a pipeline's
/// variant that kills the pixels it leaves out.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, state::quad_mask as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down ([`thin`]).
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

mod thin;

/// Trims cached thin-list back-lists outside their locks.
pub(crate) fn thin_trim_idle() {
    thin::trim_idle();
}

/// Configured Windows priority of the list translators, without starting them.
pub fn translator_priority() -> i32 {
    thin::priority()
}

/// Whether list calls are written down and translated by threads of ours
/// (`LARP_DEFER_LISTS=1`/`auto`).
pub(crate) fn thin_on() -> bool {
    thin::on()
}

/// A frame the title presented (`LARP_DEFER_LISTS=auto` chooses who
/// translates from them).
pub(crate) fn thin_frame(now: std::time::Instant) {
    thin::frame(now);
}

/// The lists to run for a submission of the title's `lists`: with calls
/// written down, the lists of ours they were translated into (waited for).
pub(crate) fn thin_submitted(lists: &[This]) -> Vec<This> {
    thin::submitted(lists)
}

/// Before the title rewrites a global block's table (the caller lets one
/// rewrite run at a time): while the returned guard lives, the persistent
/// tables this thread writes are kept from draws being translated (none unless
/// lists are written down).
pub fn thin_drain() -> Option<impl Sized> {
    thin::drain()
}

/// Held around a draw's reading of persistent table `i` (none unless list
/// calls are written down: `thin`).
pub(crate) fn table_reading(i: u32) -> Option<impl Sized> {
    thin::reading(i)
}

/// Whether this thread is rewriting a global table.
pub(crate) fn tables_rewriting() -> bool {
    thin::rewriting()
}

/// Persistent table `i` is about to be written (`crate::tablefill`).
pub(crate) fn table_writing(i: u32) {
    thin::table_writing(i);
}

/// The list a submission names in place of title list `this` (with calls
/// written down, the list of ours they are translated into; for what is
/// keyed by the list until its submission, `crate::dlssfg`).
pub(crate) fn submitted_as(this: This) -> This {
    if thin::on() { thin::submitted_as(this) } else { this }
}

#[cfg(test)]
mod wait_tests;
