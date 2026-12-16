//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and returned to the
//! thread that created it (or dropped if that thread has ended). Keeping
//! reset allocators affine to their thread prevents a thread that records
//! dozens of lists a frame from rotating its allocators into lighter
//! threads' pools and inflating every pool's command-buffer high-water
//! mark. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, and compute queue lists.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

struct HomeInner<T> {
    closed: bool,
    by_kind: [Vec<T>; 3],
}

/// One thread's reset-and-free allocators, by kind (LIFO for hot reuse).
struct Home<T> {
    inner: Mutex<HomeInner<T>>,
}

impl<T> Home<T> {
    fn new() -> Self {
        Self {
            inner: Mutex::new(HomeInner {
                closed: false,
                by_kind: [Vec::new(), Vec::new(), Vec::new()],
            }),
        }
    }

    fn is_closed(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    fn push(&self, kind: usize, item: T, free_count: &AtomicUsize) {
        let rejected = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.closed {
                Some(item)
            } else {
                inner.by_kind[kind].push(item);
                free_count.fetch_add(1, Relaxed);
                None
            }
        };
        drop(rejected);
    }

    fn pop(&self, kind: usize, free_count: &AtomicUsize) -> Option<T> {
        let item = self.inner.lock().unwrap_or_else(|e| e.into_inner()).by_kind[kind].pop();
        if item.is_some() {
            free_count.fetch_sub(1, Relaxed);
        }
        item
    }

    fn close(&self, free_count: &AtomicUsize) -> Vec<T> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.closed = true;
        let total = inner.by_kind.iter().map(Vec::len).sum();
        let mut drained = Vec::with_capacity(total);
        for q in &mut inner.by_kind {
            if !q.is_empty() {
                free_count.fetch_sub(q.len(), Relaxed);
                drained.append(q);
            }
        }
        drained
    }
}

type AllocatorHome = Home<Arc<Pooled>>;

/// Reset allocators currently held across all threads' [`Home`] pools.
static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Live thread-affine [`Home`] pools so [`trim_idle`] can shed excess
/// idle allocators across threads under memory pressure.
static HOMES: Mutex<Vec<Weak<AllocatorHome>>> = Mutex::new(Vec::new());

fn register_home() -> Arc<AllocatorHome> {
    let home = Arc::new(Home::new());
    let mut registry = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    registry.retain(|weak| weak.strong_count() > 0);
    registry.push(Arc::downgrade(&home));
    home
}

fn trim_homes<T>(homes: &[Arc<Home<T>>], caps: [usize; 3], free_count: &AtomicUsize) -> Vec<T> {
    if homes.is_empty() {
        return Vec::new();
    }
    let mut totals = [0usize; 3];
    for home in homes {
        let inner = home.inner.lock().unwrap_or_else(|e| e.into_inner());
        for (kind, q) in inner.by_kind.iter().enumerate() {
            totals[kind] += q.len();
        }
    }
    let mut remaining = [0usize; 3];
    let mut any = false;
    for kind in 0..3 {
        remaining[kind] = totals[kind].saturating_sub(caps[kind]);
        any |= remaining[kind] != 0;
    }
    if !any {
        return Vec::new();
    }
    let per_home_fair = caps.map(|cap| (cap / homes.len().max(1)).max(1));
    let mut dropped = Vec::with_capacity(remaining.iter().sum());
    // First pass: trim oldest (coldest) entries from homes exceeding a fair
    // share so heavy recording threads yield without starving lighter ones.
    // Second pass: if aggregate count still exceeds the cap across many
    // light threads, trim oldest remaining entries up to the remaining excess.
    for floor in [per_home_fair, [0; 3]] {
        for home in homes {
            if remaining.iter().all(|&r| r == 0) {
                break;
            }
            let mut inner = home.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.closed {
                continue;
            }
            for (kind, rem) in remaining.iter_mut().enumerate() {
                if *rem == 0 {
                    continue;
                }
                let q = &mut inner.by_kind[kind];
                if q.len() > floor[kind] {
                    let excess = (q.len() - floor[kind]).min(*rem);
                    free_count.fetch_sub(excess, Relaxed);
                    *rem -= excess;
                    dropped.extend(q.drain(..excess));
                }
            }
        }
    }
    dropped
}

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    home: Weak<AllocatorHome>,
    /// An exclusive native recording. Check busy allocators without
    /// acquiring their lease-state locks.
    recording: AtomicBool,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.recording.store(false, Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            self.pooled.recording.store(false, Release);
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Keeps the free command-allocator pools bounded, so a one-off recording
/// spike does not pin its high-water mark of allocator memory for good:
/// reclaims idle threads' [`TakenShared`] allocators past [`idle_taken_frames`],
/// then past [`idle_caps`] per kind lets go of reset allocators no list holds
/// (outside the pool's lock). Once a second, from `host::sweep`.
/// (VODKA PR #975.)
pub(crate) fn trim_idle() {
    let pressure = crate::cardmem::figures().is_some_and(|f| f.used >= f.target())
        || crate::cardmem::under_pressure()
        || crate::heaps::low_ram();
    let frame_now = crate::queue::presented();
    let idle_frames = if pressure { 4 } else { 32 };
    let reclaimed = reclaim_idle_taken(frame_now, idle_frames);
    let_go_items(reclaimed);
    if FREE_COUNT.load(Relaxed) == 0 {
        return;
    }
    let caps = idle_caps(pressure);
    let homes: Vec<Arc<AllocatorHome>> = {
        let mut registry = HOMES.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = Vec::with_capacity(registry.len());
        registry.retain(|weak| {
            if let Some(home) = weak.upgrade() {
                live.push(home);
                true
            } else {
                false
            }
        });
        live
    };
    let dropped = trim_homes(&homes, caps, &FREE_COUNT);
    if !dropped.is_empty() {
        crate::host::retire(dropped);
    }
}

/// The free allocators kept per kind (direct, copy, compute): fewer while
/// the card's use is at or past its target.
fn idle_caps(over_target: bool) -> [usize; 3] {
    if over_target { [8, 4, 4] } else { [16, 8, 8] }
}

/// Resets an allocator no lease and no thread holds and returns it to its
/// owning thread's [`Home`] pool, or drops it if that thread has ended.
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    let Some(home) = pooled.home.upgrade().filter(|h| !h.is_closed()) else {
        return;
    };
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let kind = pooled.kind;
    home.push(kind, pooled, &FREE_COUNT);
}

/// A thread's allocators for the frame, by kind, shared with [`trim_idle`]
/// via a weak handle so idle threads release burst allocators without waiting
/// for their next command list or thread exit.
struct TakenShared {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
}

impl TakenShared {
    fn new() -> Self {
        Self {
            frame: 0,
            by_kind: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

/// Live threads' [`TakenShared`] tables for [`trim_idle`]. Never held while
/// locking any [`TakenShared`], [`Pooled::state`], or [`Home::inner`].
static TAKENS: Mutex<Vec<Weak<Mutex<TakenShared>>>> = Mutex::new(Vec::new());

fn register_taken() -> Arc<Mutex<TakenShared>> {
    let shared = Arc::new(Mutex::new(TakenShared::new()));
    let mut registry = TAKENS.lock().unwrap_or_else(|e| e.into_inner());
    registry.retain(|weak| weak.strong_count() > 0);
    registry.push(Arc::downgrade(&shared));
    shared
}

fn let_go_items(items: Vec<Arc<Pooled>>) {
    for pooled in items {
        let mut state = lock(&pooled);
        if !state.taken {
            continue;
        }
        state.taken = false;
        if state.leases == 0 {
            drop(state);
            free(pooled);
        }
    }
}

fn reclaim_idle_taken(frame_now: u64, idle_frames: u64) -> Vec<Arc<Pooled>> {
    let takens: Vec<Arc<Mutex<TakenShared>>> = {
        let mut registry = TAKENS.lock().unwrap_or_else(|e| e.into_inner());
        if registry.is_empty() {
            return Vec::new();
        }
        let mut live = Vec::with_capacity(registry.len());
        registry.retain(|weak| {
            if let Some(taken) = weak.upgrade() {
                live.push(taken);
                true
            } else {
                false
            }
        });
        if registry.is_empty() && registry.capacity() > 64 {
            registry.shrink_to_fit();
        }
        live
    };
    let mut released = Vec::new();
    for taken in takens {
        let Ok(mut shared) = taken.try_lock() else {
            continue;
        };
        if shared.frame.saturating_add(idle_frames) >= frame_now {
            continue;
        }
        for q in &mut shared.by_kind {
            if !q.is_empty() {
                drain_preserving_capacity(q, |pooled| released.push(pooled));
            }
            if q.capacity() > 16 {
                q.shrink_to_fit();
            }
        }
    }
    released
}

/// A thread's handle to its [`TakenShared`] frame allocators and affine free pool.
struct Taken {
    shared: Arc<Mutex<TakenShared>>,
    home: Option<Arc<AllocatorHome>>,
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use super::{COMPUTE, COPY, DIRECT, Home, drain_preserving_capacity, trim_homes};

    #[test]
    fn idle_caps_tighten_under_vram_pressure() {
        let (normal, tight) = (super::idle_caps(false), super::idle_caps(true));
        for i in 0..3 {
            assert!(tight[i] > 0 && tight[i] < normal[i]);
        }
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn home_keeps_allocators_affine_per_thread_and_tracks_free_count() {
        let free_count = AtomicUsize::new(0);
        let heavy = Arc::new(Home::new());
        let light = Arc::new(Home::new());

        heavy.push(DIRECT, "heavy-1", &free_count);
        heavy.push(DIRECT, "heavy-2", &free_count);
        light.push(DIRECT, "light-1", &free_count);
        light.push(COPY, "light-copy", &free_count);
        light.push(COMPUTE, "light-compute", &free_count);
        assert_eq!(free_count.load(Relaxed), 5);

        assert_eq!(light.pop(DIRECT, &free_count), Some("light-1"));
        assert_eq!(light.pop(DIRECT, &free_count), None);
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-2"));
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-1"));
        assert_eq!(light.pop(COPY, &free_count), Some("light-copy"));
        assert_eq!(light.pop(COMPUTE, &free_count), Some("light-compute"));
        assert_eq!(free_count.load(Relaxed), 0);
    }

    #[test]
    fn closing_home_drains_buffered_items_and_rejects_late_returns() {
        let free_count = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);

        home.push(DIRECT, 10u32, &free_count);
        home.push(COPY, 20u32, &free_count);
        home.push(COMPUTE, 30u32, &free_count);
        assert_eq!(free_count.load(Relaxed), 3);

        let drained = home.close(&free_count);
        assert_eq!(drained, [10, 20, 30]);
        assert_eq!(free_count.load(Relaxed), 0);
        assert!(home.is_closed());

        // A late off-thread return racing with thread exit must not re-queue
        // or inflate free_count.
        home.push(DIRECT, 40u32, &free_count);
        assert_eq!(free_count.load(Relaxed), 0);
        assert_eq!(home.pop(DIRECT, &free_count), None);

        drop(home);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn trim_homes_enforces_caps_keeping_hottest_and_updating_free_count() {
        let free_count = AtomicUsize::new(0);
        let heavy = Arc::new(Home::new());
        let light = Arc::new(Home::new());
        let homes = [heavy.clone(), light.clone()];

        for i in 0..10 {
            heavy.push(DIRECT, format!("h-{i}"), &free_count);
        }
        light.push(DIRECT, "l-0".to_owned(), &free_count);
        for i in 0..4 {
            heavy.push(COPY, format!("hc-{i}"), &free_count);
        }
        assert_eq!(free_count.load(Relaxed), 15);

        // Cap DIRECT to 6 and COPY to 2: heavy trims oldest 5 DIRECT (h-0..h-4),
        // light keeps l-0, and heavy trims oldest 2 COPY (hc-0..hc-1).
        let dropped = trim_homes(&homes, [6, 2, 2], &free_count);
        assert_eq!(dropped.len(), 7);
        assert_eq!(free_count.load(Relaxed), 8);

        assert_eq!(light.pop(DIRECT, &free_count).as_deref(), Some("l-0"));
        let mut heavy_direct = Vec::new();
        while let Some(item) = heavy.pop(DIRECT, &free_count) {
            heavy_direct.push(item);
        }
        assert_eq!(heavy_direct, ["h-9", "h-8", "h-7", "h-6", "h-5"]);
        assert_eq!(heavy.pop(COPY, &free_count).as_deref(), Some("hc-3"));
        assert_eq!(heavy.pop(COPY, &free_count).as_deref(), Some("hc-2"));
        assert_eq!(free_count.load(Relaxed), 0);
    }

    #[test]
    fn trim_homes_second_pass_trims_aggregate_excess_across_light_threads() {
        let free_count = AtomicUsize::new(0);
        let homes: Vec<_> = (0..5).map(|_| Arc::new(Home::new())).collect();
        for (i, h) in homes.iter().enumerate() {
            h.push(DIRECT, i, &free_count);
        }
        assert_eq!(free_count.load(Relaxed), 5);

        // Each home has 1 <= fair(1), so the second pass trims 2 to hit cap 3.
        let dropped = trim_homes(&homes, [3, 1, 1], &free_count);
        assert_eq!(dropped.len(), 2);
        assert_eq!(free_count.load(Relaxed), 3);
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        let mut items = Vec::new();
        {
            let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            for kind in &mut shared.by_kind {
                drain_preserving_capacity(kind, |pooled| items.push(pooled));
            }
        }
        let_go_items(items);
        if let Some(home) = self.home.take() {
            drop(home.close(&FREE_COUNT));
        }
    }
}

thread_local! {
    static TAKEN: RefCell<Option<Taken>> = const { RefCell::new(None) };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|slot| -> windows::core::Result<Arc<Pooled>> {
            let mut slot = slot.borrow_mut();
            let taken = slot.get_or_insert_with(|| Taken {
                shared: register_taken(),
                home: None,
            });
            let mut to_release = Vec::new();
            let found = {
                let mut shared = taken.shared.lock().unwrap_or_else(|e| e.into_inner());
                if shared.frame != frame {
                    for q in &mut shared.by_kind {
                        drain_preserving_capacity(q, |p| to_release.push(p));
                    }
                    shared.frame = frame;
                    None
                } else {
                    shared.by_kind[kind].iter().rev().find(|p| claim(p, frame)).cloned()
                }
            };
            if !to_release.is_empty() {
                let_go_items(to_release);
            }
            match found {
                Some(p) => Ok(p),
                None => {
                    let home = taken.home.get_or_insert_with(register_home).clone();
                    let p = take(kind, true, Some(&home))?;
                    let claimed = claim(&p, frame);
                    debug_assert!(claimed);
                    taken.shared
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .by_kind[kind]
                        .push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false, None)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    if pooled.recording.load(Relaxed) || pooled.recording.swap(true, Acquire) {
        return false;
    }
    let mut state = lock(pooled);
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept in this thread's [`Home`] pool or made,
/// taken by a thread (`taken`) or by one list alone.
fn take(kind: usize, taken: bool, home: Option<&Arc<AllocatorHome>>) -> windows::core::Result<Arc<Pooled>> {
    let kept = home.and_then(|h| h.pop(kind, &FREE_COUNT));
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                home: home.map(Arc::downgrade).unwrap_or_default(),
                recording: AtomicBool::new(false),
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); and allocators alive.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE_COUNT.load(Relaxed);
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        skipped as f64 / frames,
    );
}
