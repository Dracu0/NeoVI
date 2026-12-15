//! The title's write-combined heap, committed as it is used.
//!
//! The title commits the whole heap at start (`xmem_init_memtype_heaps`,
//! the console's size for it) and its allocator hands out ranges of it;
//! an allocation that finds no room stops the title at a break. The
//! allocator keeps its books beside the heap, not in it, and takes and
//! frees through two entries of its class (`xmem_extheap_alloc_vfn`,
//! `xmem_extheap_free_vfn`).
//! Nothing of the title's needs a byte of the heap
//! outside a live allocation, and none relies on an allocation's memory
//! being cleared.
//!
//! So the heap is only reserved here ([`on_demand`], asked by
//! `XMemVirtualAlloc`), at a size no quality option reaches, and the two
//! entries are detoured: an allocation's pages are committed when the
//! allocator hands it out ([`allocated`]), and when it is freed the pages
//! no neighbour shares are given back ([`freeing`]). The process then
//! holds what the title has allocated, not the console's worst case.
//!
//! The pages are given back before the allocator hears of the free: until
//! then no other allocation can be handed their range, and one handed a
//! neighbouring range meanwhile commits its own pages again before its
//! caller has the address.
//!
//! On the console a freed range stays readable. A read or write of the
//! heap outside a live allocation (the title's after a free, or one of
//! ours of a buffer just released) faults here; the handler commits the
//! page and has the instruction run again, and the count is in the memory
//! line ([`figures`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, VirtualAlloc, VirtualFree};

/// The host's page.
const PAGE: usize = 4096;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation and the protection its pages are committed with,
/// zeros until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
#[derive(Clone, Copy)]
struct LiveRange {
    len: usize,
    committed_bytes: u64,
}

const FAULT_RING_CAP: usize = 1024;
const FAULT_RING_MASK: usize = FAULT_RING_CAP - 1;
/// Fault-committed 4 KiB page addresses queued wait-free from `outside()` for
/// `allocated()` / `freeing()` to adopt or reclaim. `0` means an empty slot.
static FAULT_RING: [AtomicUsize; FAULT_RING_CAP] = [const { AtomicUsize::new(0) }; FAULT_RING_CAP];
static FAULT_HEAD: AtomicUsize = AtomicUsize::new(0);
static FAULT_TAIL: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct Book {
    live: BTreeMap<usize, LiveRange>,
    /// Fault-committed 4 KiB pages drained from [`FAULT_RING`] that are not
    /// currently owned by a live allocation or decommitted yet.
    faulted: BTreeSet<usize>,
}

/// Live allocations by address (their lengths and committed page bytes) and
/// fault-committed pages drained from [`FAULT_RING`].
static LIVE: Mutex<Book> = Mutex::new(Book { live: BTreeMap::new(), faulted: BTreeSet::new() });
/// Bytes committed now and at most, pages committed by the handler, and
/// commits the host refused; then, since [`figures`] last took them, the
/// commits of [`allocated`], nanoseconds in them, the decommits of
/// [`freeing`] and nanoseconds in them (each under the live allocations'
/// lock, in every build).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const COMMITS: usize = 4;
const COMMIT_NS: usize = 5;
const DECOMMITS: usize = 6;
const DECOMMIT_NS: usize = 7;
/// Frames presented when [`figures`] last took the per-frame counts.
static FIGURES_FRAME: AtomicU64 = AtomicU64::new(0);

const OUTSIDE_LOG_CAP: usize = 8;
static OUTSIDE_LOG_AT: [AtomicUsize; OUTSIDE_LOG_CAP] = [const { AtomicUsize::new(0) }; OUTSIDE_LOG_CAP];
static OUTSIDE_LOG_CODE: [AtomicUsize; OUTSIDE_LOG_CAP] = [const { AtomicUsize::new(0) }; OUTSIDE_LOG_CAP];
static OUTSIDE_LOG_WRITE: [AtomicUsize; OUTSIDE_LOG_CAP] = [const { AtomicUsize::new(0) }; OUTSIDE_LOG_CAP];
static OUTSIDE_LOG_READY: [AtomicUsize; OUTSIDE_LOG_CAP] = [const { AtomicUsize::new(0) }; OUTSIDE_LOG_CAP];

fn flush_outside_logs() {
    for i in 0..OUTSIDE_LOG_CAP {
        if OUTSIDE_LOG_READY[i].swap(0, Acquire) != 0 {
            let at = OUTSIDE_LOG_AT[i].load(Relaxed);
            let code = OUTSIDE_LOG_CODE[i].load(Relaxed);
            let write = OUTSIDE_LOG_WRITE[i].load(Relaxed) != 0;
            tracing::warn!(
                at = format_args!("{at:#x}"),
                code = format_args!("{code:#x}"),
                write,
                "write-combined heap: an access outside a live allocation, its page committed"
            );
        }
    }
}

/// The detours on the allocator's entries are in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed. Call before the title runs.
pub fn arm(allocator: usize) {
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && crate::regions::is_wc_heap(kind, flags, protect)
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Relaxed);
    install();
}

fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Relaxed);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

fn live() -> std::sync::MutexGuard<'static, Book> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records a fault-committed page from inside the VEH.
///
/// Strictly async-signal safe: wait-free (at most 4 CAS attempts), zero locks,
/// zero heap allocations, and zero non-reentrant calls.
#[inline]
fn record_fault_page(page: usize) {
    if page == 0 {
        return;
    }
    for _ in 0..4 {
        let head = FAULT_HEAD.load(Relaxed);
        let tail = FAULT_TAIL.load(Acquire);
        if head.wrapping_sub(tail) >= FAULT_RING_CAP {
            return;
        }
        if FAULT_HEAD
            .compare_exchange_weak(head, head.wrapping_add(1), Relaxed, Relaxed)
            .is_ok()
        {
            let slot = head & FAULT_RING_MASK;
            FAULT_RING[slot].store(page, Release);
            return;
        }
    }
}

fn is_page_live(live: &BTreeMap<usize, LiveRange>, page: usize) -> bool {
    let page_end = page.saturating_add(PAGE);
    live.range(..page_end)
        .next_back()
        .is_some_and(|(&a, r)| a.saturating_add(r.len) > page)
}

fn drain_fault_ring(book: &mut Book) {
    let head = FAULT_HEAD.load(Acquire);
    let mut tail = FAULT_TAIL.load(Relaxed);
    if tail == head {
        return;
    }
    let steps = head.wrapping_sub(tail).min(FAULT_RING_CAP);
    let mut added = 0u64;
    for _ in 0..steps {
        let slot = tail & FAULT_RING_MASK;
        let page = FAULT_RING[slot].swap(0, Acquire);
        if page == 0 {
            // Producer claimed this slot and has not executed its Release store yet;
            // keep `tail` here so the next drain picks it up without dropping it.
            break;
        }
        tail = tail.wrapping_add(1);
        if !is_page_live(&book.live, page) && book.faulted.insert(page) {
            added += PAGE as u64;
        }
    }
    FAULT_TAIL.store(tail, Release);
    if added > 0 {
        let now = COUNTS[0].fetch_add(added, Relaxed) + added;
        COUNTS[1].fetch_max(now, Relaxed);
    }
}

fn remove_faulted_in(faulted: &mut BTreeSet<usize>, from: usize, to: usize) -> u64 {
    if from >= to || faulted.range(from..to).next().is_none() {
        return 0;
    }
    let hits: Vec<usize> = faulted.range(from..to).copied().collect();
    for p in &hits {
        faulted.remove(p);
    }
    (hits.len() as u64) * (PAGE as u64)
}

fn page_span(at: usize, len: usize) -> Option<(usize, usize)> {
    let from = at & !(PAGE - 1);
    let end = at.checked_add(len.max(1))?;
    let to = end.checked_next_multiple_of(PAGE)?;
    Some((from, to))
}

/// The allocator object `allocator` handed out `[at, at + len)`: its pages
/// are committed before the caller has the address.
pub fn allocated(allocator: usize, at: usize, len: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let len = len.max(1);
    let Some((from, to)) = page_span(at, len) else {
        COUNTS[3].fetch_add(1, Relaxed);
        return;
    };
    let mut book = live();
    drain_fault_ring(&mut book);
    let started = std::time::Instant::now();
    // SAFETY: pages of the heap's reservation; committing a committed page
    // leaves it as it is.
    let done = unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, PROTECT.load(Relaxed) as u32) };
    COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[COMMITS].fetch_add(1, Relaxed);
    if done.is_null() {
        let error = std::io::Error::last_os_error();
        COUNTS[3].fetch_add(1, Relaxed);
        book.live.insert(at, LiveRange { len, committed_bytes: 0 });
        tracing::error!(at = format_args!("{at:#x}"), len, %error, "write-combined heap: an allocation's pages could not be committed");
        return;
    }
    let committed_bytes = (to - from) as u64;
    let adopted = remove_faulted_in(&mut book.faulted, from, to);
    book.live.insert(at, LiveRange { len, committed_bytes });
    let net = committed_bytes.saturating_sub(adopted);
    if net > 0 {
        let now = COUNTS[0].fetch_add(net, Relaxed) + net;
        COUNTS[1].fetch_max(now, Relaxed);
    }
}

/// The allocator object `allocator` is about to free the allocation at
/// `at`: the pages no live neighbour shares are given back.
pub fn freeing(allocator: usize, at: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let mut book = live();
    drain_fault_ring(&mut book);
    let Some(range) = book.live.remove(&at) else {
        return;
    };
    let Some((span_from, span_to)) = page_span(at, range.len) else {
        COUNTS[0].fetch_sub(range.committed_bytes, Relaxed);
        return;
    };
    let below = book.live.range(..at).next_back().map_or(0, |(&a, r)| a.saturating_add(r.len));
    let above = book.live.range(at..).next().map_or(usize::MAX, |(&a, _)| a);
    let below_end = below.checked_next_multiple_of(PAGE).unwrap_or(usize::MAX);
    let from = span_from.max(below_end);
    let to = span_to.min(above & !(PAGE - 1));
    let overlapped = remove_faulted_in(&mut book.faulted, from, to);
    // Subtract only the bytes actually committed for this allocation (plus any
    // tracked fault-committed pages in the decommitted span) so COUNTS[0] never drifts.
    COUNTS[0].fetch_sub(range.committed_bytes + overlapped, Relaxed);
    if from < to {
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation that no live
        // allocation reaches; the allocator has not freed the range yet,
        // so none is handed it meanwhile.
        unsafe { VirtualFree(from as *mut _, to - from, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
    }
    if !book.faulted.is_empty() {
        const RECLAIM_PER_FREE: usize = 64;
        let mut reclaimed = 0u64;
        let mut failed = Vec::new();
        let mut started = None;
        for _ in 0..RECLAIM_PER_FREE {
            let Some(page) = book.faulted.pop_first() else {
                break;
            };
            if is_page_live(&book.live, page) {
                COUNTS[0].fetch_sub(PAGE as u64, Relaxed);
                continue;
            }
            started.get_or_insert_with(std::time::Instant::now);
            // SAFETY: `page` is a 4 KiB-aligned page inside the heap's reservation
            // and `is_page_live` confirmed no live allocation overlaps it while `LIVE` is held.
            if unsafe { VirtualFree(page as *mut _, PAGE, MEM_DECOMMIT) } != 0 {
                COUNTS[0].fetch_sub(PAGE as u64, Relaxed);
                reclaimed += 1;
            } else {
                failed.push(page);
            }
        }
        if let Some(t) = started {
            COUNTS[DECOMMIT_NS].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            if reclaimed > 0 {
                COUNTS[DECOMMITS].fetch_add(reclaimed, Relaxed);
            }
        }
        for page in failed {
            book.faulted.insert(page);
        }
    }
}

/// Bytes of the heap committed for live allocations now and at most (a
/// page two allocations share counted for each), pages the handler
/// committed for an access outside a live allocation, and commits the host
/// refused; then per frame since the last call, commits, milliseconds in
/// them, decommits and milliseconds in them. `None` while the heap is the
/// title's own commit.
pub(crate) fn figures() -> Option<([u64; 4], [f64; 4])> {
    if RANGE[0].load(Relaxed) == 0 {
        return None;
    }
    flush_outside_logs();
    let now = crate::queue::presented();
    let frames = now.saturating_sub(FIGURES_FRAME.swap(now, Relaxed)).max(1) as f64;
    let per_frame = [COMMITS, COMMIT_NS, DECOMMITS, DECOMMIT_NS].map(|i| {
        let n = COUNTS[i].swap(0, Relaxed) as f64 / frames;
        if i == COMMIT_NS || i == DECOMMIT_NS { n / 1e6 } else { n }
    });
    Some((std::array::from_fn(|i| COUNTS[i].load(Relaxed)), per_frame))
}

/// Installs the handler for an access of the heap outside a live
/// allocation, once.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !in_range(at) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page = at & !(PAGE - 1);
        // SAFETY: a page of the heap's reservation. No lock is taken: a
        // free giving the same page back at this moment leaves it to fault
        // once more.
        if unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        record_fault_page(page);
        let idx = COUNTS[2].fetch_add(1, Relaxed);
        if idx < OUTSIDE_LOG_CAP as u64 {
            let i = idx as usize;
            OUTSIDE_LOG_AT[i].store(at, Relaxed);
            OUTSIDE_LOG_CODE[i].store(r.ExceptionAddress as usize, Relaxed);
            OUTSIDE_LOG_WRITE[i].store(usize::from(what == 1), Relaxed);
            OUTSIDE_LOG_READY[i].store(1, Release);
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}
