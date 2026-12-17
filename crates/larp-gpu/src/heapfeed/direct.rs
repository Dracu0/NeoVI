//! `LARP_HEAP_DIRECT=1` (opt-in, default off; LarpCity #5707, after Nipeno's
//! `RicerBoy/DropItLikeItsHot#289` design): the fed heap's card buffer in
//! card memory the CPU maps (GPU_UPLOAD, `Shadow::fed_copy`), and an
//! announcement written into it in place where that is as safe as the
//! queued copy it replaces.
//!
//! The queued copy (`Feed::queue`) puts the bytes up on the copy queue just
//! ahead of the next submission, and every submission waits for the copy
//! queue (`Host::behind_copies`): much of the graphics queue's idle a frame
//! is that wait. Written in place, the bytes need no copy and no wait.
//!
//! The cut. A queued copy goes with the first host submission that takes
//! the feed's copies after it was queued (`heapfeed::send`, inside
//! `Host::submit`, under the submission lock). Since submit-ahead the
//! title's `ExecuteCommandLists` usually returns before that: its calls wait
//! in submit-ahead's line or on a queue held at a wait for a memory value,
//! and `Host::submit` runs later on the submit thread. So the moment that
//! decides which submission sees a queued copy is the host submission's cut,
//! not the title's call. Writes in place are numbered by the same moment:
//! [`cut_locked`] is called in every `Host::submit` right after its last
//! take of the feed's copies, under the feed's lock, and it waits for the
//! bytes of every write in place decided before it. A write in place decided
//! before submission `n`'s cut is seen by `n` whole, exactly as a copy queued
//! then would be.
//!
//! Per [`SPAN`]-byte stripe of the heap, two marks, each a host submission
//! number:
//! - `COPY`: the submission whose cut took the newest queued copy into the
//!   stripe, or [`PENDING`] while that copy waits for a cut. Its copy has run
//!   once that submission has finished (`crate::host::finished`). Until then
//!   a write in place could be overwritten by that older copy, so the stripe
//!   is queued.
//! - `DIRECT`: the first submission that can see the stripe's newest write
//!   in place: the one after the newest cut when the write was decided. While
//!   that submission is cut and not finished, a write in place could change
//!   bytes it reads, so the stripe is queued instead, as today: its copy goes
//!   with the next cut.
//!
//! Title submissions waiting in submit-ahead's line (or held at a memory
//! wait) are not counted as in flight, on purpose: none of them is cut yet,
//! so a write in place before their cut reaches each of them whole, and the
//! queued copy that would replace it would be taken by the very same cut and
//! reach the same submission.
//!
//! Needs GPU upload heaps: Windows 11 24H2 or later with a large BAR (on
//! older releases the runtime has none, and the heap is fed through the copy
//! queue whatever the switch says).
//!
//! Local adaptation: announcements travel the single-lock feed path while in
//! use (never the shard path), so every queue, mark and cut meets under the
//! feed's lock exactly as above. The write-combining drain after bytes land
//! uses an `SFENCE` on x86-64 (cheaper than a full `SeqCst` fence); other
//! architectures keep the `SeqCst` fence.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};

/// Bytes of a stripe: the heap's title range is cut into stripes of this
/// size from address 0. 1 KiB cuts false `CopyPending` cascades ~3x vs 4 KiB
/// while keeping the stripe table (~2.8 MB) comfortably inside L3 cache.
pub(super) const SPAN: usize = 1 << 10;

/// Returns whether `v` explicitly disables a default-on switch.
fn is_off(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

/// Evaluates whether ReBAR direct fed-heap mapping is enabled from env values
/// (`LARP_FED_MAPPED`, defaulting on; `LARP_HEAP_DIRECT=0/off` also disables).
fn wanted_from(fed_mapped: Option<&str>, heap_direct: Option<&str>) -> bool {
    if let Some(v) = fed_mapped {
        return !is_off(v);
    }
    if let Some(v) = heap_direct {
        return !is_off(v);
    }
    true
}

/// `LARP_FED_MAPPED` (on unless `0` / `off`, also honoring `LARP_HEAP_DIRECT=0`):
/// whether the fed heap is requested in CPU-mapped card memory
/// (`D3D12_HEAP_TYPE_GPU_UPLOAD`). Hosts without GPU upload heaps fall back
/// to the copy queue regardless. Read once.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted_from(
            std::env::var("LARP_FED_MAPPED").ok().as_deref(),
            std::env::var("LARP_HEAP_DIRECT").ok().as_deref(),
        );
        tracing::info!(
            on,
            "the fed graphics heap in card memory the CPU maps (LARP_FED_MAPPED)"
        );
        on
    })
}

/// Whether the fed heap may be made in CPU-mapped card memory: requires
/// D3D12 GPU upload heap support (`D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`).
pub(crate) fn mapped_heap_allowed(upload_heaps: bool) -> bool {
    upload_heaps
}

/// A stripe's `COPY` mark while its newest queued copy waits for a cut.
const PENDING: u64 = u64::MAX;

/// Whether a write in place is safe for a stripe whose marks are `copy` and
/// `direct`, with submissions up to `cut` cut and up to `finished` done.
pub(crate) fn may_write(copy: u64, direct: u64, finished: u64, cut: u64) -> bool {
    let copy_landed = copy <= finished;
    let seen_in_flight = direct > finished && direct <= cut;
    copy_landed && !seen_in_flight
}

/// Why a range may not be written in place ([`Marks::check`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    InPlace,
    /// A queued copy into a stripe has not run (or not been cut).
    CopyPending,
    /// A submission in flight is the first to see a stripe's newest write in place.
    InFlight,
}

/// The two marks of every stripe of the heap.
struct Marks {
    copy: Box<[AtomicU64]>,
    direct: Box<[AtomicU64]>,
}

fn stripes_of(from: usize, to: usize) -> std::ops::RangeInclusive<usize> {
    from / SPAN..=(to - 1) / SPAN
}

impl Marks {
    /// For a heap of `heap_len` bytes whose first fill is queued: every
    /// stripe waits for its cut.
    fn new(heap_len: usize) -> Marks {
        let stripes = heap_len.div_ceil(SPAN);
        Marks {
            copy: (0..stripes).map(|_| AtomicU64::new(PENDING)).collect(),
            direct: (0..stripes).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Heap offsets `[from, to)` (`from < to`) against submissions cut up to
    /// `cut` and finished up to `finished`.
    fn check(&self, from: usize, to: usize, finished: u64, cut: u64) -> Verdict {
        let mut verdict = Verdict::InPlace;
        for s in stripes_of(from, to) {
            let (Some(c), Some(d)) = (self.copy.get(s), self.direct.get(s)) else { return Verdict::CopyPending };
            let (c, d) = (c.load(Relaxed), d.load(Relaxed));
            if !may_write(c, d, finished, cut) {
                if c > finished {
                    return Verdict::CopyPending;
                }
                verdict = Verdict::InFlight;
            }
        }
        verdict
    }

    /// `[from, to)` written in place with submissions up to `cut` cut: the
    /// next one is the first to see it.
    fn wrote(&self, from: usize, to: usize, cut: u64) {
        for s in stripes_of(from, to) {
            if let Some(d) = self.direct.get(s) {
                d.fetch_max(cut + 1, Relaxed);
            }
        }
    }

    /// Whether any stripe overlapping `[from, to)` received a write in place
    /// after `cut` (not yet submitted), so a coalesced copy must not bridge a
    /// gap across it.
    #[cfg(test)]
    fn has_pending_direct(&self, from: usize, to: usize, cut: u64) -> bool {
        if from >= to {
            return false;
        }
        for s in stripes_of(from, to) {
            if self.direct.get(s).is_none_or(|d| d.load(Relaxed) > cut) {
                return true;
            }
        }
        false
    }

    /// `[from, to)` queued for a copy: pending until a cut takes it.
    fn queued(&self, from: usize, to: usize) {
        for s in stripes_of(from, to) {
            if let Some(c) = self.copy.get(s) {
                c.store(PENDING, Relaxed);
            }
        }
    }

    /// Submission `number`'s cut took the queued copies into `[at, at + len)`
    /// of `ranges`: every copy queued so far (a take empties the feed's list, all
    /// under its lock), so each stripe's newest copy is among them.
    fn sent(&self, ranges: impl Iterator<Item = (u64, u64)>, number: u64) {
        for (at, len) in ranges.filter(|&(_, len)| len > 0) {
            for s in stripes_of(at as usize, (at + len) as usize) {
                if let Some(c) = self.copy.get(s) {
                    c.store(number, Relaxed);
                }
            }
        }
    }
}

static MARKS: OnceLock<Marks> = OnceLock::new();

/// The newest host submission past its cut ([`cut_locked`]). Set under the
/// feed's lock.
static CUT: AtomicU64 = AtomicU64::new(0);

/// The newest host submission whose lists were handed to the card
/// ([`executed`], fired from `Host::submit` right after `send_groups` /
/// `send_lists`, on every path past the cut via a guard). P0 (#5707): a
/// write in place decided while `CUT > EXECUTED` would be stamped
/// `CUT + 1` ("first seen by N+1") yet land in card memory ahead of
/// submission N's GPU reads, tearing across them; while the window is open
/// every write falls back to its queued copy instead.
static EXECUTED: AtomicU64 = AtomicU64::new(0);

/// Monotonic ticket counter ordering the card-buffer memcpys of writes decided
/// in place in announcement order (P1, #5707). Tickets are assigned while the
/// feed's lock is still held (so memcpy order matches decision order) without
/// blocking inside the lock; each holder waits outside the lock for
/// `WRITE_TURN` to reach its ticket, performs its memcpys and `SFENCE`, and
/// advances `WRITE_TURN` on drop (even if a panic unwinds).
static WRITE_TICKET: AtomicU64 = AtomicU64::new(0);
static WRITE_TURN: AtomicU64 = AtomicU64::new(0);
static WRITE_TURN_WAITERS: AtomicU64 = AtomicU64::new(0);

/// Raised at each cut, under the feed's lock; writes in place decided under
/// it are counted in [`WRITING`] by its parity until their bytes are written.
static EPOCH: AtomicU64 = AtomicU64::new(0);
static WRITING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static WRITING_WAITERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Writes in place and bytes; announcements queued instead because of a
/// mark (copy pending, submission in flight) and bytes; since the last line.
#[cfg(feature = "diagnostics")]
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[cfg(feature = "diagnostics")]
#[inline]
fn count_pair(base: usize, bytes: u64) {
    COUNTS[base].fetch_add(1, Relaxed);
    COUNTS[base + 1].fetch_add(bytes, Relaxed);
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn count_pair(_base: usize, _bytes: u64) {}

/// Whether writes in place are in use (the heap is in card memory the CPU
/// maps and was filled): one load.
pub(super) fn in_use() -> bool {
    MARKS.get().is_some()
}

/// The heap's `heap_len` bytes went up whole by a queued copy (the first
/// fill): every stripe waits for its cut.
pub(super) fn start(heap_len: usize) {
    let _ = MARKS.set(Marks::new(heap_len));
}

/// Whether a cut submission has not been handed to the card yet (P0,
/// #5707): writes in place must fall back to their queued copies meanwhile.
pub(super) fn post_cut() -> bool {
    CUT.load(Acquire) != EXECUTED.load(Acquire)
}

/// Heap offsets `[from, to)` (`from < to`): whether they may be written in
/// place now. Under the feed's lock. Counted.
pub(super) fn may(from: usize, to: usize) -> bool {
    let Some(m) = MARKS.get() else { return false };
    // P0: decided after a cut but before its execute, a write stamped
    // `CUT + 1` would land ahead of that submission's GPU reads.
    if post_cut() {
        count_pair(4, (to - from) as u64);
        return false;
    }
    let verdict = m.check(from, to, crate::host::finished(), CUT.load(Relaxed));
    let bytes = (to - from) as u64;
    match verdict {
        Verdict::InPlace => {}
        Verdict::CopyPending => count_pair(2, bytes),
        Verdict::InFlight => count_pair(4, bytes),
    }
    verdict == Verdict::InPlace
}

/// Heap offsets `[from, to)` are to be written in place: marked, under the
/// feed's lock.
pub(super) fn wrote(from: usize, to: usize) {
    count_pair(0, (to - from) as u64);
    if let Some(m) = MARKS.get() {
        m.wrote(from, to, CUT.load(Relaxed));
    }
}

/// Heap offsets `[from, to)` were queued for a copy. Under the feed's lock.
pub(super) fn queued(from: usize, to: usize) {
    if let Some(m) = MARKS.get() {
        m.queued(from, to);
    }
}

/// Submission `number`'s take of the queued copies (heap-relative offsets).
/// Under the feed's lock.
pub(super) fn sent(ranges: impl Iterator<Item = (u64, u64)>, number: u64) {
    if let Some(m) = MARKS.get() {
        m.sent(ranges, number);
    }
}

/// `n` writes in place decided under the feed's lock (held): counted until
/// their bytes are written ([`written`]); the epoch to give it.
pub(super) fn writing(n: usize) -> u64 {
    let epoch = EPOCH.load(Relaxed);
    WRITING[(epoch & 1) as usize].fetch_add(n as u64, Release);
    epoch
}

/// The `n` writes of `epoch` ([`writing`]) have their bytes in the card
/// buffer. The fence drains the processor's write-combining buffers first:
/// an `SFENCE` on x86-64 (cheaper than a full `SeqCst` fence, and enough:
/// only the CPU's WC stores must land before the GPU is told), a `SeqCst`
/// fence elsewhere.
pub(super) fn written(epoch: u64, n: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `SFENCE` only orders the CPU's own stores; no memory is
    // touched.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    let idx = (epoch & 1) as usize;
    if WRITING[idx].fetch_sub(n as u64, std::sync::atomic::Ordering::SeqCst) == n as u64
        && WRITING_WAITERS[idx].load(std::sync::atomic::Ordering::SeqCst) != 0
    {
        crate::fence::wake_address(WRITING[idx].as_ptr().cast());
    }
}

/// Submission `number` is past its last take of the feed's copies, under the
/// feed's lock (held when the heap is written in place; with buffer objects'
/// writes in place alone, not needed: theirs are decided under their own
/// lock and written inside the close's call): from here on a write in place
/// is first seen by the next one. The epoch whose writes the cut waits for
/// ([`wait_written`]).
pub(super) fn cut_locked(number: u64) -> u64 {
    CUT.fetch_max(number, Relaxed);
    EPOCH.fetch_add(1, Relaxed)
}

/// The newest host submission past its cut ([`cut_locked`]).
pub(super) fn cut_now() -> u64 {
    CUT.load(Relaxed)
}

/// Submission `number`'s lists were handed to the card: from here on a write
/// decided in place is first seen by a later submission, so the post-cut
/// window closes. Fired on every path past the cut (a guard in
/// `Host::submit`); `fetch_max` so a stale fire can never move it back.
pub(super) fn executed(number: u64) {
    EXECUTED.fetch_max(number, Relaxed);
}

/// The cut's second epoch bump, for object-direct closes: call while holding
/// `OWNED_SENDS` (`crate::shadow`), after [`cut_locked`]. Closes enter their
/// write epoch under that same lock, so one is either counted in an epoch
/// the cut waits for or enters the next one (decided after the cut, hence
/// covered by the [`post_cut`] gate). Returns the waited epoch.
pub(super) fn bump_epoch_locked() -> u64 {
    EPOCH.fetch_add(1, Relaxed)
}

/// Waits until `slot` equals `want`: a short spin, a brief yield burst, then
/// `WaitOnAddress` (with a 1 ms fallback timeout) so contending writers wake
/// in microseconds instead of sleeping an entire Windows timer tick (~15.6 ms)
/// in a ticket-lock convoy.
fn wait_for(slot: &AtomicU64, want: u64, waiters: &AtomicU64) {
    for _ in 0..2_000 {
        if slot.load(Acquire) == want {
            return;
        }
        std::hint::spin_loop();
    }
    for _ in 0..64 {
        if slot.load(Acquire) == want {
            return;
        }
        std::thread::yield_now();
    }
    waiters.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    loop {
        let cur = slot.load(std::sync::atomic::Ordering::SeqCst);
        if cur == want {
            break;
        }
        // SAFETY: `slot` and `cur` are live, aligned 8-byte values.
        unsafe {
            crate::fence::wait_on_address(
                slot.as_ptr().cast(),
                std::ptr::from_ref(&cur).cast(),
                size_of::<u64>(),
                1,
            );
        }
    }
    waiters.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
}

/// RAII guard releasing a [`take_write_ticket`] turn once its card-buffer
/// memcpys and `SFENCE` have finished (or on unwind, so a panic cannot stall
/// subsequent tickets).
pub(super) struct WriteTurn(u64);

impl Drop for WriteTurn {
    fn drop(&mut self) {
        WRITE_TURN.store(self.0.wrapping_add(1), std::sync::atomic::Ordering::SeqCst);
        if WRITE_TURN_WAITERS.load(std::sync::atomic::Ordering::SeqCst) != 0 {
            crate::fence::wake_address(WRITE_TURN.as_ptr().cast());
        }
    }
}

/// Assigns the next monotonic card-buffer memcpy ticket (P1, #5707).
/// Call while the feed's lock is still held so ticket order matches decision
/// order; wait on it outside the lock via [`wait_write_ticket`].
pub(super) fn take_write_ticket() -> u64 {
    WRITE_TICKET.fetch_add(1, Relaxed)
}

/// Waits until `ticket` is at the head of the write-order queue, outside the
/// feed's lock. Holds no locks, never re-acquires `FEED`, and never waits on
/// `cut_locked`/`wait_written`.
pub(super) fn wait_write_ticket(ticket: u64) -> WriteTurn {
    wait_for(&WRITE_TURN, ticket, &WRITE_TURN_WAITERS);
    WriteTurn(ticket)
}

/// Waits until the writes in place of `epoch` (decided before its cut) have
/// their bytes in the card buffer. The feed's lock is not held.
pub(super) fn wait_written(epoch: u64) {
    let idx = (epoch & 1) as usize;
    wait_for(&WRITING[idx], 0, &WRITING_WAITERS[idx]);
}

/// The meter's line (`heapfeed::line`), when in use.
#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) {
    let c: [u64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    if MARKS.get().is_none() {
        return;
    }
    let all = c[0] + c[2] + c[4];
    tracing::info!(
        "the fed graphics heap written in place (LARP_FED_MAPPED) per frame: {:.0} ranges ({:.2} MB); \
         queued instead, a copy into the stripe still pending {:.1} ({:.3} MB), \
         the stripe seen by a submission in flight {:.1} ({:.3} MB); {:.2} % in place",
        c[0] as f64 / frames,
        c[1] as f64 / 1e6 / frames,
        c[2] as f64 / frames,
        c[3] as f64 / 1e6 / frames,
        c[4] as f64 / frames,
        c[5] as f64 / 1e6 / frames,
        if all == 0 { 0.0 } else { 100.0 * c[0] as f64 / all as f64 },
    );
}

#[cfg(not(feature = "diagnostics"))]
#[allow(dead_code)]
pub(super) fn line(frames: f64) {
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::{Marks, PENDING, SPAN, Verdict, mapped_heap_allowed, may_write};

    #[test]
    fn extending_a_staged_copy_marks_the_next_stripe_until_completion() {
        let marks = Marks::new(2 * SPAN);
        marks.sent([(0, (2 * SPAN) as u64)].into_iter(), 0);
        let at = SPAN - 6;
        let mut len = 5u64;
        marks.queued(at, at + len as usize);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::InPlace);
        let offset = super::super::extend_staged(at as u64, &mut len, 16, (SPAN - 2) as u64, 3, |a, b| marks.queued(a, b));
        assert_eq!((offset, len), (Some(4), 7));
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::CopyPending);
        marks.sent([(at as u64, len)].into_iter(), 5);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 5), Verdict::CopyPending);
        assert_eq!(marks.check(SPAN, SPAN + 1, 5, 5), Verdict::InPlace);
    }

    #[test]
    fn a_pending_copy_keeps_the_stripe_queued() {
        // Copy cut by submission 10; 9 finished: not yet run.
        assert!(!may_write(10, 0, 9, 9));
        assert!(!may_write(10, 0, 9, 12));
        // 10 finished: the copy has run.
        assert!(may_write(10, 0, 10, 12));
        // Not cut yet: never landed, whatever has finished.
        assert!(!may_write(PENDING, 0, u64::MAX - 1, u64::MAX - 1));
    }

    #[test]
    fn a_submission_in_flight_that_sees_the_stripe_keeps_it_queued() {
        // Written in place for submission 7, which is cut (7) and not finished (6).
        assert!(!may_write(0, 7, 6, 7));
        // Not yet cut (waiting in submit-ahead's line, say): more writes for it are fine.
        assert!(may_write(0, 7, 6, 6));
        // Finished: fine.
        assert!(may_write(0, 7, 7, 9));
    }

    #[test]
    fn untouched_stripes_are_written_in_place() {
        assert!(may_write(0, 0, 0, 0));
        assert!(may_write(3, 2, 5, 8));
    }

    #[test]
    fn a_copy_not_cut_yet_holds_past_finished_submissions() {
        let m = Marks::new(4 * SPAN);
        m.sent([(0, 4 * SPAN as u64)].into_iter(), 10);
        m.queued(SPAN + 5, SPAN + 9);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 11), Verdict::CopyPending);
        assert_eq!(m.check(0, 16, 11, 11), Verdict::InPlace);
        m.sent([((SPAN + 5) as u64, 4)].into_iter(), 12);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 12), Verdict::CopyPending);
        assert_eq!(m.check(SPAN, SPAN + 16, 12, 12), Verdict::InPlace);
        // A range over two stripes is held by either.
        assert_eq!(m.check(SPAN - 4, SPAN + 4, 11, 12), Verdict::CopyPending);
    }

    #[test]
    fn the_first_fill_holds_every_stripe_until_it_has_run() {
        let m = Marks::new(3 * SPAN + 1);
        assert_eq!(m.check(0, 1, 50, 50), Verdict::CopyPending);
        assert_eq!(m.check(3 * SPAN, 3 * SPAN + 1, 50, 50), Verdict::CopyPending);
        m.sent([(0, (3 * SPAN + 1) as u64)].into_iter(), 51);
        assert_eq!(m.check(0, 3 * SPAN + 1, 50, 51), Verdict::CopyPending);
        assert_eq!(m.check(0, 3 * SPAN + 1, 51, 51), Verdict::InPlace);
        // Past the heap: not in place.
        assert_eq!(m.check(4 * SPAN, 4 * SPAN + 1, 51, 51), Verdict::CopyPending);
    }

    #[test]
    fn a_write_in_place_holds_its_stripe_while_its_first_viewer_runs() {
        let m = Marks::new(2 * SPAN);
        m.sent([(0, 2 * SPAN as u64)].into_iter(), 1);
        // Written with submissions cut up to 7: 8 sees it first.
        m.wrote(10, 20, 7);
        // 8 not cut (its call waits in submit-ahead's line): still in place.
        assert_eq!(m.check(0, 30, 7, 7), Verdict::InPlace);
        // 8 cut and running: queued.
        assert_eq!(m.check(0, 30, 7, 8), Verdict::InFlight);
        // The other stripe is free.
        assert_eq!(m.check(SPAN, SPAN + 30, 7, 8), Verdict::InPlace);
        // 8 finished.
        assert_eq!(m.check(0, 30, 8, 9), Verdict::InPlace);
        // A copy queued meanwhile wins over the in-flight reason.
        m.wrote(10, 20, 9);
        m.queued(0, 4);
        assert_eq!(m.check(0, 30, 9, 10), Verdict::CopyPending);
    }

    #[test]
    fn the_first_viewer_is_the_queued_copys_submission_under_submit_ahead() {
        let m = Marks::new(SPAN);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let (mut cut, mut calls) = (0u64, 0u64);
        let mut line: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
        let mut waiting: Vec<(u64, Option<u64>)> = Vec::new();
        let mut seen_by_waiting_call = 0;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match x % 7 {
                0 | 1 => {
                    calls += 1;
                    line.push_back(calls);
                }
                2..=4 if !line.is_empty() || x.is_multiple_of(5) => {
                    let call = line.pop_front();
                    cut += 1;
                    for (marked, oldest) in waiting.drain(..) {
                        assert_eq!(marked, cut, "the queued copy would go with cut {cut}");
                        if oldest.is_some() {
                            assert_eq!(call, oldest, "a call made before the write gets its bytes");
                            seen_by_waiting_call += 1;
                        }
                    }
                }
                _ => {
                    m.wrote(0, 8, cut);
                    waiting.push((m.direct[0].load(std::sync::atomic::Ordering::Relaxed), line.front().copied()));
                }
            }
        }
        assert!(seen_by_waiting_call > 0);
    }

    #[test]
    fn no_upload_heaps_falls_back_to_the_copy_queue() {
        assert!(!mapped_heap_allowed(false));
        assert!(mapped_heap_allowed(true));
    }

    #[test]
    fn post_cut_window_and_epoch_wait() {
        use std::sync::atomic::Ordering::Relaxed;
        // P0: CUT past EXECUTED reads as post-cut until the execute fires.
        // (Kept in one test so no other test can interleave on the globals.)
        let cut = super::CUT.load(Relaxed).max(super::EXECUTED.load(Relaxed)) + 1;
        super::cut_locked(cut);
        assert!(super::post_cut(), "a cut without an execute must read as post-cut");
        super::executed(cut);
        assert!(!super::post_cut(), "the execute must close the window");
        // P2: the shared epoch carries an in-flight write past a cut: the
        // cut's waited epoch is the entered one, and its wait blocks until
        // the bytes land. (This is the exact pattern `objdirect::written`
        // and `heapfeed::cut` use.)
        let epoch = super::writing(1);
        let waited = super::cut_locked(super::CUT.load(Relaxed) + 1);
        assert_eq!(waited, epoch);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| super::wait_written(waited));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!waiter.is_finished(), "the cut must wait for the entered write's bytes");
            super::written(epoch, 1);
            waiter.join().unwrap();
        });
        // Leave no trace: close the second cut's window again.
        super::executed(super::CUT.load(Relaxed));
        assert!(!super::post_cut());
    }

    #[test]
    fn has_pending_direct_tracks_unsubmitted_writes_only() {
        let m = Marks::new(4 * SPAN);
        assert_eq!(SPAN, 1 << 10);
        assert!(!m.has_pending_direct(0, 4 * SPAN, 5));
        m.wrote(SPAN + 16, SPAN + 64, 5);
        assert!(!m.has_pending_direct(0, SPAN, 5));
        assert!(m.has_pending_direct(SPAN, 2 * SPAN, 5));
        assert!(m.has_pending_direct(0, 3 * SPAN, 5));
        assert!(!m.has_pending_direct(2 * SPAN, 4 * SPAN, 5));
        assert!(!m.has_pending_direct(0, 4 * SPAN, 6));
    }

    #[test]
    fn fed_mapped_flag_defaults_on_and_honors_explicit_overrides() {
        use super::wanted_from;
        assert!(wanted_from(None, None), "ReBAR fed-heap mapping should default ON");
        assert!(wanted_from(Some("1"), None));
        assert!(wanted_from(Some("on"), None));
        assert!(!wanted_from(Some("0"), None));
        assert!(!wanted_from(Some(" off "), None));
        assert!(!wanted_from(Some("false"), None));
        assert!(!wanted_from(Some("NO"), None));
        assert!(!wanted_from(None, Some("0")));
        assert!(!wanted_from(None, Some("off")));
        assert!(wanted_from(None, Some("1")));
        // Explicit LARP_FED_MAPPED overrides LARP_HEAP_DIRECT.
        assert!(wanted_from(Some("1"), Some("0")));
        assert!(!wanted_from(Some("0"), Some("1")));
    }

    #[test]
    fn one_kib_stripe_isolation_keeps_adjacent_stripes_independent() {
        let m = Marks::new(4 * SPAN);
        assert_eq!(SPAN, 1024);
        // Initial fill lands at submission 1 so all stripes are clear to accept direct writes.
        m.sent(std::iter::once((0, (4 * SPAN) as u64)), 1);
        // Queuing or writing stripe 0 must not block neighboring 1 KiB stripes
        // at offset 1024..2048.
        m.queued(0, 512);
        assert_eq!(m.check(0, 512, 10, 10), Verdict::CopyPending);
        assert_eq!(m.check(SPAN, SPAN + 512, 10, 10), Verdict::InPlace);
        m.wrote(SPAN, SPAN + 64, 10);
        assert_eq!(m.check(SPAN, SPAN + 64, 10, 11), Verdict::InFlight);
        assert_eq!(m.check(2 * SPAN, 2 * SPAN + 64, 10, 11), Verdict::InPlace);
    }

    #[test]
    fn wait_write_ticket_wakes_immediately_without_sleep_convoy() {
        use std::sync::atomic::Ordering::SeqCst;
        // Hold the head ticket briefly so 6 followers block past spin/yield in WaitOnAddress,
        // then verify all 6 wake in a single cascade well under 100 ms (sleep(1ms) convoy would
        // serialize across 6+ timer ticks).
        let first = super::take_write_ticket();
        let followers: Vec<u64> = (0..6).map(|_| super::take_write_ticket()).collect();
        let turn = super::wait_write_ticket(first);
        let started = std::time::Instant::now();
        let done = &std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for t in followers {
                handles.push(s.spawn(move || {
                    let _g = super::wait_write_ticket(t);
                    done.fetch_add(1, SeqCst);
                }));
            }
            // Wait briefly so followers park in WaitOnAddress.
            std::thread::sleep(std::time::Duration::from_millis(2));
            let released = std::time::Instant::now();
            drop(turn);
            for h in handles {
                h.join().unwrap();
            }
            let cascade_ms = released.elapsed().as_millis();
            assert_eq!(done.load(SeqCst), 6);
            assert!(
                cascade_ms < 50,
                "ticket cascade took {cascade_ms} ms (expected < 50 ms without sleep convoy)"
            );
        });
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
    }
}
