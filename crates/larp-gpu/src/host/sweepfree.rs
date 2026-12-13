use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicBool,
    Ordering::{AcqRel, Acquire, Release},
};
use std::sync::{Condvar, Mutex, OnceLock};

use super::Retired;

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| !std::env::var("LARP_SWEEP").is_ok_and(|v| matches!(v.trim(), "0" | "off")))
}

fn lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        std::env::var("LARP_BURY_LAG")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    })
}

thread_local! {
    static SWEEP_RETIRED: RefCell<Option<Vec<Retired>>> = const { RefCell::new(None) };
}

struct Deferred {
    /// Wait for this submission, including its copy-back, to finish.
    tag: u64,
    objects: Vec<Retired>,
}

struct PendingQueue {
    batches: Mutex<VecDeque<Deferred>>,
    has_pending: AtomicBool,
}

impl PendingQueue {
    const fn new() -> Self {
        Self {
            batches: Mutex::new(VecDeque::new()),
            has_pending: AtomicBool::new(false),
        }
    }

    fn push(&self, tag: u64, objects: Vec<Retired>) {
        if objects.is_empty() {
            return;
        }
        let mut pending = self.batches.lock().unwrap_or_else(|e| e.into_inner());
        pending.push_back(Deferred { tag, objects });
        self.has_pending.store(true, Release);
    }

    fn take_due(&self, finished: u64) -> Vec<Deferred> {
        if !self.has_pending.load(Acquire) {
            return Vec::new();
        }
        let mut pending = self.batches.lock().unwrap_or_else(|e| e.into_inner());
        let count = pending
            .iter()
            .take_while(|batch| batch.tag <= finished)
            .count();
        let due: Vec<_> = pending.drain(..count).collect();
        self.has_pending.store(!pending.is_empty(), Release);
        due
    }
}

static PENDING: PendingQueue = PendingQueue::new();

/// Coalesced single-slot trigger for the background 1-second sweep worker:
/// at most one sweep job is queued at a time so requests never pile up.
struct SweepTrigger {
    pending: AtomicBool,
    stop: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

impl SweepTrigger {
    const fn new() -> Self {
        Self {
            pending: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    /// Requests a background sweep, returning `true` if a new job was queued or
    /// `false` if one was already pending and coalesced.
    fn request(&self) -> bool {
        if self.pending.swap(true, AcqRel) {
            return false;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.notify_one();
        true
    }

    /// Blocks until a pending sweep is ready and claims it, or returns `false`
    /// once stopped.
    fn wait_next(&self) -> bool {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.pending.swap(false, AcqRel) {
                return true;
            }
            if self.stop.load(Acquire) {
                return false;
            }
            guard = self.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    fn stop(&self) {
        self.stop.store(true, Release);
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.notify_all();
    }
}

static TRIGGER: SweepTrigger = SweepTrigger::new();
static WORKER_STARTED: OnceLock<bool> = OnceLock::new();

struct SweepRetiredGuard;

impl SweepRetiredGuard {
    fn enter() -> Self {
        SWEEP_RETIRED.with(|retired| *retired.borrow_mut() = Some(Vec::new()));
        Self
    }

    fn take(self) -> Vec<Retired> {
        let objects = SWEEP_RETIRED
            .with(|retired| retired.borrow_mut().take())
            .unwrap_or_default();
        std::mem::forget(self);
        objects
    }
}

impl Drop for SweepRetiredGuard {
    fn drop(&mut self) {
        let _ = SWEEP_RETIRED.try_with(|retired| *retired.borrow_mut() = None);
    }
}

fn run_sweep_once() {
    let retired = SweepRetiredGuard::enter();
    super::sweep_idle(super::now_ms());
    let objects = retired.take();
    if objects.is_empty() {
        return;
    }
    let tag = super::started().saturating_add(lag());
    PENDING.push(tag, objects);
}

fn worker_loop() {
    super::background_thread(true);
    // SAFETY: sets only this background maintenance thread's scheduling priority.
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    while TRIGGER.wait_next() {
        run_sweep_once();
    }
}

fn ensure_worker() -> bool {
    *WORKER_STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("larp-sweep".into())
            .spawn(worker_loop)
            .inspect_err(|e| {
                tracing::warn!(
                    error = %e,
                    "sweepfree: failed to spawn background sweep worker; falling back to inline sweep"
                );
            })
            .is_ok()
    })
}

/// Capture retirements from this thread's sweep before the normal
/// retirement path can drop them or hand them to the reaper.
pub(super) fn capture<T: 'static>(object: T) -> Option<T> {
    let mut object = Some(object);
    let _ = SWEEP_RETIRED.try_with(|retired| {
        if let Some(retired) = retired.borrow_mut().as_mut() {
            retired.push(Retired(Box::new(
                object.take().expect("the object being retired"),
            )));
        }
    });
    object
}

/// Signals the background worker once a second without running D3D12 trims or
/// direct `Release()` drops synchronously inside `self.submitted.lock()`.
/// Unlinked objects captured via [`capture`] stay alive behind the current
/// flights and the extra submission lag.
pub(super) fn sweep() {
    if !super::sweep_due(super::now_ms()) {
        return;
    }
    if ensure_worker() {
        let _ = TRIGGER.request();
    } else {
        run_sweep_once();
    }
}

/// Take fence-complete batches under the lock and release them outside it.
pub(super) fn bury(finished: u64) {
    let due = PENDING.take_due(finished);
    if due.is_empty() {
        return;
    }
    super::drop_retired(due.into_iter().flat_map(|batch| batch.objects));
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use super::*;

    #[test]
    fn coalesced_trigger_never_queues_more_than_one_pending_sweep() {
        let trigger = Arc::new(SweepTrigger::new());
        let runs = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));

        let worker = {
            let trigger = Arc::clone(&trigger);
            let runs = Arc::clone(&runs);
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            std::thread::spawn(move || {
                while trigger.wait_next() {
                    let count = runs.fetch_add(1, Relaxed) + 1;
                    if count == 1 {
                        entered.wait();
                        release.wait();
                    }
                }
            })
        };

        assert!(trigger.request());
        entered.wait();

        // While job #1 is running, 50 triggers must coalesce into at most 1 follow-up.
        assert!(trigger.request());
        for _ in 0..49 {
            assert!(!trigger.request());
        }

        release.wait();
        trigger.stop();
        worker.join().expect("sweep worker panicked");
        assert_eq!(runs.load(Relaxed), 2);
    }

    #[test]
    fn coalesced_trigger_collapses_burst_before_worker_starts() {
        let trigger = Arc::new(SweepTrigger::new());
        assert!(trigger.request());
        for _ in 0..32 {
            assert!(!trigger.request());
        }
        assert!(trigger.wait_next());
        trigger.stop();
        assert!(!trigger.wait_next());
    }

    #[test]
    fn pending_queue_takes_only_due_batches_and_tracks_has_pending() {
        let queue = PendingQueue::new();
        assert!(queue.take_due(100).is_empty());

        queue.push(10, vec![Retired(Box::new(1u32))]);
        queue.push(20, vec![Retired(Box::new(2u32))]);
        assert!(queue.has_pending.load(Acquire));

        assert!(queue.take_due(9).is_empty());
        assert!(queue.has_pending.load(Acquire));

        let due = queue.take_due(10);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].tag, 10);
        assert!(queue.has_pending.load(Acquire));

        let rest = queue.take_due(20);
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].tag, 20);
        assert!(!queue.has_pending.load(Acquire));
    }

    #[test]
    fn sweep_retired_guard_captures_and_clears_tls_even_on_panic() {
        assert!(capture(42u32).is_some());

        let retired = SweepRetiredGuard::enter();
        assert!(capture(99u32).is_none());
        let captured = retired.take();
        assert_eq!(captured.len(), 1);
        assert!(capture(77u32).is_some());

        let panicked = std::panic::catch_unwind(|| {
            let _guard = SweepRetiredGuard::enter();
            assert!(capture(123u32).is_none());
            panic!("simulated sweep panic");
        });
        assert!(panicked.is_err());
        assert!(capture(55u32).is_some());
    }
}
