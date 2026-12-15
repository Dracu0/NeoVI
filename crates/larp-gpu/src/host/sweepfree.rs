use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicBool,
    Ordering::{Acquire, Release},
};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Retired;

const WALL_EXPIRY: Duration = Duration::from_secs(2);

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

fn effective_lag(base: u64, pressure_level: u32, low_ram: bool) -> u64 {
    if pressure_level >= 2 {
        base.min(4)
    } else if pressure_level > 0 || low_ram {
        base.min(8)
    } else {
        base
    }
}

thread_local! {
    static SWEEP_RETIRED: RefCell<Option<Vec<Retired>>> = const { RefCell::new(None) };
}

struct Deferred {
    /// Submission tag at sweep start; never release before this completes.
    sweep_start_tag: u64,
    /// Wait for this submission, including its copy-back, to finish.
    tag: u64,
    /// Wall-clock timestamp when the sweep deferred this batch.
    at: Instant,
    objects: Vec<Retired>,
}

fn batch_due(batch: &Deferred, finished: u64, under_pressure: bool, now: Instant) -> bool {
    if finished < batch.sweep_start_tag {
        return false;
    }
    finished >= batch.tag || under_pressure || now.duration_since(batch.at) >= WALL_EXPIRY
}

fn take_due(
    pending: &mut VecDeque<Deferred>,
    finished: u64,
    under_pressure: bool,
    now: Instant,
) -> Vec<Deferred> {
    if !pending
        .iter()
        .any(|batch| batch_due(batch, finished, under_pressure, now))
    {
        return Vec::new();
    }
    let mut due = Vec::new();
    let count = pending.len();
    for _ in 0..count {
        if let Some(batch) = pending.pop_front() {
            if batch_due(&batch, finished, under_pressure, now) {
                due.push(batch);
            } else {
                pending.push_back(batch);
            }
        }
    }
    if pending.is_empty() && pending.capacity() > 64 {
        pending.shrink_to_fit();
    }
    due
}
static PENDING: Mutex<VecDeque<Deferred>> = Mutex::new(VecDeque::new());
static HAS_PENDING: AtomicBool = AtomicBool::new(false);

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

impl super::Host {
    /// All the sweep's shadows wait for the same tag. Keep their existing
    /// vector as one captured object. Like individual shadows, it drops at
    /// burial and never enters the raw D3D12 resource reaper.
    pub(crate) fn retire_idle_shadows(shadows: Vec<Arc<crate::shadow::Shadow>>) {
        retire_idle_batch(shadows, super::retire);
    }
}

fn retire_idle_batch<T: Send + Sync + 'static>(shadows: Vec<Arc<T>>, retire: impl FnMut(Arc<T>)) {
    // Outside a captured sweep, preserve each object's normal fence check,
    // retirement count and target-view invalidation.
    if let Some(shadows) = capture(shadows) {
        shadows.into_iter().for_each(retire);
    }
}

/// Runs under the submission lock. The sweep's own idle and reference
/// checks still apply. After unlinking the objects, keep them alive behind
/// the current flights and the extra submission lag.
pub(super) fn sweep() {
    SWEEP_RETIRED.with(|retired| *retired.borrow_mut() = Some(Vec::new()));
    super::sweep();
    let objects =
        SWEEP_RETIRED.with(|retired| retired.borrow_mut().take().expect("the sweep's objects"));
    if objects.is_empty() {
        return;
    }
    let sweep_start_tag = super::started();
    let scaled_lag = effective_lag(lag(), crate::cardmem::pressure_level(), crate::heaps::low_ram());
    let tag = sweep_start_tag.saturating_add(scaled_lag);
    let at = Instant::now();
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    pending.push_back(Deferred {
        sweep_start_tag,
        tag,
        at,
        objects,
    });
    HAS_PENDING.store(true, Release);
}

/// Take fence-complete batches under the lock and release them outside it.
pub(super) fn bury(finished: u64) {
    if !HAS_PENDING.load(Acquire) {
        return;
    }
    let under_pressure = crate::cardmem::under_pressure() || crate::heaps::low_ram();
    let now = Instant::now();
    let due = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let due = take_due(&mut pending, finished, under_pressure, now);
        HAS_PENDING.store(!pending.is_empty(), Release);
        due
    };
    super::drop_retired(due.into_iter().flat_map(|batch| batch.objects));
}

#[cfg(test)]
mod idle_sweep_tests {
    use super::*;

    #[test]
    fn one_capture_keeps_every_window_alive_until_burial() {
        let windows = vec![Arc::new(1), Arc::new(2)];
        let weak: Vec<_> = windows.iter().map(Arc::downgrade).collect();
        SWEEP_RETIRED.with(|slot| {
            assert!(slot.replace(Some(Vec::new())).is_none());
            retire_idle_batch(windows, |_| panic!("bypassed sweep capture"));
            let captured = slot.take().unwrap();
            assert_eq!(captured.len(), 1);
            assert!(weak.iter().all(|w| w.strong_count() == 1));
            drop(captured);
            assert!(weak.iter().all(|w| w.strong_count() == 0));
        });
    }

    #[test]
    fn uncaptured_sweep_retires_each_window_normally() {
        let mut retired = Vec::new();
        retire_idle_batch(vec![Arc::new(1), Arc::new(2)], |window| retired.push(*window));
        assert_eq!(retired, [1, 2]);
    }

    #[test]
    fn never_frees_before_sweep_start_tag_even_under_pressure_or_expiry() {
        let old = Instant::now() - Duration::from_secs(10);
        let mut pending = VecDeque::new();
        pending.push_back(Deferred {
            sweep_start_tag: 100,
            tag: 164,
            at: old,
            objects: Vec::new(),
        });
        assert!(take_due(&mut pending, 99, true, Instant::now()).is_empty());
        assert_eq!(pending.len(), 1);
        assert_eq!(take_due(&mut pending, 100, true, Instant::now()).len(), 1);
        assert!(pending.is_empty());
    }

    #[test]
    fn pressure_and_wall_expiry_release_once_sweep_start_tag_finishes() {
        let now = Instant::now();
        let mut pending = VecDeque::new();
        pending.push_back(Deferred {
            sweep_start_tag: 50,
            tag: 114,
            at: now,
            objects: Vec::new(),
        });
        // Not expired, no pressure, below lag tag: keep.
        assert!(take_due(&mut pending, 60, false, now).is_empty());
        // Wall-clock expired after sweep_start_tag: release even without pressure.
        assert_eq!(take_due(&mut pending, 50, false, now + WALL_EXPIRY).len(), 1);
        assert_eq!(effective_lag(64, 0, false), 64);
        assert_eq!(effective_lag(64, 1, false), 8);
        assert_eq!(effective_lag(64, 0, true), 8);
        assert_eq!(effective_lag(64, 2, false), 4);
    }

    #[test]
    fn non_monotonic_tags_do_not_block_later_due_batches() {
        let now = Instant::now();
        let mut pending = VecDeque::new();
        pending.push_back(Deferred {
            sweep_start_tag: 10,
            tag: 74,
            at: now,
            objects: Vec::new(),
        });
        pending.push_back(Deferred {
            sweep_start_tag: 12,
            tag: 16,
            at: now,
            objects: Vec::new(),
        });
        let due = take_due(&mut pending, 20, false, now);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].tag, 16);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].tag, 74);
    }
}
