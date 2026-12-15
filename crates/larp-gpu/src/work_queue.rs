//! Bounded and unbounded MPMC worker pools for off-submit preparation work.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Shared MPMC queue backed by a `Mutex<QueueState<T>>` and `Condvar`.
///
/// The mutex is only held to push or pop a single item and never across worker
/// callbacks or GPU/OS calls.
pub(crate) struct WorkQueue<T> {
    inner: Mutex<QueueState<T>>,
    cv: Condvar,
    cap: Option<usize>,
}

struct QueueState<T> {
    items: VecDeque<T>,
    closed: bool,
}

impl<T> WorkQueue<T> {
    /// Creates an empty queue with an optional capacity ceiling.
    pub(crate) fn new(cap: Option<usize>) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(QueueState { items: VecDeque::new(), closed: false }),
            cv: Condvar::new(),
            cap,
        })
    }

    /// Pushes `item` unless the queue is closed or at capacity.
    pub(crate) fn push(&self, item: T) -> bool {
        self.try_push(item).is_ok()
    }

    /// Pushes `item`, returning `Err(item)` if the queue is closed or at capacity.
    pub(crate) fn try_push(&self, item: T) -> Result<(), T> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed || self.cap.is_some_and(|cap| g.items.len() >= cap) {
            return Err(item);
        }
        g.items.push_back(item);
        drop(g);
        self.cv.notify_one();
        Ok(())
    }

    /// Waits for and pops the next queued item, returning `None` once closed
    /// and drained.
    pub(crate) fn pop(&self) -> Option<T> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = g.items.pop_front() {
                return Some(item);
            }
            if g.closed {
                return None;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Marks the queue closed and wakes all waiting workers so they exit once
    /// remaining items have drained.
    #[cfg(test)]
    pub(crate) fn close(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        drop(g);
        self.cv.notify_all();
    }
}

/// Scales streaming pool worker count conservatively by logical CPUs
/// (`vodka 3ab56a90fc`): capped at `2` workers on `<= 16T` (`1` for `< 8`),
/// and `(parallelism / 6).clamp(3, 4)` above `16T`, bounded by `max_workers`.
pub(crate) fn pool_workers(parallelism: usize, max_workers: usize) -> usize {
    let scaled = if parallelism <= 16 {
        (parallelism / 4).clamp(1, 2)
    } else {
        (parallelism / 6).clamp(3, 4)
    };
    scaled.min(max_workers.max(1))
}

/// Logical CPU count reported by the runtime (falls back to 1).
pub(crate) fn available_parallelism() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// Spawns `count` worker threads draining a shared [`WorkQueue<T>`].
/// Returns `None` only if all thread spawns fail. If a subset of threads fail
/// to spawn, the remaining live workers continue serving the queue.
pub(crate) fn spawn_pool<T: Send + 'static>(
    prefix: &str,
    count: usize,
    cap: Option<usize>,
    on_start: impl Fn() + Send + Sync + 'static,
    work: impl Fn(T) + Send + Sync + 'static,
) -> Option<Arc<WorkQueue<T>>> {
    spawn_pool_with(prefix, count, cap, on_start, work, |name, body| {
        std::thread::Builder::new().name(name).spawn(body).map(|_| ())
    })
}

fn spawn_pool_with<T: Send + 'static>(
    prefix: &str,
    count: usize,
    cap: Option<usize>,
    on_start: impl Fn() + Send + Sync + 'static,
    work: impl Fn(T) + Send + Sync + 'static,
    mut spawn: impl FnMut(String, Box<dyn FnOnce() + Send>) -> std::io::Result<()>,
) -> Option<Arc<WorkQueue<T>>> {
    let count = count.max(1);
    let queue = WorkQueue::new(cap);
    let on_start = Arc::new(on_start);
    let work = Arc::new(work);
    let warn_partial = OnceLock::new();
    let mut started = 0usize;
    for i in 0..count {
        let name = if count == 1 { prefix.to_owned() } else { format!("{prefix}-{i}") };
        let q = Arc::clone(&queue);
        let on_start = Arc::clone(&on_start);
        let work = Arc::clone(&work);
        let body: Box<dyn FnOnce() + Send> = Box::new(move || {
            on_start();
            while let Some(item) = q.pop() {
                work(item);
            }
        });
        match spawn(name, body) {
            Ok(()) => started += 1,
            Err(e) if started > 0 => {
                warn_partial.get_or_init(|| {
                    tracing::warn!("{prefix}: worker {i} failed to spawn, continuing with {started}: {e}");
                });
            }
            Err(e) => {
                tracing::warn!("{prefix}: no worker thread spawned, caller handles work: {e}");
                return None;
            }
        }
    }
    Some(queue)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn pool_workers_scales_conservatively_across_cpu_counts() {
        for (cpus, cap, want) in [
            (1, 4, 1),
            (4, 4, 1),
            (7, 4, 1),
            (8, 4, 2),
            (11, 4, 2),
            (12, 4, 2),
            (15, 4, 2),
            (16, 4, 2),
            (17, 4, 3),
            (18, 4, 3),
            (23, 4, 3),
            (24, 4, 4),
            (32, 4, 4),
            (32, 3, 3),
            (16, 3, 2),
            (8, 3, 2),
            (0, 3, 1),
            (16, 0, 1),
        ] {
            assert_eq!(pool_workers(cpus, cap), want, "cpus={cpus} cap={cap}");
        }
    }

    #[test]
    fn bounded_queue_rejects_past_cap_and_accepts_after_pop() {
        let q = WorkQueue::new(Some(2));
        assert!(q.push(10));
        assert!(q.push(20));
        assert!(!q.push(30));
        assert_eq!(q.pop(), Some(10));
        assert!(q.push(30));
        assert!(!q.push(40));
        q.close();
        assert!(!q.push(50));
        assert_eq!(q.pop(), Some(20));
        assert_eq!(q.pop(), Some(30));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn unbounded_pool_processes_all_items_exactly_once_across_workers() {
        let total = 400usize;
        let seen = Arc::new((0..total).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let starts = Arc::new(AtomicUsize::new(0));
        let seen_w = Arc::clone(&seen);
        let starts_w = Arc::clone(&starts);
        let mut handles = Vec::new();
        let q = spawn_pool_with(
            "test-workers",
            4,
            None,
            move || {
                starts_w.fetch_add(1, Ordering::Relaxed);
            },
            move |idx: usize| {
                seen_w[idx].fetch_add(1, Ordering::Relaxed);
            },
            |name, body| {
                let h = std::thread::Builder::new().name(name).spawn(body)?;
                handles.push(h);
                Ok(())
            },
        )
        .expect("pool starts");

        for i in 0..total {
            assert!(q.push(i));
        }
        q.close();
        for h in handles {
            h.join().expect("worker joined");
        }
        assert_eq!(starts.load(Ordering::Relaxed), 4);
        for (i, count) in seen.iter().enumerate() {
            assert_eq!(count.load(Ordering::Relaxed), 1, "item {i}");
        }
    }

    #[test]
    fn spawn_pool_handles_partial_and_total_spawn_failures() {
        let mut names = Vec::new();
        let mut handles = Vec::new();
        let q = spawn_pool_with(
            "partial",
            3,
            Some(8),
            || {},
            |_: usize| {},
            |name, body| {
                names.push(name);
                if names.len() == 2 {
                    return Err(std::io::Error::other("simulated limit"));
                }
                let h = std::thread::spawn(body);
                handles.push(h);
                Ok(())
            },
        )
        .expect("first worker succeeded so pool stays active");
        assert_eq!(names, ["partial-0", "partial-1", "partial-2"]);
        q.close();
        for h in handles {
            h.join().expect("worker joined");
        }

        let none = spawn_pool_with(
            "empty",
            3,
            None,
            || {},
            |_: usize| {},
            |_, _| Err(std::io::Error::other("all failed")),
        );
        assert!(none.is_none());
    }
}
