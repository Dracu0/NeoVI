//! XTaskQueue and XAsync: the runtime's callback queues and async-call
//! blocks, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! As documented for the public API: a queue has a work port and a
//! completion port, each dispatched manually (the title calls dispatch),
//! on a thread pool, serialised on one thread, or immediately on the
//! submitting thread. A null queue handle means the process queue. An
//! async block's system area holds its status and result size, so both
//! stay readable after our state for the call is gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::{RefCell, UnsafeCell};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// The task-queue provider; it is also the interface id titles ask for.
pub const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const WORK: u32 = 0;
const COMPLETION: u32 = 1;
const INFINITE: u32 = u32::MAX;

type Callback = extern "system" fn(*mut c_void, bool);
type MonitorCallback = extern "system" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "system" fn(*mut c_void);
type CompletionRoutine = extern "system" fn(*mut AsyncBlock);
type Provider = extern "system" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

/// A queued callback or provider work tied to the call that scheduled it.
enum TaskCallback {
    Queue(Callback),
    Completion(CompletionRoutine), // Captured before status publication (larp #5490).
    // Adapted from s3lverd's larp #4913. Dropping a rejected or discarded task releases its call.
    AsyncWork(Arc<Call>),
    Background(Background),
}

/// A callback and its context (addresses, so tasks can cross threads).
struct Task {
    context: usize,
    callback: TaskCallback,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: TaskCallback::Queue(callback),
        }
    }

    fn completion(block: *mut AsyncBlock, routine: CompletionRoutine) -> Task {
        Task {
            context: block as usize,
            callback: TaskCallback::Completion(routine),
        }
    }
}

/// A termination callback and its context.
struct TermCallback {
    context: usize,
    callback: usize,
}

impl TermCallback {
    fn new(context: *mut c_void, callback: TerminatedCallback) -> Self {
        Self {
            context: context as usize,
            callback: callback as usize,
        }
    }

    fn run(self, accounting: &QueueAccounting) {
        // SAFETY: built from a `TerminatedCallback` in `new`.
        let callback: TerminatedCallback = unsafe { std::mem::transmute(self.callback) };
        in_callback(accounting, std::ptr::null(), || {
            callback(self.context as *mut c_void)
        });
    }
}

/// Per-queue termination and outstanding-work state owned independently of
/// [`Queue`] and [`Port`] so queued [`ScheduledTask`]s never form a strong
/// reference cycle back to their `Queue`.
struct QueueAccounting {
    terminated: AtomicBool,
    term: Mutex<TermState>,
    term_cv: Condvar,
}

impl QueueAccounting {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            terminated: AtomicBool::new(false),
            term: Mutex::default(),
            term_cv: Condvar::new(),
        })
    }

    fn is_terminated(&self) -> bool {
        self.terminated.load(Ordering::Acquire)
    }

    fn try_acquire_work(self: &Arc<Self>) -> Option<WorkGuard> {
        let mut term = lock(&self.term);
        if term.terminated {
            return None;
        }
        term.outstanding += 1;
        Some(WorkGuard(Some(Arc::clone(self))))
    }

    fn take_ready_termination_callbacks(
        self: &Arc<Self>,
        term: &mut TermState,
    ) -> Option<Background> {
        if !term.terminated || term.outstanding != 0 || term.pending_callbacks.is_empty() {
            return None;
        }
        let callbacks = std::mem::take(&mut term.pending_callbacks);
        term.running_callbacks += 1;
        let guard = RunningCallbackGuard(Arc::clone(self));
        Some(Box::new(move || {
            for callback in callbacks {
                callback.run(&guard.0);
            }
        }))
    }

    fn dispatch_pending_termination_callbacks(self: &Arc<Self>) {
        let dispatch = {
            let mut term = lock(&self.term);
            self.take_ready_termination_callbacks(&mut term)
        };
        if let Some(dispatch) = dispatch {
            background_or_inline(dispatch);
        }
    }
}

/// Tracks one outstanding piece of work belonging to a [`Queue`].
///
/// Created atomically while checking `!terminated`, and dropped only after
/// the callback has returned (or been rejected before `submit` succeeded).
struct WorkGuard(Option<Arc<QueueAccounting>>);

impl WorkGuard {
    fn accounting(&self) -> &Arc<QueueAccounting> {
        self.0.as_ref().expect("live work guard")
    }

    // A disk worker must be able to release the reservation without running
    // title code, even when it makes termination callbacks runnable.
    fn release(&mut self) -> Option<Background> {
        let accounting = self.0.take()?;
        let mut term = lock(&accounting.term);
        term.outstanding -= 1;
        if term.outstanding == 0 {
            accounting.term_cv.notify_all();
            accounting.take_ready_termination_callbacks(&mut term)
        } else {
            None
        }
    }
}

impl Drop for WorkGuard {
    fn drop(&mut self) {
        if let Some(dispatch) = self.release() {
            background_or_inline(dispatch);
        }
    }
}

/// Tracks one executing termination callback so `XTaskQueueTerminate(wait=true)`
/// returns only after termination callbacks have finished.
struct RunningCallbackGuard(Arc<QueueAccounting>);

impl Drop for RunningCallbackGuard {
    fn drop(&mut self) {
        let mut term = lock(&self.0.term);
        term.running_callbacks -= 1;
        if term.running_callbacks == 0 {
            self.0.term_cv.notify_all();
        }
    }
}

/// A task bound to the [`Queue`] it was submitted through via its independent
/// [`QueueAccounting`] token.
struct ScheduledTask {
    task: Task,
    work: WorkGuard,
}

impl ScheduledTask {
    fn belongs_to(&self, accounting: &Arc<QueueAccounting>) -> bool {
        Arc::ptr_eq(self.work.accounting(), accounting)
    }

    fn is_canceled(&self) -> bool {
        self.work.accounting().is_terminated()
    }

    fn run(self, canceled: bool) {
        let Self { task, work } = self;
        let accounting = Arc::as_ptr(work.accounting());
        in_callback(accounting, std::ptr::null(), || match task.callback {
            TaskCallback::Queue(callback) => callback(task.context as *mut c_void, canceled),
            TaskCallback::Completion(routine) => routine(task.context as *mut AsyncBlock),
            TaskCallback::Background(run) => run(),
            TaskCallback::AsyncWork(call) => call.run_work(canceled, work),
        });
    }
}

fn drain_queue_tasks(
    deque: &mut VecDeque<ScheduledTask>,
    accounting: &Arc<QueueAccounting>,
) -> Vec<ScheduledTask> {
    let mut removed = Vec::new();
    let len = deque.len();
    for _ in 0..len {
        if let Some(task) = deque.pop_front() {
            if task.belongs_to(accounting) {
                removed.push(task);
            } else {
                deque.push_back(task);
            }
        }
    }
    removed
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<ScheduledTask>>,
    ready: Condvar,
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized {
            // The worker ends once it holds the last reference (every queue
            // using the port is closed) and nothing is left to run.
            let worker = port.clone();
            std::thread::spawn(move || {
                larp_tracy::thread_name("xasync: serialized port");
                super::placement::title_thread();
                loop {
                    match worker.take(1000, || false) {
                        Some(task) => {
                            let canceled = task.is_canceled();
                            task.run(canceled);
                        }
                        None if Arc::strong_count(&worker) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    fn submit(&self, task: ScheduledTask) -> Result<(), ScheduledTask> {
        match self.mode {
            Mode::Immediate => {
                if task.is_canceled() {
                    return Err(task);
                }
                task.run(false);
                Ok(())
            }
            Mode::ThreadPool => POOL.submit(task),
            Mode::Manual | Mode::Serialized => {
                let mut tasks = lock(&self.tasks);
                if task.is_canceled() {
                    return Err(task);
                }
                tasks.push_back(task);
                drop(tasks);
                self.ready.notify_one();
                Ok(())
            }
        }
    }

    fn drain_for(&self, accounting: &Arc<QueueAccounting>) -> Vec<ScheduledTask> {
        let mut tasks = lock(&self.tasks);
        let removed = drain_queue_tasks(&mut tasks, accounting);
        drop(tasks);
        // Dispatches waiting on this queue end: nothing more will come.
        // (Those of other queues on the port see theirs is open and wait
        // on.) After the lock above, so none misses both flag and wake.
        self.ready.notify_all();
        removed
    }

    /// The next queued task, waiting up to `timeout_ms`, or until `ended`
    /// (checked whenever the port is woken) says no task will come.
    fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<ScheduledTask> {
        let waiting = |t: &mut VecDeque<ScheduledTask>| t.is_empty() && !ended();
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, waiting)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, waiting)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        if ended() {
            return None;
        }
        tasks.pop_front()
    }
}

const POOL_CORE_MIN: usize = 2;
const POOL_MAX_HARD_CAP: usize = 32;
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const POOL_OVERFLOW_WAIT: Duration = Duration::from_millis(50);
const POOL_OVERFLOW_EXTRA: usize = 16;
const HOST_POOL_CORE_MIN: usize = 2;
const HOST_POOL_MAX_WORKERS: usize = 8;

fn pool_max_workers() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
        cpus.saturating_mul(2).clamp(POOL_CORE_MIN, POOL_MAX_HARD_CAP)
    })
}

struct PoolState {
    queue: VecDeque<(Instant, ScheduledTask)>,
    /// Workers currently blocked in `ready.wait` / `wait_timeout`.
    idle: usize,
    /// Pending `notify_one()` signals (`<= idle`) not yet consumed by a worker.
    notified: usize,
    /// Newly spawned workers that have not yet entered the worker loop.
    spawning: usize,
    /// Total live workers (including `spawning`).
    workers: usize,
    /// Whether a saturation-escape watchdog is already running for this pool.
    watchdog_active: bool,
}

impl PoolState {
    const fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            idle: 0,
            notified: 0,
            spawning: 0,
            workers: 0,
            watchdog_active: false,
        }
    }
}

/// The thread pool behind thread-pool ports (and a separate [`HOST_POOL`] for
/// timer/host delivery so blocked title callbacks cannot starve host work):
/// idle workers are reused, a new one starts when queued work exceeds
/// idle+spawning up to `max_workers`, excess workers above `core_min` exit
/// after `idle_timeout`, and a saturation-escape overflow ceiling spawns
/// temporary workers if queued work waits past `POOL_OVERFLOW_WAIT` with no
/// idle or spawning workers.
struct Pool {
    state: Mutex<PoolState>,
    ready: Condvar,
}

static POOL: Pool = Pool {
    state: Mutex::new(PoolState::new()),
    ready: Condvar::new(),
};

static HOST_POOL: Pool = Pool {
    state: Mutex::new(PoolState::new()),
    ready: Condvar::new(),
};

impl Pool {
    fn submit(&'static self, task: ScheduledTask) -> Result<(), ScheduledTask> {
        self.submit_named(task, pool_max_workers(), POOL_CORE_MIN, POOL_IDLE_TIMEOUT, "xasync: worker", true)
    }

    fn submit_host(&'static self, task: ScheduledTask) -> Result<(), ScheduledTask> {
        self.submit_named(task, HOST_POOL_MAX_WORKERS, HOST_POOL_CORE_MIN, POOL_IDLE_TIMEOUT, "xasync: host", false)
    }

    fn submit_named(
        &'static self,
        task: ScheduledTask,
        max_workers: usize,
        core_min: usize,
        idle_timeout: Duration,
        name: &'static str,
        title_thread: bool,
    ) -> Result<(), ScheduledTask> {
        let spawn_worker = move || {
            std::thread::Builder::new()
                .spawn(move || {
                    larp_tracy::thread_name(name);
                    if title_thread {
                        super::placement::title_thread();
                    }
                    self.work(core_min, idle_timeout);
                })
                .map(drop)
        };
        let (result, need_watchdog) = self.submit_with_cap_inner(
            task,
            max_workers,
            POOL_OVERFLOW_EXTRA,
            POOL_OVERFLOW_WAIT,
            true,
            spawn_worker,
        );
        if need_watchdog {
            let spawned = std::thread::Builder::new()
                .name("xasync: pool-watchdog".into())
                .spawn(move || {
                    self.run_watchdog(
                        max_workers.saturating_add(POOL_OVERFLOW_EXTRA),
                        POOL_OVERFLOW_WAIT,
                        spawn_worker,
                    );
                });
            if spawned.is_err() {
                lock(&self.state).watchdog_active = false;
            }
        }
        result
    }

    fn run_watchdog(
        &self,
        overflow_cap: usize,
        overflow_wait: Duration,
        spawn: impl Fn() -> std::io::Result<()>,
    ) {
        loop {
            std::thread::sleep(overflow_wait);
            let mut state = lock(&self.state);
            if state.queue.is_empty() || state.idle > 0 || state.workers >= overflow_cap {
                state.watchdog_active = false;
                return;
            }
            if state.spawning > 0 {
                continue;
            }
            let Some((enqueued_at, _)) = state.queue.front() else {
                state.watchdog_active = false;
                return;
            };
            if enqueued_at.elapsed() >= overflow_wait {
                if spawn().is_ok() {
                    state.workers += 1;
                    state.spawning += 1;
                } else {
                    state.watchdog_active = false;
                    return;
                }
            }
        }
    }

    #[cfg(test)]
    fn submit_with_cap(
        &self,
        task: ScheduledTask,
        max_workers: usize,
        spawn: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<(), ScheduledTask> {
        self.submit_with_cap_inner(task, max_workers, 0, POOL_OVERFLOW_WAIT, false, spawn)
            .0
    }

    fn submit_with_cap_inner(
        &self,
        task: ScheduledTask,
        max_workers: usize,
        overflow_extra: usize,
        overflow_wait: Duration,
        allow_watchdog: bool,
        spawn: impl FnOnce() -> std::io::Result<()>,
    ) -> (Result<(), ScheduledTask>, bool) {
        let mut state = lock(&self.state);
        if task.is_canceled() {
            return (Err(task), false);
        }
        let next_pending = state.queue.len() + 1;
        let available = state.idle + state.spawning;
        let overflow_cap = max_workers.saturating_add(overflow_extra);
        let starved_now = state.idle == 0
            && state.spawning == 0
            && state.workers < overflow_cap
            && state
                .queue
                .front()
                .is_some_and(|(at, _)| at.elapsed() >= overflow_wait);
        let mut need_watchdog = false;
        if next_pending > available && (state.workers < max_workers || starved_now) {
            // Refuse before enqueueing on launch failure. A completion can
            // still use complete_call's inline fallback.
            if spawn().is_err() {
                return (Err(task), false);
            }
            state.workers += 1;
            state.spawning += 1;
        } else if next_pending > state.spawning + state.notified && state.idle > state.notified {
            state.notified += 1;
            self.ready.notify_one();
        } else if allow_watchdog
            && next_pending > available
            && state.idle == 0
            && state.spawning == 0
            && state.workers < overflow_cap
            && !state.watchdog_active
        {
            state.watchdog_active = true;
            need_watchdog = true;
        }
        state.queue.push_back((Instant::now(), task));
        (Ok(()), need_watchdog)
    }

    fn drain_for(&self, accounting: &Arc<QueueAccounting>) -> Vec<ScheduledTask> {
        let mut state = lock(&self.state);
        let mut removed = Vec::new();
        let len = state.queue.len();
        for _ in 0..len {
            if let Some((at, task)) = state.queue.pop_front() {
                if task.belongs_to(accounting) {
                    removed.push(task);
                } else {
                    state.queue.push_back((at, task));
                }
            }
        }
        removed
    }

    fn work(&self, core_min: usize, idle_timeout: Duration) {
        struct WorkerExit<'a> {
            pool: &'a Pool,
            active: bool,
            spawning: bool,
        }
        impl Drop for WorkerExit<'_> {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                let mut state = lock(&self.pool.state);
                if self.spawning {
                    state.spawning = state.spawning.saturating_sub(1);
                }
                state.workers = state.workers.saturating_sub(1);
            }
        }

        let mut exit = WorkerExit {
            pool: self,
            active: true,
            spawning: true,
        };
        let mut state = lock(&self.state);
        state.spawning = state.spawning.saturating_sub(1);
        exit.spawning = false;
        loop {
            if let Some((_, task)) = state.queue.pop_front() {
                if state.queue.len() > state.spawning + state.notified
                    && state.idle > state.notified
                {
                    state.notified += 1;
                    self.ready.notify_one();
                }
                drop(state);
                let canceled = task.is_canceled();
                task.run(canceled);
                state = lock(&self.state);
                continue;
            }
            if state.queue.capacity() > 256 {
                state.queue.shrink_to_fit();
            }
            if state.workers > core_min {
                state.idle += 1;
                let (mut guard, result) = self
                    .ready
                    .wait_timeout(state, idle_timeout)
                    .unwrap_or_else(|e| e.into_inner());
                guard.idle -= 1;
                guard.notified = if result.timed_out() {
                    guard.notified.min(guard.idle)
                } else {
                    guard.notified.saturating_sub(1).min(guard.idle)
                };
                state = guard;
                if result.timed_out() && state.queue.is_empty() && state.workers > core_min {
                    state.workers -= 1;
                    exit.active = false;
                    return;
                }
            } else {
                state.idle += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.idle -= 1;
                state.notified = state.notified.saturating_sub(1).min(state.idle);
            }
        }
    }
}

struct Delayed {
    deadline: Instant,
    seq: u64,
    queue: Arc<Queue>,
    port: u32,
    scheduled: ScheduledTask,
}

impl PartialEq for Delayed {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline && self.seq == other.seq
    }
}

impl Eq for Delayed {}

impl PartialOrd for Delayed {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Delayed {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.deadline
            .cmp(&other.deadline)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

struct TimerState {
    heap: BinaryHeap<Reverse<Delayed>>,
    next_seq: u64,
    started: bool,
}

/// Single shared timer wheel/heap replacing per-delayed-callback detached OS
/// threads. Entries requiring callbacks are handed to the host pool so a
/// blocking callback cannot stall other timers.
struct Timer {
    state: Mutex<TimerState>,
    ready: Condvar,
}

static TIMER: LazyLock<Timer> = LazyLock::new(|| Timer {
    state: Mutex::new(TimerState {
        heap: BinaryHeap::new(),
        next_seq: 0,
        started: false,
    }),
    ready: Condvar::new(),
});

impl Timer {
    fn schedule(
        &'static self,
        deadline: Instant,
        queue: Arc<Queue>,
        port: u32,
        scheduled: ScheduledTask,
    ) -> Result<(), ScheduledTask> {
        let mut state = lock(&self.state);
        if queue.is_terminated() {
            return Err(scheduled);
        }
        if !state.started {
            let spawned = std::thread::Builder::new()
                .name("xasync: timer".into())
                .spawn(move || self.run());
            if spawned.is_err() {
                return Err(scheduled);
            }
            state.started = true;
        }
        let earlier = state
            .heap
            .peek()
            .is_none_or(|Reverse(head)| deadline < head.deadline);
        let seq = state.next_seq;
        state.next_seq = state.next_seq.wrapping_add(1);
        state.heap.push(Reverse(Delayed {
            deadline,
            seq,
            queue,
            port,
            scheduled,
        }));
        drop(state);
        if earlier {
            self.ready.notify_one();
        }
        Ok(())
    }

    fn drain_for(&self, accounting: &Arc<QueueAccounting>) -> Vec<ScheduledTask> {
        let mut state = lock(&self.state);
        if state.heap.is_empty()
            || !state
                .heap
                .iter()
                .any(|entry| entry.0.scheduled.belongs_to(accounting))
        {
            return Vec::new();
        }
        let mut items = std::mem::take(&mut state.heap).into_vec();
        let mut removed = Vec::new();
        let mut i = 0;
        while i < items.len() {
            if items[i].0.scheduled.belongs_to(accounting) {
                removed.push(items.swap_remove(i).0.scheduled);
            } else {
                i += 1;
            }
        }
        state.heap = BinaryHeap::from(items);
        if state.heap.is_empty() && state.heap.capacity() > 64 {
            state.heap.shrink_to_fit();
        }
        removed
    }

    fn run(&self) {
        larp_tracy::thread_name("xasync: timer");
        loop {
            let due = {
                let mut state = lock(&self.state);
                loop {
                    let Some(Reverse(head)) = state.heap.peek() else {
                        if state.heap.capacity() > 64 {
                            state.heap.shrink_to_fit();
                        }
                        state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                        continue;
                    };
                    let now = Instant::now();
                    if head.deadline <= now {
                        break state.heap.pop().map(|Reverse(entry)| entry);
                    }
                    let remaining = head.deadline - now;
                    state = self
                        .ready
                        .wait_timeout(state, remaining)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
            };
            let Some(entry) = due else { continue };
            // Enqueue directly when there are no monitor callbacks and the port
            // is not Immediate; otherwise route through `HOST_POOL` so title
            // callbacks never stall the single timer thread or contend with `POOL`.
            let Err(scheduled) = entry.queue.try_deliver_nonblocking(entry.port, entry.scheduled) else {
                continue;
            };
            let queue = entry.queue;
            let port = entry.port;
            let mut delivery: Background = Box::new(move || {
                super::placement::title_thread();
                if queue.is_terminated() {
                    scheduled.run(true);
                } else if let Err(scheduled) = queue.deliver(port, scheduled) {
                    scheduled.run(true);
                }
            });
            // A failed worker launch returns ownership. Never use the inline
            // fallback here, even under resource pressure.
            while let Err(rejected) = background(delivery) {
                delivery = rejected;
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

#[derive(Default)]
struct TermState {
    terminated: bool,
    outstanding: usize,
    pending_callbacks: Vec<TermCallback>,
    running_callbacks: usize,
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<(u64, usize, usize)>>,
    accounting: Arc<QueueAccounting>,
}

// A nested callback can reenter any of its ancestors. Match the queue's
// accounting token (ports can be shared) and the call's private generation.
struct CallbackFrame {
    queue: *const QueueAccounting,
    call: *const Call,
}

thread_local! {
    static CALLBACK_STACK: RefCell<Vec<CallbackFrame>> = const { RefCell::new(Vec::new()) };
}

fn in_callback<T>(queue: *const QueueAccounting, call: *const Call, run: impl FnOnce() -> T) -> T {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            CALLBACK_STACK.with_borrow_mut(|stack| stack.pop());
        }
    }
    CALLBACK_STACK.with_borrow_mut(|stack| stack.push(CallbackFrame { queue, call }));
    let _pop = Pop;
    run()
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            accounting: QueueAccounting::new(),
        })
    }

    fn is_terminated(&self) -> bool {
        self.accounting.is_terminated()
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        let Some(work) = self.accounting.try_acquire_work() else {
            return E_ABORT;
        };
        let scheduled = ScheduledTask { task, work };
        if delay_ms == 0 {
            if let Err(scheduled) = self.deliver(port, scheduled) {
                drop(scheduled);
                return E_ABORT;
            }
        } else {
            let queue = self.clone();
            let deadline = Instant::now() + Duration::from_millis(delay_ms.into());
            if let Err(scheduled) = TIMER.schedule(deadline, queue, port, scheduled) {
                if self.is_terminated() {
                    scheduled.run(true);
                } else {
                    drop(scheduled);
                    return E_FAIL;
                }
            }
        }
        S_OK
    }

    /// Delivers `task` directly when no title code can execute on this thread
    /// (non-`Immediate` port, live queue, and no registered monitors). Returns
    /// `Err(task)` when delivery or cancellation must run on `HOST_POOL`.
    fn try_deliver_nonblocking(
        self: &Arc<Self>,
        port: u32,
        task: ScheduledTask,
    ) -> Result<(), ScheduledTask> {
        if self.is_terminated() || self.ports[port as usize].mode == Mode::Immediate {
            return Err(task);
        }
        let Some(_monitor_work) = self.accounting.try_acquire_work() else {
            return Err(task);
        };
        let monitors = lock(&self.monitors);
        if !monitors.is_empty() {
            drop(monitors);
            return Err(task);
        }
        self.ports[port as usize].submit(task)
    }

    /// Delivers `task` unless the queue was terminated; returns `Err(task)` if terminated.
    fn deliver(self: &Arc<Self>, port: u32, task: ScheduledTask) -> Result<(), ScheduledTask> {
        // Adapted from pLexiiCoGrapher's VODKA #1391. Immediate dispatch or
        // a fast worker can release the task's reservation inside submit.
        // Keep termination from overtaking even the monitor snapshot.
        let Some(_monitor_work) = self.accounting.try_acquire_work() else {
            return Err(task);
        };
        self.ports[port as usize].submit(task)?;
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        if monitors.is_empty() {
            return Ok(());
        }
        in_callback(Arc::as_ptr(&self.accounting), std::ptr::null(), || {
            for (_, context, callback) in monitors {
                // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
                let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
                callback(context as *mut c_void, Arc::as_ptr(self), port);
            }
        });
        Ok(())
    }

    fn drain_pending_tasks(&self) -> Vec<ScheduledTask> {
        let mut pending = Vec::new();
        let mut uses_pool = false;
        for port in &self.ports {
            if port.mode == Mode::ThreadPool {
                uses_pool = true;
            }
            pending.extend(port.drain_for(&self.accounting));
        }
        if uses_pool {
            pending.extend(POOL.drain_for(&self.accounting));
        }
        pending.extend(TIMER.drain_for(&self.accounting));
        pending
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) type Background = Box<dyn FnOnce() + Send>;

/// Host work bypasses the title's ports. Return the task intact on refusal
/// so the caller can choose a safe point for reentrant inline delivery.
pub(super) fn background(work: Background) -> Result<(), Background> {
    static HOST: LazyLock<Arc<QueueAccounting>> = LazyLock::new(QueueAccounting::new);
    let task = Task {
        context: 0,
        callback: TaskCallback::Background(work),
    };
    let work = HOST.try_acquire_work().expect("host pool never terminates");
    HOST_POOL
        .submit_host(ScheduledTask { task, work })
        .map_err(|rejected| match rejected.task.callback {
            TaskCallback::Background(work) => work,
            _ => unreachable!("submitted host work"),
        })
}

fn background_or_inline(work: Background) {
    if let Err(work) = background(work) {
        work();
    }
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// A new reference to the queue behind `handle` (null: the process queue).
fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    // SAFETY: a handle we returned, which the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

pub fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(work), Port::new(completion)]);
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

/// A port handle points at the port, which its queue keeps alive.
pub fn XTaskQueueGetPort(handle: *const Queue, port: u32, out: *mut *const c_void) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::as_ptr(&queue.ports[port as usize]).cast()) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let port = |p: *const c_void| {
        // SAFETY: a port handle from `XTaskQueueGetPort`, whose queue is open.
        unsafe {
            Arc::increment_strong_count(p.cast::<Port>());
            Arc::from_raw(p.cast::<Port>())
        }
    };
    let queue = Queue::new([port(work), port(completion)]);
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    match queue(handle) {
        Some(queue) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(Arc::into_raw(queue)) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

pub fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: a handle we returned; this drops its reference.
        unsafe { Arc::decrement_strong_count(handle) };
    }
}

/// Runs one queued callback of a manual port; false if none came in time,
/// or none can come: the queue was terminated (which ends a wait under way,
/// as a dispatcher thread's loop expects).
pub fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let Some(queue) = queue(handle) else {
        return false;
    };
    let Some(port) = queue.ports.get(port as usize) else {
        return false;
    };
    if port.mode != Mode::Manual || queue.is_terminated() {
        return false;
    }
    match port.take(timeout_ms, || queue.is_terminated()) {
        Some(task) => {
            let canceled = task.is_canceled();
            task.run(canceled);
            true
        }
        None => false,
    }
}

pub fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (queue(handle), callback) {
        (Some(queue), Some(callback)) => queue.submit(port, delay_ms, Task::new(context, callback)),
        _ => E_INVALIDARG,
    }
}

/// Cancels what is still queued for this queue (callbacks see `canceled`),
/// refuses new work, and invokes `callback` after all outstanding work for
/// this queue has finished.
///
/// With `wait == true`, blocks until all outstanding work is canceled or
/// completed and `callback` (plus any previously registered termination
/// callbacks) has returned. With `wait == false`, cancellation and termination
/// run asynchronously unless the pool refuses the work, then inline.
/// A callback cannot synchronously wait for its own return. Reject that call
/// without starting termination so it can retry with `wait == false`.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    let accounting = Arc::clone(&queue.accounting);
    if wait
        && CALLBACK_STACK.with_borrow(|stack| {
            stack
                .iter()
                .any(|frame| frame.queue == Arc::as_ptr(&accounting))
        })
    {
        return E_ILLEGAL_METHOD_CALL;
    }
    let mut term_cb = callback.map(|cb| TermCallback::new(context, cb));
    {
        let mut term = lock(&accounting.term);
        term.terminated = true;
        accounting.terminated.store(true, Ordering::Release);
        if !wait
            && let Some(cb) = term_cb.take()
        {
            term.pending_callbacks.push(cb);
        }
        accounting.term_cv.notify_all();
    }
    let pending = queue.drain_pending_tasks();
    if !wait {
        if !pending.is_empty() {
            background_or_inline(Box::new(move || {
                for task in pending {
                    task.run(true);
                }
            }));
        }
        accounting.dispatch_pending_termination_callbacks();
        return S_OK;
    }

    for task in pending {
        task.run(true);
    }
    accounting.dispatch_pending_termination_callbacks();
    let sync_cb = {
        let term = lock(&accounting.term);
        let mut term = accounting
            .term_cv
            .wait_while(term, |t| {
                t.outstanding > 0 || t.running_callbacks > 0 || !t.pending_callbacks.is_empty()
            })
            .unwrap_or_else(|e| e.into_inner());
        term_cb.map(|cb| {
            term.running_callbacks += 1;
            (cb, RunningCallbackGuard(Arc::clone(&accounting)))
        })
    };
    if let Some((cb, guard)) = sync_cb {
        cb.run(&accounting);
        drop(guard);
    }
    S_OK
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

pub fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    lock(&queue.monitors).push((id, context as usize, callback as usize));
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        lock(&queue.monitors).retain(|m| m.0 != token);
    }
}

/// A new handle to the process queue, if there is one.
pub fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let found = process_queue();
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(found.clone().map_or(std::ptr::null(), Arc::into_raw)) };
    }
    found.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let new = if handle.is_null() {
        None
    } else {
        queue(handle)
    };
    *lock(&PROCESS_QUEUE) = Some(new);
}

/// An async block: what the title fills in, then the system area.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// Ours: [unused, status, result size, unused].
    pub internal: [usize; 4],
}

#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

// Provider overlap reported by pLexiiCoGrapher in VODKA #1391. As in
// libHttpClient's AsyncLib, the provider (including XAsyncRun) gets a stable
// copy. Only the completion routine receives the caller's recyclable block.
struct ProviderBlock(UnsafeCell<AsyncBlock>);

// SAFETY: Arc<Call> pins the block. Its header is immutable after registration,
// the queue is retained through cleanup and the context is opaque to us.
unsafe impl Send for ProviderBlock {}
// SAFETY: concurrent status/size accesses use only the atomic words below.
unsafe impl Sync for ProviderBlock {}

#[derive(Default)]
struct CallState {
    active: usize,
    canceling: bool,
    claimed: Option<(HRESULT, usize)>,
    deferred: bool,
    result: Option<HRESULT>,
    // No unread payload remains. The last provider owns private cleanup.
    consumed: bool,
    // Abandoned completed call being retired via OP_CLEANUP for a zeroed reuse.
    retiring: bool,
    // Take this at cleanup, breaking Queue -> queued work -> Call -> Queue
    // even if a canceled task is never dispatched on a manual port.
    queue: Option<Arc<Queue>>,
    // Host work or a scheduled task handing off to deferred completion.
    work: Option<WorkGuard>,
}

/// One call in flight, until its result is taken or it fails.
struct Call {
    caller: usize,
    block: ProviderBlock,
    routine: Option<CompletionRoutine>,
    provider: Provider,
    context: usize,
    identity: usize,
    state: Mutex<CallState>,
    finished: Condvar,
}

impl Call {
    fn in_provider(&self) -> bool {
        CALLBACK_STACK.with_borrow(|stack| stack.iter().any(|frame| std::ptr::eq(frame.call, self)))
    }

    fn provider(&self, op: u32, size: usize, buffer: *mut c_void) -> HRESULT {
        let data = ProviderData {
            block: self.block.0.get(),
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        let accounting = lock(&self.state)
            .queue
            .as_ref()
            .map_or(std::ptr::null(), |q| Arc::as_ptr(&q.accounting));
        in_callback(accounting, self, || (self.provider)(op, &data))
    }

    fn run_work(&self, canceled: bool, work: WorkGuard) {
        // A queued task owns this generation, even if the caller reused its
        // address. Close admission and count entry under the same lock.
        let admitted = {
            let mut state = lock(&self.state);
            let admitted = state.claimed.is_none() && !state.canceling;
            if admitted {
                state.active += 1;
            }
            admitted
        };
        if admitted {
            let hr = if canceled {
                E_ABORT
            } else {
                self.provider(OP_DO_WORK, 0, std::ptr::null_mut())
            };
            complete_call(self, hr, 0);
        }
        // A drain can finish while Begin or Cancel is still inside title
        // code. Hand one reservation to the winning completion before the
        // last exit can publish. Never reserve again on a terminated queue.
        {
            let mut state = lock(&self.state);
            if (state.claimed.is_some() || state.canceling)
                && (state.result.is_none() || (state.consumed && state.queue.is_some()))
                && state.work.is_none()
            {
                state.work = Some(work);
            }
        }
        if admitted {
            self.exit_provider();
        }
    }

    fn exit_provider(&self) {
        let mut state = lock(&self.state);
        state.active -= 1;
        if state.active != 0 {
            return;
        }
        // Both GetResult and reentrant zero-size publication detach the
        // caller before their provider can exit.
        if state.consumed {
            drop(state);
            drop(self.cleanup());
            // A manual port may have drained scheduled work after an
            // immediate completion. Its reservation spans private cleanup.
            // Drop it unlocked: this can dispatch termination callbacks.
            let work = lock(&self.state).work.take();
            drop(work);
        } else if state.deferred {
            let (hr, size) = state.claimed.expect("deferred completion has a result");
            drop(state);
            self.publish(hr, size, true).deliver();
        }
    }

    fn cleanup(&self) -> Option<Arc<Queue>> {
        self.provider(OP_CLEANUP, 0, std::ptr::null_mut());
        remove_call(&mut lock(&CALLS), self.block.0.get() as usize);
        lock(&self.state).queue.take()
    }
}

/// Both addresses identify the same call until consumption. The private
/// address remains registered through the last provider's cleanup.
static CALLS: LazyLock<Mutex<HashMap<usize, Arc<Call>>>> = LazyLock::new(Default::default);

fn remove_call(calls: &mut HashMap<usize, Arc<Call>>, key: usize) -> Option<Arc<Call>> {
    let removed = calls.remove(&key);
    if removed.is_some() {
        let cap = calls.capacity();
        let len = calls.len();
        if len == 0 && cap >= 256 {
            calls.shrink_to_fit();
        } else if cap >= 4096 && len.saturating_mul(4) < cap {
            calls.shrink_to(len.saturating_mul(2).max(256));
        }
    }
    removed
}

fn call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    lock(&CALLS).get(&(block as usize)).cloned()
}

/// The block's status and result-size words.
fn words(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: the title's block outlives the call; its system area is ours.
    unsafe {
        let internal = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*internal.add(1), &*internal.add(2))
    }
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    words(block).0.load(Ordering::Acquire) as u32 as i32
}

/// Whether the block's system area is all zero, as in a freshly initialized
/// `AsyncBlock`. A completed call still awaiting `XAsyncGetResult` keeps a
/// non-zero result size in `internal[2]`.
/// Adapted from GimzzyLarp `e6ab125fc1` (#6493, GPL-3.0-or-later).
fn zeroed(block: *mut AsyncBlock) -> bool {
    // SAFETY: `block` is a valid non-null `AsyncBlock`; `internal` is 4 `usize`-aligned words.
    unsafe {
        let internal = std::ptr::addr_of!((*block).internal).cast::<AtomicUsize>();
        // Acquire pairs with Release stores on the status/size words.
        (0..4).all(|i| (*internal.add(i)).load(Ordering::Acquire) == 0)
    }
}

fn retiring(calls: &HashMap<usize, Arc<Call>>, block: *mut AsyncBlock) -> bool {
    calls
        .get(&(block as usize))
        .is_some_and(|c| lock(&c.state).retiring)
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    let call = match register(block, context, identity, Registration::Provider(provider)) {
        Ok(call) => call,
        Err(hr) => return hr,
    };
    // A failed begin fails the call, so the completion routine still runs.
    let hr = call.provider(OP_BEGIN, 0, std::ptr::null_mut());
    if hr < 0 {
        complete_call(&call, hr, 0);
    }
    call.exit_provider();
    S_OK
}

enum Registration {
    Provider(Provider),
    Background(Provider),
    HostStatus,
}

fn register(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    registration: Registration,
) -> Result<Arc<Call>, HRESULT> {
    if block.is_null() {
        return Err(E_INVALIDARG);
    }
    let mut calls = lock(&CALLS);
    let left_behind = match calls.get(&(block as usize)) {
        None => None,
        // A completed call left behind with an unfetched result is kept
        // reserved in `CALLS` (`retiring = true`, lock order `CALLS` ->
        // `call.state`) until `OP_CLEANUP` returns outside `CALLS`, so
        // neither a concurrent `XAsyncBegin` nor a re-entrant completion or
        // result query can disturb the slot before the new call is filed.
        // Restrict to `Registration::Provider` so `HostStatus` never invokes
        // title code inline.
        Some(prev) if matches!(registration, Registration::Provider(_)) => {
            let mut prev_state = lock(&prev.state);
            if !(prev_state.result.is_some()
                && prev_state.active == 0
                && !prev_state.canceling
                && !prev_state.consumed
                && !prev_state.retiring
                && zeroed(block))
            {
                return Err(E_INVALIDARG);
            }
            prev_state.retiring = true;
            Some(Arc::clone(prev))
        }
        Some(_) => return Err(E_INVALIDARG),
    };
    if let Some(prev) = left_behind {
        drop(calls);
        let prev_queue = prev.cleanup();
        let prev_work = lock(&prev.state).work.take();
        drop(prev_queue);
        drop(prev_work);
        calls = lock(&CALLS);
    }
    // SAFETY: the caller supplies a live block and handle at registration.
    let (handle, user_context, routine) =
        unsafe { ((*block).queue, (*block).context, (*block).callback) };
    let mut state = CallState {
        queue: queue(handle),
        ..CallState::default()
    };
    let provider = match registration {
        Registration::Provider(provider) => {
            // Admit Begin before cancellation can observe the new call.
            state.active = 1;
            provider
        }
        Registration::Background(provider) => provider,
        Registration::HostStatus => {
            extern "system" fn noop(_: u32, _: *const ProviderData) -> HRESULT {
                S_OK
            }
            // Reserve before publishing the call to cancellation or waiters.
            // Admission can hold the save order lock: refusal must leave the
            // block untouched and must never call title code inline.
            let queue = state.queue.as_ref().ok_or(E_INVALIDARG)?;
            state.work = Some(queue.accounting.try_acquire_work().ok_or(E_ABORT)?);
            noop
        }
    };
    let call = Arc::new(Call {
        caller: block as usize,
        block: ProviderBlock(UnsafeCell::new(AsyncBlock {
            queue: state.queue.as_ref().map_or(std::ptr::null(), Arc::as_ptr),
            context: user_context,
            callback: routine,
            internal: [0, E_PENDING as u32 as usize, 0, 0],
        })),
        routine,
        provider,
        context: context as usize,
        identity: identity as usize,
        state: Mutex::new(state),
        finished: Condvar::new(),
    });
    let (status, size) = words(block);
    size.store(0, Ordering::Release);
    status.store(E_PENDING as u32 as usize, Ordering::Release);
    calls.insert(block as usize, call.clone());
    calls.insert(call.block.0.get() as usize, call.clone());
    Ok(call)
}

/// Capture the exact call at registration for a status-only host operation.
/// Cancellation can already have freed or recycled the block by dispatch.
/// Publish against this call before returning any reentrant delivery work.
/// A late finish after cancellation does nothing, even after block reuse.
pub(super) fn pending_status(
    block: *mut AsyncBlock,
    identity: *const c_void,
) -> Result<impl FnOnce(HRESULT) -> Option<Background> + Send + 'static, HRESULT> {
    let call = register(
        block,
        std::ptr::null_mut(),
        identity,
        Registration::HostStatus,
    )?;
    Ok(move |hr| -> Option<Background> {
        let mut completion = publish_call(&call, hr, 0)?;
        if completion.routine.is_none() {
            // No completion port to submit to. Only termination might need
            // a worker, so ordinary status-only saves stay allocation-free here.
            return completion.work.as_mut()?.release();
        }
        Some(Box::new(move || completion.deliver()))
    })
}

/// Queues the provider's `DoWork` on the block's work port.
pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    let Some(call) = call(block) else {
        return E_INVALIDARG;
    };
    let state = lock(&call.state);
    if state.retiring {
        return E_INVALIDARG;
    }
    if state.claimed.is_some() || state.canceling {
        return E_ABORT;
    }
    let Some(queue) = state.queue.clone() else {
        return E_INVALIDARG;
    };
    drop(state);
    let task = Task {
        context: 0,
        callback: TaskCallback::AsyncWork(call),
    };
    queue.submit(WORK, delay_ms, task)
}

/// Records the result (the first one wins), wakes waiters and queues the
/// completion routine on the block's completion port.
pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if let Some(call) = call(block) {
        complete_call(&call, result, required_size);
    }
}

fn complete_call(call: &Call, result: HRESULT, required_size: usize) {
    if let Some(completion) = publish_call(call, result, required_size) {
        completion.deliver();
    }
}

struct Completion {
    address: usize,
    queue: Option<Arc<Queue>>,
    routine: Option<CompletionRoutine>,
    work: Option<WorkGuard>,
}

impl Completion {
    fn deliver(self) {
        if let Some(routine) = self.routine {
            let block = self.address as *mut AsyncBlock;
            let task = Task::completion(block, routine);
            // Cleanup may have closed the caller's last handle. Keep our
            // reference through the inline callback on queue refusal.
            if let Some(queue) = &self.queue {
                if queue.submit(COMPLETION, 0, task) != S_OK {
                    in_callback(Arc::as_ptr(&queue.accounting), std::ptr::null(), || {
                        routine(block)
                    });
                }
            } else {
                routine(block);
            }
        }
        // A queued callback now has its own WorkGuard. If termination raced
        // submission, the inline fallback has returned before we unblock it.
        drop(self.work);
    }
}

fn publish_call(call: &Call, result: HRESULT, required_size: usize) -> Option<Completion> {
    if result == E_PENDING {
        return None;
    }
    let mut state = lock(&call.state);
    if state.claimed.is_some() {
        return None;
    }
    state.claimed = Some((result, required_size));
    let status_only = result < 0 || required_size == 0;
    if status_only && state.active != 0 {
        // An immediate work monitor or the provider itself can wait before
        // this frame unwinds. Publish the outcome like a consumable payload,
        // retaining the private generation until the last provider exits.
        if !state.canceling && call.in_provider() {
            state.consumed = true;
        } else {
            state.deferred = true;
            return None;
        }
    }
    let cleanup_now = status_only && !state.consumed;
    drop(state);
    Some(call.publish(result, required_size, cleanup_now))
}

impl Call {
    /// Only the winning completion (or its last provider exit) gets here.
    fn publish(&self, result: HRESULT, required_size: usize, cleanup_now: bool) -> Completion {
        let release_now = result < 0 || required_size == 0;
        let queue = if cleanup_now {
            self.cleanup()
        } else {
            lock(&self.state).queue.clone()
        };
        // Keep removal and publication atomic to waiters and registration.
        // Publish the caller's status last: it may immediately free the block.
        let mut calls = lock(&CALLS);
        let mut state = lock(&self.state);
        if release_now {
            remove_call(&mut calls, self.caller);
        }
        for block in [self.block.0.get(), self.caller as *mut AsyncBlock] {
            let (status, size) = words(block);
            size.store(required_size, Ordering::Release);
            status.store(result as u32 as usize, Ordering::Release);
        }
        state.result = Some(result);
        self.finished.notify_all();
        Completion {
            address: self.caller,
            queue,
            routine: self.routine,
            work: if state.consumed { None } else { state.work.take() },
        }
    }
}

pub fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let call = {
        let calls = lock(&CALLS);
        let call = calls.get(&(block as usize)).cloned();
        if call.as_ref().is_some_and(|c| lock(&c.state).retiring) {
            return E_ILLEGAL_METHOD_CALL;
        }
        if !wait {
            return status(block);
        }
        call
    };
    if let Some(call) = call {
        let state = lock(&call.state);
        // Cancellation and cleanup must finish before public status changes.
        // A provider on this stack cannot wait for its own return.
        if call.in_provider() {
            // Only the provider's private block may observe a pending claim.
            // The caller may free or reuse its block as soon as it sees a
            // terminal result, so its status words must already be final.
            return if block == call.block.0.get() {
                state.claimed.map_or(E_ILLEGAL_METHOD_CALL, |(hr, _)| hr)
            } else {
                state.result.unwrap_or(E_ILLEGAL_METHOD_CALL)
            };
        }
        let state = call
            .finished
            .wait_while(state, |s| s.result.is_none())
            .unwrap_or_else(|e| e.into_inner());
        return state.result.expect("finished async call has a result");
    }
    status(block)
}

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let calls = lock(&CALLS);
    if retiring(&calls, block) {
        return E_ILLEGAL_METHOD_CALL;
    }
    let hr = status(block);
    // Any nonnegative completion carries a result, not just S_OK: S_FALSE
    // is a success code too and a provider may return data with it.
    if hr >= 0 {
        // SAFETY: checked non-null.
        unsafe { out.write(words(block).1.load(Ordering::Acquire)) };
    }
    hr
}

/// Asks the provider to cancel; the call fails with `E_ABORT` unless the
/// provider completed it first.
pub fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = call(block) {
        {
            let mut state = lock(&call.state);
            if state.claimed.is_some() || state.canceling || state.retiring {
                return;
            }
            state.canceling = true;
            state.active += 1;
        }
        call.provider(OP_CANCEL, 0, std::ptr::null_mut());
        complete_call(&call, E_ABORT, 0);
        call.exit_provider();
    }
}

/// Has the provider write the result into `buffer`, then ends the call.
pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    // Read status, size and generation together under `CALLS`, and reject a
    // zeroed abandoned block mid-cleanup before the `hr < 0 || size == 0`
    // early return so callers cannot observe premature `S_OK` / `used = 0`.
    let calls = lock(&CALLS);
    if retiring(&calls, block) {
        return E_ILLEGAL_METHOD_CALL;
    }
    let hr = status(block);
    let size = words(block).1.load(Ordering::Acquire);
    if hr < 0 || size == 0 {
        if hr >= 0 && !used.is_null() {
            // SAFETY: checked non-null.
            unsafe { used.write(0) };
        }
        return hr;
    }
    let Some(call) = calls.get(&(block as usize)).cloned() else {
        return E_ILLEGAL_METHOD_CALL;
    };
    if call.identity != identity as usize {
        return E_INVALIDARG;
    }
    if buffer_size < size || buffer.is_null() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    {
        let mut state = lock(&call.state);
        if state.consumed {
            return E_ILLEGAL_METHOD_CALL;
        }
        state.consumed = true;
        state.active += 1;
    }
    drop(calls);
    let hr = call.provider(OP_GET_RESULT, buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    // Consumption frees the caller for reuse even if an outer DoWork is
    // still active. Its eventual cleanup knows only the private address.
    remove_call(&mut lock(&CALLS), call.caller);
    call.exit_provider();
    hr
}

/// Starts a call on `block` that is already over: it completes with `hr`
/// and no result data, through the block's completion port as usual.
pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

/// Like [`finished`], with the bytes `XAsyncGetResult` hands out for
/// `identity` (an error has none).
pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type Data = Result<Vec<u8>, HRESULT>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed result until cleanup frees it.
        let data = unsafe { &*data };
        let result = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(result) }),
            OP_BEGIN => {
                // SAFETY: as above. Copied out: completing may clean up.
                let (hr, len) = match unsafe { &*result } {
                    Ok(bytes) => (S_OK, bytes.len()),
                    Err(hr) => (*hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                if let Ok(bytes) = &*result {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // Refused before the call existed, so no cleanup will come.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Like [`finished_with`], but the result comes from `work`, run on a
/// thread of ours; the call stays pending until it returns (a dialog, say).
pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    spawn_pending_with(block, identity, Arc::default(), work, |task| {
        std::thread::Builder::new().spawn(task).map(drop)
    })
}

// Adapted from pLexiiCoGrapher's VODKA #1391. Cancellation can release the
// provider's reference and recycle the block while the dialog is still open.
fn spawn_pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    bytes: Arc<Mutex<Vec<u8>>>,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
    spawn: impl FnOnce(Background) -> std::io::Result<()>,
) -> HRESULT {
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data for this operation.
        let data = unsafe { &*data };
        let state = data.context.cast::<Mutex<Vec<u8>>>();
        match op {
            // SAFETY: cleanup consumes the provider's Arc::into_raw reference once.
            OP_CLEANUP => drop(unsafe { Arc::from_raw(state) }),
            // SAFETY: the provider owns its reference until result retrieval
            // finishes, and the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let bytes = lock(&*state);
                data.buffer.cast::<u8>().copy_from(bytes.as_ptr(), bytes.len());
            },
            _ => {}
        }
        S_OK
    }
    let context = Arc::into_raw(Arc::clone(&bytes));
    let call = match register(
        block,
        context.cast_mut().cast(),
        identity,
        Registration::Background(provider),
    ) {
        Ok(call) => call,
        Err(hr) => {
            // SAFETY: registration failed, so no provider cleanup will run.
            drop(unsafe { Arc::from_raw(context) });
            return hr;
        }
    };
    let worker_call = Arc::clone(&call);
    let launched = spawn(Box::new(move || {
        larp_tracy::thread_name("xasync: asynchronous work");
        // Its completion can run the title's callback on this thread.
        super::placement::title_thread();
        let (hr, len) = match work() {
            Ok(result) => {
                let len = result.len();
                *lock(&bytes) = result;
                (S_OK, len)
            }
            Err(hr) => (hr, 0),
        };
        // A canceled call rejects this completion before accessing the block.
        complete_call(&worker_call, hr, len);
    }));
    if let Err(error) = launched {
        tracing::warn!(%error, "could not start async worker");
        // Registration accepted the call. Only its winning completion may
        // clean up the provider, even if cancellation already reused the block.
        complete_call(&call, E_FAIL, 0);
    }
    S_OK
}

/// The result of a call begun with [`finished_with`] for `identity`, as a
/// `T` written through `out`.
pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

/// The bytes of a value, for [`finished_with`].
pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a `Copy` value is plain data; padding bytes are never read.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

type Work = extern "system" fn(*mut AsyncBlock) -> HRESULT;

/// Runs `work` on the block's work port as an async call of its own; its
/// return value is the call's result.
pub fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                work(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work as *mut c_void,
        identity,
        std::ptr::null(),
        Some(provider),
    )
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.

pub static OBJECT: Object = Object::new("task queue", &VTABLE);

/// Its interface id is the provider's.
pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;
extern "system" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "system" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "system" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "system" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "system" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "system" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "system" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "system" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "system" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "system" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "system" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "system" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "system" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "system" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "system" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "system" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "system" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "system" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "system" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "system" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "system" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
/// The runtime's debug check that the caller is not a time-critical thread,
/// which every runtime call in a title makes first.
extern "system" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release: the object is static
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),        // 0xa0 register a wait handle
    missing::<21> as *const (),        // 0xa8 unregister it
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8 thread time-sensitivity
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    mod monitors;
    mod provider_lifetime;
    mod text_entry;

    fn manual_queue() -> *const Queue {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        q
    }

    #[derive(Default)]
    struct WorkCounts {
        runs: AtomicUsize,
        cleanups: AtomicUsize,
    }

    impl WorkCounts {
        fn begin(&self, block: *mut AsyncBlock) {
            extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
                // SAFETY: each test keeps the counters alive through cleanup and dispatch.
                let counts = unsafe { &*(*data).context.cast::<WorkCounts>() };
                match op {
                    OP_DO_WORK => counts.runs.fetch_add(1, Ordering::Relaxed),
                    OP_CLEANUP => counts.cleanups.fetch_add(1, Ordering::Relaxed),
                    _ => return S_OK,
                };
                S_OK
            }
            let context = std::ptr::from_ref(self).cast_mut().cast();
            assert_eq!(
                XAsyncBegin(
                    block,
                    context,
                    std::ptr::null(),
                    std::ptr::null(),
                    Some(provider),
                ),
                S_OK
            );
        }

        fn check(&self, runs: usize, cleanups: usize) {
            assert_eq!(self.runs.load(Ordering::Relaxed), runs);
            assert_eq!(self.cleanups.load(Ordering::Relaxed), cleanups);
        }
    }

    fn manual_block() -> AsyncBlock {
        AsyncBlock {
            queue: manual_queue(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    struct StatusProbe {
        queue: std::sync::Weak<Queue>,
        // Status and whether termination still counts the callback.
        completions: Mutex<Vec<(HRESULT, bool)>>,
    }

    impl StatusProbe {
        fn attach(block: &mut AsyncBlock) -> Box<Self> {
            extern "system" fn completed(block: *mut AsyncBlock) {
                // SAFETY: the test keeps the probe and block through dispatch.
                let probe = unsafe { &*(*block).context.cast::<StatusProbe>() };
                let counted = probe
                    .queue
                    .upgrade()
                    .is_some_and(|q| lock(&q.accounting.term).outstanding > 0);
                lock(&probe.completions).push((XAsyncGetStatus(block, false), counted));
            }
            let probe = Box::new(Self {
                queue: Arc::downgrade(&queue(block.queue).unwrap()),
                completions: Mutex::default(),
            });
            block.context = std::ptr::from_ref(&*probe).cast_mut().cast();
            block.callback = Some(completed);
            probe
        }
    }

    #[test]
    fn pending_status_termination_waits_through_refused_manual_completion() {
        let mut block = manual_block();
        let probe = StatusProbe::attach(&mut block);
        let accounting = queue(block.queue).unwrap().accounting.clone();
        let finish = pending_status(&mut block, std::ptr::null()).unwrap();
        let handle = block.queue as usize;
        let waiter = std::thread::spawn(move || {
            let q = handle as *const Queue;
            let hr = XTaskQueueTerminate(q, true, std::ptr::null_mut(), None);
            XTaskQueueCloseHandle(q);
            hr
        });

        // Synchronize on termination itself, before allowing the disk result.
        let (term, _) = accounting
            .term_cv
            .wait_timeout_while(lock(&accounting.term), Duration::from_secs(5), |t| {
                !t.terminated
            })
            .unwrap_or_else(|e| e.into_inner());
        assert!(term.terminated);
        assert_eq!(term.outstanding, 1);
        drop(term);
        assert!(!waiter.is_finished());
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        let deliver = finish(S_OK).unwrap();
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        assert!(!waiter.is_finished());
        deliver();
        assert_eq!(waiter.join().unwrap(), S_OK);
        assert_eq!(*lock(&probe.completions), [(S_OK, true)]);
        assert!(probe.queue.upgrade().is_none());
    }

    #[test]
    fn pending_status_keeps_last_closed_handle_alive_through_immediate_callback() {
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(XTaskQueueCreate(3, 3, &mut block.queue), S_OK);
        let probe = StatusProbe::attach(&mut block);
        let finish = pending_status(&mut block, std::ptr::null()).unwrap();
        XTaskQueueCloseHandle(block.queue);
        assert!(probe.queue.upgrade().is_some());
        let deliver = finish(S_OK).unwrap();
        assert!(probe.queue.upgrade().is_some());
        deliver();
        assert_eq!(*lock(&probe.completions), [(S_OK, true)]);
        assert!(probe.queue.upgrade().is_none());
    }

    #[test]
    fn pending_status_cancel_hands_off_to_manual_dispatch_before_block_reuse() {
        let mut block = manual_block();
        let probe = StatusProbe::attach(&mut block);
        let accounting = queue(block.queue).unwrap().accounting.clone();
        let late = pending_status(&mut block, std::ptr::null()).unwrap();
        assert!(matches!(
            pending_status(&mut block, std::ptr::null()),
            Err(E_INVALIDARG)
        ));
        XAsyncCancel(&mut block);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        assert!(lock(&probe.completions).is_empty());
        assert_eq!(lock(&accounting.term).outstanding, 1);
        assert!(XTaskQueueDispatch(block.queue, COMPLETION, 0));
        assert_eq!(*lock(&probe.completions), [(E_ABORT, true)]);
        assert_eq!(lock(&accounting.term).outstanding, 0);
        XTaskQueueCloseHandle(block.queue);
        assert!(probe.queue.upgrade().is_none());

        block.queue = manual_queue();
        block.callback = None;
        let replacement = pending_status(&mut block, std::ptr::null()).unwrap();
        let accounting = queue(block.queue).unwrap().accounting.clone();
        assert!(late(S_OK).is_none());
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        assert_eq!(lock(&accounting.term).outstanding, 1);
        assert!(replacement(E_INVALIDARG).is_none());
        assert_eq!(XAsyncGetStatus(&mut block, false), E_INVALIDARG);
        assert_eq!(lock(&accounting.term).outstanding, 0);
        assert!(!XTaskQueueDispatch(block.queue, COMPLETION, 0));
        XTaskQueueCloseHandle(block.queue);
    }

    #[test]
    fn pending_status_refuses_terminated_queue_without_publication_or_callback() {
        let mut block = manual_block();
        let probe = StatusProbe::attach(&mut block);
        block.internal = [1, 2, 3, 4];
        assert_eq!(
            XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert!(matches!(
            pending_status(&mut block, std::ptr::null()),
            Err(E_ABORT)
        ));
        assert!(call(&mut block).is_none());
        assert_eq!(block.internal, [1, 2, 3, 4]);
        assert!(lock(&probe.completions).is_empty());
        XTaskQueueCloseHandle(block.queue);
        assert!(probe.queue.upgrade().is_none());
    }

    fn reuse_before_work(delay: u32, terminate: bool) {
        let mut block = manual_block();
        let first = WorkCounts::default();
        let second = WorkCounts::default();
        first.begin(&mut block);
        assert_eq!(XAsyncSchedule(&mut block, delay), S_OK);
        XAsyncCancel(&mut block);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);

        second.begin(&mut block);
        if terminate {
            assert_eq!(
                XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
                S_OK
            );
        } else {
            assert!(XTaskQueueDispatch(block.queue, WORK, 2_000));
        }
        first.check(0, 1);
        second.check(0, 0);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        XAsyncComplete(&mut block, S_OK, 0);
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        second.check(0, 1);
        XTaskQueueCloseHandle(block.queue);
    }

    #[test]
    fn scheduled_work_skips_reused_block_on_delayed_dispatch() {
        reuse_before_work(1, false);
    }

    #[test]
    fn scheduled_work_skips_reused_block_on_termination() {
        reuse_before_work(0, true);
        reuse_before_work(5_000, true);
    }

    #[test]
    fn scheduled_work_runs_once_and_releases_its_call_on_refusal() {
        let mut block = manual_block();
        let counts = WorkCounts::default();
        counts.begin(&mut block);
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        assert!(XTaskQueueDispatch(block.queue, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        counts.check(1, 1);

        assert_eq!(
            XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
            S_OK
        );
        counts.begin(&mut block);
        let weak = Arc::downgrade(&call(&mut block).unwrap());
        assert_eq!(XAsyncSchedule(&mut block, 0), E_ABORT);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        XAsyncCancel(&mut block);
        assert!(weak.upgrade().is_none());
        counts.check(1, 2);
        XTaskQueueCloseHandle(block.queue);
    }

    #[test]
    fn scheduled_work_skips_a_call_with_an_unread_result() {
        let mut block = manual_block();
        let counts = WorkCounts::default();
        counts.begin(&mut block);
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        XAsyncComplete(&mut block, S_OK, 1);
        assert!(XTaskQueueDispatch(block.queue, WORK, 0));
        counts.check(0, 0);
        let mut byte = 0u8;
        assert_eq!(result(&mut block, std::ptr::null(), &mut byte), S_OK);
        counts.check(0, 1);
        XTaskQueueCloseHandle(block.queue);
    }

    #[test]
    fn refused_begin_schedule_still_runs_the_completion_routine_once() {
        extern "system" fn work(_: *mut AsyncBlock) -> HRESULT {
            S_OK
        }
        extern "system" fn completed(block: *mut AsyncBlock) {
            // SAFETY: the counter lives until the synchronous fallback returns.
            let count = unsafe { &*(*block).context.cast::<AtomicUsize>() };
            count.fetch_add(1, Ordering::Relaxed);
        }
        let mut block = manual_block();
        let count = AtomicUsize::new(0);
        block.context = std::ptr::from_ref(&count).cast_mut().cast();
        block.callback = Some(completed);
        assert_eq!(
            XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(XAsyncRun(&mut block, Some(work)), S_OK);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        assert_eq!(count.load(Ordering::Relaxed), 1);
        XTaskQueueCloseHandle(block.queue);
    }

    #[test]
    fn inline_completion_keeps_the_queue_alive_through_cleanup() {
        struct Probe {
            queue: std::sync::Weak<Queue>,
            alive: AtomicUsize,
        }
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            if op == OP_CLEANUP {
                // SAFETY: the caller owns the manual queue handle until this cleanup.
                XTaskQueueCloseHandle(unsafe { (*(*data).block).queue });
            }
            S_OK
        }
        extern "system" fn completed(block: *mut AsyncBlock) {
            // SAFETY: the probe outlives this synchronous completion.
            let probe = unsafe { &*(*block).context.cast::<Probe>() };
            if probe.queue.upgrade().is_some() {
                probe.alive.fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut block = manual_block();
        let probe = Probe {
            queue: Arc::downgrade(&queue(block.queue).unwrap()),
            alive: AtomicUsize::new(0),
        };
        block.context = std::ptr::from_ref(&probe).cast_mut().cast();
        block.callback = Some(completed);
        let null = std::ptr::null();
        assert_eq!(XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None), S_OK);
        assert_eq!(XAsyncBegin(&mut block, std::ptr::null_mut(), null, null.cast(), Some(provider)), S_OK);
        XAsyncComplete(&mut block, S_OK, 0);
        assert_eq!(probe.alive.load(Ordering::Relaxed), 1);
        assert!(probe.queue.upgrade().is_none());
    }

    #[test]
    fn scheduled_work_releases_canceled_call_when_manual_queue_is_dropped() {
        let mut block = manual_block();
        let counts = WorkCounts::default();
        counts.begin(&mut block);
        let weak = Arc::downgrade(&call(&mut block).unwrap());
        assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
        XAsyncCancel(&mut block);
        assert!(weak.upgrade().is_some());
        XTaskQueueCloseHandle(block.queue);
        assert!(weak.upgrade().is_none());
        counts.check(0, 1);
    }

    #[test]
    fn terminate_wait_true_cancels_long_delayed_callback_before_termination_callback() {
        struct Ctx {
            events: Mutex<Vec<&'static str>>,
        }
        extern "system" fn delayed_cb(ctx: *mut c_void, canceled: bool) {
            // SAFETY: `Ctx` outlives `XTaskQueueTerminate(wait=true)`.
            let ctx = unsafe { &*ctx.cast::<Ctx>() };
            lock(&ctx.events).push(if canceled { "delayed_canceled" } else { "delayed_ran" });
        }
        extern "system" fn term_cb(ctx: *mut c_void) {
            // SAFETY: `Ctx` outlives `XTaskQueueTerminate(wait=true)`.
            let ctx = unsafe { &*ctx.cast::<Ctx>() };
            lock(&ctx.events).push("terminated");
        }

        let q = manual_queue();
        let ctx = Box::new(Ctx {
            events: Mutex::new(Vec::new()),
        });
        let raw_ctx = (&*ctx as *const Ctx).cast_mut().cast();

        // A multi-second delay must be woken promptly on termination rather than
        // blocking for the full delay duration.
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 5_000, raw_ctx, Some(delayed_cb)),
            S_OK
        );
        let started = Instant::now();
        assert_eq!(XTaskQueueTerminate(q, true, raw_ctx, Some(term_cb)), S_OK);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "termination should wake delayed submissions promptly, took {:?}",
            started.elapsed()
        );
        assert_eq!(*lock(&ctx.events), vec!["delayed_canceled", "terminated"]);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, raw_ctx, Some(delayed_cb)),
            E_ABORT
        );
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn get_status_wait_never_returns_e_pending_during_cleanup_window_and_allows_reuse() {
        struct CleanupGate {
            in_cleanup_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            saw_status_in_cleanup: AtomicUsize,
        }
        extern "system" fn gated_provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: valid provider data; context points to `CleanupGate` kept alive for the test.
            let data = unsafe { &*data };
            if op == OP_CLEANUP {
                let gate = unsafe { &*data.context.cast::<CleanupGate>() };
                // Re-entrantly querying status and attempting completion inside OP_CLEANUP
                // must neither deadlock nor observe a prematurely published terminal status.
                let st = XAsyncGetStatus(data.block, false);
                gate.saw_status_in_cleanup.store(st as u32 as usize, Ordering::Release);
                XAsyncComplete(data.block, E_INVALIDARG, 0);
                if let Some(tx) = lock(&gate.in_cleanup_tx).take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = lock(&gate.release_rx).take() {
                    let _ = rx.recv();
                }
            }
            S_OK
        }
        extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
            S_OK
        }

        let q = manual_queue();
        // Exercise both zero-size success (`S_OK`, 0) and failure (`E_ABORT`, 0) paths.
        for terminal in [S_OK, E_ABORT] {
            let mut block = Box::new(AsyncBlock {
                queue: q,
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            });
            let (in_cleanup_tx, in_cleanup_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let gate = Box::new(CleanupGate {
                in_cleanup_tx: Mutex::new(Some(in_cleanup_tx)),
                release_rx: Mutex::new(Some(release_rx)),
                saw_status_in_cleanup: AtomicUsize::new(0),
            });
            let raw_gate = (&*gate as *const CleanupGate).cast_mut().cast();

            assert_eq!(
                XAsyncBegin(&mut *block, raw_gate, std::ptr::null(), std::ptr::null(), Some(gated_provider)),
                S_OK
            );

            let block_addr = (&mut *block as *mut AsyncBlock) as usize;
            let completer = std::thread::spawn(move || {
                XAsyncComplete(block_addr as *mut AsyncBlock, terminal, 0);
            });
            in_cleanup_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!(
                gate.saw_status_in_cleanup.load(Ordering::Acquire) as u32 as i32,
                E_PENDING,
                "status must stay E_PENDING while OP_CLEANUP runs"
            );
            assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);

            let (waiter_tx, waiter_rx) = std::sync::mpsc::channel();
            let waiter = std::thread::spawn(move || {
                let hr = XAsyncGetStatus(block_addr as *mut AsyncBlock, true);
                let _ = waiter_tx.send(hr);
            });
            assert!(
                waiter_rx.recv_timeout(Duration::from_millis(50)).is_err(),
                "XAsyncGetStatus(wait=true) must block during OP_CLEANUP instead of returning E_PENDING"
            );

            release_tx.send(()).unwrap();
            let got = waiter_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!(got, terminal, "wait=true must observe exact terminal status");
            waiter.join().unwrap();
            completer.join().unwrap();

            // Immediately reusing the same AsyncBlock address after wait=true returns must succeed.
            assert_eq!(
                XAsyncBegin(&mut *block, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), Some(noop_provider)),
                S_OK
            );
            XAsyncComplete(&mut *block, S_OK, 0);
            assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);
        }
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn get_status_wait_concurrent_stress_never_returns_e_pending() {
        extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
            S_OK
        }

        let q = manual_queue();
        for round in 0..128usize {
            let terminal = if round % 2 == 0 { S_OK } else { E_ABORT };
            let mut block = Box::new(AsyncBlock {
                queue: q,
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            });
            assert_eq!(
                XAsyncBegin(&mut *block, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), Some(noop_provider)),
                S_OK
            );

            let block_addr = (&mut *block as *mut AsyncBlock) as usize;
            let barrier = Arc::new(Barrier::new(2));
            let b1 = Arc::clone(&barrier);
            let completer = std::thread::spawn(move || {
                b1.wait();
                XAsyncComplete(block_addr as *mut AsyncBlock, terminal, 0);
            });
            barrier.wait();
            let hr = XAsyncGetStatus(&mut *block, true);
            completer.join().unwrap();
            assert_eq!(hr, terminal, "round {round}: wait=true must never return E_PENDING");
        }
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn pool_avoids_overspawn_respects_cap_and_reclaims_idle_workers() {
        let max = pool_max_workers();
        assert!((POOL_CORE_MIN..=POOL_MAX_HARD_CAP).contains(&max));

        let accounting = QueueAccounting::new();
        let make_task = || {
            let work = accounting.try_acquire_work().unwrap();
            ScheduledTask {
                task: Task {
                    context: 0,
                    callback: TaskCallback::Background(Box::new(|| {})),
                },
                work,
            }
        };

        let pool = Pool {
            state: Mutex::new(PoolState::new()),
            ready: Condvar::new(),
        };
        let spawned = AtomicUsize::new(0);
        // Simulate 1 idle worker already sleeping: first task notifies, no spawn.
        lock(&pool.state).workers = 1;
        lock(&pool.state).idle = 1;
        assert!(pool.submit_with_cap(make_task(), 2, || {
            spawned.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }).is_ok());
        assert_eq!(spawned.load(Ordering::Relaxed), 0);
        assert_eq!(lock(&pool.state).notified, 1);

        // Second queued task with only 1 idle worker spawns 1 worker, hitting cap 2.
        assert!(pool.submit_with_cap(make_task(), 2, || {
            spawned.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }).is_ok());
        assert_eq!(spawned.load(Ordering::Relaxed), 1);

        // Third queued task respects cap 2 and queues without spawning.
        assert!(pool.submit_with_cap(make_task(), 2, || {
            spawned.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }).is_ok());
        assert_eq!(spawned.load(Ordering::Relaxed), 1);
        assert_eq!(lock(&pool.state).queue.len(), 3);
        let _ = pool.drain_for(&accounting);

        // Excess worker above core_min exits promptly after idle timeout.
        let idle_pool = Arc::new(Pool {
            state: Mutex::new(PoolState::new()),
            ready: Condvar::new(),
        });
        {
            let mut st = lock(&idle_pool.state);
            st.workers = 2;
            st.spawning = 1;
        }
        let worker_pool = Arc::clone(&idle_pool);
        let handle = std::thread::spawn(move || {
            worker_pool.work(1, Duration::from_millis(30));
        });
        handle.join().unwrap();
        assert_eq!(lock(&idle_pool.state).workers, 1);
    }

    #[test]
    fn blocking_delayed_monitor_does_not_stall_the_timer() {
        use std::sync::mpsc::{Receiver, Sender, channel};
        type Signals = (Sender<()>, Receiver<()>);
        extern "system" fn monitor(ctx: *mut c_void, _: *const Queue, _: u32) {
            // SAFETY: this queue receives exactly one submission.
            let signals = unsafe { Box::from_raw(ctx.cast::<Signals>()) };
            let _ = signals.0.send(());
            let _ = signals.1.recv_timeout(Duration::from_secs(5));
        }
        extern "system" fn noop(_: *mut c_void, _: bool) {}
        let (entered, started) = channel::<()>();
        let (release, wait) = channel::<()>();
        let ctx = Box::into_raw(Box::new((entered, wait))).cast();
        let (blocked, other) = (manual_queue(), manual_queue());
        let mut token = 0;
        assert_eq!(XTaskQueueRegisterMonitor(blocked, ctx, Some(monitor), &mut token), S_OK);
        assert_eq!(XTaskQueueSubmitDelayedCallback(blocked, WORK, 5, std::ptr::null_mut(), Some(noop)), S_OK);
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(XTaskQueueSubmitDelayedCallback(other, WORK, 5, std::ptr::null_mut(), Some(noop)), S_OK);
        let progressed = XTaskQueueDispatch(other, WORK, 2_000);
        release.send(()).unwrap();
        XTaskQueueUnregisterMonitor(blocked, token);
        assert!(XTaskQueueDispatch(blocked, WORK, 2_000));
        XTaskQueueCloseHandle(blocked);
        XTaskQueueCloseHandle(other);
        assert!(progressed);
    }

    #[test]
    fn shared_timer_fires_multiple_delayed_callbacks_in_deadline_order() {
        struct Record {
            order: Mutex<Vec<usize>>,
            done: Condvar,
        }
        extern "system" fn push_id(ctx: *mut c_void, canceled: bool) {
            assert!(!canceled);
            // SAFETY: `ctx` encodes a leaked pointer to `(Arc<Record>, usize)`.
            let entry = unsafe { Box::from_raw(ctx.cast::<(Arc<Record>, usize)>()) };
            let mut order = lock(&entry.0.order);
            order.push(entry.1);
            if order.len() == 2 {
                entry.0.done.notify_all();
            }
        }
        let q = manual_queue();
        let rec = Arc::new(Record {
            order: Mutex::new(Vec::new()),
            done: Condvar::new(),
        });
        let late = Box::into_raw(Box::new((Arc::clone(&rec), 2usize))).cast();
        let early = Box::into_raw(Box::new((Arc::clone(&rec), 1usize))).cast();
        assert_eq!(XTaskQueueSubmitDelayedCallback(q, WORK, 80, late, Some(push_id)), S_OK);
        assert_eq!(XTaskQueueSubmitDelayedCallback(q, WORK, 15, early, Some(push_id)), S_OK);
        assert!(XTaskQueueDispatch(q, WORK, 2_000));
        assert!(XTaskQueueDispatch(q, WORK, 2_000));
        let (order, _) = rec
            .done
            .wait_timeout_while(lock(&rec.order), Duration::from_secs(2), |v| v.len() < 2)
            .unwrap_or_else(|e| e.into_inner());
        assert_eq!(*order, [1, 2]);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn calls_table_shrinks_when_empty_and_keeps_active_entries() {
        let mut calls: HashMap<usize, Arc<Call>> = HashMap::with_capacity(512);
        assert!(calls.capacity() >= 512);
        let q = manual_queue();
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        extern "system" fn noop(_: u32, _: *const ProviderData) -> HRESULT {
            S_OK
        }
        let call = register(&mut block, std::ptr::null_mut(), std::ptr::null(), Registration::Background(noop)).unwrap();
        // Occupied block still rejects duplicate registration with E_INVALIDARG.
        assert!(matches!(
            register(&mut block, std::ptr::null_mut(), std::ptr::null(), Registration::Background(noop)),
            Err(E_INVALIDARG)
        ));
        XAsyncCancel(&mut block);
        calls.insert(1, call);
        assert!(remove_call(&mut calls, 1).is_some());
        assert!(calls.is_empty() && calls.capacity() < 256);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn zeroed_block_at_left_behind_result_address_begins_new_call() {
        use std::sync::atomic::AtomicI32;

        struct CleanupProbe {
            cleaned: AtomicUsize,
            identity: usize,
            reentrant_begin: AtomicI32,
            reentrant_schedule: AtomicI32,
            reentrant_status: AtomicI32,
            reentrant_size_hr: AtomicI32,
            reentrant_size_val: AtomicUsize,
            reentrant_result_zero_hr: AtomicI32,
            reentrant_result_zero_used: AtomicUsize,
            reentrant_result_nonzero_hr: AtomicI32,
            reentrant_result_nonzero_used: AtomicUsize,
        }

        extern "system" fn left_provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: runtime passes valid `ProviderData` with `context` pointing to `CleanupProbe`.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncComplete(data.block, S_OK, 1),
                OP_CLEANUP => {
                    // SAFETY: `CleanupProbe` outlives `OP_CLEANUP`.
                    let probe = unsafe { &*data.context.cast::<CleanupProbe>() };
                    probe.cleaned.fetch_add(1, Ordering::SeqCst);
                    let id = probe.identity as *const c_void;
                    probe.reentrant_begin.store(
                        XAsyncBegin(
                            data.block,
                            std::ptr::null_mut(),
                            id,
                            std::ptr::null(),
                            Some(idle_provider),
                        ),
                        Ordering::SeqCst,
                    );
                    probe
                        .reentrant_schedule
                        .store(XAsyncSchedule(data.block, 0), Ordering::SeqCst);
                    probe
                        .reentrant_status
                        .store(XAsyncGetStatus(data.block, false), Ordering::SeqCst);

                    let mut size_val = 77usize;
                    probe.reentrant_size_hr.store(
                        XAsyncGetResultSize(data.block, &raw mut size_val),
                        Ordering::SeqCst,
                    );
                    probe.reentrant_size_val.store(size_val, Ordering::SeqCst);

                    let mut used_zero = 99usize;
                    probe.reentrant_result_zero_hr.store(
                        XAsyncGetResult(
                            data.block,
                            id,
                            0,
                            std::ptr::null_mut(),
                            &raw mut used_zero,
                        ),
                        Ordering::SeqCst,
                    );
                    probe
                        .reentrant_result_zero_used
                        .store(used_zero, Ordering::SeqCst);

                    let mut out = 0u8;
                    let mut used_one = 99usize;
                    probe.reentrant_result_nonzero_hr.store(
                        XAsyncGetResult(
                            data.block,
                            id,
                            1,
                            (&raw mut out).cast(),
                            &raw mut used_one,
                        ),
                        Ordering::SeqCst,
                    );
                    probe
                        .reentrant_result_nonzero_used
                        .store(used_one, Ordering::SeqCst);

                    // Re-entrant completion on the retired private block during
                    // cleanup must be a no-op and must not disturb the incoming call.
                    XAsyncComplete(data.block, E_ABORT, 0);
                }
                _ => {}
            }
            S_OK
        }
        extern "system" fn idle_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
            S_OK
        }

        let q = manual_queue();
        let fresh = || AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let identity = 0x1eusize;
        let probe = CleanupProbe {
            cleaned: AtomicUsize::new(0),
            identity,
            reentrant_begin: AtomicI32::new(0),
            reentrant_schedule: AtomicI32::new(0),
            reentrant_status: AtomicI32::new(0),
            reentrant_size_hr: AtomicI32::new(0),
            reentrant_size_val: AtomicUsize::new(0),
            reentrant_result_zero_hr: AtomicI32::new(0),
            reentrant_result_zero_used: AtomicUsize::new(0),
            reentrant_result_nonzero_hr: AtomicI32::new(0),
            reentrant_result_nonzero_used: AtomicUsize::new(0),
        };
        let probe_ptr = (&raw const probe).cast_mut().cast::<c_void>();
        let identity_ptr = identity as *const c_void;

        struct CallsCleanup(*mut AsyncBlock);
        impl Drop for CallsCleanup {
            fn drop(&mut self) {
                let mut calls = lock(&CALLS);
                if let Some(prev) = remove_call(&mut calls, self.0 as usize) {
                    remove_call(&mut calls, prev.block.0.get() as usize);
                }
            }
        }

        let mut block = Box::new(fresh());
        let _cleanup1 = CallsCleanup(std::ptr::addr_of_mut!(*block));
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                probe_ptr,
                identity_ptr,
                std::ptr::null(),
                Some(left_provider)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut *block, false), S_OK);
        // Un-zeroed block still holding an unfetched result stays filed.
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                probe_ptr,
                identity_ptr,
                std::ptr::null(),
                Some(left_provider)
            ),
            E_INVALIDARG
        );
        assert_eq!(probe.cleaned.load(Ordering::SeqCst), 0);

        // Partially zeroed block (only size word cleared) must also stay filed.
        block.internal[2] = 0;
        block.internal[0] = 1;
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                probe_ptr,
                identity_ptr,
                std::ptr::null(),
                Some(left_provider)
            ),
            E_INVALIDARG
        );
        assert_eq!(probe.cleaned.load(Ordering::SeqCst), 0);

        // Abandoned result + fresh zeroed block at the same address retires the
        // old call (running OP_CLEANUP) and starts the new call cleanly.
        *block = fresh();
        assert_eq!(finished_with(&mut *block, identity_ptr, Ok(vec![9])), S_OK);
        assert_eq!(
            probe.cleaned.load(Ordering::SeqCst),
            1,
            "left-behind call must receive OP_CLEANUP"
        );
        assert_eq!(probe.reentrant_begin.load(Ordering::SeqCst), E_INVALIDARG);
        assert_eq!(probe.reentrant_schedule.load(Ordering::SeqCst), E_INVALIDARG);
        assert_eq!(
            probe.reentrant_status.load(Ordering::SeqCst),
            E_ILLEGAL_METHOD_CALL
        );
        assert_eq!(
            probe.reentrant_size_hr.load(Ordering::SeqCst),
            E_ILLEGAL_METHOD_CALL
        );
        assert_eq!(probe.reentrant_size_val.load(Ordering::SeqCst), 77);
        assert_eq!(
            probe.reentrant_result_zero_hr.load(Ordering::SeqCst),
            E_ILLEGAL_METHOD_CALL
        );
        assert_eq!(probe.reentrant_result_zero_used.load(Ordering::SeqCst), 99);
        assert_eq!(
            probe.reentrant_result_nonzero_hr.load(Ordering::SeqCst),
            E_ILLEGAL_METHOD_CALL
        );
        assert_eq!(probe.reentrant_result_nonzero_used.load(Ordering::SeqCst), 99);

        let mut out = 0u8;
        let mut used = 0usize;
        assert_eq!(
            XAsyncGetResult(
                &mut *block,
                identity_ptr,
                1,
                (&raw mut out).cast(),
                &raw mut used
            ),
            S_OK
        );
        assert_eq!((used, out), (1, 9));
        assert!(call(&mut *block).is_none());

        // An in-flight call keeps its address even if the block is zeroed.
        let mut block2 = Box::new(fresh());
        let _cleanup2 = CallsCleanup(std::ptr::addr_of_mut!(*block2));
        assert_eq!(
            XAsyncBegin(
                &mut *block2,
                std::ptr::null_mut(),
                identity_ptr,
                std::ptr::null(),
                Some(idle_provider)
            ),
            S_OK
        );
        *block2 = fresh();
        assert_eq!(
            XAsyncBegin(
                &mut *block2,
                probe_ptr,
                identity_ptr,
                std::ptr::null(),
                Some(left_provider)
            ),
            E_INVALIDARG
        );
        assert_eq!(probe.cleaned.load(Ordering::SeqCst), 1);
        XAsyncComplete(&mut *block2, E_ABORT, 0);
        assert!(call(&mut *block2).is_none());
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn retiring_cleanup_window_rejects_concurrent_queries_and_preserves_incoming_call() {
        struct RetireGate {
            entered_tx: Mutex<Option<std::sync::mpsc::Sender<bool>>>,
            release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            cleaned: AtomicUsize,
        }

        struct WorkerGuard {
            block: *mut AsyncBlock,
            release_tx: Option<std::sync::mpsc::Sender<()>>,
            handle: Option<std::thread::JoinHandle<HRESULT>>,
        }
        impl Drop for WorkerGuard {
            fn drop(&mut self) {
                self.release_tx.take();
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
                let mut calls = lock(&CALLS);
                if let Some(prev) = remove_call(&mut calls, self.block as usize) {
                    remove_call(&mut calls, prev.block.0.get() as usize);
                }
            }
        }

        extern "system" fn gated_left_provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: runtime passes valid `ProviderData` with `context` pointing to `RetireGate`.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncComplete(data.block, S_OK, 1),
                OP_CLEANUP => {
                    // SAFETY: `RetireGate` outlives `OP_CLEANUP`.
                    let gate = unsafe { &*data.context.cast::<RetireGate>() };
                    gate.cleaned.fetch_add(1, Ordering::SeqCst);
                    if let Some(tx) = lock(&gate.entered_tx).take() {
                        let _ = tx.send(true);
                    }
                    if let Some(rx) = lock(&gate.release_rx).take() {
                        let _ = rx.recv_timeout(Duration::from_secs(60));
                    }
                    // Re-entrant completion after resuming must hit the retiring
                    // old call (no-op) and never abort an incoming call.
                    XAsyncComplete(data.block, E_ABORT, 0);
                }
                _ => {}
            }
            S_OK
        }
        extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
            S_OK
        }

        let q = manual_queue();
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let gate = Arc::new(RetireGate {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            cleaned: AtomicUsize::new(0),
        });
        let gate_ptr = Arc::as_ptr(&gate).cast_mut().cast::<c_void>();
        let identity = 0x2e as *const c_void;

        assert_eq!(
            XAsyncBegin(
                &mut *block,
                gate_ptr,
                identity,
                std::ptr::null(),
                Some(gated_left_provider)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut *block, false), S_OK);

        // Zero the block to reuse its address while the old call is still filed.
        block.internal = [0; 4];
        let block_addr = std::ptr::addr_of_mut!(*block) as usize;
        let id_addr = identity as usize;
        let gate_for_t1 = Arc::clone(&gate);

        let t1 = std::thread::spawn(move || {
            let hr = finished_with(
                block_addr as *mut AsyncBlock,
                id_addr as *const c_void,
                Ok(vec![42]),
            );
            // If `XAsyncBegin` rejected reuse before entering `OP_CLEANUP`,
            // unblock the test immediately instead of waiting for a timeout.
            if let Some(tx) = lock(&gate_for_t1.entered_tx).take() {
                let _ = tx.send(false);
            }
            hr
        });
        let mut worker = WorkerGuard {
            block: block_addr as *mut AsyncBlock,
            release_tx: Some(release_tx),
            handle: Some(t1),
        };

        // Wait until Thread 1 has entered `OP_CLEANUP` on the retiring old call.
        assert!(
            entered_rx.recv_timeout(Duration::from_secs(60)).unwrap(),
            "incoming XAsyncBegin must enter OP_CLEANUP on the left-behind call"
        );

        let block_ptr = block_addr as *mut AsyncBlock;
        // Concurrent `XAsyncBegin` and `XAsyncSchedule` on the same address during
        // cleanup must be refused while the slot stays reserved as retiring.
        assert_eq!(
            XAsyncBegin(
                block_ptr,
                std::ptr::null_mut(),
                identity,
                std::ptr::null(),
                Some(noop_provider)
            ),
            E_INVALIDARG
        );
        assert_eq!(XAsyncSchedule(block_ptr, 0), E_INVALIDARG);

        // Concurrent status, result-size, and get-result (both zero-sized and
        // non-zero buffer) during retirement must not report premature `S_OK`
        // or overwrite caller outputs.
        assert_eq!(XAsyncGetStatus(block_ptr, false), E_ILLEGAL_METHOD_CALL);
        assert_eq!(XAsyncGetStatus(block_ptr, true), E_ILLEGAL_METHOD_CALL);

        let mut size_out = 77usize;
        assert_eq!(
            XAsyncGetResultSize(block_ptr, &raw mut size_out),
            E_ILLEGAL_METHOD_CALL
        );
        assert_eq!(size_out, 77);

        let mut used_zero = 99usize;
        assert_eq!(
            XAsyncGetResult(
                block_ptr,
                identity,
                0,
                std::ptr::null_mut(),
                &raw mut used_zero
            ),
            E_ILLEGAL_METHOD_CALL
        );
        assert_eq!(used_zero, 99);

        let mut probe_out = 0x55u8;
        let mut used_one = 99usize;
        assert_eq!(
            XAsyncGetResult(
                block_ptr,
                identity,
                1,
                (&raw mut probe_out).cast(),
                &raw mut used_one,
            ),
            E_ILLEGAL_METHOD_CALL
        );
        assert_eq!((used_one, probe_out), (99, 0x55));

        // Resume cleanup so its re-entrant `XAsyncComplete(data.block, E_ABORT, 0)` runs.
        let _ = worker.release_tx.take().unwrap().send(());
        assert_eq!(worker.handle.take().unwrap().join().unwrap(), S_OK);
        assert_eq!(gate.cleaned.load(Ordering::SeqCst), 1);

        assert_eq!(XAsyncGetStatus(&mut *block, false), S_OK);
        let mut final_size = 0usize;
        assert_eq!(XAsyncGetResultSize(&mut *block, &raw mut final_size), S_OK);
        assert_eq!(final_size, 1);

        let mut out = 0u8;
        let mut used = 0usize;
        assert_eq!(
            XAsyncGetResult(&mut *block, identity, 1, (&raw mut out).cast(), &raw mut used),
            S_OK
        );
        assert_eq!((used, out), (1, 42));
        assert!(call(&mut *block).is_none());
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn bounded_pool_saturation_does_not_deadlock_timers_background_or_queued_work() {
        let pool = Arc::new(Pool {
            state: Mutex::new(PoolState::new()),
            ready: Condvar::new(),
        });
        let accounting = QueueAccounting::new();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let bg_done = Arc::new(AtomicBool::new(false));
        let third_done = Arc::new(AtomicBool::new(false));

        let submit_local = |pool: &Arc<Pool>, f: Background| {
            let work = accounting.try_acquire_work().unwrap();
            let task = ScheduledTask {
                task: Task {
                    context: 0,
                    callback: TaskCallback::Background(f),
                },
                work,
            };
            let spawn_pool = Arc::clone(pool);
            let spawn_fn = move || {
                let p = Arc::clone(&spawn_pool);
                std::thread::Builder::new()
                    .spawn(move || p.work(1, Duration::from_millis(50)))
                    .map(drop)
            };
            let (res, need_watchdog) = pool.submit_with_cap_inner(
                task,
                2,
                4,
                Duration::from_millis(30),
                true,
                spawn_fn.clone(),
            );
            assert!(res.is_ok());
            if need_watchdog {
                let wp = Arc::clone(pool);
                std::thread::spawn(move || {
                    wp.run_watchdog(6, Duration::from_millis(30), spawn_fn);
                });
            }
        };

        // Fill all 2 base ThreadPool workers with callbacks waiting on external signals.
        for _ in 0..2 {
            let stx = started_tx.clone();
            let rrx = Arc::clone(&release_rx);
            let bg = Arc::clone(&bg_done);
            let third = Arc::clone(&third_done);
            submit_local(&pool, Box::new(move || {
                let _ = stx.send(());
                let _ = lock(&rrx).recv_timeout(Duration::from_secs(3));
                assert!(bg.load(Ordering::Acquire));
                assert!(third.load(Ordering::Acquire));
            }));
        }
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // A delayed Manual-port callback and host `background()` must still run promptly.
        let q = manual_queue();
        let timer_fired = Arc::new(AtomicBool::new(false));
        extern "system" fn mark_fired(ctx: *mut c_void, canceled: bool) {
            assert!(!canceled);
            // SAFETY: `ctx` is an owned `Arc<AtomicBool>` leaked for this callback.
            let flag = unsafe { Arc::from_raw(ctx.cast::<AtomicBool>()) };
            flag.store(true, Ordering::Release);
        }
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(
                q,
                WORK,
                15,
                Arc::into_raw(Arc::clone(&timer_fired)).cast_mut().cast(),
                Some(mark_fired),
            ),
            S_OK
        );
        let bg_flag = Arc::clone(&bg_done);
        let (bg_tx, bg_rx) = std::sync::mpsc::channel();
        assert!(
            background(Box::new(move || {
                bg_flag.store(true, Ordering::Release);
                let _ = bg_tx.send(());
            }))
            .is_ok()
        );
        bg_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(XTaskQueueDispatch(q, WORK, 2_000));
        assert!(timer_fired.load(Ordering::Acquire));
        XTaskQueueCloseHandle(q);

        // A 3rd callback on the saturated 2-worker pool must escape via overflow worker.
        let third_flag = Arc::clone(&third_done);
        let (third_tx, third_rx) = std::sync::mpsc::channel();
        submit_local(&pool, Box::new(move || {
            third_flag.store(true, Ordering::Release);
            let _ = third_tx.send(());
        }));
        third_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        release_tx.send(()).unwrap();
        release_tx.send(()).unwrap();
    }
}
