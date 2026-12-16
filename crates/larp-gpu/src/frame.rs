//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

pub mod mip_limits;

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
/// Final spin-wait margin before a frame-wait deadline (`1.5 ms`), absorbing
/// Windows `sleep()` timer overshoot (~0.5–1.5 ms) for smooth 30/40/60 FPS cap
/// frame pacing.
const SPIN_MARGIN: Duration = Duration::from_micros(1500);

/// Splits a wait duration into `(coarse_sleep, spin_tail)`: sleeps up to
/// [`SPIN_MARGIN`] before the deadline and spins the remaining tail.
fn sleep_spin_split(wait: Duration) -> (Duration, Duration) {
    if wait.is_zero() {
        return (Duration::ZERO, Duration::ZERO);
    }
    if wait > SPIN_MARGIN {
        (wait - SPIN_MARGIN, SPIN_MARGIN)
    } else {
        (Duration::ZERO, wait)
    }
}

/// Hybrid sleep + `SPIN_MARGIN` spin tail wait; counts the deadline from
/// `sampled` so work done after sampling the clock does not extend the wait.
/// Ported from `tyr0nsur/Darner@698373f469` (GPL-3.0-or-later).
fn sleep_then_spin(sampled: Instant, wait: Duration) {
    if wait.is_zero() {
        return;
    }
    let Some(deadline) = sampled.checked_add(wait) else {
        return;
    };
    let (coarse, _) = sleep_spin_split(deadline.saturating_duration_since(Instant::now()));
    if !coarse.is_zero() {
        std::thread::sleep(coarse);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

fn fps_interval(fps: u32) -> Duration {
    Duration::from_micros((1_000_000u64 + u64::from(fps) / 2) / u64::from(fps))
}

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

// Change the cap and restart the clock under the same lock. A concurrent
// SetFrameIntervalX must not restore an interval chosen before an F10 edit.
#[derive(Default)]
struct FrameClock {
    timer: Option<Clock>,
    configured_fps: Option<u32>,
    live: Option<(Duration, u64)>,
    mip_sample: Option<mip_limits::Sample>,
}

static CLOCK: Mutex<FrameClock> = Mutex::new(FrameClock {
    timer: None,
    configured_fps: None,
    live: None,
    mip_sample: None,
});
static FRAME: AtomicU64 = AtomicU64::new(0);

/// Remember the effective setting at boot without starting the title's clock.
pub fn configure_fps(fps: Option<u32>) {
    clock().configured_fps = fps;
}

/// Apply a live F10 cap immediately, including the title's commit window.
pub fn apply_live_fps(fps: Option<u32>) {
    clock().apply(fps, None, current());
}

/// Returning to the title's own value still needs the brief commit
/// protection, but must not leave a configured cap behind.
pub fn restore_title_fps(fps: Option<u32>) {
    clock().apply(None, fps, current());
}

impl FrameClock {
    fn apply(&mut self, configured: Option<u32>, title: Option<u32>, frame: u64) {
        self.configured_fps = configured;
        let Some(fps) = configured.or(title).filter(|&f| f > 0) else {
            self.live = None;
            return;
        };
        let interval = fps_interval(fps);
        // The title reads the previous value just before committing the
        // changed settings block. Absorb stale requests for four frames (#219).
        self.live = Some((interval, frame.saturating_add(4)));
        self.restart(interval);
        tracing::info!(fps, ?interval, "frame interval: applied live frame_rate setting");
    }

    fn restart(&mut self, interval: Duration) {
        // A new interval starts from now, after the last tick handed out.
        let first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
        *LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.timer = Some(Clock { start: Instant::now(), interval, first });
    }

    fn effective_interval_us(&self, asked_us: u32, frame: u64) -> Duration {
        if let Some((interval, until)) = self.live && frame <= until {
            return interval;
        }
        // Generalize #1073 / jaxe 66e37da734: Series S can request a shorter
        // interval than the user's configured cap (1..=1000 FPS) at boot and
        // on later display commits.
        let asked = if asked_us == 0 {
            SIXTIETH
        } else {
            Duration::from_micros(u64::from(asked_us))
        };
        if let Some(fps) = self.configured_fps.filter(|&f| (1..=1000).contains(&f)) {
            asked.max(fps_interval(fps))
        } else {
            asked
        }
    }
}

fn clock() -> std::sync::MutexGuard<'static, FrameClock> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = {
        let mut clock = clock();
        let interval = clock.effective_interval_us(length, current());
        clock.restart(interval);
        interval
    };
    tracing::info!(?interval, asked_us = length, "frame interval: asked by the title");
    S_OK
}

/// The clock's interval now (a sixtieth before the title set one).
fn clock_interval() -> Duration {
    clock().timer.as_ref().map_or(SIXTIETH, |c| c.interval)
}

// The title can request 16,667 us even with a higher frame_rate override.
// Measure host headroom without changing its settings or simulation step.
// Only full waits are synthetic. Polls keep their original timeout and
// TOKEN_ON_TIMEOUT behavior, and a successful wait still consumes one tick.
#[cfg(feature = "replay")]
fn diagnostic_wait(unpaced: bool, blocking: bool, wait: Duration) -> Duration {
    if unpaced && blocking { Duration::ZERO } else { wait }
}

#[cfg(feature = "replay")]
fn unpaced() -> bool {
    static ACTIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let active = std::env::var("LARP_REPLAY_UNPACED").as_deref() == Ok("1");
        if active {
            tracing::warn!("CPU diagnostic: bypassing blocking frame-event waits, title simulation unchanged");
        }
        active
    })
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// When the last frame began, for even pacing ([`even_pacing`]).
static LAST_BEGIN: Mutex<Option<Instant>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvenPacingMode {
    Always,
    Never,
    WithFsr,
}

fn parse_even_pacing_mode(value: Option<&str>) -> EvenPacingMode {
    let Some(v) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return EvenPacingMode::WithFsr;
    };
    let lower = v.to_ascii_lowercase();
    match lower.as_str() {
        "1" | "on" | "true" | "yes" => EvenPacingMode::Always,
        "0" | "off" | "false" | "no" => EvenPacingMode::Never,
        _ => EvenPacingMode::WithFsr,
    }
}

fn even_pacing_for(mode: EvenPacingMode, fsr_generating: bool, configured_fps: Option<u32>) -> bool {
    match mode {
        EvenPacingMode::Always => true,
        EvenPacingMode::Never => false,
        EvenPacingMode::WithFsr => {
            fsr_generating || configured_fps.is_some_and(|f| f > 0 && f <= 40)
        }
    }
}

/// Even pacing: frames begin at least one interval apart, never sooner to catch up (see
/// [`wait`]). `LARP_EVEN_PACING=1`/`on`/`true` always, `0`/`off`/`false` never; unset,
/// while AMD's FSR frame generation generates or when configured FPS cap is <= 40.
fn even_pacing() -> bool {
    static MODE: std::sync::OnceLock<EvenPacingMode> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_EVEN_PACING").ok();
        let mode = parse_even_pacing_mode(raw.as_deref());
        match mode {
            EvenPacingMode::Always => tracing::info!(
                "frame pacing: even (a frame begins at least one interval after the last, never sooner to catch up; LARP_EVEN_PACING)"
            ),
            EvenPacingMode::Never => tracing::info!(
                "frame pacing: grid (even pacing disabled by LARP_EVEN_PACING)"
            ),
            EvenPacingMode::WithFsr => {
                if let Some(v) = raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    tracing::warn!(
                        value = v,
                        "frame pacing: unrecognized LARP_EVEN_PACING value; defaulting to even while FSR frame generation generates or configured FPS <= 40 (1 always, 0/off/false never)"
                    );
                } else {
                    tracing::info!(
                        "frame pacing: even while AMD's frame generation generates or configured FPS <= 40 (LARP_EVEN_PACING=1 always, 0/off/false never)"
                    );
                }
            }
        }
        mode
    });
    let configured_fps = clock().configured_fps;
    even_pacing_for(mode, crate::dlssfg::fsr_generating(), configured_fps)
}

fn even_wait_duration(last_begin: Option<Instant>, now: Instant, interval: Duration) -> Duration {
    last_begin.map_or(Duration::ZERO, |b| {
        b.checked_add(interval)
            .map_or(Duration::ZERO, |target| target.saturating_duration_since(now))
    })
}

fn even_next_begin(last_begin: Option<Instant>, now: Instant, interval: Duration) -> Instant {
    let target = last_begin.and_then(|b| b.checked_add(interval)).unwrap_or(now);
    if now.saturating_duration_since(target) < Duration::from_millis(2) {
        target
    } else {
        now
    }
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), how long until it, and the clock
/// sample `wait` was computed from.
fn next_tick(kind: u32) -> (u64, Duration, Instant) {
    let mut clock = clock();
    let c = clock.timer.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let sampled = Instant::now();
    let elapsed = sampled.duration_since(c.start).as_nanos();
    let interval = c.interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        sampled,
    )
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let interval = clock_interval();
    let even = origin && even_pacing();
    let (mut tick, mut wait, mut sampled) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let poll = limit < interval;
    let _timed = crate::framewaits::call(if poll {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    if even {
        let begun = *LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner());
        let even_sampled = Instant::now();
        sampled = even_sampled;
        wait = even_wait_duration(begun, even_sampled, interval);
    } else if limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        // A blocking wait for an event that has happened since the last wait
        // for it ended (a frame took longer than a tick) ends at once, on the
        // tick that passed: sleeping on to the next one cost 17 ms of every
        // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
        // time-out shorter than a tick) answer as before.
        tick -= 1;
        wait = Duration::ZERO;
    }
    #[cfg(feature = "replay")]
    let wait = diagnostic_wait(unpaced(), !poll, wait);
    let wait_us = wait.min(limit).as_micros() as u64;
    crate::framewaits::slept(wait_us);
    // Do not report intentional frame-pacing waits as hitch spikes.
    if !even {
        crate::host::note_hitch_us(crate::host::HITCH_FRAME_WAIT, wait_us);
    }
    let hr = if wait > limit {
        sleep_then_spin(sampled, limit);
        TIMEOUT
    } else {
        sleep_then_spin(sampled, wait);
        if even {
            // Keep the begin on the even schedule when on time (minor tail
            // overshoot does not add up); move to now when late.
            let now = Instant::now();
            let mut begun = LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner());
            *begun = Some(even_next_begin(*begun, now, interval));
        } else {
            last(kind).fetch_max(tick, Ordering::Relaxed);
        }
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        if even && hr != S_OK {
            let now = Instant::now();
            let mut begun = LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner());
            *begun = Some(even_next_begin(*begun, now, interval));
        }
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
        mip_limits::frame();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "replay")]
    #[test]
    fn unpaced_probe_leaves_poll_timeouts_and_normal_waits_alone() {
        for wait in [Duration::ZERO, Duration::from_nanos(100), SIXTIETH, Duration::from_secs(2)] {
            assert_eq!(diagnostic_wait(false, false, wait), wait);
            assert_eq!(diagnostic_wait(false, true, wait), wait);
            assert_eq!(diagnostic_wait(true, false, wait), wait);
            assert_eq!(diagnostic_wait(true, true, wait), Duration::ZERO);
        }
    }

    #[test]
    fn sleep_spin_split_keeps_zero_overhead_and_caps_spin_tail_at_1500us() {
        assert_eq!(sleep_spin_split(Duration::ZERO), (Duration::ZERO, Duration::ZERO));
        assert_eq!(
            sleep_spin_split(Duration::from_micros(500)),
            (Duration::ZERO, Duration::from_micros(500))
        );
        assert_eq!(
            sleep_spin_split(Duration::from_micros(1500)),
            (Duration::ZERO, Duration::from_micros(1500))
        );
        assert_eq!(
            sleep_spin_split(Duration::from_micros(1501)),
            (Duration::from_micros(1), Duration::from_micros(1500))
        );
        assert_eq!(
            sleep_spin_split(SIXTIETH),
            (Duration::from_micros(16_667 - 1500), Duration::from_micros(1500))
        );

        let t0 = Instant::now();
        sleep_then_spin(t0, Duration::ZERO);
        assert!(t0.elapsed() < Duration::from_millis(5));

        sleep_then_spin(Instant::now(), Duration::MAX);
    }

    #[test]
    fn live_fps_override_absorbs_stale_title_set_interval_during_commit() {
        let mut clock = FrameClock::default();
        clock.apply(Some(60), None, 100);
        assert_eq!(clock.effective_interval_us(33_333, 100), SIXTIETH);
        clock.apply(Some(30), None, 100);
        assert_eq!(clock.effective_interval_us(16_667, 104), Duration::from_micros(33_333));
        // Configured 30 FPS clamps a faster 40 FPS request (25 ms) up to 33.333 ms.
        assert_eq!(clock.effective_interval_us(25_000, 105), Duration::from_micros(33_333));
    }

    #[test]
    fn configured_fps_clamps_shorter_title_intervals_for_valid_caps() {
        let clock = FrameClock { configured_fps: Some(40), ..Default::default() };
        assert!(clock.timer.is_none());
        assert_eq!(clock.effective_interval_us(16_667, 0), Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(0, 1), Duration::from_millis(25));
        for us in [8_333, 16_666, 20_000, 25_000] {
            assert_eq!(clock.effective_interval_us(us, 100), Duration::from_millis(25));
        }
        for us in [33_333, 50_000] {
            assert_eq!(clock.effective_interval_us(us, 100), Duration::from_micros(u64::from(us)));
        }
        assert_eq!(clock.effective_interval_us(16_667, 200), Duration::from_millis(25));
        for fps in [30, 40, 60, 120] {
            let clock = FrameClock { configured_fps: Some(fps), ..Default::default() };
            let cap = fps_interval(fps);
            assert_eq!(clock.effective_interval_us(4_000, 0), cap);
            assert_eq!(clock.effective_interval_us(50_000, 0), Duration::from_millis(50));
        }
        for configured_fps in [None, Some(0), Some(1001)] {
            let clock = FrameClock { configured_fps, ..Default::default() };
            assert_eq!(clock.effective_interval_us(16_667, 0), SIXTIETH);
        }
    }

    #[test]
    fn live_40_survives_display_commits_until_changed_or_cleared() {
        let mut clock = FrameClock::default();
        clock.apply(Some(40), None, 100);
        assert_eq!(clock.timer.as_ref().unwrap().interval, Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(33_333, 104), Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(33_333, 105), Duration::from_micros(33_333));
        assert_eq!(clock.effective_interval_us(16_667, 200), Duration::from_millis(25));
        clock.apply(Some(60), None, 201);
        assert_eq!(clock.effective_interval_us(25_000, 201), SIXTIETH);
        assert_eq!(clock.effective_interval_us(16_667, 300), SIXTIETH);
        clock.apply(Some(40), None, 301);
        clock.apply(None, None, 302);
        assert_eq!(clock.effective_interval_us(16_667, 302), SIXTIETH);
        clock.apply(Some(40), None, 303);
        clock.apply(None, Some(40), 304);
        assert_eq!(clock.effective_interval_us(16_667, 304), Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(16_667, 309), SIXTIETH);
    }

    #[test]
    fn even_pacing_auto_enables_for_low_fps_caps_unless_disabled() {
        assert!(even_pacing_for(EvenPacingMode::Always, false, None));
        assert!(!even_pacing_for(EvenPacingMode::Never, true, Some(30)));
        assert!(!even_pacing_for(EvenPacingMode::Never, false, Some(40)));
        assert!(even_pacing_for(EvenPacingMode::WithFsr, true, Some(60)));
        assert!(even_pacing_for(EvenPacingMode::WithFsr, false, Some(30)));
        assert!(even_pacing_for(EvenPacingMode::WithFsr, false, Some(40)));
        assert!(!even_pacing_for(EvenPacingMode::WithFsr, false, Some(60)));
        assert!(!even_pacing_for(EvenPacingMode::WithFsr, false, Some(0)));
        assert!(!even_pacing_for(EvenPacingMode::WithFsr, false, None));
    }
}
