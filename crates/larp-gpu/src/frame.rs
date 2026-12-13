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

/// Hybrid sleep + `SPIN_MARGIN` spin tail wait; returns immediately when
/// `wait` is zero.
fn sleep_then_spin(wait: Duration) {
    if wait.is_zero() {
        return;
    }
    let Some(deadline) = Instant::now().checked_add(wait) else {
        return;
    };
    let (coarse, _) = sleep_spin_split(wait);
    if !coarse.is_zero() {
        std::thread::sleep(coarse);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);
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

fn even_pacing_for(mode: EvenPacingMode, fsr_generating: bool) -> bool {
    match mode {
        EvenPacingMode::Always => true,
        EvenPacingMode::Never => false,
        EvenPacingMode::WithFsr => fsr_generating,
    }
}

/// Even pacing: frames begin at least one interval apart, never sooner to catch up (see
/// [`wait`]). `LARP_EVEN_PACING=1`/`on`/`true` always, `0`/`off`/`false` never; unset,
/// while AMD's FSR 3.1 frame generation generates (`clancy` `0e56937`: −22% worst step,
/// +60% slowest 1% frames).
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
                        "frame pacing: unrecognized LARP_EVEN_PACING value; defaulting to even while FSR frame generation generates (1 always, 0/off/false never)"
                    );
                } else {
                    tracing::info!(
                        "frame pacing: even while AMD's frame generation generates (LARP_EVEN_PACING=1 always, 0/off/false never)"
                    );
                }
            }
        }
        mode
    });
    even_pacing_for(mode, crate::dlssfg::fsr_generating())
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
/// Live `frame_rate` override from F10 (`larp_hle::settings::asking`, issue #219):
/// `(interval_us, until_frame)`. When the title commits a live `frame_rate` change,
/// its `frame_settings_apply_display_q` reads the previous value and calls
/// `SetFrameIntervalX` with the stale interval right before committing the new
/// block. Applying the new interval immediately and correcting any stale
/// `SetFrameIntervalX` during that commit window eliminates the 1-change lag.
static LIVE_OVERRIDE_US: AtomicU64 = AtomicU64::new(0);
static LIVE_OVERRIDE_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Applies a live `frame_rate` cap from the layer's F10 settings menu immediately
/// and shields the clock against the title's stale `SetFrameIntervalX` calls
/// emitted during the same settings commit (#219).
pub fn apply_live_fps(fps: Option<u32>) {
    let Some(fps) = fps.filter(|&f| f > 0) else {
        LIVE_OVERRIDE_US.store(0, Ordering::Relaxed);
        LIVE_OVERRIDE_UNTIL.store(0, Ordering::Relaxed);
        return;
    };
    let us = (1_000_000u64 + u64::from(fps) / 2) / u64::from(fps);
    let until = FRAME.load(Ordering::Relaxed).saturating_add(4);
    LIVE_OVERRIDE_US.store(us, Ordering::Relaxed);
    LIVE_OVERRIDE_UNTIL.store(until, Ordering::Release);
    let interval = Duration::from_micros(us);
    tracing::info!(fps, ?interval, "frame interval: applied live frame_rate setting");
    set_clock_interval(interval);
}

fn set_clock_interval(interval: Duration) {
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
}

fn effective_interval_us(asked_us: u32) -> Duration {
    let override_us = LIVE_OVERRIDE_US.load(Ordering::Relaxed);
    if override_us != 0 && FRAME.load(Ordering::Relaxed) <= LIVE_OVERRIDE_UNTIL.load(Ordering::Acquire) {
        return Duration::from_micros(override_us);
    }
    if override_us != 0 {
        LIVE_OVERRIDE_US.store(0, Ordering::Relaxed);
    }
    match asked_us {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    }
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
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
    let interval = effective_interval_us(length);
    tracing::info!(?interval, asked_us = length, "frame interval: asked by the title");
    set_clock_interval(interval);
    S_OK
}

/// The clock's interval now (a sixtieth before the title set one).
#[allow(dead_code)]
fn clock_interval() -> Duration {
    clock().as_ref().map_or(SIXTIETH, |c| c.interval)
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

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), how long until it, and the active
/// clock interval.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval_dur = c.interval;
    let interval = interval_dur.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval_dur,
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
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    let even = origin && even_pacing() && limit >= interval;
    if even {
        // Even pacing: a frame begins one interval after the last one began,
        // or at once if it is late, but never sooner. On the grid a late frame
        // is followed by one begun at once to catch up, which FSR frame
        // generation shows as a judder.
        let begun = *LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner());
        wait = even_wait_duration(begun, Instant::now(), interval);
    } else if limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    let wait_us = wait.min(limit).as_micros() as u64;
    crate::framewaits::slept(wait_us);
    crate::host::note_hitch_us(crate::host::HITCH_FRAME_WAIT, wait_us);
    let hr = if wait > limit {
        sleep_then_spin(limit);
        TIMEOUT
    } else {
        sleep_then_spin(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        if even {
            // Keep the begin on the even schedule when on time (minor tail
            // overshoot does not add up); move to now when late.
            let now = Instant::now();
            let mut begun = LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner());
            *begun = Some(even_next_begin(*begun, now, interval));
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
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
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
        sleep_then_spin(Duration::ZERO);
        assert!(t0.elapsed() < Duration::from_millis(5));

        sleep_then_spin(Duration::MAX);
    }

    #[test]
    fn live_fps_override_absorbs_stale_title_set_interval_during_commit() {
        let saved_frame = FRAME.load(Ordering::Relaxed);
        FRAME.store(100, Ordering::Relaxed);

        // Live 30 -> 60 change: stale 33.333ms from the title during commit is overridden to 16.667ms.
        apply_live_fps(Some(60));
        assert_eq!(effective_interval_us(33_333), Duration::from_micros(16_667));
        // Live 60 -> 30 change: stale 16.667ms is overridden to 33.333ms.
        apply_live_fps(Some(30));
        assert_eq!(effective_interval_us(16_667), Duration::from_micros(33_333));
        // Once the commit window passes, the title's own SetFrameIntervalX takes effect normally.
        FRAME.store(105, Ordering::Relaxed);
        assert_eq!(effective_interval_us(25_000), Duration::from_micros(25_000));

        apply_live_fps(None);
        FRAME.store(saved_frame, Ordering::Relaxed);
    }

    #[test]
    fn even_pacing_defaults_to_fsr_and_respects_kill_switches() {
        for unset in [None, Some(""), Some("  "), Some("\t"), Some("unexpected")] {
            let mode = parse_even_pacing_mode(unset);
            assert_eq!(mode, EvenPacingMode::WithFsr, "{unset:?}");
            assert!(!even_pacing_for(mode, false));
            assert!(even_pacing_for(mode, true));
        }
        for off in ["0", "off", "OFF", "false", "FALSE", "no", " 0 ", " off\r\n"] {
            let mode = parse_even_pacing_mode(Some(off));
            assert_eq!(mode, EvenPacingMode::Never, "{off:?}");
            assert!(!even_pacing_for(mode, false));
            assert!(!even_pacing_for(mode, true));
        }
        for on in ["1", "on", "ON", "true", "yes", " 1 "] {
            let mode = parse_even_pacing_mode(Some(on));
            assert_eq!(mode, EvenPacingMode::Always, "{on:?}");
            assert!(even_pacing_for(mode, false));
            assert!(even_pacing_for(mode, true));
        }
    }

    #[test]
    fn even_pacing_math_never_catches_up_early_after_slow_frame() {
        let interval = Duration::from_millis(33);
        let t0 = Instant::now();

        // First frame begins immediately.
        assert_eq!(even_wait_duration(None, t0, interval), Duration::ZERO);
        let b0 = even_next_begin(None, t0, interval);
        assert_eq!(b0, t0);

        // Next frame arriving early waits the full remainder of `interval`.
        assert_eq!(
            even_wait_duration(Some(b0), t0 + Duration::from_millis(10), interval),
            Duration::from_millis(23)
        );
        // Minor sleep overshoot (< 2 ms) keeps the schedule aligned without drift.
        let b1 = even_next_begin(Some(b0), t0 + Duration::from_millis(33) + Duration::from_micros(600), interval);
        assert_eq!(b1, t0 + Duration::from_millis(33));

        // Late frame (45 ms > 33 ms): starts immediately (0 wait) and advances anchor to `now`,
        // so the following frame still gets a full 33 ms interval instead of catching up early.
        let late_now = b1 + Duration::from_millis(45);
        assert_eq!(even_wait_duration(Some(b1), late_now, interval), Duration::ZERO);
        let b2 = even_next_begin(Some(b1), late_now, interval);
        assert_eq!(b2, late_now);
        assert_eq!(
            even_wait_duration(Some(b2), late_now + Duration::from_millis(5), interval),
            Duration::from_millis(28)
        );
    }
}
