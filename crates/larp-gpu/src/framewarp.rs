//! Experimental NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature ID 15).
//!
//! The look latch and pad polls publish coherent watermarks. At presentation,
//! estimate only the motion newer than the rendered view, with a radial angle
//! budget and an orbit inferred from recent camera positions. Keep UI unwarped.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::dlssfg::View;
use crate::host::Host;

pub(crate) mod field;
mod margin;
mod mask;

/// NVIDIA NGX Feature ID 15 (`NVSDK_NGX_Feature_Reserved15` = Reflex 2 Latewarp).
const NGX_FEATURE_LATEWARP: i32 = 15;

/// Selection mode (`settings.ini` `frame_warp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Disabled (default): zero overhead.
    Off = 0,
    /// Enabled: NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature 15).
    On = 1,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        if v == 0 { Self::Off } else { Self::On }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" | "default" => Some(Self::Off),
            "1" | "on" | "true" | "yes" | "enabled" | "auto" | "nvidia" | "reflex2" | "reflex 2"
            | "latewarp" | "ngx" => Some(Self::On),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::On => "Reflex 2",
        }
    }
}

/// Active mode (off until selected in settings.ini).
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static ENV_INIT: OnceLock<CameraTuning> = OnceLock::new();

// Adapted from tomk134/vodka-fw v0.7.0-fw4 (02792df, GPL-3.0-or-later).
// Both controls apply to prediction only. Keep training on the full observed motion.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CameraTuning {
    orbit: f64,
    stick_pitch: f64,
}

impl CameraTuning {
    fn parse(orbit: Option<&str>, stick_pitch: Option<&str>) -> Self {
        fn fraction(value: Option<&str>) -> f64 {
            value
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(1.0, |v| v.clamp(0.0, 1.0))
        }
        Self { orbit: fraction(orbit), stick_pitch: fraction(stick_pitch) }
    }
}

/// `LARP_FRAME_WARP_MATRIX_BUFFER`:
/// - `Off`: always pass the 4 CPU matrix pointers (Kernel D gather below 2 deg).
/// - `Auto` (default): use CPU pointers below 2 deg for clean Kernel D output,
///   and the 128-byte GPU `Latewarp.MatrixBuffer` at >= 2 deg (late-latched
///   right before `ExecuteCommandLists`).
/// - `On`: always use `Latewarp.MatrixBuffer` for GPU-execution-time camera
///   updates even on small turns (selects scatter+resolve kernels A+B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum MatrixMode {
    Off = 0,
    Auto = 1,
    On = 2,
}

impl MatrixMode {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            2 => Self::On,
            _ => Self::Auto,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" => Some(Self::Off),
            "auto" | "default" | "" => Some(Self::Auto),
            "1" | "on" | "true" | "yes" | "enabled" | "force" => Some(Self::On),
            _ => None,
        }
    }

    fn use_buffer(self, turn_deg: f64) -> bool {
        match self {
            Self::Off => false,
            Self::Auto => turn_deg >= 2.0,
            Self::On => true,
        }
    }
}

/// `LARP_FRAME_WARP_WEAPON_MASK`:
/// - `Off` / `Auto` (default): never build a depth-based `Latewarp.NoWarpMask`
///   because a depth-only threshold cannot distinguish first-person weapons
///   from nearby foliage, trees, or water, and `nvngx_latewarp.dll` treats
///   `NoWarpMask.r > 0` as a hard pin (producing blocky render-res halos).
/// - `On`: explicitly mask foreground pixels closer than `WEAPON_DIST_M`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum WeaponMaskMode {
    Off = 0,
    Auto = 1,
    On = 2,
}

impl WeaponMaskMode {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            2 => Self::On,
            _ => Self::Auto,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" => Some(Self::Off),
            "auto" | "default" | "" => Some(Self::Auto),
            "1" | "on" | "true" | "yes" | "enabled" | "force" => Some(Self::On),
            _ => None,
        }
    }

    fn active(self, _first_person: bool) -> bool {
        matches!(self, Self::On)
    }
}

/// Tunables (initialized once from `LARP_FRAME_WARP_*`, live-updatable).
static WITH_FG: AtomicBool = AtomicBool::new(false);
/// Default 1.9 deg keeps `nvngx_latewarp.dll` on its clean single-pass gather kernel (<2.0 deg).
const DEFAULT_REACH_DEG: f32 = 1.9;
static MAX_DEG_BITS: AtomicU32 = AtomicU32::new(DEFAULT_REACH_DEG.to_bits());

pub fn parse_reach_env(text: &str) -> Option<f32> {
    text.trim()
        .parse::<f32>()
        .ok()
        .filter(|d| d.is_finite())
        .map(|d| d.clamp(0.5, 15.0))
}

/// The most the warp turns a frame (degrees, before the camera's, frame rate's
/// and zoom's shares): a valid `LARP_FRAME_WARP_MAX_DEG` wins, then the
/// setting, then 1.9. Always within `0.5..=15`.
fn resolve_reach(env: Option<&str>, setting: Option<f32>) -> f32 {
    env.and_then(parse_reach_env)
        .or(setting.filter(|d| d.is_finite()))
        .unwrap_or(DEFAULT_REACH_DEG)
        .clamp(0.5, 15.0)
}

/// `frame_warp_reach` from settings.ini or F10 (`None`: default 1.9 degrees).
/// `LARP_FRAME_WARP_MAX_DEG` takes precedence when it holds a number.
pub fn set_reach(degrees: Option<f32>) {
    let env = std::env::var("LARP_FRAME_WARP_MAX_DEG").ok();
    let reach = resolve_reach(env.as_deref(), degrees);
    if MAX_DEG_BITS.swap(reach.to_bits(), Ordering::Relaxed) != reach.to_bits() {
        tracing::info!(max_deg = reach, "frame warp: reach changed");
    }
}
static INPUT_DELAY_MS_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
static MATRIX_MODE: AtomicU8 = AtomicU8::new(MatrixMode::Auto as u8);
static WEAPON_MASK_MODE: AtomicU8 = AtomicU8::new(WeaponMaskMode::Auto as u8);
static WEAPON_DIST_M_BITS: AtomicU32 = AtomicU32::new(0.75f32.to_bits());

/// Lock states:
/// - `BLOCK_LOCKED`: set by `mouselook` when `LookInputBlock` locks camera look (cutscenes/minigames).
/// - `MENU_LOCKED`: set by `gameinput` while F10 settings menu or startup pipeline hold is active.
static BLOCK_LOCKED: AtomicBool = AtomicBool::new(false);
static MENU_LOCKED: AtomicBool = AtomicBool::new(false);
static FIRST_PERSON: AtomicBool = AtomicBool::new(false);
static VEHICLE: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(1);
static NEEDS_CLEANUP: AtomicBool = AtomicBool::new(false);
static PENDING_NGX_RESET: AtomicBool = AtomicBool::new(false);

pub fn set_vehicle(on: bool) {
    VEHICLE.store(on, Ordering::Relaxed);
}

#[inline]
fn look_locked() -> bool {
    BLOCK_LOCKED.load(Ordering::Acquire) || MENU_LOCKED.load(Ordering::Acquire)
}

/// Live telemetry counters (lock-free reads for expanded F9 overlay & F10 status).
static LAST_GPU_US: AtomicU32 = AtomicU32::new(0);
static LAST_AGE_MS_X10: AtomicU32 = AtomicU32::new(0);
static LAST_WARP_DEG_X100: AtomicU32 = AtomicU32::new(0);
/// `0` = idle/armed, `1` = NVIDIA Reflex 2 (NGX) active.
static ACTIVE_BACKEND: AtomicU8 = AtomicU8::new(0);
static LAST_USED_MATRIX_BUFFER: AtomicBool = AtomicBool::new(false);
static LAST_USED_WEAPON_MASK: AtomicBool = AtomicBool::new(false);
static TRUSTED_NOW: AtomicBool = AtomicBool::new(false);
static WARPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Initializes optional tuning overrides from `LARP_FRAME_WARP*` environment variables once.
pub fn init_from_env() {
    camera_tuning();
}

fn camera_tuning() -> &'static CameraTuning {
    ENV_INIT.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_FRAME_WARP")
            && let Some(m) = Mode::parse(&v)
        {
            MODE.store(m as u8, Ordering::Release);
        }
        TRACE.store(std::env::var("LARP_FRAME_WARP_TRACE").as_deref() == Ok("1"), Ordering::Relaxed);
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_WITH_FG") {
            let on = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes");
            WITH_FG.store(on, Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_MAX_DEG")
            && let Ok(deg) = v.trim().parse::<f32>()
            && deg.is_finite()
        {
            MAX_DEG_BITS.store(deg.clamp(0.5, 15.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_INPUT_DELAY_MS")
            && let Ok(ms) = v.trim().parse::<f32>()
            && ms.is_finite()
        {
            INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_MATRIX_BUFFER")
            && let Some(m) = MatrixMode::parse(&v)
        {
            MATRIX_MODE.store(m as u8, Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_WEAPON_MASK")
            && let Some(m) = WeaponMaskMode::parse(&v)
        {
            WEAPON_MASK_MODE.store(m as u8, Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_WEAPON_DIST")
            && let Ok(d) = v.trim().parse::<f32>()
            && d.is_finite()
        {
            WEAPON_DIST_M_BITS.store(d.clamp(0.1, 3.0).to_bits(), Ordering::Relaxed);
        }
        let orbit = std::env::var("LARP_FRAME_WARP_ORBIT").ok();
        let pitch = std::env::var("LARP_FRAME_WARP_PITCH").ok();
        let tuning = CameraTuning::parse(orbit.as_deref(), pitch.as_deref());
        if orbit.is_some() || pitch.is_some() {
            tracing::info!(orbit = tuning.orbit, stick_pitch = tuning.stick_pitch, "frame warp: camera tuning");
        }
        tuning
    })
}

/// Selected by `settings.ini` `frame_warp` (overridden by `LARP_FRAME_WARP`).
pub fn set_mode(mode: Mode) {
    init_from_env();
    let prev = MODE.swap(mode as u8, Ordering::AcqRel);
    if prev != mode as u8 {
        mark_state(WarpState::Ready);
        GENERATION.fetch_add(1, Ordering::AcqRel);
        tracing::info!(mode = mode.label(), "frame warp: mode changed");
        if mode == Mode::Off {
            ACTIVE_BACKEND.store(0, Ordering::Relaxed);
            LAST_USED_MATRIX_BUFFER.store(false, Ordering::Relaxed);
            LAST_USED_WEAPON_MASK.store(false, Ordering::Relaxed);
            TRUSTED_NOW.store(false, Ordering::Relaxed);
            // Retire NGX and D3D12 allocations on the presenter thread after
            // all in-flight WarpWork fence guards drop (mirroring dlss/nr.rs),
            // and allow retry after failure on the next enable.
            PENDING_NGX_RESET.store(true, Ordering::Release);
            NEEDS_CLEANUP.store(true, Ordering::Release);
        }
    }
}

/// Current Frame Warp mode.
#[inline]
pub fn mode() -> Mode {
    init_from_env();
    Mode::from_u8(MODE.load(Ordering::Relaxed))
}

/// Fast-path check: true when Reflex 2 Frame Warp is enabled.
#[inline]
pub fn active() -> bool {
    MODE.load(Ordering::Relaxed) != Mode::Off as u8
}

/// Whether `dlssfg::dispatched` should capture depth + camera inputs for Frame Warp.
#[inline]
pub(crate) fn wants_inputs() -> bool {
    active()
}

/// Whether Frame Warp should also warp the HUDless frame when DLSS FG / MFG is on.
#[inline]
pub(crate) fn with_fg_active() -> bool {
    active() && WITH_FG.load(Ordering::Relaxed)
}

/// The optional field describes a rotation around the eye. A translated
/// view needs depth-dependent disocclusion handling and cannot use it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WarpPath {
    Direct,
    #[allow(dead_code)]
    FrameGeneration,
    RotationField,
}

impl WarpPath {
    pub(crate) fn for_generation(field: bool, refused: bool) -> Option<Self> {
        // Require the distortion-field path when warping into DLSS-G so color,
        // depth, motion vectors, and camera matrices stay in the same space.
        match (field, refused) {
            (true, false) => Some(Self::RotationField),
            _ => None,
        }
    }

    fn radius(self, radius: f64) -> f64 {
        if self == Self::RotationField { 0.0 } else { radius }
    }
}

pub(crate) fn generation_path(refused: bool) -> Option<WarpPath> {
    static FIELD: OnceLock<bool> = OnceLock::new();
    if !with_fg_active() {
        mark_state(WarpState::BlockedByFg);
        return None;
    }
    let field = *FIELD.get_or_init(|| std::env::var("LARP_FRAME_WARP_FG_FIELD").is_ok_and(|v| v.trim() == "1"));
    let path = WarpPath::for_generation(field, refused);
    if path.is_none() {
        mark_state(if refused { WarpState::FieldRefused } else { WarpState::BlockedByFg });
    }
    path
}

fn margin_pixels(value: Option<&str>) -> u32 {
    // Explicit output pixels per edge, aligned to whole compute groups.
    value.and_then(|s| s.trim().parse::<u32>().ok()).unwrap_or(0).min(256) / 8 * 8
}

fn edge_pad() -> u32 {
    static PAD: OnceLock<u32> = OnceLock::new();
    *PAD.get_or_init(|| margin_pixels(std::env::var("LARP_FRAME_WARP_EDGE_PAD").ok().as_deref()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum WarpState {
    /// Armed: nothing to warp on the last frame (a still camera or a reset).
    Ready = 0,
    /// The last frame was warped.
    Active = 1,
    /// `nvngx_latewarp.dll` was not found.
    MissingDll = 2,
    /// NGX or feature 15 failed (sticky for this session).
    NgxFailed = 3,
    /// FSR or XeSS frame generation, or `LARP_FRAME_WARP_WITH_FG=0` under DLSS-G.
    BlockedByFg = 4,
    /// Streamline refused the distortion field (until resize).
    FieldRefused = 5,
    /// The picture is stretched to the window, which bypasses the warp.
    Stretched = 6,
    /// Mouse input is in use and its scale is not yet known.
    CalibratingMouse = 7,
}

impl WarpState {
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Active,
            2 => Self::MissingDll,
            3 => Self::NgxFailed,
            4 => Self::BlockedByFg,
            5 => Self::FieldRefused,
            6 => Self::Stretched,
            7 => Self::CalibratingMouse,
            _ => Self::Ready,
        }
    }


}

static STATE: AtomicU8 = AtomicU8::new(WarpState::Ready as u8);

pub(crate) fn mark_state(state: WarpState) {
    STATE.store(state as u8, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OverlayStats {
    pub(crate) state: WarpState,
    pub(crate) with_fg: bool,
    pub(crate) gpu_us: u64,
    pub(crate) age_ms: f32,
    pub(crate) warp_deg: f32,
}

pub(crate) fn overlay_stats() -> Option<OverlayStats> {
    if !active() { return None; }
    Some(OverlayStats {
        state: WarpState::from_u8(STATE.load(Ordering::Relaxed)),
        with_fg: WITH_FG.load(Ordering::Relaxed),
        gpu_us: u64::from(LAST_GPU_US.load(Ordering::Relaxed)),
        age_ms: LAST_AGE_MS_X10.load(Ordering::Relaxed) as f32 / 10.0,
        warp_deg: LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0,

    })
}

/// Live status string for the in-game F10 menu.
pub fn status() -> String {
    if !active() {
        return String::new();
    }
    match WarpState::from_u8(STATE.load(Ordering::Relaxed)) {
        WarpState::MissingDll => return "nvngx_latewarp.dll missing".into(),
        WarpState::NgxFailed => return "NGX failed".into(),
        WarpState::BlockedByFg => return "Blocked by frame generation".into(),
        WarpState::FieldRefused => return "Distortion field refused".into(),
        WarpState::Stretched => return "Disabled for stretched presentation".into(),
        WarpState::CalibratingMouse => return "Calibrating mouse".into(),
        WarpState::Ready => return "NVIDIA Reflex 2 ready".into(),
        WarpState::Active => {}
    }
    let gpu_us = LAST_GPU_US.load(Ordering::Relaxed);
    let age = LAST_AGE_MS_X10.load(Ordering::Relaxed) as f32 / 10.0;
    let deg = LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0;
    let mode_tag = if LAST_USED_MATRIX_BUFFER.load(Ordering::Relaxed) {
        "MatrixBuf"
    } else {
        "Gather"
    };
    let mask_tag = if LAST_USED_WEAPON_MASK.load(Ordering::Relaxed) {
        " + mask"
    } else {
        ""
    };
    if gpu_us > 0 {
        format!("NVIDIA Reflex 2 ({mode_tag}{mask_tag}) | {gpu_us} us GPU | input age {age:.1} ms | {deg:.2} deg")
    } else {
        format!("NVIDIA Reflex 2 ({mode_tag}{mask_tag})")
    }
}

// ============================================================================
// 1. Live Raw Mouse + Controller Input Tracker & Online Camera Calibration
// ============================================================================

/// Fixed-point scale for integrated controller stick units (`sx * dt`, 1e-6 precision).
const STICK_SCALE: f64 = 1_000_000.0;

/// Lock-free packed `(i32, i32)` cumulative raw mouse count totals so the
/// dedicated raw-input thread avoids locking `POSE` when `INPUT_DELAY_MS == 0`.
static LIVE_MOUSE: AtomicU64 = AtomicU64::new(0);

#[inline]
fn pack_mouse(x: i32, y: i32) -> u64 {
    u64::from(x as u32) | (u64::from(y as u32) << 32)
}

#[inline]
fn unpack_mouse_i32(packed: u64) -> (i32, i32) {
    (packed as u32 as i32, (packed >> 32) as u32 as i32)
}

#[inline]
fn unpack_mouse(packed: u64) -> (i64, i64) {
    let (x, y) = unpack_mouse_i32(packed);
    (i64::from(x), i64::from(y))
}

#[inline]
fn add_live_mouse(dx: i32, dy: i32) -> (i64, i64) {
    let prev = LIVE_MOUSE
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |packed| {
            let (x, y) = unpack_mouse_i32(packed);
            Some(pack_mouse(x.wrapping_add(dx), y.wrapping_add(dy)))
        })
        .unwrap_or_else(|p| p);
    let (x, y) = unpack_mouse_i32(prev);
    (i64::from(x.wrapping_add(dx)), i64::from(y.wrapping_add(dy)))
}

#[inline]
fn mouse_delta(now: i64, base: i64) -> f64 {
    f64::from((now as i32).wrapping_sub(base as i32))
}

static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Snapshot of consumed raw mouse + stick totals captured right beside a frame's
/// camera in `dlssfg::dispatched()`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ConsumedInput {
    mouse_ts: u64,
    stick_ts: u64,
    scale: [f64; 2],
    generation: u64,
    first: bool,
    vehicle: bool,
    frame_ns: u64,
    pub(crate) mouse_x: i64,
    pub(crate) mouse_y: i64,
    pub(crate) stick_x: i64,
    pub(crate) stick_y: i64,
}

/// Snapshot both axes and both devices under one lock at viewport capture.
pub(crate) fn snapshot_consumed() -> ConsumedInput {
    if !active() {
        return ConsumedInput::default();
    }
    let tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    ConsumedInput {
        generation: GENERATION.load(Ordering::Acquire),
        first: FIRST_PERSON.load(Ordering::Relaxed),
        vehicle: VEHICLE.load(Ordering::Relaxed),
        frame_ns: now_ns(),
        ..tracker.consumed
    }
}

/// Called from `larp-hle::mouselook`'s dedicated raw-input thread on every `WM_INPUT`
/// mouse motion event while the mouse is captured and look is unlocked.
#[inline]
pub fn record_mouse_counts(dx: i32, dy: i32) {
    if !active() || (dx == 0 && dy == 0) || look_locked() {
        return;
    }
    if INPUT_DELAY_MS_BITS.load(Ordering::Relaxed) == 0 {
        let _ = add_live_mouse(dx, dy);
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let (x, y) = add_live_mouse(dx, dy);
    tracker.push_mouse_history(now_ns(), x, y);
}

pub fn mark_input_consumed(scale: [f32; 2]) {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        tracker.consumed.scale = scale.map(f64::from);
        tracker.consume_mouse(now_ns());
    }
}

pub fn discard_mouse() {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        if tracker.current_mouse() != (tracker.consumed.mouse_x, tracker.consumed.mouse_y) {
            tracker.consume_mouse(now_ns());
            GENERATION.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Called from `larp-hle::mouselook` when `LookInputBlock` locks or unlocks camera look.
#[inline]
pub fn set_look_locked(locked: bool) {
    if BLOCK_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::modules::gameinput` while F10 settings menu or startup hold is active.
#[inline]
pub fn set_menu_locked(locked: bool) {
    if MENU_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::firstperson` when switching between 1st-person and 3rd-person.
#[inline]
pub fn set_first_person(on: bool) {
    FIRST_PERSON.store(on, Ordering::Relaxed);
}

/// Called from `larp-hle::modules::gameinput` whenever a real controller state
/// is polled (`rx`, `ry` in `-1.0..=1.0`, up positive).
pub fn record_stick(rx: f32, ry: f32) {
    if !active() {
        return;
    }
    if look_locked() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        tracker.stick_rx = 0.0;
        tracker.stick_ry = 0.0;
        tracker.stick_last_ts_ns = 0;
        return;
    }
    let ts = now_ns();
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let (sx, sy) = tracker.integrate_stick(ts, rx, ry);
    tracker.consumed.stick_x = sx;
    tracker.consumed.stick_y = sy;
    tracker.consumed.stick_ts = ts;
}

/// Radial deadzone + gentle quadratic curve for analog stick input.
fn stick_curve(rx: f32, ry: f32) -> (f64, f64) {
    const DEADZONE: f64 = 0.12;
    let x = f64::from(rx);
    let y = f64::from(ry);
    let mag = (x * x + y * y).sqrt();
    if mag <= DEADZONE || !mag.is_finite() {
        return (0.0, 0.0);
    }
    let norm = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
    let shaped = norm * (0.45 + 0.55 * norm);
    let scale = shaped / mag;
    (x * scale, y * scale)
}

/// Median-window online axis calibrator with trust gate (ported from
/// `chasmlol/reflex2-framewarp-reshade`).
const CAL_WINDOW: usize = 15;
const CAL_MIN_SAMPLES: usize = 8;
const TRUST_MOST: i32 = 24;
const TRUST_ON: i32 = 10;
const TRUST_CUT: i32 = 3;

#[derive(Clone, Debug)]
pub(crate) struct AxisCalibrator {
    /// Learned radians per input unit (signed: automatically captures axis sign & Y-invert).
    per_unit: f64,
    known: bool,
    window: [f64; CAL_WINDOW],
    count: usize,
    next: usize,
    trust: i32,
    min_delta: f64,
    max_delta: f64,
    min_abs_per_unit: f64,
}

impl AxisCalibrator {
    fn new(min_delta: f64, max_delta: f64, min_abs_per_unit: f64) -> Self {
        Self {
            per_unit: 0.0,
            known: false,
            window: [0.0; CAL_WINDOW],
            count: 0,
            next: 0,
            trust: 0,
            min_delta,
            max_delta,
            min_abs_per_unit,
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn is_trusted(&self) -> bool {
        self.known && self.trust >= TRUST_ON
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn per_unit(&self) -> f64 {
        if self.is_trusted() { self.per_unit } else { 0.0 }
    }

    fn reset(&mut self) {
        *self = Self::new(self.min_delta, self.max_delta, self.min_abs_per_unit);
    }

    fn observe_mouse(&mut self, delta: f64, angle: f64, scale: f64, old: f64) {
        if (delta != 0.0 || self.known) && scale.is_finite() && scale.abs() >= self.min_abs_per_unit
            && (!self.known || (scale - old).abs() > 0.04 * old.abs())
        {
            self.reset();
            self.per_unit = scale;
            self.known = true;
            self.trust = 5;
        }
        self.measure(delta, angle);
    }

    fn weighted_scale(&self) -> f64 {
        if !self.known { return 0.0; }
        let weight = (self.trust as f64 / TRUST_ON as f64).clamp(0.0, 1.0);
        self.per_unit * weight * weight * (3.0 - 2.0 * weight)
    }

    /// Updates calibration from one observed frame transition (`delta` input units
    /// produced `angle` radians of camera rotation).
    pub(crate) fn measure(&mut self, delta: f64, angle: f64) {
        if delta.abs() < 1e-9 {
            // Camera turned on its own (cutscene, auto-center, vehicle, smoothing tail).
            if angle.abs() > 0.01 {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
            return;
        }
        if self.known {
            let told = self.per_unit * delta;
            let off = (angle - told).abs();
            // Tolerance: up to 1.5 units + 20% of predicted turn (allows minor frame jitter
            // while rejecting wrong sensitivity, ADS zoom changes, or heavy 3P lag).
            let tol = (1.5 * self.per_unit.abs()).min(0.0025) + 0.20 * told.abs();
            if off <= tol {
                self.trust = (self.trust + 1).min(TRUST_MOST);
            } else {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
        }
        if delta.abs() < self.min_delta || delta.abs() > self.max_delta {
            return;
        }
        self.window[self.next] = angle / delta;
        self.next = (self.next + 1) % CAL_WINDOW;
        self.count = (self.count + 1).min(CAL_WINDOW);
        if self.count < CAL_MIN_SAMPLES {
            return;
        }
        let mut sorted = [0.0f64; CAL_WINDOW];
        sorted[..self.count].copy_from_slice(&self.window[..self.count]);
        sorted[..self.count].sort_by(f64::total_cmp);
        let middle = sorted[self.count / 2];
        let agree = sorted[..self.count]
            .iter()
            .filter(|&&v| (v - middle).abs() <= 0.15 * middle.abs())
            .count();
        if middle.abs() >= self.min_abs_per_unit && agree * 10 >= self.count * 6 {
            // A smoothed camera can lag input by several frames. Do not let
            // that transient reverse a known mouse axis or amplify it wildly.
            if self.known && self.min_delta >= 1.0 && !(0.15..=3.0).contains(&(middle / self.per_unit)) {
                return;
            }
            self.per_unit = middle;
            self.known = true;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MouseSample {
    ts_ns: u64,
    x: i64,
    y: i64,
}

struct PoseTracker {
    tuning: CameraTuning,
    consumed: ConsumedInput,
    /// Global lock-free packed `(i32, i32)` mouse counter (`None` in unit tests).
    shared_mouse: Option<&'static AtomicU64>,
    live_mouse: (i64, i64),
    /// Cumulative shaped right-stick integral (`sx * dt`, `sy * dt` * `STICK_SCALE`),
    /// accessed strictly under `POSE`.
    live_stick_x: i64,
    live_stick_y: i64,
    correction: [f64; 2],
    orbit: Orbit,
    latest: Option<(View, ConsumedInput)>,
    budget: f64,
    mouse_history: VecDeque<MouseSample>,
    stick_last_ts_ns: u64,
    stick_rx: f32,
    stick_ry: f32,
    /// Online calibrators for raw mouse counts (yaw from dx, pitch from dy).
    mouse_yaw: AxisCalibrator,
    mouse_pitch: AxisCalibrator,
    /// Online calibrators for integrated stick units (`sx*dt`, `sy*dt`).
    stick_yaw: AxisCalibrator,
    stick_pitch: AxisCalibrator,
    /// Previous real rendered camera & its consumed input snapshot.
    prev_view: Option<View>,
    prev_consumed: Option<ConsumedInput>,
}

impl PoseTracker {
    fn new_with_mouse(tuning: CameraTuning, shared_mouse: Option<&'static AtomicU64>) -> Self {
        Self {
            tuning,
            consumed: ConsumedInput::default(),
            shared_mouse,
            live_mouse: (0, 0),
            live_stick_x: 0,
            live_stick_y: 0,
            correction: [0.0; 2],
            orbit: Orbit::default(),
            latest: None,
            budget: 0.7,
            mouse_history: VecDeque::with_capacity(512),
            stick_last_ts_ns: 0,
            stick_rx: 0.0,
            stick_ry: 0.0,
            mouse_yaw: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            mouse_pitch: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            stick_yaw: AxisCalibrator::new(0.004, 1.0, 0.25),
            stick_pitch: AxisCalibrator::new(0.004, 1.0, 0.25),
            prev_view: None,
            prev_consumed: None,
        }
    }

    #[cfg(test)]
    fn new(tuning: CameraTuning) -> Self {
        Self::new_with_mouse(tuning, None)
    }

    #[inline]
    fn current_mouse(&self) -> (i64, i64) {
        match self.shared_mouse {
            Some(m) => unpack_mouse(m.load(Ordering::Acquire)),
            None => self.live_mouse,
        }
    }

    fn consume_mouse(&mut self, ts: u64) {
        (self.consumed.mouse_x, self.consumed.mouse_y) = self.current_mouse();
        self.consumed.mouse_ts = ts;
    }

    fn push_mouse_history(&mut self, ts_ns: u64, x: i64, y: i64) {
        if self.mouse_history.len() >= 512 {
            self.mouse_history.pop_front();
        }
        self.mouse_history.push_back(MouseSample { ts_ns, x, y });
    }

    #[cfg(test)]
    fn push_mouse(&mut self, ts_ns: u64, x: i64, y: i64) {
        self.live_mouse = (x, y);
        if let Some(shared) = self.shared_mouse {
            shared.store(pack_mouse(x as i32, y as i32), Ordering::Release);
        }
        self.push_mouse_history(ts_ns, x, y);
    }

    fn live_mouse_at(&self, target: u64, base: ConsumedInput) -> (i64, i64) {
        self.mouse_history.iter().rev()
            .find(|s| s.ts_ns <= target && s.ts_ns > base.mouse_ts)
            .map_or((base.mouse_x, base.mouse_y), |s| (s.x, s.y))
    }

    fn integrate_stick(&mut self, ts_ns: u64, rx: f32, ry: f32) -> (i64, i64) {
        let prev_ts = self.stick_last_ts_ns;
        self.stick_last_ts_ns = ts_ns;
        let prev_rx = self.stick_rx;
        let prev_ry = self.stick_ry;
        self.stick_rx = rx;
        self.stick_ry = ry;
        if prev_ts == 0 || ts_ns <= prev_ts {
            return (self.live_stick_x, self.live_stick_y);
        }
        let dt = ((ts_ns - prev_ts) as f64 * 1e-9).min(0.05);
        let (sx, sy) = stick_curve(prev_rx, prev_ry);
        let dx = (sx * dt * STICK_SCALE).round() as i64;
        let dy = (sy * dt * STICK_SCALE).round() as i64;
        self.live_stick_x = self.live_stick_x.wrapping_add(dx);
        self.live_stick_y = self.live_stick_y.wrapping_add(dy);
        (self.live_stick_x, self.live_stick_y)
    }

    fn reset_prediction(&mut self) {
        self.orbit = Orbit::default();
        self.correction = [0.0; 2];
        for a in [&mut self.mouse_yaw, &mut self.mouse_pitch, &mut self.stick_yaw, &mut self.stick_pitch] {
            a.reset();
        }
    }

    fn missed_present(&mut self) {
        self.prev_view = None;
        self.prev_consumed = None;
        self.latest = None;
        self.reset_prediction();
    }

    fn predict(&mut self, view: &View, c: ConsumedInput, now: u64, delay: u64, reset: bool) -> Prediction {
        let prev = self.prev_view.zip(self.prev_consumed);
        self.prev_view = Some(*view);
        self.prev_consumed = Some(c);
        let Some((v, p)) = prev else { return Prediction::default() };
        let (yaw, pitch, jump) = observed_camera_delta(&v, view);
        let dt = c.frame_ns.saturating_sub(p.frame_ns);
        if reset || !c.compatible(p) || dt == 0 || dt > 120_000_000
            || yaw.hypot(pitch) > 0.61 || jump > 6.0 || (v.fov - view.fov).abs() > 0.12
            || dot3(axis(&v, 1), axis(view, 1)) < 0.9
        {
            self.reset_prediction();
            return Prediction::default();
        }
        let mouse = [mouse_delta(c.mouse_x, p.mouse_x), mouse_delta(c.mouse_y, p.mouse_y)];
        let stick = [(c.stick_x - p.stick_x) as f64 / STICK_SCALE, (c.stick_y - p.stick_y) as f64 / STICK_SCALE];
        let observed = [yaw, pitch];
        let error = [yaw - self.correction[0], pitch - self.correction[1]];
        if stick == [0.0; 2] {
            self.mouse_yaw.observe_mouse(mouse[0], yaw, c.scale[0], p.scale[0]);
            self.mouse_pitch.observe_mouse(mouse[1], pitch, c.scale[1], p.scale[1]);
        }
        if mouse == [0.0; 2] {
            self.stick_yaw.measure(stick[0], yaw);
            self.stick_pitch.measure(stick[1], pitch);
        }
        let input_turn = mouse != [0.0; 2] || stick != [0.0; 2];
        if !c.first && !c.vehicle {
            self.orbit.observe(&v, view, input_turn);
        }
        // Prefer a newer validated viewport if the render thread has advanced.
        // Its consumed watermark replaces the old one for the residual only.
        let newer = self.latest.filter(|(n, b)| {
            let (x, y, d) = observed_camera_delta(view, n);
            delay == 0 && b.compatible(c) && b.frame_ns > c.frame_ns && b.frame_ns <= now
                && b.frame_ns - c.frame_ns < 55_000_000 && (n.fov - view.fov).abs() < 0.015
                && (b.mouse_x != c.mouse_x || b.mouse_y != c.mouse_y || b.stick_x != c.stick_x || b.stick_y != c.stick_y)
                && x.hypot(y) < 0.15 && d < 0.6 && dot3(axis(n, 1), axis(view, 1)) > 0.99
        });
        let (base, b) = newer.unwrap_or((*view, c));
        let (lx, ly, _) = observed_camera_delta(view, &base);
        let (mx, my) = if delay == 0 { self.current_mouse() } else { self.live_mouse_at(now.saturating_sub(delay), b) };
        let remaining = [mouse_delta(mx, b.mouse_x), mouse_delta(my, b.mouse_y)];
        let mut pad = [(self.consumed.stick_x - b.stick_x) as f64 / STICK_SCALE,
                       (self.consumed.stick_y - b.stick_y) as f64 / STICK_SCALE];
        let elapsed = now.saturating_sub(self.stick_last_ts_ns);
        if self.stick_last_ts_ns != 0 && elapsed < 50_000_000 {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let seconds = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * seconds;
            pad[1] += sy * seconds;
        }
        let use_mouse = remaining != [0.0; 2] || (pad == [0.0; 2]
            && (mouse != [0.0; 2] || (stick == [0.0; 2] && b.mouse_ts >= b.stick_ts)));
        let (axes, units, ts) = if use_mouse {
            ([&self.mouse_yaw, &self.mouse_pitch], remaining, b.mouse_ts)
        } else {
            // Scale both the unconsumed polls and the held stick's extrapolation.
            // The newer viewport's measured pitch (ly) must survive even at zero.
            pad[1] *= self.tuning.stick_pitch;
            ([&self.stick_yaw, &self.stick_pitch], pad, b.stick_ts)
        };
        let mut raw = [lx, ly];
        if ts > 0 && now.saturating_sub(ts) < 100_000_000 {
            for i in 0..2 {
                raw[i] += axes[i].weighted_scale() * units[i];
            }
        }
        // Reduce the spatial budget at longer native frame intervals. Smooth
        // changes to the correction, never the underlying rendered camera.
        let seconds = dt as f64 * 1e-9;
        let response = if c.first { 0.006 } else if c.vehicle { 0.022 } else { 0.013 };
        let alpha = 1.0 - (-seconds / response).exp();
        let time_gain = (0.0167 / seconds).clamp(0.45, 1.0);
        self.budget += (time_gain - self.budget) * 0.2;
        let profile = if c.first { 1.0 } else if c.vehicle { 0.36 } else { 0.68 };
        let zoom = (view.fov as f64 / 0.95).clamp(0.45, 1.0);
        let limit = (f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64).to_radians()
            * profile * self.budget * zoom;
        let goal = radial_clamp(raw, limit);
        for i in 0..2 {
            let old = self.correction[i];
            let weight = if old * goal[i] < 0.0 || goal[i] == 0.0 { alpha.max(0.88) } else { alpha };
            self.correction[i] += (goal[i] - old) * weight;
        }
        let mag = self.correction[0].hypot(self.correction[1]);
        if mag > limit {
            self.correction = self.correction.map(|x| x * limit / mag);
        }
        let trusted = newer.is_some()
            || [&self.mouse_yaw, &self.mouse_pitch, &self.stick_yaw].iter().any(|a| a.weighted_scale() != 0.0)
            || (self.tuning.stick_pitch > 0.0 && self.stick_pitch.weighted_scale() != 0.0);
        // At zero, rotate in place. orbit_view still limits the resulting shift to 5 cm.
        Prediction { turn: self.correction, radius: self.orbit.effective() * self.tuning.orbit, trusted,
            age_ms: if ts == 0 { 0.0 } else { (now.saturating_sub(ts) as f64 * 1e-6).min(100.0) },
            observed, error, raw, newer: newer.is_some() }
    }

    /// Side-effect-free prediction refresh for late-latching `Latewarp.MatrixBuffer`
    /// right before `ExecuteCommandLists`. Never mutates `prev_view`, `prev_consumed`,
    /// or calibrators, and starts from `prev_correction` (the pre-`predict` value)
    /// so smoothing is never applied twice.
    fn sample_prediction(
        &self,
        view: &View,
        c: ConsumedInput,
        now: u64,
        delay: u64,
        dt_ns: u64,
        prev_correction: [f64; 2],
        reset: bool,
    ) -> Prediction {
        if reset || dt_ns == 0 || dt_ns > 120_000_000 {
            return Prediction::default();
        }
        let newer = self.latest.filter(|(n, b)| {
            let (x, y, d) = observed_camera_delta(view, n);
            delay == 0 && b.compatible(c) && b.frame_ns > c.frame_ns && b.frame_ns <= now
                && b.frame_ns - c.frame_ns < 55_000_000 && (n.fov - view.fov).abs() < 0.015
                && (b.mouse_x != c.mouse_x || b.mouse_y != c.mouse_y || b.stick_x != c.stick_x || b.stick_y != c.stick_y)
                && x.hypot(y) < 0.15 && d < 0.6 && dot3(axis(n, 1), axis(view, 1)) > 0.99
        });
        let (base, b) = newer.unwrap_or((*view, c));
        let (lx, ly, _) = observed_camera_delta(view, &base);
        let (mx, my) = if delay == 0 { self.current_mouse() } else { self.live_mouse_at(now.saturating_sub(delay), b) };
        let remaining = [mouse_delta(mx, b.mouse_x), mouse_delta(my, b.mouse_y)];
        let mut pad = [
            (self.consumed.stick_x - b.stick_x) as f64 / STICK_SCALE,
            (self.consumed.stick_y - b.stick_y) as f64 / STICK_SCALE,
        ];
        let elapsed = now.saturating_sub(self.stick_last_ts_ns);
        if self.stick_last_ts_ns != 0 && elapsed < 50_000_000 {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let seconds = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * seconds;
            pad[1] += sy * seconds;
        }
        let use_mouse = remaining != [0.0; 2] || (pad == [0.0; 2] && b.mouse_ts >= b.stick_ts);
        let (axes, units, ts) = if use_mouse {
            ([&self.mouse_yaw, &self.mouse_pitch], remaining, b.mouse_ts)
        } else {
            pad[1] *= self.tuning.stick_pitch;
            ([&self.stick_yaw, &self.stick_pitch], pad, b.stick_ts)
        };
        let mut raw = [lx, ly];
        if ts > 0 && now.saturating_sub(ts) < 100_000_000 {
            for i in 0..2 {
                raw[i] += axes[i].weighted_scale() * units[i];
            }
        }
        let profile = if c.first { 1.0 } else if c.vehicle { 0.36 } else { 0.68 };
        let zoom = (view.fov as f64 / 0.95).clamp(0.45, 1.0);
        let limit = (f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64).to_radians()
            * profile * self.budget * zoom;
        let goal = radial_clamp(raw, limit);
        let seconds = dt_ns as f64 * 1e-9;
        let response = if c.first { 0.006 } else if c.vehicle { 0.022 } else { 0.013 };
        let alpha = 1.0 - (-seconds / response).exp();
        let mut turn = prev_correction;
        for i in 0..2 {
            let old = turn[i];
            let weight = if old * goal[i] < 0.0 || goal[i] == 0.0 { alpha.max(0.88) } else { alpha };
            turn[i] += (goal[i] - old) * weight;
        }
        let mag = turn[0].hypot(turn[1]);
        if mag > limit {
            turn = turn.map(|x| x * limit / mag);
        }
        let trusted = newer.is_some()
            || [&self.mouse_yaw, &self.mouse_pitch, &self.stick_yaw].iter().any(|a| a.weighted_scale() != 0.0)
            || (self.tuning.stick_pitch > 0.0 && self.stick_pitch.weighted_scale() != 0.0);
        Prediction {
            turn,
            radius: self.orbit.effective() * self.tuning.orbit,
            trusted,
            age_ms: if ts == 0 { 0.0 } else { (now.saturating_sub(ts) as f64 * 1e-6).min(100.0) },
            observed: [0.0; 2],
            error: [0.0; 2],
            raw,
            newer: newer.is_some(),
        }
    }
}

impl ConsumedInput {
    fn compatible(self, other: Self) -> bool {
        self.generation == other.generation && self.first == other.first && self.vehicle == other.vehicle
    }
}

pub(crate) fn publish_view(view: Option<View>, c: ConsumedInput) {
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    tracker.latest = view.map(|v| (v, c));
}

/// A submitted miss reached presentation. An abandoned recording or an
/// earlier miss superseded on the same present does not take this path.
pub(crate) fn missed_present() {
    mark_state(WarpState::Ready);
    POSE.lock().unwrap_or_else(|e| e.into_inner()).missed_present();
}

#[derive(Default)]
struct Prediction {
    turn: [f64; 2],
    radius: f64,
    age_ms: f64,
    trusted: bool,
    observed: [f64; 2],
    error: [f64; 2],
    raw: [f64; 2],
    newer: bool,
}

fn radial_clamp(turn: [f64; 2], limit: f64) -> [f64; 2] {
    let mag = turn[0].hypot(turn[1]);
    if !mag.is_finite() || mag < 1e-10 { return [0.0; 2]; }
    turn.map(|x| x * soft_clamp(mag, limit) / mag)
}

fn axis(v: &View, row: usize) -> [f64; 3] {
    std::array::from_fn(|i| v.to_world[row][i])
}

// For an orbit around a fixed pivot, position = pivot + radius * camera_back.
// Reject poorly explained translation and inconsistent radius estimates.
#[derive(Default)]
struct Orbit {
    radius: f64,
    confidence: f64,
}

impl Orbit {
    fn observe(&mut self, prev: &View, cur: &View, driven: bool) {
        let back = std::array::from_fn(|i| cur.to_world[2][i] - prev.to_world[2][i]);
        let moved = std::array::from_fn(|i| cur.to_world[3][i] - prev.to_world[3][i]);
        let angle_sq = dot3(back, back);
        if !driven || angle_sq < 0.003_f64.powi(2) {
            if dot3(moved, moved) > 0.0004 { self.confidence *= 0.65; }
            return;
        }
        let r = dot3(moved, back) / angle_sq;
        let residual = std::array::from_fn(|i| moved[i] - r * back[i]);
        if !(0.45..=6.0).contains(&r) || dot3(residual, residual) > 0.12 * dot3(moved, moved) {
            self.confidence *= 0.55;
        } else if self.confidence < 0.05 {
            self.radius = r;
            self.confidence = 0.1;
        } else if (r - self.radius).abs() > 0.35 * self.radius {
            self.confidence *= 0.5;
        } else {
            self.radius += (r - self.radius) * 0.18;
            self.confidence = (self.confidence + 0.14).min(1.0);
        }
    }

    fn effective(&self) -> f64 {
        self.radius * ((self.confidence - 0.25) / 0.75).clamp(0.0, 1.0)
    }
}

static POSE: LazyPose = LazyPose::new();

struct LazyPose(OnceLock<Mutex<PoseTracker>>);
impl LazyPose {
    const fn new() -> Self {
        Self(OnceLock::new())
    }
    fn get(&self) -> &Mutex<PoseTracker> {
        self.0.get_or_init(|| Mutex::new(PoseTracker::new_with_mouse(*camera_tuning(), Some(&LIVE_MOUSE))))
    }
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, PoseTracker>> {
        self.get().lock()
    }

}

// ============================================================================
// 2. Camera Geometry & Matrix Helpers
// ============================================================================

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Rodrigues rotation of `v` around unit axis `k` by `angle` radians.
fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Soft-knee clamp so fast flicks saturate smoothly below `limit`.
#[inline]
pub(crate) fn soft_clamp(x: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = limit * 0.75;
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let span = limit - knee;
        let out = knee + span * (excess / (excess + span));
        out.copysign(x)
    }
}

/// Yaw around world Z and pitch from elevation, matching orbit_view.
pub(crate) fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = [-prev.to_world[2][0], -prev.to_world[2][1], -prev.to_world[2][2]];
    let f_cur = axis(cur, 2).map(|x| -x);
    let dyaw = (f_prev[1] * f_cur[0] - f_prev[0] * f_cur[1])
        .atan2(f_prev[0] * f_cur[0] + f_prev[1] * f_cur[1]);
    let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
    let dpitch = elevation(f_cur) - elevation(f_prev);
    let dx = cur.to_world[3][0] - prev.to_world[3][0];
    let dy = cur.to_world[3][1] - prev.to_world[3][1];
    let dz = cur.to_world[3][2] - prev.to_world[3][2];
    (dyaw, dpitch, (dx * dx + dy * dy + dz * dz).sqrt())
}

/// Builds a target [`View`] rotated from `rendered` by `(yaw_right_rad, pitch_up_rad)`.
#[cfg(test)]
fn build_target_view(rendered: &View, yaw: f64, pitch: f64) -> View {
    orbit_view(rendered, yaw, pitch, 0.0)
}

fn orbit_view(rendered: &View, yaw_right_rad: f64, pitch_up_rad: f64, radius: f64) -> View {
    let right0 = [rendered.to_world[0][0], rendered.to_world[0][1], rendered.to_world[0][2]];
    let back0 = [rendered.to_world[2][0], rendered.to_world[2][1], rendered.to_world[2][2]];
    let fwd0 = [-back0[0], -back0[1], -back0[2]];
    let pos0 = [rendered.to_world[3][0], rendered.to_world[3][1], rendered.to_world[3][2]];

    let w_up = [0.0, 0.0, 1.0]; // Z-up even at steep pitch.
    let yaw_angle = -yaw_right_rad;
    let right1 = norm3(rotate_axis(right0, w_up, yaw_angle));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, yaw_angle));

    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    const MAX_PITCH: f64 = 1.48;
    let bound = MAX_PITCH.max(cur_pitch.abs());
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-bound, bound) - cur_pitch;

    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = [-fwd2[0], -fwd2[1], -fwd2[2]];

    // Keep the inferred pivot stationary. Bound translation at 5 cm even
    // if a noisy radius estimate coincides with a fast turn.
    let shift = std::array::from_fn(|i| radius * (back2[i] - back0[i]));
    let gain = 0.05 / dot3(shift, shift).sqrt().max(0.05);
    let pos0 = std::array::from_fn(|i| pos0[i] + gain * shift[i]);
    let to_world = [
        [right2[0], right2[1], right2[2], 0.0],
        [up2[0], up2[1], up2[2], 0.0],
        [back2[0], back2[1], back2[2], 0.0],
        [pos0[0], pos0[1], pos0[2], 1.0],
    ];
    let from_world = [
        [right2[0], up2[0], back2[0], 0.0],
        [right2[1], up2[1], back2[1], 0.0],
        [right2[2], up2[2], back2[2], 0.0],
        [-dot3(pos0, right2), -dot3(pos0, up2), -dot3(pos0, back2), 1.0],
    ];
    View {
        to_world,
        from_world,
        to_clip: rendered.to_clip,
        from_clip: rendered.from_clip,
        near: rendered.near,
        far: rendered.far,
        fov: rendered.fov,
        aspect: rendered.aspect,
    }
}

#[inline]
fn to_f32_16(m: &[[f64; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[r][c] as f32;
        }
    }
    out
}

// ============================================================================
// 3. NVIDIA Reflex 2 (`nvngx_latewarp.dll`) Discovery & Direct NGX Backend
// ============================================================================

/// Searches standard NeoVI and NVIDIA NGX folders for `nvngx_latewarp.dll`.
pub fn latewarp_dll_path() -> Option<PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["LARP_LATEWARP_PATH", "LARP_DLSS_PATH", "LARP_STREAMLINE_DIR"] {
                if let Ok(val) = std::env::var(var) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        candidates.push(PathBuf::from(trimmed));
                    }
                }
            }
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                candidates.push(dir.to_path_buf());
                candidates.push(dir.join("dlss"));
                candidates.push(dir.join("streamline"));
            }
            for dir in &candidates {
                let dll = dir.join("nvngx_latewarp.dll");
                if dll.is_file() {
                    return Some(dll);
                }
            }
            let ota_root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models\latewarp");
            if let Some(found) = find_file_recursive(ota_root, "nvngx_latewarp.dll", 4) {
                return Some(found);
            }
            None
        })
        .clone()
}

fn find_file_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target))
        {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_file_recursive(&p, target, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

/// Directory containing `nvngx_latewarp.dll`, used by `dlss::prepare` to add it
/// to NGX's `CommonInfo.PathListInfo`.
pub(crate) fn latewarp_search_dir() -> Option<String> {
    latewarp_dll_path().and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
}

struct NgxLatewarpState {
    params: *mut crate::dlss::Params,
    handle: *mut c_void,
    width: u32,
    height: u32,
    frame_id: u32,
    /// Stable storage for the 4 camera matrices passed by pointer to NGX Evaluate.
    mats: [[f32; 16]; 4],
    failed: bool,
}

// SAFETY: Accessed strictly under `ENGINE` mutex and `dlss::lock()`.
unsafe impl Send for NgxLatewarpState {}

impl NgxLatewarpState {
    fn new() -> Option<Self> {
        if latewarp_dll_path().is_none() {
            return None;
        }
        let ngx = crate::dlss::ngx()?;
        let _guard = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: NGX core export, writes valid parameter block pointer.
        let r = unsafe { (ngx.allocate)(&mut params) };
        if !crate::dlss::succeeded(r) || params.is_null() {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): AllocateParameters failed"
            );
            return None;
        }
        tracing::info!(
            dll = %latewarp_dll_path().unwrap_or_default().display(),
            "frame warp: NVIDIA Reflex 2 NGX backend initialized (feature 15, 4-matrix gather path)"
        );
        Some(Self {
            params,
            handle: std::ptr::null_mut(),
            width: 0,
            height: 0,
            frame_id: 0,
            mats: [[0.0; 16]; 4],
            failed: false,
        })
    }

    fn release_feature(&mut self) {
        if !self.handle.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: handle created by `ngx.create`.
            unsafe { (ngx.release)(self.handle) };
        }
        self.handle = std::ptr::null_mut();
        self.width = 0;
        self.height = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        target: &View,
        rendered: &View,
        matrix_buffer: Option<&ID3D12Resource>,
        no_warp_mask: Option<(&ID3D12Resource, [u32; 2])>,
    ) -> bool {
        if self.failed {
            return false;
        }
        let Some(ngx) = crate::dlss::ngx() else {
            self.failed = true;
            return false;
        };
        let _guard = crate::dlss::lock();
        let map = crate::dlss::Map {
            params: self.params,
            layout: ngx.layout,
        };

        if self.handle.is_null() || self.width != out_size[0] || self.height != out_size[1] {
            if !self.handle.is_null() {
                // SAFETY: caller ensures GPU idle on resize.
                unsafe { (ngx.release)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: valid command list, feature ID 15, live params.
            let r = unsafe {
                (ngx.create)(list.as_raw(), NGX_FEATURE_LATEWARP, self.params, &mut handle)
            };
            if !crate::dlss::succeeded(r) || handle.is_null() {
                tracing::warn!(
                    result = format_args!("{r:#x}"),
                    width = out_size[0],
                    height = out_size[1],
                    "frame warp (Reflex 2): CreateFeature(15) failed"
                );
                self.failed = true;
                return false;
            }
            self.handle = handle;
            self.width = out_size[0];
            self.height = out_size[1];
            tracing::info!(
                width = out_size[0],
                height = out_size[1],
                "frame warp (Reflex 2): NGX feature 15 created"
            );
        }

        // Populate either the 128-byte GPU `Latewarp.MatrixBuffer` (dereferenced
        // at GPU execution time, refreshed just before `ExecuteCommandLists`)
        // or the 4 row-major CPU camera matrices (selects Kernel D clean gather
        // when rotation < 2.0 deg). Note: `nvngx_latewarp.dll` v310.7.0 does
        // not read `MotionVectors` or `FrameID` in any kernel (see
        // `chasmlol/reflex2-warp-lab` docs/FINDINGS.md).
        map.set_resource(c"Latewarp.HudlessColor", hudless.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(
            c"Latewarp.NoWarpMask",
            no_warp_mask.map_or(std::ptr::null_mut(), |(r, _)| r.as_raw()),
        );
        if let Some(buf) = matrix_buffer {
            map.set_resource(c"Latewarp.MatrixBuffer", buf.as_raw());
            map.set_pointer(c"Latewarp.WorldToViewMatrix", std::ptr::null());
            map.set_pointer(c"Latewarp.ViewToClipMatrix", std::ptr::null());
            map.set_pointer(c"Latewarp.PrevRenderedWorldToViewMatrix", std::ptr::null());
            map.set_pointer(c"Latewarp.PrevRenderedViewToClipMatrix", std::ptr::null());
        } else {
            map.set_resource(c"Latewarp.MatrixBuffer", std::ptr::null_mut());
            self.mats[0] = to_f32_16(&target.from_world);
            self.mats[1] = to_f32_16(&target.to_clip);
            self.mats[2] = to_f32_16(&rendered.from_world);
            self.mats[3] = to_f32_16(&rendered.to_clip);
            map.set_pointer(c"Latewarp.WorldToViewMatrix", self.mats[0].as_ptr().cast());
            map.set_pointer(c"Latewarp.ViewToClipMatrix", self.mats[1].as_ptr().cast());
            map.set_pointer(
                c"Latewarp.PrevRenderedWorldToViewMatrix",
                self.mats[2].as_ptr().cast(),
            );
            map.set_pointer(
                c"Latewarp.PrevRenderedViewToClipMatrix",
                self.mats[3].as_ptr().cast(),
            );
        }

        let set_rect = |bx: &std::ffi::CStr,
                        by: &std::ffi::CStr,
                        bw: &std::ffi::CStr,
                        bh: &std::ffi::CStr,
                        w: u32,
                        h: u32| {
            map.set_u32(bx, 0);
            map.set_u32(by, 0);
            map.set_u32(bw, w);
            map.set_u32(bh, h);
        };
        set_rect(
            c"Latewarp.HudlessColor.Subrect.Base.X",
            c"Latewarp.HudlessColor.Subrect.Base.Y",
            c"Latewarp.HudlessColor.Subrect.Width",
            c"Latewarp.HudlessColor.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Output.Subrect.Base.X",
            c"Latewarp.Output.Subrect.Base.Y",
            c"Latewarp.Output.Subrect.Width",
            c"Latewarp.Output.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Depth.Subrect.Base.X",
            c"Latewarp.Depth.Subrect.Base.Y",
            c"Latewarp.Depth.Subrect.Width",
            c"Latewarp.Depth.Subrect.Height",
            depth_size[0],
            depth_size[1],
        );
        let mask_sz = no_warp_mask.map_or([0, 0], |(_, s)| s);
        set_rect(
            c"Latewarp.NoWarpMask.Subrect.Base.X",
            c"Latewarp.NoWarpMask.Subrect.Base.Y",
            c"Latewarp.NoWarpMask.Subrect.Width",
            c"Latewarp.NoWarpMask.Subrect.Height",
            mask_sz[0],
            mask_sz[1],
        );

        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);

        // SAFETY: inputs in NON_PIXEL_SHADER_RESOURCE, output in UNORDERED_ACCESS,
        // `self.mats` lives throughout the evaluate call.
        let r = unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        if !crate::dlss::succeeded(r) {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): EvaluateFeature failed"
            );
            self.failed = true;
            return false;
        }
        true
    }
}

impl Drop for NgxLatewarpState {
    fn drop(&mut self) {
        self.release_feature();
        if !self.params.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: params allocated by `ngx.allocate`.
            unsafe { (ngx.destroy)(self.params) };
        }
    }
}

// ============================================================================
// 4. GPU Timestamp Timer & Frame Warp Engine
// ============================================================================

struct GpuTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    ptr: *const u64,
    freq: u64,
    /// Weak handle to the `WarpWork::timer_token` held until the submission's
    /// GPU fence passes so timestamps are never read or overwritten while in flight.
    pending: Option<Weak<()>>,
}

// SAFETY: accessed strictly under `ENGINE` mutex.
unsafe impl Send for GpuTimer {}

impl GpuTimer {
    fn new(host: &Host) -> Option<Self> {
        let freq = host.graphics_timestamp_frequency()?;
        let qdesc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 2,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid device & query heap desc.
        unsafe { host.device.CreateQueryHeap(&qdesc, &mut heap) }.ok()?;
        let heap = heap?;
        let rheap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let rdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation & persistent map.
        unsafe {
            host.device.CreateCommittedResource(
                &rheap,
                D3D12_HEAP_FLAG_NONE,
                &rdesc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
        }
        .ok()?;
        let readback = readback?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: 16 };
        // SAFETY: persistent readback mapping.
        unsafe { readback.Map(0, Some(&range), Some(&mut ptr)) }.ok()?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &rheap, &readback);
        Some(Self {
            heap,
            readback,
            ptr: ptr.cast::<u64>(),
            freq,
            pending: None,
        })
    }

    fn idle(&self) -> bool {
        self.pending.is_none()
    }

    fn reap_last_us(&mut self) -> Option<u32> {
        let weak = self.pending.as_ref()?;
        if weak.strong_count() > 0 {
            return None;
        }
        // Synchronize with the fence-gated Arc::drop of `WarpWork::timer_token`.
        std::sync::atomic::fence(Ordering::Acquire);
        self.pending = None;
        if self.freq == 0 {
            return None;
        }
        // SAFETY: mapped readback buffer holds 2 u64 timestamps from a completed resolve.
        let (t0, t1) = unsafe { (self.ptr.read_volatile(), self.ptr.add(1).read_volatile()) };
        if t1 > t0 {
            let us = ((t1 - t0) as f64 * 1_000_000.0 / self.freq as f64).round() as u32;
            (us <= 50_000).then_some(us)
        } else {
            None
        }
    }

    unsafe fn begin(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        }
    }

    unsafe fn end(&mut self, list: &ID3D12GraphicsCommandList, token: Weak<()>) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(
                &self.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                2,
                &self.readback,
                0,
            );
        }
        self.pending = Some(token);
    }
}

/// 128-byte `[M, invM]` payload for `Latewarp.MatrixBuffer` (row-major f32):
/// `M = inv(VP_target) * VP_rendered` (`target.clip_to_clip_of(rendered)`),
/// `invM = inv(VP_rendered) * VP_target` (`rendered.clip_to_clip_of(target)`).
/// Non-finite entries fall back to `[IDENTITY, IDENTITY]` (safe no-op warp).
const IDENTITY_F32: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
];

fn matrix_pair(target: &View, rendered: &View) -> [f32; 32] {
    let m = to_f32_16(&target.clip_to_clip_of(rendered));
    let inv_m = to_f32_16(&rendered.clip_to_clip_of(target));
    if !m.iter().all(|v| v.is_finite()) || !inv_m.iter().all(|v| v.is_finite()) {
        let mut out = [0.0; 32];
        out[..16].copy_from_slice(&IDENTITY_F32);
        out[16..].copy_from_slice(&IDENTITY_F32);
        return out;
    }
    let mut out = [0.0; 32];
    out[..16].copy_from_slice(&m);
    out[16..].copy_from_slice(&inv_m);
    out
}

fn scale_view_fov(view: &View, scale: [f64; 2]) -> View {
    let mut wide = *view;
    for i in 0..2 {
        for j in 0..4 {
            wide.to_clip[j][i] *= scale[i];
            wide.from_clip[i][j] /= scale[i];
        }
    }
    wide
}

struct MatrixSlot {
    resource: ID3D12Resource,
    ptr: *mut f32,
}

// SAFETY: `resource` is a persistently mapped 256-byte upload buffer; each slot
// is exclusively owned for writes while `Arc::strong_count == 1` (ring allocation)
// or by the single thread refreshing it before `ExecuteCommandLists`.
unsafe impl Send for MatrixSlot {}
unsafe impl Sync for MatrixSlot {}

impl MatrixSlot {
    fn new(device: &ID3D12Device) -> Option<Self> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: 256-byte upload buffer resting in GENERIC_READ.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut resource,
                )
                .ok()?;
        }
        let resource = resource?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let read_range = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: write-only persistent CPU mapping of the 256-byte upload resource.
        unsafe { resource.Map(0, Some(&read_range), Some(&mut ptr)) }.ok()?;
        crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &resource);
        let slot = Self { resource, ptr: ptr.cast::<f32>() };
        let mut id = [0.0; 32];
        id[..16].copy_from_slice(&IDENTITY_F32);
        id[16..].copy_from_slice(&IDENTITY_F32);
        slot.write(&id);
        Some(slot)
    }

    fn write(&self, data: &[f32; 32]) {
        // SAFETY: `ptr` points to a persistently mapped 256-byte upload buffer (128 bytes written).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr, 32);
        }
    }
}

#[derive(Default)]
struct MatrixRing {
    slots: Vec<Arc<MatrixSlot>>,
}

impl MatrixRing {
    fn acquire(&mut self, device: &ID3D12Device) -> Option<Arc<MatrixSlot>> {
        if let Some(slot) = self.slots.iter().find(|s| Arc::strong_count(s) == 1) {
            return Some(slot.clone());
        }
        if self.slots.len() >= 8 {
            return None;
        }
        let slot = Arc::new(MatrixSlot::new(device)?);
        self.slots.push(slot.clone());
        Some(slot)
    }
}

/// Smoothly ramps tiny frame-warp turns across `0.002..=0.02` deg so slow
/// pans do not snap visibly across a hard threshold while still skipping GPU
/// work when the camera is stationary.
const TURN_MIN_DEG: f64 = 0.002;
const TURN_FULL_DEG: f64 = 0.02;

fn warp_turn_fade(turn: [f64; 2]) -> Option<([f64; 2], f64)> {
    let deg = turn[0].hypot(turn[1]).to_degrees();
    if !deg.is_finite() || deg <= TURN_MIN_DEG {
        return None;
    }
    if deg >= TURN_FULL_DEG {
        return Some((turn, deg));
    }
    let t = (deg - TURN_MIN_DEG) / (TURN_FULL_DEG - TURN_MIN_DEG);
    let w = t * t * (3.0 - 2.0 * t);
    Some(([turn[0] * w, turn[1] * w], deg * w))
}

/// Refreshes a recorded `Latewarp.MatrixBuffer` right before `ExecuteCommandLists`
/// so the GPU executes the warp with the freshest mouse/stick orientation.
pub(crate) struct PendingMatrix {
    slot: Arc<MatrixSlot>,
    rendered: View,
    consumed: ConsumedInput,
    dt_ns: u64,
    prev_correction: [f64; 2],
    radius: f64,
    delay_ns: u64,
    reset: bool,
    fov_scale: Option<[f64; 2]>,
}

impl PendingMatrix {
    pub(crate) fn refresh(&self) {
        if mode() == Mode::Off || self.reset {
            return;
        }
        let now = now_ns();
        let pred = {
            let tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
            let reset = look_locked()
                || self.consumed.generation != GENERATION.load(Ordering::Acquire)
                || self.consumed.first != FIRST_PERSON.load(Ordering::Relaxed)
                || self.consumed.vehicle != VEHICLE.load(Ordering::Relaxed);
            tracker.sample_prediction(
                &self.rendered,
                self.consumed,
                now,
                self.delay_ns,
                self.dt_ns,
                self.prev_correction,
                reset,
            )
        };
        let (turn, turn_deg) = warp_turn_fade(pred.turn).unwrap_or(([0.0; 2], 0.0));
        let target = orbit_view(&self.rendered, turn[0], turn[1], self.radius);
        let (t, r) = match self.fov_scale {
            Some(scale) => (scale_view_fov(&target, scale), scale_view_fov(&self.rendered, scale)),
            None => (target, self.rendered),
        };
        self.slot.write(&matrix_pair(&t, &r));
        LAST_AGE_MS_X10.store((pred.age_ms * 10.0).round() as u32, Ordering::Relaxed);
        LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);
    }
}

thread_local! {
    static PENDING_MATRIX: std::cell::RefCell<Option<PendingMatrix>> = const { std::cell::RefCell::new(None) };
}

/// Retires idle Frame Warp allocations on the presenter thread once `Mode::Off`
/// is active and every submitted `WarpWork` fence guard has dropped.
fn cleanup_if_idle() {
    let Some(engine) = ENGINE.get() else {
        PENDING_NGX_RESET.store(false, Ordering::Release);
        NEEDS_CLEANUP.store(false, Ordering::Release);
        return;
    };
    let retired = {
        let Ok(mut eng) = engine.lock() else {
            return;
        };
        if MODE.load(Ordering::Acquire) != Mode::Off as u8 {
            return;
        }
        let (fully_cleaned, done) = eng.release_if_idle();
        if fully_cleaned {
            PENDING_NGX_RESET.store(false, Ordering::Release);
            NEEDS_CLEANUP.store(false, Ordering::Release);
        }
        done
    };
    drop(retired);
}

/// Refreshes and clears the calling thread's pending `Latewarp.MatrixBuffer`
/// immediately before `ExecuteCommandLists`. Safe no-op when unset.
pub(crate) fn refresh_pending_matrix() {
    let pending = PENDING_MATRIX.with(|cell| cell.borrow_mut().take());
    if let Some(p) = pending {
        p.refresh();
    }
    if NEEDS_CLEANUP.load(Ordering::Acquire) && MODE.load(Ordering::Acquire) == Mode::Off as u8 {
        cleanup_if_idle();
    }
}

/// Drops any queued `PendingMatrix` without running a refresh (used when list
/// recording/closing fails before submission).
pub(crate) fn clear_pending_matrix() {
    PENDING_MATRIX.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// Inputs captured from `dlssfg` for a single presenting frame.
pub(crate) struct WarpFrameInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) depth_size: [u32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reset: bool,
    pub(crate) view: View,
    pub(crate) consumed: ConsumedInput,
    /// Keeps the `dlssfg` `COPIES` slot alive until the command list finishes.
    pub(crate) hold: Box<dyn std::any::Any + Send>,
}

/// Keep even a rejected warp's recorded resources until this list completes.
#[derive(Default)]
pub(crate) struct WarpWork {
    pub(crate) output: Option<ID3D12Resource>,
    /// When `true` on `WarpPath::Direct` with `edge_pad() > 0`, `record_warp`
    /// returns margin's padded `targets.out` directly in `COPY_SOURCE` with
    /// [`Self::src_box`] set, skipping `eng.output` and 4 barriers. Caller must
    /// copy via `CopyTextureRegion` using `src_box` when `Some`. Defaults `false`
    /// so callers that always `CopyResource` remain safe.
    pub(crate) allow_direct_crop: bool,
    pub(crate) src_box: Option<D3D12_BOX>,
    margin: Option<margin::Hold>,
    mask: Option<mask::Hold>,
    matrix_slot: Option<Arc<MatrixSlot>>,
    fence_token: Option<Arc<()>>,
    timer_token: Option<Arc<()>>,
}

struct FrameWarpEngine {
    margin: margin::Margin,
    mask: mask::WeaponMask,
    matrices: MatrixRing,
    ngx: Option<NgxLatewarpState>,
    ngx_tried: bool,
    output: Option<ID3D12Resource>,
    out_size: [u32; 2],
    out_fmt: DXGI_FORMAT,
    timer: Option<GpuTimer>,
    frame_counter: u64,
    last_log: Option<Instant>,
    in_flight: Arc<()>,
    retiring: Vec<(Weak<()>, Box<dyn std::any::Any + Send>)>,
}

// SAFETY: Accessed strictly under `ENGINE` mutex.
unsafe impl Send for FrameWarpEngine {}

impl FrameWarpEngine {
    fn new() -> Self {
        Self {
            margin: margin::Margin::default(),
            mask: mask::WeaponMask::default(),
            matrices: MatrixRing::default(),
            ngx: None,
            ngx_tried: false,
            output: None,
            out_size: [0, 0],
            out_fmt: DXGI_FORMAT_UNKNOWN,
            timer: None,
            frame_counter: 0,
            last_log: None,
            in_flight: Arc::new(()),
            retiring: Vec::new(),
        }
    }

    /// Moves `value` behind the current `in_flight` epoch token so it is only
    /// dropped after every `WarpWork` recorded before this call has completed
    /// its GPU fence and dropped.
    fn retire_value(&mut self, value: Box<dyn std::any::Any + Send>) {
        if Arc::strong_count(&self.in_flight) == 1 {
            self.retiring.push((Weak::new(), value));
            return;
        }
        let prev = std::mem::replace(&mut self.in_flight, Arc::new(()));
        self.retiring.push((Arc::downgrade(&prev), value));
    }

    /// Drains retired objects whose `WarpWork` epoch has finished. The caller
    /// must drop the returned `Vec` after releasing `ENGINE`.
    fn take_finished_retiring(&mut self) -> Vec<Box<dyn std::any::Any + Send>> {
        let mut done = Vec::new();
        let mut i = 0;
        while i < self.retiring.len() {
            if self.retiring[i].0.strong_count() == 0 {
                done.push(self.retiring.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
        done
    }

    /// Releases idle Frame Warp allocations once no `WarpWork` remains live on
    /// either the direct `host::present` or `dlssfg::Presenting` fence.
    /// Returns `(fully_cleaned, to_drop_outside_lock)`.
    fn release_if_idle(&mut self) -> (bool, Vec<Box<dyn std::any::Any + Send>>) {
        let mut done = self.take_finished_retiring();
        if Arc::strong_count(&self.in_flight) > 1 {
            return (false, done);
        }
        self.margin.before_resize();
        self.mask.before_resize();
        if let Some(ngx) = self.ngx.take() {
            done.push(Box::new(ngx));
        }
        self.ngx_tried = false;
        if let Some(output) = self.output.take() {
            done.push(Box::new(output));
        }
        self.out_size = [0, 0];
        self.out_fmt = DXGI_FORMAT_UNKNOWN;
        let matrices = std::mem::take(&mut self.matrices.slots);
        if !matrices.is_empty() {
            done.push(Box::new(matrices));
        }
        if let Some(timer) = self.timer.take() {
            done.push(Box::new(timer));
        }
        (self.retiring.is_empty(), done)
    }

    fn ensure_output(&mut self, device: &ID3D12Device, size: [u32; 2], fmt: DXGI_FORMAT) -> bool {
        if self.output.is_some() && self.out_size == size && self.out_fmt == fmt {
            return true;
        }
        self.output = None;
        let uav_fmt = uav_compatible_format(fmt);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: uav_fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain UAV-capable default-heap texture creation.
        if unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                None,
                &mut out,
            )
        }
        .is_err()
        {
            return false;
        }
        let Some(out) = out else {
            return false;
        };
        crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &out);
        self.output = Some(out);
        self.out_size = size;
        self.out_fmt = fmt;
        true
    }

    fn before_resize(&mut self) {
        self.margin.before_resize();
        self.mask.before_resize();
        if let Some(ref mut ngx) = self.ngx {
            ngx.release_feature();
        }
        self.output = None;
        self.out_size = [0, 0];
    }
}

static ENGINE: OnceLock<Mutex<FrameWarpEngine>> = OnceLock::new();

/// Releases resolution-dependent Frame Warp textures before swapchain resize.
pub(crate) fn before_resize() {
    // A previously active engine can still own the old size after a toggle.
    if let Some(engine) = ENGINE.get() && let Ok(mut eng) = engine.lock() {
        eng.before_resize();
    }
}

fn uav_compatible_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

fn transition(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Records NVIDIA Reflex 2 Frame Warp on `list`, warping the HUDless 3D scene
/// (original layouts restored on exit) into a UAV output
/// texture left in `COPY_SOURCE` for the caller to copy to the swapchain back
/// buffer before HUD/UI compositing. Only a returned target view authorizes
/// using work.output. Retain work through the submission fence on all paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_warp(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    shown: &crate::resource::HostTexture,
    out_size: [u32; 2],
    color_fmt: DXGI_FORMAT,
    inputs: &WarpFrameInputs,
    path: WarpPath,
    work: &mut WarpWork,
) -> Option<View> {
    PENDING_MATRIX.with(|cell| {
        *cell.borrow_mut() = None;
    });
    if mode() == Mode::Off {
        return None;
    }
    mark_state(WarpState::Ready);
    if path != WarpPath::Direct && !WITH_FG.load(Ordering::Relaxed) {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let now = now_ns();
    let delay_ns =
        (f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)) as f64 * 1_000_000.0) as u64;

    let c = inputs.consumed;
    let (pred, dt_ns, prev_correction) = {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        let dt_ns = tracker.prev_consumed.map_or(0, |p| c.frame_ns.saturating_sub(p.frame_ns));
        let prev_correction = tracker.correction;
        let reset = inputs.reset || look_locked() || c.generation != GENERATION.load(Ordering::Acquire)
            || c.first != FIRST_PERSON.load(Ordering::Relaxed) || c.vehicle != VEHICLE.load(Ordering::Relaxed);
        (tracker.predict(&inputs.view, c, now, delay_ns, reset), dt_ns, prev_correction)
    };
    TRUSTED_NOW.store(pred.trusted, Ordering::Relaxed);
    let age_ms = pred.age_ms;
    LAST_AGE_MS_X10.store((age_ms * 10.0).round() as u32, Ordering::Relaxed);
    let faded = warp_turn_fade(pred.turn);
    let ([dyaw, dpitch], turn_deg) = faded.unwrap_or(([0.0; 2], 0.0));
    LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);
    if TRACE.load(Ordering::Relaxed) {
        tracing::info!(frame_ns = c.frame_ns, mouse_ns = c.mouse_ts, pad_ns = c.stick_ts,
            first = c.first, vehicle = c.vehicle, observed = ?pred.observed, raw = ?pred.raw,
            applied = ?[dyaw, dpitch], next_frame_residual = ?pred.error, radius = path.radius(pred.radius),
            newer = pred.newer, age_ms, "frame warp: camera trace (radians)");
    }

    if faded.is_none() {
        if !pred.trusted && c.mouse_ts > c.stick_ts && now.saturating_sub(c.mouse_ts) < 100_000_000 {
            mark_state(WarpState::CalibratingMouse);
        }
        return None;
    }

    let _retired: Vec<Box<dyn std::any::Any + Send>>;
    let mut eng = ENGINE.get_or_init(|| Mutex::new(FrameWarpEngine::new())).lock().unwrap_or_else(|e| e.into_inner());
    if MODE.load(Ordering::Acquire) == Mode::Off as u8 {
        return None;
    }
    if PENDING_NGX_RESET.swap(false, Ordering::AcqRel)
        && eng.ngx.as_ref().is_none_or(|n| n.failed)
    {
        if let Some(failed_ngx) = eng.ngx.take() {
            eng.retire_value(Box::new(failed_ngx));
        }
        eng.ngx_tried = false;
    }
    _retired = eng.take_finished_retiring();
    if !eng.ngx_tried {
        eng.ngx_tried = true;
        eng.ngx = NgxLatewarpState::new();
    }
    if eng.ngx.is_none() {
        mark_state(if latewarp_dll_path().is_none() { WarpState::MissingDll } else { WarpState::NgxFailed });
        return None;
    }
    let pad = edge_pad();
    let want_direct_crop = path == WarpPath::Direct && work.allow_direct_crop && pad > 0;
    work.src_box = None;
    let mut output_opt = if want_direct_crop {
        None
    } else {
        if !eng.ensure_output(&host.device, out_size, color_fmt) {
            return None;
        }
        let output = eng.output.as_ref()?.clone();
        work.output = Some(output.clone());
        Some(output)
    };

    let target_view = orbit_view(&inputs.view, dyaw, dpitch, path.radius(pred.radius));
    work.fence_token = Some(eng.in_flight.clone());

    eng.frame_counter = eng.frame_counter.wrapping_add(1);
    let want_timer = crate::overlay::shown()
        || TRACE.load(Ordering::Relaxed)
        || tracing::enabled!(tracing::Level::DEBUG);
    if want_timer && eng.timer.is_none() {
        eng.timer = GpuTimer::new(host);
    }
    if let Some(ref mut timer) = eng.timer
        && let Some(us) = timer.reap_last_us()
    {
        LAST_GPU_US.store(us, Ordering::Relaxed);
    }
    let time_this =
        want_timer && eng.frame_counter % 8 == 1 && eng.timer.as_ref().is_some_and(GpuTimer::idle);
    let timer_token = time_this.then(|| Arc::new(()));

    let hudless_tex = &shown.texture;
    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
    crate::barriers::record_textures(list, &read);
    // SAFETY: valid open graphics command list, live resources, states restored before return.
    unsafe {
        if let Some(ref output) = output_opt {
            list.ResourceBarrier(&[transition(
                output,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }

        if time_this && let Some(ref timer) = eng.timer {
            timer.begin(list);
        }
    }

    let use_matrix_buf = MatrixMode::from_u8(MATRIX_MODE.load(Ordering::Relaxed)).use_buffer(turn_deg);
    let matrix_slot = use_matrix_buf.then(|| eng.matrices.acquire(&host.device)).flatten();
    if let Some(ref slot) = matrix_slot {
        let fov_scale = (pad > 0).then(|| {
            let wide = out_size.map(|n| n + 2 * pad);
            [f64::from(out_size[0]) / f64::from(wide[0]), f64::from(out_size[1]) / f64::from(wide[1])]
        });
        let (t, r) = match fov_scale {
            Some(scale) => (scale_view_fov(&target_view, scale), scale_view_fov(&inputs.view, scale)),
            None => (target_view, inputs.view),
        };
        slot.write(&matrix_pair(&t, &r));
        work.matrix_slot = Some(slot.clone());
        // Never refresh Latewarp.MatrixBuffer independently when DLSS-G's
        // rotation field has already baked `target_view` for this frame.
        if path != WarpPath::RotationField {
            PENDING_MATRIX.with(|cell| {
                *cell.borrow_mut() = Some(PendingMatrix {
                    slot: slot.clone(),
                    rendered: inputs.view,
                    consumed: c,
                    dt_ns,
                    prev_correction,
                    radius: path.radius(pred.radius),
                    delay_ns,
                    reset: inputs.reset,
                    fov_scale,
                });
            });
        } else {
            PENDING_MATRIX.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    } else {
        PENDING_MATRIX.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
    let matrix_res = matrix_slot.as_ref().map(|s| &s.resource);
    let weapon_dist = WeaponMaskMode::from_u8(WEAPON_MASK_MODE.load(Ordering::Relaxed))
        .active(c.first)
        .then(|| f32::from_bits(WEAPON_DIST_M_BITS.load(Ordering::Relaxed)));
    let out_format = uav_compatible_format(color_fmt);
    let eng = &mut *eng;
    let padded = if pad == 0 {
        None
    } else {
        eng.margin.record(
            host,
            list,
            hudless_tex,
            output_opt.as_ref(),
            out_size,
            out_format,
            inputs,
            &target_view,
            pad,
            matrix_res,
            weapon_dist,
            &mut eng.mask,
        )
    };
    // If `margin.record` declined (unsupported format/extent) and we fell back
    // to unpadded output, clear the padded FOV scale on the late-latch buffer.
    if pad > 0 && padded.is_none() && let Some(ref slot) = matrix_slot {
        slot.write(&matrix_pair(&target_view, &inputs.view));
        PENDING_MATRIX.with(|cell| {
            if let Some(p) = cell.borrow_mut().as_mut() {
                p.fov_scale = None;
            }
        });
    }
    let (ok, used_mask) = if let Some(res) = padded {
        let used_mask = res.mask_hold.is_some();
        work.margin = Some(res.hold);
        work.mask = res.mask_hold;
        if let Some((direct_out, crop)) = res.direct {
            work.output = Some(direct_out);
            work.src_box = res.ok.then_some(crop);
        }
        (res.ok, used_mask)
    } else if eng.ngx.is_some() {
        if output_opt.is_none()
            && eng.ensure_output(&host.device, out_size, color_fmt)
            && let Some(output) = eng.output.as_ref().cloned()
        {
            // SAFETY: open graphics list, fallback output enters in COPY_SOURCE.
            unsafe {
                list.ResourceBarrier(&[transition(
                    &output,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            work.output = Some(output.clone());
            output_opt = Some(output);
        }
        if let Some(ref output) = output_opt
            && let Some(ngx) = eng.ngx.as_mut()
        {
            let mask_out = weapon_dist.and_then(|dist| {
                eng.mask
                    .record(&host.device, list, &inputs.depth, inputs.depth_size, &inputs.view, dist)
            });
            let (mask_tex, mask_hold) = match mask_out {
                Some((tex, hold)) => (Some(tex), Some(hold)),
                None => (None, None),
            };
            let used_mask = mask_tex.is_some();
            let no_warp_mask = mask_tex.as_ref().map(|tex| (tex, inputs.depth_size));
            if mask_hold.is_some() {
                work.mask = mask_hold;
            }
            let ok = ngx.evaluate(
                list,
                hudless_tex,
                &inputs.depth,
                output,
                out_size,
                inputs.depth_size,
                inputs.depth_inverted,
                &target_view,
                &inputs.view,
                matrix_res,
                no_warp_mask,
            );
            (ok, used_mask)
        } else {
            (false, false)
        }
    } else {
        (false, false)
    };

    // SAFETY: restore the output to its resting copy state on either result.
    unsafe {
        if time_this
            && work.output.is_some()
            && let Some(ref mut timer) = eng.timer
            && let Some(token) = timer_token
        {
            timer.end(list, Arc::downgrade(&token));
            work.timer_token = Some(token);
        }
        if let Some(ref output) = output_opt {
            list.ResourceBarrier(&[transition(
                output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
    }
    crate::barriers::record_textures(list, &unread);

    if !ok {
        mark_state(WarpState::NgxFailed);
        PENDING_MATRIX.with(|cell| {
            *cell.borrow_mut() = None;
        });
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    mark_state(WarpState::Active);
    LAST_USED_MATRIX_BUFFER.store(matrix_res.is_some(), Ordering::Relaxed);
    LAST_USED_WEAPON_MASK.store(used_mask, Ordering::Relaxed);
    let warped = WARPED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let should_log = eng
        .last_log
        .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5));
    if should_log {
        eng.last_log = Some(Instant::now());
        tracing::info!(
            gpu_us = LAST_GPU_US.load(Ordering::Relaxed),
            age_ms = format_args!("{age_ms:.1}"),
            warp_deg = format_args!("{turn_deg:.2}"),
            warped,
            first_person = FIRST_PERSON.load(Ordering::Relaxed),
            "frame warp (Reflex 2): telemetry"
        );
    }

    Some(target_view)
}

#[cfg(test)]
mod camera_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experimental_paths_preserve_default_and_reject_failed_fields() {
        assert_eq!(WarpPath::for_generation(false, false), None);
        assert_eq!(WarpPath::for_generation(true, false), Some(WarpPath::RotationField));
        assert_eq!(WarpPath::for_generation(true, true), None);
        assert_eq!(WarpPath::Direct.radius(2.0), 2.0);
        assert_eq!(WarpPath::FrameGeneration.radius(2.0), 2.0);
        assert_eq!(WarpPath::RotationField.radius(2.0), 0.0);
        for value in [None, Some(""), Some("-96"), Some("NaN"), Some("1")] {
            assert_eq!(margin_pixels(value), 0);
        }
        assert_eq!(margin_pixels(Some(" 96 ")), 96);
        assert_eq!(margin_pixels(Some("99")), 96);
        assert_eq!(margin_pixels(Some("1024")), 256);
    }

    pub(super) fn test_view(pos: [f64; 3], yaw_right: f64, pitch_up: f64) -> View {
        let base = View {
            to_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [pos[0], pos[1], pos[2], 1.0],
            ],
            from_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-pos[0], -pos[2], pos[1], 1.0],
            ],
            to_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.7777778, 0.0, 0.0],
                [0.0, 0.0, 0.0001, -1.0],
                [0.0, 0.0, 0.1, 0.0],
            ],
            from_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.5625, 0.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
                [0.0, 0.0, -1.0, 0.001],
            ],
            near: 0.1,
            far: 1000.0,
            fov: 1.0,
            aspect: 16.0 / 9.0,
        };
        if yaw_right == 0.0 && pitch_up == 0.0 {
            base
        } else {
            build_target_view(&base, yaw_right, pitch_up)
        }
    }

    #[test]
    fn mode_parser_handles_reflex2_aliases_and_defaults_off() {
        assert_eq!(Mode::parse("off"), Some(Mode::Off));
        assert_eq!(Mode::parse("0"), Some(Mode::Off));
        assert_eq!(Mode::parse("default"), Some(Mode::Off));
        assert_eq!(Mode::parse("on"), Some(Mode::On));
        assert_eq!(Mode::parse("1"), Some(Mode::On));
        assert_eq!(Mode::parse("auto"), Some(Mode::On));
        assert_eq!(Mode::parse("nvidia"), Some(Mode::On));
        assert_eq!(Mode::parse("reflex2"), Some(Mode::On));
        assert_eq!(Mode::parse("bogus"), None);
    }

    #[test]
    fn reach_respects_overrides_and_ignores_nonfinite_values() {
        assert_eq!(resolve_reach(Some(" 2.5 "), Some(3.0)), 2.5);
        assert_eq!(resolve_reach(Some("NaN"), Some(3.0)), 3.0);
        assert_eq!(resolve_reach(None, None), 1.9);
        assert_eq!(resolve_reach(None, Some(99.0)), 15.0);
    }

    #[test]
    fn axis_calibrator_learns_scale_and_gates_trust() {
        let mut cal = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        assert!(!cal.is_trusted());
        let true_scale = 0.0018_f64;
        for _ in 0..20 {
            cal.measure(20.0, 20.0 * true_scale);
        }
        assert!(cal.is_trusted());
        assert!((cal.per_unit() - true_scale).abs() < 1e-6);

        // Sudden unpredicted camera jump (cutscene / smoothing mismatch) cuts trust.
        for _ in 0..5 {
            cal.measure(20.0, 20.0 * true_scale * 2.5);
        }
        assert!(!cal.is_trusted());
    }

    #[test]
    fn target_view_rotation_matches_observed_delta() {
        let v0 = test_view([10.0, 20.0, 1.8], 0.0, 0.0);
        let v1 = build_target_view(&v0, 0.03, 0.015);
        let (dyaw, dpitch, pos_jump) = observed_camera_delta(&v0, &v1);
        assert!((dyaw - 0.03).abs() < 1e-5, "dyaw={dyaw}");
        assert!((dpitch - 0.015).abs() < 1e-5, "dpitch={dpitch}");
        assert!(pos_jump < 1e-9);
    }

    #[test]
    fn diagonal_turn_respects_radial_limit() {
        let limit = 1.9_f64.to_radians();
        let [x, y] = radial_clamp([0.2, -0.1], limit);
        assert!(x.hypot(y) < limit && x.hypot(y) > 0.95 * limit);
        assert!((x + 2.0 * y).abs() < 1e-10);
        assert_eq!(radial_clamp([f64::NAN, 0.0], limit), [0.0; 2]);
    }

    #[test]
    fn orbit_preserves_pivot_and_rejects_unrelated_translation() {
        let mut v = test_view([15.0, 10.0, 2.0], 0.0, 0.0);
        let mut orbit = Orbit::default();
        for _ in 0..12 {
            let next = orbit_view(&v, 0.01, 0.003, 3.0);
            for i in 0..3 {
                let pivot = |v: &View| v.to_world[3][i] - 3.0 * v.to_world[2][i];
                assert!((pivot(&v) - pivot(&next)).abs() < 1e-9);
                assert!((dot3(axis(&next, 3), axis(&next, i)) + next.from_world[3][i]).abs() < 1e-9);
            }
            orbit.observe(&v, &next, true);
            v = next;
        }
        assert!((orbit.effective() - 3.0).abs() < 1e-8);
        let mut bad = orbit_view(&v, 0.01, 0.0, 0.0);
        bad.to_world[3][2] += 0.5;
        for _ in 0..3 { orbit.observe(&v, &bad, true); }
        assert_eq!(orbit.effective(), 0.0);
        let far = orbit_view(&v, 0.2, 0.1, 5.5);
        assert!(observed_camera_delta(&v, &far).2 <= 0.050001);
    }

    #[test]
    fn steep_pitch_and_yaw_wrap_use_world_z() {
        let v = test_view([0.0; 3], 3.13, -1.16);
        let next = build_target_view(&v, 0.04, -0.01);
        let (yaw, pitch, _) = observed_camera_delta(&v, &next);
        assert!((yaw - 0.04).abs() < 1e-8 && (pitch + 0.01).abs() < 1e-8);
    }

    #[test]
    fn delayed_input_never_rewinds_past_the_consumed_packet() {
        let mut t = PoseTracker::new(CameraTuning::parse(None, None));
        t.push_mouse(10, 3, 5);
        t.consume_mouse(11);
        let base = t.consumed;
        t.push_mouse(12, 10, 20);
        t.push_mouse(13, 20, 30);
        assert_eq!(t.live_mouse_at(5, base), (3, 5));
        assert_eq!(t.live_mouse_at(12, base), (10, 20));
        assert_eq!(t.live_mouse_at(14, base), (20, 30));
        assert_eq!((t.consumed.mouse_x, t.consumed.mouse_y), (3, 5));
    }

    #[test]
    fn missed_present_discards_prediction_even_within_the_camera_time_limit() {
        let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, ..Default::default() };
        tracker.predict(&v, c, c.frame_ns, 0, false);
        tracker.correction = [0.01, -0.02];
        tracker.latest = Some((v, c));
        tracker.missed_present();
        assert!(tracker.prev_view.is_none() && tracker.prev_consumed.is_none() && tracker.latest.is_none());
        assert_eq!(tracker.correction, [0.0; 2]);
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_x: 10, ..c };
        let p = tracker.predict(&build_target_view(&v, 0.01, 0.0), c2, c2.frame_ns, 0, false);
        assert_eq!(p.observed, [0.0; 2]);
        assert_eq!(p.turn, [0.0; 2]);
        assert_eq!(tracker.prev_consumed.unwrap().frame_ns, c2.frame_ns);
    }

    #[test]
    fn newer_view_consumes_its_input_once_and_cuts_clear_prediction() {
        let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, mouse_ts: 9_000_000,
            scale: [0.001, -0.001], ..Default::default() };
        tracker.predict(&v, c, c.frame_ns, 0, false);
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_ts: 29_000_000, mouse_x: 10, ..c };
        let c3 = ConsumedInput { frame_ns: 50_000_000, mouse_ts: 49_000_000, mouse_x: 20, ..c };
        tracker.latest = Some((build_target_view(&v, 0.02, 0.0), c3));
        tracker.push_mouse(48_000_000, 20, 0);
        let pred = tracker.predict(&build_target_view(&v, 0.01, 0.0), c2, 51_000_000, 0, false);
        assert!(pred.newer && (pred.raw[0] - 0.01).abs() < 1e-8);
        assert!(pred.turn[0] > 0.0 && pred.radius == 0.0);
        assert_eq!(tracker.predict(&v, c3, 52_000_000, 0, true).turn, [0.0; 2]);
    }

    #[test]
    fn confidence_and_zoom_recalibrate_without_an_on_off_threshold() {
        let mut a = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        a.observe_mouse(10.0, 0.01, 0.001, 0.0);
        assert!(a.weighted_scale() > 0.0 && a.weighted_scale() < 0.001);
        a.observe_mouse(10.0, -0.005, -0.0005, 0.001);
        assert!(a.weighted_scale() < 0.0 && a.weighted_scale() > -0.0005);
    }

    #[test]
    fn soft_clamp_stays_below_gather_threshold() {
        let lim = 1.9_f64.to_radians();
        assert!((soft_clamp(0.01, lim) - 0.01).abs() < 1e-9);
        assert!(soft_clamp(0.5, lim) < lim);
        assert!(soft_clamp(-0.5, lim) > -lim);
    }

    #[test]
    fn matrix_mode_and_weapon_mask_parse_and_select() {
        assert_eq!(MatrixMode::parse("off"), Some(MatrixMode::Off));
        assert_eq!(MatrixMode::parse("auto"), Some(MatrixMode::Auto));
        assert_eq!(MatrixMode::parse("1"), Some(MatrixMode::On));
        assert!(!MatrixMode::Off.use_buffer(5.0));
        assert!(!MatrixMode::Auto.use_buffer(1.9));
        assert!(MatrixMode::Auto.use_buffer(2.0));
        assert!(MatrixMode::On.use_buffer(0.1));

        assert_eq!(WeaponMaskMode::parse("0"), Some(WeaponMaskMode::Off));
        assert_eq!(WeaponMaskMode::parse("auto"), Some(WeaponMaskMode::Auto));
        assert_eq!(WeaponMaskMode::parse("on"), Some(WeaponMaskMode::On));
        assert!(!WeaponMaskMode::Off.active(true));
        assert!(!WeaponMaskMode::Auto.active(false));
        assert!(!WeaponMaskMode::Auto.active(true));
        assert!(WeaponMaskMode::On.active(false));
        assert!(WeaponMaskMode::On.active(true));
    }

    #[test]
    fn sample_prediction_does_not_double_smooth() {
        let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c0 = ConsumedInput {
            first: true,
            frame_ns: 10_000_000,
            mouse_ts: 9_000_000,
            scale: [0.001, -0.001],
            ..Default::default()
        };
        tracker.predict(&v, c0, c0.frame_ns, 0, false);
        for _ in 0..16 {
            tracker.mouse_yaw.measure(10.0, 0.01);
        }
        let c1 = ConsumedInput { frame_ns: 26_000_000, mouse_ts: 25_000_000, ..c0 };
        tracker.push_mouse(26_000_000, 15, 0);
        let prev_correction = tracker.correction;
        let dt_ns = c1.frame_ns - c0.frame_ns;
        let predicted = tracker.predict(&v, c1, 27_000_000, 0, false);
        let refreshed = tracker.sample_prediction(&v, c1, 27_000_000, 0, dt_ns, prev_correction, false);
        assert!(predicted.turn[0] > 0.0);
        assert!((refreshed.turn[0] - predicted.turn[0]).abs() < 1e-12);
        assert!((refreshed.turn[1] - predicted.turn[1]).abs() < 1e-12);
    }

    #[test]
    fn warp_turn_fade_ramps_smoothly_without_snapping() {
        assert!(warp_turn_fade([0.0, 0.0]).is_none());
        assert!(warp_turn_fade([TURN_MIN_DEG.to_radians(), 0.0]).is_none());
        let (_, mid_deg) = warp_turn_fade([0.011_f64.to_radians(), 0.0]).unwrap();
        assert!((mid_deg - 0.0055).abs() < 1e-6, "mid_deg={mid_deg}");
        let (full_turn, full_deg) = warp_turn_fade([TURN_FULL_DEG.to_radians(), 0.0]).unwrap();
        assert!((full_turn[0] - TURN_FULL_DEG.to_radians()).abs() < 1e-12);
        assert!((full_deg - TURN_FULL_DEG).abs() < 1e-12);
    }

    #[test]
    fn matrix_pair_produces_inverse_and_identity_fallback() {
        let rendered = test_view([10.0, 20.0, 1.8], 0.0, 0.0);
        let target = build_target_view(&rendered, 0.05, -0.02);
        let pair = matrix_pair(&target, &rendered);
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0f32;
                for k in 0..4 {
                    sum += pair[r * 4 + k] * pair[16 + k * 4 + c];
                }
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((sum - want).abs() < 1e-4, "({r},{c}) got {sum}, want {want}");
            }
        }
        let mut bad = target;
        bad.to_clip[0][0] = f64::NAN;
        let fallback = matrix_pair(&bad, &rendered);
        assert_eq!(&fallback[..16], &IDENTITY_F32);
        assert_eq!(&fallback[16..], &IDENTITY_F32);
    }

    #[test]
    fn idle_release_and_retire_wait_for_fence_token_drop() {
        let mut eng = FrameWarpEngine::new();
        eng.ngx_tried = true;
        eng.out_size = [1920, 1080];
        eng.out_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;

        let old_dropped = Arc::new(AtomicBool::new(false));
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }

        let work1 = WarpWork {
            fence_token: Some(eng.in_flight.clone()),
            ..Default::default()
        };

        let (cleaned, done) = eng.release_if_idle();
        assert!(!cleaned);
        assert!(done.is_empty());
        assert!(eng.ngx_tried);
        assert_eq!(eng.out_size, [1920, 1080]);
        assert_eq!(eng.out_fmt, DXGI_FORMAT_R16G16B16A16_FLOAT);

        eng.retire_value(Box::new(DropFlag(old_dropped.clone())));
        let work2 = WarpWork {
            fence_token: Some(eng.in_flight.clone()),
            ..Default::default()
        };
        assert!(eng.take_finished_retiring().is_empty());
        assert!(!old_dropped.load(Ordering::Relaxed));

        drop(work1);
        let finished = eng.take_finished_retiring();
        assert_eq!(finished.len(), 1);
        assert!(!old_dropped.load(Ordering::Relaxed));
        drop(finished);
        assert!(old_dropped.load(Ordering::Relaxed));

        let (cleaned, _) = eng.release_if_idle();
        assert!(!cleaned);
        assert!(eng.ngx_tried);

        drop(work2);
        let (cleaned, _) = eng.release_if_idle();
        assert!(cleaned);
        assert!(!eng.ngx_tried);
        assert_eq!(eng.out_size, [0, 0]);
        assert_eq!(eng.out_fmt, DXGI_FORMAT_UNKNOWN);
    }

    #[test]
    fn packed_live_mouse_round_trips_and_wraps_cleanly() {
        for (x, y) in [(0, 0), (-1, -2), (i32::MIN, i32::MAX), (i32::MAX, i32::MIN), (12345, -67890)] {
            assert_eq!(unpack_mouse(pack_mouse(x, y)), (i64::from(x), i64::from(y)));
        }
        assert_eq!(mouse_delta(i64::from(i32::MIN), i64::from(i32::MAX)), 1.0);
        assert_eq!(mouse_delta(i64::from(i32::MAX), i64::from(i32::MIN)), -1.0);
        assert_eq!(mouse_delta(20, 3), 17.0);
    }
}
