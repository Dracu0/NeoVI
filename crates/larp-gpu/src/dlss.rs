//! NVIDIA DLSS or AMD FSR in place of the title's FidelityFX upscaler
//! (on by default; `LARP_UPSCALER=off` leaves the title as it is).
//!
//! The title calls FidelityFX through four imports of
//! `amd_fidelityfx_loader_xbox.dll`; `apps/larp` puts [`create_context`],
//! [`destroy_context`], [`query`] and [`dispatch`] in their slots, so the
//! console's FidelityFX code never runs. The descriptions are FidelityFX's
//! public API (`ffx_api.h`, `ffx_upscale.h`): a context is an object of
//! ours, made for DLSS or for FSR ([`crate::fsr`]) as the upscaler taken
//! when the title makes it. On a DLSS context the jitter queries are
//! answered as FSR answers them, and a dispatch is a DLSS evaluation
//! recorded into the title's host list where the dispatch stands; on an
//! FSR context both are AMD's runtime's. The title picks the FidelityFX path
//! only on a Series S; `apps/larp` detours its pick, after [`prepare`]
//! or [`crate::fsr::prepare`] said one of the two is ready.
//!
//! Which upscaler answers (the title's own, DLSS or FSR), and at what part
//! of the output size the title renders for DLSS or FSR, is asked for at any
//! time ([`ask_upscaler`], [`ask_scale`]: the layer's settings) and taken up
//! where the title takes up its own
//! settings: at its start and at its frame reset, which makes the
//! render-size targets, the upscaler and its context again from sizes it
//! asks for anew: every reset
//! destroys the title's FidelityFX context and makes it again (its callback
//! 18, "FidelityFX upscaler (FSR)"), so a change between DLSS and FSR is
//! a context of the other kind. The reset's
//! callback that sets those sizes is detoured ([`resetting`]) and what is
//! asked is taken there, so every size the reset reads is the new one and
//! none read before it is; outside a reset the title is answered as it was
//! at the last. A change asks the title for the reset by the request its
//! own settings raise, on the title's render thread as it begins a frame
//! ([`render_frame_begins`]). The thread matters: the render thread tests
//! the request twice at a frame's end, before and after it lets the update
//! thread go on. A reset found at the first test runs while the update
//! thread waits; one found only at the second runs while the update thread
//! builds the next frame, which is then recorded with pointers the reset
//! freed (the cascade shadows' shader instance, for one). Raised on the
//! render thread at its frame's begin, the request is there at the first test.
//!
//! NGX is called by function pointer from the driver's core library
//! (`_nvngx.dll`), not linked: nothing of NVIDIA's is part of this program.
//! Its parameter maps are a C++ interface, called through its table of
//! virtual functions, whose layout is checked at start ([`Layout`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::console::Console;
use crate::object::This;

mod bias_mask;
pub mod nr;

/// The title's upscaler is answered by DLSS or FSR where the host has one
/// (checked when the title loads; with neither, the title keeps its own).
/// `LARP_UPSCALER=off` leaves the title's own, unhooked.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_UPSCALER").map_or(true, |v| !v.trim().eq_ignore_ascii_case("off")))
}

/// The upscalers: the title's own (TAA2), DLSS, FSR, XeSS.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const XESS: u32 = 3;
/// Asked for: the default ([`ask_upscaler`]).
const DEFAULT: u32 = u32::MAX;

/// What is asked for: the upscaler, and the render size as a part of the
/// output size (an `f32`'s bits).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;

/// Why DLSS, FSR and XeSS, by their number less one, cannot answer in this run.
static MISSING: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// Why neither DLSS nor FSR answers in this run, where neither can.
static NOT_USED: OnceLock<String> = OnceLock::new();

/// Tile edge used by the title's spatial filters and sixteenth-size targets.
const GRID: i32 = 16;

/// Whether `upscaler` can answer in this run.
fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => NGX.get().is_some(),
        FSR => crate::fsr::ready(),
        XESS => crate::xess::ready(),
        _ => true,
    }
}

fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        FSR => "FSR",
        XESS => "XeSS",
        _ => "the title's own",
    }
}

/// The upscaler of what is asked or taken.
fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

/// The upscaler asked for, as it can answer: the default is DLSS where it
/// is ready, else FSR where it is, else the title's own; one asked that is
/// not ready leaves the title's own ([`status`] says why).
fn asked_upscaler() -> u32 {
    match ASKED_UPSCALER.load(Relaxed) {
        DEFAULT => [DLSS, FSR].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        u if ready(u) => u,
        _ => OWN,
    }
}

/// The settled output, only after the host has enlarged the write-combined
/// heap and alias pool and checked the back-buffer budget for this size.
/// Missing hooks, a partial patch or an unknown build leave this unset.
static BUDGETED_OUTPUT: OnceLock<(u32, u32)> = OnceLock::new();

/// Called once by the host's first settings apply after all budget patches succeed.
pub fn render_pools_ready(width: u32, height: u32) {
    if BUDGETED_OUTPUT.set((width, height)).is_ok()
        && TAKEN.load(Relaxed) == NOT_TAKEN && SIZES.load(Relaxed) == 0
        && RESET_REQUEST.load(Relaxed) != 0
        && let Some(scale) = dlss_mip_scale(selection(), None)
    {
        crate::mip_bias::set_scale(Some(scale));
    }
}

/// Series S needs the enlarged pools even when the output is a stock size.
/// Limit native mode to the output presets through 1440p.
fn native_allowed(console: Console, upscaler: u32, output: Option<(u32, u32)>) -> bool {
    console == Console::SeriesX
        || (upscaler == DLSS
            && matches!(output, Some((1280, 720 | 800) | (1664, 936) | (1680, 1050) | (1920, 1080 | 1200) | (2560, 1440))))
}

/// The same decision for F10 and the next frame reset, including Auto's
/// actual backend and the output the title settled on.
pub fn native_available() -> bool {
    let backend = if NOT_USED.get().is_some() { OWN } else { asked_upscaler() };
    native_allowed(crate::console::current(), backend, BUDGETED_OUTPUT.get().copied())
}

// Keep the previous Series S guard for custom near-native scales. Only
// exactly 1.0 opts into DLAA, including LARP_UPSCALER_SCALE overrides.
const NATIVE: f32 = 0.98;
const QUALITY: f32 = 2.0 / 3.0;

fn resolved_scale(scale: f32, console: Console, upscaler: u32, output: Option<(u32, u32)>) -> f32 {
    if console == Console::SeriesS && scale >= NATIVE && (scale != 1.0 || !native_allowed(console, upscaler, output)) {
        return QUALITY;
    }
    scale
}

fn asked_for() -> u64 {
    let upscaler = asked_upscaler();
    let scale = f32::from_bits(ASKED_SCALE.load(Relaxed));
    let scale = resolved_scale(scale, crate::console::current(), upscaler, BUDGETED_OUTPUT.get().copied());
    u64::from(scale.to_bits()) | u64::from(upscaler) << UPSCALER_SHIFT
}

fn native_fallback(taken: u64) -> bool {
    crate::console::current() == Console::SeriesS
        && upscaler_of(taken) != OWN
        && f32::from_bits(ASKED_SCALE.load(Relaxed)) >= NATIVE
        && f32::from_bits(taken as u32) == QUALITY
}

/// Asks for an upscaler: [`OWN`], [`DLSS`] or [`FSR`]; `None` (or any other
/// number) for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | XESS)).unwrap_or(DEFAULT);
    ASKED_UPSCALER.store(which, Relaxed);
}

/// `upscaler` ([`DLSS`] or [`FSR`]) cannot answer in this run: why, for
/// [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Why `upscaler` cannot answer in this run, where [`missing`] was told.
/// (larpcity/larp#4191.)
#[cfg(test)]
pub(crate) fn why_missing(upscaler: u32) -> Option<&'static str> {
    MISSING.get(upscaler.checked_sub(1)? as usize)?.get().map(String::as_str)
}

/// Asks for a render size of `scale` of the output size (see
/// [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    ASKED_SCALE.store((scale as f32).to_bits(), Relaxed);
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
    // Both upscaler hooks are installed and the title has not started.
    if let Some(scale) = dlss_mip_scale(selection(), None) {
        crate::mip_bias::set_scale(Some(scale));
    }
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// Neither DLSS nor FSR can answer in this run: why, for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    NOT_USED.get().is_none() && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

fn unavailable(asked: u32, why: &str, missing: &[OnceLock<String>]) -> String {
    let detail = asked.checked_sub(1).and_then(|i| missing.get(i as usize)).and_then(OnceLock::get);
    match detail {
        Some(error) => format!("Not there: {why}. {}: {error}.", name(asked)),
        None => format!("Not there: {why}."),
    }
}

/// For the settings menu: how the upscaler stands against what was asked
/// for: which answers (and FSR's version), why one asked is not there, or
/// when what is asked is taken; empty with nothing to say.
pub fn status() -> String {
    if let Some(why) = NOT_USED.get() {
        return unavailable(ASKED_UPSCALER.load(Relaxed), why, &MISSING);
    }
    let mut said = Vec::new();
    let asked = ASKED_UPSCALER.load(Relaxed);
    if matches!(asked, DLSS | FSR | XESS) && !ready(asked) {
        let why = MISSING[asked as usize - 1].get().map_or("not readied", String::as_str);
        said.push(format!("{} not there: {why}.", name(asked)));
    }
    match TAKEN.load(Relaxed) {
        taken if taken != NOT_TAKEN && taken != asked_for() => {
            said.push(if live() { "Waits for the title's frame reset." } else { "Taken at the next start." }.to_owned());
        }
        taken if taken != NOT_TAKEN && native_fallback(taken) => {
            said.push("Series S native mode unavailable. Using Quality.".to_owned());
        }
        taken => match upscaler_of(if taken == NOT_TAKEN { asked_for() } else { taken }) {
            DLSS => said.push("DLSS answers.".to_owned()),
            FSR => said.push(crate::fsr::version().map_or("FSR answers.".to_owned(), |v| format!("FSR {v} answers."))),
            XESS => said.push(crate::xess::version().map_or("XeSS answers.".to_owned(), |v| format!("XeSS {v} answers."))),
            _ => {}
        },
    }
    said.join(" ")
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

/// Whether the title's render-phase detour is installed (`pipeline/make.rs`)
/// and whether render phases have finished building (`UP-100b`, Darner #1024).
static PHASES_HOOKED: AtomicBool = AtomicBool::new(false);
static PHASES_DONE: AtomicBool = AtomicBool::new(false);

/// Records whether the title's render-phase build detour is installed.
pub fn set_render_phases_hooked(hooked: bool) {
    PHASES_HOOKED.store(hooked, Relaxed);
}

/// Records whether the title's render phases have finished building.
pub fn set_render_phases_done(done: bool) {
    PHASES_DONE.store(done, Relaxed);
}

/// Whether the title's render phases are built (or unhooked): before then,
/// raising `g_frame_reset_request` runs callbacks against null phase pointers.
/// Ported from `tyr0nsur/Darner@8741ec2435` (GPL-3.0-or-later).
pub fn render_phases_ready() -> bool {
    !PHASES_HOOKED.load(Relaxed) || PHASES_DONE.load(Relaxed)
}

fn should_raise_reset_request(request: usize, taken: u64, asked: u64, phases_ready: bool) -> bool {
    phases_ready && request != 0 && taken != NOT_TAKEN && taken != asked
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it.
pub fn render_frame_begins() {
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    if should_raise_reset_request(request, taken, asked_for(), render_phases_ready()) {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The upscaler that answers as the title was last told, or as asked
/// before it was told anything (for the settings menu): [`OWN`], [`DLSS`]
/// or [`FSR`].
pub(crate) fn upscaler() -> u32 {
    upscaler_of(selection())
}

fn selection() -> u64 {
    match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    }
}

/// DLSS or FSR answers as the title was last told, or as asked before it
/// was told anything (for the settings menu).
pub(crate) fn on() -> bool {
    upscaler() != OWN
}

// Tequila 94e3ef8: the first samplers can precede the first dispatch.
// Track whichever runtime upscaler backend is selected and replace the
// provisional scale as soon as the title sizes its targets (including tile rounding).
fn dlss_mip_scale(selected: u64, measured: Option<f32>) -> Option<f32> {
    matches!(upscaler_of(selected), DLSS | FSR | XESS)
        .then(|| measured.unwrap_or_else(|| f32::from_bits(selected as u32)))
        .filter(|ratio| ratio.is_finite() && *ratio > 0.0)
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    SIZES.store(0, Relaxed);
    crate::slotfree::frame_reset();
    let asked = asked_for();
    if upscaler_of(asked) != DLSS {
        crate::rr::release_guides();
    } else {
        crate::rr::reset_guides(None);
    }
    let active = wanted() && NOT_USED.get().is_none() && upscaler_of(asked) != OWN;
    if !active || !matches!(upscaler_of(asked), DLSS | XESS) {
        crate::sharpen::release_scratch();
        mask_composite::release_target();
    }
    crate::mip_bias::set_scale(active.then(|| f32::from_bits(asked as u32)));
    let was = TAKEN.swap(asked, Relaxed);
    if was != asked {
        tracing::info!(
            upscaler = name(upscaler_of(asked)),
            scale = f32::from_bits(asked as u32),
            "upscaler: the settings' choice taken at the title's frame reset"
        );
    }
}

/// DLSS or FSR answers in place of the title's own upscaler (for the
/// detour of its pick): the layer answers the title's FidelityFX path.
pub fn answers() -> bool {
    upscaler_of(taken()) != OWN
}

/// Most 16-pixel tiles a side of the render size has: the title's tiled lighting lists a tile
/// as `y << 8 | x`, unmasked, so tile 256 of a row aliases tile 0 of another and nothing past
/// pixel 4096 is lit (larpcity/larp#6127, #6093).
const MAX_TILES: i32 = 256;

/// Ask the title for the active image size before it builds its render targets.
/// NGX receives the actual dispatch rectangle, independent of context capacity.
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let selected = taken();
    let mut scale = f32::from_bits(selected as u32);
    // Check the hook arguments too: a changed or substituted output must
    // never inherit a different size's permission to render natively.
    let mismatch = scale == 1.0
        && crate::console::current() == Console::SeriesS
        && BUDGETED_OUTPUT.get().copied() != Some((width as u32, height as u32));
    if mismatch {
        scale = QUALITY;
    }
    if mismatch || native_fallback(selected) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                width, height, upscaler = name(upscaler_of(selected)),
                "Series S native mode unavailable. Using Quality. DLAA requires DLSS, scale 1.0 \
                 and verified render pools at a supported output up to 2560x1440."
            );
        }
    }
    let limit = (MAX_TILES * GRID) as f32 / width.max(height).max(1) as f32;
    if scale > limit {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                width, height, scale, limit,
                "upscaler: render size held to 4096 pixels a side, the most the title's tiled lighting reaches (said once)"
            );
        }
        scale = limit;
    }
    let render = scaled_size(width, height, scale, upscaler_of(selected));
    // The size hook can be installed even if the mode hook failed.
    if width > 0 && render.0 > 0 && NOT_USED.get().is_none()
        && let Some(scale) = dlss_mip_scale(selected, Some(render.0 as f32 / width as f32))
    {
        crate::mip_bias::set_scale(Some(scale));
    }
    render
}

fn scaled_size(width: i32, height: i32, scale: f32, backend: u32) -> (i32, i32) {
    // Scaled render targets must agree with the number of full 16x16 tiles.
    // For example, 3440x1440 Balanced rounded to 1995x835 in 0.6.2 (#807).
    // Native DLAA uses the output rectangle itself, including 1080-line modes.
    let unit = if backend == DLSS && scale == 1.0 { 1 } else { GRID };
    let side = |output: i32| {
        let lines = (f64::from(output) * f64::from(scale) / f64::from(unit)).round() as i32;
        lines.min(output / unit).max(1) * unit
    };
    (side(width), side(height))
}

// FidelityFX API constants (`ffx_api.h`, `ffx_upscale.h`).
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

// NGX constants (`nvsdk_ngx_defs.h`).
const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
const NGX_FEATURE_SUPER_SAMPLING_DENOISING: i32 = 13;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_E`: CNN preset (faster and lower VRAM on
/// Ampere and <= 6656 MiB GPUs).
const PRESET_E: u32 = 5;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K`: the transformer model's default
/// for DLAA, Quality and Balanced (and default on Turing).
const PRESET_K: u32 = 11;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_M`: transformer preset (tested via `LARP_DLSS_PRESET=M`).
#[cfg(test)]
const PRESET_M: u32 = 13;
/// Dedicated VRAM threshold (6656 MiB = 6.5 GiB) at or below which DLSS defaults
/// to Preset E (CNN) to save ~80-150 MB VRAM and ~1.5-3.0 ms/frame.
const LOW_VRAM_BYTES: u64 = 6656 << 20;

/// `NVSDK_NGX_SUCCEED`.
pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

// The core's exports (`nvsdk_ngx.h`; `__cdecl`, the Win64 convention).
type InitProjectId = unsafe extern "C" fn(
    project: *const u8,
    engine: i32,
    engine_version: *const u8,
    data_path: *const u16,
    device: *mut c_void,
    version: u32,
    info: *const CommonInfo,
) -> u32;
pub(crate) type GetParams = unsafe extern "C" fn(out: *mut *mut Params) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(params: *mut Params) -> u32;
pub(crate) type CreateFeature =
    unsafe extern "C" fn(list: *mut c_void, feature: i32, params: *mut Params, handle: *mut *mut c_void) -> u32;
pub(crate) type EvaluateFeature =
    unsafe extern "C" fn(list: *mut c_void, handle: *const c_void, params: *const Params, progress: *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32, feature: i32);

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const u16,
    path_count: u32,
    internal: *mut c_void,
    log: Option<LogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

/// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
#[repr(C)]
pub(crate) struct Params {
    vtable: *const usize,
}

/// Where each `Set` and `Get` overload of `NVSDK_NGX_Parameter` is in its
/// table. Declared: `Set` for u64, f32, f64, u32, i32, D3D11, D3D12,
/// pointer, the same eight `Get`, then `Reset`. MSVC places the overloads
/// of one name in reverse order of declaration; which layout the core has
/// is found at start ([`probe`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_pointer: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    name: &'static str,
}

const LAYOUTS: [Layout; 2] = [
    Layout {
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_d3d12: 1,
        set_pointer: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        name: "overloads in reverse order",
    },
    Layout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_d3d12: 6,
        set_pointer: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        name: "overloads in declared order",
    },
];

/// A parameter map of NGX's and the layout of its table.
#[derive(Clone, Copy)]
pub(crate) struct Map {
    pub(crate) params: *mut Params,
    pub(crate) layout: Layout,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        // SAFETY: a live map from the core; its table has 17 entries and
        // every index here is below that.
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(crate) fn set_u32(&self, name: &std::ffi::CStr, value: u32) {
        // SAFETY: the table's entry for this overload ([`Layout`]).
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        // SAFETY: a live map and a terminated name.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, name: &std::ffi::CStr, value: i32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, name: &std::ffi::CStr, value: f32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, name: &std::ffi::CStr, value: *mut c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_d3d12)) };
        // SAFETY: as `set_u32`; NGX holds no reference to the resource.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_pointer(&self, name: &std::ffi::CStr, value: *const c_void) {
        // SAFETY: this is the void-pointer setter, with a live map and a terminated name.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_pointer)) };
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A `Get` overload into eight bytes (wider than any of the kinds read).
    fn get(&self, index: usize, name: &std::ffi::CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: the table's entry; every overload takes a pointer to at
        // most eight bytes.
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(index)) };
        // SAFETY: a live map, a terminated name and eight writable bytes.
        let result = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(result).then_some(out)
    }

    pub(crate) fn get_i32(&self, name: &std::ffi::CStr) -> Option<i32> {
        self.get(self.layout.get_i32, name).map(|v| v as u32 as i32)
    }

    pub(crate) fn get_u32(&self, name: &std::ffi::CStr) -> Option<u32> {
        self.get(self.layout.get_u32, name).map(|v| v as u32)
    }
}

/// The core's functions and what init gave.
pub(crate) struct Ngx {
    pub(crate) allocate: GetParams,
    /// `NVSDK_NGX_D3D12_GetCapabilityParameters`: a map of the caller's own
    /// with the core's capabilities in it ([`crate::dlss::nr`] makes its
    /// feature with one).
    pub(crate) capability: GetParams,
    /// Keep the model directory distinct from the other NGX search paths.
    model_dir: Option<String>,
    extra_dirs: Vec<String>,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: CreateFeature,
    pub(crate) evaluate: EvaluateFeature,
    pub(crate) release: ReleaseFeature,
    pub(crate) layout: Layout,
    preset: u32,
    negate_jitter: bool,
    rr_available: bool,
}

// SAFETY: function pointers into the core, and plain values.
unsafe impl Send for Ngx {}
// SAFETY: as above; calls into NGX go under [`LOCK`].
unsafe impl Sync for Ngx {}

static NGX: OnceLock<Ngx> = OnceLock::new();

/// The core, once [`prepare`] made it ready.
pub(crate) fn ngx() -> Option<&'static Ngx> {
    NGX.get()
}

pub fn rr_available() -> bool {
    NGX.get().is_some_and(|ngx| ngx.rr_available)
}

/// Whether startup would use DLSS with the RR runtime available.
pub fn rr_at_start() -> bool {
    rr_available() && asked_upscaler() == DLSS
}

/// NGX's calls are not thread-safe: every one goes under this.
static LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A UTF-16 string, terminated.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// The folders the registry names for NGX's core, in the order NVIDIA's
/// own loader reads them (`nvsdk_ngx_loader.h`): the driver's keys (a
/// driver installed into the driver store), then the older location, which
/// is the one Wine and Proton set. The loader's first source, a query of
/// the adapter for the same path, is not made.
fn core_folders() -> Vec<String> {
    [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ]
    .into_iter()
    .filter_map(|(key, value)| registry_text(key, value))
    .collect()
}

/// A text value under `HKEY_LOCAL_MACHINE`.
pub(super) fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(key);
    let value = wide(value);
    let mut buffer = vec![0u16; 1024];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// Loads NGX's core: from the registry's folders, else by name.
fn load_core() -> Result<(usize, String), String> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let mut tried = Vec::new();
    let named = core_folders().into_iter().map(|folder| format!(r"{}\_nvngx.dll", folder.trim_end_matches('\\')));
    for path in named.chain(["_nvngx.dll".to_owned(), "nvngx.dll".to_owned()]) {
        let w = wide(&path);
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(w.as_ptr()) };
        if !module.is_null() {
            return Ok((module as usize, path));
        }
        tried.push(path);
    }
    Err(format!("no NGX core ({})", tried.join(", ")))
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the NGX core has no {}", name.to_string_lossy())),
    }
}

/// NGX's own log lines (`LARP_DLSS_LOG=1`).
unsafe extern "C" fn ngx_log(message: *const u8, _level: u32, _feature: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NGX passes a terminated string, valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(message.cast()) };
    tracing::debug!("NGX: the library says: {}", text.to_string_lossy().trim_end());
}

/// Which layout the core's parameter maps have: an integer and a float set
/// and read back on a map of its own. None if neither layout reads them.
fn probe(allocate: GetParams, destroy: DestroyParams) -> Option<Layout> {
    for layout in LAYOUTS {
        let mut params = std::ptr::null_mut();
        // SAFETY: the core's export; it writes the map's pointer.
        if !succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = Map { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        let whole = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get(layout.get_f32, c"larp.probe.f32").map(|v| v as u32) == Some(2.5f32.to_bits());
        // SAFETY: a map from `allocate`.
        unsafe { destroy(params) };
        if whole {
            return Some(layout);
        }
    }
    None
}

/// The model folder (`LARP_DLSS_PATH`), or `dlss\` beside the executable if present:
/// NGX looks for its models there after the program's own folder.
pub(crate) fn model_folder() -> Option<String> {
    folder_of(std::env::var("LARP_DLSS_PATH").ok()).or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|d| d.join("dlss")))
            .filter(|d| d.is_dir())
            .map(|d| d.display().to_string())
    })
}

fn folder_of(value: Option<String>) -> Option<String> {
    let trimmed = value?.trim().to_owned();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(&trimmed)
        .trim();
    (!unquoted.is_empty()).then(|| unquoted.to_owned())
}

fn push_unique_dir(dirs: &mut Vec<String>, candidate: &str) {
    let t = candidate.trim();
    if t.is_empty() {
        return;
    }
    let norm = |p: &str| {
        p.trim()
            .trim_end_matches(['\\', '/'])
            .replace('/', "\\")
            .to_ascii_lowercase()
    };
    let key = norm(t);
    if !dirs.iter().any(|d| norm(d) == key) {
        dirs.push(t.to_owned());
    }
}

/// Default DLSS preset for an adapter description and dedicated VRAM size:
/// selects Preset E (CNN) on adapters with `<= 6656 MiB` VRAM and Transformer
/// Preset K on all `> 6656 MiB` GPUs (Turing, Ampere, Ada, Blackwell).
fn default_preset_for_adapter(_name: &str, vram_bytes: u64) -> u32 {
    if vram_bytes > 0 && vram_bytes <= LOW_VRAM_BYTES {
        return PRESET_E;
    }
    PRESET_K
}

/// The preset asked (`LARP_DLSS_PRESET`: a letter, number, or `"default"`/`"auto"`),
/// else the VRAM-aware default (E on <= 6656 MiB, K on > 6656 MiB).
/// Read once, at NGX's start: a value it does not know is said once.
fn preset() -> u32 {
    let default = crate::host::host()
        .and_then(|h| h.nr_adapter())
        .map_or(PRESET_K, |d| {
            default_preset_for_adapter(
                &String::from_utf16_lossy(&d.Description),
                d.DedicatedVideoMemory as u64,
            )
        });
    let value = std::env::var("LARP_DLSS_PRESET").ok();
    parse_preset_with_default(value.as_deref(), default).unwrap_or_else(|v| {
        tracing::warn!(
            fallback = preset_name(default),
            "LARP_DLSS_PRESET=\"{v}\" is no preset NGX has (A to O, or 0 to 15): preset {} is asked",
            preset_name(default)
        );
        default
    })
}

/// `LARP_DLSS_PRESET`'s value as NGX's preset number: `A`..`O` are 1..15,
/// and a number is taken as it is if NGX has it (0, its default, to 15).
/// Unset, blank, `"default"`, or `"auto"` uses `default`; anything else is refused.
#[cfg_attr(not(test), allow(dead_code))]
fn parse_preset(value: Option<&str>) -> Result<u32, &str> {
    parse_preset_with_default(value, PRESET_K)
}

fn parse_preset_with_default(value: Option<&str>, default: u32) -> Result<u32, &str> {
    let v = value.unwrap_or("").trim();
    if v.is_empty() || v.eq_ignore_ascii_case("default") || v.eq_ignore_ascii_case("auto") {
        return Ok(default);
    }
    match v.parse::<u32>() {
        Ok(n @ 0..=15) => Ok(n),
        Ok(_) => Err(v),
        Err(_) => match v.to_ascii_uppercase().as_bytes() {
            [c @ b'A'..=b'O'] => Ok(u32::from(c - b'A') + 1),
            _ => Err(v),
        },
    }
}

fn preset_name(preset: u32) -> String {
    match preset {
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

/// NGX searches the executable, the model directory, and any extra NGX
/// search directories (`LARP_STREAMLINE_DIR`, `LARP_LATEWARP_PATH`, etc.).
/// An already-loaded runtime can also come from the driver or an interposer.
fn rr_runtime_present<'a>(dirs: impl IntoIterator<Item = &'a str>) -> bool {
    const DLL: &str = "nvngx_dlssd.dll";
    let name = wide(DLL);
    // SAFETY: the module name is terminated; this lookup leaves NGX in charge of loading it.
    let loaded = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(name.as_ptr()) };
    !loaded.is_null()
        || dirs.into_iter().any(|dir| std::path::Path::new(dir).join(DLL).is_file())
        || std::env::current_exe().ok().is_some_and(|exe| exe.with_file_name(DLL).is_file())
        || std::path::Path::new(DLL).is_file()
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier, asks whether DLSS is
/// there and checks the parameter maps' layout. Ok: the line to print;
/// Err: why DLSS is not used.
pub fn prepare() -> Result<String, String> {
    let _zone = larp_tracy::zone!("upscaler: prepare");
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    if !larp_shader::emit::host_nvidia() {
        return Err("DLSS requires an NVIDIA adapter".to_owned());
    }
    let (module, core) = load_core()?;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: the core's exports, of these signatures (`nvsdk_ngx.h`).
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    // The model's folder (plus any Reflex 2 latewarp folder), searched after the program's own.
    let model = model_folder();
    let mut search_dirs: Vec<String> = Vec::new();
    if let Some(ref p) = model {
        push_unique_dir(&mut search_dirs, p);
    }
    for extra in [
        std::env::var("LARP_LATEWARP_PATH").ok(),
        std::env::var("LARP_STREAMLINE_DIR").ok(),
        crate::framewarp::latewarp_search_dir(),
    ]
    .into_iter()
    .flatten()
    {
        push_unique_dir(&mut search_dirs, &extra);
    }
    let extra_dirs = if search_dirs.len() > usize::from(model.is_some()) {
        search_dirs.split_off(usize::from(model.is_some()))
    } else {
        Vec::new()
    };
    // Kept for the run: NGX may look in these folders after init returns.
    let paths: &'static [*const u16] = Box::leak(
        model
            .iter()
            .chain(&extra_dirs)
            .map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr())
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let log = std::env::var_os("LARP_DLSS_LOG").is_some_and(|v| v == "1");
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: log.then_some(ngx_log as LogCallback),
        log_level: u32::from(log),
        other_sinks_off: false,
    }));
    // NGX writes its own files (logs) under this folder.
    let data = wide(&std::env::temp_dir().to_string_lossy());
    // A project identifier of ours (GUID form), engine "custom".
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: the export, with terminated strings, the live host device and
    // an information block that outlives the call.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        return Err(format!("NGX init refused ({result:#x}; core {core})"));
    }
    let held = lock();
    let layout = probe(allocate, destroy).ok_or("NGX's parameter maps have neither known layout")?;
    let mut caps = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { get_capability(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!("NGX gave no capability parameters ({result:#x})"));
    }
    let map = Map { params: caps, layout };
    let available = map.get_i32(c"SuperSampling.Available");
    let old_driver = map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"SuperSampling.FeatureInitResult");
    let rr_capable = map.get_i32(c"SuperSamplingDenoising.Available") == Some(1);
    let rr_available = rr_capable
        && rr_runtime_present(model.iter().chain(&extra_dirs).map(String::as_str));
    // SAFETY: a map from `get_capability`, which the caller destroys.
    unsafe { destroy(caps) };
    drop(held);
    if old_driver.is_some_and(|v| v != 0) {
        return Err("DLSS needs a newer driver".to_owned());
    }
    if available != Some(1) {
        return Err(format!(
            "DLSS is not available (SuperSampling.Available {available:?}, FeatureInitResult {init_result:?}; \
             model folder {})",
            model.as_deref().unwrap_or("none: LARP_DLSS_PATH unset and no <exe>\\dlss")
        ));
    }
    let preset = preset();
    let negate_jitter = std::env::var("LARP_DLSS_JITTER").as_deref() == Ok("negate");
    let _ = NGX.set(Ngx {
        allocate,
        capability: get_capability,
        model_dir: model.clone(),
        extra_dirs,
        destroy,
        create,
        evaluate,
        release,
        layout,
        preset,
        negate_jitter,
        rr_available,
    });
    Ok(format!(
        "NGX core {core}, model folder {}, preset {}, RR {}, parameter maps with {}{}",
        model.as_deref().unwrap_or("none (the program's own)"),
        preset_name(preset),
        if rr_available { "available" } else { "unavailable" },
        layout.name,
        if negate_jitter { ", jitter negated (LARP_DLSS_JITTER=negate)" } else { "" }
    ))
}

/// The title's mode pick went through the detour: `picked` is what the
/// title's function gave, `answered` what the title is told.
pub fn mode_picked(picked: u32, answered: u32) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

/// A DLSS feature and the parameter map it is evaluated with. Released
/// when the last share goes: the context's, and each host list's that
/// evaluated it ([`crate::host::HostList::hold`]), let go once it has run.
struct Feature {
    handle: usize,
    params: usize,
    /// Render and output size it was made for.
    render: [u32; 2],
    output: [u32; 2],
    quality: i32,
    /// Made to find the exposure itself (the context's flag, or a dispatch
    /// without an exposure texture).
    auto_exposure: bool,
    /// None for Super Resolution, or whether RR packs roughness with normals.
    packed: Option<bool>,
    /// Conservative VRAM guard if DXGI did not yet report growth from a newly created RR feature.
    untracked_bytes: u64,
    last_evaluated: AtomicU64,
    last_evaluated_ms: AtomicU64,
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = NGX.get() else { return };
        let _held = lock();
        // SAFETY: a handle and a map from the core, used by nothing that is
        // still to run (every list that evaluated it held a share).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = format_args!("{result:#x}"), "DLSS: a feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
        RELEASED.fetch_add(1, Relaxed);
    }
}

/// A context the title made.
struct Context {
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    feature: Mutex<FeatureSlot>,
    rr_feature: Mutex<FeatureSlot>,
    rr_streak: AtomicU32,
    rr_sr_checked: AtomicBool,
    dispatches: AtomicU64,
    /// Made for FSR: the runtime's side ([`crate::fsr`]); none, for DLSS.
    fsr: Option<crate::fsr::Context>,
    /// Made for XeSS: the runtime's side ([`crate::xess`]).
    xess: Option<crate::xess::Context>,
}

/// Since the start: features made and released, the detour's answers that
/// were not the title's.
static CREATED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// One snapshot so the overlay never mixes two dispatches during a resize.
static SIZES: AtomicU64 = AtomicU64::new(0);

fn pack_sizes(sizes: [u32; 4]) -> u64 {
    if sizes.iter().any(|&side| side == 0 || side > u16::MAX as u32) {
        return 0;
    }
    sizes.into_iter().fold(0, |bits, side| (bits << 16) | u64::from(side))
}

fn unpack_sizes(bits: u64) -> [u32; 4] {
    [48, 32, 16, 0].map(|shift| ((bits >> shift) & 0xffff) as u32)
}

pub(crate) fn dispatch_sizes() -> Option<[u32; 4]> {
    let bits = SIZES.load(Relaxed);
    (bits != 0).then(|| unpack_sizes(bits))
}

/// The jitter passed since the last report: x and y, least and most.
#[cfg(feature = "diagnostics")]
static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposure passed since the last report, least and
/// most, and how many were not finite.
#[cfg(feature = "diagnostics")]
static PRE_EXPOSURE: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

/// Diagnostics: what a dispatch asks, as far as it stays the same from
/// frame to frame: the five resources (colour, depth, motion vectors,
/// exposure, output), the render and output sizes, a reset, and whether
/// the pre-exposure and the frame's time are finite and above 0.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Asked {
    resources: [usize; 5],
    sizes: [u32; 4],
    reset: bool,
    sound: [bool; 2],
}

/// Diagnostics: a line at each dispatch that asks something other than the
/// one before it ([`Asked`]), the first 200: the log then has the frame at
/// which the title changed a resource, asked a reset or passed a value no
/// evaluation can use (a picture that goes black and stays so after a
/// change of scene is one of these, or is not the upscaler's).
#[cfg(feature = "diagnostics")]
fn asked(now: Asked, pre_exposure: f32, frame_ms: f32) {
    static LAST: Mutex<Option<Asked>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    {
        let mut p = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner());
        let p = p.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exposure.is_finite() {
            p.0 = [p.0[0].min(pre_exposure), p.0[1].max(pre_exposure)];
        } else {
            p.1 += 1;
        }
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    drop(last);
    if first || SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let [colour, depth, vectors, exposure, output] = now.resources;
    tracing::debug!(
        frame = crate::frame::current(),
        colour = format_args!("{colour:#x}"),
        depth = format_args!("{depth:#x}"),
        motion_vectors = format_args!("{vectors:#x}"),
        exposure = format_args!("{exposure:#x}"),
        output = format_args!("{output:#x}"),
        render = format_args!("{}x{}", now.sizes[0], now.sizes[1]),
        upscale = format_args!("{}x{}", now.sizes[2], now.sizes[3]),
        reset = now.reset,
        pre_exposure,
        frame_ms,
        "upscaler: a dispatch asks other than the one before it"
    );
}

fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description, its type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h`.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxCreateContext(context, description, allocator)`: a context for the
/// upscaler taken ([`upscaler_of`]), fixed for its life; with the title's
/// own taken (the title took the FidelityFX path itself), for the default.
/// A context is written whatever the runtime answered: the title does not
/// test the result (`gctx_ffx_fsr_create_context_q`).
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: create context");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        once_unknown("create", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    let upscaler = match upscaler_of(taken()) {
        OWN => [DLSS, FSR].into_iter().find(|&u| ready(u)).unwrap_or(DLSS),
        u => u,
    };
    let (fsr, xess, code) = match upscaler {
        FSR => {
            let (fsr, code) = crate::fsr::create(desc);
            (Some(fsr), None, code)
        }
        XESS => {
            let (xess, code) = crate::xess::create(desc);
            (None, Some(xess), code)
        }
        _ => (None, None, FFX_OK),
    };
    let ctx = Context {
        flags: read(desc, 0x10),
        max_render: [read(desc, 0x14), read(desc, 0x18)],
        max_upscale: [read(desc, 0x1C), read(desc, 0x20)],
        feature: Mutex::default(),
        rr_feature: Mutex::default(),
        rr_streak: AtomicU32::new(0),
        rr_sr_checked: AtomicBool::new(false),
        dispatches: AtomicU64::new(0),
        fsr,
        xess,
    };
    if ctx.fsr.is_none() {
        mask_composite::context_created();
    }
    tracing::info!(
        upscaler = name(upscaler),
        flags = format_args!("{:#x}", ctx.flags),
        hdr = ctx.flags & FFX_HDR != 0,
        depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0,
        auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0,
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        "upscaler: the title made its FidelityFX context"
    );
    // SAFETY: the title's slot for the context.
    unsafe { context.write(Box::into_raw(Box::new(ctx)).cast()) };
    code
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`; the title destroys it once.
    let ctx = unsafe { Box::from_raw(ctx.cast::<Context>()) };
    let was_dlss = ctx.fsr.is_none() && ctx.xess.is_none();
    let uses_sharpen = ctx.fsr.is_none();
    drop(ctx);
    if was_dlss {
        crate::rr::release_guides();
        RR_LAST_FRAME.store(RR_LAST_UNSET, Relaxed);
    }
    if uses_sharpen {
        crate::sharpen::release_scratch();
        mask_composite::context_destroyed();
    }
    // SAFETY: the title's slot.
    unsafe { context.write(std::ptr::null_mut()) };
    tracing::debug!("upscaler: the title destroyed its FidelityFX context");
    FFX_OK
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)`: on an FSR context the runtime's
/// answer ([`crate::fsr::query`]), else answered here.
pub extern "system" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = if context.is_null() { std::ptr::null_mut() } else { unsafe { context.read() } };
    if !ctx.is_null() {
        // SAFETY: made by `create_context`, alive until the title destroys
        // it.
        let ctx = unsafe { &*ctx.cast::<Context>() };
        if let Some(fsr) = &ctx.fsr
            && let Some(code) = crate::fsr::query(fsr, desc)
        {
            let i = match header_type(desc) {
                QUERY_PHASE_COUNT => 0,
                QUERY_JITTER_OFFSET => 1,
                _ => 2,
            };
            QUERIES[i].fetch_add(1, Relaxed);
            return code;
        }
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            QUERIES[0].fetch_add(1, Relaxed);
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            // As FSR: 8 times the ratio of pixel areas, rounded to nearest phase (at least 1).
            let count = (8.0f32 * (display as f32 / render as f32).powi(2)).round().max(1.0) as i32;
            // SAFETY: the title's out pointer.
            unsafe { out.write(count) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            QUERIES[1].fetch_add(1, Relaxed);
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: the title's out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            QUERIES[2].fetch_add(1, Relaxed);
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage`: total, aliasable.
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        other => {
            QUERIES[3].fetch_add(1, Relaxed);
            once_unknown("query", other);
            FFX_UNKNOWN_DESCTYPE
        }
    }
}

fn once_unknown(call: &str, kind: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(call, kind = format_args!("{kind:#x}"), "DLSS: a FidelityFX description of a kind not answered (said once)");
    }
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = format_args!("{result:#x}"),
            "DLSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// The perf-quality value for a render-to-output ratio. Ultra Quality (0.77) is told as MaxQuality: NGX has a value for
/// UltraQuality (4) but refuses to make a feature with it (0xBAD00010,
/// for DLSS and Ray Reconstruction alike), and takes any render size up to
/// the output's under MaxQuality.
fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= NATIVE => 5, // DLAA
        r if r >= 0.65 => 2,   // MaxQuality (0.667; Ultra Quality's 0.77 too)
        r if r >= 0.57 => 1,   // Balanced (0.58)
        r if r >= 0.49 => 0,   // MaxPerf (0.5)
        _ => 3,                // UltraPerformance (0.333)
    }
}

/// Makes a feature on `list` for a render size up to `render` and an output
/// of `output`.
fn make_feature(
    ngx: &Ngx,
    ctx: &Context,
    list: *mut c_void,
    request: FeatureRequest,
) -> Option<Feature> {
    let FeatureRequest { render, output, quality, auto_exposure, packed } = request;
    let _zone = larp_tracy::zone!("upscaler: make the feature");
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        once_failed("allocating a parameter map", result);
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    let mut flags = 0;
    if ctx.flags & FFX_HDR != 0 {
        flags |= DLSS_IS_HDR;
    }
    if ctx.flags & FFX_DISPLAY_RESOLUTION_MV == 0 {
        flags |= DLSS_MV_LOW_RES;
    }
    if ctx.flags & FFX_MV_JITTERED != 0 {
        flags |= DLSS_MV_JITTERED;
    }
    if ctx.flags & FFX_DEPTH_INVERTED != 0 {
        flags |= DLSS_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_AUTO_EXPOSURE;
    }
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", quality);
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    let (feature_id, hints, preset_val) = if let Some(is_packed) = packed {
        map.set_i32(c"DLSS.Denoise.Mode", 1);
        map.set_i32(c"DLSS.Roughness.Mode", i32::from(is_packed));
        map.set_i32(c"DLSS.Use.HW.Depth", 1);
        (
            NGX_FEATURE_SUPER_SAMPLING_DENOISING,
            [
                c"RayReconstruction.Hint.Render.Preset.DLAA",
                c"RayReconstruction.Hint.Render.Preset.Quality",
                c"RayReconstruction.Hint.Render.Preset.Balanced",
                c"RayReconstruction.Hint.Render.Preset.Performance",
                c"RayReconstruction.Hint.Render.Preset.UltraPerformance",
                c"RayReconstruction.Hint.Render.Preset.UltraQuality",
            ],
            crate::rr::preset(),
        )
    } else {
        (
            NGX_FEATURE_SUPER_SAMPLING,
            [
                c"DLSS.Hint.Render.Preset.DLAA",
                c"DLSS.Hint.Render.Preset.Quality",
                c"DLSS.Hint.Render.Preset.Balanced",
                c"DLSS.Hint.Render.Preset.Performance",
                c"DLSS.Hint.Render.Preset.UltraPerformance",
                c"DLSS.Hint.Render.Preset.UltraQuality",
            ],
            ngx.preset,
        )
    };
    for hint in hints {
        map.set_u32(hint, preset_val);
    }
    let mut handle = std::ptr::null_mut();
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    let before_rr = if packed.is_some() { crate::cardmem::fresh_figures().map(|m| m.used) } else { None };
    memory(if packed.is_some() {
        "right before the DLSS Ray Reconstruction feature is made"
    } else {
        "right before the DLSS feature is made"
    });
    // SAFETY: an open host list, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list, feature_id, params, &mut handle) };
    let after_rr = if packed.is_some() { crate::cardmem::fresh_figures().map(|m| m.used) } else { None };
    memory(if packed.is_some() {
        "right after the DLSS Ray Reconstruction feature is made"
    } else {
        "right after the DLSS feature is made"
    });
    let untracked_bytes = match (before_rr, after_rr) {
        (Some(before), Some(after)) if after <= before => RR_UNTRACKED_GUARD,
        _ => 0,
    };
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        once_failed(if packed.is_some() { "creating Ray Reconstruction feature" } else { "creating the feature" }, result);
        return None;
    }
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        perf_quality = quality,
        preset = preset_name(preset_val),
        flags = format_args!("{flags:#x}"),
        ray_reconstruction = packed.is_some(),
        packed_roughness = packed,
        "DLSS: feature made"
    );
    Some(Feature {
        handle: handle as usize,
        params: params as usize,
        render,
        output,
        quality,
        auto_exposure,
        packed,
        untracked_bytes,
        last_evaluated: AtomicU64::new(0),
        last_evaluated_ms: AtomicU64::new(0),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FeatureRequest {
    render: [u32; 2],
    output: [u32; 2],
    quality: i32,
    auto_exposure: bool,
    packed: Option<bool>,
}

/// Choose the NGX mode from the active rectangle, never the allocation ceiling.
/// A near-native or one-axis match is still super resolution.
fn feature_request(
    console: Console,
    native_output: Option<(u32, u32)>,
    maximum: [u32; 2],
    render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
) -> FeatureRequest {
    let native = render == output
        && !output.contains(&0)
        && native_allowed(console, DLSS, native_output)
        && (console == Console::SeriesX || native_output == Some((output[0], output[1])));
    let quality = match perf_quality(render[0] as f32 / output[0].max(1) as f32) {
        5 if !native => 2,
        mode => mode,
    };
    FeatureRequest {
        render: if native { render } else { std::array::from_fn(|i| maximum[i].min(output[i]).max(render[i])) },
        output,
        quality,
        auto_exposure,
        packed: None,
    }
}

/// What a feature slot waits for before making a replacement for one that no
/// longer fits (`REMAKE_SETTLE_MS` + max-2 live survivor cap).
/// Ported from `tyr0nsur/Darner@323933de41` and `9bf84ebe27` (GPL-3.0-or-later).
struct Remake<T> {
    /// The feature given up: replaced only once released (or timed out once).
    old: Option<Weak<T>>,
    /// A feature that outlived [`REMAKE_MAX_WAIT`] and was replaced anyway:
    /// while it is alive no further feature is made, so at most two exist.
    survivor: Option<Weak<T>>,
    /// What the title asked last, and since when.
    asked: Option<(FeatureRequest, Instant)>,
    /// When the old feature was given up.
    gave_up: Option<Instant>,
    /// When the wait was last logged.
    said: Option<Instant>,
}

impl<T> Default for Remake<T> {
    fn default() -> Self {
        Self {
            old: None,
            survivor: None,
            asked: None,
            gave_up: None,
            said: None,
        }
    }
}

/// Default settle time before replacing a DLSS feature that no longer fits.
const REMAKE_SETTLE_MS: u64 = 1000;

/// `LARP_DLSS_REMAKE_SETTLE_MS`: how long the title must ask the same sizes
/// before a feature that no longer fits is replaced (default 1000; `0` makes
/// the new one at once once the old one is released). Read once.
fn remake_settle() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("LARP_DLSS_REMAKE_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(REMAKE_SETTLE_MS)
    });
    Duration::from_millis(ms)
}

/// The longest a replacement waits for the old feature's last share to go.
const REMAKE_MAX_WAIT: Duration = Duration::from_secs(3);

/// What to do with a feature that no longer fits, when one was made before.
#[derive(Debug, PartialEq, Eq)]
enum RemakeStep {
    /// Make the new feature now.
    Make,
    /// The title is still changing what it asks.
    Settling,
    /// The old feature (or an earlier timeout survivor) is still held in flight.
    Releasing,
}

/// Pure remake decision: `stable` is how long the same request has been asked,
/// `old_alive` whether the feature given up still has a share, `survivor_alive`
/// whether an earlier timeout survivor still has a share, and `waited` how long
/// since the old feature was given up.
fn remake_step(
    stable: Duration,
    settle: Duration,
    old_alive: bool,
    survivor_alive: bool,
    waited: Duration,
) -> RemakeStep {
    if stable < settle {
        RemakeStep::Settling
    } else if old_alive && (survivor_alive || waited < REMAKE_MAX_WAIT) {
        RemakeStep::Releasing
    } else {
        RemakeStep::Make
    }
}

struct FeatureSlot<T = Feature> {
    feature: Option<Arc<T>>,
    /// A refused creation is only retried with a different request.
    refused: Option<FeatureRequest>,
    remake: Remake<T>,
}

impl<T> Default for FeatureSlot<T> {
    fn default() -> Self {
        Self { feature: None, refused: None, remake: Remake::default() }
    }
}

impl FeatureSlot {
    fn matches(&self, render: [u32; 2], request: FeatureRequest) -> bool {
        self.feature.as_ref().is_some_and(|f| {
            f.output == request.output
                && f.quality == request.quality
                && render[0] <= f.render[0]
                && render[1] <= f.render[1]
                && f.auto_exposure == request.auto_exposure
                && f.packed == request.packed
        })
    }
}

fn ensure_feature(
    ngx: &Ngx,
    ctx: &Context,
    slot: &Mutex<FeatureSlot>,
    raw: *mut c_void,
    render: [u32; 2],
    request: FeatureRequest,
) -> (Option<Arc<Feature>>, bool) {
    let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if slot.matches(render, request) {
        slot.remake.asked = None;
        return (slot.feature.clone(), false);
    }
    // A refused request can coexist with a different, prewarmed SR
    // feature. A cache hit on the refusal must leave that fallback intact.
    if slot.refused == Some(request) {
        return (None, false);
    }
    // Settle rapid size/mode changes and release the old feature before making
    // a new one so VRAM does not pile up with multiple live DLSS features.
    let since = match slot.remake.asked {
        Some((a, t)) if a == request => t,
        _ => {
            slot.remake.asked = Some((request, now));
            now
        }
    };
    let mut old = slot.feature.take();
    if let Some(o) = &old {
        slot.remake.old = Some(Arc::downgrade(o));
        slot.remake.gave_up = Some(now);
    }
    let step = if old.is_some() || slot.remake.old.is_some() {
        // With `old` in hand the slot's own share is one.
        let alive = match &old {
            Some(o) => Arc::strong_count(o) > 1,
            None => slot.remake.old.as_ref().is_some_and(|w| w.strong_count() > 0),
        };
        let waited = slot.remake.gave_up.map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
        let survivor_alive = slot.remake.survivor.as_ref().is_some_and(|w| w.strong_count() > 0);
        if !survivor_alive {
            slot.remake.survivor = None;
        }
        let step = remake_step(now.saturating_duration_since(since), remake_settle(), alive, survivor_alive, waited);
        if step == RemakeStep::Make && alive {
            slot.remake.survivor = slot.remake.old.clone();
            tracing::info!(
                waited_ms = waited.as_millis() as u64,
                "DLSS: the old feature outlived the wait; the new one is made and the old one is watched, no further feature is made until one retires"
            );
        }
        step
    } else {
        RemakeStep::Make
    };
    if step != RemakeStep::Make {
        if slot.remake.said.is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_secs(5)) {
            slot.remake.said = Some(now);
            let held = step == RemakeStep::Releasing && slot.remake.survivor.is_some();
            tracing::info!(
                held_back = held,
                render = format_args!("{}x{}", request.render[0], request.render[1]),
                output = format_args!("{}x{}", request.output[0], request.output[1]),
                waiting_for = if step == RemakeStep::Settling { "the title to settle" } else { "the old feature's release" },
                "DLSS: a new feature waits (the old one is given up first, so at most two are alive)"
            );
        }
        // Drop the last share outside the slot lock (may take the NGX lock).
        drop(slot);
        drop(old);
        return (None, false);
    }
    slot.remake.old = None;
    slot.remake.gave_up = None;
    slot.remake.asked = None;
    // Drop the old feature before making the new one (lock order: slot -> NGX).
    drop(old.take());
    let feature = {
        let _held = lock();
        make_feature(ngx, ctx, raw, request).map(Arc::new)
    };
    slot.refused = feature.is_none().then_some(request);
    slot.feature.clone_from(&feature);
    drop(slot);
    (feature, true)
}

fn release_idle(slot: &Mutex<FeatureSlot>) -> bool {
    let feature = slot.lock().unwrap_or_else(|e| e.into_inner()).feature.take();
    feature.is_some()
}

/// Above this DXGI budget, keep SR resident alongside RR and allow speculative
/// SR prewarm by default. At or below 12 GiB, avoid double-occupying VRAM
/// unless explicitly overridden via env vars.
const SMALL_VRAM_KEEP_SR_CEILING: u64 = 12 << 30;
/// Conservative reserve added when DXGI has not yet reflected a newly created RR feature.
const RR_UNTRACKED_GUARD: u64 = 256 << 20;
/// Sustained RR evaluations required before retiring an idle SR feature.
const RR_RETIRE_SR_AFTER: u32 = 120;
/// Frames without a successful RR evaluation before releasing idle conversion guides/targets.
const RR_IDLE_EVICT_FRAMES: u64 = 180;
const RR_LAST_UNSET: u64 = u64::MAX;
static RR_LAST_FRAME: AtomicU64 = AtomicU64::new(RR_LAST_UNSET);

fn env_override(name: &str) -> Option<bool> {
    let value = std::env::var(name).ok()?;
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    Some(!(value == "0" || value.eq_ignore_ascii_case("off") || value.eq_ignore_ascii_case("false")))
}

fn keep_sr_override() -> Option<bool> {
    static KEEP: OnceLock<Option<bool>> = OnceLock::new();
    *KEEP.get_or_init(|| env_override("LARP_DLSS_KEEP_SR"))
}

fn rr_prewarm_override() -> Option<bool> {
    static PREWARM: OnceLock<Option<bool>> = OnceLock::new();
    *PREWARM.get_or_init(|| env_override("LARP_RR_PREWARM_SR"))
}

/// Keep the DLSS Super Resolution feature resident in VRAM while DLSS Ray
/// Reconstruction is active (`LARP_DLSS_KEEP_SR`: explicit override wins;
/// otherwise default on only when DXGI budget exceeds 12 GiB).
fn keep_sr_policy(explicit: Option<bool>, budget: Option<u64>) -> bool {
    explicit.unwrap_or_else(|| budget.is_some_and(|b| b > SMALL_VRAM_KEEP_SR_CEILING))
}

/// Whether an idle DLSS feature may be retired for VRAM savings. Explicit
/// `LARP_DLSS_KEEP_SR` / `LARP_RR_PREWARM_SR` overrides win; otherwise require
/// a known DXGI budget at or below 12 GiB so an unknown budget (`None`) does
/// not evict live features.
fn retire_idle_policy(explicit: Option<bool>, budget: Option<u64>) -> bool {
    match explicit {
        Some(keep) => !keep,
        None => budget.is_some_and(|b| b <= SMALL_VRAM_KEEP_SR_CEILING),
    }
}

fn rr_prewarm_allowed(explicit: Option<bool>, budget: u64, used: u64, extra: u64) -> bool {
    match explicit {
        Some(false) => false,
        Some(true) => prewarm_room(budget, used.saturating_add(extra)),
        None => budget > SMALL_VRAM_KEEP_SR_CEILING && prewarm_room(budget, used.saturating_add(extra)),
    }
}

// Tequila 94e3ef8: RR can first succeed well after dispatch one. Prepare
// SR on that creation if there's room and the fallback slot is vacant.
// Check vacancy under the same lock as creation so a concurrent SR
// evaluation can never lose its feature or its refusal history.
fn standby_request(rr: FeatureRequest, resident: bool, refused: Option<FeatureRequest>) -> Option<FeatureRequest> {
    let sr = FeatureRequest { packed: None, ..rr };
    (!resident && refused != Some(sr)).then_some(sr)
}

fn prewarm_room(budget: u64, used: u64) -> bool {
    budget >= 10 << 30 && budget.saturating_sub(used) >= 2 << 30
}

// Only the feature changes on success. A prior refusal belongs to the
// real SR request and must survive either outcome of this speculative one.
impl<T> FeatureSlot<T> {
    fn install_standby(&mut self, standby: &Option<Arc<T>>) {
        debug_assert!(self.feature.is_none());
        self.feature.clone_from(standby);
    }
}

// Adapted from vaststudios #672 (e52c97c1). Return the reset NGX actually
// used only on success. A failed RR attempt leaves SR's history independent.
// Also resets temporal history after >1 s wall-clock idle (e.g. pause menu
// or map), matching Clancy `CLANCY_UPSCALER_PAUSE_RESET`.
const PAUSE_RESET_MS: u64 = 1_000;

fn pause_reset_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        env_override("LARP_UPSCALER_PAUSE_RESET")
            .or_else(|| env_override("CLANCY_UPSCALER_PAUSE_RESET"))
            .unwrap_or(true)
    })
}

fn evaluate_with_history(
    last_evaluated: &AtomicU64,
    last_evaluated_ms: &AtomicU64,
    dispatch: u64,
    now_ms: u64,
    reset: bool,
    evaluate: impl FnOnce(bool) -> u32,
) -> Result<bool, u32> {
    let prev_ms = last_evaluated_ms.load(Relaxed);
    let idle_paused =
        pause_reset_enabled() && prev_ms != 0 && now_ms.saturating_sub(prev_ms) > PAUSE_RESET_MS;
    let reset = reset || idle_paused || last_evaluated.load(Relaxed).checked_add(1) != Some(dispatch);
    let result = evaluate(reset);
    if succeeded(result) {
        last_evaluated.store(dispatch, Relaxed);
        last_evaluated_ms.store(now_ms, Relaxed);
        Ok(reset)
    } else {
        last_evaluated.store(0, Relaxed);
        last_evaluated_ms.store(0, Relaxed);
        Err(result)
    }
}

fn view_to_clip(planes: [f32; 2], fov: f32, aspect: f32, depth_inverted: bool) -> Option<[[f32; 4]; 4]> {
    let near = planes[0].min(planes[1]);
    let far = planes[0].max(planes[1]);
    if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
        return None;
    }
    let sx = 1.0 / ((fov / 2.0).tan() * aspect);
    let sy = 1.0 / (fov / 2.0).tan();
    let (a, b) = if depth_inverted {
        (near / (far - near), near * far / (far - near))
    } else {
        (far / (near - far), near * far / (near - far))
    };
    Some([[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn uses_title_reactive_mask() -> bool {
    bias_mask::use_title()
}

fn sanitize_frame_ms(frame_ms: f32) -> f32 {
    if frame_ms.is_finite() && frame_ms > 0.0 { frame_ms } else { 16.667 }
}

fn sanitize_scale(v: f32) -> f32 {
    if v.is_finite() && v != 0.0 { v } else { 1.0 }
}

fn set_eval_common(
    map: &Map,
    color: *mut c_void,
    out: *mut c_void,
    depth: *mut c_void,
    vectors: *mut c_void,
    exposure: Option<*mut c_void>,
    jitter: [f32; 2],
    scale: [f32; 2],
    render: [u32; 2],
    frame_ms: f32,
    pre_exposure: f32,
    reset: bool,
) {
    map.set_resource(c"Color", color);
    map.set_resource(c"Output", out);
    map.set_resource(c"Depth", depth);
    map.set_resource(c"MotionVectors", vectors);
    map.set_resource(c"ExposureTexture", exposure.unwrap_or(std::ptr::null_mut()));
    map.set_f32(c"Jitter.Offset.X", jitter[0]);
    map.set_f32(c"Jitter.Offset.Y", jitter[1]);
    map.set_f32(c"MV.Scale.X", sanitize_scale(scale[0]));
    map.set_f32(c"MV.Scale.Y", sanitize_scale(scale[1]));
    map.set_i32(c"Reset", i32::from(reset));
    map.set_f32(c"Sharpness", 0.0);
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
    map.set_f32(c"DLSS.Pre.Exposure", sanitize_pre_exposure(pre_exposure));
    map.set_f32(c"DLSS.Exposure.Scale", 1.0);
    map.set_f32(c"FrameTimeDeltaInMsec", sanitize_frame_ms(frame_ms));
}

/// The title's pre-exposure where DLSS can use it (finite and above 0),
/// else 1: a NaN, an infinity, a 0 or a negative one would darken or blank
/// the picture DLSS hands back.
fn sanitize_pre_exposure(pre_exposure: f32) -> f32 {
    if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 }
}

/// A title resource's host copy, made readable as a draw's shader view is
/// (`draw.rs` `readable`): the title hands its upscaler inputs in a layout
/// shaders read them in.
fn input(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    input_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`input`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn input_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    input_resource_and_alias(list, resource).0
}

/// As [`input_resource`], also reporting whether `resource` is a placed format
/// alias without looking up `alias_of` a second time.
pub(crate) fn input_resource_and_alias<'a>(
    list: &crate::host::HostList,
    resource: This,
) -> (Option<&'a ID3D12Resource>, bool) {
    if resource.is_null() {
        return (None, false);
    }
    let source = crate::resource::alias_of(resource);
    (resolved_input(list, resource, source), source.is_some())
}

fn resolved_input<'a>(
    list: &crate::host::HostList,
    resource: This,
    source: Option<This>,
) -> Option<&'a ID3D12Resource> {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    if resource.is_null() {
        return None;
    }
    let aliased = source.is_some_and(|source| crate::texture::alias(list, resource, source));
    #[cfg(feature = "diagnostics")]
    if !aliased
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = aliased;
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
    crate::resource::host_resource(resource)
}

/// The output's host copy: the title hands its upscaler an output in the
/// unordered access layout.
fn output(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    output_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`output`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn output_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

// Adapted from ZerefDragnee1l's LarpCity #1558. The title can leave the
// reactive mask in its producer's UAV layout. input() tracks use, while
// transitions on title textures must be recorded as enhanced barriers.
const MASK_READ: u32 = 0x40; // D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
const MASK_OFFSET: usize = 0xD8;
const MASK_STATE: usize = MASK_OFFSET + std::mem::offset_of!(crate::ffx::Resource, state);
const TRANSPARENCY_OFFSET: usize = 0x108;
const TRANSPARENCY_STATE: usize = TRANSPARENCY_OFFSET + std::mem::offset_of!(crate::ffx::Resource, state);
const _: () = assert!(MASK_STATE == 0x100 && TRANSPARENCY_STATE == 0x130);

/// Composites the title's reactive (`resources[4]`) and transparency &
/// composition (`resources[5]`) masks into a single `R8_UNORM` mask with
/// `max(reactive, transparency)` whenever both are present. When only one is
/// present it is forwarded directly with zero extra pass.
mod mask_composite {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;

    use crate::host::HostList;

    const SLOT_COUNT: u32 = 32;
    const DESCRIPTORS_PER_SLOT: u32 = 3;
    const GROUP: u32 = 8;

    pub(super) const SOURCE: &str = r#"
cbuffer Params : register(b0) {
    uint g_width;
    uint g_height;
    uint g_flags;
    uint g_pad;
    float2 g_r_scale;
    uint2 g_r_max;
    float2 g_t_scale;
    uint2 g_t_max;
};
Texture2D<float4> g_reactive : register(t0);
Texture2D<float4> g_transparency : register(t1);
RWTexture2D<unorm float> g_dst : register(u0);

float safe_mask(float v) {
    return isfinite(v) ? saturate(v) : 0.0;
}

float sample_mask(Texture2D<float4> tex, uint2 dst, bool direct, float2 scale, uint2 max_coord) {
    float value = 0.0;
    if (direct) {
        uint2 at = min(dst, max_coord);
        value = safe_mask(tex.Load(int3(int(at.x), int(at.y), 0)).r);
    } else if (scale.x > 2.0 || scale.y > 2.0) {
        // Use 1e-3 so subtraction stays distinct from 1.0 even near 4K/8K in f32.
        uint2 lo = (uint2)clamp(floor(float2(dst) * scale), float2(0.0, 0.0), float2(max_coord));
        uint2 hi = (uint2)clamp(floor((float2(dst) + 1.0) * scale - 1e-3), float2(lo), float2(max_coord));
        uint2 span = hi - lo + uint2(1u, 1u);
        uint2 taps = min(span, uint2(4u, 4u));
        [loop]
        for (uint ty = 0u; ty < taps.y; ++ty) {
            uint sy = (taps.y == 1u)
                ? lo.y
                : min(lo.y + (ty * (hi.y - lo.y) + (taps.y - 1u) / 2u) / (taps.y - 1u), max_coord.y);
            [loop]
            for (uint tx = 0u; tx < taps.x; ++tx) {
                uint sx = (taps.x == 1u)
                    ? lo.x
                    : min(lo.x + (tx * (hi.x - lo.x) + (taps.x - 1u) / 2u) / (taps.x - 1u), max_coord.x);
                value = max(value, safe_mask(tex.Load(int3(int(sx), int(sy), 0)).r));
            }
        }
    } else {
        float2 pos = clamp((float2(dst) + 0.5) * scale - 0.5, float2(0.0, 0.0), float2(max_coord));
        uint2 p0 = min((uint2)floor(pos), max_coord);
        uint2 p1 = min(p0 + uint2(1u, 1u), max_coord);
        float v00 = safe_mask(tex.Load(int3(int(p0.x), int(p0.y), 0)).r);
        float v10 = safe_mask(tex.Load(int3(int(p1.x), int(p0.y), 0)).r);
        float v01 = safe_mask(tex.Load(int3(int(p0.x), int(p1.y), 0)).r);
        float v11 = safe_mask(tex.Load(int3(int(p1.x), int(p1.y), 0)).r);
        if (scale.x > 1.0 || scale.y > 1.0) {
            value = max(max(v00, v10), max(v01, v11));
        } else {
            float2 f = pos - float2(p0);
            value = lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
        }
    }
    return value;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= g_width || id.y >= g_height) {
        return;
    }
    float r = 0.0;
    if ((g_flags & 4u) != 0u) {
        r = sample_mask(g_reactive, id.xy, (g_flags & 1u) != 0u, g_r_scale, g_r_max);
    }
    float t = 0.0;
    if ((g_flags & 8u) != 0u) {
        t = sample_mask(g_transparency, id.xy, (g_flags & 2u) != 0u, g_t_scale, g_t_max);
    }
    g_dst[id.xy] = max(r, t);
}
"#;

    pub(super) fn srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
        match format {
            DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UNORM => Some(DXGI_FORMAT_R8_UNORM),
            DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => Some(DXGI_FORMAT_R16_FLOAT),
            DXGI_FORMAT_R16_UNORM => Some(DXGI_FORMAT_R16_UNORM),
            DXGI_FORMAT_R32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
            DXGI_FORMAT_R8G8_UNORM => Some(DXGI_FORMAT_R8G8_UNORM),
            DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM => {
                Some(DXGI_FORMAT_R8G8B8A8_UNORM)
            }
            DXGI_FORMAT_R16G16B16A16_FLOAT => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
            _ => None,
        }
    }

    pub(super) fn usable_2d_format(desc: &D3D12_RESOURCE_DESC) -> Option<DXGI_FORMAT> {
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.DepthOrArraySize != 1
            || desc.SampleDesc.Count != 1
            || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE).0 != 0
        {
            return None;
        }
        srv_format(desc.Format)
    }

    struct Pass {
        root: ID3D12RootSignature,
        pipeline: ID3D12PipelineState,
        views: ID3D12DescriptorHeap,
        cpu: usize,
        gpu: u64,
        step: u32,
        slots: Mutex<Vec<Arc<()>>>,
        next: AtomicU32,
        target: Mutex<Option<ID3D12Resource>>,
    }

    // SAFETY: D3D12 objects are free-threaded; mutable fields are guarded by Mutex.
    unsafe impl Send for Pass {}
    unsafe impl Sync for Pass {}

    impl Pass {
        fn new(device: &ID3D12Device) -> Result<Self, String> {
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            let ranges = [
                D3D12_DESCRIPTOR_RANGE {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                    NumDescriptors: 2,
                    BaseShaderRegister: 0,
                    RegisterSpace: 0,
                    OffsetInDescriptorsFromTableStart: 0,
                },
                D3D12_DESCRIPTOR_RANGE {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                    NumDescriptors: 1,
                    BaseShaderRegister: 0,
                    RegisterSpace: 0,
                    OffsetInDescriptorsFromTableStart: 2,
                },
            ];
            let params = [
                crate::host::root_param_constants(0, 12),
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: ranges.len() as u32,
                            pDescriptorRanges: ranges.as_ptr(),
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let code = crate::host::compile(SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .map_err(|e| format!("HLSL compile: {e}"))?;
            // SAFETY: valid root signature descriptor and compiled DXBC bytecode.
            unsafe {
                let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
                D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                    .map_err(|e| format!("D3D12SerializeRootSignature: {e}"))?;
                let blob = blob.ok_or("no root signature blob")?;
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                let root: ID3D12RootSignature = device
                    .CreateRootSignature(0, bytes)
                    .map_err(|e| format!("CreateRootSignature: {e}"))?;
                let pipeline: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
                let views: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: SLOT_COUNT * DESCRIPTORS_PER_SLOT,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| format!("CreateDescriptorHeap: {e}"))?;
                Ok(Self {
                    cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                    gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                    step: device.GetDescriptorHandleIncrementSize(kind),
                    slots: Mutex::new((0..SLOT_COUNT).map(|_| Arc::new(())).collect()),
                    next: AtomicU32::new(0),
                    root,
                    pipeline,
                    views,
                    target: Mutex::new(None),
                })
            }
        }

        fn target(&self, device: &ID3D12Device, size: [u32; 2]) -> Option<ID3D12Resource> {
            let mut target = self.target.lock().unwrap_or_else(|e| e.into_inner());
            let mut alloc = size;
            if let Some(existing) = target.as_ref() {
                // SAFETY: live resource.
                let desc = unsafe { existing.GetDesc() };
                if desc.Width >= u64::from(size[0]) && desc.Height >= size[1] {
                    return Some(existing.clone());
                }
                // Grow-only so DRS steps do not reallocate every frame.
                alloc = [
                    alloc[0].max(desc.Width.min(u64::from(u32::MAX)) as u32),
                    alloc[1].max(desc.Height),
                ];
            }
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(alloc[0]),
                Height: alloc[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain committed texture created in `LAYOUT_SHADER_RESOURCE`.
            let result = unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    None,
                    &mut made,
                )
            };
            let made = result.ok().and(made)?;
            crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
            *target = Some(made.clone());
            Some(made)
        }
    }

    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    static CONTEXTS: AtomicU64 = AtomicU64::new(0);

    pub(super) fn context_created() {
        CONTEXTS.fetch_add(1, Relaxed);
    }

    pub(super) fn context_destroyed() {
        if CONTEXTS.fetch_sub(1, Relaxed) == 1 {
            release_target();
        }
    }

    pub(super) fn release_target() {
        if let Some(Some(pass)) = PASS.get() {
            pass.target.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }

    fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
        PASS.get_or_init(|| match Pass::new(device) {
            Ok(p) => Some(p),
            Err(why) => {
                tracing::warn!("DLSS: reactive/transparency mask composite disabled: {why}");
                None
            }
        })
        .as_ref()
    }

    pub(super) fn is_direct(src: [u32; 2], dst: [u32; 2]) -> bool {
        src[0] == dst[0] && src[1] == dst[1]
    }

    pub(super) fn combine(
        list: &HostList,
        state: &mut crate::draw::State,
        reactive: Option<&ID3D12Resource>,
        transparency: Option<&ID3D12Resource>,
        render: [u32; 2],
    ) -> Option<*mut c_void> {
        let (r, t) = match (reactive, transparency) {
            (None, None) => return None,
            (Some(r), None) => return Some(r.as_raw()),
            (None, Some(t)) => return Some(t.as_raw()),
            (Some(r), Some(t)) if r.as_raw() == t.as_raw() => return Some(r.as_raw()),
            (Some(r), Some(t)) => (r, t),
        };
        let Some(host) = crate::host::host() else { return Some(r.as_raw()) };
        let Some(pass) = pass(&host.device) else { return Some(r.as_raw()) };
        // SAFETY: live D3D12 resources.
        let (r_desc, t_desc) = unsafe { (r.GetDesc(), t.GetDesc()) };
        let (Some(r_fmt), Some(t_fmt)) = (usable_2d_format(&r_desc), usable_2d_format(&t_desc)) else {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    reactive_format = r_desc.Format.0,
                    transparency_format = t_desc.Format.0,
                    reactive_dim = r_desc.Dimension.0,
                    transparency_dim = t_desc.Dimension.0,
                    reactive_layers = r_desc.DepthOrArraySize,
                    transparency_layers = t_desc.DepthOrArraySize,
                    reactive_samples = r_desc.SampleDesc.Count,
                    transparency_samples = t_desc.SampleDesc.Count,
                    "DLSS: incompatible mask descriptor for compositing; using reactive mask alone (said once)"
                );
            }
            return Some(r.as_raw());
        };
        let r_size = [r_desc.Width.min(u64::from(u32::MAX)) as u32, r_desc.Height];
        let t_size = [t_desc.Width.min(u64::from(u32::MAX)) as u32, t_desc.Height];
        let size = [
            if render[0] > 0 { render[0] } else { r_size[0].max(t_size[0]) },
            if render[1] > 0 { render[1] } else { r_size[1].max(t_size[1]) },
        ];
        if size[0] == 0 || size[1] == 0 {
            return Some(r.as_raw());
        }
        let r_valid = r_size[0] > 0 && r_size[1] > 0;
        let t_valid = t_size[0] > 0 && t_size[1] > 0;
        let r_direct = is_direct(r_size, size);
        let t_direct = is_direct(t_size, size);
        let flags = u32::from(r_direct)
            | (u32::from(t_direct) << 1)
            | (u32::from(r_valid) << 2)
            | (u32::from(t_valid) << 3);
        let r_scale = [r_size[0] as f32 / size[0] as f32, r_size[1] as f32 / size[1] as f32];
        let t_scale = [t_size[0] as f32 / size[0] as f32, t_size[1] as f32 / size[1] as f32];
        let r_max = [r_size[0].saturating_sub(1), r_size[1].saturating_sub(1)];
        let t_max = [t_size[0].saturating_sub(1), t_size[1].saturating_sub(1)];
        let params: [u32; 12] = [
            size[0],
            size[1],
            flags,
            0,
            r_scale[0].to_bits(),
            r_scale[1].to_bits(),
            r_max[0],
            r_max[1],
            t_scale[0].to_bits(),
            t_scale[1].to_bits(),
            t_max[0],
            t_max[1],
        ];
        let Some(out) = pass.target(&host.device, size) else {
            return Some(r.as_raw());
        };
        let (slot, lease) = {
            let slots = pass.slots.lock().unwrap_or_else(|e| e.into_inner());
            let count = slots.len();
            let start = (pass.next.fetch_add(1, Relaxed) as usize) % count;
            let Some((idx, lease)) = (0..count)
                .map(|off| (start + off) % count)
                .find_map(|idx| (Arc::strong_count(&slots[idx]) == 1).then(|| (idx, slots[idx].clone())))
            else {
                tracing::debug!("DLSS: mask composite descriptor slots busy; using reactive mask alone");
                return Some(r.as_raw());
            };
            ((idx as u32) * DESCRIPTORS_PER_SLOT, lease)
        };
        list.hold(Box::new(lease));
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: pass.cpu + ((slot + at) * pass.step) as usize,
        };
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R8_UNORM,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        let [to_uav, to_srv] = crate::barriers::srv_to_uav_around(&out);
        list.note_gpu_work();
        crate::cardzones::own(list, "layer: composite reactive and transparency masks");
        list.flush_pending_barriers();
        crate::barriers::record_textures(&list.list, &[to_uav]);
        // SAFETY: open host list, live input/output textures, exclusive descriptor slot lease.
        unsafe {
            host.device.CreateShaderResourceView(r, Some(&srv(r_fmt)), cpu(0));
            host.device.CreateShaderResourceView(t, Some(&srv(t_fmt)), cpu(1));
            host.device.CreateUnorderedAccessView(&out, None::<&ID3D12Resource>, Some(&uav), cpu(2));
            list.list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            list.list.SetComputeRootSignature(&pass.root);
            list.list.SetPipelineState(&pass.pipeline);
            list.list.SetComputeRoot32BitConstants(0, params.len() as u32, params.as_ptr().cast(), 0);
            list.list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) },
            );
            list.list.Dispatch(size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), 1);
        }
        crate::barriers::record_textures(&list.list, &[to_srv]);
        list.keep(r);
        list.keep(t);
        list.keep(&out);
        state.after_foreign_compute(list);
        Some(out.as_raw())
    }
}

/// RR and its SR fallback borrow the same title texture. Restore the
/// producer's layout once, including on a failed fallback's early return.
struct RestoreMask<F: Fn(u32, u32)> {
    transition: F,
    before: u32,
}

impl<F: Fn(u32, u32)> Drop for RestoreMask<F> {
    fn drop(&mut self) {
        (self.transition)(MASK_READ, self.before);
    }
}

fn reactive_input<T, F: Fn(u32, u32)>(
    state: Option<u32>,
    placed_alias: bool,
    transition: F,
    input: impl FnOnce() -> Option<T>,
) -> (Option<T>, Option<RestoreMask<F>>) {
    let Some(state) = state else { return (None, None) };
    let Some(before) = crate::ffx::texture_legacy_state(state) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                state = format_args!("{state:#x}"),
                "DLSS: skipping title reactive mask with unsupported texture state (said once)"
            );
        }
        return (None, None);
    };
    // For a format alias the input path copies into an untracked placed
    // texture in COMMON. The producer layout does not describe that copy.
    let restore = (!placed_alias && before & MASK_READ == 0).then(|| {
        transition(before, MASK_READ);
        RestoreMask { transition, before }
    });
    match input() {
        Some(resource) => (Some(resource), restore),
        None => (None, None), // drop any restore guard before returning
    }
}

/// `ffxDispatch(context, description)`: on an FSR context the runtime's
/// dispatch ([`crate::fsr::dispatch`]), else DLSS evaluated where the
/// title's list stands.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    let title_list = read::<usize>(desc, 0x10) as This;
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    let title_mask = resource(MASK_OFFSET);
    let title_transparency = resource(TRANSPARENCY_OFFSET);
    let title_jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    // Keep the title's projection jitter intact for XeSS and frame generation;
    // apply `LARP_DLSS_JITTER=negate` strictly to NGX DLSS evaluation.
    let dlss_jitter = if ctx.fsr.is_none() && ctx.xess.is_none() && NGX.get().is_some_and(|ngx| ngx.negate_jitter) {
        [-title_jitter[0], -title_jitter[1]]
    } else {
        title_jitter
    };
    let jitter = title_jitter;
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let frame_ms: f32 = read(desc, 0x190);
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() && ctx.xess.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once)");
        }
    }
    SIZES.store(pack_sizes([render[0], render[1], upscale[0], upscale[1]]), Relaxed);
    if upscale[0] > 0 && render[0] > 0 {
        crate::mip_bias::set_scale(Some(render[0] as f32 / upscale[0] as f32));
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                render = format_args!("{}x{}", render[0], render[1]),
                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                jitter = format_args!("{} {}", jitter[0], jitter[1]),
                motion_scale = format_args!("{} {}", scale[0], scale[1]),
                frame_ms,
                pre_exposure,
                reset,
                exposure_given = !exposure.is_null(),
                upscaler = if ctx.fsr.is_some() {
                    "FSR"
                } else if ctx.xess.is_some() {
                    "XeSS"
                } else {
                    "DLSS"
                },
                "upscaler: the title's first upscaler dispatch"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [pre_exposure.is_finite() && pre_exposure > 0.0, frame_ms.is_finite() && frame_ms > 0.0],
        },
        pre_exposure,
        frame_ms,
    );
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list);
    }
    if let Some(xess) = &ctx.xess {
        let mut code = FFX_ERROR;
        let mut ran = false;
        crate::list::with_state(title_list, |list, state| {
            ran = true;
            let mask_state = (bias_mask::use_title()
                && !title_mask.is_null()
                && crate::resource::host_copy(title_mask).is_some())
                .then(|| read::<u32>(desc, MASK_STATE));
            let mask_alias = mask_state.and_then(|_| crate::resource::alias_of(title_mask));
            let (reactive_res, _restore_mask) = reactive_input(
                mask_state,
                mask_alias.is_some(),
                |from, to| crate::barriers::title_transition(list, title_mask as usize, u32::MAX, from, to),
                || resolved_input(list, title_mask, mask_alias),
            );
            let trans_state = (bias_mask::use_title()
                && !title_transparency.is_null()
                && title_transparency != title_mask
                && crate::resource::host_copy(title_transparency).is_some())
                .then(|| read::<u32>(desc, TRANSPARENCY_STATE));
            let trans_alias = trans_state.and_then(|_| crate::resource::alias_of(title_transparency));
            let (transparency_res, _restore_transparency) = reactive_input(
                trans_state,
                trans_alias.is_some(),
                |from, to| crate::barriers::title_transition(list, title_transparency as usize, u32::MAX, from, to),
                || resolved_input(list, title_transparency, trans_alias),
            );
            let reactive = mask_composite::combine(list, state, reactive_res, transparency_res, render);
            let asked = crate::xess::Dispatch {
                color,
                depth,
                vectors,
                exposure,
                reactive: reactive.unwrap_or(std::ptr::null_mut()),
                output: out,
                jitter,
                vectors_scale: scale,
                render,
                upscale,
                pre_exposure,
                reset,
            };
            if crate::xess::dispatch(xess, list, state, &asked).is_err() {
                crate::dlssfg::missed_upscale(Some(title_list));
                return;
            }
            code = FFX_OK;
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth,
                    vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
        });
        if !ran {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    list = format_args!("{:#x}", title_list as usize),
                    "XeSS: a dispatch recorded nothing; the list the title named has no host list (said once)"
                );
            }
        }
        return code;
    }
    let Some(ngx) = NGX.get() else { return FFX_ERROR };
    let mut evaluated_reset = None;
    let mut ran = false;
    let (title_color, title_depth, title_vectors) = (color, depth, vectors);
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed) + 1;
    if reset {
        crate::rr::reset_guides(Some(crate::queue::presented() + 1));
    }
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        // The colour's host copy once, for the upscaler and Ray Reconstruction both.
        let color_res = input_resource(list, title_color).cloned();
        let found = (color_res.as_ref().map(Interface::as_raw), input(list, depth), input(list, vectors), output(list, out));
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = if ctx.flags & FFX_AUTO_EXPOSURE != 0 { None } else { input(list, exposure) };
        let mask_state = (bias_mask::use_title()
            && !title_mask.is_null()
            && crate::resource::host_copy(title_mask).is_some())
            .then(|| read::<u32>(desc, MASK_STATE));
        let mask_alias = mask_state.and_then(|_| crate::resource::alias_of(title_mask));
        let (reactive_res, restore_mask) = reactive_input(
            mask_state,
            mask_alias.is_some(),
            |from, to| crate::barriers::title_transition(list, title_mask as usize, u32::MAX, from, to),
            || resolved_input(list, title_mask, mask_alias),
        );
        let trans_state = (bias_mask::use_title()
            && !title_transparency.is_null()
            && title_transparency != title_mask
            && crate::resource::host_copy(title_transparency).is_some())
            .then(|| read::<u32>(desc, TRANSPARENCY_STATE));
        let trans_alias = trans_state.and_then(|_| crate::resource::alias_of(title_transparency));
        let (transparency_res, restore_transparency) = reactive_input(
            trans_state,
            trans_alias.is_some(),
            |from, to| crate::barriers::title_transition(list, title_transparency as usize, u32::MAX, from, to),
            || resolved_input(list, title_transparency, trans_alias),
        );
        let reactive = mask_composite::combine(list, state, reactive_res, transparency_res, render);
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        let raw = list.list.as_raw();
        let auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
        let native_output = BUDGETED_OUTPUT.get().copied().filter(|_| f32::from_bits(selection() as u32) == 1.0);
        let request = feature_request(crate::console::current(), native_output, ctx.max_render, render, upscale, auto_exposure);
        let hdr = ctx.flags & FFX_HDR != 0;
        let planes = [read(desc, 0x19C), read(desc, 0x1A0)];
        let fov = read(desc, 0x1A4);
        let depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0;
        let sharpen_src = crate::sharpen::prepare_dlss_target(out, hdr);
        let dlss_out = sharpen_src.as_ref().map_or(out, |(r, _, _)| {
            list.keep(r);
            r.as_raw()
        });

        let rr_ready = crate::rr::ready();
        let rr_refused = rr_ready
            && crate::rr::packed().is_some_and(|packed| {
                let rr_req = FeatureRequest { packed: Some(packed), ..request };
                let slot = ctx.rr_feature.lock().unwrap_or_else(|e| e.into_inner());
                !slot.matches(render, rr_req) && slot.refused == Some(rr_req)
            });
        if rr_refused {
            ctx.rr_streak.store(0, Relaxed);
            ctx.rr_sr_checked.store(false, Relaxed);
            release_idle(&ctx.rr_feature);
            if crate::rr::has_targets() {
                crate::rr::release_guides();
                RR_LAST_FRAME.store(RR_LAST_UNSET, Relaxed);
            }
            crate::rr::creation_failed();
        } else if rr_ready
            && let Some(guides) = crate::rr::gather(
                list,
                render,
                ctx.flags,
                color_res.as_ref().filter(|_| bias_mask::use_rr_fallback(reactive.is_some())),
                pre_exposure,
            )
        {
            let request = FeatureRequest { packed: Some(guides.packed), ..request };
            list.flush_pending_barriers();
            let (feature, made) = ensure_feature(ngx, ctx, &ctx.rr_feature, raw, render, request);
            if let Some(feature) = feature {
                crate::cardzones::own(list, "layer: DLSS Ray Reconstruction");
                let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
                let wtv = guides.view.map(|v| v.world_to_view);
                let aspect = if upscale[1] > 0 {
                    upscale[0] as f32 / upscale[1] as f32
                } else {
                    render[0] as f32 / render[1].max(1) as f32
                };
                let vtc = view_to_clip(planes, fov, aspect, depth_inverted);
                let rr_reset = reset || crate::rr::switching(true);
                let rr_reactive = bias_mask::for_dispatch(true, reactive, guides.reactive.as_ref().map(Interface::as_raw));
                let result = {
                    let _held = lock();
                    evaluate_with_history(&feature.last_evaluated, &feature.last_evaluated_ms, dispatch, crate::host::now_ms(), rr_reset, |reset| {
                        set_eval_common(&map, color, dlss_out, depth, vectors, exposure, dlss_jitter, scale, render, frame_ms, pre_exposure, reset);
                        map.set_resource(c"DLSS.Input.DiffuseAlbedo", guides.albedo.as_raw());
                        map.set_resource(c"DLSS.Input.SpecularAlbedo", guides.specular.as_raw());
                        map.set_resource(c"GBuffer.Normals", guides.normals.as_raw());
                        map.set_resource(c"GBuffer.Roughness", guides.roughness.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw));
                        map.set_resource(c"DLSSD.SpecularHitDistance", guides.hit.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw));
                        map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", rr_reactive.unwrap_or(std::ptr::null_mut()));
                        map.set_resource(c"GBuffer.SpecularMvec", guides.specular_mv.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw));
                        map.set_pointer(c"WorldToViewMatrix", wtv.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()));
                        map.set_pointer(c"ViewToClipMatrix", vtc.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()));
                        // SAFETY: open host list, live RR feature, guide textures and parameter map.
                        unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) }
                    })
                };
                state.after_foreign(list);
                let rr_extra = feature.untracked_bytes;
                list.hold(Box::new(feature));
                evaluated_reset = result.map_err(crate::rr::eval_failed).ok();
                if evaluated_reset.is_some() {
                    let rr_streak = ctx.rr_streak.fetch_add(1, Relaxed) + 1;
                    RR_LAST_FRAME.store(crate::queue::presented(), Relaxed);
                    let keep_override = keep_sr_override();
                    let prewarm_override = rr_prewarm_override();
                    let effective_keep = keep_override.or(prewarm_override.filter(|&v| v));
                    if made {
                        // `cardmem::refresh_look` is private; `fresh_figures` queries DXGI directly
                        // after RR creation so prewarm checks include the new RR feature.
                        let fresh = crate::cardmem::fresh_figures();
                        if let Some(m) = fresh
                            && keep_sr_policy(effective_keep, Some(m.budget))
                            && rr_prewarm_allowed(prewarm_override, m.budget, m.used, rr_extra)
                        {
                            let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(sr) = standby_request(request, slot.feature.is_some(), slot.refused) {
                                let standby = {
                                    let _held = lock();
                                    make_feature(ngx, ctx, raw, sr).map(Arc::new)
                                };
                                // A speculative failure must not poison a real SR request.
                                slot.install_standby(&standby);
                                drop(slot);
                                state.after_foreign(list);
                                if let Some(feature) = standby {
                                    list.hold(Box::new(feature));
                                }
                            }
                        }
                    } else if rr_streak >= RR_RETIRE_SR_AFTER && !ctx.rr_sr_checked.swap(true, Relaxed) {
                        let has_sr = ctx.feature.lock().unwrap_or_else(|e| e.into_inner()).feature.is_some();
                        if has_sr {
                            let budget = if effective_keep.is_none() {
                                crate::cardmem::fresh_figures().map(|m| m.budget)
                            } else {
                                None
                            };
                            if retire_idle_policy(effective_keep, budget) {
                                // Every in-flight list retains its own `Arc<Feature>` via `list.hold`,
                                // so NGX release only runs once the last GPU execute finishes.
                                release_idle(&ctx.feature);
                            }
                        }
                    }
                    crate::rr::took(true);
                    crate::rr::eval_succeeded();
                }
            } else {
                if made || guides.converted {
                    state.after_foreign(list);
                }
                crate::rr::creation_failed();
                if made {
                    crate::rr::release_guides();
                    RR_LAST_FRAME.store(RR_LAST_UNSET, Relaxed);
                }
            }
        }

        if evaluated_reset.is_none() {
            ctx.rr_streak.store(0, Relaxed);
            ctx.rr_sr_checked.store(false, Relaxed);
            if !crate::rr::ready() {
                if release_idle(&ctx.rr_feature) {
                    crate::rr::release_guides();
                    RR_LAST_FRAME.store(RR_LAST_UNSET, Relaxed);
                }
            } else if crate::rr::has_targets() {
                let now_frame = crate::queue::presented();
                let last = RR_LAST_FRAME.load(Relaxed);
                if last == RR_LAST_UNSET {
                    let _ = RR_LAST_FRAME.compare_exchange(RR_LAST_UNSET, now_frame, Relaxed, Relaxed);
                } else if now_frame.saturating_sub(last) >= RR_IDLE_EVICT_FRAMES {
                    crate::rr::release_guides();
                    RR_LAST_FRAME.store(RR_LAST_UNSET, Relaxed);
                    let keep_override = keep_sr_override();
                    let prewarm_override = rr_prewarm_override();
                    let effective_keep = keep_override.or(prewarm_override.filter(|&v| v));
                    let has_rr = ctx.rr_feature.lock().unwrap_or_else(|e| e.into_inner()).feature.is_some();
                    if has_rr {
                        let budget = if effective_keep.is_none() {
                            crate::cardmem::fresh_figures().map(|m| m.budget)
                        } else {
                            None
                        };
                        if retire_idle_policy(effective_keep, budget) {
                            // Every in-flight list retains its own `Arc<Feature>` via `list.hold`,
                            // so NGX release only runs once the last GPU execute finishes.
                            release_idle(&ctx.rr_feature);
                        }
                    }
                }
            }
            list.flush_pending_barriers();
            let (feature, made) = ensure_feature(ngx, ctx, &ctx.feature, raw, render, request);
            let Some(feature) = feature else {
                if made {
                    state.after_foreign(list);
                }
                return;
            };
            let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
            crate::cardzones::own(list, "layer: DLSS upscale");
            let sr_reset = reset || crate::rr::switching(false);
            let sr_reactive = bias_mask::for_dispatch(false, reactive, None);
            let result = {
                let _held = lock();
                evaluate_with_history(&feature.last_evaluated, &feature.last_evaluated_ms, dispatch, crate::host::now_ms(), sr_reset, |reset| {
                    set_eval_common(&map, color, dlss_out, depth, vectors, exposure, dlss_jitter, scale, render, frame_ms, pre_exposure, reset);
                    map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", sr_reactive.unwrap_or(std::ptr::null_mut()));
                    // SAFETY: an open host list, a live feature and its map.
                    unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) }
                })
            };
            state.after_foreign(list);
            list.hold(Box::new(feature));
            evaluated_reset = result.map_err(|result| once_failed("evaluating", result)).ok();
            if evaluated_reset.is_some() {
                crate::rr::took(false);
            }
        }

        drop(restore_transparency);
        drop(restore_mask);
        if let Some(reset) = evaluated_reset {
            EVALUATED.fetch_add(1, Relaxed);
            RESETS.fetch_add(u64::from(reset), Relaxed);
            if dispatch == 1 {
                tracing::info!(
                    input = format_args!("{}x{}", render[0], render[1]),
                    output = format_args!("{}x{}", upscale[0], upscale[1]),
                    perf_quality = request.quality,
                    "DLSS: first frame evaluated"
                );
            }
            if let Some((src, strength, mode)) = sharpen_src
                && !crate::sharpen::record_from(list, state, &src, out, hdr, strength, mode)
            {
                crate::sharpen::copy_fallback(list, &src, out);
            }
            // The frame's depth, motion vectors and camera, for the frame
            // generated at its present.
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth: title_depth,
                    vectors: title_vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes,
                    fov,
                    depth_inverted,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
        }
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    if evaluated_reset.is_some() {
        FFX_OK
    } else {
        crate::dlssfg::missed_upscale(ran.then_some(title_list));
        FFX_ERROR
    }
}

// SAFETY: two integers that name NGX objects; they are used under `LOCK`.
unsafe impl Send for Feature {}
// SAFETY: as above.
unsafe impl Sync for Feature {}

/// The report's line (diagnostics builds): what was counted since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if NGX.get().is_none() && !crate::fsr::ready() && !crate::xess::loaded() {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let jitter = JITTER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let jitter = jitter.map_or("none".to_owned(), |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]));
    let s = unpack_sizes(SIZES.load(Relaxed));
    let pre = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let pre = pre.map_or("none".to_owned(), |(p, bad)| format!("{}..{}, {bad} not finite", p[0], p[1]));
    let fsr = crate::fsr::report(frames);
    let xess = crate::xess::report(frames);
    tracing::debug!(
        "  upscaler (LARP_UPSCALER) per frame: DLSS {:.2} evaluated, {:.2} failed, {:.2} resets, {:.2} dispatches \
         with nothing recorded (no host list or resource), {:.2} without an exposure texture; {fsr}; {xess}; queries {:.2} \
         phase counts, {:.2} jitters, {:.2} memory, {:.2} other; jitter passed {jitter}; pre-exposure passed {pre}; \
         last render {}x{}, output {}x{}; since the start {} DLSS features made, {} released, {} mode picks answered \
         with FidelityFX",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&NO_EXPOSURE),
        per(&QUERIES[0]),
        per(&QUERIES[1]),
        per(&QUERIES[2]),
        per(&QUERIES[3]),
        s[0],
        s[1],
        s[2],
        s[3],
        CREATED.load(Relaxed),
        RELEASED.load(Relaxed),
        FORCED.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::{
        Console, DLSS, FSR, OWN, PRESET_K, QUALITY, XESS, feature_request, folder_of, native_allowed, parse_preset,
        perf_quality, push_unique_dir, resolved_scale, sanitize_pre_exposure, scaled_size, why_missing,
    };

    #[test]
    fn only_a_runtime_upscaler_can_be_missing() {
        // The title's own upscaler has no runtime of its own, and numbers past
        // the last upscaler name none: neither reads past the table.
        assert_eq!(why_missing(OWN), None);
        assert_eq!(why_missing(XESS + 1), None);
        assert_eq!(why_missing(u32::MAX), None);
    }

    #[test]
    fn frame_history_forwards_the_evaluated_reset_across_gaps_and_switches() {
        use super::{AtomicU64, evaluate_with_history};
        let sr = AtomicU64::new(0);
        let sr_ms = AtomicU64::new(0);
        let rr = AtomicU64::new(0);
        let rr_ms = AtomicU64::new(0);
        // The caller supplies the title reset or a change of mode. A gap
        // in this feature's dispatch numbers can also force a reset.
        for (feature, feature_ms, dispatch, now_ms, requested, expected) in [
            (&sr, &sr_ms, 1, 100, false, false),
            (&sr, &sr_ms, 2, 116, false, false),
            (&sr, &sr_ms, 4, 132, false, true),
            (&sr, &sr_ms, 5, 148, false, false),
            (&sr, &sr_ms, 6, 164, true, true),
            (&rr, &rr_ms, 7, 180, true, true),
            (&rr, &rr_ms, 8, 196, false, false),
            (&sr, &sr_ms, 9, 212, true, true),
            (&sr, &sr_ms, 10, 228, false, false),
            // Continuous dispatch after >1 s pause forces a temporal history reset.
            (&sr, &sr_ms, 11, 1300, false, true),
            (&sr, &sr_ms, 12, 1316, false, false),
        ] {
            let published = evaluate_with_history(feature, feature_ms, dispatch, now_ms, requested, |reset| {
                assert_eq!(reset, expected, "NGX dispatch {dispatch}");
                1
            });
            assert_eq!(published, Ok(expected), "generation dispatch {dispatch}");
        }
    }

    #[test]
    fn frame_history_only_publishes_the_successful_fallback() {
        use super::{AtomicU64, evaluate_with_history};
        const FAILED: u32 = 0xBAD0_0001;
        // A failed switch away from continuous SR must not reset SR.
        // Conversely, falling back from continuous RR must reset SR.
        for was_rr in [false, true] {
            let rr = AtomicU64::new(if was_rr { 5 } else { 4 });
            let rr_ms = AtomicU64::new(100);
            let sr = AtomicU64::new(if was_rr { 4 } else { 5 });
            let sr_ms = AtomicU64::new(100);
            let attempt = evaluate_with_history(&rr, &rr_ms, 6, 116, !was_rr, |reset| {
                assert_eq!(reset, !was_rr);
                FAILED
            });
            assert_eq!(attempt, Err(FAILED));
            assert_eq!(evaluate_with_history(&sr, &sr_ms, 6, 116, was_rr, |_| 1), Ok(was_rr));
            assert_eq!(evaluate_with_history(&sr, &sr_ms, 7, 132, false, |_| 1), Ok(false));
        }
        let sr = AtomicU64::new(5);
        let sr_ms = AtomicU64::new(100);
        assert_eq!(evaluate_with_history(&sr, &sr_ms, 6, 116, false, |_| FAILED), Err(FAILED));
        assert_eq!(evaluate_with_history(&sr, &sr_ms, 7, 132, false, |_| 1), Ok(true));
    }

    #[test]
    fn reactive_mask_missing_or_invalid_does_not_bind_or_transition() {
        // None covers an opt-out, null resource or absent host copy. The
        // unsupported state must not accidentally turn into COMMON.
        for state in [None, Some(0), Some(1 << 7), Some(1 << 6), Some(0x8000_0004), Some(2 | 4)] {
            let (input, restore) = super::reactive_input::<u32, _>(
                state,
                false,
                |_, _| panic!("unexpected barrier"),
                || panic!("unexpected input"),
            );
            assert_eq!(input, None);
            assert!(restore.is_none());
        }
    }

    #[test]
    fn reactive_mask_alias_keeps_the_copy_destination_in_common() {
        let (input, restore) = super::reactive_input(
            Some(crate::ffx::STATE_UNORDERED_ACCESS),
            true,
            |_, _| panic!("producer state does not apply to the alias"),
            || Some(7),
        );
        assert_eq!(input, Some(7));
        assert!(restore.is_none());
    }

    #[test]
    fn reactive_mask_compute_read_needs_no_transition() {
        for state in [4, 4 | 8, 4 | 16] {
            let (input, restore) = super::reactive_input(
                Some(state),
                false,
                |_, _| panic!("unexpected barrier"),
                || Some(7),
            );
            assert_eq!(input, Some(7));
            assert!(restore.is_none());
        }
    }

    #[test]
    fn reactive_mask_scopes_both_evaluations_and_restores_on_early_exit() {
        use std::cell::RefCell;
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Step { Barrier(u32, u32), Lookup, Rr, Sr }
        use Step::*;
        for (state, before) in [(1, 0), (2, 8), (8, 0x80), (16, 0x800), (32, 0x400), (256, 4), (512, 0x10)] {
            for (found, rr_ok, sr_ready) in [(false, false, false), (true, true, false), (true, false, false), (true, false, true)] {
                let trace = RefCell::new(Vec::new());
                let execute = || {
                    let (input, restore) = super::reactive_input(
                        Some(state),
                        false,
                        |from, to| trace.borrow_mut().push(Barrier(from, to)),
                        || {
                            trace.borrow_mut().push(Lookup);
                            found.then_some(7)
                        },
                    );
                    if !found {
                        assert_eq!(input, None);
                        assert!(restore.is_none());
                        return;
                    }
                    assert_eq!(input, Some(7));
                    trace.borrow_mut().push(Rr);
                    if !rr_ok {
                        if !sr_ready {
                            return; // failure to create the fallback feature
                        }
                        trace.borrow_mut().push(Sr);
                    }
                    drop(restore);
                };
                execute();
                let mut expected = vec![Barrier(before, 0x40), Lookup];
                if found { expected.push(Rr); }
                if sr_ready { expected.push(Sr); }
                expected.push(Barrier(0x40, before));
                assert_eq!(trace.into_inner(), expected);
            }
        }
    }

    #[test]
    fn aligned_dlss_sizes_and_ngx_modes_do_not_depend_on_capacity() {
        for (scale, expected, mode) in [
            (1.0, (1920, 1080), 5), (0.77, (1472, 832), 2), (QUALITY, (1280, 720), 2),
            (0.58, (1120, 624), 1), (0.5, (960, 544), 0), (1.0 / 3.0, (640, 368), 3),
        ] {
            let (w, h) = scaled_size(1920, 1080, scale, DLSS);
            assert_eq!((w, h), expected);
            for console in [Console::SeriesS, Console::SeriesX] {
                let request = feature_request(console, Some((1920, 1080)), [1920, 1088], [w as u32, h as u32], [1920, 1080], true);
                assert_eq!(request.quality, mode);
                assert_eq!(request.render, [1920, 1080]);
            }
        }
        for backend in [FSR, XESS] {
            assert_eq!(scaled_size(1920, 1080, 0.5, backend), (960, 544));
        }
    }

    #[test]
    fn scaled_reflection_buffers_have_no_partial_tiles() {
        assert_eq!(scaled_size(3440, 1440, 0.58, DLSS), (2000, 832));
        assert_eq!(scaled_size(2560, 1440, 0.58, DLSS), (1488, 832));
        assert_eq!(scaled_size(3440, 1440, 0.6003, DLSS), (2064, 864));
        for (width, height) in [(1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160)] {
            for scale in [0.77, QUALITY, 0.58, 0.5, 1.0 / 3.0] {
                let (w, h) = scaled_size(width, height, scale, DLSS);
                assert_eq!((w % 16, h % 16), (0, 0));
                assert!(w <= width && h <= height);
            }
            assert_eq!(scaled_size(width, height, 1.0, DLSS), (width, height));
        }
    }

    #[test]
    fn overlay_reads_one_complete_dispatch() {
        let sizes = [1707, 960, 2560, 1440];
        assert_eq!(super::unpack_sizes(super::pack_sizes(sizes)), sizes);
        assert_eq!(super::pack_sizes([1920, 0, 1920, 1080]), 0);
        assert_eq!(super::pack_sizes([65536, 720, 1920, 1080]), 0);
    }

    #[test]
    fn series_s_native_requires_checked_pools_dlss_and_an_exact_supported_output() {
        let s = Console::SeriesS;
        for (w, h) in [(1280, 720), (1280, 800), (1664, 936), (1680, 1050), (1920, 1080), (1920, 1200), (2560, 1440)] {
            assert_eq!(resolved_scale(1.0, s, DLSS, Some((w, h))), 1.0);
            assert_eq!(scaled_size(w as i32, h as i32, 1.0, DLSS), (w as i32, h as i32));
        }
        for output in [None, Some((0, 0)), Some((2560, 1600)), Some((3840, 2160))] {
            assert!(!native_allowed(s, DLSS, output));
            assert_eq!(resolved_scale(1.0, s, DLSS, output), QUALITY);
        }
        let ok = Some((1280, 720));
        for backend in [OWN, FSR, XESS] {
            assert_eq!(resolved_scale(1.0, s, backend, ok), QUALITY);
        }
        for scale in [0.98, 0.99] {
            assert_eq!(resolved_scale(scale, s, DLSS, ok), QUALITY);
        }
        for scale in [0.77, QUALITY, 0.58, 0.5, 1.0 / 3.0] {
            assert_eq!(resolved_scale(scale, s, DLSS, None), scale);
        }
        assert_eq!(resolved_scale(1.0, Console::SeriesX, DLSS, None), 1.0);
        assert_eq!(resolved_scale(1.0, Console::SeriesX, FSR, None), 1.0);
    }

    #[test]
    fn series_s_ngx_does_not_infer_dlaa_from_capacity_or_width_alone() {
        let output = [1280, 720];
        for render in [[1280, 704], [1264, 720], [848, 480]] {
            let request = feature_request(Console::SeriesS, Some((1280, 720)), output, render, output, false);
            assert_eq!(request.quality, 2);
        }
        for budget in [None, Some((1280, 800))] {
            let request = feature_request(Console::SeriesS, budget, output, output, output, false);
            assert_eq!(request.quality, 2);
        }
    }

    #[test]
    fn early_mip_scale_tracks_active_upscalers_then_uses_the_aligned_width() {
        let selected = |backend: u32| (u64::from(backend) << super::UPSCALER_SHIFT) | u64::from(QUALITY.to_bits());
        let measured = 848.0 / 1280.0;
        for backend in [DLSS, FSR, XESS] {
            assert_eq!(super::dlss_mip_scale(selected(backend), None), Some(QUALITY));
            assert_eq!(super::dlss_mip_scale(selected(backend), Some(measured)), Some(measured));
            for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
                assert_eq!(super::dlss_mip_scale(selected(backend), Some(invalid)), None);
            }
        }
        for backend in [OWN, XESS + 1] {
            assert_eq!(super::dlss_mip_scale(selected(backend), None), None);
            assert_eq!(super::dlss_mip_scale(selected(backend), Some(measured)), None);
        }
    }

    #[test]
    fn mask_composite_shader_compiles_and_maps_mask_formats() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC,
        };
        let code = crate::host::compile(
            super::mask_composite::SOURCE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("mask composite HLSL must compile under FXC cs_5_1");
        assert!(code.len() > 64);
        assert_eq!(super::mask_composite::srv_format(DXGI_FORMAT_R8_TYPELESS), Some(DXGI_FORMAT_R8_UNORM));
        assert_eq!(super::mask_composite::srv_format(DXGI_FORMAT_R8_UNORM), Some(DXGI_FORMAT_R8_UNORM));
        assert_eq!(super::mask_composite::srv_format(DXGI_FORMAT_R16_FLOAT), Some(DXGI_FORMAT_R16_FLOAT));
        assert_eq!(
            super::mask_composite::srv_format(DXGI_FORMAT_R8G8B8A8_UNORM),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM)
        );
        assert_eq!(super::mask_composite::srv_format(DXGI_FORMAT_R32_TYPELESS), None);
        let ok = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: 1,
            Format: DXGI_FORMAT_R8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert_eq!(super::mask_composite::usable_2d_format(&ok), Some(DXGI_FORMAT_R8_UNORM));
        let mut array = ok;
        array.DepthOrArraySize = 2;
        assert_eq!(super::mask_composite::usable_2d_format(&array), None);
        let mut msaa = ok;
        msaa.SampleDesc.Count = 4;
        assert_eq!(super::mask_composite::usable_2d_format(&msaa), None);
        let mut deny = ok;
        deny.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert_eq!(super::mask_composite::usable_2d_format(&deny), None);
        let mut vol = ok;
        vol.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert_eq!(super::mask_composite::usable_2d_format(&vol), None);
        assert!(!super::mask_composite::SOURCE.contains("GetDimensions"));
        assert!(super::mask_composite::SOURCE.contains("(g_flags & 1u) != 0u"));
        assert!(super::mask_composite::SOURCE.contains("(g_flags & 2u) != 0u"));
        assert!(super::mask_composite::SOURCE.contains("g_r_scale"));
        assert!(super::mask_composite::SOURCE.contains("g_t_scale"));
    }

    #[test]
    fn mask_composite_direct_and_downscale_footprint_cover_all_scales() {
        let coords = |dst: [u32; 2], scale: [f32; 2], max_coord: [u32; 2]| -> Vec<[u32; 2]> {
            if scale[0] > 2.0 || scale[1] > 2.0 {
                let lo = [
                    ((dst[0] as f32 * scale[0]).floor()).clamp(0.0, max_coord[0] as f32) as u32,
                    ((dst[1] as f32 * scale[1]).floor()).clamp(0.0, max_coord[1] as f32) as u32,
                ];
                let hi = [
                    (((dst[0] as f32 + 1.0) * scale[0] - 1e-3).floor()).clamp(lo[0] as f32, max_coord[0] as f32) as u32,
                    (((dst[1] as f32 + 1.0) * scale[1] - 1e-3).floor()).clamp(lo[1] as f32, max_coord[1] as f32) as u32,
                ];
                let taps = [(hi[0] - lo[0] + 1).min(4), (hi[1] - lo[1] + 1).min(4)];
                let mut out = Vec::with_capacity((taps[0] * taps[1]) as usize);
                for ty in 0..taps[1] {
                    let sy = if taps[1] == 1 {
                        lo[1]
                    } else {
                        (lo[1] + (ty * (hi[1] - lo[1]) + (taps[1] - 1) / 2) / (taps[1] - 1)).min(max_coord[1])
                    };
                    for tx in 0..taps[0] {
                        let sx = if taps[0] == 1 {
                            lo[0]
                        } else {
                            (lo[0] + (tx * (hi[0] - lo[0]) + (taps[0] - 1) / 2) / (taps[0] - 1)).min(max_coord[0])
                        };
                        out.push([sx, sy]);
                    }
                }
                out
            } else {
                let px = ((dst[0] as f32 + 0.5) * scale[0] - 0.5).clamp(0.0, max_coord[0] as f32);
                let py = ((dst[1] as f32 + 0.5) * scale[1] - 0.5).clamp(0.0, max_coord[1] as f32);
                let p0 = [(px.floor() as u32).min(max_coord[0]), (py.floor() as u32).min(max_coord[1])];
                let p1 = [(p0[0] + 1).min(max_coord[0]), (p0[1] + 1).min(max_coord[1])];
                vec![p0, [p1[0], p0[1]], [p0[0], p1[1]], p1]
            }
        };

        // 1x is direct; any uniform downscale, upscale, or anisotropic mismatch is not.
        assert!(super::mask_composite::is_direct([1920, 1080], [1920, 1080]));
        assert!(!super::mask_composite::is_direct([3840, 2160], [1920, 1080]));
        assert!(!super::mask_composite::is_direct([1920, 1080], [1280, 720]));
        assert!(!super::mask_composite::is_direct([1280, 720], [1920, 1080]));
        assert!(!super::mask_composite::is_direct([1920, 720], [1920, 1080]));

        // 1.5x (e.g. 6x6 -> 4x4) and 2x (e.g. 4x4 -> 2x2) stay in the 2x2 max-filter path.
        assert_eq!(coords([0, 0], [1.5, 1.5], [5, 5]), vec![[0, 0], [1, 0], [0, 1], [1, 1]]);
        assert_eq!(coords([2, 1], [1.5, 1.5], [5, 5]), vec![[3, 1], [4, 1], [3, 2], [4, 2]]);
        assert_eq!(coords([1, 1], [2.0, 2.0], [3, 3]), vec![[2, 2], [3, 2], [2, 3], [3, 3]]);

        // 3x Ultra Performance covers every texel in each 3x3 block without skipping the center/edge.
        let block = coords([1, 2], [3.0, 3.0], [8, 8]);
        assert_eq!(block.len(), 9);
        assert_eq!(
            block,
            vec![[3, 6], [4, 6], [5, 6], [3, 7], [4, 7], [5, 7], [3, 8], [4, 8], [5, 8]]
        );

        // 4K edge pixel at 3x stays strictly in bounds despite f32 rounding near 3840.
        let edge_4k = coords([1279, 719], [3.0, 3.0], [3839, 2159]);
        assert_eq!(edge_4k.len(), 9);
        assert_eq!(edge_4k[0], [3837, 2157]);
        assert_eq!(edge_4k[8], [3839, 2159]);

        // Anisotropic mismatches: 3x on X and 1x or 0.5x on Y avoid redundant Y taps and stay clamped.
        assert_eq!(coords([1, 2], [3.0, 1.0], [8, 4]), vec![[3, 2], [4, 2], [5, 2]]);
        assert_eq!(coords([1, 3], [3.0, 0.5], [8, 4]), vec![[3, 1], [4, 1], [5, 1]]);
        // Large scale (>4x) caps at 4x4 taps while covering both endpoints inside max_coord.
        let wide = coords([0, 0], [6.0, 6.0], [5, 5]);
        assert_eq!(wide.len(), 16);
        assert_eq!(wide[0], [0, 0]);
        assert_eq!(wide[15], [5, 5]);
    }

    #[test]
    fn late_rr_creation_only_prepares_a_vacant_non_refused_sr_request() {
        let output = [1920, 1080];
        let sr = feature_request(Console::SeriesX, None, output, [1280, 720], output, true);
        for packed in [true, false] {
            let rr = super::FeatureRequest { packed: Some(packed), ..sr };
            assert!(super::standby_request(rr, false, None) == Some(sr));
            assert!(super::standby_request(rr, true, None).is_none());
            assert!(super::standby_request(rr, false, Some(sr)).is_none());
            let other = super::FeatureRequest { quality: 0, ..sr };
            let refused = Some(other);
            assert!(super::standby_request(rr, false, refused) == Some(sr));
            let mut slot = super::FeatureSlot { feature: None, refused, ..Default::default() };
            slot.install_standby(&None);
            assert!(slot.feature.is_none() && slot.refused == refused);
            slot.install_standby(&Some(std::sync::Arc::new(sr)));
            assert!(slot.feature.as_deref() == Some(&sr));
            assert!(super::standby_request(other, false, slot.refused).is_none());
        }
    }

    #[test]
    fn sr_prewarm_respects_budget_and_available_room() {
        assert!(!super::prewarm_room(8 << 30, 1 << 30));
        assert!(!super::prewarm_room(11 << 30, 10 << 30));
        assert!(!super::prewarm_room(11 << 30, 12 << 30));
        assert!(super::prewarm_room(11 << 30, 9 << 30));
    }

    #[test]
    fn sr_keep_and_prewarm_are_conservative_on_small_vram_and_respect_overrides() {
        assert!(!super::keep_sr_policy(None, None));
        assert!(!super::keep_sr_policy(None, Some(8 << 30)));
        assert!(!super::keep_sr_policy(None, Some(12 << 30)));
        assert!(super::keep_sr_policy(None, Some(16 << 30)));
        assert!(super::keep_sr_policy(Some(true), Some(8 << 30)));
        assert!(!super::keep_sr_policy(Some(false), Some(24 << 30)));

        assert!(!super::rr_prewarm_allowed(None, 11 << 30, 8 << 30, 0));
        assert!(!super::rr_prewarm_allowed(None, 12 << 30, 8 << 30, 0));
        assert!(super::rr_prewarm_allowed(None, 16 << 30, 12 << 30, 0));
        assert!(!super::rr_prewarm_allowed(None, 16 << 30, 14 << 30, super::RR_UNTRACKED_GUARD));
        assert!(super::rr_prewarm_allowed(Some(true), 11 << 30, 9 << 30, 0));
        assert!(!super::rr_prewarm_allowed(Some(true), 11 << 30, 9 << 30, super::RR_UNTRACKED_GUARD));
        assert!(!super::rr_prewarm_allowed(Some(false), 24 << 30, 4 << 30, 0));

        assert!(!super::retire_idle_policy(None, None));
        assert!(super::retire_idle_policy(None, Some(8 << 30)));
        assert!(super::retire_idle_policy(None, Some(12 << 30)));
        assert!(!super::retire_idle_policy(None, Some(16 << 30)));
        assert!(!super::retire_idle_policy(Some(true), Some(8 << 30)));
        assert!(super::retire_idle_policy(Some(false), Some(24 << 30)));
    }

    #[test]
    fn sanitize_pre_exposure_guards_non_finite_and_non_positive() {
        assert_eq!(sanitize_pre_exposure(0.0), 1.0);
        assert_eq!(sanitize_pre_exposure(-0.0), 1.0);
        assert_eq!(sanitize_pre_exposure(-2.5), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::NAN), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::INFINITY), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::NEG_INFINITY), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::MIN_POSITIVE), f32::MIN_POSITIVE);
        assert_eq!(sanitize_pre_exposure(0.25), 0.25);
        assert_eq!(sanitize_pre_exposure(4.0), 4.0);
    }

    /// Each mode's render width on the title's grid, at the common output
    /// widths, gives that mode's perf-quality value.
    #[test]
    fn perf_quality_by_mode_on_the_grid() {
        let modes = [(1.0, 5), (0.77, 2), (2.0 / 3.0, 2), (0.58, 1), (0.5, 0), (1.0 / 3.0, 3)];
        for output in [1280, 1920, 2560, 3440, 3840] {
            for (scale, expected) in modes {
                let lines = (f64::from(output) * scale / 16.0 + 0.5).floor() as i32;
                let width = lines.min(output / 16).max(1) * 16;
                assert_eq!(perf_quality(width as f32 / output as f32), expected, "{output} at {scale}");
            }
        }
    }

    #[test]
    fn the_dlss_preset_is_a_letter_or_a_number_ngx_knows_else_refused() {
        // Unset or blank preserves NeoVI's Preset K default without warning.
        for value in [None, Some(""), Some("  "), Some("\t")] {
            assert_eq!(parse_preset(value), Ok(PRESET_K), "{value:?}");
            assert_eq!(parse_preset(value), Ok(11), "{value:?}");
        }
        assert_eq!(parse_preset(Some("L")), Ok(12));
        assert_eq!(parse_preset(Some(" k ")), Ok(11));
        assert_eq!(parse_preset(Some("M")), Ok(13));
        assert_eq!(parse_preset(Some("13")), Ok(13));
        assert_eq!(parse_preset(Some("0")), Ok(0));
        assert_eq!(parse_preset(Some("15")), Ok(15));
        // Refused with the trimmed value for the warning; caller falls back to Preset K.
        assert_eq!(parse_preset(Some("Z")), Err("Z"));
        assert_eq!(parse_preset(Some(" z ")), Err("z"));
        assert_eq!(parse_preset(Some("KL")), Err("KL"));
        assert_eq!(parse_preset(Some("16")), Err("16"));
        assert_eq!(parse_preset(Some("99")), Err("99"));
        assert_eq!(parse_preset(Some("-1")), Err("-1"));
        assert_eq!(parse_preset(Some("1.5")), Err("1.5"));
    }

    #[test]
    fn model_folder_trims_quotes_and_deduplicates_search_dirs() {
        for value in [None, Some(""), Some("  "), Some("\t"), Some(r#""""#)] {
            assert_eq!(folder_of(value.map(str::to_owned)), None, "{value:?}");
        }
        let named = Some(r"C:\Larp\bin\dlss".to_owned());
        assert_eq!(folder_of(named.clone()), named);
        for value in [r#""C:\Larp\bin\dlss""#, r"C:\Larp\bin\dlss ", r#" "C:\Larp\bin\dlss" "#] {
            assert_eq!(folder_of(Some(value.to_owned())), named, "{value:?}");
        }

        let mut dirs = Vec::new();
        push_unique_dir(&mut dirs, r"C:\Larp\bin\dlss");
        push_unique_dir(&mut dirs, r"c:/larp/bin/dlss/");
        push_unique_dir(&mut dirs, "   ");
        push_unique_dir(&mut dirs, r"C:\Larp\bin\streamline");
        assert_eq!(dirs, vec![r"C:\Larp\bin\dlss", r"C:\Larp\bin\streamline"]);
    }

    #[test]
    fn unavailable_reports_only_the_selected_runtime_error() {
        use super::{DEFAULT, OnceLock, unavailable};
        let errors = ["ngx", "ffx", "intel"].map(|s| OnceLock::from(s.to_owned()));
        for (backend, detail) in [(DLSS, "DLSS: ngx"), (FSR, "FSR: ffx"), (XESS, "XeSS: intel")] {
            assert_eq!(unavailable(backend, "none", &errors), format!("Not there: none. {detail}."));
        }
        for backend in [DEFAULT, OWN, 4] {
            assert_eq!(unavailable(backend, "none", &errors), "Not there: none.");
        }
        assert_eq!(unavailable(DLSS, "no hooks", &[OnceLock::new()]), "Not there: no hooks.");
    }

    #[test]
    fn reset_request_waits_for_render_phases() {
        use super::{NOT_TAKEN, should_raise_reset_request};
        assert!(!should_raise_reset_request(0x1000, 1, 2, false));
        assert!(!should_raise_reset_request(0, 1, 2, true));
        assert!(!should_raise_reset_request(0x1000, NOT_TAKEN, 2, true));
        assert!(!should_raise_reset_request(0x1000, 2, 2, true));
        assert!(should_raise_reset_request(0x1000, 1, 2, true));
    }

    #[test]
    fn default_preset_selects_e_on_low_vram_and_k_above_6656_mib() {
        let gib8 = 8u64 << 30;
        let gib6 = 6u64 << 30;
        for name in [
            "NVIDIA GeForce RTX 2070 SUPER",
            "NVIDIA GeForce RTX 3060 Laptop GPU",
            "GeForce RTX 3080 Ti",
            "NVIDIA RTX A4500",
            "NVIDIA GeForce RTX 4090",
            "GeForce RTX 5080",
            "NVIDIA RTX 4000 Ada Generation",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "Unknown GPU",
        ] {
            assert_eq!(super::default_preset_for_adapter(name, gib8), super::PRESET_K, "{name}");
        }
        // Any GPU at or below 6656 MiB VRAM defaults to Preset E (CNN).
        for name in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 3060 Laptop GPU",
            "NVIDIA GeForce RTX 4050 Laptop GPU",
        ] {
            assert_eq!(super::default_preset_for_adapter(name, gib6), super::PRESET_E, "{name}");
        }
        assert_eq!(super::parse_preset_with_default(None, super::PRESET_E), Ok(super::PRESET_E));
        assert_eq!(super::parse_preset_with_default(Some("default"), super::PRESET_E), Ok(super::PRESET_E));
        assert_eq!(super::parse_preset_with_default(Some("auto"), super::PRESET_E), Ok(super::PRESET_E));
        assert_eq!(super::parse_preset_with_default(Some("K"), super::PRESET_E), Ok(super::PRESET_K));
        assert_eq!(super::parse_preset_with_default(Some("J"), super::PRESET_E), Ok(10));
        assert_eq!(super::parse_preset_with_default(Some("F"), super::PRESET_E), Ok(6));
        assert_eq!(super::parse_preset_with_default(None, super::PRESET_M), Ok(super::PRESET_M));
        assert_eq!(super::parse_preset_with_default(Some("K"), super::PRESET_M), Ok(super::PRESET_K));
        assert_eq!(super::parse_preset_with_default(Some("M"), super::PRESET_K), Ok(super::PRESET_M));
    }

    #[test]
    fn a_remake_waits_for_the_title_to_settle_then_for_the_release() {
        let ms = std::time::Duration::from_millis;
        assert_eq!(super::remake_step(ms(0), ms(1000), false, false, ms(0)), super::RemakeStep::Settling);
        assert_eq!(super::remake_step(ms(999), ms(1000), true, false, ms(999)), super::RemakeStep::Settling);
        assert_eq!(super::remake_step(ms(1000), ms(1000), true, false, ms(1000)), super::RemakeStep::Releasing);
        assert_eq!(super::remake_step(ms(1000), ms(1000), false, false, ms(1000)), super::RemakeStep::Make);
        assert_eq!(super::remake_step(ms(0), ms(0), true, false, super::REMAKE_MAX_WAIT), super::RemakeStep::Make);
    }

    #[test]
    fn a_zero_settle_makes_at_once_when_nothing_holds_the_old_feature() {
        let ms = std::time::Duration::from_millis;
        assert_eq!(super::remake_step(ms(0), ms(0), false, false, ms(0)), super::RemakeStep::Make);
        assert_eq!(super::remake_step(ms(0), ms(0), true, false, ms(10)), super::RemakeStep::Releasing);
    }

    #[test]
    fn a_survivor_of_the_timeout_holds_back_the_next_creation() {
        let ms = std::time::Duration::from_millis;
        assert_eq!(super::remake_step(ms(1000), ms(1000), true, true, super::REMAKE_MAX_WAIT), super::RemakeStep::Releasing);
        assert_eq!(super::remake_step(ms(1000), ms(1000), false, true, ms(0)), super::RemakeStep::Make);
    }

    #[test]
    fn repeated_timeouts_never_leave_more_than_two_features_alive() {
        use std::sync::{Arc, Weak};
        use std::time::Duration;
        let settle = Duration::from_millis(1000);
        let tick = Duration::from_millis(250);
        let mut lists: Vec<Arc<u32>> = Vec::new();
        let mut current: Option<Arc<u32>> = Some(Arc::new(0));
        lists.push(current.clone().unwrap());
        let (mut old, mut survivor): (Option<Weak<u32>>, Option<Weak<u32>>) = (None, None);
        let mut all: Vec<Weak<u32>> = vec![Arc::downgrade(current.as_ref().unwrap())];
        let mut gave_up = Duration::ZERO;
        let mut now = Duration::ZERO;
        let mut peak = 0;
        for change in 1..=3u32 {
            if let Some(c) = current.take() {
                old = Some(Arc::downgrade(&c));
                gave_up = now;
            }
            let since = now;
            let mut made = false;
            for _ in 0..(12_000 / 250) {
                now += tick;
                if made {
                    break;
                }
                let alive = old.as_ref().is_some_and(|w| w.strong_count() > 0);
                let sv = survivor.as_ref().is_some_and(|w| w.strong_count() > 0);
                if super::remake_step(now - since, settle, alive, sv, now - gave_up) == super::RemakeStep::Make {
                    if alive {
                        survivor = old.clone();
                    }
                    let f = Arc::new(change);
                    all.push(Arc::downgrade(&f));
                    lists.push(f.clone());
                    current = Some(f);
                    made = true;
                }
                peak = peak.max(all.iter().filter(|w| w.strong_count() > 0).count());
            }
            peak = peak.max(all.iter().filter(|w| w.strong_count() > 0).count());
            assert_eq!(made, change == 1, "change {change}");
        }
        assert!(peak <= 2, "peak {peak}");
        lists.remove(0);
        let alive = old.as_ref().is_some_and(|w| w.strong_count() > 0);
        let sv = survivor.as_ref().is_some_and(|w| w.strong_count() > 0);
        assert_eq!(super::remake_step(settle, settle, alive, sv, super::REMAKE_MAX_WAIT), super::RemakeStep::Make);
    }
}
