//! HDR10 presentation (`LARP_HDR=1` or `hdr = on` in `settings.ini`): queries
//! the host display's HDR luminance via `IDXGIOutput6::GetDesc1` for
//! `XDisplayTryEnableHdrMode` and configures the swap chain color space
//! (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
//!
//! Ported from Darner / bandaid (`hdr.rs`, GPL-3.0-or-later).

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HWND, LPARAM};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_COLOR_SPACE_TYPE, DXGI_FORMAT,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_HDR_METADATA_HDR10, DXGI_HDR_METADATA_TYPE_HDR10,
    DXGI_HDR_METADATA_TYPE_NONE, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3,
    IDXGISwapChain4,
};
use windows::Win32::Graphics::Gdi::{HMONITOR, MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::WindowsAndMessaging::{EnumWindows, GetWindowThreadProcessId, IsWindowVisible};
use windows::core::{BOOL, Interface};

static HDR_ACTIVE: AtomicBool = AtomicBool::new(false);
static SCRGB_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Setting override from `settings.ini` (`0` = unset, `1` = off, `2` = on).
static HDR_ASKED: AtomicU8 = AtomicU8::new(0);

/// Sets the HDR10 preference from `settings.ini` (before the first HDR query).
pub fn ask_hdr(on: bool) {
    HDR_ASKED.store(if on { 2 } else { 1 }, Ordering::Release);
}

/// Whether HDR10 output was opted in via `LARP_HDR=1` or `settings.ini` (`hdr = on`).
pub fn hdr_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_HDR") {
            return asked_on(&v);
        }
        if let Ok(v) = std::env::var("DARNER_HDR") {
            return asked_on(&v);
        }
        HDR_ASKED.load(Ordering::Acquire) == 2
    })
}

fn asked_on(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

/// Whether the swap chain is currently presenting in HDR10 (PQ / BT.2020).
pub fn hdr_active() -> bool {
    HDR_ACTIVE.load(Ordering::Relaxed)
}

/// Whether the swap chain is currently presenting in linear scRGB
/// (`DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709` on `DXGI_FORMAT_R16G16B16A16_FLOAT`).
pub(crate) fn scrgb_active() -> bool {
    SCRGB_ACTIVE.load(Ordering::Relaxed)
}

fn scrgb_for_color_space(format: DXGI_FORMAT, cs: DXGI_COLOR_SPACE_TYPE, ok: bool) -> bool {
    ok && format == DXGI_FORMAT_R16G16B16A16_FLOAT && cs == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
}

fn target_color_space(format: DXGI_FORMAT, hdr_display: bool) -> DXGI_COLOR_SPACE_TYPE {
    if hdr_display {
        if format == DXGI_FORMAT_R10G10B10A2_UNORM {
            return DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        }
        if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
            return DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
        }
    }
    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
}

/// Status string for the in-game F10 settings menu.
pub fn status() -> String {
    if hdr_active() {
        format!("Active: HDR10 (paper white {:.0} nits).", paper_white())
    } else if hdr_enabled() {
        "Requested, but Windows HDR is off on this display (running SDR).".into()
    } else {
        String::new()
    }
}

/// SDR UI paper white brightness in nits on an HDR10 output (`LARP_HDR_PAPER_WHITE`, 80..=500, default 150).
pub fn paper_white() -> f32 {
    static NITS: OnceLock<f32> = OnceLock::new();
    *NITS.get_or_init(|| {
        std::env::var("LARP_HDR_PAPER_WHITE")
            .or_else(|_| std::env::var("DARNER_HDR_PAPER_WHITE"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(150.0)
            .clamp(80.0, 500.0)
    })
}

/// SMPTE ST 2084 constants.
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

/// Linear BT.709 to linear BT.2020 (rows applied to a column r, g, b).
const P709_TO_P2020: [[f64; 3]; 3] = [
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
];

/// SMPTE ST 2084 inverse EOTF: nits (0 to 10000) to the 0 to 1 PQ signal.
pub(crate) fn pq_encode(nits: f64) -> f64 {
    let y = if nits.is_finite() { nits.clamp(0.0, 10000.0) / 10000.0 } else { 0.0 };
    let p = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2)
}

/// Piecewise sRGB EOTF (IEC 61966-2-1), matching `overlay.rs` and `dlss/nr/shader.hlsl`.
fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// An SDR colour (8-bit, sRGB, BT.709) as an R10G10B10A2 word on an
/// HDR10 output: BT.2020 in PQ, its white at `white` nits.
pub(crate) fn pq_word([r, g, b]: [u8; 3], white: f32) -> u32 {
    let lin = [r, g, b].map(|c| srgb_to_linear(f64::from(c) / 255.0));
    let code = |row: &[f64; 3]| {
        let l = row[0] * lin[0] + row[1] * lin[1] + row[2] * lin[2];
        (pq_encode(l * f64::from(white)) * 1023.0).round() as u32
    };
    let [cr, cg, cb] = P709_TO_P2020.each_ref().map(code);
    cr | cg << 10 | cb << 20 | 3 << 30
}

/// First visible top-level window of this process, matching `host::title_window`.
fn game_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> BOOL {
        let mut process = 0;
        // SAFETY: window handle from EnumWindows; `found` points to our local `Option<HWND>`.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == GetCurrentProcessId() && IsWindowVisible(hwnd).as_bool() {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: `visit` only writes `found`, which lives for the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

fn monitor_for_window(hwnd: HWND) -> Option<HMONITOR> {
    // SAFETY: plain Win32 query on a window handle.
    let monitor = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    (!monitor.0.is_null()).then_some(monitor)
}

/// The display to go by: the output containing `monitor` when known, else the
/// first HDR output on the host device's adapter, else the first HDR output on
/// any adapter, else the first output.
fn output_desc_for_monitor(monitor: Option<HMONITOR>) -> Option<DXGI_OUTPUT_DESC1> {
    let host_luid = crate::host::host().map(|h| {
        // SAFETY: live host D3D12 device.
        let l = unsafe { h.device.GetAdapterLuid() };
        (l.LowPart, l.HighPart)
    });
    let mut all = Vec::new();
    // SAFETY: DXGI calls on interfaces we own.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        for a in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(a) else { break };
            let on_host = host_luid.is_some_and(|(lo, hi)| {
                adapter
                    .GetDesc1()
                    .ok()
                    .is_some_and(|d| (d.AdapterLuid.LowPart, d.AdapterLuid.HighPart) == (lo, hi))
            });
            for o in 0.. {
                let Ok(output) = adapter.EnumOutputs(o) else { break };
                if let Some(desc) = output.cast::<IDXGIOutput6>().ok().and_then(|o6| o6.GetDesc1().ok()) {
                    all.push((on_host, desc));
                }
            }
        }
    }
    let picked = pick_output_for_monitor(
        &all,
        monitor,
        |(_, d)| d.Monitor,
        |(on_host, d)| *on_host && d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
    )
    .or_else(|| {
        pick_output(&all, |(_, d)| d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
    })?;
    // If monitor matched nothing and the host adapter had no HDR output, check
    // whether another adapter is in HDR before falling back to entry 0.
    let picked = if monitor.is_none_or(|m| all[picked].1.Monitor != m)
        && all[picked].1.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
    {
        pick_output(&all, |(_, d)| d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
            .unwrap_or(picked)
    } else {
        picked
    };
    Some(all[picked].1)
}

fn swap_chain_output_desc(swap_chain: &IDXGISwapChain3) -> Option<DXGI_OUTPUT_DESC1> {
    // SAFETY: DXGI queries on our live swap chain.
    unsafe {
        if let Ok(output) = swap_chain.GetContainingOutput()
            && let Ok(o6) = output.cast::<IDXGIOutput6>()
            && let Ok(desc) = o6.GetDesc1()
        {
            return Some(desc);
        }
        if let Ok(hwnd) = swap_chain.GetHwnd()
            && let Some(monitor) = monitor_for_window(hwnd)
        {
            return output_desc_for_monitor(Some(monitor));
        }
    }
    None
}

fn pick_output_for_monitor<T, M: PartialEq>(
    all: &[T],
    target: Option<M>,
    monitor: impl Fn(&T) -> M,
    hdr: impl Fn(&T) -> bool,
) -> Option<usize> {
    if let Some(target) = target
        && let Some(idx) = all.iter().position(|d| monitor(d) == target)
    {
        return Some(idx);
    }
    pick_output(all, hdr)
}

fn pick_output<T>(all: &[T], hdr: impl Fn(&T) -> bool) -> Option<usize> {
    all.iter().position(hdr).or((!all.is_empty()).then_some(0))
}

fn metadata([min, max, max_full]: [f32; 3]) -> DXGI_HDR_METADATA_HDR10 {
    let xy = |x: f64, y: f64| [(x * 50000.0).round() as u16, (y * 50000.0).round() as u16];
    let nits = |n: f32| n.clamp(0.0, 10000.0).round() as u16;
    DXGI_HDR_METADATA_HDR10 {
        RedPrimary: xy(0.708, 0.292),
        GreenPrimary: xy(0.170, 0.797),
        BluePrimary: xy(0.131, 0.046),
        WhitePoint: xy(0.3127, 0.3290),
        MaxMasteringLuminance: max.clamp(0.0, 10000.0).round() as u32,
        MinMasteringLuminance: (min.clamp(0.0, 1.0) * 10000.0).round() as u32,
        MaxContentLightLevel: nits(max),
        MaxFrameAverageLightLevel: nits(max_full),
    }
}

fn info_from_desc(d: &DXGI_OUTPUT_DESC1) -> Option<[f32; 3]> {
    tracing::info!(
        color_space = d.ColorSpace.0,
        min_nits = d.MinLuminance,
        max_nits = d.MaxLuminance,
        max_full_nits = d.MaxFullFrameLuminance,
        "HDR display output queried via DXGI"
    );
    if d.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
        tracing::warn!(
            color_space = d.ColorSpace.0,
            "HDR: Windows display is not in HDR mode; falling back to SDR"
        );
        return None;
    }
    let override_max = std::env::var("LARP_HDR_MAX_NITS")
        .or_else(|_| std::env::var("DARNER_HDR_MAX_NITS"))
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .map(|n| n.clamp(200.0, 10_000.0));
    let min = if d.MinLuminance > 0.0 && d.MinLuminance.is_finite() {
        d.MinLuminance
    } else {
        0.001
    };
    let mut max = if d.MaxLuminance > 100.0 && d.MaxLuminance.is_finite() {
        d.MaxLuminance
    } else {
        1000.0
    };
    let mut max_full = if d.MaxFullFrameLuminance > 100.0 && d.MaxFullFrameLuminance.is_finite() {
        d.MaxFullFrameLuminance
    } else {
        max
    };
    if let Some(m) = override_max {
        max = m;
        max_full = max_full.min(m);
    }
    Some([min, max, max_full])
}

/// Cached `(monitor_key, timestamp, luminance_info)` refreshed on swap-chain
/// color-space updates or after [`CACHE_TTL`] so monitor moves and live
/// Windows HDR toggles (`Win+Alt+B`) are picked up without enumerating windows
/// every frame.
const CACHE_TTL: Duration = Duration::from_secs(1);
static DISPLAY_CACHE: Mutex<Option<(usize, Instant, Option<[f32; 3]>)>> = Mutex::new(None);

/// Clears the cached monitor HDR description so the next [`display_info`]
/// query re-reads the current monitor's capabilities immediately after a
/// monitor move or display change.
pub(crate) fn invalidate_cache() {
    *DISPLAY_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Host display HDR luminance `[min, max, max_full_frame]` in nits when
/// HDR10 is opted in and the monitor showing the game window is in HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    if !hdr_enabled() {
        return None;
    }
    let now = Instant::now();
    if let Some((_, cached_at, cached)) = *DISPLAY_CACHE.lock().unwrap_or_else(|e| e.into_inner())
        && now.duration_since(cached_at) < CACHE_TTL
    {
        return cached;
    }
    let monitor = game_window().and_then(monitor_for_window);
    let key = monitor.map_or(0, |m| m.0 as usize);
    let Some(d) = output_desc_for_monitor(monitor) else {
        tracing::warn!("HDR: could not query DXGI output; falling back to SDR");
        *DISPLAY_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, now, None));
        return None;
    };
    let info = info_from_desc(&d);
    *DISPLAY_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, now, info));
    info
}

/// Configures the swap chain color space for HDR10 (`DXGI_FORMAT_R10G10B10A2_UNORM`)
/// or linear scRGB (`DXGI_FORMAT_R16G16B16A16_FLOAT`) when HDR is active on the
/// output containing `swap_chain`, falling back to SDR (`G22_NONE_P709`) otherwise.
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let query_hdr = match format {
        DXGI_FORMAT_R10G10B10A2_UNORM => hdr_enabled(),
        DXGI_FORMAT_R16G16B16A16_FLOAT => hdr_enabled() || scrgb_active(),
        _ => false,
    };
    let info = if query_hdr {
        match swap_chain_output_desc(swap_chain) {
            Some(d) => {
                let info = info_from_desc(&d);
                *DISPLAY_CACHE.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some((d.Monitor.0 as usize, Instant::now(), info));
                info
            }
            None => {
                *DISPLAY_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = None;
                display_info()
            }
        }
    } else {
        None
    };
    let cs = target_color_space(format, info.is_some());
    let want_hdr = cs == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    let want_scrgb = cs == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
    let ok = unsafe { swap_chain.SetColorSpace1(cs) }.is_ok();
    let now_hdr = want_hdr && ok;
    let now_scrgb = scrgb_for_color_space(format, cs, ok);
    let was_scrgb = SCRGB_ACTIVE.swap(now_scrgb, Ordering::Relaxed);
    let was_hdr = HDR_ACTIVE.swap(now_hdr, Ordering::Relaxed);
    if now_hdr {
        if let (Some(info), Ok(sc4)) = (info, swap_chain.cast::<IDXGISwapChain4>()) {
            let m = metadata(info);
            // SAFETY: our live swap chain; the struct's own bytes (plain integers).
            let set = unsafe {
                let bytes = std::slice::from_raw_parts(
                    std::ptr::from_ref(&m).cast::<u8>(),
                    std::mem::size_of_val(&m),
                );
                sc4.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_HDR10, Some(bytes))
            };
            if let Err(e) = set {
                tracing::debug!(error = %e, "swap chain: HDR10 metadata not set");
            }
        }
        tracing::info!(
            paper_white = paper_white(),
            "swap chain: HDR10 (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) active"
        );
    } else {
        // SAFETY: our live swap chain; `DXGI_HDR_METADATA_TYPE_NONE` takes no payload.
        if was_hdr
            && let Ok(sc4) = swap_chain.cast::<IDXGISwapChain4>()
            && let Err(e) = unsafe { sc4.SetHDRMetaData(DXGI_HDR_METADATA_TYPE_NONE, None) }
        {
            tracing::debug!(error = %e, "swap chain: HDR10 metadata not cleared");
        }
        if now_scrgb {
            tracing::info!(
                paper_white = paper_white(),
                "swap chain: scRGB (DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709) active"
            );
        } else if want_hdr {
            tracing::warn!("swap chain: SetColorSpace1(HDR10) failed; presenting SDR");
        } else if want_scrgb {
            tracing::warn!("swap chain: SetColorSpace1(scRGB) failed; presenting SDR");
        } else if (was_hdr || was_scrgb) && ok {
            tracing::info!("swap chain: reverted to SDR (DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_ends_and_order() {
        assert!(pq_encode(0.0) < 1e-5);
        assert!((pq_encode(10000.0) - 1.0).abs() < 1e-9);
        let mut last = -1.0;
        for n in [0.0, 0.1, 1.0, 80.0, 203.0, 1000.0, 4000.0, 10000.0] {
            let v = pq_encode(n);
            assert!(v > last);
            last = v;
        }
        assert_eq!(pq_encode(f64::NAN), pq_encode(0.0));
        assert_eq!(pq_encode(20000.0), pq_encode(10000.0));
    }

    #[test]
    fn pq_matches_st_2084() {
        for (nits, code) in [(80.0, 497), (100.0, 520), (203.0, 594), (400.0, 668), (1000.0, 769), (10000.0, 1023)] {
            assert_eq!((pq_encode(nits) * 1023.0).round() as u32, code, "{nits} nits");
        }
    }

    #[test]
    fn panel_white_is_paper_white_and_black_is_black() {
        let white = pq_word([255, 255, 255], 203.0);
        assert_eq!(white >> 30, 3);
        for channel in [white & 1023, (white >> 10) & 1023, (white >> 20) & 1023] {
            assert_eq!(channel, 594);
        }
        assert_eq!(pq_word([0, 0, 0], 203.0), 3 << 30);
    }

    #[test]
    fn scrgb_active_requires_rgba16f_g10_and_success() {
        assert!(scrgb_for_color_space(
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
            true,
        ));
        assert!(!scrgb_for_color_space(
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
            false,
        ));
        assert!(!scrgb_for_color_space(
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
            true,
        ));
        assert!(!scrgb_for_color_space(
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
            true,
        ));
        assert!(!scrgb_for_color_space(
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
            true,
        ));
    }

    #[test]
    fn target_color_space_preserves_scrgb_on_hdr_display() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

        let scrgb = target_color_space(DXGI_FORMAT_R16G16B16A16_FLOAT, true);
        assert_eq!(scrgb, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709);
        assert!(scrgb_for_color_space(DXGI_FORMAT_R16G16B16A16_FLOAT, scrgb, true));

        let sdr_fp16 = target_color_space(DXGI_FORMAT_R16G16B16A16_FLOAT, false);
        assert_eq!(sdr_fp16, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
        assert!(!scrgb_for_color_space(DXGI_FORMAT_R16G16B16A16_FLOAT, sdr_fp16, true));

        assert_eq!(
            target_color_space(DXGI_FORMAT_R10G10B10A2_UNORM, true),
            DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
        );
        assert_eq!(
            target_color_space(DXGI_FORMAT_R10G10B10A2_UNORM, false),
            DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
        );
        assert_eq!(
            target_color_space(DXGI_FORMAT_R8G8B8A8_UNORM, true),
            DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
        );
    }

    #[test]
    fn an_hdr_display_is_picked_before_the_first() {
        assert_eq!(pick_output(&[false, true, true], |&h| h), Some(1));
        assert_eq!(pick_output(&[false, false], |&h| h), Some(0));
        assert_eq!(pick_output::<bool>(&[], |&h| h), None);
    }

    #[test]
    fn window_monitor_takes_priority_over_other_hdr_displays() {
        let outputs = [(10usize, false), (20usize, true)];
        assert_eq!(pick_output_for_monitor(&outputs, Some(10), |o| o.0, |o| o.1), Some(0));
        assert_eq!(pick_output_for_monitor(&outputs, Some(20), |o| o.0, |o| o.1), Some(1));
        assert_eq!(pick_output_for_monitor(&outputs, Some(99), |o| o.0, |o| o.1), Some(1));
        assert_eq!(pick_output_for_monitor(&outputs, None, |o| o.0, |o| o.1), Some(1));
    }

    #[test]
    fn hdr_is_asked_for_by_1_or_on() {
        for v in ["1", "1 ", " 1", "on", "ON", "true"] {
            assert!(asked_on(v), "{v:?} asks for HDR");
        }
        for v in ["", "0", " 0 ", "off", "false"] {
            assert!(!asked_on(v), "{v:?} does not");
        }
    }
}
