//! Intel XeSS frame generation (`LARP_XESS_FG=<2..4>`, the multiplier: 2x to 4x, within what the card offers) from
//! Intel's `libxess_fg.dll` and `libxell.dll` in `LARP_XESS_PATH`. Unlike [`crate::dlssfg`], whose own pacer shows
//! the frames it generates, XeSS FG is a swap chain: Intel's proxy is made in place of ours ([`swap_chain`]) and
//! generates and paces the frames itself at each present. It needs Intel's latency library (XeLL) beside it, whose
//! markers carry each frame's present id.
//!
//! Each frame's inputs are the ones the upscaler's dispatch gives frame generation ([`crate::dlssfg::dispatched`]:
//! our copies of its depth and motion vectors, its jitter and motion-vector scale, the camera), tagged on the list
//! that copies the frame into the back buffer ([`tag`]), with the picture before the title's interface planes as the
//! HUD-less picture: the interface is kept out of the generated frames. Works with any upscaler of the layer's (FSR,
//! XeSS, DLSS), not with the title's own (no dispatch of ours gives the inputs).
//!
//! Ported from MrEikka/jaxe (GPL-3.0, as larp), `crates/jaxe-gpu/src/xefg.rs`. While its swap chain presents,
//! FSR/DLSS frame generation ([`crate::dlssfg`]) and AMD's swap chain ([`crate::fsrfg`]) stay off: one generator.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATES, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3, IDXGISwapChain4};
use windows::core::{GUID, Interface};

type Handle = *mut c_void;
type LogFn = unsafe extern "C" fn(*const c_char, u32, *mut c_void);

const SUCCESS: i32 = 0;
// xefg_swapchain.h, xefg_swapchain_d3d12.h, xell.h (XeSS SDK 3.0).
const INIT_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_JITTERED_MV: u32 = 1 << 4;
const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;
const RES_UI: u32 = 3;
const RV_ONLY_NOW: u32 = 1;
/// `XEFG_SWAPCHAIN_UI_MODE_AUTO`: selects `HUDLESS_UITEXTURE` when both
/// hudless color and UI texture are tagged, or `BACKBUFFER_HUDLESS` otherwise.
const UI_MODE_AUTO: u32 = 0;
/// `XEFG_SWAPCHAIN_UI_COMPOSITION_STATE_ENABLED`: required in XeSS 3.0+ for
/// `uiMode` to take effect (defaults to DISABLED otherwise).
const UI_COMPOSITION_ENABLED: u32 = 1;
const LOG_WARNING: u32 = 2;
const XELL_SIMULATION_START: u32 = 0;
const XELL_SIMULATION_END: u32 = 1;
const XELL_RENDERSUBMIT_START: u32 = 2;
const XELL_RENDERSUBMIT_END: u32 = 3;
const XELL_PRESENT_START: u32 = 4;
const XELL_PRESENT_END: u32 = 5;

#[repr(C)]
struct InitParams {
    application_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: u32,
}

#[repr(C)]
struct ResourceData {
    kind: u32,
    validity: u32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: i32,
}

#[repr(C)]
struct FrameConstants {
    view: [f32; 16],
    projection: [f32; 16],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    reset_history: u32,
    frame_render_time: f32,
}

#[repr(C)]
#[derive(Default)]
struct PresentStatus {
    frames_presented: u32,
    frame_gen_result: i32,
    is_frame_gen_enabled: u32,
}

#[repr(C)]
#[derive(Default)]
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
struct SleepParams {
    minimum_interval_us: u32,
    bits: u32,
}

const _: () = {
    assert!(size_of::<InitParams>() == 72);
    assert!(size_of::<ResourceData>() == 40);
    assert!(size_of::<FrameConstants>() == 152);
    assert!(size_of::<Properties>() == 40);
};

struct Api {
    create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    set_logging: unsafe extern "C" fn(Handle, u32, LogFn, *mut c_void) -> i32,
    set_latency: unsafe extern "C" fn(Handle, Handle) -> i32,
    init_from_desc: unsafe extern "C" fn(Handle, HWND, *const DXGI_SWAP_CHAIN_DESC1, *const c_void, *mut c_void, *mut c_void, *const InitParams) -> i32,
    swap_chain_ptr: unsafe extern "C" fn(Handle, *const GUID, *mut *mut c_void) -> i32,
    properties: unsafe extern "C" fn(Handle, *mut Properties) -> i32,
    set_interpolated: unsafe extern "C" fn(Handle, u32) -> i32,
    set_enabled: unsafe extern "C" fn(Handle, u32) -> i32,
    tag_resource: unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32,
    tag_constants: unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32,
    set_present_id: unsafe extern "C" fn(Handle, u32) -> i32,
    last_status: unsafe extern "C" fn(Handle, *mut PresentStatus) -> i32,
    set_ui_composition: Option<unsafe extern "C" fn(Handle, u32) -> i32>,
    destroy: Option<unsafe extern "C" fn(Handle) -> i32>,
    xell_create: unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32,
    xell_destroy: Option<unsafe extern "C" fn(Handle) -> i32>,
    xell_sleep_mode: unsafe extern "C" fn(Handle, *const SleepParams) -> i32,
    xell_sleep: unsafe extern "C" fn(Handle, u32) -> i32,
    xell_marker: unsafe extern "C" fn(Handle, u32, u32) -> i32,
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static VERSION: OnceLock<String> = OnceLock::new();

/// The multiplier asked for (`LARP_XESS_FG` or `settings.ini` `frame_generator = xess`:
/// 2 to 4; anything else: off).
fn asked() -> u32 {
    static ASKED: OnceLock<u32> = OnceLock::new();
    *ASKED.get_or_init(|| match std::env::var("LARP_XESS_FG") {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .trim_end_matches(['x', 'X'])
            .parse()
            .ok()
            .filter(|n| (2..=4).contains(n))
            .unwrap_or(0),
        _ => crate::dlssfg::asked_xess_multiplier(),
    })
}

/// XeSS frame generation is asked for in this run (the upscaler dispatch then gathers its inputs).
pub(crate) fn on() -> bool {
    asked() > 0
}

/// Intel's swap chain presents in this run (made at the swap chain's creation). Read without [`RUNNING`]'s lock: the
/// presenting thread holds it through XeLL's wait ([`sleep`]), and other threads ask this each frame.
pub(crate) fn presents() -> bool {
    PRESENTS.load(Acquire)
}

/// Whether [`swap_chain`] attempted creation for XeSS FG and failed. Cleared
/// only if a subsequent call succeeds.
pub(crate) fn failed() -> bool {
    CREATE_FAILED.load(Acquire)
}

static PRESENTS: AtomicBool = AtomicBool::new(false);
static CREATE_FAILED: AtomicBool = AtomicBool::new(false);

/// The frames shown to each of the title's while XeSS FG generates now (0: not generating).
static SHOWN_EACH: AtomicU32 = AtomicU32::new(0);
/// If the user asked for a higher multiplier than Intel's SDK allows on this GPU
/// (e.g. 3x/4x on NVIDIA/AMD, where Intel caps `libxess_fg` to 2x), stores the
/// capped multiplier (`> 0`) so the overlay and logs can explain why.
static CAPPED_TO: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);

/// For the overlay: XeSS FG's version and the multiplier while it generates.
pub(crate) fn status() -> Option<(String, u32)> {
    let each = SHOWN_EACH.load(Relaxed);
    (each > 1).then(|| (VERSION.get().cloned().unwrap_or_default(), each))
}

/// If XeSS FG was clamped below the requested multiplier (Intel caps non-Intel
/// GPUs at 2x), returns `(requested, active)`.
pub(crate) fn capped() -> Option<(u32, u32)> {
    let cap = CAPPED_TO.load(Relaxed);
    (cap > 0 && asked() > cap).then(|| (asked(), cap))
}

fn resolve_xess_dir() -> Result<std::path::PathBuf, String> {
    if let Ok(p) = std::env::var("LARP_XESS_PATH") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Ok(std::path::PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        for candidate in [parent.join("xess"), parent.to_path_buf()] {
            if candidate.join("libxess_fg.dll").is_file() && candidate.join("libxell.dll").is_file() {
                return Ok(candidate);
            }
        }
    }
    Err("LARP_XESS_PATH unset (and libxess_fg.dll/libxell.dll not found beside exe or in xess\\)".to_owned())
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    let dir = resolve_xess_dir()?;
    let dir = dir.to_string_lossy();
    let open = |name: &str| -> Result<_, String> {
        let path = format!(r"{}\{name}", dir.trim_end_matches(['\\', '/']));
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() { Err(format!("no {path}")) } else { Ok(module) }
    };
    let xell = open("libxell.dll")?;
    let fg = open("libxess_fg.dll")?;
    let find = |m, name: &CStr| -> Result<usize, String> {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(m, name.as_ptr().cast()) }.map(|f| f as usize).ok_or_else(|| format!("no {}", name.to_string_lossy()))
    };
    let find_opt = |m, name: &CStr| -> Option<usize> {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(m, name.as_ptr().cast()) }.map(|f| f as usize)
    };
    macro_rules! f {
        ($m:expr, $n:literal) => {
            // SAFETY: the SDK's export of the field's signature.
            unsafe { std::mem::transmute::<usize, _>(find($m, $n)?) }
        };
    }
    let mut v = Version::default();
    let get_version: unsafe extern "C" fn(*mut Version) -> i32 = f!(fg, c"xefgSwapChainGetVersion");
    // SAFETY: room for the answer.
    if unsafe { get_version(&mut v) } == SUCCESS {
        let _ = VERSION.set(format!("{}.{}.{}", v.major, v.minor, v.patch));
    }
    Ok(Api {
        create: f!(fg, c"xefgSwapChainD3D12CreateContext"),
        set_logging: f!(fg, c"xefgSwapChainSetLoggingCallback"),
        set_latency: f!(fg, c"xefgSwapChainSetLatencyReduction"),
        init_from_desc: f!(fg, c"xefgSwapChainD3D12InitFromSwapChainDesc"),
        swap_chain_ptr: f!(fg, c"xefgSwapChainD3D12GetSwapChainPtr"),
        properties: f!(fg, c"xefgSwapChainGetProperties"),
        set_interpolated: f!(fg, c"xefgSwapChainSetNumInterpolatedFrames"),
        set_enabled: f!(fg, c"xefgSwapChainSetEnabled"),
        tag_resource: f!(fg, c"xefgSwapChainD3D12TagFrameResource"),
        tag_constants: f!(fg, c"xefgSwapChainTagFrameConstants"),
        set_present_id: f!(fg, c"xefgSwapChainSetPresentId"),
        last_status: f!(fg, c"xefgSwapChainGetLastPresentStatus"),
        // SAFETY: optional XeSS 3.0+ / destroy exports matching `xefg_swapchain.h` and `xell.h`.
        set_ui_composition: find_opt(fg, c"xefgSwapChainSetUiCompositionState")
            .map(|p| unsafe { std::mem::transmute(p) }),
        destroy: find_opt(fg, c"xefgSwapChainDestroy").map(|p| unsafe { std::mem::transmute(p) }),
        xell_create: f!(xell, c"xellD3D12CreateContext"),
        xell_destroy: find_opt(xell, c"xellDestroyContext").map(|p| unsafe { std::mem::transmute(p) }),
        xell_sleep_mode: f!(xell, c"xellSetSleepMode"),
        xell_sleep: f!(xell, c"xellSleep"),
        xell_marker: f!(xell, c"xellAddMarkerData"),
    })
}

fn api() -> Option<&'static Api> {
    match API.get_or_init(load) {
        Ok(api) => Some(api),
        Err(why) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(why, "XeSS frame generation: not loaded; frames are presented as they are");
            }
            None
        }
    }
}

unsafe extern "C" fn log(message: *const c_char, level: u32, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: the SDK passes a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    if level >= 3 {
        tracing::warn!(%text, "XeSS frame generation");
    } else {
        tracing::info!(%text, "XeSS frame generation");
    }
}

/// Live XeLL handle published once `swap_chain` succeeds so update/submit
/// threads can invoke `xellSleep` and markers without holding `RUNNING`.
static XELL_HANDLE: AtomicUsize = AtomicUsize::new(0);
static XELL_NEXT_ID: AtomicU32 = AtomicU32::new(0);
static XELL_TICK_ID: AtomicU32 = AtomicU32::new(0);
static XELL_FLIPPED: AtomicU32 = AtomicU32::new(0);
static XELL_BUILT: AtomicU32 = AtomicU32::new(0);
static XELL_TICK_HOOKS_SEEN: AtomicBool = AtomicBool::new(false);
static XELL_SLEEP_US_TOTAL: AtomicU64 = AtomicU64::new(0);
static XELL_SLEEP_US_MAX: AtomicU32 = AtomicU32::new(0);

#[derive(Default)]
struct XellQueue {
    posted: VecDeque<u32>,
    current: Option<u32>,
}

const XELL_POSTED_MAX: usize = 4;

fn xell_queue() -> std::sync::MutexGuard<'static, XellQueue> {
    static QUEUE: OnceLock<Mutex<XellQueue>> = OnceLock::new();
    QUEUE.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

fn xell_next_id() -> u32 {
    loop {
        let prev = XELL_NEXT_ID.fetch_add(1, Relaxed);
        let next = prev.wrapping_add(1);
        if next != 0 {
            return next;
        }
    }
}

fn xell_handle() -> Option<Handle> {
    let raw = XELL_HANDLE.load(Acquire);
    (raw != 0).then_some(raw as Handle)
}

fn xell_sleep_unlocked(api: &Api, xell: Handle, id: u32) {
    let started = std::time::Instant::now();
    // SAFETY: live XeLL context that lives for the entire process; called without holding RUNNING.
    unsafe { (api.xell_sleep)(xell, id) };
    let us = started.elapsed().as_micros().min(u128::from(u32::MAX)) as u32;
    XELL_SLEEP_US_TOTAL.fetch_add(u64::from(us), Relaxed);
    XELL_SLEEP_US_MAX.fetch_max(us, Relaxed);
}

/// Called from `reflex::tick_begin` on the title's update thread while XeSS FG
/// presents: runs `xellSleep` off the presenting thread and emits
/// `XELL_SIMULATION_START` without holding `RUNNING`.
pub(crate) fn tick_begin() {
    let (Some(xell), Some(api)) = (xell_handle(), API.get().and_then(|r| r.as_ref().ok())) else {
        return;
    };
    XELL_TICK_HOOKS_SEEN.store(true, Relaxed);
    let id = xell_next_id();
    xell_sleep_unlocked(api, xell, id);
    XELL_TICK_ID.store(id, Relaxed);
    // SAFETY: live XeLL context.
    unsafe { (api.xell_marker)(xell, id, XELL_SIMULATION_START) };
}

pub(crate) fn tick_end() {
    let id = XELL_TICK_ID.swap(0, Relaxed);
    if id != 0
        && let (Some(xell), Some(api)) = (xell_handle(), API.get().and_then(|r| r.as_ref().ok()))
    {
        // SAFETY: live XeLL context.
        unsafe { (api.xell_marker)(xell, id, XELL_SIMULATION_END) };
    }
}

pub(crate) fn frame_built() {
    let id = XELL_TICK_ID.load(Relaxed);
    if id != 0 && XELL_FLIPPED.swap(id, Relaxed) != id {
        XELL_BUILT.store(id, Relaxed);
    }
}

pub(crate) fn frame_posted(token: u64) {
    let built = XELL_BUILT.swap(0, Relaxed);
    if token != 0 || xell_handle().is_none() {
        return;
    }
    let id = if built != 0 { built } else { xell_next_id() };
    let mut q = xell_queue();
    q.posted.push_back(id);
    while q.posted.len() > XELL_POSTED_MAX {
        q.posted.pop_front();
    }
}

pub(crate) fn submit_begin() {
    let (Some(xell), Some(api)) = (xell_handle(), API.get().and_then(|r| r.as_ref().ok())) else {
        return;
    };
    let id = {
        let mut q = xell_queue();
        let id = q.posted.pop_front().unwrap_or_else(xell_next_id);
        q.current = Some(id);
        id
    };
    // SAFETY: live XeLL context.
    unsafe { (api.xell_marker)(xell, id, XELL_RENDERSUBMIT_START) };
}

/// The running context: XeSS FG's and XeLL's, the active present id both carry,
/// and the flags it was made with.
struct Running {
    fg: Handle,
    xell: Handle,
    id: u32,
    last_present_id: u32,
    flags: u32,
    enabled: bool,
    tagged: bool,
    last_tag: Option<std::time::Instant>,
    /// The frame id last given to fallback `xellSleep` when tick hooks are absent.
    slept: Option<u32>,
    meter: Meter,
}

impl Drop for Running {
    fn drop(&mut self) {
        let fg = std::mem::replace(&mut self.fg, null_mut());
        let xell = std::mem::replace(&mut self.xell, null_mut());
        if !xell.is_null() {
            let _ = XELL_HANDLE.compare_exchange(xell as usize, 0, Release, Relaxed);
        }
        PRESENTS.store(false, Release);
        let Some(api) = API.get().and_then(|r| r.as_ref().ok()) else {
            return;
        };
        if !fg.is_null()
            && let Some(destroy) = api.destroy
        {
            // SAFETY: `fg` is uniquely owned by `self` and destroyed before `xell`
            // (matching `cleanup_all`); nulling prevents double destruction.
            unsafe { destroy(fg) };
        }
        if !xell.is_null()
            && let Some(destroy) = api.xell_destroy
        {
            // SAFETY: `xell` is uniquely owned by `self` and unpublished from
            // `XELL_HANDLE` before destruction.
            unsafe { destroy(xell) };
        }
    }
}

/// What a log line every 5 s says of the presents through Intel's swap chain: the times between them, the pictures
/// shown, XeLL's waits, and the frames generation paused for (no inputs, or switched off and on again).
struct Meter {
    start: std::time::Instant,
    last: Option<std::time::Instant>,
    presents: u32,
    shown: u64,
    longest_ms: f32,
    over_50: u32,
    over_100: u32,
    untagged: u32,
    pauses: u32,
    sleep_ms: f64,
    sleep_longest_ms: f32,
}

impl Meter {
    fn new() -> Meter {
        Meter {
            start: std::time::Instant::now(),
            last: None,
            presents: 0,
            shown: 0,
            longest_ms: 0.0,
            over_50: 0,
            over_100: 0,
            untagged: 0,
            pauses: 0,
            sleep_ms: 0.0,
            sleep_longest_ms: 0.0,
        }
    }

    fn presented(&mut self, shown: u32) {
        let now = std::time::Instant::now();
        if let Some(last) = self.last {
            let ms = now.duration_since(last).as_secs_f32() * 1000.0;
            self.longest_ms = self.longest_ms.max(ms);
            self.over_50 += u32::from(ms > 50.0);
            self.over_100 += u32::from(ms > 100.0);
        }
        self.last = Some(now);
        self.presents += 1;
        self.shown += u64::from(shown.max(1));
        let secs = now.duration_since(self.start).as_secs_f64();
        if secs >= 5.0 {
            let sleep_ms = XELL_SLEEP_US_TOTAL.swap(0, Relaxed) as f64 / 1000.0;
            let sleep_max_ms = XELL_SLEEP_US_MAX.swap(0, Relaxed) as f32 / 1000.0;
            tracing::info!(
                "XeSS frame generation: {:.1} presents a second, {:.1} pictures shown; between presents longest {:.1} ms, {} over 50 ms, {} over 100 ms; {} without inputs, {} paused; XeLL waited {:.1} ms a present, longest {:.1}",
                f64::from(self.presents) / secs,
                self.shown as f64 / secs,
                self.longest_ms,
                self.over_50,
                self.over_100,
                self.untagged,
                self.pauses,
                (self.sleep_ms + sleep_ms) / f64::from(self.presents.max(1)),
                self.sleep_longest_ms.max(sleep_max_ms),
            );
            let last = self.last;
            *self = Meter::new();
            self.last = last;
        }
    }
}

// SAFETY: used under the presenter's lock, one thread at a time.
unsafe impl Send for Running {}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

fn held() -> std::sync::MutexGuard<'static, Option<Running>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Intel's proxy swap chain for `hwnd` in place of a plain one, when XeSS FG is asked for; `None` (asked for or
/// not) leaves the plain one to the caller. Depth inverted, motion vectors at render size without jitter: the
/// title's; a frame of another kind is presented without generation.
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if !on() {
        return None;
    }
    if held().is_some() {
        tracing::warn!(
            "XeSS frame generation: swap_chain called while a live context already exists; refusing double init"
        );
        return None;
    }
    let Some(api) = api() else {
        CREATE_FAILED.store(true, Release);
        return None;
    };
    let mut xell = null_mut();
    // SAFETY: the host device and room for the handle.
    if unsafe { (api.xell_create)(device.as_raw(), &mut xell) } != SUCCESS || xell.is_null() {
        tracing::warn!("XeSS frame generation: XeLL could not be made; presenting without it");
        CREATE_FAILED.store(true, Release);
        return None;
    }
    let cleanup_xell = |xell: Handle| {
        if !xell.is_null()
            && let Some(destroy) = api.xell_destroy
        {
            // SAFETY: destroying a context we created on an error path.
            unsafe { destroy(xell) };
        }
    };
    let cleanup_all = |fg: Handle, xell: Handle| {
        if !fg.is_null()
            && let Some(destroy) = api.destroy
        {
            // SAFETY: destroying a context we created on an error path.
            unsafe { destroy(fg) };
        }
        cleanup_xell(xell);
    };
    // SAFETY: a made XeLL context. Latency reduction on (`bLowLatencyMode`, bit 0): Intel's swap chain generates
    // nothing while it is off ("Frame generation will be disabled if XeLL is not initialized and enabled",
    // xess_fg_developer_guide).
    unsafe { (api.xell_sleep_mode)(xell, &SleepParams { minimum_interval_us: 0, bits: 1 }) };
    let mut fg = null_mut();
    // SAFETY: as above.
    if unsafe { (api.create)(device.as_raw(), &mut fg) } != SUCCESS || fg.is_null() {
        tracing::warn!("XeSS frame generation: not supported on this device; presenting without it");
        CREATE_FAILED.store(true, Release);
        cleanup_xell(xell);
        return None;
    }
    let flags = INIT_INVERTED_DEPTH;
    let params = InitParams {
        application_swap_chain: null_mut(),
        init_flags: flags,
        // The most the card offers (a fixed number past it is refused: "invalid argument" off Intel cards, which
        // offer one); the multiplier asked is set below within it.
        max_interpolated_frames: u32::MAX,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: null_mut(),
        texture_heap_offset: 0,
        pipeline_library: null_mut(),
        ui_mode: UI_MODE_AUTO,
    };
    let mut chain = null_mut();
    // SAFETY: live handles; the description, factory and queue outlive the call.
    let code = unsafe {
        (api.set_logging)(fg, LOG_WARNING, log, null_mut());
        (api.set_latency)(fg, xell);
        let code = (api.init_from_desc)(fg, hwnd, desc, null(), queue.as_raw(), factory.as_raw(), &params);
        if code == SUCCESS { (api.swap_chain_ptr)(fg, &IDXGISwapChain4::IID, &mut chain) } else { code }
    };
    if code != SUCCESS || chain.is_null() {
        tracing::warn!(code, "XeSS frame generation: its swap chain could not be made; presenting without it");
        CREATE_FAILED.store(true, Release);
        cleanup_all(fg, xell);
        return None;
    }
    if let Some(set_ui) = api.set_ui_composition {
        // SAFETY: live initialized swap chain handle; enables `UI_MODE_AUTO` in XeSS 3.0+.
        let ui_code = unsafe { set_ui(fg, UI_COMPOSITION_ENABLED) };
        if ui_code != SUCCESS {
            tracing::warn!(code = ui_code, "XeSS frame generation: xefgSwapChainSetUiCompositionState failed");
        }
    }
    let mut props = Properties::default();
    // SAFETY: a made context and room for the answer.
    unsafe { (api.properties)(fg, &mut props) };
    let interpolated = (asked() - 1).min(props.max_supported_interpolations.max(1));
    let most = props.max_supported_interpolations.saturating_add(1);
    let actual = interpolated.saturating_add(1);
    if asked() > most {
        CAPPED_TO.store(actual, Relaxed);
        tracing::warn!(
            asked = asked(),
            most,
            "XeSS frame generation: requested {}x, but Intel libxess_fg caps non-Intel GPUs at {}x (3x/4x require Intel Arc); running at {}x",
            asked(),
            most,
            actual,
        );
    } else {
        CAPPED_TO.store(0, Relaxed);
    }
    // SAFETY: as above.
    unsafe { (api.set_interpolated)(fg, interpolated) };
    // SAFETY: the SDK hands out an IDXGISwapChain4 with a reference for us.
    let swap_chain: IDXGISwapChain3 = match unsafe { IDXGISwapChain4::from_raw(chain) }.cast() {
        Ok(sc) => sc,
        Err(e) => {
            tracing::warn!(error = %e, "XeSS frame generation: swap chain did not cast to IDXGISwapChain3; presenting without it");
            CREATE_FAILED.store(true, Release);
            cleanup_all(fg, xell);
            return None;
        }
    };
    tracing::info!(
        version = VERSION.get().map_or("?", String::as_str),
        asked = asked(),
        most = props.max_supported_interpolations.saturating_add(1),
        multiplier = interpolated.saturating_add(1),
        ui_composition = api.set_ui_composition.is_some(),
        "XeSS frame generation: its swap chain presents"
    );
    let mut slot = held();
    if slot.is_some() {
        drop(slot);
        tracing::warn!(
            "XeSS frame generation: concurrent swap_chain init lost race; cleaning up duplicate context"
        );
        drop(swap_chain);
        cleanup_all(fg, xell);
        return None;
    }
    XELL_HANDLE.store(xell as usize, Release);
    *slot = Some(Running {
        fg,
        xell,
        id: 0,
        last_present_id: 0,
        flags,
        enabled: false,
        tagged: false,
        last_tag: None,
        slept: None,
        meter: Meter::new(),
    });
    drop(slot);
    SHOWN_EACH.store(0, Relaxed);
    CREATE_FAILED.store(false, Release);
    PRESENTS.store(true, Release);
    Some(swap_chain)
}

fn flat(m: [[f32; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for (i, row) in m.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(row);
    }
    out
}

#[allow(dead_code)]
const IDENTITY: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// Tags the frame about to be presented, on `list` (the one that copies it into
/// the back buffer): its depth and motion vectors, `hudless` (the picture
/// before the interface planes, in `hudless_state`, `size`), optional explicit
/// premultiplied SDR `ui` texture (`RES_UI`, `ui_state`, `ui_size`), and
/// constants. Without inputs (no dispatch of the layer's upscaler this frame)
/// generation pauses.
///
/// Returns the depth and motion vector copies tagged: the caller holds them on the list until it has run. Intel's
/// swap chain records its reads of them into `list` (valid only now), and the copies' other holders (the layer's
/// slot, the title's list that wrote them) may let go of them before this list runs: a new pair is made when the
/// title's textures change size, and the title's list is reset once it has landed, while this one may still wait
/// on the card. Without this hold the card could read freed memory.
#[must_use]
pub(crate) fn tag(
    list: &ID3D12GraphicsCommandList,
    hudless: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    size: [u32; 2],
    ui: Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, [u32; 2])>,
) -> Option<([ID3D12Resource; 2], Box<dyn std::any::Any + Send>)> {
    let api = api()?;
    // Choose a strictly monotonic present id. Prefer the tick/submit-threaded
    // XeLL id when those hooks are active; otherwise synthesize one and run
    // `xellSleep` without holding `RUNNING`.
    let from_submit = xell_queue().current.take();
    let mut running = held();
    let r = running.as_mut()?;
    let (id, from_hook) = match from_submit {
        Some(sub_id) if sub_id > r.last_present_id => (sub_id, true),
        _ => {
            let mut next = xell_next_id();
            if next <= r.last_present_id {
                next = r.last_present_id.wrapping_add(1).max(1);
                XELL_NEXT_ID.store(next, Relaxed);
            }
            (next, false)
        }
    };
    r.id = id;
    r.last_present_id = id;
    r.tagged = false;
    let need_sleep = !from_hook && r.slept != Some(id);
    if need_sleep {
        r.slept = Some(id);
    }
    let (xell, need_fallback_markers) = (r.xell, !from_hook);
    if need_sleep || need_fallback_markers {
        drop(running);
        if need_sleep {
            xell_sleep_unlocked(api, xell, id);
        }
        if need_fallback_markers {
            // SAFETY: live XeLL context; markers for a frame without tick/submit hooks.
            unsafe {
                for marker in [XELL_SIMULATION_START, XELL_SIMULATION_END, XELL_RENDERSUBMIT_START] {
                    (api.xell_marker)(xell, id, marker);
                }
            }
        }
        running = held();
    }
    let r = running.as_mut()?;
    let Some(input) = crate::dlssfg::take_for_xefg() else {
        r.meter.untagged += 1;
        set_enabled(api, r, false);
        return None;
    };
    // `INIT_HIGH_RES_MV` is deprecated and ignored by XeSS 3.0 (`xefg_swapchain.h`);
    // only check active flags that alter depth/MV interpretation.
    let want = (if input.depth_inverted { INIT_INVERTED_DEPTH } else { 0 })
        | (if input.vectors_jittered { INIT_JITTERED_MV } else { 0 });
    if want != r.flags {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(made = r.flags, frame = want, "XeSS frame generation: the frame's motion vectors or depth are of another kind; presented as they are (said once)");
        }
        set_enabled(api, r, false);
        return None;
    }
    let tag_res = |kind: u32, res: &ID3D12Resource, size: [u32; 2], state: D3D12_RESOURCE_STATES| ResourceData {
        kind,
        validity: RV_ONLY_NOW,
        base: [0, 0],
        size,
        resource: res.as_raw(),
        incoming_state: state.0,
    };
    let rest = crate::dlssfg::XEFG_INPUT_STATE;
    // Pause generation instead of feeding IDENTITY camera matrices or bad
    // extents/scalars when a frame lacks valid upscaler camera metadata.
    let bad_float = !input.jitter.iter().chain(&input.vectors_scale).all(|v| v.is_finite());
    let bad_size = size.contains(&0) || input.render.contains(&0) || input.vectors_size.contains(&0);
    let Some((v, p)) = input.camera else {
        set_enabled(api, r, false);
        return None;
    };
    if bad_float || bad_size {
        set_enabled(api, r, false);
        return None;
    }
    let now = std::time::Instant::now();
    let frame_render_time = r
        .last_tag
        .replace(now)
        .map_or(0.0, |prev| now.duration_since(prev).as_secs_f32() * 1000.0)
        .clamp(0.0, 500.0);
    let motion_scale = [
        if input.vectors_scale[0] == 0.0 { 1.0 } else { input.vectors_scale[0] },
        if input.vectors_scale[1] == 0.0 { 1.0 } else { input.vectors_scale[1] },
    ];
    let (view, projection) = (flat(v), flat(p));
    let constants = FrameConstants {
        view,
        projection,
        jitter: input.jitter,
        motion_scale,
        reset_history: u32::from(input.reset || !r.enabled),
        frame_render_time,
    };
    let raw = list.as_raw();
    // SAFETY: a live context and an open list; the resources live until the list has run (the frame's copies are
    // kept by the next frame's dispatch only after this present).
    let code = unsafe {
        let mut code = (api.tag_resource)(r.fg, raw, id, &tag_res(RES_DEPTH, &input.depth, input.render, rest));
        if code == SUCCESS {
            code = (api.tag_resource)(r.fg, raw, id, &tag_res(RES_MOTION_VECTOR, &input.vectors, input.vectors_size, rest));
        }
        if code == SUCCESS {
            code = (api.tag_resource)(r.fg, raw, id, &tag_res(RES_HUDLESS_COLOR, hudless, size, hudless_state));
        }
        if code == SUCCESS
            && let Some((ui_res, ui_state, ui_size)) = ui
        {
            code = (api.tag_resource)(r.fg, raw, id, &tag_res(RES_UI, ui_res, ui_size, ui_state));
        }
        if code == SUCCESS {
            code = (api.tag_constants)(r.fg, id, &constants);
        }
        code
    };
    if code != SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(code, "XeSS frame generation: a frame could not be tagged; presented as it is (said once)");
        }
        set_enabled(api, r, false);
        // Some may have been tagged (recorded into the list) before the failure.
        return Some(([input.depth, input.vectors], input.hold));
    }
    r.tagged = true;
    set_enabled(api, r, true);
    Some(([input.depth, input.vectors], input.hold))
}

fn set_enabled(api: &Api, r: &mut Running, on: bool) {
    if r.enabled != on {
        // SAFETY: a live context.
        unsafe { (api.set_enabled)(r.fg, u32::from(on)) };
        r.enabled = on;
        if !on {
            r.meter.pauses += 1;
            SHOWN_EACH.store(0, Relaxed);
        }
    }
}

/// Right before the present call: the frame's id handed to the swap chain.
pub(crate) fn before_present() {
    let running = held();
    // Not running: nothing to load (the loader's "not loaded" line is for a run that asked).
    let Some(r) = running.as_ref() else { return };
    let Some(api) = api() else { return };
    // SAFETY: live contexts.
    unsafe {
        (api.xell_marker)(r.xell, r.id, XELL_RENDERSUBMIT_END);
        if r.tagged {
            (api.set_present_id)(r.fg, r.id);
        }
        (api.xell_marker)(r.xell, r.id, XELL_PRESENT_START);
    }
}

/// Right after the present call: what the present showed.
pub(crate) fn after_present() {
    let Some(api) = api() else { return };
    let fallback_sleep = {
        let mut running = held();
        let Some(r) = running.as_mut() else { return };
        let mut status = PresentStatus::default();
        // SAFETY: live contexts and room for the answer.
        unsafe {
            (api.xell_marker)(r.xell, r.id, XELL_PRESENT_END);
            (api.last_status)(r.fg, &mut status);
        }
        r.tagged = false;
        r.meter.presented(status.frames_presented);
        if r.enabled && status.frame_gen_result < 0 {
            // Said for the first few: generation is enabled again at the next tagged frame, so a lasting failure would
            // otherwise say it every other frame.
            static SAID: AtomicU32 = AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 20 {
                tracing::warn!(result = status.frame_gen_result, "XeSS frame generation: generating failed; paused for this frame");
            }
            set_enabled(api, r, false);
        } else if status.frames_presented > 1 {
            if GENERATED.fetch_add(u64::from(status.frames_presented - 1), Relaxed) == 0 {
                tracing::info!(shown = status.frames_presented, "XeSS frame generation: generating");
            }
            SHOWN_EACH.store(status.frames_presented, Relaxed);
        }
        // Only run presenting-thread fallback XeLL sleep if update-thread tick
        // hooks have not fired in this run; always release `RUNNING` first.
        if !XELL_TICK_HOOKS_SEEN.load(Relaxed) {
            let next = xell_next_id().max(r.last_present_id.wrapping_add(1)).max(1);
            XELL_NEXT_ID.store(next, Relaxed);
            r.slept = Some(next);
            Some((r.xell, next))
        } else {
            None
        }
    };
    if let Some((xell, next_id)) = fallback_sleep {
        xell_sleep_unlocked(api, xell, next_id);
    }
}