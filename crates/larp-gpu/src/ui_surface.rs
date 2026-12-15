//! Unified window-sized UI surface (`R8G8B8A8_UNORM_SRGB` premultiplied color +
//! alpha, plus an optional `R8_UNORM` alpha-only mask for HDR10 Streamline
//! `kBufferTypeUIAlpha`).
//!
//! Combines both the title's separate UI planes (`over`) and NeoVI's own
//! panels (`overlay`: F9 performance HUD, F10 settings menu, top banner) into
//! a single offscreen surface before back-buffer composition. That lets:
//! - Streamline DLSS-G receive clean `HUDLessColor` + explicit `UIColorAndAlpha`
//!   (SDR) or `UIAlpha` (HDR10) with `enableUserInterfaceRecomposition = true`;
//! - Intel XeSS-FG receive clean `RES_HUDLESS_COLOR` + explicit `RES_UI` (SDR),
//!   or clean `BACKBUFFER_HUDLESS` extraction (HDR10);
//! - `host::present` composite all UI onto the back buffer in one pass (with
//!   exact linear-light BT.2020 PQ blending under HDR10) without re-drawing
//!   title planes or re-copying overlay panels.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::{Host, transition};

/// Resting state of `Target::color_alpha` between lists.
pub(crate) const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);

/// Resting state of `Target::alpha_only` between lists.
pub(crate) const ALPHA_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// Pool size matching overlapping in-flight frames (title present + SL/XeFG + pacer).
const TARGETS: usize = 3;
/// Consecutive UI-less frames before idle pooled surfaces are released (covers
/// XeSS FG and DLSS-G without reallocating during brief UI flickers).
const IDLE_TRIM_FRAMES: u32 = 120;
const ALPHA_SLOTS: usize = 16;
const ALPHA_VIEWS: u32 = 2;

const ALPHA_SHADER: &str = r#"
cbuffer Size : register(b0) {
    uint2 extent;
};
Texture2D<float4> uiColorAlpha : register(t0);
RWTexture2D<float> uiAlphaOut : register(u0);

float linear_to_srgb(float v) {
    v = saturate(v);
    float lo = v * 12.92;
    float hi = 1.055 * pow(max(v, 1e-12), 1.0 / 2.4) - 0.055;
    return (v <= 0.0031308) ? lo : hi;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= extent.x || tid.y >= extent.y) return;
    float4 ui = uiColorAlpha.Load(int3(tid.xy, 0));
    // Preserve coverage alpha and protect additive glow pixels (a == 0, rgb > 0).
    // `uiColorAlpha` uses R8G8B8A8_UNORM_SRGB, so hardware decodes rgb to linear
    // light while alpha stays linear; re-encode glow to sRGB so dim glow is not
    // weakened (~6x at sRGB 0.2) before merging with alpha.
    float glow = linear_to_srgb(max(ui.r, max(ui.g, ui.b)));
    uiAlphaOut[tid.xy] = saturate(max(ui.a, glow));
}
"#;

struct AlphaPass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: usize,
    slots: [Arc<()>; ALPHA_SLOTS],
}

// SAFETY: D3D12 objects are free-threaded; descriptor slots are leased exclusively.
unsafe impl Send for AlphaPass {}
unsafe impl Sync for AlphaPass {}

impl AlphaPass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            OffsetInDescriptorsFromTableStart: at,
            ..Default::default()
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
        ];
        let root = crate::host::root_signature_from_params(
            device,
            &[
                crate::host::root_param_constants(0, 2),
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
            ],
        )?;
        let code = crate::host::compile(ALPHA_SHADER, s!("main"), s!("cs_5_1"))?;
        // SAFETY: `root` and `code` outlive pipeline creation; heap creation is plain.
        unsafe {
            let pipeline = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })?;
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: ALPHA_SLOTS as u32 * ALPHA_VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            Ok(Self {
                cpu: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: heap.GetGPUDescriptorHandleForHeapStart().ptr,
                step,
                root,
                pipeline,
                heap,
                slots: std::array::from_fn(|_| Arc::new(())),
            })
        }
    }

    fn dispatch(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        src: &ID3D12Resource,
        dst: &ID3D12Resource,
        size: [u32; 2],
    ) -> Option<Arc<()>> {
        let idx = self.slots.iter().position(|s| Arc::strong_count(s) == 1)?;
        let lease = self.slots[idx].clone();
        let cpu0 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + idx * ALPHA_VIEWS as usize * self.step };
        let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + self.step };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu + (idx * ALPHA_VIEWS as usize * self.step) as u64 };
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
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
                Texture2D: D3D12_TEX2D_UAV::default(),
            },
        };
        // SAFETY: `lease` owns descriptor slot `idx` until the list retires;
        // `src` is in REST (includes NON_PIXEL_SHADER_RESOURCE) and `dst` rests
        // in ALPHA_REST, bracketed to UAV and back.
        unsafe {
            device.CreateShaderResourceView(src, Some(&srv), cpu0);
            device.CreateUnorderedAccessView(dst, None::<&ID3D12Resource>, Some(&uav), cpu1);
            list.ResourceBarrier(&[transition(dst, ALPHA_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRoot32BitConstants(0, 2, size.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            list.SetPipelineState(&self.pipeline);
            list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
            list.ResourceBarrier(&[transition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, ALPHA_REST)]);
        }
        Some(lease)
    }
}

fn alpha_pass(device: &ID3D12Device) -> Option<&'static AlphaPass> {
    static PASS: OnceLock<Option<AlphaPass>> = OnceLock::new();
    PASS.get_or_init(|| match AlphaPass::new(device) {
        Ok(pass) => Some(pass),
        Err(error) => {
            tracing::warn!(%error, "ui surface: alpha-only extraction pass unavailable");
            None
        }
    })
    .as_ref()
}

/// One pooled unified UI texture pair (premultiplied RGBA8 + optional R8 alpha).
pub(crate) struct Surface {
    pub(crate) size: [u32; 2],
    pub(crate) color_alpha: ID3D12Resource,
    pub(crate) alpha_only: Option<ID3D12Resource>,
}

// SAFETY: D3D12 resources are free-threaded; queue barriers order writes/reads.
unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

impl Surface {
    pub(crate) fn color_desc(&self) -> D3D12_RESOURCE_DESC {
        tex_desc(self.size, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
    }

    pub(crate) fn alpha_desc(&self) -> D3D12_RESOURCE_DESC {
        tex_desc(self.size, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    }
}

fn tex_desc(size: [u32; 2], format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    }
}

fn create_tex(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    initial: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = tex_desc(size, format, flags);
    let clear = flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET).then(|| D3D12_CLEAR_VALUE {
        Format: format,
        Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0, 0.0, 0.0, 0.0] },
    });
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain default-heap 2D texture allocation.
    let ok = unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial, clear.as_ref().map(std::ptr::from_ref), &mut made)
    };
    let tex = ok.ok().and(made)?;
    crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &tex);
    Some(tex)
}

/// Releases idle pooled UI surfaces on swap-chain resize, FG teardown, or
/// extended stretches without UI (including under XeSS FG).
pub(crate) fn clear_idle() {
    let mut pool = SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.retain(|s| Arc::strong_count(s) > 1);
    if pool.is_empty() {
        pool.shrink_to_fit();
    }
    HAS_POOLED.store(!pool.is_empty(), Relaxed);
}

static SHARED_POOL: Mutex<Vec<Arc<Surface>>> = Mutex::new(Vec::new());
static HAS_POOLED: AtomicBool = AtomicBool::new(false);
static UNUSED_FRAMES: AtomicU32 = AtomicU32::new(0);
/// Frames to wait before retrying `alpha_only` allocation after an OOM failure
/// (guarded by `SHARED_POOL` during acquire).
const ALPHA_RETRY_BACKOFF: u32 = 120;
static ALPHA_RETRY_IN: AtomicU32 = AtomicU32::new(0);

fn should_trim_idle(unused: &AtomicU32, limit: u32) -> bool {
    let cur = unused.load(Relaxed);
    if cur >= limit {
        return true;
    }
    let next = cur + 1;
    unused.store(next, Relaxed);
    next >= limit
}

fn should_retry_alpha(backoff: &AtomicU32) -> bool {
    let cur = backoff.load(Relaxed);
    if cur == 0 {
        return true;
    }
    backoff.store(cur - 1, Relaxed);
    false
}

fn create_alpha(device: &ID3D12Device, size: [u32; 2], backoff: &AtomicU32) -> Option<ID3D12Resource> {
    let tex = create_tex(
        device,
        size,
        DXGI_FORMAT_R8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ALPHA_REST,
    );
    if tex.is_some() {
        backoff.store(0, Relaxed);
    } else {
        backoff.store(ALPHA_RETRY_BACKOFF, Relaxed);
    }
    tex
}

fn acquire_shared(device: &ID3D12Device, size: [u32; 2], want_alpha: bool) -> Option<Arc<Surface>> {
    let mut pool = SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let drop_alpha = !want_alpha && !crate::hdr::hdr_active();
    let mut idle_same_size = None;
    let mut idle_mismatch = None;
    let mut chosen = None;
    for (idx, item) in pool.iter_mut().enumerate() {
        if Arc::strong_count(item) == 1 {
            if drop_alpha
                && item.alpha_only.is_some()
                && let Some(surface) = Arc::get_mut(item)
            {
                // HDR10 -> SDR: drop unused R8 alpha masks from all idle slots.
                surface.alpha_only = None;
            }
            if item.size == size {
                if chosen.is_none()
                    && ((!want_alpha && item.alpha_only.is_none()) || (want_alpha && item.alpha_only.is_some()))
                {
                    chosen = Some(item.clone());
                } else if idle_same_size.is_none() {
                    idle_same_size = Some(idx);
                }
            } else if idle_mismatch.is_none() {
                idle_mismatch = Some(idx);
            }
        }
    }
    if let Some(surface) = chosen {
        return Some(surface);
    }
    if let Some(idx) = idle_same_size {
        if want_alpha
            && let Some(surface) = Arc::get_mut(&mut pool[idx])
            && surface.alpha_only.is_none()
            && should_retry_alpha(&ALPHA_RETRY_IN)
        {
            // Reuse the existing RGBA8 `color_alpha` texture even if R8
            // allocation fails, backing off retries instead of churning VRAM.
            surface.alpha_only = create_alpha(device, size, &ALPHA_RETRY_IN);
        }
        return Some(pool[idx].clone());
    }
    if idle_mismatch.is_none() && pool.len() >= TARGETS {
        return None;
    }
    let color_alpha = create_tex(
        device,
        size,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        REST,
    )?;
    let alpha_only = if want_alpha && should_retry_alpha(&ALPHA_RETRY_IN) {
        create_alpha(device, size, &ALPHA_RETRY_IN)
    } else {
        None
    };
    let made = Arc::new(Surface { size, color_alpha, alpha_only });
    if let Some(idx) = idle_mismatch {
        pool[idx] = made.clone();
    } else {
        pool.push(made.clone());
    }
    HAS_POOLED.store(true, Relaxed);
    Some(made)
}

/// Lifetime guard holding all descriptor slots, upload buffers, and surface
/// references used to compose one frame's unified UI.
#[must_use]
pub(crate) struct Hold {
    _surface: Arc<Surface>,
    _planes: Vec<crate::planes::Lease>,
    _overlay: Option<Vec<ID3D12Resource>>,
    _alpha_slot: Option<Arc<()>>,
}

/// Result of composing `over` planes + NeoVI `overlay` into a unified surface.
pub(crate) struct Composed {
    pub(crate) surface: Arc<Surface>,
    pub(crate) has_alpha: bool,
    pub(crate) hold: Hold,
}

/// Composes all title UI planes (`over`, each already bracketed for
/// `ACCESS_SHADER_RESOURCE`) and, if `include_overlay` is true and any panel is
/// visible, NeoVI's overlay panels into a window-sized `R8G8B8A8_UNORM_SRGB` surface
/// resting in [`REST`]. When `want_alpha_only` is true (HDR10 Streamline), also
/// extracts an `R8_UNORM` alpha mask resting in [`ALPHA_REST`].
///
/// Returns `None` if there is no UI to compose or the surface could not be
/// allocated (callers fall back to direct composition onto the back buffer).
pub(crate) fn compose(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    over: &[(&crate::resource::HostTexture, DXGI_FORMAT)],
    include_overlay: bool,
    want_alpha_only: bool,
) -> Option<Composed> {
    let show_overlay = include_overlay && crate::overlay::shown();
    if over.is_empty() && !show_overlay {
        if HAS_POOLED.load(Relaxed) && should_trim_idle(&UNUSED_FRAMES, IDLE_TRIM_FRAMES) {
            clear_idle();
        }
        return None;
    }
    if UNUSED_FRAMES.load(Relaxed) != 0 {
        UNUSED_FRAMES.store(0, Relaxed);
    }
    if size[0] == 0 || size[1] == 0 {
        return None;
    }
    let surface = acquire_shared(&host.device, size, want_alpha_only)?;
    let rtv = host.rtv(0, Some(&surface.color_alpha), None);
    let mut plane_leases = Vec::with_capacity(over.len());
    let mut overlay_bufs = None;
    // SAFETY: `list` is open; `surface.color_alpha` rests in REST and returns to REST;
    // every `over` plane is readable by pixel shaders for the duration of this call.
    unsafe {
        list.ResourceBarrier(&[transition(&surface.color_alpha, REST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 0.0], None);
        for &(plane, viewed) in over {
            if let Some(lease) = crate::planes::record(
                host,
                list,
                &surface.color_alpha,
                size,
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                &plane.texture,
                viewed,
                true,
            ) {
                plane_leases.push(lease);
            }
        }
        if show_overlay {
            list.ResourceBarrier(&[transition(
                &surface.color_alpha,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            overlay_bufs = crate::overlay::record(
                host,
                list,
                &surface.color_alpha,
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                size[0],
                size[1],
            );
            list.ResourceBarrier(&[transition(&surface.color_alpha, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
        } else {
            list.ResourceBarrier(&[transition(&surface.color_alpha, D3D12_RESOURCE_STATE_RENDER_TARGET, REST)]);
        }
    }
    let mut alpha_slot = None;
    let mut has_alpha = false;
    if want_alpha_only
        && let Some(ref alpha_tex) = surface.alpha_only
        && let Some(pass) = alpha_pass(&host.device)
    {
        if let Some(lease) = pass.dispatch(&host.device, list, &surface.color_alpha, alpha_tex, size) {
            alpha_slot = Some(lease);
            has_alpha = true;
        }
    }
    let hold = Hold {
        _surface: surface.clone(),
        _planes: plane_leases,
        _overlay: overlay_bufs,
        _alpha_slot: alpha_slot,
    };
    Some(Composed { surface, has_alpha, hold })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_extract_shader_compiles_for_cs_5_1() {
        let cs = crate::host::compile(ALPHA_SHADER, s!("main"), s!("cs_5_1")).unwrap();
        assert!(cs.starts_with(b"DXBC"));
    }

    #[test]
    fn alpha_extract_preserves_coverage_and_additive_glow() {
        let srgb_to_linear = |v: f32| {
            let v = v.clamp(0.0, 1.0);
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        let linear_to_srgb = |v: f32| {
            let v = v.clamp(0.0, 1.0);
            if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
        };
        // Model R8G8B8A8_UNORM_SRGB SRV read: rgb decoded to linear, alpha stays linear.
        let extract = |[sr, sg, sb, a]: [f32; 4]| {
            let [r, g, b] = [sr, sg, sb].map(srgb_to_linear);
            let glow = linear_to_srgb(r.max(g.max(b)));
            a.max(glow).clamp(0.0, 1.0)
        };
        // Empty scene pixel -> 0.
        assert_eq!(extract([0.0, 0.0, 0.0, 0.0]), 0.0);
        // Normal premultiplied HUD pixel -> exact alpha.
        assert_eq!(extract([0.2, 0.3, 0.4, 0.5]), 0.5);
        // Opaque NeoVI overlay panel -> 1.0.
        assert_eq!(extract([0.1, 0.1, 0.1, 1.0]), 1.0);
        // Additive glow pixels (alpha == 0, sRGB rgb > 0) round-trip back to sRGB magnitude.
        assert!((extract([0.0, 0.2, 0.1, 0.0]) - 0.2).abs() < 1e-5);
        assert!((extract([0.0, 0.5, 0.2, 0.0]) - 0.5).abs() < 1e-5);
        assert!((extract([1.0, 0.0, 0.0, 0.0]) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn idle_trim_triggers_only_after_limit_and_saturates() {
        let unused = AtomicU32::new(0);
        assert!(!should_trim_idle(&unused, 3));
        assert!(!should_trim_idle(&unused, 3));
        assert!(should_trim_idle(&unused, 3));
        // Stays latched while an in-flight surface still keeps strong_count > 1.
        assert!(should_trim_idle(&unused, 3));
        assert_eq!(unused.load(Relaxed), 3);
    }

    #[test]
    fn alpha_retry_backoff_delays_and_counts_down() {
        let backoff = AtomicU32::new(0);
        assert!(should_retry_alpha(&backoff));
        backoff.store(2, Relaxed);
        assert!(!should_retry_alpha(&backoff));
        assert!(!should_retry_alpha(&backoff));
        assert!(should_retry_alpha(&backoff));
    }
}
