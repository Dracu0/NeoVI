//! The display planes of a present, drawn into the window's back buffer.
//!
//! The title hands the display one or two planes with each present
//! (`frame_end`): its back buffer, and, where its video settings ask for a
//! user interface of its own size (its Series S preset does), a second
//! back buffer that its HUD phase draws the whole interface into: start
//! screen, menus, map, HUD (`pass_rphase_hud_postfx_q`; with one plane it
//! draws the interface into a target of its own and lays that over its
//! back buffer itself). Each plane covers the whole screen (the placement
//! it passes is the constant 0, 0, 1, 1) whatever its size, and the
//! console's display lays them over each other.
//!
//! The window's back buffer has the first plane's resolution. Later planes
//! are sampled over the full buffer and blended in the order the title
//! gives them, so a 4K interface scales to a 1080p scene. The interface is
//! premultiplied by its alpha when drawn into its cleared target, so the
//! composition uses blend factors one and one minus source alpha.
//!
//! Under HDR10 2-plane mode, `queue::present` puts the G2084_NONE_P2020 plane
//! first and places remaining SDR UI planes in `over` (still unverified: the
//! blend the title's own one-plane path uses for the same picture).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SOURCE: &str = r#"
Texture2D<float4> plane : register(t0);
Texture2D<float4> backdrop : register(t1);
SamplerState stretch : register(s0);
cbuffer Params : register(b0) {
    float paper_white_nits;
    uint flags;
    uint dst_width;
    uint dst_height;
};
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
float3 linear_to_pq(float3 nits) {
    float3 y = saturate(nits / 10000.0);
    float3 mask = step(1e-12, y);
    float3 p = lerp(float3(0.0, 0.0, 0.0), pow(max(y, 1e-12), 0.1593017578125), mask);
    float3 base = saturate((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p));
    return pow(max(base, 1e-12), 78.84375) * mask;
}
float3 pq_to_linear(float3 pq) {
    float3 e = saturate(pq);
    float3 e_mask = step(1e-12, e);
    float3 p = lerp(float3(0.0, 0.0, 0.0), pow(max(e, 1e-12), 1.0 / 78.84375), e_mask);
    float3 num = max(p - 0.8359375, 0.0);
    float3 den = max(18.8515625 - 18.6875 * p, 1e-6);
    float3 ratio = num / den;
    float3 r_mask = step(1e-12, ratio);
    float3 y = lerp(float3(0.0, 0.0, 0.0), pow(max(ratio, 1e-12), 1.0 / 0.1593017578125), r_mask);
    return y * 10000.0;
}
float3 srgb_to_linear(float3 v) {
    float3 lo = v / 12.92;
    float3 hi = pow(max((v + 0.055) / 1.055, 1e-12), 2.4);
    return lerp(lo, hi, step(0.04045, v));
}
float3 linear_to_srgb(float3 v) {
    v = saturate(v);
    float3 lo = v * 12.92;
    float3 hi = 1.055 * pow(max(v, 1e-12), 1.0 / 2.4) - 0.055;
    return lerp(lo, hi, step(0.0031308, v));
}
float3 bt709_to_bt2020(float3 lin709) {
    return float3(
        0.6274039 * lin709.r + 0.3292830 * lin709.g + 0.0433131 * lin709.b,
        0.0690973 * lin709.r + 0.9195404 * lin709.g + 0.0113623 * lin709.b,
        0.0163914 * lin709.r + 0.0880133 * lin709.g + 0.8955953 * lin709.b
    );
}
float4 decode_ui_linear(float4 raw, bool is_linear) {
    if (raw.a <= 0.0 && all(raw.rgb <= 0.0)) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float alpha = saturate(raw.a);
    float3 rgb = max(raw.rgb, 0.0);
    if (is_linear) {
        return float4(rgb, alpha);
    }
    // Split premultiplied sRGB into normal coverage and any additive glow excess
    // (including alpha == 0, rgb > 0) before applying the sRGB EOTF.
    float3 base_srgb = min(rgb, alpha);
    float3 add_srgb = max(rgb - alpha, 0.0);
    float3 base_lin = (alpha > 1e-4)
        ? srgb_to_linear(saturate(base_srgb / max(alpha, 1e-4))) * alpha
        : float3(0.0, 0.0, 0.0);
    float3 add_lin = float3(0.0, 0.0, 0.0);
    if (any(add_srgb > 0.0)) {
        add_lin = srgb_to_linear(saturate(add_srgb));
    }
    return float4(base_lin + add_lin, alpha);
}
void downscale_params(float2 ratio, out uint2 taps, out float2 span) {
    // Cap at 4 taps per axis (16 total); overlapping bilinear footprints cover
    // every texel with zero gaps up to 8x downscale and hit exact box weights
    // at 2x, 3x (4K->720p), 4x (4K->540p), and 8x.
    taps = uint2(
        (ratio.x <= 1.05) ? 1u : (uint)min(ceil(ratio.x), 4.0),
        (ratio.y <= 1.05) ? 1u : (uint)min(ceil(ratio.y), 4.0)
    );
    span = float2(
        (ratio.x <= 2.0) ? saturate(ratio.x - 1.0) * 2.0 : ratio.x,
        (ratio.y <= 2.0) ? saturate(ratio.y - 1.0) * 2.0 : ratio.y
    );
}
float4 sample_plane(float2 uv, float2 src_size, float2 dst_size) {
    float2 ratio = src_size / max(dst_size, 1.0);
    float4 result = float4(0.0, 0.0, 0.0, 0.0);
    if (ratio.x <= 1.05 && ratio.y <= 1.05) {
        result = plane.SampleLevel(stretch, uv, 0.0);
    } else if (ratio.x <= 2.0 && ratio.y <= 2.0) {
        // 4-tap area/tent bilinear downscale: hits exact 2x2 texel centers at 4K->1080p
        // and avoids skipped texels/shimmer at 4K->1440p.
        float2 off = saturate(ratio - 1.0) * (0.5 / src_size);
        float4 s = plane.SampleLevel(stretch, uv + float2(-off.x, -off.y), 0.0);
        s += plane.SampleLevel(stretch, uv + float2( off.x, -off.y), 0.0);
        s += plane.SampleLevel(stretch, uv + float2(-off.x,  off.y), 0.0);
        s += plane.SampleLevel(stretch, uv + float2( off.x,  off.y), 0.0);
        result = s * 0.25;
    } else {
        uint2 taps;
        float2 span;
        downscale_params(ratio, taps, span);
        float2 inv_src = 1.0 / max(src_size, 1.0);
        float2 inv_taps = 1.0 / float2(taps);
        float4 sum = float4(0.0, 0.0, 0.0, 0.0);
        [loop]
        for (uint y = 0u; y < taps.y; ++y) {
            float oy = (((float)y + 0.5) * inv_taps.y - 0.5) * span.y * inv_src.y;
            [loop]
            for (uint x = 0u; x < taps.x; ++x) {
                float ox = (((float)x + 0.5) * inv_taps.x - 0.5) * span.x * inv_src.x;
                sum += plane.SampleLevel(stretch, uv + float2(ox, oy), 0.0);
            }
        }
        result = sum * (inv_taps.x * inv_taps.y);
    }
    return result;
}
float4 sample_ui_bilinear(float2 uv, float2 src_size, bool is_linear) {
    float4 result = float4(0.0, 0.0, 0.0, 0.0);
    if (is_linear) {
        float4 raw = plane.SampleLevel(stretch, uv, 0.0);
        result = float4(max(raw.rgb, 0.0), saturate(raw.a));
    } else {
        // Decode premultiplied sRGB texels to linear light before bilinear lerp so
        // thin AA edges and additive glows are not darkened by sRGB-space blending.
        float2 pos = uv * src_size - 0.5;
        float2 base_f = floor(pos);
        float2 f = pos - base_f;
        int2 max_coord = max(int2(src_size) - 1, int2(0, 0));
        int2 base_i = int2(base_f);
        int2 p0 = clamp(base_i, int2(0, 0), max_coord);
        int2 p1 = clamp(base_i + int2(1, 1), int2(0, 0), max_coord);
        float4 c00 = decode_ui_linear(plane.Load(int3(p0.x, p0.y, 0)), false);
        float4 c10 = decode_ui_linear(plane.Load(int3(p1.x, p0.y, 0)), false);
        float4 c01 = decode_ui_linear(plane.Load(int3(p0.x, p1.y, 0)), false);
        float4 c11 = decode_ui_linear(plane.Load(int3(p1.x, p1.y, 0)), false);
        result = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    }
    return result;
}
float4 sample_ui_linear(int2 id, float2 uv, float2 src_size, float2 dst_size, bool is_linear) {
    if (src_size.x == dst_size.x && src_size.y == dst_size.y) {
        int2 max_coord = max(int2(src_size) - 1, int2(0, 0));
        int2 at = clamp(id, int2(0, 0), max_coord);
        return decode_ui_linear(plane.Load(int3(at.x, at.y, 0)), is_linear);
    }
    float2 ratio = src_size / max(dst_size, 1.0);
    float4 result = float4(0.0, 0.0, 0.0, 0.0);
    if (ratio.x <= 1.05 && ratio.y <= 1.05) {
        result = sample_ui_bilinear(uv, src_size, is_linear);
    } else if (ratio.x <= 2.0 && ratio.y <= 2.0) {
        float2 off = saturate(ratio - 1.0) * (0.5 / src_size);
        float4 s = sample_ui_bilinear(uv + float2(-off.x, -off.y), src_size, is_linear);
        s += sample_ui_bilinear(uv + float2( off.x, -off.y), src_size, is_linear);
        s += sample_ui_bilinear(uv + float2(-off.x,  off.y), src_size, is_linear);
        s += sample_ui_bilinear(uv + float2( off.x,  off.y), src_size, is_linear);
        result = s * 0.25;
    } else {
        uint2 taps;
        float2 span;
        downscale_params(ratio, taps, span);
        float2 inv_src = 1.0 / max(src_size, 1.0);
        float2 inv_taps = 1.0 / float2(taps);
        float4 sum = float4(0.0, 0.0, 0.0, 0.0);
        [loop]
        for (uint y = 0u; y < taps.y; ++y) {
            float oy = (((float)y + 0.5) * inv_taps.y - 0.5) * span.y * inv_src.y;
            [loop]
            for (uint x = 0u; x < taps.x; ++x) {
                float ox = (((float)x + 0.5) * inv_taps.x - 0.5) * span.x * inv_src.x;
                sum += sample_ui_bilinear(uv + float2(ox, oy), src_size, is_linear);
            }
        }
        result = sum * (inv_taps.x * inv_taps.y);
    }
    return result;
}
float4 texel(Corner c) : SV_Target {
    uint sw, sh;
    plane.GetDimensions(sw, sh);
    float2 src_size = float2(sw, sh);
    float2 dst_size = float2(dst_width, dst_height);
    // flags & 1: decode premultiplied sRGB UNORM source into linear for linear/sRGB RTV.
    // flags & 2: composite SDR UI plane over HDR10 PQ backdrop in linear light (ST 2084 EOTF -> blend -> OETF).
    // flags & 4: UI plane SRV is UNORM_SRGB (already linear).
    // flags & 8: encode linear UNORM_SRGB sample to sRGB for non-sRGB SDR RTV.
    if ((flags & 2u) != 0u) {
        bool is_linear = (flags & 4u) != 0u;
        float4 ui = sample_ui_linear(int2(c.at.xy), c.uv, src_size, dst_size, is_linear);
        float4 dst = backdrop.Load(int3(int2(c.at.xy), 0));
        if (ui.a <= 0.0 && all(ui.rgb <= 0.0)) {
            return dst;
        }
        float3 dst_nits = pq_to_linear(dst.rgb);
        float3 ui_nits = bt709_to_bt2020(ui.rgb) * paper_white_nits;
        float3 out_nits = ui_nits + dst_nits * (1.0 - ui.a);
        float out_a = saturate(ui.a + dst.a * (1.0 - ui.a));
        return float4(linear_to_pq(out_nits), out_a);
    }
    if ((flags & 1u) != 0u) {
        return sample_ui_linear(int2(c.at.xy), c.uv, src_size, dst_size, false);
    }
    float4 sampled = sample_plane(c.uv, src_size, dst_size);
    if ((flags & 8u) != 0u && (sampled.a > 0.0 || any(sampled.rgb > 0.0))) {
        sampled.rgb = linear_to_srgb(sampled.rgb);
    }
    return sampled;
}
"#;

/// Views of planes, in a heap of ours used as a ring: each slot holds
/// `plane` (`t0`) and `backdrop` (`t1`) and lasts until its list has run.
const VIEWS: u32 = 64;

/// Copy of the HDR10 PQ back buffer so UI compositing can decode, blend, and
/// re-encode in linear light instead of using non-linear PQ hardware blending.
struct Backdrop {
    size: [u32; 2],
    format: DXGI_FORMAT,
    texture: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded; queue barriers order writes/reads.
unsafe impl Send for Backdrop {}
// SAFETY: as above.
unsafe impl Sync for Backdrop {}

/// Keeps a plane draw's descriptor slot and optional HDR backdrop alive until
/// the recorded command list retires.
#[must_use]
pub(crate) struct Lease {
    _slot: Arc<()>,
    _backdrop: Option<Arc<Backdrop>>,
}

/// What the planes are drawn with: the heap of their views, the root
/// signature, and a pipeline for each back buffer format, blending or not
/// (`None`: the host refused).
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    slots: Mutex<Vec<Arc<()>>>,
    next: AtomicU32,
    root: ID3D12RootSignature,
    made: Mutex<Vec<(i32, bool, Option<ID3D12PipelineState>)>>,
    backdrop: Mutex<Option<Arc<Backdrop>>>,
    has_backdrop: AtomicBool,
    backdrop_last_frame: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

const BACKDROP_IDLE_FRAMES: u64 = 180;

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "present planes: nothing to draw them with, only the first is shown, if it has the window's size");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 2,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 4,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameter, range and
        // sampler; the blob's bytes are used before it is dropped; plain
        // heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS * 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                slots: Mutex::new((0..VIEWS).map(|_| Arc::new(())).collect()),
                views,
                next: AtomicU32::new(0),
                root,
                made: Mutex::default(),
                backdrop: Mutex::default(),
                has_backdrop: AtomicBool::new(false),
                backdrop_last_frame: AtomicU64::new(0),
            })
        }
    }

    fn backdrop(&self, device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Option<Arc<Backdrop>> {
        let mut current = self.backdrop.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref b) = *current
            && b.size == size
            && b.format == format
        {
            self.backdrop_last_frame.store(crate::queue::presented(), Ordering::Relaxed);
            return Some(b.clone());
        }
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
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: default-heap texture resting in PIXEL_SHADER_RESOURCE.
        let created = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                None,
                &mut texture,
            )
        };
        if let Err(error) = created {
            tracing::warn!(%error, ?size, format = format.0, "present planes: HDR backdrop unavailable, skipping UI blend");
            return None;
        }
        let texture = texture?;
        crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &texture);
        let made = Arc::new(Backdrop { size, format, texture });
        self.backdrop_last_frame.store(crate::queue::presented(), Ordering::Relaxed);
        self.has_backdrop.store(true, Ordering::Release);
        *current = Some(made.clone());
        Some(made)
    }

    fn note_backdrop_unused(&self) {
        if !self.has_backdrop.load(Ordering::Acquire) {
            return;
        }
        let now = crate::queue::presented();
        let last = self.backdrop_last_frame.load(Ordering::Relaxed);
        if now.saturating_sub(last) >= BACKDROP_IDLE_FRAMES {
            let dropped = {
                let mut current = self.backdrop.lock().unwrap_or_else(|e| e.into_inner());
                // Re-check under the lock so a concurrent `backdrop()` reuse cannot be evicted.
                if crate::queue::presented().saturating_sub(self.backdrop_last_frame.load(Ordering::Relaxed))
                    >= BACKDROP_IDLE_FRAMES
                {
                    self.has_backdrop.store(false, Ordering::Release);
                    current.take()
                } else {
                    None
                }
            };
            drop(dropped);
        }
    }

    /// The pipeline that draws into a target of `format`, blending over it
    /// (`blend`) or not.
    fn pipeline(&self, device: &ID3D12Device, format: DXGI_FORMAT, blend: bool) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (format.0, blend)) {
            return pipeline.clone();
        }
        let pipeline = match self.make(device, format, blend) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(error = %e, format = format.0, blend, "present planes: no pipeline to draw one, it is not shown");
                None
            }
        };
        made.push((format.0, blend, pipeline.clone()));
        pipeline
    }

    fn make(&self, device: &ID3D12Device, format: DXGI_FORMAT, blend: bool) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
        let ps = crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: blend.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the description points at live data through the call.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blending,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc)
        }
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

/// Drops the cached HDR10 backdrop texture; in-flight command lists retain
/// their own `Arc<Backdrop>` inside [`Lease`].
pub(crate) fn clear_backdrop() {
    if let Some(Some(pass)) = PASS.get() {
        let dropped = {
            let mut current = pass.backdrop.lock().unwrap_or_else(|e| e.into_inner());
            pass.has_backdrop.store(false, Ordering::Release);
            current.take()
        };
        drop(dropped);
    }
}

/// Whether `record` / `record_with_backdrop` will take the linear-light HDR10
/// backdrop compositing path for a draw targeting `format` with `blend`.
pub(crate) fn uses_hdr_backdrop(format: DXGI_FORMAT, blend: bool) -> bool {
    crate::hdr::hdr_active() && blend && format == DXGI_FORMAT_R10G10B10A2_UNORM
}

/// Records into `list`, a list of the layer's own, the draw of `plane`
/// over all of `back`: `back` a render target of `size` and `format`,
/// `plane` readable by pixel shaders and viewed as `viewed`; blended over
/// what `back` holds (`blend`) or in place of it. The draw sets the list's
/// descriptor heap, root signature, pipeline, target, viewport, scissor
/// and topology and puts none of them back. `None` if nothing was drawn.
#[must_use]
pub(crate) fn record(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
) -> Option<Lease> {
    record_with_backdrop(host, list, back, size, format, plane, viewed, blend, None)
}

/// Same as [`record`], except when HDR10 linear-light blending is active and
/// `backdrop_src` is `Some((src, src_fmt))`, `src` (already readable by pixel
/// shaders, matching `size`, and distinct from `back`) is bound directly at
/// `t1` instead of allocating and copying `back` into an internal backdrop.
/// The caller must keep `src` alive until `list` retires.
#[must_use]
pub(crate) fn record_with_backdrop(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
    backdrop_src: Option<(&ID3D12Resource, DXGI_FORMAT)>,
) -> Option<Lease> {
    if size[0] == 0 || size[1] == 0 {
        return None;
    }
    let pass = pass(&host.device)?;
    let hdr_blend = uses_hdr_backdrop(format, blend);
    let direct_backdrop = if hdr_blend { backdrop_src } else { None };
    let backdrop = if hdr_blend && direct_backdrop.is_none() {
        let bd = pass.backdrop(&host.device, size, format)?;
        pass.backdrop_last_frame.store(crate::queue::presented(), Ordering::Relaxed);
        Some(bd)
    } else {
        pass.note_backdrop_unused();
        None
    };
    // HDR10 UI blending composites in linear light inside the pixel shader
    // against `backdrop`, so hardware blend must be disabled there.
    let hw_blend = blend && !hdr_blend;
    let pipeline = pass.pipeline(&host.device, format, hw_blend)?;
    let (slot, lease_slot) = {
        let slots = pass.slots.lock().unwrap_or_else(|e| e.into_inner());
        let start = (pass.next.fetch_add(1, Ordering::Relaxed) as usize) % slots.len();
        let (idx, lease) = (0..slots.len())
            .map(|off| (start + off) % slots.len())
            .find_map(|idx| (Arc::strong_count(&slots[idx]) == 1).then(|| (idx, slots[idx].clone())))?;
        (idx as u32, lease)
    };
    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: viewed,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let cpu0 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + (slot * 2 * pass.step) as usize };
    let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + pass.step as usize };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * 2 * pass.step) };
    let target = host.rtv(0, Some(back), None);
    let is_srgb_view = matches!(
        viewed,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
    );
    let dst_is_linear = matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | DXGI_FORMAT_R16G16B16A16_FLOAT
    );
    let src_is_srgb_bytes = matches!(
        viewed,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM
    );
    let flags: u32 = if hdr_blend {
        2 | if is_srgb_view { 4 } else { 0 }
    } else {
        (if dst_is_linear && src_is_srgb_bytes { 1 } else { 0 })
            | (if is_srgb_view && !dst_is_linear { 8 } else { 0 })
    };
    let constants = [crate::hdr::paper_white().to_bits(), flags, size[0], size[1]];
    // SAFETY: an open list; a slot of our heap; live resources and objects
    // (the pass's own live as long as the process). `back` enters and exits
    // in RENDER_TARGET; `backdrop` rests in PIXEL_SHADER_RESOURCE.
    unsafe {
        if let Some(ref bd) = backdrop {
            list.ResourceBarrier(&[
                transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&bd.texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            list.CopyResource(&bd.texture, back);
            list.ResourceBarrier(&[
                transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                transition(&bd.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
            ]);
        }
        host.device.CreateShaderResourceView(plane, Some(&view), cpu0);
        crate::shows::wrote(cpu0, Some(plane), "as a pass's view of a plane");
        if let Some((src, src_fmt)) = direct_backdrop {
            let bd_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: src_fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            host.device.CreateShaderResourceView(src, Some(&bd_view), cpu1);
            crate::shows::wrote(cpu1, Some(src), "as a pass's view of the HDR backdrop");
        } else if let Some(ref bd) = backdrop {
            let bd_view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            host.device.CreateShaderResourceView(&bd.texture, Some(&bd_view), cpu1);
            crate::shows::wrote(cpu1, Some(&bd.texture), "as a pass's view of the HDR backdrop");
        } else {
            host.device.CreateShaderResourceView(plane, Some(&view), cpu1);
            crate::shows::wrote(cpu1, Some(plane), "as a pass's unused backdrop view");
        }
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&pass.root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRootDescriptorTable(0, gpu);
        list.SetGraphicsRoot32BitConstants(1, constants.len() as u32, constants.as_ptr().cast(), 0);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size[0] as f32,
            Height: size[1] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: size[0] as i32, bottom: size[1] as i32 }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        list.DrawInstanced(3, 1, 0, 0);
    }
    Some(Lease {
        _slot: lease_slot,
        _backdrop: backdrop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pq_encode_f64(nits: f64) -> f64 {
        let y = (nits / 10000.0).clamp(0.0, 1.0);
        if y <= 1e-12 {
            return 0.0;
        }
        let p = y.powf(0.1593017578125);
        ((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p)).powf(78.84375)
    }

    fn pq_decode_f64(pq: f64) -> f64 {
        let e = pq.clamp(0.0, 1.0);
        if e <= 1e-12 {
            return 0.0;
        }
        let p = e.powf(1.0 / 78.84375);
        let num = (p - 0.8359375).max(0.0);
        let den = (18.8515625 - 18.6875 * p).max(1e-6);
        let ratio = num / den;
        if ratio <= 1e-12 {
            return 0.0;
        }
        ratio.powf(1.0 / 0.1593017578125) * 10000.0
    }

    fn srgb_to_linear_f64(v: f64) -> f64 {
        if v < 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    }

    fn composite_gray_hdr(ui_srgb: f64, alpha: f64, dst_pq: f64, white_nits: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let rgb = ui_srgb.max(0.0);
        let base_srgb = rgb.min(a);
        let add_srgb = (rgb - a).max(0.0);
        let base_lin = if a > 1e-4 { srgb_to_linear_f64((base_srgb / a).clamp(0.0, 1.0)) * a } else { 0.0 };
        let add_lin = srgb_to_linear_f64(add_srgb.clamp(0.0, 1.0));
        let dst_nits = pq_decode_f64(dst_pq);
        pq_encode_f64((base_lin + add_lin) * white_nits + dst_nits * (1.0 - a))
    }

    #[test]
    fn shader_compiles_for_vs_and_ps_5_1() {
        use windows::core::s;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1")).unwrap();
        assert!(vs.starts_with(b"DXBC"));
        assert!(ps.starts_with(b"DXBC"));
    }

    #[test]
    fn pq_round_trip_and_linear_ui_blend_avoid_dark_fringes_and_glow_blowout() {
        assert_eq!(pq_decode_f64(0.0), 0.0);
        for nits in [0.01, 1.0, 20.0, 80.0, 150.0, 1000.0, 4000.0, 10000.0] {
            let round = pq_decode_f64(pq_encode_f64(nits));
            assert!((round - nits).abs() <= nits * 1e-6 + 1e-6, "nits={nits} round={round}");
        }
        // 50% opaque white UI (150 nits) over black must land at 75 nits, not ~8 nits (PQ blend).
        let edge_nits = pq_decode_f64(composite_gray_hdr(0.5, 0.5, 0.0, 150.0));
        assert!((edge_nits - 75.0).abs() < 1e-3, "edge_nits={edge_nits}");
        // Dim additive glow (alpha == 0, sRGB 0.25 -> ~7.7 nits at 150 paper white) over 100 nits
        // must yield ~107.7 nits rather than blowing out via raw PQ addition.
        let glow_nits = pq_decode_f64(composite_gray_hdr(0.25, 0.0, pq_encode_f64(100.0), 150.0));
        let expected = 100.0 + srgb_to_linear_f64(0.25) * 150.0;
        assert!((glow_nits - expected).abs() < 1e-3, "glow_nits={glow_nits} expected={expected}");
        // Mixed translucent white + additive glow preserves both coverage and glow excess.
        let mixed_nits = pq_decode_f64(composite_gray_hdr(0.8, 0.2, pq_encode_f64(100.0), 150.0));
        let expected_mixed = (0.2 + srgb_to_linear_f64(0.6)) * 150.0 + 80.0;
        assert!((mixed_nits - expected_mixed).abs() < 1e-3, "mixed_nits={mixed_nits} expected={expected_mixed}");
    }

    fn decode_ui_linear_f64(raw: [f64; 4]) -> [f64; 4] {
        let a = raw[3].clamp(0.0, 1.0);
        let ch = |c: f64| {
            let c = c.max(0.0);
            let base_srgb = c.min(a);
            let add_srgb = (c - a).max(0.0);
            let base_lin = if a > 1e-4 {
                srgb_to_linear_f64((base_srgb / a.max(1e-4)).clamp(0.0, 1.0)) * a
            } else {
                0.0
            };
            base_lin + srgb_to_linear_f64(add_srgb.clamp(0.0, 1.0))
        };
        [ch(raw[0]), ch(raw[1]), ch(raw[2]), a]
    }

    #[test]
    fn downscale_grid_covers_footprint_without_gaps_above_2x() {
        let params = |ratio: f64| {
            let taps = if ratio <= 1.05 { 1u32 } else { ratio.ceil().min(4.0) as u32 };
            let span = if ratio <= 2.0 { (ratio - 1.0).clamp(0.0, 1.0) * 2.0 } else { ratio };
            (taps, span)
        };
        for ratio in [1.5, 2.0, 2.4, 3.0, 4.0, 6.0, 8.0] {
            let (taps, span) = params(ratio);
            let step = span / f64::from(taps);
            assert!(step <= 2.0 + 1e-9, "ratio={ratio} taps={taps} step={step}");
            if [2.0, 3.0, 4.0, 8.0].contains(&ratio) {
                assert!(step == 1.0 || step == 2.0, "ratio={ratio} step={step}");
            }
        }
        // At 4K->720p (ratio = 3.0), 3 taps land on exact relative texel centers -1, 0, +1.
        let (taps, span) = params(3.0);
        let offs: Vec<f64> = (0..taps).map(|k| ((f64::from(k) + 0.5) / f64::from(taps) - 0.5) * span).collect();
        assert_eq!(offs, vec![-1.0, 0.0, 1.0]);
    }

    #[test]
    fn ui_linear_bilinear_decode_before_lerp_preserves_edges_and_zero_alpha() {
        let zero = decode_ui_linear_f64([0.0, 0.0, 0.0, 0.0]);
        assert_eq!(zero, [0.0, 0.0, 0.0, 0.0]);
        let lerp4 = |a: [f64; 4], b: [f64; 4], t: f64| -> [f64; 4] {
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
        };
        // Premultiplied 50% white AA edge next to opaque black outline: midpoint stays 0.25 linear.
        let aa_edge = [0.5, 0.5, 0.5, 0.5];
        let black = [0.0, 0.0, 0.0, 1.0];
        let lin_mid = lerp4(decode_ui_linear_f64(aa_edge), decode_ui_linear_f64(black), 0.5);
        let srgb_mid = decode_ui_linear_f64(lerp4(aa_edge, black, 0.5));
        assert!((lin_mid[0] - 0.25).abs() < 1e-6 && (lin_mid[3] - 0.75).abs() < 1e-6);
        assert!(lin_mid[0] > srgb_mid[0] * 3.0);

        // Additive glow (alpha == 0) next to transparent texel preserves linear glow midpoint.
        let glow = [0.5, 0.5, 0.5, 0.0];
        let glow_lin_mid = lerp4(decode_ui_linear_f64(glow), zero, 0.5);
        let glow_srgb_mid = decode_ui_linear_f64(lerp4(glow, [0.0; 4], 0.5));
        assert!((glow_lin_mid[0] - srgb_to_linear_f64(0.5) * 0.5).abs() < 1e-6);
        assert_eq!(glow_lin_mid[3], 0.0);
        assert!(glow_lin_mid[0] > glow_srgb_mid[0] * 2.0);
    }
}
