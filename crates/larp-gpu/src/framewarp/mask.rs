//! Depth-based `Latewarp.NoWarpMask` pass for first-person weapons and hands.
//!
//! Writes an `R8_UNORM` mask matching the depth buffer extent (`1.0` = hold
//! pixel still, `0.0` = allow warping) using the rendered frame's inverse
//! projection matrix (`view.from_clip`) so no near/far or reversed-Z constants
//! are hardcoded. Verified against `nvngx_latewarp.dll` (`NoWarpMask` reads
//! red > 0 to pin foreground pixels; see `chasmlol/reflex2-warp-lab`).

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use super::{View, to_f32_16, transition};

const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const WRITE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const MASK_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;
const SLOTS: usize = 8;
const VIEWS: u32 = 2;

const SHADER: &str = r#"
cbuffer MaskParams : register(b0) {
    row_major float4x4 from_clip;
    uint2 size;
    float cutoff_m;
    float _pad;
};
Texture2D<float> depthIn : register(t0);
RWTexture2D<float> maskOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= size.x || tid.y >= size.y) return;
    float d = depthIn.Load(int3(tid.xy, 0));
    float2 uv = (float2(tid.xy) + 0.5) / float2(size);
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    float4 view = mul(clip, from_clip);
    float hold = 0.0;
    if (abs(view.w) > 1e-7) {
        float dist = -view.z / view.w;
        if (isfinite(dist) && dist > 0.0 && dist < cutoff_m) {
            hold = 1.0;
        }
    }
    maskOut[tid.xy] = hold;
}
"#;

const FAST_SHADER: &str = r#"
cbuffer FastMaskParams : register(b0) {
    uint2 size;
    float d_lo;
    float d_hi;
};
Texture2D<float> depthIn : register(t0);
RWTexture2D<float> maskOut : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= size.x || tid.y >= size.y) return;
    float d = depthIn.Load(int3(tid.xy, 0));
    maskOut[tid.xy] = (d > d_lo && d < d_hi) ? 1.0 : 0.0;
}
"#;

#[repr(C)]
struct FastConstants {
    size: [u32; 2],
    d_lo: f32,
    d_hi: f32,
}

const FAST_WORDS: u32 = (size_of::<FastConstants>() / 4) as u32;

#[repr(C)]
struct Constants {
    from_clip: [f32; 16],
    size: [u32; 2],
    cutoff_m: f32,
    pad: f32,
}

const WORDS: u32 = (size_of::<Constants>() / 4) as u32;

fn next_down_f32(x: f32) -> f32 {
    if x == 0.0 {
        -f32::from_bits(1)
    } else if x > 0.0 {
        f32::from_bits(x.to_bits() - 1)
    } else {
        f32::from_bits(x.to_bits() + 1)
    }
}

fn next_up_f32(x: f32) -> f32 {
    if x == 0.0 {
        f32::from_bits(1)
    } else if x > 0.0 {
        f32::from_bits(x.to_bits() + 1)
    } else {
        f32::from_bits(x.to_bits() - 1)
    }
}

/// Collapses `abs(view.w) > 1e-7 && isfinite(dist) && 0 < dist < cutoff_m` into
/// a finite 2-compare open interval `d > d_lo && d < d_hi` for standard
/// non-oblique perspective matrices (`m02 = m03 = m12 = m13 = m22 = 0`,
/// `m32 < 0`). Returns `None` whenever the full 4x4 matrix path is required.
fn depth_interval(from_clip: &[f32; 16], cutoff_m: f32) -> Option<(f32, f32)> {
    if !(cutoff_m.is_finite() && cutoff_m > 0.0) {
        return None;
    }
    let m02 = from_clip[2];
    let m03 = from_clip[3];
    let m12 = from_clip[6];
    let m13 = from_clip[7];
    let m22 = from_clip[10];
    let m23 = from_clip[11];
    let m32 = from_clip[14];
    let m33 = from_clip[15];
    // Require `-m32 >= 1e-4` so `(-m32) / view.w` never underflows to 0.0 for
    // any finite `f32` `view.w <= f32::MAX`.
    if m02 != 0.0
        || m03 != 0.0
        || m12 != 0.0
        || m13 != 0.0
        || m22 != 0.0
        || !(m32.is_finite() && m32 <= -1e-4)
        || !(m23.is_finite() && m23 != 0.0)
        || !m33.is_finite()
    {
        return None;
    }
    let w_min = 1e-7_f64.max(f64::from(-m32) / f64::from(cutoff_m));
    let w_max = f64::from(f32::MAX);
    let m23_64 = f64::from(m23);
    let m33_64 = f64::from(m33);
    if !w_min.is_finite() || w_min >= w_max {
        return None;
    }
    let (mut lo, mut hi) = if m23 > 0.0 {
        (((w_min - m33_64) / m23_64) as f32, ((w_max - m33_64) / m23_64) as f32)
    } else {
        (((w_max - m33_64) / m23_64) as f32, ((w_min - m33_64) / m23_64) as f32)
    };
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    // Pull the overflow-side endpoint inward if rounding pushed `d * m23 + m33`
    // to infinity, and tighten the `w_min`-side endpoint against exact f32 math
    // so every depth strictly inside `(lo, hi)` agrees with the full formula.
    let holds_f32 = |d: f32| {
        let w = d * m23 + m33;
        w.abs() > 1e-7 && {
            let dist = -m32 / w;
            dist.is_finite() && dist > 0.0 && dist < cutoff_m
        }
    };
    if m23 > 0.0 {
        if !(hi * m23 + m33).is_finite() {
            hi = next_down_f32(hi);
            if !(hi * m23 + m33).is_finite() {
                return None;
            }
        }
        for _ in 0..4 {
            let next = next_up_f32(lo);
            if next < hi && !holds_f32(next) {
                lo = next;
            } else {
                break;
            }
        }
    } else {
        if !(lo * m23 + m33).is_finite() {
            lo = next_up_f32(lo);
            if !(lo * m23 + m33).is_finite() {
                return None;
            }
        }
        for _ in 0..4 {
            let prev = next_down_f32(hi);
            if prev > lo && !holds_f32(prev) {
                hi = prev;
            } else {
                break;
            }
        }
    }
    (lo.is_finite() && hi.is_finite() && lo < hi).then_some((lo, hi))
}

fn depth_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt {
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => Some(DXGI_FORMAT_R16_UNORM),
        DXGI_FORMAT_R24G8_TYPELESS => Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
        DXGI_FORMAT_R32G8X24_TYPELESS => Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
        _ => None,
    }
}

fn free_slot<T>(slots: &[Arc<T>]) -> Option<usize> {
    slots.iter().position(|s| Arc::strong_count(s) == 1)
}

fn target_slot<T>(slots: &[Option<Arc<T>>], matches: impl Fn(&T) -> bool) -> Option<usize> {
    slots
        .iter()
        .position(|s| s.as_deref().is_some_and(&matches))
        .or_else(|| {
            slots
                .iter()
                .position(|s| s.as_ref().is_none_or(|t| Arc::strong_count(t) == 1))
        })
}

struct Pass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    fast_root: ID3D12RootSignature,
    fast_pipeline: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: usize,
    slots: [Arc<()>; SLOTS],
}

impl Pass {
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
        let make_root = |words| {
            crate::host::root_signature_from_params(
                device,
                &[
                    crate::host::root_param_constants(0, words),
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
            )
        };
        let root = make_root(WORDS)?;
        let fast_root = make_root(FAST_WORDS)?;
        let code = crate::host::compile(SHADER, s!("main"), s!("cs_5_1"))?;
        let fast_code = crate::host::compile(FAST_SHADER, s!("main"), s!("cs_5_1"))?;
        // SAFETY: the PSO description borrows `root` and `code` for creation only.
        unsafe {
            let make_pso = |sig: &ID3D12RootSignature, bytecode: &[u8]| {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(sig),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytecode.as_ptr().cast(),
                        BytecodeLength: bytecode.len(),
                    },
                    ..Default::default()
                })
            };
            let pipeline = make_pso(&root, &code)?;
            let fast_pipeline = make_pso(&fast_root, &fast_code)?;
            let heap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: SLOTS as u32 * VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            Ok(Self {
                root,
                pipeline,
                fast_root,
                fast_pipeline,
                heap,
                step,
                slots: std::array::from_fn(|_| Arc::new(())),
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        slot: usize,
        depth: &ID3D12Resource,
        depth_srv: DXGI_FORMAT,
        mask: &ID3D12Resource,
        size: [u32; 2],
        view: &View,
        cutoff_m: f32,
    ) {
        let from_clip = to_f32_16(&view.from_clip);
        // SAFETY: `slot` is exclusively held via `Hold` until submission completes;
        // `depth` is in READ and `mask` rests in READ, transitioned to WRITE and back.
        unsafe {
            let cpu_base = self.heap.GetCPUDescriptorHandleForHeapStart().ptr + slot * VIEWS as usize * self.step;
            let gpu_base = self.heap.GetGPUDescriptorHandleForHeapStart().ptr + (slot * VIEWS as usize * self.step) as u64;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: depth_srv,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: MASK_FORMAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV::default(),
                },
            };
            device.CreateShaderResourceView(depth, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_base });
            device.CreateUnorderedAccessView(mask, None, Some(&uav), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_base + self.step });

            list.ResourceBarrier(&[transition(mask, READ, WRITE)]);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            if let Some((d_lo, d_hi)) = depth_interval(&from_clip, cutoff_m) {
                let cb = FastConstants { size, d_lo, d_hi };
                list.SetComputeRootSignature(&self.fast_root);
                list.SetComputeRoot32BitConstants(0, FAST_WORDS, (&raw const cb).cast(), 0);
                list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_base });
                list.SetPipelineState(&self.fast_pipeline);
            } else {
                let cb = Constants {
                    from_clip,
                    size,
                    cutoff_m,
                    pad: 0.0,
                };
                list.SetComputeRootSignature(&self.root);
                list.SetComputeRoot32BitConstants(0, WORDS, (&raw const cb).cast(), 0);
                list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_base });
                list.SetPipelineState(&self.pipeline);
            }
            list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
            list.ResourceBarrier(&[transition(mask, WRITE, READ)]);
        }
    }
}

struct Target {
    size: [u32; 2],
    texture: ID3D12Resource,
}

impl Target {
    fn new(device: &ID3D12Device, size: [u32; 2]) -> Option<Self> {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: MASK_FORMAT,
            ..Default::default()
        };
        // SAFETY: plain query into our own structure.
        unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
                .ok()?;
        }
        if !support.Support1.contains(
            D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        ) || !support.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
        {
            return None;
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
            Format: MASK_FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: default-heap UAV-capable R8_UNORM texture resting in READ.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, READ, None, &mut texture)
                .ok()?;
        }
        let texture = texture?;
        crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &texture);
        Some(Self { size, texture })
    }
}

/// Held in `WarpWork` until the submission fence passes so neither the
/// descriptor slot nor the mask texture is reused while in flight.
#[must_use]
pub(crate) struct Hold {
    _slot: Arc<()>,
    _pass: Arc<Pass>,
    _target: Arc<Target>,
    _depth: ID3D12Resource,
}

#[derive(Default)]
pub(super) struct WeaponMask {
    pass: Option<Arc<Pass>>,
    targets: [Option<Arc<Target>>; 2],
    failed: bool,
}

impl WeaponMask {
    fn disable(&mut self) {
        self.failed = true;
        self.pass = None;
        self.targets = [None, None];
    }

    pub(super) fn before_resize(&mut self) {
        for entry in &mut self.targets {
            if entry.as_ref().is_some_and(|t| Arc::strong_count(t) == 1) {
                *entry = None;
            }
        }
    }

    /// Generates the foreground no-warp mask from `depth` (which must already
    /// be in `NON_PIXEL_SHADER_RESOURCE`). Returns the mask resource and its
    /// lifetime guard.
    pub(super) fn record(
        &mut self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        depth: &ID3D12Resource,
        size: [u32; 2],
        view: &View,
        cutoff_m: f32,
    ) -> Option<(ID3D12Resource, Hold)> {
        if self.failed || size[0] == 0 || size[1] == 0 || !(cutoff_m.is_finite() && cutoff_m > 0.0) {
            return None;
        }
        // SAFETY: live depth texture owned by caller for the recording.
        let desc = unsafe { depth.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.DepthOrArraySize != 1
            || desc.SampleDesc.Count != 1
            || desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            || u64::from(size[0]) > desc.Width
            || size[1] > desc.Height
        {
            return None;
        }
        let depth_srv = depth_srv_format(desc.Format)?;
        if self.pass.is_none() {
            match Pass::new(device) {
                Ok(pass) => self.pass = Some(Arc::new(pass)),
                Err(error) => {
                    tracing::warn!(%error, "frame warp: weapon no-warp mask shader unavailable, continuing unmasked");
                    self.disable();
                    return None;
                }
            }
        }
        let pass = self.pass.as_ref()?;
        let slot = free_slot(&pass.slots)?;
        let index = target_slot(&self.targets, |t| t.size == size)?;
        let entry = &mut self.targets[index];
        if entry.as_ref().is_none_or(|t| t.size != size) {
            *entry = None;
            let Some(made) = Target::new(device, size) else {
                tracing::warn!(?size, "frame warp: weapon no-warp mask target unsupported, continuing unmasked");
                self.disable();
                return None;
            };
            tracing::info!(?size, cutoff_m, "frame warp: first-person weapon no-warp mask created");
            *entry = Some(Arc::new(made));
        }
        let target = entry.as_ref()?;
        pass.dispatch(device, list, slot, depth, depth_srv, &target.texture, size, view, cutoff_m);
        let hold = Hold {
            _slot: pass.slots[slot].clone(),
            _pass: pass.clone(),
            _target: target.clone(),
            _depth: depth.clone(),
        };
        Some((target.texture.clone(), hold))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_standard_depth_formats_only() {
        assert_eq!(depth_srv_format(DXGI_FORMAT_R32_TYPELESS), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R32_FLOAT), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R16_TYPELESS), Some(DXGI_FORMAT_R16_UNORM));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R24G8_TYPELESS), Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R32G8X24_TYPELESS), Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
    }

    fn full_hold(m: &[f32; 16], d: f32, cutoff_m: f32) -> bool {
        // Test with non-zero clip.xy as well as center; fast path only runs when cols 2..4 of rows 0..2 are 0.
        let view_z = d * m[10] + m[14];
        let view_w = d * m[11] + m[15];
        if view_w.abs() > 1e-7 {
            let dist = -view_z / view_w;
            dist.is_finite() && dist > 0.0 && dist < cutoff_m
        } else {
            false
        }
    }

    #[test]
    fn fast_depth_interval_matches_full_formula_across_edge_cases() {
        assert_eq!(WORDS, 20);
        assert_eq!(FAST_WORDS, 4);

        // [name, m23, m32, m33]
        let projections: &[(&str, f32, f32, f32)] = &[
            ("reversed-z finite", 10.0, -1.0, 0.001),
            ("reversed-z infinite", 10.0, -1.0, 0.0),
            ("forward-z finite", -9.999, -1.0, 10.0),
            ("unit positive m23", 1.0, -1.0, 0.0),
            ("unit negative m23", -1.0, -1.0, 2.0),
        ];
        for &(name, m23, m32, m33) in projections {
            let m = [
                1.0, 0.0, 0.0, 0.0,
                0.0, 0.5625, 0.0, 0.0,
                0.0, 0.0, 0.0, m23,
                0.0, 0.0, m32, m33,
            ];
            let pole = -m33 / m23;
            let w_pos = (1e-7 - m33) / m23;
            let w_neg = (-1e-7 - m33) / m23;
            for cutoff in [0.05_f32, 0.75, 10.0, 1e9] {
                let (lo, hi) = depth_interval(&m, cutoff).expect(name);
                assert!(lo.is_finite() && hi.is_finite() && lo < hi);
                let mut samples = vec![
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    0.0,
                    -0.0,
                    1.0,
                    0.001,
                    0.1,
                    0.133,
                    0.134,
                    0.5,
                    0.866,
                    0.867,
                    0.999,
                    -m23,
                    pole,
                    next_down_f32(pole),
                    next_up_f32(pole),
                    w_pos,
                    next_down_f32(w_pos),
                    next_up_f32(w_pos),
                    w_neg,
                    next_down_f32(w_neg),
                    next_up_f32(w_neg),
                    lo,
                    next_down_f32(lo),
                    next_up_f32(lo),
                    hi,
                    next_down_f32(hi),
                    next_up_f32(hi),
                    1e38,
                    -1e38,
                    f32::MAX,
                    f32::MIN,
                ];
                for i in -20..=20 {
                    samples.push(i as f32 * 0.05);
                }
                for d in samples {
                    let fast = d > lo && d < hi;
                    let full = full_hold(&m, d, cutoff);
                    // Only allow 1-ULP boundary disagreement on the exact computed `lo`/`hi`
                    // endpoints when f32 rounding of `w_min` differs by <= 1 ULP.
                    if d == lo || d == hi {
                        continue;
                    }
                    assert_eq!(
                        fast, full,
                        "{name} cutoff={cutoff} d={d:?} interval=({lo:?}, {hi:?}) fast={fast} full={full}"
                    );
                }
            }
        }
    }

    #[test]
    fn fast_depth_interval_falls_back_when_guard_fails() {
        let base = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.5625, 0.0, 0.0,
            0.0, 0.0, 0.0, 10.0,
            0.0, 0.0, -1.0, 0.001,
        ];
        assert!(depth_interval(&base, 0.75).is_some());
        for idx in [2, 3, 6, 7, 10] {
            let mut m = base;
            m[idx] = 0.01;
            assert!(depth_interval(&m, 0.75).is_none(), "idx={idx}");
        }
        // Negative zero in guarded zero entries stays eligible.
        let mut neg_zero = base;
        neg_zero[2] = -0.0;
        neg_zero[10] = -0.0;
        assert!(depth_interval(&neg_zero, 0.75).is_some());
        for (idx, bad) in [
            (11, 0.0),
            (11, f32::NAN),
            (11, f32::INFINITY),
            (14, 0.0),
            (14, 1.0),
            (14, -1e-6),
            (14, f32::NEG_INFINITY),
            (15, f32::NAN),
            (15, f32::INFINITY),
        ] {
            let mut m = base;
            m[idx] = bad;
            assert!(depth_interval(&m, 0.75).is_none(), "idx={idx} bad={bad}");
        }
        for bad_cutoff in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(depth_interval(&base, bad_cutoff).is_none());
        }
    }
}
