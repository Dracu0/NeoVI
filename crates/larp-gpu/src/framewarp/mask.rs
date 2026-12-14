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

#[repr(C)]
struct Constants {
    from_clip: [f32; 16],
    size: [u32; 2],
    cutoff_m: f32,
    pad: f32,
}

const WORDS: u32 = (size_of::<Constants>() / 4) as u32;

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
        let root = crate::host::root_signature_from_params(
            device,
            &[
                crate::host::root_param_constants(0, WORDS),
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
        let code = crate::host::compile(SHADER, s!("main"), s!("cs_5_1"))?;
        // SAFETY: the PSO description borrows `root` and `code` for creation only.
        unsafe {
            let pipeline =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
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
        let cb = Constants {
            from_clip: to_f32_16(&view.from_clip),
            size,
            cutoff_m,
            pad: 0.0,
        };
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
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRoot32BitConstants(0, WORDS, (&raw const cb).cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_base });
            list.SetPipelineState(&self.pipeline);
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
}
