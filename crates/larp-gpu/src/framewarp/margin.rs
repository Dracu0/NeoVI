//! Optional mirrored borders for Latewarp. Adapted from tomk134's vodka-fw
//! patch 1d559c9a (GPL-3.0-or-later), co-authored by Claude Fable 5.2.
//! https://github.com/tomk134/vodka-fw/tree/02792df2492a711c77b4903384f251dcb30741f6
//!
//! A reflected edge supplies texture where the warp would repeat a single
//! scanline. It cannot recover the scene beyond the camera's field of view.

use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use super::{Host, NgxLatewarpState, View, WarpFrameInputs, transition};

const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const WRITE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const SRC: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;
const SLOTS: usize = 8;
const VIEWS: u32 = 4;
const DEPTH: DXGI_FORMAT = DXGI_FORMAT_R32_FLOAT;

const SHADER: &str = r#"
cbuffer Bounds : register(b0) {
    int2 colorSize, depthSize;
    int2 colorPad, depthPad;
    float2 depthScale;
    uint2 exactDepth;
};
Texture2D<float4> colorIn : register(t0);
Texture2D<float> depthIn : register(t1);
RWTexture2D<float4> colorOut : register(u0);
RWTexture2D<float> depthOut : register(u1);

// The margin on either side never exceeds the source extent.
int2 mirrorPixel(int2 p, int2 size) {
    return min(max(p, -1 - p), 2 * size - 1 - p);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    int2 p = int2(tid.xy);
    if (all(p < colorSize + 2 * colorPad))
        colorOut[p] = colorIn.Load(int3(mirrorPixel(p - colorPad, colorSize), 0));
    int2 wideDepth = depthSize + 2 * depthPad;
    if (all(p < wideDepth)) {
        // Match color's exact FOV ratio (wideColor / colorSize) when depth_pad
        // had to round to a whole texel at non-integer upscaler ratios.
        int2 src;
        if (exactDepth.x != 0u) {
            src.x = p.x - depthPad.x;
        } else {
            float u = (float(p.x) + 0.5) / float(wideDepth.x);
            float su = 0.5 + (u - 0.5) * depthScale.x;
            src.x = int(floor(su * float(depthSize.x)));
        }
        if (exactDepth.y != 0u) {
            src.y = p.y - depthPad.y;
        } else {
            float u = (float(p.y) + 0.5) / float(wideDepth.y);
            float su = 0.5 + (u - 0.5) * depthScale.y;
            src.y = int(floor(su * float(depthSize.y)));
        }
        depthOut[p] = depthIn.Load(int3(clamp(mirrorPixel(src, depthSize), int2(0, 0), depthSize - 1), 0));
    }
}
"#;

#[repr(C)]
struct Constants {
    color_size: [i32; 2],
    depth_size: [i32; 2],
    color_pad: [i32; 2],
    depth_pad: [i32; 2],
    depth_scale: [f32; 2],
    exact_depth: [u32; 2],
}

const WORDS: u32 = (size_of::<Constants>() / 4) as u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    size: [u32; 2],
    depth: [u32; 2],
    pad: u32,
    depth_pad: [u32; 2],
    format: DXGI_FORMAT,
    depth_srv: DXGI_FORMAT,
}

impl Layout {
    fn new(
        color: &D3D12_RESOURCE_DESC,
        depth: &D3D12_RESOURCE_DESC,
        output: &D3D12_RESOURCE_DESC,
        render: [u32; 2],
        pad: u32,
    ) -> Option<Self> {
        if output.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || output.DepthOrArraySize != 1
            || output.SampleDesc.Count != 1
            || output.MipLevels != 1
            || !output
                .Flags
                .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        {
            return None;
        }
        Self::new_for_output(
            color,
            depth,
            [u32::try_from(output.Width).ok()?, output.Height],
            output.Format,
            render,
            pad,
        )
    }

    fn new_for_output(
        color: &D3D12_RESOURCE_DESC,
        depth: &D3D12_RESOURCE_DESC,
        out_size: [u32; 2],
        out_format: DXGI_FORMAT,
        render: [u32; 2],
        pad: u32,
    ) -> Option<Self> {
        let plain = |d: &D3D12_RESOURCE_DESC| {
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && d.DepthOrArraySize == 1
                && d.SampleDesc.Count == 1
                && d.MipLevels == 1
        };
        if !(1..=256).contains(&pad)
            || !plain(color)
            || !plain(depth)
            || color
                .Flags
                .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            || depth
                .Flags
                .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            || (color.Width, color.Height) != (u64::from(out_size[0]), out_size[1])
            || u64::from(render[0]) > depth.Width
            || render[1] > depth.Height
        {
            return None;
        }
        // Preserve the stored values. A typed sRGB SRV would decode them
        // before the UNORM UAV store, and integer views cannot bind here.
        let format = match color.Format {
            DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM => {
                DXGI_FORMAT_R8G8B8A8_UNORM
            }
            DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8A8_UNORM => {
                DXGI_FORMAT_B8G8R8A8_UNORM
            }
            DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => {
                DXGI_FORMAT_R10G10B10A2_UNORM
            }
            DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
                DXGI_FORMAT_R16G16B16A16_FLOAT
            }
            _ => return None,
        };
        if format != out_format {
            return None;
        }
        // Plane zero of a typeless depth/stencil resource is the depth.
        // A fully typed DSV resource cannot be reinterpreted as an SRV.
        let depth_srv = match depth.Format {
            DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => DEPTH,
            DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => DXGI_FORMAT_R16_UNORM,
            DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            _ => return None,
        };
        let size = [u32::try_from(color.Width).ok()?, color.Height];
        let limit = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        let mut depth_pad = [0; 2];
        for i in 0..2 {
            if size[i] < pad || size[i] > limit - 2 * pad || !(1..=limit).contains(&render[i]) {
                return None;
            }
            // Scale each axis independently, to the nearest depth texel.
            let n = (pad * render[i] + size[i] / 2) / size[i];
            if n == 0 || n > render[i] || render[i] + 2 * n > limit {
                return None;
            }
            depth_pad[i] = n;
        }
        let plan = Self {
            size,
            depth: render,
            pad,
            depth_pad,
            format,
            depth_srv,
        };
        let pixels = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
        let bpp = if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
            8
        } else {
            4
        };
        let bytes = 2 * bpp * pixels(plan.wide()) + 4 * pixels(plan.wide_depth());
        // Bound the payload even for a legal but extremely large D3D texture.
        (bytes <= 256 * 1024 * 1024).then_some(plan)
    }

    fn wide(self) -> [u32; 2] {
        self.size.map(|n| n + 2 * self.pad)
    }

    fn wide_depth(self) -> [u32; 2] {
        [0, 1].map(|i| self.depth[i] + 2 * self.depth_pad[i])
    }

    #[cfg(test)]
    fn constants(self) -> [u32; 8] {
        let [w, h] = self.size;
        let [dw, dh] = self.depth;
        let [dx, dy] = self.depth_pad;
        [w, h, dw, dh, self.pad, self.pad, dx, dy]
    }

    fn shader_constants(self) -> Constants {
        let wide = self.wide();
        let exact_depth = [0, 1].map(|i| {
            u32::from(
                u64::from(self.depth_pad[i]) * u64::from(self.size[i])
                    == u64::from(self.pad) * u64::from(self.depth[i]),
            )
        });
        let depth_scale = [0, 1].map(|i| wide[i] as f32 / self.size[i] as f32);
        Constants {
            color_size: self.size.map(|n| n as i32),
            depth_size: self.depth.map(|n| n as i32),
            color_pad: [self.pad as i32; 2],
            depth_pad: self.depth_pad.map(|n| n as i32),
            depth_scale,
            exact_depth,
        }
    }

    fn crop(self) -> D3D12_BOX {
        D3D12_BOX {
            left: self.pad,
            top: self.pad,
            front: 0,
            right: self.pad + self.size[0],
            bottom: self.pad + self.size[1],
            back: 1,
        }
    }

    fn camera(self, view: &View) -> View {
        let mut wide = *view;
        // Row vectors. Scale the projection's columns and its inverse's rows.
        for i in 0..2 {
            let scale = f64::from(self.size[i]) / f64::from(self.wide()[i]);
            for j in 0..4 {
                wide.to_clip[j][i] *= scale;
                wide.from_clip[i][j] /= scale;
            }
        }
        wide
    }
}

struct Pass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    slots: [Arc<()>; SLOTS],
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 2,
            OffsetInDescriptorsFromTableStart: at,
            ..Default::default()
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2),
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
        // SAFETY: the PSO description borrows the root and bytecode for creation.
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
            Ok(Self {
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
        slot: usize,
        color: &ID3D12Resource,
        depth: &ID3D12Resource,
        targets: &Targets,
    ) {
        let layout = targets.layout;
        let constants = layout.shader_constants();
        let [x, y] = [0, 1].map(|i| layout.wide()[i].max(layout.wide_depth()[i]).div_ceil(8));
        // SAFETY: the slot is exclusively leased until this list retires. Both
        // inputs are in READ. Only our two private UAVs change state here.
        unsafe {
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let offset = slot as u32 * VIEWS * step;
            let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.heap.GetCPUDescriptorHandleForHeapStart().ptr
                    + (offset + i * step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: self.heap.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(offset),
            };
            for (i, src, dst, format) in [
                (0, color, &targets.color, layout.format),
                (1, depth, &targets.depth, layout.depth_srv),
            ] {
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                device.CreateShaderResourceView(src, Some(&srv), cpu(i));
                // These are our own fully typed, single-mip textures.
                device.CreateUnorderedAccessView(dst, None, None, cpu(i + 2));
            }
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRoot32BitConstants(0, WORDS, (&raw const constants).cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            let barriers = |from, to| {
                [
                    transition(&targets.color, from, to),
                    transition(&targets.depth, from, to),
                ]
            };
            list.ResourceBarrier(&barriers(READ, WRITE));
            list.Dispatch(x, y, 1);
            list.ResourceBarrier(&barriers(WRITE, READ));
        }
    }
}

struct Targets {
    layout: Layout,
    ngx: Mutex<NgxLatewarpState>,
    color: ID3D12Resource,
    depth: ID3D12Resource,
    out: ID3D12Resource,
}

impl Targets {
    fn new(device: &ID3D12Device, layout: Layout) -> Option<Self> {
        for (format, write) in [
            (layout.format, true),
            (layout.depth_srv, false),
            (DEPTH, true),
        ] {
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: format,
                ..Default::default()
            };
            // SAFETY: a plain query into a matching, live support structure.
            unsafe {
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                    .ok()?;
            }
            let mut required = D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
            if write {
                required |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
                    | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
                if !support
                    .Support2
                    .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
                {
                    return None;
                }
            }
            if !support.Support1.contains(required) {
                return None;
            }
        }
        let texture = |[width, height]: [u32; 2], format, state| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: checked extent and typed UAV format, default heap.
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .ok()?;
            }
            made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t))
        };
        Some(Self {
            layout,
            ngx: Mutex::new(NgxLatewarpState::new()?),
            color: texture(layout.wide(), layout.format, READ)?,
            depth: texture(layout.wide_depth(), DEPTH, READ)?,
            out: texture(layout.wide(), layout.format, SRC)?,
        })
    }

    fn crop(&self, list: &ID3D12GraphicsCommandList, output: &ID3D12Resource) {
        let dst = D3D12_RESOURCE_STATE_COPY_DEST;
        // SAFETY: matching formats, full-sized destination and a checked center
        // box. `self.out` rests in COPY_SOURCE; `output` enters and leaves in WRITE.
        unsafe {
            let location = |r: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(r),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.ResourceBarrier(&[transition(output, WRITE, dst)]);
            list.CopyTextureRegion(
                &location(output),
                0,
                0,
                0,
                &location(&self.out),
                Some(&self.layout.crop()),
            );
            list.ResourceBarrier(&[transition(output, dst, WRITE)]);
        }
    }
}

/// The calling list holds this through its completion fence, even if NGX
/// failed after the dispatch. No modulo reuse of live descriptor ranges.
#[must_use]
pub(crate) struct Hold {
    _slot: Arc<()>,
    _pass: Arc<Pass>,
    _targets: Arc<Targets>,
    _color: ID3D12Resource,
    _depth: ID3D12Resource,
    _output: Option<ID3D12Resource>,
}

pub(super) struct MarginResult {
    pub(super) ok: bool,
    pub(super) hold: Hold,
    pub(super) mask_hold: Option<super::mask::Hold>,
    /// Populated when `output` was `None` (Direct crop): the padded `targets.out`
    /// resting in `COPY_SOURCE` and its center crop box.
    pub(super) direct: Option<(ID3D12Resource, D3D12_BOX)>,
}

#[derive(Default)]
pub(super) struct Margin {
    pass: Option<Arc<Pass>>,
    targets: [Option<Arc<Targets>>; 2],
    failed: bool,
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

impl Margin {
    fn disable(&mut self) {
        // No retry this session. Only in-flight guards need these now.
        self.failed = true;
        self.targets = [None, None];
        self.pass = None;
    }

    pub(super) fn before_resize(&mut self) {
        // Keep delayed guards visible to target_slot, so even across repeated
        // resizes at most two sets of textures and NGX handles can exist.
        for entry in &mut self.targets {
            if entry.as_ref().is_some_and(|t| Arc::strong_count(t) == 1) {
                *entry = None;
            }
        }
    }

    /// Inputs enter and leave in READ. When `output` is `Some`, it enters and
    /// leaves in WRITE; when `None`, `targets.out` (resting in `COPY_SOURCE`)
    /// and its center crop box are returned in `direct`. `None` means no
    /// commands recorded, so the caller can evaluate its original warp.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &mut self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        color: &ID3D12Resource,
        output: Option<&ID3D12Resource>,
        out_size: [u32; 2],
        out_format: DXGI_FORMAT,
        inputs: &WarpFrameInputs,
        target: &View,
        pad: u32,
        matrix_buffer: Option<&ID3D12Resource>,
        weapon_dist: Option<f32>,
        weapon_mask: &mut super::mask::WeaponMask,
    ) -> Option<MarginResult> {
        if pad == 0 || self.failed {
            return None;
        }
        // SAFETY: the caller owns the textures for the recording.
        let layout = unsafe {
            match output {
                Some(out) => Layout::new(
                    &color.GetDesc(),
                    &inputs.depth.GetDesc(),
                    &out.GetDesc(),
                    inputs.depth_size,
                    pad,
                )?,
                None => Layout::new_for_output(
                    &color.GetDesc(),
                    &inputs.depth.GetDesc(),
                    out_size,
                    out_format,
                    inputs.depth_size,
                    pad,
                )?,
            }
        };
        if self.pass.is_none() {
            match Pass::new(&host.device) {
                Ok(pass) => self.pass = Some(Arc::new(pass)),
                Err(error) => {
                    tracing::warn!(%error, "frame warp: mirrored edge shader unavailable, using original warp");
                    self.disable();
                    return None;
                }
            }
        }
        let pass = self.pass.as_ref()?;
        let slot = free_slot(&pass.slots)?;
        // Both presentation paths submit to the same graphics queue. The
        // barriers order each use of the shared textures. Never reconfigure
        // an NGX handle for a different size while it can still be in use.
        let index = target_slot(&self.targets, |t| t.layout == layout)?;
        let entry = &mut self.targets[index];
        if entry.as_ref().is_none_or(|t| t.layout != layout) {
            *entry = None;
            let Some(made) = Targets::new(&host.device, layout) else {
                tracing::warn!(
                    ?layout,
                    "frame warp: mirrored edge targets unavailable, using original warp"
                );
                self.disable();
                return None;
            };
            tracing::info!(?layout, "frame warp: mirrored edge targets created");
            *entry = Some(Arc::new(made));
        }
        let targets = entry.as_ref()?;
        let hold = Hold {
            _slot: pass.slots[slot].clone(),
            _pass: pass.clone(),
            _targets: targets.clone(),
            _color: color.clone(),
            _depth: inputs.depth.clone(),
            _output: output.cloned(),
        };
        pass.dispatch(&host.device, list, slot, color, &inputs.depth, targets);
        let wide_rendered = layout.camera(&inputs.view);
        let wide_depth = layout.wide_depth();
        let mask_out = weapon_dist.and_then(|dist| {
            weapon_mask.record(&host.device, list, &targets.depth, wide_depth, &wide_rendered, dist)
        });
        let (mask_tex, mask_hold) = match mask_out {
            Some((tex, hold)) => (Some(tex), Some(hold)),
            None => (None, None),
        };
        let no_warp_mask = mask_tex.as_ref().map(|tex| (tex, wide_depth));
        // SAFETY: `targets.out` rests in COPY_SOURCE; bracket NGX Evaluate in WRITE.
        unsafe {
            list.ResourceBarrier(&[transition(&targets.out, SRC, WRITE)]);
        }
        let ok = targets
            .ngx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evaluate(
                list,
                &targets.color,
                &targets.depth,
                &targets.out,
                layout.wide(),
                wide_depth,
                inputs.depth_inverted,
                &layout.camera(target),
                &wide_rendered,
                matrix_buffer,
                no_warp_mask,
            );
        // SAFETY: restore `targets.out` to COPY_SOURCE on either result.
        unsafe {
            list.ResourceBarrier(&[transition(&targets.out, WRITE, SRC)]);
        }
        let direct = if ok {
            if let Some(out) = output {
                targets.crop(list, out);
                None
            } else {
                Some((targets.out.clone(), layout.crop()))
            }
        } else {
            let direct = output.is_none().then(|| (targets.out.clone(), layout.crop()));
            self.disable();
            direct
        };
        Some(MarginResult {
            ok,
            hold,
            mask_hold,
            direct,
        })
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod fov_tests {
    fn map_depth_axis(p: i32, color_size: i32, color_pad: i32, depth_size: i32, depth_pad: i32) -> i32 {
        let src = if depth_pad * color_size == color_pad * depth_size {
            p - depth_pad
        } else {
            let wide_color = color_size + 2 * color_pad;
            let wide_depth = depth_size + 2 * depth_pad;
            let u = (p as f32 + 0.5) / wide_depth as f32;
            let su = 0.5 + (u - 0.5) * (wide_color as f32 / color_size as f32);
            (su * depth_size as f32).floor() as i32
        };
        let mirrored = src.max(-1 - src).min(2 * depth_size - 1 - src);
        mirrored.clamp(0, depth_size - 1)
    }

    #[test]
    fn depth_mapping_is_exact_for_integer_ratios_and_bounded_for_fractional() {
        // Exact integer ratio: 1280x720 in 1920x1080 with pad 96 -> depth_pad 64.
        for p in 0..1408 {
            let raw = p - 64;
            let expected = raw.max(-1 - raw).min(2 * 1280 - 1 - raw);
            assert_eq!(map_depth_axis(p, 1920, 96, 1280, 64), expected);
        }
        // Non-integer ratio: 713 in 1080 with pad 96 -> rounded depth_pad 63 (wide_depth 839).
        assert_eq!(map_depth_axis(419, 1080, 96, 713, 63), 356);
        assert_eq!(map_depth_axis(63, 1080, 96, 713, 63), 0);
        assert_eq!(map_depth_axis(775, 1080, 96, 713, 63), 712);
        for p in 0..839 {
            let mapped = map_depth_axis(p, 1080, 96, 713, 63);
            assert!((0..713).contains(&mapped), "p={p} mapped={mapped}");
        }
    }
}
