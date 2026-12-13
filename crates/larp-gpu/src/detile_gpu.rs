//! GPU detiling of addressable, non-XOR streamed block-compressed mips.

use larp_formats::texture::{Dimension, Layout, Swizzle};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};
use windows::core::s;
use windows::Win32::Graphics::Direct3D12::*;

use crate::hostmem::Pool;

const SHADER: &str = r#"
cbuffer Params : register(b0) {
    uint width, height, row_pitch, bpe;
    uint block_w_log2, block_h_log2, blocks_per_row, block_bytes;
    uint x0, x1, x2, x3, x4, x5, x6, x7;
    uint y0, y1, y2, y3, y4, y5, y6, y7;
};
ByteAddressBuffer tiled : register(t0);
RWByteAddressBuffer out_bytes : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x, y = id.y;
    if (x >= width || y >= height) return;
    uint src = (((y >> block_h_log2) * blocks_per_row) + (x >> block_w_log2)) * block_bytes;
    src |= ((x & 1) != 0 ? x0 : 0) | ((x & 2) != 0 ? x1 : 0);
    src |= ((x & 4) != 0 ? x2 : 0) | ((x & 8) != 0 ? x3 : 0);
    src |= ((x & 16) != 0 ? x4 : 0) | ((x & 32) != 0 ? x5 : 0);
    src |= ((x & 64) != 0 ? x6 : 0) | ((x & 128) != 0 ? x7 : 0);
    src |= ((y & 1) != 0 ? y0 : 0) | ((y & 2) != 0 ? y1 : 0);
    src |= ((y & 4) != 0 ? y2 : 0) | ((y & 8) != 0 ? y3 : 0);
    src |= ((y & 16) != 0 ? y4 : 0) | ((y & 32) != 0 ? y5 : 0);
    src |= ((y & 64) != 0 ? y6 : 0) | ((y & 128) != 0 ? y7 : 0);
    uint dst = y * row_pitch + x * bpe;
    if (bpe == 8) out_bytes.Store2(dst, tiled.Load2(src));
    else out_bytes.Store4(dst, tiled.Load4(src));
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

/// Size of each reusable GPU detile scratch buffer (8 MiB).
pub(crate) const SCRATCH_SIZE: u64 = 8 * 1024 * 1024;
/// Required placement alignment for `CopyTextureRegion` footprints (512 bytes).
pub(crate) const PLACEMENT_ALIGNMENT: u64 = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;
struct Scratch<T> {
    buffer: T,
    used: AtomicU64,
}
// A burst of high-detail textures used to allocate an unlimited number of
// default-heap buffers on storage workers, then release them on the next
// burst. Driver work there can block command recording for hundreds of ms.
// Keep a small reusable pool. Overflow is detiled on the requesting CPU
// worker, which already has the complete source data.
const SCRATCH_ARENAS: usize = 2;

struct ScratchPool<T> {
    arenas: Vec<Arc<Scratch<T>>>,
    creating: bool,
}

impl<T> ScratchPool<T> {
    const fn new() -> Self {
        Self {
            arenas: Vec::new(),
            creating: false,
        }
    }
}

static SCRATCH: Mutex<ScratchPool<ID3D12Resource>> = Mutex::new(ScratchPool::new());

fn output_buffer(
    bytes: u64,
    make: impl FnOnce(u64) -> Option<ID3D12Resource>,
) -> Option<(ID3D12Resource, u64, Arc<Scratch<ID3D12Resource>>)> {
    output_buffer_in(&SCRATCH, bytes, make)
}

fn output_buffer_in<T: Clone>(
    scratch: &Mutex<ScratchPool<T>>,
    bytes: u64,
    make: impl FnOnce(u64) -> Option<T>,
) -> Option<(T, u64, Arc<Scratch<T>>)> {
    let len = bytes.checked_next_multiple_of(PLACEMENT_ALIGNMENT)?;
    if len == 0 || len > SCRATCH_SIZE {
        return None;
    }
    let mut pool = scratch.lock().unwrap_or_else(|e| e.into_inner());
    for arena in &pool.arenas {
        // The pool is the only owner once all submitted work has retired.
        // Only this lock can hand out a new reservation on an idle arena.
        let at = if Arc::strong_count(arena) == 1 {
            0
        } else {
            arena.used.load(Ordering::Relaxed)
        };
        if at + len <= SCRATCH_SIZE {
            arena.used.store(at + len, Ordering::Relaxed);
            return Some((arena.buffer.clone(), at, arena.clone()));
        }
    }
    if pool.creating || pool.arenas.len() >= SCRATCH_ARENAS {
        return None;
    }
    pool.creating = true;
    drop(pool);
    let buffer = make(SCRATCH_SIZE);
    let mut pool = scratch.lock().unwrap_or_else(|e| e.into_inner());
    pool.creating = false;
    let arena = Arc::new(Scratch {
        buffer: buffer?,
        used: AtomicU64::new(len),
    });
    pool.arenas.push(arena.clone());
    Some((arena.buffer.clone(), 0, arena))
}

fn pass() -> Option<&'static Pass> {
    PASS.get_or_init(|| {
        let made = make_pass();
        if let Err(e) = &made {
            tracing::warn!(error = %e, "GPU mip detile unavailable; using CPU detile");
        }
        made.ok()
    })
    .as_ref()
}

fn make_pass() -> windows::core::Result<Pass> {
    let host = crate::host::host().ok_or_else(windows::core::Error::empty)?;
    make_pass_for(&host.device)
}

fn make_pass_for(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let params = [
        crate::host::root_param_constants(0, 24),
        crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
    ];
    let root = crate::host::root_signature_from_params(device, &params)?;
    // SAFETY: the descriptions and compiled bytes live through their calls.
    unsafe {
        let code = crate::host::compile(SHADER, s!("main"), s!("cs_5_1"))?;
        let pipeline = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        Ok(Pass { root, pipeline })
    }
}

/// Whether GPU detiling is on: `LARP_GPU_DETILE=0` (or `off`) is the
/// kill-switch and keeps every mip on the CPU detile path. Read once; the
/// switch is runtime-only and never enters a shader-cache key (the shader
/// here is an internal FXC `cs_5_1` helper, not a title pipeline).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::explicit_bool_env("LARP_GPU_DETILE")
            .unwrap_or_else(|| !crate::rebar_fast_path().cpu_detile)
    })
}

/// The source upload and scratch output must live until the mip send finishes.
#[derive(Clone)]
pub(crate) struct Prepared {
    pub raw: ID3D12Resource,
    pub raw_at: u64,
    pub output: ID3D12Resource,
    output_at: u64,
    output_bytes: u64,
    _scratch: Arc<Scratch<ID3D12Resource>>,
    pub footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    params: [u32; 24],
}

impl Prepared {
    pub(crate) fn scratch_hold(&self) -> impl Send + 'static {
        self._scratch.clone()
    }

    // Wired into host.rs::flush_wave in Wave P3.
    #[allow(dead_code)]
    pub(crate) fn output_bytes(&self) -> u64 {
        self.output_bytes
    }
}

// SAFETY: D3D12 resources are free-threaded; the source mapping is copied before publication.
unsafe impl Send for Prepared {}

pub(crate) fn prepare(
    layout: &Layout,
    mip: u32,
    source: &[u8],
    mut footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    output_bytes: u64,
) -> Option<Prepared> {
    if !enabled() || !supports(layout, mip) || pass().is_none() || source.len() > u32::MAX as usize {
        return None;
    }
    let host = crate::host::host()?;
    let params = parameters(layout, mip, footprint.Footprint.RowPitch)?;
    let (output, output_at, scratch) =
        output_buffer(output_bytes, |size| host.uav_buffer(Pool::Streamed, size))?;
    let (raw, raw_at, data) = crate::texevents::upload_memory(source.len() as u64)?;
    // SAFETY: upload_memory maps at least source.len() writable bytes at data.
    unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), data, source.len()) };
    footprint.Offset = output_at;
    Some(Prepared {
        raw,
        raw_at,
        output,
        output_at,
        output_bytes,
        _scratch: scratch,
        footprint,
        params,
    })
}

fn parameters(layout: &Layout, mip: u32, row_pitch: u32) -> Option<[u32; 24]> {
    if !supports(layout, mip) {
        return None;
    }
    let m = &layout.mips[mip as usize];
    let base = layout.offset(mip, 0, 0, 0).ok()?;
    let mut params = [0u32; 24];
    params[..8].copy_from_slice(&[
        m.width,
        m.height,
        row_pitch,
        layout.desc.element_bytes,
        layout.block[0].trailing_zeros(),
        layout.block[1].trailing_zeros(),
        m.pitch / layout.block[0],
        layout.alignment.try_into().ok()?,
    ]);
    for bit in 0..8 {
        let x = 1 << bit;
        if x < m.width.min(layout.block[0]) {
            params[8 + bit] = (layout.offset(mip, x, 0, 0).ok()? - base).try_into().ok()?;
        }
        if x < m.height.min(layout.block[1]) {
            params[16 + bit] = (layout.offset(mip, 0, x, 0).ok()? - base).try_into().ok()?;
        }
    }
    Some(params)
}

/// Records one dispatch and leaves its output ready for CopyTextureRegion.
/// prepare() established the pipeline and valid resource sizes first.
///
/// # Safety
///
/// The caller must provide an open graphics command list and keep `prepared`'s
/// resources alive until the GPU finishes executing the submission.
// SAFETY: caller supplies an open list and keeps prepared resources alive through execution.
#[allow(dead_code)]
pub(crate) unsafe fn record(list: &ID3D12GraphicsCommandList, prepared: &Prepared) {
    let Some(pass) = pass() else { return };
    // SAFETY: the caller owns an open list and live resources.
    unsafe { record_with(pass, list, prepared) };
}

// SAFETY: caller supplies an open list, valid pass, and live resources sized for
// `raw_at` and `output_at`.
unsafe fn record_dispatch_with(
    pass: &Pass,
    list: &ID3D12GraphicsCommandList,
    output: &ID3D12Resource,
    output_at: u64,
    prepared: &Prepared,
    bind_pipeline: bool,
) {
    // SAFETY: the list is open, resources live through submission, and prepare
    // established row, source, and output bounds.
    unsafe {
        if bind_pipeline {
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pipeline);
        }
        list.SetComputeRoot32BitConstants(0, 24, prepared.params.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(
            1,
            prepared.raw.GetGPUVirtualAddress() + prepared.raw_at,
        );
        list.SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress() + output_at);
        list.Dispatch(prepared.params[0].div_ceil(64), prepared.params[1], 1);
    }
}

// SAFETY: caller supplies an open list and keeps prepared resources alive through execution.
unsafe fn record_with(pass: &Pass, list: &ID3D12GraphicsCommandList, prepared: &Prepared) {
    // SAFETY: the list is open, the resources live through the submission, and
    // prepare established row, source, and output bounds.
    unsafe {
        list.ResourceBarrier(&[crate::host::transition(
            &prepared.output,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        record_dispatch_with(pass, list, &prepared.output, prepared.output_at, prepared, true);
        list.ResourceBarrier(&[crate::host::transition(
            &prepared.output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
}

/// A 512-byte-aligned byte slice `(offset, size)` inside an 8 MiB scratch buffer.
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScratchSlice {
    pub offset: u64,
    pub size: u64,
}

/// Placement outcome for one mip inside a wave scratch chunk.
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkPlacement {
    /// Fits in the current chunk at `(offset, size)`.
    Fits(ScratchSlice),
    /// Current chunk would overflow; flush it first, then start a new chunk at `offset = 0`.
    NewChunk(ScratchSlice),
    /// Zero-sized or larger than `capacity` even alone; use single-mip fallback.
    Oversized,
}

/// 512-byte-aligned bump suballocator over an 8 MiB scratch buffer (`SCRATCH_SIZE`),
/// splitting waves whose total footprint exceeds `capacity` into chunks.
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct WaveSuballocator {
    capacity: u64,
    used: u64,
}

#[allow(dead_code)]
impl WaveSuballocator {
    pub(crate) const fn new() -> Self {
        Self::with_capacity(SCRATCH_SIZE)
    }

    pub(crate) const fn with_capacity(capacity: u64) -> Self {
        Self { capacity, used: 0 }
    }

    pub(crate) const fn capacity(&self) -> u64 {
        self.capacity
    }

    pub(crate) const fn used(&self) -> u64 {
        self.used
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.used == 0
    }

    /// Reserves a 512-byte-aligned slice for `bytes`. When the current chunk lacks
    /// space (`self.used > 0`), resets to `offset = 0` and returns `NewChunk`.
    /// Leaves `self.used` untouched and returns `Oversized` when `bytes == 0` or
    /// its aligned footprint exceeds `self.capacity`.
    pub(crate) fn alloc(&mut self, bytes: u64) -> ChunkPlacement {
        let Some(aligned) = bytes.checked_next_multiple_of(PLACEMENT_ALIGNMENT) else {
            return ChunkPlacement::Oversized;
        };
        if aligned == 0 || aligned > self.capacity {
            return ChunkPlacement::Oversized;
        }
        if aligned <= self.capacity - self.used {
            let slice = ScratchSlice {
                offset: self.used,
                size: aligned,
            };
            self.used += aligned;
            ChunkPlacement::Fits(slice)
        } else {
            let slice = ScratchSlice {
                offset: 0,
                size: aligned,
            };
            self.used = aligned;
            ChunkPlacement::NewChunk(slice)
        }
    }

    pub(crate) fn reset(&mut self) {
        self.used = 0;
    }
}

#[allow(dead_code)]
impl Default for WaveSuballocator {
    fn default() -> Self {
        Self::new()
    }
}

struct PendingCopy {
    dst: ID3D12Resource,
    subresource: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

/// Batches GPU detile dispatches and `CopyTextureRegion` copies across `host.rs::flush_wave`
/// using an 8 MiB scratch suballocator (`WaveSuballocator`), replacing `3N` per-mip
/// barriers with 2 batched barriers per chunk (`1× UAV→COPY_SOURCE` after dispatches,
/// `1× COPY_SOURCE→UNORDERED_ACCESS` between chunks or `1× COPY_SOURCE→COMMON` on finish).
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
#[must_use = "call WaveBatch::finish(list) or finish_wave(list, wave) to flush batched GPU detile copies"]
pub(crate) struct WaveBatch {
    suballoc: WaveSuballocator,
    scratch: Option<ID3D12Resource>,
    pending: Vec<PendingCopy>,
    pso_bound: bool,
    chunks: usize,
    dispatches: usize,
    barriers: usize,
}

#[allow(dead_code)]
impl WaveBatch {
    pub(crate) fn new() -> Self {
        Self {
            suballoc: WaveSuballocator::new(),
            scratch: None,
            pending: Vec::new(),
            pso_bound: false,
            chunks: 0,
            dispatches: 0,
            barriers: 0,
        }
    }

    pub(crate) fn with_scratch(scratch: ID3D12Resource) -> Self {
        Self::with_scratch_capacity(scratch, SCRATCH_SIZE)
    }

    pub(crate) fn with_scratch_capacity(scratch: ID3D12Resource, capacity: u64) -> Self {
        Self {
            suballoc: WaveSuballocator::with_capacity(capacity),
            scratch: Some(scratch),
            pending: Vec::new(),
            pso_bound: false,
            chunks: 0,
            dispatches: 0,
            barriers: 0,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub(crate) fn chunks(&self) -> usize {
        self.chunks
    }

    pub(crate) fn dispatches(&self) -> usize {
        self.dispatches
    }

    pub(crate) fn barriers(&self) -> usize {
        self.barriers
    }

    /// Suballocates a 512-byte-aligned slice for `prepared`, dispatches detiling into the
    /// wave scratch buffer, and queues its `CopyTextureRegion` into `(dst, subresource)`.
    /// Flushes the previous chunk with 2 barriers if the 8 MiB scratch fills up.
    ///
    /// # Safety
    ///
    /// `list` must be an open graphics command list, `dst` must already be in
    /// `D3D12_RESOURCE_STATE_COPY_DEST` (as guaranteed by `host.rs::flush_wave`),
    /// and all resources (`prepared`, `dst`, wave scratch) must remain alive through GPU execution.
    pub(crate) unsafe fn push(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        prepared: &Prepared,
        dst: &ID3D12Resource,
        subresource: u32,
    ) {
        let Some(pass) = pass() else { return };
        // SAFETY: caller guarantees open list, COPY_DEST destination, and live resources.
        unsafe { self.push_with(pass, list, prepared, dst, subresource) };
    }

    // SAFETY: caller guarantees open list, valid pass, COPY_DEST destination, and live resources.
    unsafe fn push_with(
        &mut self,
        pass: &Pass,
        list: &ID3D12GraphicsCommandList,
        prepared: &Prepared,
        dst: &ID3D12Resource,
        subresource: u32,
    ) {
        let slice = match self.suballoc.alloc(prepared.output_bytes) {
            ChunkPlacement::Oversized => {
                // SAFETY: flush pending chunk to COMMON before running single-mip fallback.
                unsafe {
                    self.flush_chunk(list, true);
                    record_with(pass, list, prepared);
                    record_copy(
                        list,
                        &prepared.output,
                        prepared.output_at,
                        dst,
                        subresource,
                        prepared.footprint,
                    );
                    list.ResourceBarrier(&[crate::host::transition(
                        &prepared.output,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    )]);
                }
                self.pso_bound = true;
                self.dispatches += 1;
                self.barriers += 3;
                return;
            }
            ChunkPlacement::NewChunk(slice) => {
                // SAFETY: current chunk is full; transition UAV -> COPY_SRC -> copies -> UAV.
                unsafe { self.flush_chunk(list, false) };
                slice
            }
            ChunkPlacement::Fits(slice) => slice,
        };

        let scratch = self.scratch.get_or_insert_with(|| prepared.output.clone());
        // SAFETY: `scratch` starts in COMMON (implicitly promotes to UAV on first dispatch)
        // or was transitioned to UAV by `flush_chunk(_, false)`, and `slice` fits inside it.
        unsafe {
            record_dispatch_with(pass, list, scratch, slice.offset, prepared, !self.pso_bound);
        }
        self.pso_bound = true;
        self.dispatches += 1;
        self.pending.push(PendingCopy {
            dst: dst.clone(),
            subresource,
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: slice.offset,
                ..prepared.footprint
            },
        });
    }

    // SAFETY: `list` is open, `scratch` is in UNORDERED_ACCESS, and all queued `dst` textures
    // are in D3D12_RESOURCE_STATE_COPY_DEST.
    unsafe fn flush_chunk(&mut self, list: &ID3D12GraphicsCommandList, to_common: bool) {
        if self.pending.is_empty() {
            return;
        }
        let Some(scratch) = self.scratch.as_ref() else {
            self.pending.clear();
            return;
        };
        let after_copy_state = if to_common {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        };
        // SAFETY: `scratch` holds all dispatched outputs in UNORDERED_ACCESS, every `dst`
        // is in COPY_DEST, and resources live through GPU execution.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                scratch,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            for copy in self.pending.drain(..) {
                record_copy(
                    list,
                    scratch,
                    copy.footprint.Offset,
                    &copy.dst,
                    copy.subresource,
                    copy.footprint,
                );
            }
            list.ResourceBarrier(&[crate::host::transition(
                scratch,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                after_copy_state,
            )]);
        }
        self.chunks += 1;
        self.barriers += 2;
    }

    /// Flushes any remaining dispatches in the wave (`1× UAV→COPY_SOURCE`, copies,
    /// `1× COPY_SOURCE→COMMON`), leaving the scratch buffer in `COMMON` and resetting
    /// the suballocator for optional reuse.
    ///
    /// # Safety
    ///
    /// `list` must be open and every queued destination texture must still be in
    /// `D3D12_RESOURCE_STATE_COPY_DEST`.
    pub(crate) unsafe fn finish(&mut self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: caller upholds open list and COPY_DEST destination state.
        unsafe { self.flush_chunk(list, true) };
        self.suballoc.reset();
        self.pso_bound = false;
    }
}

#[allow(dead_code)]
impl Default for WaveBatch {
    fn default() -> Self {
        Self::new()
    }
}

/// Begins a new GPU detile wave batch over the 8 MiB scratch buffer.
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
pub(crate) fn begin_wave() -> WaveBatch {
    WaveBatch::new()
}

/// Records one GPU detile compute dispatch writing `prepared`'s detiled output into
/// `output` at 512-byte-aligned byte `offset`.
///
/// # Safety
///
/// `list` must be open, `output` must be in `UNORDERED_ACCESS` (or `COMMON` for implicit
/// buffer promotion) with at least `offset + prepared.output_bytes()` bytes, and resources
/// must remain alive through GPU execution.
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
pub(crate) unsafe fn record_dispatch(
    list: &ID3D12GraphicsCommandList,
    output: &ID3D12Resource,
    offset: u64,
    prepared: &Prepared,
    bind_pipeline: bool,
) {
    let Some(pass) = pass() else { return };
    // SAFETY: caller guarantees open list, valid resource state, bounds, and lifetimes.
    unsafe { record_dispatch_with(pass, list, output, offset, prepared, bind_pipeline) };
}

/// Records one `CopyTextureRegion` copying `footprint` from `(output, offset)` into `(dst, subresource)`.
///
/// # Safety
///
/// `list` must be open, `output` must be in `COPY_SOURCE`, `dst` must be in `COPY_DEST`
/// (as maintained by `host.rs::flush_wave`), and both resources must remain alive through execution.
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
pub(crate) unsafe fn record_copy(
    list: &ID3D12GraphicsCommandList,
    output: &ID3D12Resource,
    offset: u64,
    dst: &ID3D12Resource,
    subresource: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the union borrows this live COM resource through command recording.
        pResource: unsafe { std::mem::transmute_copy(dst) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: subresource,
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the union borrows this live COM resource through command recording.
        pResource: unsafe { std::mem::transmute_copy(output) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset,
                ..footprint
            },
        },
    };
    // SAFETY: open list, live resources, valid states and subresource footprint.
    unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
}

/// Finishes `wave` by flushing its remaining chunk copies onto `list` and returning
/// the scratch buffer to `D3D12_RESOURCE_STATE_COMMON`.
///
/// # Safety
///
/// `list` must be open and every queued destination texture must still be in `COPY_DEST`.
// Wired into host.rs::flush_wave in Wave P3.
#[allow(dead_code)]
pub(crate) unsafe fn finish_wave(list: &ID3D12GraphicsCommandList, mut wave: WaveBatch) {
    // SAFETY: caller upholds open list and COPY_DEST destination state.
    unsafe { wave.finish(list) };
}

/// Only layouts whose addresses the format library can calculate are eligible.
/// The caller retains the CPU detile path for every other layout.
pub(crate) fn supports(layout: &Layout, mip: u32) -> bool {
    let d = &layout.desc;
    let Some(m) = layout.mips.get(mip as usize) else {
        return false;
    };
    d.dimension == Dimension::Tex2d
        && d.depth == 1
        && !layout.thick
        && d.samples == 1
        && d.block == 4
        && matches!(d.element_bytes, 8 | 16)
        && d.swizzle != Swizzle::LINEAR
        && !d.swizzle.xor()
        && layout.addressable()
        && m.tail.is_none()
        && u64::from(m.width) * u64::from(m.height) * u64::from(d.element_bytes) >= 64 * 1024
        && u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes) >= 64 * 1024
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_formats::texture::Desc;

    #[test]
    fn scratch_pool_bounds_bursts_and_reuses_only_retired_space() {
        let pool = Mutex::new(ScratchPool::new());
        let make = |size| pool.try_lock().ok().map(|_| size);
        let reserve = |size| output_buffer_in(&pool, size, make);
        let first = reserve(1).unwrap();
        let rest = reserve(SCRATCH_SIZE - 512).unwrap();
        assert_eq!(rest.1, 512);
        assert!(Arc::ptr_eq(&first.2, &rest.2));
        let second = reserve(SCRATCH_SIZE).unwrap();
        assert!(!Arc::ptr_eq(&first.2, &second.2));
        drop(first);
        assert!(reserve(512).is_none());
        drop(rest);
        let reused = output_buffer_in(&pool, 512, |_| panic!("should reuse")).unwrap();
        assert_eq!(reused.1, 0);
        assert!(!Arc::ptr_eq(&second.2, &reused.2));
        assert!(reserve(SCRATCH_SIZE + 1).is_none());
        assert!(reserve(u64::MAX).is_none());
    }

    #[test]
    fn wave_suballocator_normal_batching_aligns_to_512_bytes() {
        assert_eq!(PLACEMENT_ALIGNMENT, 512);
        assert_eq!(SCRATCH_SIZE, 8 * 1024 * 1024);
        let mut sub = WaveSuballocator::new();
        let cases = [
            (1u64, 0u64, 512u64),
            (500, 512, 512),
            (512, 1024, 512),
            (513, 1536, 1024),
            (65_536, 2560, 65_536),
            (131_073, 68_096, 131_584),
        ];
        let mut expected_used = 0u64;
        for (req, expected_off, expected_sz) in cases {
            assert_eq!(
                sub.alloc(req),
                ChunkPlacement::Fits(ScratchSlice {
                    offset: expected_off,
                    size: expected_sz,
                })
            );
            assert_eq!(expected_off % PLACEMENT_ALIGNMENT, 0);
            assert_eq!(expected_sz % PLACEMENT_ALIGNMENT, 0);
            expected_used += expected_sz;
            assert_eq!(sub.used(), expected_used);
        }
        assert!(!sub.is_empty());
    }

    #[test]
    fn wave_suballocator_exact_fit_boundary() {
        let mut sub = WaveSuballocator::new();
        assert_eq!(
            sub.alloc(SCRATCH_SIZE - PLACEMENT_ALIGNMENT),
            ChunkPlacement::Fits(ScratchSlice {
                offset: 0,
                size: SCRATCH_SIZE - PLACEMENT_ALIGNMENT,
            })
        );
        assert_eq!(
            sub.alloc(PLACEMENT_ALIGNMENT),
            ChunkPlacement::Fits(ScratchSlice {
                offset: SCRATCH_SIZE - PLACEMENT_ALIGNMENT,
                size: PLACEMENT_ALIGNMENT,
            })
        );
        assert_eq!(sub.used(), SCRATCH_SIZE);

        // Next 1-byte mip triggers a new chunk at offset 0.
        assert_eq!(
            sub.alloc(1),
            ChunkPlacement::NewChunk(ScratchSlice {
                offset: 0,
                size: PLACEMENT_ALIGNMENT,
            })
        );
        assert_eq!(sub.used(), PLACEMENT_ALIGNMENT);

        // Unaligned size just below SCRATCH_SIZE rounds up to exact SCRATCH_SIZE.
        let mut exact = WaveSuballocator::new();
        assert_eq!(
            exact.alloc(SCRATCH_SIZE - 511),
            ChunkPlacement::Fits(ScratchSlice {
                offset: 0,
                size: SCRATCH_SIZE,
            })
        );
        assert_eq!(exact.used(), SCRATCH_SIZE);
    }

    #[test]
    fn wave_suballocator_multi_chunk_overflow_split() {
        const MIB: u64 = 1024 * 1024;
        let mut sub = WaveSuballocator::new();
        assert_eq!(
            sub.alloc(3 * MIB),
            ChunkPlacement::Fits(ScratchSlice { offset: 0, size: 3 * MIB })
        );
        assert_eq!(
            sub.alloc(3 * MIB),
            ChunkPlacement::Fits(ScratchSlice { offset: 3 * MIB, size: 3 * MIB })
        );
        // 3 + 3 + 3 = 9 MiB > 8 MiB -> splits into chunk 1 at offset 0.
        assert_eq!(
            sub.alloc(3 * MIB),
            ChunkPlacement::NewChunk(ScratchSlice { offset: 0, size: 3 * MIB })
        );
        // Exact fill of remaining 5 MiB in chunk 1.
        assert_eq!(
            sub.alloc(5 * MIB),
            ChunkPlacement::Fits(ScratchSlice { offset: 3 * MIB, size: 5 * MIB })
        );
        // Next mip spills into chunk 2.
        assert_eq!(
            sub.alloc(1 * MIB),
            ChunkPlacement::NewChunk(ScratchSlice { offset: 0, size: 1 * MIB })
        );
        assert_eq!(
            sub.alloc(4 * MIB),
            ChunkPlacement::Fits(ScratchSlice { offset: 1 * MIB, size: 4 * MIB })
        );
        assert_eq!(sub.used(), 5 * MIB);
    }

    #[test]
    fn wave_suballocator_oversized_single_mip_fallback_preserves_chunk() {
        let mut sub = WaveSuballocator::new();
        assert_eq!(
            sub.alloc(4096),
            ChunkPlacement::Fits(ScratchSlice { offset: 0, size: 4096 })
        );
        for bad in [0, SCRATCH_SIZE + 1, SCRATCH_SIZE + PLACEMENT_ALIGNMENT, u64::MAX] {
            assert_eq!(sub.alloc(bad), ChunkPlacement::Oversized, "size {bad}");
            assert_eq!(sub.used(), 4096, "oversized/zero mip {bad} must not alter chunk cursor");
        }
        assert_eq!(
            sub.alloc(512),
            ChunkPlacement::Fits(ScratchSlice { offset: 4096, size: 512 })
        );
    }

    #[test]
    fn wave_suballocator_empty_wave_and_reset() {
        let mut sub = WaveSuballocator::default();
        assert!(sub.is_empty());
        assert_eq!(sub.used(), 0);
        assert_eq!(sub.capacity(), SCRATCH_SIZE);
        let _ = sub.alloc(2048);
        assert!(!sub.is_empty());
        sub.reset();
        assert!(sub.is_empty());
        assert_eq!(sub.used(), 0);
        assert_eq!(
            sub.alloc(1024),
            ChunkPlacement::Fits(ScratchSlice { offset: 0, size: 1024 })
        );

        let batch = begin_wave();
        assert!(batch.is_empty());
        assert_eq!((batch.chunks(), batch.dispatches(), batch.barriers()), (0, 0, 0));
    }

    #[test]
    fn scratch_allocation_is_unlocked_and_failure_allows_retry() {
        let pool = Mutex::new(ScratchPool::<u64>::new());
        assert!(output_buffer_in(&pool, 512, |_| {
            assert!(output_buffer_in(&pool, 512, |_| panic!("concurrent allocation")).is_none());
            None
        }).is_none());
        assert!(output_buffer_in(&pool, 512, Some).is_some());
    }

    fn layout(
        swizzle: Swizzle,
        dimension: Dimension,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Layout {
        layout_with(swizzle, dimension, width, height, depth, 16, 1)
    }

    fn layout_with(
        swizzle: Swizzle,
        dimension: Dimension,
        width: u32,
        height: u32,
        depth: u32,
        element_bytes: u32,
        mips: u32,
    ) -> Layout {
        Layout::new(&Desc {
            dimension,
            width,
            height,
            depth,
            mips,
            element_bytes,
            block: 4,
            samples: 1,
            swizzle,
        })
        .expect("valid test layout")
    }

    #[test]
    fn supports_only_addressable_large_2d_bc_mips() {
        use Dimension::{Tex2d, Tex3d};
        assert!(supports(&layout(Swizzle::SW_64KB_S, Tex2d, 512, 512, 1), 0));
        for (swizzle, dimension, width, depth, mip) in [
            (Swizzle::SW_64KB_S_X, Tex2d, 512, 1, 0),
            (Swizzle::LINEAR, Tex2d, 512, 1, 0),
            (Swizzle::SW_64KB_S, Tex3d, 512, 8, 0),
            (Swizzle::SW_64KB_S, Tex2d, 64, 1, 0),
            (Swizzle::SW_64KB_S, Tex2d, 512, 1, 1),
        ] {
            assert!(!supports(
                &layout(swizzle, dimension, width, width, depth),
                mip
            ));
        }
    }

    #[test]
    fn prepare_falls_back_without_touching_a_device_for_ineligible_mips() {
        // LINEAR and XOR-swizzled layouts are CPU-detiled: prepare must
        // decline before it needs a pass, a scratch buffer or an upload.
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_S_X] {
            let layout = layout(swizzle, Dimension::Tex2d, 512, 512, 1);
            let source = vec![0u8; 1024];
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            assert!(prepare(&layout, 0, &source, footprint, 1024).is_none());
        }
        // A mip the layout does not have declines the same way.
        let layout = layout(Swizzle::SW_64KB_S, Dimension::Tex2d, 512, 512, 1);
        let source = vec![0u8; 1024];
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        assert!(prepare(&layout, 9, &source, footprint, 1024).is_none());
    }

    #[test]
    fn shader_addresses_match_layout_across_swizzles_and_mips() {
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for bpe in [8, 16] {
                let layout = layout_with(swizzle, Dimension::Tex2d, 2048, 1536, 1, bpe, 4);
                for mip in 0..layout.desc.mips {
                    if !supports(&layout, mip) {
                        continue;
                    }
                    let m = &layout.mips[mip as usize];
                    let p = parameters(&layout, mip, 0).expect("shader parameters");
                    let base = layout.offset(mip, 0, 0, 0).expect("base");
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let mut offset = ((y >> p[5]) * p[6] + (x >> p[4])) * p[7];
                            for bit in 0..8 {
                                if x & (1 << bit) != 0 {
                                    offset |= p[8 + bit]
                                }
                                if y & (1 << bit) != 0 {
                                    offset |= p[16 + bit]
                                }
                            }
                            assert_eq!(
                                u64::from(offset),
                                layout.offset(mip, x, y, 0).unwrap() - base,
                                "swizzle {:?} {bpe}B mip {mip} ({x},{y})",
                                swizzle
                            );
                        }
                    }
                }
            }
        }
    }

    // SAFETY: `device` is live and `desc` describes a valid committed resource.
    unsafe fn test_resource(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        desc: &D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let mut out = None;
        // SAFETY: heap and resource descriptions are valid and out holds the returned COM pointer.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                None,
                &mut out,
            )
        }
        .expect("resource");
        out.expect("created resource")
    }

    // SAFETY: `device` is live and `size > 0`.
    unsafe fn test_buffer(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        size: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        // SAFETY: caller ensures valid live device.
        unsafe { test_resource(device, heap_type, &desc, state) }
    }

    // SAFETY: `resource` stays alive for the lifetime of the returned copy location.
    unsafe fn test_copy_location(
        resource: &ID3D12Resource,
        footprint: Option<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    ) -> D3D12_TEXTURE_COPY_LOCATION {
        let (kind, location) = match footprint {
            Some(footprint) => (
                D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            ),
            None => (
                D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            ),
        };
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: the union borrows this live COM resource through command recording.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: kind,
            Anonymous: location,
        }
    }

    // SAFETY: `messages` is a live `ID3D12InfoQueue`.
    unsafe fn collect_d3d12_errors(messages: &ID3D12InfoQueue) -> Vec<String> {
        let mut errors = Vec::new();
        // SAFETY: querying stored D3D12 debug layer messages from live info queue.
        unsafe {
            for i in 0..messages.GetNumStoredMessages() {
                let mut size = 0;
                if messages.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut storage = vec![0u64; size.div_ceil(8)];
                let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if messages.GetMessage(i, Some(message), &mut size).is_ok()
                    && (*message).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0
                {
                    let text = std::slice::from_raw_parts(
                        (*message).pDescription,
                        (*message).DescriptionByteLength,
                    );
                    errors.push(String::from_utf8_lossy(text).into_owned());
                }
            }
        }
        errors
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn gpu_matches_cpu_detile_byte_for_byte() {
        use windows::core::Interface;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_BC4_UNORM,
            DXGI_FORMAT_BC5_UNORM, DXGI_FORMAT_BC6H_UF16, DXGI_FORMAT_BC7_UNORM, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

        // SAFETY: the device, queue, buffers and list live until the fence completes.
        unsafe {
            let mut debug = None;
            D3D12GetDebugInterface(&mut debug).expect("D3D12 debug layer");
            let debug: ID3D12Debug = debug.expect("D3D12 debug layer");
            debug.EnableDebugLayer();
            let mut device = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("D3D12 device");
            let device: ID3D12Device = device.expect("D3D12 device");
            let messages: ID3D12InfoQueue = device.cast().expect("debug messages");
            messages.ClearStoredMessages();
            let pass = make_pass_for(&device).expect("detile shader");
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("queue");

            for (width, height, bpe, swizzle, format) in [
                (512, 512, 8, Swizzle::SW_256B_S, DXGI_FORMAT_BC1_UNORM),
                (512, 512, 16, Swizzle::SW_256B_D, DXGI_FORMAT_BC3_UNORM),
                (512, 512, 8, Swizzle::SW_64KB_S, DXGI_FORMAT_BC4_UNORM),
                (512, 512, 16, Swizzle::SW_64KB_S, DXGI_FORMAT_BC5_UNORM),
                (1024, 1024, 8, Swizzle::SW_64KB_D, DXGI_FORMAT_BC1_UNORM),
                (1024, 1024, 16, Swizzle::SW_64KB_S, DXGI_FORMAT_BC7_UNORM),
                (384, 256, 16, Swizzle::SW_4KB_S, DXGI_FORMAT_BC6H_UF16),
                (512, 512, 8, Swizzle::SW_4KB_D, DXGI_FORMAT_BC4_UNORM),
            ] {
                let layout = layout_with(swizzle, Dimension::Tex2d, width, height, 1, bpe, 1);
                assert!(supports(&layout, 0));
                let m = &layout.mips[0];
                let row_bytes = m.width as usize * bpe as usize;
                let row_pitch = row_bytes.next_multiple_of(256);
                let output_bytes = row_pitch * m.height as usize;
                let texture_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: width as u64,
                    Height: height,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    ..Default::default()
                };
                let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                device.GetCopyableFootprints(
                    &texture_desc,
                    0,
                    1,
                    0,
                    Some(&mut footprint),
                    None,
                    None,
                    None,
                );
                assert_eq!(footprint.Footprint.RowPitch as usize, row_pitch);
                let texture = test_resource(
                    &device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    &texture_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let raw = test_buffer(
                    &device,
                    D3D12_HEAP_TYPE_UPLOAD,
                    layout.size,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let make_output = |size| {
                    Some(test_buffer(
                        &device,
                        D3D12_HEAP_TYPE_DEFAULT,
                        size,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COMMON,
                    ))
                };
                let _dummy = output_buffer(512, make_output).expect("scratch reservation");
                let (output, output_at, scratch) =
                    output_buffer(output_bytes as u64, make_output).expect("scratch output");
                assert_ne!(output_at, 0, "test a nonzero scratch offset");
                assert!(Arc::ptr_eq(&_dummy.2, &scratch));
                let readback = test_buffer(
                    &device,
                    D3D12_HEAP_TYPE_READBACK,
                    output_bytes as u64,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let mut tiled = vec![0u8; layout.size as usize];
                let mut seed = 0x9e37_79b9u32;
                for byte in &mut tiled {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    *byte = seed as u8;
                }
                let mut ptr = std::ptr::null_mut();
                raw.Map(0, None, Some(&mut ptr)).expect("map upload");
                std::ptr::copy_nonoverlapping(tiled.as_ptr(), ptr.cast::<u8>(), tiled.len());
                raw.Unmap(0, None);
                let prepared = Prepared {
                    raw,
                    raw_at: 0,
                    output,
                    output_at,
                    output_bytes: output_bytes as u64,
                    _scratch: scratch,
                    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: output_at,
                        ..footprint
                    },
                    params: parameters(&layout, 0, row_pitch as u32).expect("parameters"),
                };
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("allocator");
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .expect("list");
                let texture_location = test_copy_location(&texture, None);
                let output_location = test_copy_location(&prepared.output, Some(prepared.footprint));
                let readback_location = test_copy_location(&readback, Some(footprint));
                record_with(&pass, &list, &prepared);
                list.CopyTextureRegion(&texture_location, 0, 0, 0, &output_location, None);
                list.ResourceBarrier(&[crate::host::transition(
                    &prepared.output,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
                list.ResourceBarrier(&[crate::host::transition(
                    &texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyTextureRegion(&readback_location, 0, 0, 0, &texture_location, None);
                list.Close().expect("close");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("command list"))]);
                let fence: ID3D12Fence =
                    device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                let event = CreateEventW(None, false, false, None).expect("event");
                queue.Signal(&fence, 1).expect("signal");
                fence.SetEventOnCompletion(1, event).expect("fence event");
                WaitForSingleObject(event, INFINITE);
                let _ = CloseHandle(event);

                let mut expected = vec![0u8; row_bytes * m.height as usize];
                layout
                    .detile(&tiled, 0, 0, &mut expected, row_bytes, 0)
                    .expect("CPU detile");
                let mut ptr = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut ptr)).expect("map readback");
                let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), output_bytes);
                for y in 0..m.height as usize {
                    assert_eq!(
                        &bytes[y * row_pitch..y * row_pitch + row_bytes],
                        &expected[y * row_bytes..(y + 1) * row_bytes],
                        "{width}x{height} {bpe}B swizzle {:?}, row {y}",
                        swizzle
                    );
                }
                readback.Unmap(0, None);
                let errors = collect_d3d12_errors(&messages);
                assert!(
                    errors.is_empty(),
                    "D3D12 debug errors for {width}x{height} {bpe}B {:?}: {errors:?}",
                    swizzle
                );
                messages.ClearStoredMessages();
            }
        }
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn wave_batch_detiles_single_and_multi_chunk_waves_with_debug_layer() {
        use windows::core::Interface;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC7_UNORM, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        // SAFETY: all D3D12 devices, queues, lists, and resources stay live through fence completion.
        unsafe {
            let mut debug = None;
            D3D12GetDebugInterface(&mut debug).expect("D3D12 debug layer");
            let debug: ID3D12Debug = debug.expect("D3D12 debug layer");
            debug.EnableDebugLayer();
            let mut device = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("D3D12 device");
            let device: ID3D12Device = device.expect("D3D12 device");
            let messages: ID3D12InfoQueue = device.cast().expect("debug messages");
            messages.ClearStoredMessages();
            let pass = make_pass_for(&device).expect("detile shader");
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("queue");

            let single_specs = [
                (512u32, 512u32, 8u32, Swizzle::SW_64KB_S, DXGI_FORMAT_BC1_UNORM),
                (512, 512, 8, Swizzle::SW_4KB_D, DXGI_FORMAT_BC1_UNORM),
            ];
            let multi_specs = [
                (512u32, 512u32, 8u32, Swizzle::SW_64KB_S, DXGI_FORMAT_BC1_UNORM),
                (512, 512, 8, Swizzle::SW_4KB_D, DXGI_FORMAT_BC1_UNORM),
                (512, 512, 16, Swizzle::SW_64KB_S, DXGI_FORMAT_BC7_UNORM),
            ];

            for (specs, cap, expected_chunks, expected_barriers) in [
                (&single_specs[..], SCRATCH_SIZE, 1usize, 2usize),
                (&multi_specs[..], 300 * 1024u64, 2usize, 4usize),
            ] {
                let wave_scratch = test_buffer(
                    &device,
                    D3D12_HEAP_TYPE_DEFAULT,
                    cap,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                );
                let mut batch = WaveBatch::with_scratch_capacity(wave_scratch.clone(), cap);
                let dummy_hold = Arc::new(Scratch {
                    buffer: wave_scratch.clone(),
                    used: AtomicU64::new(0),
                });

                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("allocator");
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .expect("list");

                struct Item {
                    texture: ID3D12Resource,
                    readback: ID3D12Resource,
                    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
                    row_bytes: usize,
                    row_pitch: usize,
                    output_bytes: usize,
                    rows: usize,
                    expected: Vec<u8>,
                }
                let mut items = Vec::new();
                let mut _keep_raw = Vec::new();

                for (idx, &(width, height, bpe, swizzle, format)) in specs.iter().enumerate() {
                    let layout = layout_with(swizzle, Dimension::Tex2d, width, height, 1, bpe, 1);
                    let m = &layout.mips[0];
                    let row_bytes = m.width as usize * bpe as usize;
                    let row_pitch = row_bytes.next_multiple_of(256);
                    let output_bytes = row_pitch * m.height as usize;
                    let tex_desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(width),
                        Height: height,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                        ..Default::default()
                    };
                    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                    device.GetCopyableFootprints(
                        &tex_desc,
                        0,
                        1,
                        0,
                        Some(&mut footprint),
                        None,
                        None,
                        None,
                    );
                    let texture = test_resource(
                        &device,
                        D3D12_HEAP_TYPE_DEFAULT,
                        &tex_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    );
                    let raw = test_buffer(
                        &device,
                        D3D12_HEAP_TYPE_UPLOAD,
                        layout.size,
                        D3D12_RESOURCE_FLAG_NONE,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                    );
                    let readback = test_buffer(
                        &device,
                        D3D12_HEAP_TYPE_READBACK,
                        output_bytes as u64,
                        D3D12_RESOURCE_FLAG_NONE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    );
                    let mut tiled = vec![0u8; layout.size as usize];
                    let mut seed = 0x9e37_79b9u32 ^ (idx as u32 + 1);
                    for byte in &mut tiled {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        *byte = seed as u8;
                    }
                    let mut ptr = std::ptr::null_mut();
                    raw.Map(0, None, Some(&mut ptr)).expect("map upload");
                    std::ptr::copy_nonoverlapping(tiled.as_ptr(), ptr.cast::<u8>(), tiled.len());
                    raw.Unmap(0, None);

                    let prepared = Prepared {
                        raw: raw.clone(),
                        raw_at: 0,
                        output: wave_scratch.clone(),
                        output_at: 0,
                        output_bytes: output_bytes as u64,
                        _scratch: dummy_hold.clone(),
                        footprint,
                        params: parameters(&layout, 0, row_pitch as u32).expect("parameters"),
                    };
                    batch.push_with(&pass, &list, &prepared, &texture, 0);
                    _keep_raw.push(raw);

                    let mut expected = vec![0u8; row_bytes * m.height as usize];
                    layout
                        .detile(&tiled, 0, 0, &mut expected, row_bytes, 0)
                        .expect("CPU detile");
                    items.push(Item {
                        texture,
                        readback,
                        footprint,
                        row_bytes,
                        row_pitch,
                        output_bytes,
                        rows: m.height as usize,
                        expected,
                    });
                }

                batch.finish(&list);
                assert_eq!(batch.chunks(), expected_chunks);
                assert_eq!(batch.dispatches(), specs.len());
                assert_eq!(batch.barriers(), expected_barriers);

                for item in &items {
                    list.ResourceBarrier(&[crate::host::transition(
                        &item.texture,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let dst_loc = test_copy_location(&item.readback, Some(item.footprint));
                    let src_loc = test_copy_location(&item.texture, None);
                    list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                }
                list.Close().expect("close");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("command list"))]);
                let fence: ID3D12Fence =
                    device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                let event = CreateEventW(None, false, false, None).expect("event");
                queue.Signal(&fence, 1).expect("signal");
                fence.SetEventOnCompletion(1, event).expect("fence event");
                WaitForSingleObject(event, INFINITE);
                let _ = CloseHandle(event);

                for (idx, item) in items.iter().enumerate() {
                    let mut ptr = std::ptr::null_mut();
                    item.readback.Map(0, None, Some(&mut ptr)).expect("map readback");
                    let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), item.output_bytes);
                    for y in 0..item.rows {
                        assert_eq!(
                            &bytes[y * item.row_pitch..y * item.row_pitch + item.row_bytes],
                            &item.expected[y * item.row_bytes..(y + 1) * item.row_bytes],
                            "wave mip {idx} row {y} mismatch"
                        );
                    }
                    item.readback.Unmap(0, None);
                }

                let errors = collect_d3d12_errors(&messages);
                assert!(
                    errors.is_empty(),
                    "D3D12 debug errors for WaveBatch ({expected_chunks} chunks): {errors:?}"
                );
                messages.ClearStoredMessages();
            }
        }
    }
}
