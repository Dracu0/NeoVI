//! Host copies of the title's textures beside the statements that fill
//! them (`crate::texevents`, `crate::mips`): what the host GPU writes into
//! them by a copy or resolve ([`host_written`]), the copy that brings a
//! view the title placed in another format up to date with the texture the
//! host writes in its memory ([`alias`]), and the detiling the statements
//! use ([`detile_into`]).
//!
//! A texture the title fills gets its bytes only at a statement of the
//! title's or a copy on the card; until the first, its host copy holds
//! zeros. Nothing reads title memory at a use. Diagnostics count a use of
//! such a texture that neither has reached ([`used`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// `LARP_ALIAS_DIRECT` (default on; set `0` to disable): copy compatible
/// aliased textures directly GPU-to-GPU via `CopyResource` instead of staging
/// through an intermediate buffer (half the VRAM bandwidth, zero staging
/// allocation, zero staging barriers).
fn alias_direct_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_ALIAS_DIRECT")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
        tracing::info!(on, "alias copies: direct texture-to-texture CopyResource (LARP_ALIAS_DIRECT)");
        on
    })
}

/// Counts of direct vs staged alias copies for diagnostics.
static ALIAS_DIRECT_HITS: AtomicU64 = AtomicU64::new(0);
static ALIAS_STAGED_HITS: AtomicU64 = AtomicU64::new(0);

/// Returns a typeless format-family tag for DXGI formats that D3D12 allows
/// direct `CopyResource` between (same family => bit-compatible direct copy).
fn dxgi_typeless_family(f: DXGI_FORMAT) -> Option<u8> {
    match f {
        DXGI_FORMAT_R32G32B32A32_TYPELESS
        | DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => Some(1),
        DXGI_FORMAT_R32G32B32_TYPELESS
        | DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32B32_UINT
        | DXGI_FORMAT_R32G32B32_SINT => Some(2),
        DXGI_FORMAT_R16G16B16A16_TYPELESS
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_UINT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16B16A16_SINT => Some(3),
        DXGI_FORMAT_R32G32_TYPELESS
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT => Some(4),
        DXGI_FORMAT_R10G10B10A2_TYPELESS
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R10G10B10A2_UINT => Some(5),
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_UINT
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8B8A8_SINT => Some(6),
        DXGI_FORMAT_R16G16_TYPELESS
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_SINT => Some(7),
        DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R32_SINT => Some(8),
        DXGI_FORMAT_R8G8_TYPELESS
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8_SINT => Some(9),
        DXGI_FORMAT_R16_TYPELESS
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_D16_UNORM
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_UINT
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16_SINT => Some(10),
        DXGI_FORMAT_R8_TYPELESS
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8_SINT => Some(11),
        DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Some(12),
        DXGI_FORMAT_BC1_TYPELESS | DXGI_FORMAT_BC1_UNORM | DXGI_FORMAT_BC1_UNORM_SRGB => Some(13),
        DXGI_FORMAT_BC2_TYPELESS | DXGI_FORMAT_BC2_UNORM | DXGI_FORMAT_BC2_UNORM_SRGB => Some(14),
        DXGI_FORMAT_BC3_TYPELESS | DXGI_FORMAT_BC3_UNORM | DXGI_FORMAT_BC3_UNORM_SRGB => Some(15),
        DXGI_FORMAT_BC4_TYPELESS | DXGI_FORMAT_BC4_UNORM | DXGI_FORMAT_BC4_SNORM => Some(16),
        DXGI_FORMAT_BC5_TYPELESS | DXGI_FORMAT_BC5_UNORM | DXGI_FORMAT_BC5_SNORM => Some(17),
        DXGI_FORMAT_BC6H_TYPELESS | DXGI_FORMAT_BC6H_UF16 | DXGI_FORMAT_BC6H_SF16 => Some(18),
        DXGI_FORMAT_BC7_TYPELESS | DXGI_FORMAT_BC7_UNORM | DXGI_FORMAT_BC7_UNORM_SRGB => Some(19),
        _ => None,
    }
}

/// Whether `from` and `to` can be copied directly via `CopyResource` in D3D12.
fn direct_copy_compatible(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    a.Dimension == b.Dimension
        && a.Width == b.Width
        && a.Height == b.Height
        && a.DepthOrArraySize == b.DepthOrArraySize
        && a.MipLevels == b.MipLevels
        && a.SampleDesc.Count == b.SampleDesc.Count
        && a.SampleDesc.Quality == b.SampleDesc.Quality
        && (a.Format == b.Format
            || dxgi_typeless_family(a.Format)
                .is_some_and(|fa| dxgi_typeless_family(b.Format) == Some(fa)))
}

enum AliasPlan {
    /// Direct GPU-to-GPU `CopyResource(to, from)` (same dimensions & typeless family).
    Direct {
        written: D3D12_RESOURCE_DESC,
        read: D3D12_RESOURCE_DESC,
    },
    /// Staged copy through a device-local buffer for cross-family format casts.
    Through {
        written: D3D12_RESOURCE_DESC,
        read: D3D12_RESOURCE_DESC,
        through: Through,
    },
}

fn desc_matches(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    a.Dimension == b.Dimension
        && a.Width == b.Width
        && a.Height == b.Height
        && a.DepthOrArraySize == b.DepthOrArraySize
        && a.MipLevels == b.MipLevels
        && a.Format == b.Format
        && a.SampleDesc.Count == b.SampleDesc.Count
        && a.SampleDesc.Quality == b.SampleDesc.Quality
        && a.Layout == b.Layout
        && a.Flags == b.Flags
}

/// Copy plan for a cross-family format cast performed via a pooled transient
/// device-local scratch buffer ([`SCRATCH_POOL`]): every level of every layer
/// as each of the two formats lays it out for a copy (the same bytes: the
/// texels are as wide), the written texture's layout first.
struct Through {
    bytes: u64,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

/// Bounded shared pool of transient scratch buffers used between
/// `CopyTextureRegion` pairs inside a single command list (returned to
/// `COMMON` before the call returns and kept alive via `list.keep`).
const MAX_SCRATCH_BUFFERS: usize = 16;
const MAX_SCRATCH_BYTES: u64 = 64 << 20;
const MAX_SCRATCH_BYTES_PRESSURE: u64 = 16 << 20;
const SCRATCH_IDLE_FRAMES: u64 = 180;
const SCRATCH_IDLE_PRESSURE_FRAMES: u64 = 30;

struct ScratchEntry {
    buffer: ID3D12Resource,
    bytes: u64,
    last_used_frame: u64,
}

#[derive(Default)]
struct ScratchPool {
    entries: Vec<ScratchEntry>,
    total_bytes: u64,
}

// SAFETY: device-local buffers are free-threaded; entries are only checked out
// when `host::references == 1` (no command list holds them).
unsafe impl Send for ScratchPool {}

static SCRATCH_POOL: Mutex<ScratchPool> = Mutex::new(ScratchPool {
    entries: Vec::new(),
    total_bytes: 0,
});

fn scratch_alloc_size(bytes: u64) -> u64 {
    const MIN: u64 = 64 << 10;
    const POW2_LIMIT: u64 = 16 << 20;
    if bytes <= POW2_LIMIT {
        bytes.max(MIN).next_power_of_two()
    } else {
        bytes.next_multiple_of(1 << 20)
    }
}

fn pick_scratch_index(candidates: impl IntoIterator<Item = (u64, bool)>, need: u64, max_bytes: u64) -> Option<usize> {
    candidates
        .into_iter()
        .enumerate()
        .filter(|&(_, (bytes, idle))| idle && bytes >= need && bytes <= max_bytes)
        .min_by_key(|&(_, (bytes, _))| bytes)
        .map(|(i, _)| i)
}

fn acquire_scratch(host: &crate::host::Host, bytes: u64) -> Option<(ID3D12Resource, u64)> {
    let want = scratch_alloc_size(bytes);
    let max_bytes = want.saturating_mul(2);
    {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let idx = pick_scratch_index(
            pool.entries
                .iter()
                .map(|e| (e.bytes, crate::host::references(&e.buffer) == 1)),
            bytes,
            max_bytes,
        );
        if let Some(i) = idx {
            let entry = pool.entries.swap_remove(i);
            pool.total_bytes = pool.total_bytes.saturating_sub(entry.bytes);
            return Some((entry.buffer, entry.bytes));
        }
    }
    let buffer = host.uav_buffer(crate::hostmem::Pool::Textures, want)?;
    crate::host::name(&buffer, || format!("alias copy scratch {want:#x}"));
    Some((buffer, want))
}

fn release_scratch(buffer: ID3D12Resource, bytes: u64) {
    let now_frame = crate::frame::current();
    let max_total = if crate::cardmem::under_pressure() {
        MAX_SCRATCH_BYTES_PRESSURE
    } else {
        MAX_SCRATCH_BYTES
    };
    let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.entries.len() < MAX_SCRATCH_BUFFERS && pool.total_bytes.saturating_add(bytes) <= max_total {
        pool.total_bytes = pool.total_bytes.saturating_add(bytes);
        pool.entries.push(ScratchEntry {
            buffer,
            bytes,
            last_used_frame: now_frame,
        });
    } else {
        drop(pool);
        drop(buffer);
    }
}

/// Drops idle or over-budget scratch buffers whose `host::references == 1`
/// outside the pool lock.
pub(crate) fn trim_scratch() {
    let now_frame = crate::frame::current();
    let pressure = crate::cardmem::under_pressure();
    let idle_frames = if pressure {
        SCRATCH_IDLE_PRESSURE_FRAMES
    } else {
        SCRATCH_IDLE_FRAMES
    };
    let max_total = if pressure {
        MAX_SCRATCH_BYTES_PRESSURE
    } else {
        MAX_SCRATCH_BYTES
    };
    let mut dropped = Vec::new();
    {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < pool.entries.len() {
            let entry = &pool.entries[i];
            let idle_old = now_frame.saturating_sub(entry.last_used_frame) >= idle_frames;
            let over_budget = pool.total_bytes > max_total;
            if (idle_old || over_budget) && crate::host::references(&entry.buffer) == 1 {
                let removed = pool.entries.swap_remove(i);
                pool.total_bytes = pool.total_bytes.saturating_sub(removed.bytes);
                dropped.push(removed.buffer);
            } else {
                i += 1;
            }
        }
    }
    drop(dropped);
}

/// The copy plans of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<AliasPlan>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it).
/// False if the copy cannot be made: the view shows what `placed`'s own
/// host copy holds.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let plan = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        // SAFETY: live textures.
        let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
        let cached = map.get(&(placed as usize)).and_then(|plan| match plan.as_ref() {
            AliasPlan::Direct { written, read }
            | AliasPlan::Through { written, read, .. }
                if desc_matches(written, &of_from) && desc_matches(read, &of_to) =>
            {
                Some(plan.clone())
            }
            _ => None,
        });
        match cached {
            Some(plan) => plan,
            None => {
                if alias_direct_enabled() && direct_copy_compatible(&of_from, &of_to) {
                    #[cfg(feature = "diagnostics")]
                    crate::formatviews::alias_pair(of_from.Format.0 as u32, of_to.Format.0 as u32);
                    tracing::debug!(
                        view = ?placed,
                        texture = ?source,
                        width = of_from.Width,
                        height = of_from.Height,
                        written_as = of_from.Format.0,
                        read_as = of_to.Format.0,
                        "alias copies: using direct CopyResource (LARP_ALIAS_DIRECT)"
                    );
                    let plan = Arc::new(AliasPlan::Direct {
                        written: of_from,
                        read: of_to,
                    });
                    map.insert(placed as usize, plan.clone());
                    plan
                } else {
                    // Levels times layers (a volume's slices are one part).
                    let count = |d: &D3D12_RESOURCE_DESC| {
                        let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                            1
                        } else {
                            u32::from(d.DepthOrArraySize)
                        };
                        u32::from(d.MipLevels) * layers
                    };
                    let parts = count(&of_from);
                    if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                        return false;
                    }
                    let mut rows = [(); 2]
                        .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                    let mut bytes = [0u64; 2];
                    // SAFETY: plain queries; the out pointers are ours and
                    // hold `parts` layouts each.
                    unsafe {
                        host.device.GetCopyableFootprints(
                            &of_from,
                            0,
                            parts,
                            0,
                            Some(rows[0].as_mut_ptr()),
                            None,
                            None,
                            Some(&mut bytes[0]),
                        );
                        host.device.GetCopyableFootprints(
                            &of_to,
                            0,
                            parts,
                            0,
                            Some(rows[1].as_mut_ptr()),
                            None,
                            None,
                            Some(&mut bytes[1]),
                        );
                    }
                    let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                        let (fa, fb) = (a.Footprint, b.Footprint);
                        fa.RowPitch != u32::MAX
                            && fb.RowPitch != u32::MAX
                            && a.Offset == b.Offset
                            && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                                == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                    });
                    if bytes[0] == 0
                        || bytes[0] == u64::MAX
                        || bytes[0] != bytes[1]
                        || !alike
                    {
                        return false;
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::formatviews::alias_pair(of_from.Format.0 as u32, of_to.Format.0 as u32);
                    tracing::debug!(
                        view = ?placed,
                        texture = ?source,
                        width = of_from.Width,
                        height = of_from.Height,
                        parts,
                        bytes = bytes[0],
                        written_as = of_from.Format.0,
                        read_as = of_to.Format.0,
                        "alias copies: a view placed in the memory of a texture the host writes, in another format, is read from that texture by a pooled scratch copy on the host"
                    );
                    let [of_written, of_read] = rows;
                    let plan = Arc::new(AliasPlan::Through {
                        written: of_from,
                        read: of_to,
                        through: Through {
                            bytes: bytes[0],
                            parts: of_written.into_iter().zip(of_read).collect(),
                        },
                    });
                    map.insert(placed as usize, plan.clone());
                    plan
                }
            }
        }
    };
    let first = list.first_use(placed as usize);
    // Refresh on first use and whenever the source's write generation changes.
    // A source SRV read between a write and this alias copy must not hide it
    // (larpcity/larp#6697). The copy stands where the title reads the view:
    // the source in a layout shaders read it in, which holds a copy's read
    // (`crate::barriers`); the view's own texture is one the title does
    // not track, in the common layout, which holds the copy's write.
    let Some(to_copy) = crate::resource::host_copy(placed) else {
        return false;
    };
    let Some(from_copy) = crate::resource::host_copy(source) else {
        return false;
    };
    let written = list.uses(source, &from_copy, COPY_SOURCE);
    let (alias_dirty, write_epoch) = list.alias_write_epoch(&to_copy, &from_copy);
    if !first && !written && !alias_dirty {
        return true;
    }
    let (through, scratch) = match plan.as_ref() {
        AliasPlan::Direct { .. } => {
            crate::list::uses(list, placed, COPY_DEST);
            ALIAS_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
            crate::formatviews::add(crate::formatviews::N::Copies, 1);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("direct alias copy of {source:?} into {placed:?}"));
            list.flush_pending_barriers();
            let [to_dest, to_common] = crate::barriers::around(
                to,
                crate::barriers::WHOLE,
                crate::barriers::LAYOUT_COMMON,
                crate::barriers::ACCESS_COPY_DEST,
            );
            crate::barriers::record_textures(&list.list, &[to_dest]);
            // SAFETY: an open list and live compatible resources (`from` is in
            // GENERIC_READ / COPY_SOURCE; `to` rests in COMMON and is bracketed
            // into COPY_DEST for this copy).
            unsafe { list.list.CopyResource(to, from) };
            crate::barriers::record_textures(&list.list, &[to_common]);
            list.alias_refreshed(&to_copy, &from_copy, write_epoch);
            return true;
        }
        AliasPlan::Through { through, .. } => {
            let Some(scratch) = acquire_scratch(host, through.bytes) else {
                return false;
            };
            crate::list::uses(list, placed, COPY_DEST);
            ALIAS_STAGED_HITS.fetch_add(1, Ordering::Relaxed);
            (through, scratch)
        }
    };
    let (scratch_buf, scratch_bytes) = scratch;
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&scratch_buf) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    crate::formatviews::add(crate::formatviews::N::Copies, 1);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // The timing run's slowest programs: what this copy moves.
    #[cfg(feature = "diagnostics")]
    if crate::host::timing_run()
        && let Some(key) = crate::copystat::where_wanted("alias copy")
    {
        let side = |t: &ID3D12Resource| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!(
                "{}x{}x{} mips {} f{} {}",
                d.Width,
                d.Height,
                d.DepthOrArraySize,
                d.MipLevels,
                d.Format.0,
                crate::host::heap_kind(t)
            )
        };
        // SAFETY: a live buffer.
        let bytes = unsafe { scratch_buf.GetDesc() }.Width;
        crate::copystat::where_note(
            key,
            format!(
                "from {source:?} ({}) through a buffer of {bytes:#x} bytes ({}) into {placed:?} ({}): two texture copies \
                 of {} parts, {}",
                side(from),
                crate::host::heap_kind(&scratch_buf),
                side(to),
                through.parts.len(),
                if first { "the list's first read of the view" } else { "the source was used another way since the last copy" }
            ),
        );
    }
    list.flush_pending_barriers();
    let [to_dest, to_common] = crate::barriers::around(
        to,
        crate::barriers::WHOLE,
        crate::barriers::LAYOUT_COMMON,
        crate::barriers::ACCESS_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies, and `to`
    // rests in COMMON and is bracketed into COPY_DEST for its write.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&scratch_buf, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&scratch_buf, written, read)]);
        crate::barriers::record_textures(&list.list, &[to_dest]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        crate::barriers::record_textures(&list.list, &[to_common]);
        list.list
            .ResourceBarrier(&[crate::host::transition(&scratch_buf, read, common)]);
    }
    list.alias_refreshed(&to_copy, &from_copy, write_epoch);
    list.keep(&scratch_buf);
    release_scratch(scratch_buf, scratch_bytes);
    true
}

/// A host copy or resolve writes `resource`: its contents are on the host,
/// not in title memory, which stays as it was (a flag on the resource,
/// `crate::resource::host_wrote`).
pub(crate) fn host_written(resource: This) {
    let new = crate::resource::note_host_written(resource);
    // Diagnostics: where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so (the first 200) if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is not where the copy
/// wrote: the copied texels are on the card in the other texture, and only
/// [`alias`] brings them to this view.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::debug!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "placed textures: a view lies in the memory of a texture the host copied into: its own host copy holds none of what the copy wrote (the first 200)"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory. `resource` is a live resource.
pub(crate) fn host_wrote(resource: usize) -> bool {
    crate::resource::host_wrote(resource as This)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    // Its memory may be given to other textures now (one run: most of the
    // lines of `placed_in_host_written` were views in memory a released
    // texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Drops cached alias plan metadata and `HOST_WRITTEN_AT` entries for a
/// placed texture shell whose backing VRAM was evicted (`S3-01`). Scratch
/// buffers live in [`SCRATCH_POOL`] and are trimmed independently.
pub(crate) fn forget_through_if_idle(resource: usize) {
    forget(resource);
}

/// Diagnostics, since the last line and since the start: uses of a texture
/// the title fills whose host copy no statement fed and no list wrote
/// ([`used`]).
#[cfg(feature = "diagnostics")]
static UNFED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Diagnostics: a use of title texture `resource`, one the title fills
/// ([`title_written`]): a table's read, a copy's source, the upscaler's
/// input (not the making of a slot). A host copy the title's events feed is
/// counted by them (`crate::texevents::serves`, with its check); one no
/// statement fed and no list wrote holds zeros, and is counted here and
/// named once per description (the first 64): what it is, how it came to
/// be and whether the title's events reach it
/// (`crate::resource::describe_at`). A kind named here in the world is a
/// kind of texture with no statement.
#[cfg(feature = "diagnostics")]
pub(crate) fn used(resource: This) {
    if crate::texevents::serves(resource) || crate::resource::host_wrote(resource) {
        return;
    }
    for n in &UNFED {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let (width, height, slices, levels, format) = desc.brief();
    let shape = format!("{width}x{height}x{slices}, {levels} levels, format {format}");
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 64 || seen.contains(&shape) {
            return;
        }
        seen.push(shape.clone());
    }
    tracing::debug!(
        frame = crate::frame::current(),
        address = format_args!("{:#x}", memory as usize),
        texture = %crate::resource::describe_at(memory as u64, Some(resource)),
        "a texture used before any statement of the title's or copy on the card reached it, of a description not \
         named yet: {shape}"
    );
}

/// Diagnostics: the line of [`used`], per frame since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn unfed_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "  textures used before any statement of the title's or copy on the card reached them (a table's read, a \
         copy's source, the upscaler's input; their host copies hold zeros) per frame: {:.2}, since the start {}",
        UNFED[0].swap(0, Relaxed) as f64 / frames,
        UNFED[1].load(Relaxed),
    );
}

/// Whether a host texture's contents are the title's to state (it fills
/// them itself): a texture the host GPU does not render to or write.
#[cfg(feature = "diagnostics")]
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// One subresource to detile into upload memory: the title's level and
/// array slice, and where its rows go (the footprint's offset is from
/// `data`) with their count.
pub(crate) struct Part {
    pub(crate) mip: u32,
    pub(crate) slice: u32,
    pub(crate) footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) rows: u32,
}

/// Returns the padded byte span `RowPitch * rows * Depth` that
/// [`detile_into`] slices mutably for one subresource part.
///
/// `GetCopyableFootprints` omits trailing row padding on the last row of the
/// last subresource, whereas [`detile_into`] builds a `&mut [u8]` covering
/// every pitched row across all depth slices.
pub(crate) fn part_slice_bytes(
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
) -> Option<u64> {
    u64::from(footprint.Footprint.RowPitch)
        .checked_mul(u64::from(rows))?
        .checked_mul(u64::from(footprint.Footprint.Depth))
}

/// Returns the minimum upload byte capacity required to hold `base_bytes`
/// and every part's padded `[Offset, Offset + part_slice_bytes)` slice for
/// [`detile_into`].
pub(crate) fn detile_upload_bytes(base_bytes: u64, parts: &[Part]) -> Option<u64> {
    parts.iter().try_fold(base_bytes, |max_end, p| {
        let slice_bytes = part_slice_bytes(&p.footprint, p.rows)?;
        let end = p.footprint.Offset.checked_add(slice_bytes)?;
        Some(max_end.max(end))
    })
}

/// Detiles the subresources `parts` of a texture laid out as `layout` from
/// `tiled` (its memory from the start, at least as far as the levels named
/// reach) into upload memory at `data`. False if one could not be detiled
/// (said once).
///
/// Callers must size the allocation at `data` with [`detile_upload_bytes`] (or
/// [`part_slice_bytes`] per part) so every padded row slice stays in bounds.
pub(crate) fn detile_into(layout: &larp_formats::texture::Layout, tiled: &[u8], data: *mut u8, parts: &[Part]) -> bool {
    let _zone = larp_tracy::zone!("texture: detile");
    if parts.is_empty() {
        return true;
    }
    if data.is_null() {
        once!(desc = ?layout.desc, "texture of a title event not detiled");
        return false;
    }
    for p in parts {
        let f = p.footprint.Footprint;
        let Some((offset, len, depth_pitch)) =
            part_slice_bytes(&p.footprint, p.rows).and_then(|slice_bytes| {
                let end = p.footprint.Offset.checked_add(slice_bytes)?;
                if end > isize::MAX as u64 {
                    return None;
                }
                let offset = usize::try_from(p.footprint.Offset).ok()?;
                let len = usize::try_from(slice_bytes).ok()?;
                let depth_pitch = (f.RowPitch as usize).checked_mul(p.rows as usize)?;
                Some((offset, len, depth_pitch))
            })
        else {
            once!(
                mip = p.mip,
                slice = p.slice,
                desc = ?layout.desc,
                "texture of a title event not detiled"
            );
            return false;
        };
        let pitch = f.RowPitch as usize;
        // SAFETY: callers size upload memory with `detile_upload_bytes` /
        // `part_slice_bytes` so `[offset, offset + len)` lies within the
        // mapped allocation at `data`, and `isize::MAX` bounds were checked.
        let linear = unsafe { std::slice::from_raw_parts_mut(data.add(offset), len) };
        if let Err(e) = layout.detile(tiled, p.mip, p.slice, linear, pitch, depth_pitch) {
            once!(?e, mip = p.mip, slice = p.slice, desc = ?layout.desc, "texture of a title event not detiled");
            return false;
        }
    }
    true
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

// The two questions above and below are not put to `VirtualQuery`, which
// answers with the length of the run of pages in the same state, found by
// walking the page tables to the run's end: 8.8 ms for one question in the
// title's 1.1 GB block (round 6). Asked three or more times for each of
// 3,000 textures a frame, the walks took 208-264 ms a frame, and
// the submitting thread's write-watch askings waited behind them (one run:
// 8-22 askings a frame of 6-21 ms each, 46-172 ms).

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries).
/// (Every build: `LARP_FILLED_LEVELS`, `crate::texevents`.)
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    // By 64 KiB block, one page asked of each: the title's memory is
    // mapped in blocks of that size (the console's page), and the
    // answer is a measure of how much of a texture has arrived, not a
    // promise that every byte can be read. By page, a texture half there
    // cost a failed kernel read for each of its missing pages at each
    // asking: 1,663 textures "uploaded in part", asked every frame, took
    // 90-160 ms a frame.
    const BLOCK: usize = 64 << 10;
    const KERNEL_PAGE: usize = 4096;
    let last_byte = start.saturating_add(len - 1);
    let (first, last) = (start / BLOCK, last_byte / BLOCK);
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut there = 0u64;
    let mut block = first;
    while block <= last {
        let n = (last - block + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            let lo = ((block + i) * BLOCK).max(start);
            entry.VirtualAddress = (lo & !(KERNEL_PAGE - 1)) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            let base = (block + i) * BLOCK;
            let lo = base.max(start);
            let hi = base.saturating_add(BLOCK).min(end);
            let probe = (lo & !(KERNEL_PAGE - 1)) as *const u8;
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(probe, &mut byte) {
                there += (hi - lo) as u64;
            }
        }
        block += n;
    }
    there
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT;

    fn test_part(offset: u64, pitch: u32, rows: u32, depth: u32) -> Part {
        Part {
            mip: 0,
            slice: 0,
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    RowPitch: pitch,
                    Depth: depth,
                    ..Default::default()
                },
            },
            rows,
        }
    }

    #[test]
    fn part_slice_bytes_and_detile_upload_bytes_include_last_row_padding() {
        let one_by_one = test_part(0, 256, 1, 1);
        assert_eq!(part_slice_bytes(&one_by_one.footprint, one_by_one.rows), Some(256));
        assert_eq!(detile_upload_bytes(4, &[one_by_one]), Some(256));

        let tex_32 = test_part(0, 256, 32, 1);
        assert_eq!(part_slice_bytes(&tex_32.footprint, tex_32.rows), Some(8_192));
        assert_eq!(detile_upload_bytes(8_064, &[tex_32]), Some(8_192));

        let tex_64 = test_part(0, 256, 64, 1);
        assert_eq!(part_slice_bytes(&tex_64.footprint, tex_64.rows), Some(16_384));
        assert_eq!(detile_upload_bytes(16_384, &[tex_64]), Some(16_384));

        let multi = [test_part(0, 256, 1, 1), test_part(512, 256, 1, 1)];
        assert_eq!(detile_upload_bytes(516, &multi), Some(768));
        assert_eq!(detile_upload_bytes(1_024, &multi), Some(1_024));

        let slice_overflow = test_part(0, u32::MAX, u32::MAX, 2);
        assert_eq!(part_slice_bytes(&slice_overflow.footprint, slice_overflow.rows), None);
        assert_eq!(detile_upload_bytes(0, &[slice_overflow]), None);

        let offset_overflow = test_part(u64::MAX - 10, 256, 1, 1);
        assert_eq!(detile_upload_bytes(0, &[offset_overflow]), None);
    }

    #[test]
    fn detile_into_writes_within_detile_upload_bytes_for_short_last_row() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};

        for (width, height, footprints_bytes, expected_upload) in [
            (1u32, 1u32, 4u64, 256u64),
            (32u32, 32u32, 8_064u64, 8_192u64),
        ] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width,
                height,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::LINEAR,
            })
            .expect("valid linear layout");
            let tiled = vec![0xABu8; layout.size as usize];
            let part = test_part(0, 256, height, 1);
            let upload_bytes =
                detile_upload_bytes(footprints_bytes, std::slice::from_ref(&part)).expect("upload bytes");
            assert_eq!(upload_bytes, expected_upload);
            let mut dst = vec![0u8; upload_bytes as usize];
            assert!(detile_into(&layout, &tiled, dst.as_mut_ptr(), &[part]));
            let row_bytes = width as usize * 4;
            for row in 0..height as usize {
                let start = row * 256;
                assert!(dst[start..start + row_bytes].iter().all(|&b| b == 0xAB));
            }
        }
    }

    #[test]
    fn scratch_pool_sizing_and_selection() {
        assert_eq!(scratch_alloc_size(1), 64 << 10);
        assert_eq!(scratch_alloc_size(70 << 10), 128 << 10);
        assert_eq!(scratch_alloc_size(16 << 20), 16 << 20);
        assert_eq!(scratch_alloc_size((16 << 20) + 1), 17 << 20);

        let entries = [
            (256 << 10, true),
            (128 << 10, false),
            (192 << 10, true),
            (4 << 20, true),
        ];
        // Skips in-flight 128 KiB and picks smallest idle fit <= 2x want.
        assert_eq!(pick_scratch_index(entries, 100 << 10, 256 << 10), Some(2));
        // Ignores oversized 4 MiB entry when caller only needs 100 KiB.
        assert_eq!(pick_scratch_index([(4 << 20, true)], 100 << 10, 256 << 10), None);
        assert_eq!(pick_scratch_index(entries, 300 << 10, 1 << 20), None);
        assert_eq!(pick_scratch_index(entries, 3 << 20, 8 << 20), Some(3));
    }
}
