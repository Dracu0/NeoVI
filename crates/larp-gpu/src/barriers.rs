//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call becomes a batch (adjacent independent batches may share
//! a host `Barrier` call): its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//!   A pure shader UAV wait can instead name both legacy twin resources.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_GLOBAL,
    D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_SPLIT: u32 = 0x8000_0000;
pub(crate) const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_RESOLVE: u32 = 0x400;
const SYNC_CLEAR_UAV: u32 = 0x8000;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_SHADER_RESOURCE: u32 = 21;
const LAYOUT_COMPUTE_GENERIC_READ: u32 = 25;
const LAYOUT_COMPUTE_UNORDERED_ACCESS: u32 = 26;
const LAYOUT_COMPUTE_SHADER_RESOURCE: u32 = 27;
#[cfg(test)]
const LAYOUT_COMPUTE_COPY_SOURCE: u32 = 28;
const LAYOUT_COMPUTE_COPY_DEST: u32 = 29;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<BufferRecord>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A buffer barrier on a host buffer (`D3D12_BUFFER_BARRIER`'s layout):
/// sync and access before and after, the buffer (borrowed: whoever records
/// the barrier holds it), offset 0, and size `u64::MAX` (whole resource, as
/// D3D12 Enhanced Barriers requires for buffer barriers).
#[repr(C)]
#[derive(Clone, Copy)]
struct Buffer {
    sync: [u32; 2],
    access: [u32; 2],
    resource: *mut core::ffi::c_void,
    offset: u64,
    size: u64,
}

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, including
/// queue-specific variants): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(
        layout,
        2 | 3 | 4 | 8 | 10 | 20 | 23 | LAYOUT_COMPUTE_UNORDERED_ACCESS | LAYOUT_COMPUTE_COPY_DEST
    )
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn is_uav_layout(layout: u32) -> bool {
    matches!(layout, LAYOUT_UNORDERED_ACCESS | 20 | LAYOUT_COMPUTE_UNORDERED_ACCESS)
}

fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| {
        if sync & (SYNC_ALL | SYNC_SPLIT) != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY }
    };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        l if is_uav_layout(l) && depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE
        | LAYOUT_GENERIC_READ
        | LAYOUT_DIRECT_GENERIC_READ
        | LAYOUT_DIRECT_SHADER_RESOURCE
        | LAYOUT_COMPUTE_GENERIC_READ
        | LAYOUT_COMPUTE_SHADER_RESOURCE => {
            // Queue-specific SHADER_RESOURCE (21, 27) only permits SHADER_RESOURCE
            // in D3D12 Enhanced Barriers, so promote to the matching queue-specific
            // GENERIC_READ layout (19, 25) where COPY_SOURCE is legal for alias and
            // upscaler copies, matching LAYOUT_SHADER_RESOURCE -> LAYOUT_GENERIC_READ.
            let layout = match layout {
                LAYOUT_SHADER_RESOURCE => LAYOUT_GENERIC_READ,
                LAYOUT_DIRECT_SHADER_RESOURCE => LAYOUT_DIRECT_GENERIC_READ,
                LAYOUT_COMPUTE_SHADER_RESOURCE => LAYOUT_COMPUTE_GENERIC_READ,
                other => other,
            };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // A title's scope the enhanced barriers do not take (#2389): NONE goes
    // with NO_ACCESS only and ALL stands alone. Widened to ALL, which waits
    // for more, never for less.
    let sync = if sync & SYNC_ALL != 0 || (sync == SYNC_NONE && access != ACCESS_NO_ACCESS) { SYNC_ALL } else { sync };
    (layout, access, sync)
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Shader and copy accesses allowed by a texture layout on its owning queue.
/// Only queue-specific COMMON layouts permit UAVs on ordinary textures.
fn texture_access_mask(layout: u32) -> u32 {
    const COMMON: u32 = ACCESS_SHADER_RESOURCE | ACCESS_COPY_DEST | ACCESS_COPY_SOURCE;
    match layout {
        LAYOUT_COMMON => COMMON,
        18 | 24 => COMMON | ACCESS_UNORDERED_ACCESS,
        LAYOUT_GENERIC_READ | 19 | 25 => ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
        LAYOUT_UNORDERED_ACCESS | 20 | 26 => ACCESS_UNORDERED_ACCESS,
        LAYOUT_SHADER_RESOURCE | 21 | 27 => ACCESS_SHADER_RESOURCE,
        LAYOUT_COPY_SOURCE | 22 | 28 => ACCESS_COPY_SOURCE,
        LAYOUT_COPY_DEST | 23 | 29 => ACCESS_COPY_DEST,
        _ => 0,
    }
}

/// Whether a shader or copy access requires no layout change.
pub(crate) fn holds(layout: u32, access: u32) -> bool {
    access != ACCESS_COMMON && texture_access_mask(layout) & access == access
}

/// Whether `D3D12_BARRIER_SUBRESOURCE_RANGE` `sub` covers flattened
/// `subresource` on a texture of `shape = [mips, slices, planes]`.
pub(crate) fn subresource_in_range(shape: [u32; 3], sub: [u32; 6], subresource: u32) -> bool {
    let [mips, slices, planes] = shape;
    let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
        return false;
    };
    if subresource >= total {
        return false;
    }
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == subresource;
    }
    let mip = subresource % mips;
    let slice = (subresource / mips) % slices;
    let plane = subresource / (mips * slices);
    mip >= sub[0]
        && mip < sub[0].saturating_add(sub[1])
        && slice >= sub[2]
        && slice < sub[2].saturating_add(sub[3])
        && plane >= sub[4]
        && plane < sub[4].saturating_add(sub[5])
}

/// Resolves the current host layout of flattened `subresource` starting from
/// `initial` and applying barrier `(sub, layout)` entries in recording order.
pub(crate) fn resolve_subresource_layout(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if subresource >= total {
        return None;
    }
    let mut layout = initial;
    for (sub, stated) in entries {
        if subresource_in_range(shape, sub, subresource) {
            layout = stated;
        }
    }
    Some(layout)
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    append_bracket(texture, access, &mut there, &mut back);
    (there, back)
}

/// Legacy D3D12 resource state of a subresource with resting layout `layout`
/// inside a [`bracket`] for `access` (`ACCESS_COPY_SOURCE` or
/// `ACCESS_SHADER_RESOURCE`). Because `bracket` omits transitions when `layout`
/// already holds `access` (e.g. `LAYOUT_COMMON` or `LAYOUT_GENERIC_READ`),
/// external SDKs (Streamline, XeSS-FG) must receive the actual resting legacy
/// state rather than a hardcoded `COPY_SOURCE`.
pub(crate) fn legacy_state_after_bracket(
    layout: u32,
    access: u32,
) -> windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES {
    use windows::Win32::Graphics::Direct3D12::*;
    if holds(layout, access) {
        match layout {
            LAYOUT_COMMON | 18 | 24 => D3D12_RESOURCE_STATE_COMMON,
            LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ | LAYOUT_COMPUTE_GENERIC_READ => {
                D3D12_RESOURCE_STATE_GENERIC_READ
            }
            LAYOUT_COPY_SOURCE | 22 | 28 => D3D12_RESOURCE_STATE_COPY_SOURCE,
            LAYOUT_COPY_DEST | 23 | 29 => D3D12_RESOURCE_STATE_COPY_DEST,
            LAYOUT_COMPUTE_SHADER_RESOURCE => D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE => {
                D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE
            }
            _ => match access {
                ACCESS_SHADER_RESOURCE => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                ACCESS_COPY_DEST => D3D12_RESOURCE_STATE_COPY_DEST,
                _ => D3D12_RESOURCE_STATE_COPY_SOURCE,
            },
        }
    } else {
        match access {
            ACCESS_SHADER_RESOURCE => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
            ACCESS_COPY_DEST => D3D12_RESOURCE_STATE_COPY_DEST,
            _ => D3D12_RESOURCE_STATE_COPY_SOURCE,
        }
    }
}

/// Returns the uniform legacy D3D12 resource state of `texture` inside a
/// [`bracket`] for `access`, or `None` if subresources end up in differing
/// legacy states (so callers can fall back to an explicit copy when needed).
pub(crate) fn bracketed_legacy_state(
    texture: &crate::resource::HostTexture,
    access: u32,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES> {
    let mut state = None;
    for (_, layout) in texture.layouts() {
        let s = legacy_state_after_bracket(layout, access);
        match state {
            None => state = Some(s),
            Some(prev) if prev == s => {}
            Some(_) => return None,
        }
    }
    state
}

/// Adapted from @frizzynero's Whiskey v0.1.2. Runtime recording only.
/// Enabled by default (set `LARP_SCOPED_BARRIERS=0` to disable). The pipeline
/// manifest treats this as runtime-only.
pub(crate) fn scoped_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let var = std::env::var_os("LARP_SCOPED_BARRIERS")
            .or_else(|| std::env::var_os("VODKA_SCOPED_BARRIERS"));
        scoped_barriers_asked(var.as_deref())
    })
}

fn scoped_barriers_asked(asked: Option<&std::ffi::OsStr>) -> bool {
    match asked.and_then(|v| v.to_str()).map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") | None | Some("") => true,
        Some(_) => true,
    }
}

/// Append only the required layout transitions. In particular, layouts()
/// includes untouched subresources. A synthetic COMMON -> COMMON wait
/// would impose SyncAfter ALL on the title's next barrier for each of them.
pub(crate) fn append_bracket(
    texture: &crate::resource::HostTexture,
    access: u32,
    there: &mut Vec<Texture>,
    back: &mut Vec<Texture>,
) {
    #[cfg(feature = "diagnostics")]
    let start = there.len();
    for (sub, layout) in texture.layout_snapshot() {
        if let Some([to, from]) = bracket_range(texture.texture.as_raw(), sub, layout, access) {
            there.push(to);
            back.push(from);
        }
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, (there.len() - start) as u64);
}

fn bracket_range(resource: *mut core::ffi::c_void, sub: [u32; 6], layout: u32, access: u32) -> Option<[Texture; 2]> {
    (!holds(layout, access)).then(|| around_resource(resource, sub, layout, access))
}

/// Coalesced uploads use a global copy wait. Actual scoped layout returns
/// need their own ExecuteCommandLists boundary because the next title
/// SyncBefore is unknown, even if it appears on a different command list.
pub(crate) fn can_prepend_upload(back: &[Texture], scoped: bool) -> bool {
    !scoped || back.is_empty()
}

fn resting_scope(layout: u32, scoped: bool) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        _ if !scoped => (SYNC_ALL, ACCESS_COMMON),
        LAYOUT_RENDER_TARGET => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS | 20 | 26 => (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_SHADER_RESOURCE | 21 | 27 => (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
        LAYOUT_COPY_SOURCE | 22 | 28 => (SYNC_COPY, ACCESS_COPY_SOURCE),
        LAYOUT_COPY_DEST | 23 | 29 => (SYNC_COPY, ACCESS_COPY_DEST),
        LAYOUT_RESOLVE_SOURCE => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_RESOLVE_DEST => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    around_resource(texture.as_raw(), sub, layout, access)
}

fn around_resource(resource: *mut core::ffi::c_void, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let (sync, held) = resting_scope(layout, scoped_barriers());
    // A layout doesn't tell us the preceding barrier's SyncAfter. The
    // incoming sync must cover it even if the only legal access is narrow.
    let before = if layout == LAYOUT_UNDEFINED { SYNC_NONE } else { SYNC_ALL };
    [
        Texture { sync: [before, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// Transitions all subresources of a `LAYOUT_SHADER_RESOURCE` texture into
/// `LAYOUT_UNORDERED_ACCESS` for compute writes and back to `LAYOUT_SHADER_RESOURCE`.
pub(crate) fn srv_to_uav_around(texture: &ID3D12Resource) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    let sub = [u32::MAX, 0, 0, 0, 0, 0];
    [
        Texture {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            resource,
            sub,
            flags: 0,
        },
        Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            resource,
            sub,
            flags: 0,
        },
    ]
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// Records texture barriers onto a command list already known to be
/// `ID3D12GraphicsCommandList7`, skipping the COM `QueryInterface`.
pub(crate) fn record_known(list: &ID3D12GraphicsCommandList7, barriers: &[Texture]) {
    if !barriers.is_empty() {
        record(list, &[], barriers);
    }
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => {
            // Helper lists have no HostList or saved title batch.
            let compute = crate::queues::async_compute()
                && unsafe { list7.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
            if compute {
                let textures: Vec<_> = barriers.iter().map(sanitize_compute_texture).collect();
                record(&list7, &[], &textures);
            } else {
                record(&list7, &[], barriers);
            }
        }
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// Records a single full global barrier (`FULL`) on a title `HostList`.
pub(crate) fn record_global_full(list: &HostList) {
    record(&list.list7, &[FULL], &[]);
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        let all = LAYOUTS.iter().fold(0, |all, l| all | l);
        // To any access: from what the common layout holds (and a buffer's bits), not from
        // another layout's: the debug layer refuses the others (id 1331; larpcity/larp#2911).
        if after == ACCESS_COMMON {
            return before & all & !LAYOUTS[0] == 0;
        }
        let textures = (before | after) & all;
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    says: Vec<(usize, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Pure UAV dependencies on the legacy colour and optional plane twin.
    twin_waits: Vec<std::sync::Arc<crate::resource::Twin>>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// Indices into `textures` for pooled alias-pool textures discarded out
    /// of UNDEFINED that must be cleared as render targets (`Taken::Cleared`)
    /// or zero-copied (`Taken::Copied`) before shaders read them (#6271).
    zeroed: Vec<usize>,
    copied: Vec<usize>,
    /// True when recording onto a direct command list (RTV clears allowed).
    direct: bool,
    /// Diagnostics: resource and index in `textures` for whole-texture
    /// barriers, in recording order, and resources named by a range.
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
    /// Diagnostic entries waiting to be counted after host lookups finish.
    #[cfg(feature = "diagnostics")]
    entries: Vec<(Global, Option<usize>)>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.twin_waits.clear();
    read.refused = 0;
    read.zeroed.clear();
    read.copied.clear();
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
        read.entries.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        read.entries.push((g, Some(r.resource)));
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        read.entries.push((Global { sync: r.sync, access: r.access }, None));
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::entries(&read.entries);
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

/// `D3D12_BARRIER_FLAG_DISCARD`: prior texture contents are discarded across
/// the layout transition.
const BARRIER_FLAG_DISCARD: u32 = 1;

impl Texture {
    fn discards_contents(&self) -> bool {
        self.flags & BARRIER_FLAG_DISCARD != 0 || self.layout.contains(&LAYOUT_UNDEFINED)
    }

    fn ordering_boundary(&self) -> bool {
        self.flags != 0 || self.layout.contains(&LAYOUT_UNDEFINED)
            || self.access.contains(&ACCESS_NO_ACCESS) || self.sync.iter().any(|s| s & SYNC_SPLIT != 0)
    }
}

/// Queue-specific UAV / COMMON enhanced-barrier layout values that may touch a
/// depth texture's colour twin alongside generic `UNORDERED_ACCESS` / `COMMON`.
fn layout_touches_twin(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMMON | LAYOUT_UNORDERED_ACCESS | 18 | 20 | 24 | 26
    )
}

/// A legacy resource UAV wait cannot replace a layout change, a split,
/// or the wider ordering implied by COMMON or non-shading stages.
fn pure_twin_wait(r: &TextureRecord) -> bool {
    const SHADING: u32 = SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING;
    r.flags == 0
        && r.layout == [LAYOUT_UNORDERED_ACCESS; 2]
        && r.access == [ACCESS_UNORDERED_ACCESS; 2]
        && r.sync.iter().all(|&s| s != SYNC_NONE && s & !SHADING == 0)
}

/// Pure decision helper for a depth-twin texture barrier: returns
/// `(emit_global, twin_copy)` where `twin_copy` is `Some(true)` for `twin_in`
/// (`depth -> twin`), `Some(false)` for `twin_out` (`twin -> depth`), or `None`.
fn twin_barrier_actions(from: u32, to: u32, flags: u32) -> (bool, Option<bool>) {
    let emit_global = layout_touches_twin(from) || layout_touches_twin(to);
    let discarded = (flags & BARRIER_FLAG_DISCARD) != 0;
    let copy = if is_uav_layout(to)
        && !discarded
        && !is_uav_layout(from)
        && from != LAYOUT_UNDEFINED
    {
        Some(true)
    } else if is_uav_layout(from)
        && !discarded
        && !is_uav_layout(to)
        && to != LAYOUT_UNDEFINED
    {
        Some(false)
    } else {
        None
    };
    (emit_global, copy)
}

/// Whether an entry is one half of a split barrier (`SYNC_SPLIT` in either
/// sync slot). Split halves must keep identical access pairs and stay
/// paired (Microsoft's D3D12 Enhanced Barriers spec, "Split Barriers"), so
/// they are never merged, never used to cover another entry, and never
/// dropped by subsumption.
fn has_split(g: Global) -> bool {
    g.sync.iter().any(|&s| s & SYNC_SPLIT != 0)
}

/// Expands the aggregate sync scopes to the scopes they supersede
/// (Microsoft's D3D12 Enhanced Barriers spec, "Aggregate Synchronization
/// Scopes"): `DRAW` supersedes `INDEX_INPUT`, `VERTEX_SHADING`,
/// `PIXEL_SHADING`, `DEPTH_STENCIL` and `RENDER_TARGET`;
/// `ALL_SHADING` supersedes `VERTEX_SHADING`, `PIXEL_SHADING` and
/// `COMPUTE_SHADING`. Every other bit (including `SPLIT`) is kept as-is,
/// so an aggregate made only of its constituents does not claim the
/// aggregate bit itself: coverage stays conservative.
///
/// Adapted from OceanDrive `58d4718b8b` (the same-sync merge and
/// subsumption pass in `victory-gpu`'s `barriers.rs`).
fn expand_sync(s: u32) -> u32 {
    let mut bits = s;
    if s & SYNC_DRAW != 0 {
        bits |= SYNC_INDEX_INPUT | SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET;
    }
    if s & SYNC_ALL_SHADING != 0 {
        bits |= SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING;
    }
    bits
}

/// Whether sync scope `a` covers every stage of sync scope `b`, with
/// aggregate scopes expanded on both sides ([`expand_sync`]). `ALL`
/// covers everything.
fn sync_covers(a: u32, b: u32) -> bool {
    a & SYNC_ALL != 0 || expand_sync(a) & expand_sync(b) == expand_sync(b)
}

/// Whether access mask `a` covers access mask `b` on one side of a
/// barrier. `ACCESS_COMMON` is a wildcard: as `AccessBefore` it implies
/// the set of all write accesses, and as `AccessAfter` the data must be
/// available for any layout-compatible access (Microsoft's spec), so it
/// covers any specific access -- but never `NO_ACCESS`, which means no
/// access at all and is covered only by itself. Only `COMMON` covers
/// `COMMON`, whose zero value would pass every bitwise subset test.
fn access_covers(a: u32, b: u32) -> bool {
    a == b
        || (a == ACCESS_COMMON && b != ACCESS_NO_ACCESS)
        || (a != ACCESS_NO_ACCESS && b != ACCESS_NO_ACCESS && b != ACCESS_COMMON && a & b == b)
}

/// The union of two access masks for a merged barrier, or `None` when
/// either is `NO_ACCESS`: a `NO_ACCESS` side flushes and invalidates
/// nothing, so unioning it with a real access would invent work the
/// entry never asked for. `COMMON` absorbs any specific access.
fn merge_access(a: u32, b: u32) -> Option<u32> {
    if a == ACCESS_NO_ACCESS || b == ACCESS_NO_ACCESS {
        return None;
    }
    Some(if a == ACCESS_COMMON || b == ACCESS_COMMON { ACCESS_COMMON } else { a | b })
}

/// The `LARP_BARRIER_MERGE=0` kill-switch setting for a raw env value:
/// only `0` (after trimming) disables the merge, anything else --
/// including an unset variable -- leaves it on, so an A/B run differs
/// only by that one variable.
fn barrier_merge_setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0"))
}

/// Whether the same-sync merge and subsumption in [`dedup_globals`] run
/// (default on; `LARP_BARRIER_MERGE=0` turns them off for A/B runs,
/// leaving only the exact-duplicate removal and `FULL` collapse).
fn barrier_merge_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| barrier_merge_setting(std::env::var("LARP_BARRIER_MERGE").ok().as_deref()))
}

/// Deduplicates, same-sync merges, and subsumption-prunes `Global` barriers
/// in place within a single call (see [`dedup_globals_with`]), collapses the
/// slice to `[FULL]` when `FULL` is already present.
fn dedup_globals(kept: &mut Vec<Global>) {
    dedup_globals_with(kept, barrier_merge_enabled());
}

/// [`dedup_globals`] with the merge and subsumption pass switched by
/// `merge_enabled` (the `LARP_BARRIER_MERGE` kill-switch). When it is
/// on, entries with identical sync masks first merge by unioning both
/// access slots -- only where neither side is `NO_ACCESS` and the
/// combined pair is still one D3D12 takes in a global barrier
/// ([`Global::global_takes`]) -- and an entry then drops when another
/// entry in the same call covers it on both sync and both access slots
/// ([`sync_covers`], [`access_covers`]). Split entries take no part in
/// either step. When it is off, only the exact-duplicate removal and
/// `FULL` collapse below run.
fn dedup_globals_with(kept: &mut Vec<Global>, merge_enabled: bool) {
    if merge_enabled && kept.len() > 1 {
        if kept.contains(&FULL) {
            // `FULL` covers every non-split entry; split halves keep
            // their pairing beside it.
            kept.retain(|&g| has_split(g));
            kept.insert(0, FULL);
            return;
        }
        // 1. Merge entries with identical sync masks when neither uses
        //    `NO_ACCESS` and the combined access pair still satisfies
        //    `Global::global_takes()`.
        let mut merged = smallvec::SmallVec::<[Global; 8]>::with_capacity(kept.len());
        for &g in kept.iter() {
            if has_split(g) {
                merged.push(g);
                continue;
            }
            let mut combined = false;
            for prev in &mut merged {
                if has_split(*prev) {
                    continue;
                }
                if prev.sync == g.sync
                    && let (Some(a0), Some(a1)) =
                        (merge_access(prev.access[0], g.access[0]), merge_access(prev.access[1], g.access[1]))
                {
                    let candidate = Global { sync: prev.sync, access: [a0, a1] };
                    if candidate.global_takes() {
                        *prev = candidate;
                        combined = true;
                        break;
                    }
                }
            }
            if !combined {
                merged.push(g);
            }
        }
        // 2. Drop entries covered on both sync and both access slots by
        //    another entry in the same call (mutually equivalent entries keep
        //    the earliest). Split entries are neither dropped nor coverers.
        let covers = |a: Global, b: Global| {
            sync_covers(a.sync[0], b.sync[0])
                && sync_covers(a.sync[1], b.sync[1])
                && access_covers(a.access[0], b.access[0])
                && access_covers(a.access[1], b.access[1])
        };
        kept.clear();
        for (i, &g) in merged.iter().enumerate() {
            let covered = !has_split(g)
                && merged.iter().enumerate().any(|(j, &other)| {
                    i != j
                        && !has_split(other)
                        && covers(other, g)
                        && !(i < j && covers(g, other))
                });
            if !covered {
                kept.push(g);
            }
        }
        return;
    }
    if kept.len() <= 1 {
        return;
    }
    if kept.contains(&FULL) {
        let splits: Vec<Global> = kept.iter().copied().filter(|&g| has_split(g)).collect();
        kept.clear();
        kept.push(FULL);
        kept.extend(splits);
        return;
    }
    let mut write = 0;
    for read in 0..kept.len() {
        let g = kept[read];
        if !kept[..write].contains(&g) {
            kept[write] = g;
            write += 1;
        }
    }
    kept.truncate(write);
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        let touches_twin = is_uav_layout(r.layout[0]) || is_uav_layout(r.layout[1]);
        let Some((copy, twin)) = (!resource.is_null())
            .then(|| crate::resource::host_side_if_uav(resource, touches_twin))
            .flatten()
        else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let pooled = copy.pooled();
        let resource = copy.texture.as_raw();
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy);
                self.copies.len() - 1
            }
        };
        if let Some(twin) = twin {
            let [from, to] = r.layout;
            let (emit_global, copy) = twin_barrier_actions(from, to, r.flags);
            if emit_global && scoped_barriers() && pure_twin_wait(r) {
                self.twin_waits.push(twin.clone());
            } else if emit_global {
                // The shaders' unordered access is the twin's, a texture the
                // entry does not name: its sync and access also as a global
                // barrier when entering, leaving, or staying in a twin layout.
                self.take(Global { sync: r.sync, access: r.access });
            }
            if let Some(into_twin) = copy {
                self.twins.push((into_twin, at, twin, r.sub));
            }
        }
        self.push_texture(at, resource, r, depth_unordered, pooled);
    }

    fn push_texture(&mut self, at: usize, resource: *mut core::ffi::c_void, r: &TextureRecord, depth_unordered: bool, pooled: bool) {
        let [mut before, mut after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        // D3D12 Debug Layer error 1417: widen SYNC_NONE with ACCESS_NO_ACCESS to
        // SYNC_ALL on multi-list ExecuteCommandLists scopes, while keeping
        // SyncBefore = SYNC_NONE on LAYOUT_UNDEFINED or depth_unordered (error 1334).
        if crate::host::debug_layer_active() {
            if before.2 == SYNC_NONE && before.1 == ACCESS_NO_ACCESS && !depth_unordered && before.0 != LAYOUT_UNDEFINED {
                before.2 = SYNC_ALL;
            }
            if after.2 == SYNC_NONE && after.1 == ACCESS_NO_ACCESS && after.0 != LAYOUT_UNDEFINED {
                after.2 = SYNC_ALL;
            }
        }
        #[cfg(feature = "diagnostics")]
        if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
            self.ranged_named.push(r.resource);
        } else {
            self.told.push((r.resource, self.textures.len()));
        }
        let mut zeros = false;
        if self.direct && pooled && r.layout[0] == LAYOUT_UNDEFINED && r.layout[1] != LAYOUT_UNDEFINED {
            // SAFETY: borrowed from `self.copies`, live for this call.
            if let Some(tex) = unsafe { ID3D12Resource::from_raw_borrowed(&resource) } {
                let desc = unsafe { tex.GetDesc() };
                if let Some(kind) = taken(r.layout, r.flags, desc.Flags, desc.Format.0 as u32, desc.SampleDesc.Count) {
                    note_taken(kind);
                    match kind {
                        Taken::Cleared => {
                            self.zeroed.push(self.textures.len());
                            zeros = true;
                        }
                        Taken::Copied => {
                            self.copied.push(self.textures.len());
                            zeros = true;
                        }
                        _ => {}
                    }
                }
            }
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource,
            sub: r.sub,
            flags: r.flags,
        });
        // Preserve the title's write intent even when a depth twin or a
        // graphics-only layout is represented by COMMON on the host, or when
        // discard-zeroing writes the texture before shaders read it (#6271).
        self.says.push((at, zeros || written_layout(r.layout[1])));
    }

    /// Finalize the reusable buffers before publishing any layout. The list,
    /// folded preludes and immediate recording all consume these same tuples.
    fn prepare_for_list(&mut self, compute: bool) {
        self.widen();
        self.host_access();
        dedup_globals(&mut self.kept);
        if compute {
            for global in &mut self.kept {
                *global = sanitize_compute_global(global);
            }
            for texture in &mut self.textures {
                *texture = sanitize_compute_texture(texture);
            }
        }
    }

    fn statements(&self) -> impl Iterator<Item = (usize, &Texture, bool)> {
        self.textures.iter().zip(&self.says).map(|(texture, &(at, written))| (at, texture, written))
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    CopyAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    fn global(self) -> Global {
        match self {
            Wait::CopyBefore => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter => Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::CopyBefore => "before a copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::CopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Records the wait after an indirect-argument clamp on `list`'s scratch
/// buffer `dst`, scoped strictly to `dst` instead of a global pipeline barrier
/// so unrelated GPU work is not stalled. Leaves the indirect epoch untouched.
pub(crate) fn clamp_after(list: &HostList, dst: &ID3D12Resource) {
    #[cfg(feature = "diagnostics")]
    {
        let global = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        list.note_op(|| format!("wait (ours, after a clamp): buffer {}", global.text()));
        recorded(list, stats::SITE_CLAMP_AFTER);
        crate::passes::by(stats::SITE_CLAMP_AFTER);
    }
    list.note_gpu_barrier_work();
    let barrier = Buffer {
        sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        resource: dst.as_raw(),
        offset: 0,
        size: u64::MAX,
    };
    record_buffers(list, &[barrier]);
}

fn record_buffers(list: &HostList, barriers: &[Buffer]) {
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr().cast() },
    };
    // SAFETY: Buffer matches D3D12_BUFFER_BARRIER. Callers hold the
    // resources and the slice through this call on an open list.
    unsafe { list.list7.Barrier(&[group]) };
}

fn card_copy_barriers_before(
    compute: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
    dst_was_readable: bool,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    // Graphics root/table descriptors use DATA_STATIC_WHILE_SET_AT_EXECUTE, which
    // requires SYNC_DRAW on direct lists in addition to shader/compute stages.
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    // Scope source waits strictly to GPU buffer writers (UAV shaders, ClearUAV,
    // prior copies) — never SYNC_ALL / ACCESS_COMMON, which drains graphics
    // RTV/DSV/OM/RT stages and flushes all caches on every snapshot copy.
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [0, 0],
        access: [0, 0],
        resource: std::ptr::null_mut(),
        offset: 0,
        size: u64::MAX,
    }; 2];
    let mut count = 0;
    if dst_was_readable {
        barriers[count] = Buffer {
            sync: [dst_read_sync, SYNC_COPY],
            access: [ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST],
            resource: dst,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [writer_sync, SYNC_COPY],
            access: [writer_access, ACCESS_COPY_SOURCE],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

fn card_copy_barriers_after(
    compute: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    // CopyBufferRegion only reads `src`; only subsequent GPU buffer writes need
    // WAR ordering after `SYNC_COPY`, never a full-GPU SYNC_ALL / ACCESS_COMMON stall.
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [SYNC_COPY, dst_read_sync],
        access: [ACCESS_COPY_DEST, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE],
        resource: dst,
        offset: 0,
        size: u64::MAX,
    }; 2];
    let mut count = 1;
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [SYNC_COPY, writer_sync],
            access: [ACCESS_COPY_SOURCE, writer_access],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

/// Scoped enhanced buffer barriers before copying a GPU shadow into the list's
/// private `card_constants` slab (`HostList::card_constants_at` /
/// `HostList::card_srv_padded`).
pub(crate) fn card_copy_before(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
    dst_was_readable: bool,
) {
    let (barriers, count) = card_copy_barriers_before(
        list.compute,
        src.map(Interface::as_raw),
        dst.as_raw(),
        dst_was_readable,
    );
    if count > 0 {
        record_buffers(list, &barriers[..count]);
    }
}

/// Scoped enhanced buffer barriers after copying into the list's private
/// `card_constants` slab: makes the slab readable as a CBV/SRV and releases
/// the shadow source from `SYNC_COPY` before subsequent GPU buffer writes.
#[allow(dead_code)]
pub(crate) fn card_copy_after(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
) {
    let (barriers, count) = card_copy_barriers_after(
        list.compute,
        src.map(Interface::as_raw),
        dst.as_raw(),
    );
    record_buffers(list, &barriers[..count]);
}

fn card_copy_after_batch_barriers(
    compute: bool,
    srcs: &[*mut core::ffi::c_void],
    dst: *mut core::ffi::c_void,
) -> Vec<Buffer> {
    let shader_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut out = Vec::with_capacity(1 + srcs.len());
    out.push(Buffer {
        sync: [SYNC_COPY, dst_read_sync],
        access: [ACCESS_COPY_DEST, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE],
        resource: dst,
        offset: 0,
        size: u64::MAX,
    });
    for &src in srcs {
        out.push(Buffer {
            sync: [SYNC_COPY, writer_sync],
            access: [ACCESS_COPY_SOURCE, writer_access],
            resource: src,
            offset: 0,
            size: u64::MAX,
        });
    }
    out
}

/// Batched scoped enhanced buffer barriers after one or more back-to-back
/// copies into the list's private `card_constants` slab: emits a single
/// `Barrier` group covering `dst` and every unique shadow source copied since
/// the last flush.
pub(crate) fn card_copy_after_batch(
    list: &HostList,
    srcs: &[ID3D12Resource],
    dst: &ID3D12Resource,
) {
    if srcs.len() <= 7 {
        let shader_sync = if list.compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
        let dst_read_sync = if list.compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
        let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
        let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
        let mut buf = [Buffer {
            sync: [0, 0],
            access: [0, 0],
            resource: std::ptr::null_mut(),
            offset: 0,
            size: u64::MAX,
        }; 8];
        buf[0] = Buffer {
            sync: [SYNC_COPY, dst_read_sync],
            access: [ACCESS_COPY_DEST, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE],
            resource: dst.as_raw(),
            offset: 0,
            size: u64::MAX,
        };
        for (i, src) in srcs.iter().enumerate() {
            buf[1 + i] = Buffer {
                sync: [SYNC_COPY, writer_sync],
                access: [ACCESS_COPY_SOURCE, writer_access],
                resource: src.as_raw(),
                offset: 0,
                size: u64::MAX,
            };
        }
        record_buffers(list, &buf[..1 + srcs.len()]);
    } else {
        let raw_srcs: Vec<_> = srcs.iter().map(Interface::as_raw).collect();
        let barriers = card_copy_after_batch_barriers(list.compute, &raw_srcs, dst.as_raw());
        record_buffers(list, &barriers);
    }
}

/// Intel auto-exposure pass ordering (adapted from larpcity-neo 40c084f648,
/// GPL-3.0-or-later): the meter reads the exposure buffer and the sum also
/// follows unordered writes that clear the two histograms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExposureMode {
    None,
    Histogram,
    Full,
}

const METER_WAIT: Global = Global {
    sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
    access: [ACCESS_COMMON, ACCESS_COMMON],
};
const HISTOGRAM_WAIT: Global = Global {
    sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
    access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
};

fn exposure_mode(intel: bool, wine: bool, setting: &str) -> ExposureMode {
    match setting.trim() {
        "0" => ExposureMode::None,
        "1" => ExposureMode::Full,
        _ if !intel => ExposureMode::None,
        _ if wine => ExposureMode::Histogram,
        _ => ExposureMode::Full,
    }
}

fn exposure_barriers(mode: ExposureMode, hash: &str) -> ([Global; 2], usize) {
    if mode == ExposureMode::None || hash.len() != 16 {
        return ([METER_WAIT; 2], 0);
    }
    let sums = hash.eq_ignore_ascii_case("214cae4f6e1ef745");
    let meter = mode == ExposureMode::Full && (sums || hash.eq_ignore_ascii_case("e622b718b6d9b057"));
    let mut out = [METER_WAIT; 2];
    let mut n = 0;
    if meter {
        out[n] = METER_WAIT;
        n += 1;
    }
    if sums {
        out[n] = HISTOGRAM_WAIT;
        n += 1;
    }
    (out, n)
}

/// Records Intel-only ordering barriers before the auto-exposure compute
/// passes (`214cae4f6e1ef745` and `e622b718b6d9b057`). Overridable via
/// `LARP_EXPOSURE_WAIT=0|1`.
#[allow(dead_code)]
pub(crate) fn exposure_wait(host_list: &HostList, hash: &str) {
    static SETTING: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let setting = SETTING.get_or_init(|| std::env::var("LARP_EXPOSURE_WAIT").unwrap_or_default());
    let intel = larp_shader::emit::host_is_intel();
    if !intel && setting.is_empty() {
        return;
    }
    let (barriers, n) = exposure_barriers(exposure_mode(intel, crate::host::on_wine(), setting), hash);
    if n > 0 {
        host_list.note_gpu_barrier_work();
        record(&host_list.list7, &barriers[..n], &[]);
    }
}

/// Only the copy side is known. Keep ALL/COMMON on the other side so
/// earlier uploads and clears, and later indirect reads, stay ordered on
/// both queue types. A self copy still uses the original three global waits.
fn copy_scope(
    phase: Wait,
    src: *mut core::ffi::c_void,
    dst: Option<*mut core::ffi::c_void>,
) -> Option<([Buffer; 2], usize)> {
    if dst == Some(src) || !matches!(phase, Wait::CopyBefore | Wait::CopyAfter) {
        return None;
    }
    let barrier = |resource, access| {
        let mut b = Buffer {
            sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, access],
            resource, offset: 0, size: u64::MAX,
        };
        if phase == Wait::CopyAfter {
            b.sync.reverse();
            b.access.reverse();
        }
        b
    };
    let read = barrier(src, ACCESS_COPY_SOURCE);
    Some(match dst {
        Some(dst) => ([read, barrier(dst, ACCESS_COPY_DEST)], 2),
        None => ([read, read], 1),
    })
}

pub(crate) fn wait_for_copy(list: &HostList, phase: Wait, src: &ID3D12Resource, dst: Option<&ID3D12Resource>) {
    if scoped_barriers()
        && let Some((barriers, count)) = copy_scope(phase, src.as_raw(), dst.map(Interface::as_raw))
    {
        #[cfg(feature = "diagnostics")]
        {
            list.note_op(|| format!("wait (ours, {}): {count} scoped buffer barriers", phase.name()));
            recorded(list, phase.site());
            crate::passes::by(phase.site());
        }
        list.note_gpu_barrier_work();
        list.bump_indirect_epoch();
        record_buffers(list, &barriers[..count]);
    } else {
        wait(list, phase);
    }
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    list.note_gpu_barrier_work();
    list.bump_indirect_epoch();
    let global = wait.global();
    let global = if list.compute { sanitize_compute_global(&global) } else { global };
    record(&list.list7, &[global], &[]);
}

/// Sanitizes an enhanced-barrier `D3D12_BARRIER_SYNC` mask for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list (`LARP_ASYNC_COMPUTE=1`).
fn compute_sync(sync: u32) -> u32 {
    // ALL, COMPUTE_SHADING, RAYTRACING, COPY, EXECUTE_INDIRECT, ALL_SHADING,
    // NON_PIXEL_SHADING, EMIT_POSTBUILD_INFO, CLEAR_UAV, BUILD/COPY RTAS, SPLIT.
    const VALID: u32 = SYNC_ALL | SYNC_COMPUTE_SHADING | 0x100 | SYNC_COPY | SYNC_EXECUTE_INDIRECT
        | SYNC_ALL_SHADING | 0x2000 | 0x4000 | 0x8000 | 0x80_0000 | 0x100_0000 | SYNC_SPLIT;
    if sync == SYNC_NONE || sync == SYNC_ALL {
        return sync;
    }
    let kept = sync & VALID;
    if kept & SYNC_ALL != 0 {
        return SYNC_ALL;
    }
    if sync & !VALID != 0 {
        kept | SYNC_COMPUTE_SHADING
    } else {
        kept
    }
}

/// Sanitizes one `(sync, access)` side of a global barrier for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list (`LARP_ASYNC_COMPUTE=1`).
fn compute_global_side(sync: u32, access: u32) -> (u32, u32) {
    let sync = compute_sync(sync);
    if sync == SYNC_NONE || access == ACCESS_NO_ACCESS {
        return (sync, ACCESS_NO_ACCESS);
    }
    // Valid on COMPUTE global barriers: COMMON(0), CONSTANT_BUFFER(0x2), UAV(0x10),
    // SRV(0x80), INDIRECT_ARGUMENT(0x200), COPY_DEST(0x400), COPY_SOURCE(0x800),
    // RTAS_READ(0x4000), RTAS_WRITE(0x8000).
    const VALID: u32 = 0x2 | 0x10 | 0x80 | 0x200 | 0x400 | 0x800 | 0x4000 | 0x8000;
    if access == ACCESS_COMMON {
        return (sync, ACCESS_COMMON);
    }
    let kept = access & VALID;
    if kept == 0 {
        // Purely graphics-stage access (e.g. RENDER_TARGET / DEPTH_STENCIL): do not
        // accidentally turn it into ACCESS_COMMON on a compute queue (#206).
        (SYNC_NONE, ACCESS_NO_ACCESS)
    } else {
        (sync, kept)
    }
}

/// Sanitizes an enhanced-barrier `D3D12_BARRIER_LAYOUT` value for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list.
fn compute_layout(layout: u32) -> u32 {
    match layout {
        LAYOUT_UNDEFINED
        | LAYOUT_COMMON
        | LAYOUT_GENERIC_READ
        | LAYOUT_UNORDERED_ACCESS
        | LAYOUT_SHADER_RESOURCE
        | LAYOUT_COPY_SOURCE
        | LAYOUT_COPY_DEST
        | 24..=29 => layout,
        // DIRECT_QUEUE_* -> COMPUTE_QUEUE_* in the same order. 16 and 17
        // are video encode layouts, outside both ranges.
        18..=23 => layout + 6,
        // Graphics-only layouts (RENDER_TARGET, DEPTH_STENCIL_*, RESOLVE_*, etc.)
        _ => LAYOUT_COMMON,
    }
}

/// Sanitizes one `(sync, access, layout)` side of a texture barrier for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list so every `(sync, access, layout)`
/// combination satisfies D3D12 Enhanced Barrier validation rules (#206).
fn compute_texture_side(sync: u32, access: u32, layout: u32) -> (u32, u32, u32) {
    let layout = compute_layout(layout);
    if layout == LAYOUT_UNDEFINED {
        return (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
    }
    let sync = compute_sync(sync);
    if sync == SYNC_NONE || access == ACCESS_NO_ACCESS {
        return (sync, ACCESS_NO_ACCESS, layout);
    }
    let layout_mask = texture_access_mask(layout);
    let is_common_layout = matches!(layout, LAYOUT_COMMON | 24);
    let kept = if access == ACCESS_COMMON && !is_common_layout { layout_mask } else { access & layout_mask };
    if kept == 0 && !is_common_layout {
        // Never emit ACCESS_COMMON (0) with a non-COMMON layout on COMPUTE (#206).
        return (SYNC_NONE, ACCESS_NO_ACCESS, layout);
    }
    // Expanding COMMON can introduce accesses outside the original scope,
    // e.g. COPY_SOURCE alongside an SRV in GENERIC_READ.
    let mut sync = sync;
    if !matches!(sync, SYNC_ALL | SYNC_SPLIT) {
        if kept & (ACCESS_COPY_SOURCE | ACCESS_COPY_DEST) != 0 {
            sync |= SYNC_COPY;
        }
        const SHADING: u32 = SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x100; // includes RAYTRACING
        if (kept & ACCESS_SHADER_RESOURCE != 0 && sync & (SHADING | 0x80_0000) == 0)
            || (kept & ACCESS_UNORDERED_ACCESS != 0 && sync & (SHADING | 0x4000 | 0x8000) == 0)
        {
            sync |= SYNC_COMPUTE_SHADING;
        }
    }
    (sync, kept, layout)
}

fn sanitize_compute_global(b: &Global) -> Global {
    let (sb, ab) = compute_global_side(b.sync[0], b.access[0]);
    let (sa, aa) = compute_global_side(b.sync[1], b.access[1]);
    Global { sync: [sb, sa], access: [ab, aa] }
}

fn sanitize_compute_texture(b: &Texture) -> Texture {
    let (sb, ab, lb) = compute_texture_side(b.sync[0], b.access[0], b.layout[0]);
    let (sa, aa, la) = compute_texture_side(b.sync[1], b.access[1], b.layout[1]);
    Texture { sync: [sb, sa], access: [ab, aa], layout: [lb, la], ..*b }
}

// Adapted from Whiskey v0.1.1. Join consecutive rectangles along just
// one axis. Flat indices (including WHOLE) need the resource shape and
// must never be interpreted as mip ranges.
fn adjacent_transition(a: &Texture, b: &Texture) -> Option<Texture> {
    if a.resource != b.resource || a.sync != b.sync || a.layout != b.layout || a.access != b.access
        || a.ordering_boundary() || b.flags != 0
        || a.sub[4..] != b.sub[4..] || a.sub[5] == 0
    {
        return None;
    }
    let mut joined = *a;
    let mut extended = false;
    for i in [0, 2] {
        let (x, n, y, m) = (a.sub[i], a.sub[i + 1], b.sub[i], b.sub[i + 1]);
        if n == 0 || m == 0 {
            return None;
        }
        if (x, n) == (y, m) {
            continue;
        }
        if extended || x.checked_add(n)? != y {
            return None;
        }
        y.checked_add(m)?;
        joined.sub[i + 1] = n.checked_add(m)?;
        extended = true;
    }
    extended.then_some(joined)
}

fn transition_runs(textures: &[Texture], enabled: bool) -> std::borrow::Cow<'_, [Texture]> {
    use std::borrow::Cow;
    if !enabled {
        return Cow::Borrowed(textures);
    }
    let Some(start) = textures.windows(2).position(|w| adjacent_transition(&w[0], &w[1]).is_some()) else {
        return Cow::Borrowed(textures);
    };
    let mut runs = Vec::with_capacity(textures.len());
    runs.extend_from_slice(&textures[..=start]);
    for &texture in &textures[start + 1..] {
        let mut next = texture;
        // Two complete mip runs can themselves form one slice run.
        while let Some(joined) = runs.last().and_then(|tail| adjacent_transition(tail, &next)) {
            runs.pop();
            next = joined;
        }
        runs.push(next);
    }
    Cow::Owned(runs)
}

/// Only compact the ranges of identical finalized tuples. The original
/// per-entry layouts and write intent have already been published by Read.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = textures.len() > 1 && *RUNS.get_or_init(|| crate::enabled_by_default("LARP_TRANSITION_RUNS"));
    let runs = transition_runs(textures, enabled);
    let textures = runs.as_ref();
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout
    // and `Texture` `D3D12_TEXTURE_BARRIER`'s, the barriers outlive the
    // call, and the textures they borrow are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// Finalized barriers from one or more consecutive title calls.
#[derive(Clone, Default)]
pub(crate) struct Batch {
    globals: Vec<Global>,
    textures: Vec<Texture>,
}

// SAFETY: texture pointers reference free-threaded D3D12 resources. The
// originating host list's layout entries hold them until the batch runs.
unsafe impl Send for Batch {}

pub(crate) fn coalesce_list_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::enabled_by_default("LARP_COALESCE_LIST_BARRIERS"))
}

fn subresources_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a[1] == 0 || b[1] == 0 {
        // Never guess the flattened index of a mip/slice/plane rectangle.
        return a[1] != b[1] || a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES || a[0] == b[0];
    }
    // A malformed range offers no proof of disjointness.
    let valid = |r: [u32; 6]| [0, 2, 4].into_iter().all(|i| r[i + 1] != 0 && r[i].checked_add(r[i + 1]).is_some());
    !valid(a) || !valid(b) || [0, 2, 4].into_iter().all(|i| a[i] < b[i] + b[i + 1] && b[i] < a[i] + a[i + 1])
}

fn ordering_boundary(globals: &[Global], textures: &[Texture]) -> bool {
    globals.iter().any(|&g| g == FULL || has_split(g) || g.access.contains(&ACCESS_NO_ACCESS))
        || textures.iter().any(Texture::ordering_boundary)
}

impl Batch {
    pub(crate) fn new(globals: &[Global], textures: &[Texture]) -> Self {
        Self { globals: globals.to_vec(), textures: textures.to_vec() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.textures.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.globals.clear();
        self.textures.clear();
        // Do not retain an exceptional run spanning many groups on
        // every pooled command list. Keep up to one full group per kind.
        if self.globals.capacity() > MOST_RECORDS as usize {
            self.globals = Vec::new();
        }
        if self.textures.capacity() > MOST_RECORDS as usize {
            self.textures = Vec::new();
        }
    }

    /// A failed merge leaves both sides intact. The caller must record and
    /// clear this batch before accepting the new one. Never move a global
    /// wait ahead of a texture transition (record emits the global group first).
    pub(crate) fn try_merge(&mut self, globals: &[Global], textures: &[Texture]) -> bool {
        if globals.is_empty() && textures.is_empty() {
            return true;
        }
        if !self.is_empty() {
            if self.full() && globals == [FULL] && textures.is_empty() {
                return true;
            }
            if (!self.textures.is_empty() && !globals.is_empty())
                || ordering_boundary(&self.globals, &self.textures)
                || ordering_boundary(globals, textures)
                || textures.iter().any(|b| {
                    self.textures.iter().any(|a| a.resource == b.resource && subresources_overlap(a.sub, b.sub))
                })
            {
                return false;
            }
        }
        if !globals.is_empty() {
            let had_globals = !self.globals.is_empty();
            self.globals.extend_from_slice(globals);
            if had_globals {
                dedup_globals(&mut self.globals);
            }
        }
        self.textures.extend_from_slice(textures);
        true
    }

    pub(crate) fn full(&self) -> bool {
        self.textures.is_empty() && self.globals == [FULL]
    }

    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList7) {
        if !self.is_empty() {
            record(list, &self.globals, &self.textures);
        }
    }
}

/// Folded preludes share exactly the same conflict rules as live lists.
/// Reuse a single scratch batch and never buffer across a prelude command.
fn coalesce_batches(batches: &[Batch], enabled: bool, mut emit: impl FnMut(&Batch)) {
    if !enabled || batches.len() < 2 {
        for batch in batches.iter().filter(|b| !b.is_empty()) {
            emit(batch);
        }
        return;
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<Batch> = const {
            std::cell::RefCell::new(Batch { globals: Vec::new(), textures: Vec::new() })
        };
    }
    SCRATCH.with_borrow_mut(|pending| {
        pending.clear();
        for batch in batches.iter().filter(|b| !b.is_empty()) {
            if !pending.try_merge(&batch.globals, &batch.textures) {
                emit(pending);
                pending.clear();
                pending.try_merge(&batch.globals, &batch.textures);
            }
        }
        if !pending.is_empty() {
            emit(pending);
            pending.clear();
        }
    });
}

pub(crate) fn record_batches(list: &ID3D12GraphicsCommandList7, batches: &[Batch]) {
    coalesce_batches(batches, coalesce_list_barriers(), |batch| batch.record(list));
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        // SAFETY: plain query on a live command list.
        read.direct = !list.compute;
        self::read(count, groups, read);
        read.prepare_for_list(list.compute);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        let mut invalidates_twin = false;
        list.stated_batch(read.statements().map(|(at, texture, says)| {
            invalidates_twin |= texture.discards_contents();
            (&read.copies[at], texture.sub, texture.layout[1], says)
        }));
        if invalidates_twin {
            list.invalidate_twin_contents();
        }
        let has_zeros = !read.zeroed.is_empty() || !read.copied.is_empty();
        if !read.twins.is_empty() || has_zeros || !read.twin_waits.is_empty() {
            list.flush_pending_barriers();
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        if !read.twin_waits.is_empty() {
            // The legacy wait is native work. Flush earlier title batches
            // first and prevent folding this list into a texture-only prelude.
            list.note_gpu_barrier_work();
            for twin in &read.twin_waits {
                list.holds_twin(twin);
            }
            crate::host::order_uav_inputs(&list.list, read.twin_waits.iter().flat_map(|twin| {
                std::iter::once(&twin.colour.texture).chain(twin.plane.iter().map(|plane| &plane.texture))
            }));
        }
        if has_zeros {
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            list.note_gpu_barrier_work();
            list.bump_indirect_epoch();
            zero_textures(list, read);
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        } else if !(read.kept.is_empty() && read.textures.is_empty()) {
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            if read.twins.is_empty() {
                list.note_barriers(&read.kept, &read.textures);
            } else {
                list.note_gpu_barrier_work();
            }
            list.bump_indirect_epoch();
            if read.twins.is_empty() && coalesce_list_barriers() {
                list.queue_barriers(&read.kept, &read.textures);
            } else {
                record(&list.list7, &read.kept, &read.textures);
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        if invalidates_twin {
            list.invalidate_twin_contents();
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.zeroed.clear();
        read.copied.clear();
        read.twin_waits.clear();
        read.orders_indirect
    })
}

/// Hardened discard-zeroing for shared alias-pool textures (larpcity/larp#6271,
/// `3f516a15`, with `kept_once`, `zero_boxes` pitch guards, `clear_ranges` OOB
/// guard, and queue-specific UAV layout support 3/20/26).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Taken {
    Cleared,
    Copied,
    Written,
    Kept,
    Samples,
    Other,
}

fn taken(
    layout: [u32; 2],
    flags: u32,
    made: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    format: u32,
    samples: u32,
) -> Option<Taken> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    if layout[0] != LAYOUT_UNDEFINED || layout[1] == LAYOUT_UNDEFINED {
        return None;
    }
    let unordered = is_uav_layout(layout[1]);
    let target = made.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let depth = made.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    Some(if flags & BARRIER_FLAG_DISCARD == 0 {
        Taken::Kept
    } else if written_layout(layout[1]) && !unordered {
        Taken::Written
    } else if samples > 1 {
        Taken::Samples
    } else if target && !depth && clear_format(format).is_some() {
        Taken::Cleared
    } else if !target && made.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        Taken::Copied
    } else {
        Taken::Other
    })
}

fn note_taken(taken: Taken) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    const SAID_AT: u64 = 1 << 17;
    static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static ALL: AtomicU64 = AtomicU64::new(0);
    if ALL.load(Relaxed) >= SAID_AT {
        return;
    }
    SEEN[taken as usize].fetch_add(1, Relaxed);
    if ALL.fetch_add(1, Relaxed) + 1 == SAID_AT {
        let n = |t: Taken| SEEN[t as usize].load(Relaxed);
        tracing::info!(
            "alias pool: of the first {SAID_AT} pooled texture acquisitions, {} cleared, {} zero-copied; \
             left as-is: {} written, {} kept, {} multisample, {} other (said once)",
            n(Taken::Cleared),
            n(Taken::Copied),
            n(Taken::Written),
            n(Taken::Kept),
            n(Taken::Samples),
            n(Taken::Other),
        );
    }
}

/// Concrete `DXGI_FORMAT` raw value suitable for a zero `ClearRenderTargetView`
/// of a colour render target of `format`, or `None` for typeless formats that
/// cannot take a colour RTV (96-bit RGB, depth-stencil, or BC block-compressed).
/// All-zero float/UNORM/UINT bit patterns are identical (`0x0000_0000`), so
/// clearing a typeless render target through a compatible concrete format zeroes
/// every bit for every subsequent shader view.
pub(crate) fn clear_format(format: u32) -> Option<u32> {
    match format {
        1 => Some(2),   // R32G32B32A32_TYPELESS -> R32G32B32A32_FLOAT
        9 => Some(10),  // R16G16B16A16_TYPELESS -> R16G16B16A16_FLOAT
        15 => Some(16), // R32G32_TYPELESS -> R32G32_FLOAT
        23 => Some(24), // R10G10B10A2_TYPELESS -> R10G10B10A2_UNORM
        27 => Some(28), // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
        33 => Some(34), // R16G16_TYPELESS -> R16G16_FLOAT
        39 => Some(41), // R32_TYPELESS -> R32_FLOAT
        48 => Some(49), // R8G8_TYPELESS -> R8G8_UNORM
        53 => Some(54), // R16_TYPELESS -> R16_FLOAT
        60 => Some(61), // R8_TYPELESS -> R8_UNORM
        90 => Some(87), // B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM
        92 => Some(88), // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM
        5 | 19 | 44 | 70 | 73 | 76 | 79 | 82 | 94 | 97 => None,
        _ => Some(format),
    }
}

/// True when raw `DXGI_FORMAT` `format` is any `DXGI_FORMAT_*_TYPELESS` value.
pub(crate) const fn is_typeless_format(format: u32) -> bool {
    matches!(
        format,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97
    )
}

/// Validates a concrete colour RTV `DXGI_FORMAT` coming from a title's
/// `D3D12_CLEAR_VALUE.Format`: rejects `UNKNOWN (0)`, typeless formats,
/// depth-stencil concrete formats, 96-bit RGB, and BC/planar formats so a
/// typeless render target's non-zero clear uses the title's exact view format.
#[allow(dead_code)]
pub(crate) const fn clear_format_from_clear_value(clear_fmt: u32) -> Option<u32> {
    if clear_fmt == 0 || is_typeless_format(clear_fmt) {
        return None;
    }
    // Reject 96-bit RGB (6..=8), depth-stencil/stencil concrete views (20, 21, 22, 40, 45, 46, 47, 55),
    // BC compressed formats (71..=84, 95..=99), and video/planar formats (>= 100 except B4G4R4A4=115).
    if matches!(
        clear_fmt,
        6..=8 | 20..=22 | 40 | 45..=47 | 55 | 71..=84 | 95..=99 | 100..=114 | 116..
    ) {
        return None;
    }
    Some(clear_fmt)
}

fn typeless(format: u32) -> bool {
    is_typeless_format(format)
}

/// Whether a pooled texture of host resource `flags` (the title's `0x1`
/// render target, `0x2` depth, `0x4` unordered access), host `format` and
/// `samples` is made with the render target flag added, so that
/// [`taken`] gives it zeros by a clear ([`Taken::Cleared`]) and not by a copy
/// of zeros ([`Taken::Copied`]) (larpcity/larp#6604).
fn clearable_with(flags: u32, format: u32, samples: u32, renders: impl Fn(u32) -> bool) -> bool {
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    flags & UNORDERED != 0 && flags & (TARGET | DEPTH) == 0 && samples == 1 && !typeless(format) && renders(format)
}

/// [`clearable_with`] for the host in use: false while there is none.
pub(crate) fn clearable(flags: u32, format: u32, samples: u32) -> bool {
    clearable_with(flags, format, samples, renders_to)
}

/// Whether the host can render to `format` (`D3D12_FORMAT_SUPPORT1_RENDER_TARGET`),
/// asked once a format. False while there is no host device, and for a
/// format number the table does not hold.
fn renders_to(format: u32) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT, D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
    };
    const YES: u8 = 1;
    const NO: u8 = 2;
    // Indexed by format number (DXGI's are all under 256); 0: not asked yet.
    static ANSWERS: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
    let Some(answer) = ANSWERS.get(format as usize) else { return false };
    match answer.load(Relaxed) {
        YES => return true,
        NO => return false,
        _ => {}
    }
    let Some(host) = crate::host::host() else { return false };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: a plain query into our own structure.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    let renders = asked.is_ok() && support.Support1.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 != 0;
    answer.store(if renders { YES } else { NO }, Relaxed);
    renders
}

fn zeroed_batch(textures: &[Texture], zeroed: &[usize], scratch: &mut BatchScratch) {
    scratch.split(textures.len(), zeroed.len());
    for &i in zeroed {
        let t = textures[i];
        if scratch.cleared.iter().any(|&c| textures[c].resource == t.resource && textures[c].sub == t.sub) {
            continue;
        }
        let Some(last) = chain_end(textures, i) else { continue };
        scratch.cleared.push(i);
        let fin = textures[last];
        let (after_sync, after_access) = post_zero_after(fin.sync[1], fin.access[1]);
        scratch.then.push(Texture {
            sync: [SYNC_RENDER_TARGET, after_sync],
            access: [ACCESS_RENDER_TARGET, after_access],
            layout: [LAYOUT_RENDER_TARGET, fin.layout[1]],
            resource: t.resource,
            sub: t.sub,
            flags: 0,
        });
        for j in i + 1..=last {
            if textures[j].resource == t.resource && textures[j].sub == t.sub {
                scratch.dropped[j] = true;
            }
        }
    }
    for (idx, t) in textures.iter().enumerate() {
        if scratch.dropped[idx] {
            continue;
        }
        let mut e = *t;
        if scratch.cleared.contains(&idx) {
            e.layout[1] = LAYOUT_RENDER_TARGET;
            e.access[1] = ACCESS_RENDER_TARGET;
            e.sync[1] = SYNC_RENDER_TARGET;
        }
        scratch.first.push(e);
    }
}

struct BatchScratch {
    cleared: Vec<usize>,
    dropped: Vec<bool>,
    then: Vec<Texture>,
    first: Vec<Texture>,
}

impl BatchScratch {
    fn new() -> Self {
        BatchScratch { cleared: Vec::new(), dropped: Vec::new(), then: Vec::new(), first: Vec::new() }
    }

    fn split(&mut self, textures: usize, zeroed: usize) {
        self.cleared.clear();
        self.dropped.clear();
        self.dropped.resize(textures, false);
        self.then.clear();
        self.then.reserve(zeroed);
        self.first.clear();
        self.first.reserve(textures);
    }
}

/// Returns `(SyncAfter, AccessAfter)` for the restore barrier emitted after an
/// injected `ClearRenderTargetView` or `CopyTextureRegion`. When the title's
/// discard barrier had `SyncAfter == SYNC_NONE` (layout-only transition), our
/// injected write still must synchronize against subsequent GPU work so shaders
/// never race with in-flight clear/copy writes.
#[inline]
const fn post_zero_after(sync_after: u32, access_after: u32) -> (u32, u32) {
    if sync_after == SYNC_NONE {
        (SYNC_ALL, ACCESS_COMMON)
    } else {
        (sync_after, access_after)
    }
}

fn chain_end(textures: &[Texture], i: usize) -> Option<usize> {
    let t = textures[i];
    let of = |e: &Texture| e.resource == t.resource;
    if textures.iter().any(|e| of(e) && e.sub != t.sub && ranges_overlap(t.sub, e.sub)) {
        return None;
    }
    // Never inject clears/copies across an entry participating in a split barrier
    // (`SYNC_SPLIT`): altering intermediate layouts or emitting `-> SYNC_SPLIT`
    // corrupts the title's split-barrier state machine.
    if textures
        .iter()
        .any(|e| of(e) && e.sub == t.sub && (e.sync[0] == SYNC_SPLIT || e.sync[1] == SYNC_SPLIT))
    {
        return None;
    }
    let last = textures.iter().rposition(|e| of(e) && e.sub == t.sub)?;
    (textures[last].layout[1] != LAYOUT_UNDEFINED).then_some(last)
}

fn copied_batch(textures: &[Texture], copied: &[usize]) -> (Vec<Texture>, Vec<Texture>) {
    let (mut there, mut back) = (Vec::<Texture>::new(), Vec::new());
    for &i in copied {
        let Some(last) = chain_end(textures, i) else { continue };
        let t = textures[last];
        if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
            continue;
        }
        there.push(Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [t.access[1], ACCESS_COPY_DEST],
            layout: [t.layout[1], LAYOUT_COPY_DEST],
            flags: 0,
            ..t
        });
        let (after_sync, after_access) = post_zero_after(t.sync[1], t.access[1]);
        back.push(Texture {
            sync: [SYNC_COPY, after_sync],
            access: [ACCESS_COPY_DEST, after_access],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        });
    }
    (there, back)
}

fn wait_for_the_memory(entry: &mut Texture) {
    if entry.sync[0] == SYNC_NONE {
        entry.sync[0] = SYNC_ALL;
    }
}

fn ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b || a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES {
        return true;
    }
    let a_single = a[1] == 0;
    let b_single = b[1] == 0;
    if a_single && b_single {
        return a[0] == b[0];
    }
    if a_single || b_single {
        return true;
    }
    a[0] < b[0].saturating_add(b[1])
        && b[0] < a[0].saturating_add(a[1])
        && a[2] < b[2].saturating_add(b[3].max(1))
        && b[2] < a[2].saturating_add(a[3].max(1))
}

fn zero_textures(list: &HostList, read: &mut Read) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static SAID: AtomicBool = AtomicBool::new(false);
    static SKIPPED: AtomicBool = AtomicBool::new(false);
    for &i in read.zeroed.iter().chain(&read.copied) {
        wait_for_the_memory(&mut read.textures[i]);
    }
    let needed = cleared_slots(&read.textures, &read.zeroed);
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let scratch = scratch.get_or_insert_with(BatchScratch::new);
        let planned = zero_plan(&read.textures, &read.zeroed, needed, reserve_views, scratch);
        if planned.is_none() && !SKIPPED.load(Relaxed) {
            SKIPPED.store(true, Relaxed);
            tracing::warn!("alias pool: render target clears skipped, the view heap could not be grown (said once)");
        }
        let first: &[Texture] = if planned.is_some() { &scratch.first } else { &read.textures };
        record(&list.list7, &read.kept, first);
        for &i in &scratch.cleared {
            let t = &read.textures[i];
            // SAFETY: borrowed from `read.copies`, live for the call.
            let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
            clear_range(&list.list7, texture, t.sub);
        }
        if !read.copied.is_empty()
            && let Some(zeros) = zero_texels()
        {
            let (there, back) = copied_batch(&read.textures, &read.copied);
            if !there.is_empty() {
                record(&list.list7, &[], &there);
                for t in &there {
                    // SAFETY: as above.
                    let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
                    copy_zeros(&list.list7, texture, t.sub, zeros);
                }
                scratch.then.extend(back);
            }
        }
        if !scratch.then.is_empty() {
            record(&list.list7, &[], &scratch.then);
        }
        if !scratch.cleared.is_empty() && !SAID.load(Relaxed) {
            SAID.store(true, Relaxed);
            tracing::info!(
                "alias pool: discarded pooled render targets cleared to zero on acquisition (said once)"
            );
        }
    });
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Option<BatchScratch>> = const { std::cell::RefCell::new(None) };
}

const ZERO_TEXELS: u64 = 8 << 20;

fn zero_texels() -> Option<&'static ID3D12Resource> {
    use std::sync::atomic::AtomicU64;
    static ZEROS: std::sync::OnceLock<ID3D12Resource> = std::sync::OnceLock::new();
    static FAILED: AtomicU64 = AtomicU64::new(0);
    crate::shadow::kept_once(&ZEROS, &FAILED, crate::frame::current(), || {
        let zeros = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
        crate::host::name(&zeros, || "zeros for the alias pool's textures".to_owned());
        Some(zeros)
    })
}

fn zero_boxes(height: u32, depth: u32, pitch: u32) -> Vec<[u32; 4]> {
    if pitch == 0 || u64::from(pitch) > ZERO_TEXELS || height == 0 || depth == 0 {
        return Vec::new();
    }
    let slice = u64::from(height) * u64::from(pitch);
    let (rows, slices) = if slice <= ZERO_TEXELS {
        (height, (ZERO_TEXELS / slice.max(1)).max(1).min(u64::from(depth)))
    } else {
        ((ZERO_TEXELS / u64::from(pitch)).max(1) as u32, 1)
    };
    let mut out = Vec::new();
    let mut z = 0u32;
    while z < depth {
        let d = (slices as u32).min(depth - z);
        let mut y = 0u32;
        while y < height {
            let h = rows.min(height - y);
            out.push([y, z, h, d]);
            y = y.saturating_add(rows);
        }
        z = z.saturating_add(slices as u32);
    }
    out
}

fn copy_zeros(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6], zeros: &ID3D12Resource) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return };
    // SAFETY: plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * mips)) {
        let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: plain query for one subresource.
        unsafe { host.device.GetCopyableFootprints(&desc, index, 1, 0, Some(&mut whole), None, None, None) };
        if whole.Footprint.RowPitch == u32::MAX || whole.Footprint.Width == u32::MAX {
            continue;
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer never released.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        for [y, z, height, depth] in zero_boxes(whole.Footprint.Height, whole.Footprint.Depth, whole.Footprint.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..whole.Footprint },
                    },
                },
            };
            // SAFETY: open list, live texture held by `HostList::stated`, persistent zero buffer.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

fn zero_plan(
    textures: &[Texture],
    zeroed: &[usize],
    needed: usize,
    reserve: impl FnOnce(usize) -> Result<(), ()>,
    scratch: &mut BatchScratch,
) -> Option<()> {
    if needed > 0 && reserve(needed).is_err() {
        scratch.cleared.clear();
        scratch.then.clear();
        scratch.first.clear();
        return None;
    }
    zeroed_batch(textures, zeroed, scratch);
    Some(())
}

fn cleared_slots(textures: &[Texture], zeroed: &[usize]) -> usize {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut needed = 0usize;
    for &i in zeroed {
        // SAFETY: borrowed from `read.copies`, live for the call.
        let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&textures[i].resource) }) else { continue };
        // SAFETY: plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let mips = u32::from(desc.MipLevels).max(1);
        let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
        let (mip_range, slice_range) = clear_ranges(mips, slices, textures[i].sub);
        needed = needed.max(mip_range.len() * slice_range.len());
    }
    needed
}

fn reserve_views(capacity: usize) -> Result<(), ()> {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return Err(()) };
    RTV_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, held)| *held < capacity as u32) {
            // SAFETY: plain creation on our device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: capacity.max(16) as u32,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return Err(()) };
            *views = Some((made, capacity.max(16) as u32));
        }
        Ok(())
    })
}

thread_local! {
    static RTV_VIEWS: std::cell::RefCell<Option<(windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap, u32)>> =
        const { std::cell::RefCell::new(None) };
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RtvKind {
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture3D,
}

fn rtv_kind(
    dimension: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION,
    array: bool,
) -> Option<RtvKind> {
    use windows::Win32::Graphics::Direct3D12::*;
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => Some(if array { RtvKind::Texture1DArray } else { RtvKind::Texture1D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some(if array { RtvKind::Texture2DArray } else { RtvKind::Texture2D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Some(RtvKind::Texture3D),
        _ => None,
    }
}

fn clear_range(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6]) {
    use windows::Win32::Graphics::Direct3D12::*;
    // SAFETY: plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let Some(rtv_fmt) = clear_format(desc.Format.0 as u32) else {
        return;
    };
    let rtv_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(rtv_fmt as i32);
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    if mip_range.is_empty() || slice_range.is_empty() {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    RTV_VIEWS.with(|views| {
        let held = views.borrow();
        let Some((heap, _)) = held.as_ref() else { return };
        // SAFETY: plain queries on live heap and device.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart(),
                host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
            )
        };
        let mut slot = 0usize;
        for mip in mip_range {
            for slice in slice_range.clone() {
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + slot * step as usize };
                slot += 1;
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: rtv_format, ..Default::default() };
                match rtv_kind(desc.Dimension, desc.DepthOrArraySize > 1) {
                    Some(RtvKind::Texture3D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    Some(RtvKind::Texture2DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture2D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture1DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 };
                    }
                    Some(RtvKind::Texture1D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                        view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
                    }
                    None => return,
                }
                // SAFETY: distinct slot of our heap, live resource, valid subresource view.
                unsafe {
                    host.device.CreateRenderTargetView(texture, Some(&view), handle);
                    list.ClearRenderTargetView(handle, &[0.0; 4], None);
                }
            }
        }
    });
}

fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if mips == 0 || slices == 0 {
        return (0..0, 0..0);
    }
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        if sub[0] >= mips.saturating_mul(slices) {
            return (0..0, 0..0);
        }
        let (mip, slice) = (sub[0] % mips, sub[0] / mips);
        (mip..mip + 1, slice..slice + 1)
    } else {
        (
            sub[0]..sub[0].saturating_add(sub[1]).min(mips),
            sub[2]..sub[2].saturating_add(sub[3].max(1)).min(slices),
        )
    }
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    let record = TextureRecord {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    list.note_barriers(&[FULL], &[]);
    list.bump_indirect_epoch();
    if coalesce_list_barriers() {
        list.queue_barriers(&[FULL], &[]);
    } else {
        record(&list.list7, &[FULL], &[]);
    }
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it.
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList7) {
    record(list, &[FULL], &[]);
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, index) in &read.told {
        marks.stated.insert(resource, Some(read.textures[index].layout[1]));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // Queue-specific layouts. Only direct generic read also holds
        // depth reads and resolve source.
        18 | 24 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        25 => SHADER | 0x800,
        20 | 26 => 0x8,
        21 | 27 => SHADER,
        22 | 28 => 0x800,
        23 | 29 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18 | 24) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    const COUNTERS: usize = 34;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// All entries by their four values, and buffer entries by object.
    static ENTRIES: Mutex<Option<(HashMap<Global, u64>, HashMap<usize, u64>)>> = Mutex::new(None);

    pub(crate) fn entries(entries: &[(Global, Option<usize>)]) {
        if entries.is_empty() {
            return;
        }
        let mut counts = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
        let (pairs, objects) = counts.get_or_insert_with(Default::default);
        for &(global, buffer) in entries {
            *pairs.entry(global).or_default() += 1;
            if let Some(buffer) = buffer {
                *objects.entry(buffer).or_default() += 1;
            }
        }
    }

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let (pairs, objects) = ENTRIES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transition(mip: u32, slice: u32) -> Texture {
        Texture {
            sync: [SYNC_COMPUTE_SHADING; 2],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [20, 21],
            resource: std::ptr::null_mut(),
            sub: [mip, 1, slice, 1, 0, 1],
            flags: 0,
        }
    }

    fn folded(batches: &[Batch], enabled: bool) -> Vec<Batch> {
        let mut out = Vec::new();
        coalesce_batches(batches, enabled, |batch| out.push(batch.clone()));
        out
    }

    #[test]
    fn clearing_a_pending_batch_reuses_storage_without_replaying_stale_barriers() {
        let mut batch = Batch::new(&[FULL], &[transition(0, 0)]);
        let capacity = (batch.globals.capacity(), batch.textures.capacity());
        batch.clear();
        assert!(batch.is_empty());
        assert_eq!((batch.globals.capacity(), batch.textures.capacity()), capacity);
        assert!(batch.try_merge(&[], &[transition(1, 0)]));
        assert!(batch.globals.is_empty());
        assert_eq!(batch.textures.len(), 1);
        assert_eq!(batch.textures[0].sub, transition(1, 0).sub);
        batch.globals.reserve(MOST_RECORDS as usize + 1);
        batch.textures.reserve(MOST_RECORDS as usize + 1);
        batch.clear();
        assert_eq!((batch.globals.capacity(), batch.textures.capacity()), (0, 0));
    }

    #[test]
    fn transition_runs_join_only_complete_mip_and_slice_rectangles() {
        let input = [transition(1, 2), transition(2, 2), transition(1, 3), transition(2, 3), transition(1, 4)];
        let off = transition_runs(&input, false);
        assert_eq!(off.as_ptr(), input.as_ptr());
        let runs = transition_runs(&input, true);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].sub, [1, 2, 2, 2, 0, 1]);
        assert_eq!(runs[1].sub, input[4].sub);
        for sub in 0..60 {
            let count = |entries: &[Texture]| entries.iter().filter(|t| subresource_in_range([6, 5, 2], t.sub, sub)).count();
            assert_eq!(count(&runs), count(&input));
        }
        let slices = [transition(2, 3), transition(2, 4), transition(2, 5)];
        assert_eq!(transition_runs(&slices, true)[0].sub, [2, 1, 3, 3, 0, 1]);
    }

    #[test]
    fn transition_runs_never_bridge_gaps_scopes_or_ambiguous_ranges() {
        let first = transition(0, 0);
        let next = transition(1, 0);
        for other in [
            first, transition(2, 0), transition(1, 1),
            Texture { layout: [20, 22], ..next },
            Texture { access: [ACCESS_COMMON; 2], ..next },
            Texture { sync: [SYNC_ALL; 2], ..next },
            Texture { resource: std::ptr::dangling_mut(), ..next },
            Texture { flags: BARRIER_FLAG_DISCARD, ..next },
            Texture { sub: WHOLE, ..next },
            Texture { sub: [1, 0, 0, 0, 0, 0], ..next },
            Texture { sub: [1, 1, 0, 1, 1, 1], ..next },
            Texture { sub: [1, u32::MAX, 0, 1, 0, 1], ..next },
        ] {
            let input = [first, other];
            let unchanged = transition_runs(&input, true);
            assert_eq!(unchanged.as_ptr(), input.as_ptr());
        }
        let split = [first, next].map(|t| Texture { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], ..t });
        assert_eq!(transition_runs(&split, true).len(), 2);
    }

    #[test]
    fn consecutive_batches_split_at_any_overlapping_transition_and_keep_order() {
        let first = transition(0, 0);
        let other = Texture { resource: std::ptr::dangling_mut(), ..first };
        let chained = Texture { layout: [21, 22], ..first };
        let input = [
            Batch::new(&[], &[first]), Batch::default(), Batch::new(&[], &[transition(1, 0), other]),
            Batch::new(&[], &[chained]), Batch::new(&[], &[transition(0, 1)]),
        ];
        assert_eq!(folded(&input, false).len(), 4);
        let out = folded(&input, true);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].textures.len(), 3);
        assert_eq!(out[0].textures[2].resource, other.resource);
        assert_eq!(out[1].textures.len(), 2);
        assert_eq!(out[1].textures[0].layout, chained.layout);
        let range = [2, 3, 1, 2, 0, 1];
        for sub in [WHOLE, [0; 6], [4, 2, 2, 2, 0, 1], [7, 1, 5, 0, 0, 1]] {
            assert!(subresources_overlap(range, sub));
            assert!(subresources_overlap(sub, range));
        }
        for sub in [[5, 1, 1, 2, 0, 1], [2, 3, 3, 1, 0, 1], [2, 3, 1, 2, 1, 1]] {
            assert!(!subresources_overlap(range, sub));
        }
        assert!(!subresources_overlap([0; 6], [1, 0, 0, 0, 0, 0]));
        assert!(subresources_overlap([0; 6], [u32::MAX, 0, 0, 1, 0, 1]));
    }

    #[test]
    fn coalescing_deduplicates_globals_without_subsuming_common() {
        let common = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_COMMON; 2] };
        let specific = Global { sync: [SYNC_ALL_SHADING; 2], access: [ACCESS_SHADER_RESOURCE; 2] };
        for order in [[common, specific], [specific, common]] {
            let mut pending = Batch::default();
            for g in [order[0], order[1], order[0]] {
                assert!(pending.try_merge(&[g], &[]));
            }
            assert_eq!(pending.globals, order);
        }
        let full = Batch::new(&[FULL], &[]);
        let out = folded(&[full.clone(), full], true);
        assert_eq!(out.len(), 1);
        assert!(out[0].full());
    }

    #[test]
    fn split_discard_and_explicit_ordering_boundaries_survive_coalescing() {
        let a = transition(0, 0);
        let b = transition(1, 0);
        let plain = Batch::new(&[], &[a]);
        let global = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_UNORDERED_ACCESS; 2] };
        let split = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], ..global };
        for fence in [
            Batch::new(&[FULL], &[]), Batch::new(&[split], &[]),
            Batch::new(&[], &[Texture { sync: split.sync, ..b }]),
            Batch::new(&[], &[Texture { flags: BARRIER_FLAG_DISCARD, ..b }]),
            Batch::new(&[], &[Texture { layout: [LAYOUT_UNDEFINED, 21], ..b }]),
            Batch::new(&[], &[Texture { access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE], ..b }]),
        ] {
            assert_eq!(folded(&[plain.clone(), fence, plain.clone()], true).len(), 3);
        }
        // A later global cannot be reordered before an earlier texture.
        let mut pending = plain;
        assert!(!pending.try_merge(&[global], &[b]));
        assert!(pending.globals.is_empty());
        assert_eq!(pending.textures.len(), 1);
        pending.clear();
        assert!(pending.try_merge(&[global], &[b]));
    }

    #[test]
    fn coalesced_ranges_match_every_finalized_direct_and_compute_statement() {
        for compute in [false, true] {
            let mut read = Read::default();
            for mip in [1, 2] {
                let t = transition(mip, 1);
                let title = TextureRecord {
                    sync: [SYNC_PIXEL_SHADING; 2], access: t.access, layout: t.layout, resource: 1,
                    sub: t.sub, flags: 0, _pad: 0,
                };
                read.push_texture(0, t.resource, &title, false, false);
            }
            read.prepare_for_list(compute);
            let input: Vec<_> = read.textures.iter().map(|t| Batch::new(&[], std::slice::from_ref(t))).collect();
            let out = folded(&input, true);
            assert_eq!(out.len(), 1);
            let runs = transition_runs(&out[0].textures, true);
            assert_eq!(runs.len(), 1);
            assert_eq!(runs[0].layout, if compute { [26, 25] } else { [20, 19] });
            assert_eq!(
                runs[0].sync,
                if compute {
                    [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_COPY]
                } else {
                    [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING | SYNC_COPY]
                }
            );
            assert_eq!(runs[0].sub, [1, 2, 1, 1, 0, 1]);
            for sub in 0..8 {
                let published = read.statements().map(|(_, t, _)| (t.sub, t.layout[1]));
                let emitted = runs.iter().map(|t| (t.sub, t.layout[1]));
                assert_eq!(
                    resolve_subresource_layout([4, 2, 1], LAYOUT_COMMON, published, sub),
                    resolve_subresource_layout([4, 2, 1], LAYOUT_COMMON, emitted, sub),
                );
            }
        }
    }

    #[test]
    fn only_discard_or_undefined_layout_invalidates_twin_contents_at_a_barrier() {
        let barrier = Texture {
            sync: [SYNC_ALL; 2],
            access: [ACCESS_COMMON; 2],
            layout: [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        };
        assert!(!barrier.discards_contents());
        assert!(Texture { flags: BARRIER_FLAG_DISCARD, ..barrier }.discards_contents());
        assert!(Texture { layout: [LAYOUT_UNDEFINED, LAYOUT_COMMON], ..barrier }.discards_contents());
        assert!(Texture { layout: [LAYOUT_COMMON, LAYOUT_UNDEFINED], ..barrier }.discards_contents());
    }

    #[test]
    fn twin_scoping_only_accepts_unambiguous_shader_uav_waits() {
        let mut r = TextureRecord {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS; 2],
            layout: [LAYOUT_UNORDERED_ACCESS; 2],
            resource: 1, sub: WHOLE, flags: 0, _pad: 0,
        };
        assert!(pure_twin_wait(&r));
        for side in 0..2 {
            let sync = r.sync[side];
            for other in [SYNC_ALL, SYNC_SPLIT, SYNC_NONE, SYNC_COMPUTE_SHADING | SYNC_COPY] {
                r.sync[side] = other;
                assert!(!pure_twin_wait(&r));
            }
            r.sync[side] = sync;
            r.access[side] = ACCESS_COMMON;
            assert!(!pure_twin_wait(&r));
            r.access[side] = ACCESS_UNORDERED_ACCESS;
            r.layout[side] = LAYOUT_COMMON;
            assert!(!pure_twin_wait(&r));
            r.layout[side] = LAYOUT_UNORDERED_ACCESS;
        }
        r.flags = BARRIER_FLAG_DISCARD;
        assert!(!pure_twin_wait(&r));
    }

    #[test]
    fn twin_barrier_actions_gates_global_and_discard() {
        // Non-UAV transitions on a depth texture never touch its colour twin.
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE, 0), (false, None));
        assert_eq!(twin_barrier_actions(LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE, 0), (false, None));
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, 0), (false, None));

        // Entering UNORDERED_ACCESS: global barrier + twin_in unless discarded or UNDEFINED.
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, 0), (true, Some(true)));
        assert_eq!(
            twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, BARRIER_FLAG_DISCARD),
            (true, None)
        );
        assert_eq!(twin_barrier_actions(LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 0), (true, None));

        // Leaving UNORDERED_ACCESS: global barrier + twin_out unless discarded or UNDEFINED.
        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, 0), (true, Some(false)));
        assert_eq!(
            twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, BARRIER_FLAG_DISCARD),
            (true, None)
        );
        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNDEFINED, 0), (true, None));

        // UAV -> UAV keeps global barrier without redundant copy; leaving queue-specific UAV copies twin out (OWN-G1).
        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, 0), (true, None));
        assert_eq!(twin_barrier_actions(20, LAYOUT_SHADER_RESOURCE, 0), (true, Some(false)));
    }

    #[test]
    fn full_wait_folding_keeps_batches_with_texture_transitions() {
        let texture = Texture {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
            layout: [0, 1],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        };
        let batch = Batch::new(&[FULL], &[texture]);
        assert!(!batch.full());
        assert_eq!(batch.textures[0].layout, [0, 1]);
        assert_eq!(batch.textures[0].sub, WHOLE);
        assert!(Batch::new(&[FULL], &[]).full());
    }

    #[test]
    fn expand_sync_covers_draw_and_all_shading_aggregates() {
        // Spec aggregates: DRAW = INDEX_INPUT|VERTEX|PIXEL|DEPTH_STENCIL|RENDER_TARGET,
        // ALL_SHADING = VERTEX|PIXEL|COMPUTE (constituent bits checked individually).
        let draw = expand_sync(SYNC_DRAW);
        for bit in [SYNC_INDEX_INPUT, SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING, SYNC_DEPTH_STENCIL, SYNC_RENDER_TARGET] {
            assert_ne!(draw & bit, 0, "DRAW must supersede {bit:#x}");
        }
        assert_eq!(draw & SYNC_COMPUTE_SHADING, 0, "DRAW must not claim compute shading");
        let shading = expand_sync(SYNC_ALL_SHADING);
        for bit in [SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING] {
            assert_ne!(shading & bit, 0, "ALL_SHADING must supersede {bit:#x}");
        }
        assert_eq!(shading & SYNC_DEPTH_STENCIL, 0, "ALL_SHADING must not claim depth-stencil");
        // Non-aggregates pass through, and SPLIT is preserved.
        assert_eq!(expand_sync(SYNC_COPY), SYNC_COPY);
        assert_ne!(expand_sync(SYNC_SPLIT | SYNC_COMPUTE_SHADING) & SYNC_SPLIT, 0);
    }

    #[test]
    fn sync_and_access_covers_are_conservative() {
        assert!(sync_covers(SYNC_ALL, SYNC_COPY));
        assert!(sync_covers(SYNC_DRAW, SYNC_VERTEX_SHADING));
        assert!(sync_covers(SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING));
        assert!(sync_covers(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING));
        assert!(!sync_covers(SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING));
        assert!(!sync_covers(SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING, SYNC_ALL_SHADING));
        // COMMON is a wildcard for specific accesses, never for NO_ACCESS.
        assert!(access_covers(ACCESS_COMMON, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE));
        assert!(access_covers(ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE));
        assert!(!access_covers(ACCESS_COMMON, ACCESS_NO_ACCESS));
        assert!(!access_covers(ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS));
        assert!(access_covers(ACCESS_NO_ACCESS, ACCESS_NO_ACCESS));
        assert!(!access_covers(ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS));
        assert!(!access_covers(ACCESS_SHADER_RESOURCE, ACCESS_COMMON));
        assert!(access_covers(ACCESS_COMMON, ACCESS_COMMON));
        // NO_ACCESS never merges; COMMON absorbs a specific access.
        assert_eq!(merge_access(ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE), None);
        assert_eq!(merge_access(ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS), None);
        assert_eq!(merge_access(ACCESS_COMMON, ACCESS_SHADER_RESOURCE), Some(ACCESS_COMMON));
        assert_eq!(
            merge_access(ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE),
            Some(ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE)
        );
    }

    #[test]
    fn dedup_globals_merges_same_sync_and_prunes_subsumed_safely() {
        // Ported from OceanDrive 58d4718b8b.
        let g1 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let g2 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE] };
        let g3 = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let no_acc = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE] };
        let incompatible = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE] };

        // Same-sync compatible accesses merge into one barrier.
        let mut mergeable = vec![g1, g2];
        dedup_globals_with(&mut mergeable, true);
        assert_eq!(
            mergeable,
            vec![Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            }]
        );

        // `ACCESS_NO_ACCESS` and layout-incompatible pairs are preserved separately:
        // the merged candidate would fail `global_takes()`, and nothing covers either.
        let mut preserve = vec![g1, no_acc, incompatible];
        dedup_globals_with(&mut preserve, true);
        assert_eq!(preserve, vec![g1, no_acc, incompatible]);

        // Broader aggregate sync + same access subsumes the narrower entry.
        let mut subsumed = vec![g1, g3];
        dedup_globals_with(&mut subsumed, true);
        assert_eq!(subsumed, vec![g3]);
    }

    #[test]
    fn dedup_globals_subsumes_via_aggregates_and_common() {
        // DRAW covers a vertex/pixel entry on both slots (different syncs: no merge).
        let narrow = Global { sync: [SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE] };
        let draw = Global { sync: [SYNC_DRAW, SYNC_DRAW], access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE] };
        let mut via_draw = vec![narrow, draw];
        dedup_globals_with(&mut via_draw, true);
        assert_eq!(via_draw, vec![draw]);

        // ACCESS_COMMON on the covering entry subsumes a specific access.
        let specific = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let common = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
        let mut via_common = vec![specific, common];
        dedup_globals_with(&mut via_common, true);
        assert_eq!(via_common, vec![common]);

        // The wider sync alone cannot cover COMMON with a specific access.
        let shading = Global { sync: [SYNC_ALL_SHADING; 2], access: [ACCESS_SHADER_RESOURCE; 2] };
        let compute = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_COMMON; 2] };
        for order in [[shading, compute], [compute, shading]] {
            let mut kept = order.to_vec();
            dedup_globals_with(&mut kept, true);
            assert_eq!(kept, order);
        }

        // Coverage must hold on BOTH sync and BOTH access slots: a broader
        // SyncBefore alone does not drop the narrower entry.
        let half = Global { sync: [SYNC_ALL_SHADING, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] };
        let mut not_covered = vec![specific, half];
        dedup_globals_with(&mut not_covered, true);
        assert_eq!(not_covered, vec![specific, half]);
    }

    #[test]
    fn dedup_globals_preserves_no_access_and_split_entries() {
        // A COMMON-access entry must not subsume a NO_ACCESS entry.
        let no_acc = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE] };
        let common = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE] };
        let mut keep_no_access = vec![no_acc, common];
        dedup_globals_with(&mut keep_no_access, true);
        assert_eq!(keep_no_access, vec![no_acc, common]);

        // Split halves are never merged (identical sync, unionable accesses)
        // and never dropped, even beside a broader non-split entry; a split
        // entry is also never a coverer for a narrower non-split entry.
        let split_a = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let split_b = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE] };
        let broad = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let narrow = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let mut splits = vec![split_a, split_b];
        dedup_globals_with(&mut splits, true);
        assert_eq!(splits, vec![split_a, split_b]);
        let mut split_beside_broad = vec![split_a, broad];
        dedup_globals_with(&mut split_beside_broad, true);
        assert_eq!(split_beside_broad, vec![split_a, broad]);
        let mut split_not_coverer = vec![narrow, split_a];
        dedup_globals_with(&mut split_not_coverer, true);
        assert_eq!(split_not_coverer, vec![narrow, split_a]);
        // FULL collapses non-split entries but keeps split halves.
        let mut full_with_split = vec![narrow, FULL, split_a];
        dedup_globals_with(&mut full_with_split, true);
        assert_eq!(full_with_split, vec![FULL, split_a]);
    }

    #[test]
    fn barrier_merge_kill_switch_disables_merge_and_subsumption() {
        assert!(barrier_merge_setting(None));
        assert!(barrier_merge_setting(Some("1")));
        assert!(barrier_merge_setting(Some("")));
        assert!(!barrier_merge_setting(Some("0")));
        assert!(!barrier_merge_setting(Some(" 0 ")));

        let g1 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let g2 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE] };
        // Off: the mergeable pair survives untouched (exact dedup only).
        let mut off = vec![g1, g2, g1];
        dedup_globals_with(&mut off, false);
        assert_eq!(off, vec![g1, g2]);
        // Off: FULL still collapses, as before the merge pass existed.
        let mut off_full = vec![g1, FULL, g2];
        dedup_globals_with(&mut off_full, false);
        assert_eq!(off_full, vec![FULL]);
    }

    #[test]
    fn dedup_globals_removes_duplicates_and_collapses_under_full() {
        let a = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
        let b = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT], access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT] };

        let mut kept = vec![a, a, b, a, b];
        dedup_globals(&mut kept);
        assert_eq!(kept, vec![a, b]);

        let mut with_full = vec![a, FULL, b];
        dedup_globals(&mut with_full);
        assert_eq!(with_full, vec![FULL]);

        let mut single = vec![a];
        dedup_globals(&mut single);
        assert_eq!(single, vec![a]);
    }

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }
        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE)
        );
        assert_eq!(side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false), (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE));
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_ALL | SYNC_COPY, false);
        assert_eq!(sync, SYNC_ALL);
    }
}

#[cfg(test)]
mod copy_source_layout_tests {
    use super::*;

    #[test]
    fn copy_source_holds_only_compatible_layouts() {
        for layout in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_COPY_SOURCE, LAYOUT_DIRECT_GENERIC_READ] {
            assert!(holds(layout, ACCESS_COPY_SOURCE), "layout {layout} should allow COPY_SOURCE");
        }
        for layout in [
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_COPY_DEST,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_UNDEFINED,
        ] {
            assert!(!holds(layout, ACCESS_COPY_SOURCE), "layout {layout} must be bracketed before COPY_SOURCE");
        }
    }

    #[test]
    fn multi_subresource_nonzero_mip_and_slice_layouts_require_copy_source_bracket() {
        // 4 mips x 3 array slices x 1 plane (12 subresources total)
        let shape = [4, 3, 1];
        let mip2_slice0 = 2; // mip 2, slice 0
        let mip1_slice2 = 1 + 2 * 4; // mip 1, slice 2 => flattened index 9

        let entries = [
            // Whole texture starts in shader resource
            (WHOLE, LAYOUT_SHADER_RESOURCE),
            // Transition mip 2, slice 0 (single-subresource index) to render target
            ([mip2_slice0, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            // Transition mips 1..3 of slices 1..3 (range) to UAV
            ([1, 2, 1, 2, 0, 1], LAYOUT_UNORDERED_ACCESS),
            // Unrelated transition on slice 0 mip 0 must not overwrite mip 2 or slice 2
            ([0, 0, 0, 0, 0, 0], LAYOUT_COPY_SOURCE),
        ];

        let rt_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip2_slice0).unwrap();
        assert_eq!(rt_layout, LAYOUT_RENDER_TARGET);
        assert!(!holds(rt_layout, ACCESS_COPY_SOURCE));

        let uav_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip1_slice2).unwrap();
        assert_eq!(uav_layout, LAYOUT_UNORDERED_ACCESS);
        assert!(!holds(uav_layout, ACCESS_COPY_SOURCE));

        // Mip 0, slice 0 was moved to COPY_SOURCE and needs no layout bracket
        let copy_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 0).unwrap();
        assert_eq!(copy_layout, LAYOUT_COPY_SOURCE);
        assert!(holds(copy_layout, ACCESS_COPY_SOURCE));

        // Out-of-bounds subresource returns None
        assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 12), None);
    }

    #[test]
    fn compute_barrier_sanitization_avoids_invalid_combinations() {
        // Global barrier with graphics-only access (RENDER_TARGET=0x8) must not turn
        // into ACCESS_COMMON paired with COMPUTE_SHADING.
        let g = sanitize_compute_global(&Global {
            sync: [0x40, SYNC_COMPUTE_SHADING],
            access: [0x8, ACCESS_SHADER_RESOURCE],
        });
        assert_eq!(g.sync, [SYNC_NONE, SYNC_COMPUTE_SHADING]);
        assert_eq!(g.access, [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE]);

        // Texture barrier with graphics-only access (DEPTH_STENCIL_READ=0x40) on a
        // non-COMMON layout (GENERIC_READ) must not emit ACCESS_COMMON(0).
        let t = sanitize_compute_texture(&Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
            access: [0x40, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_GENERIC_READ, LAYOUT_UNORDERED_ACCESS],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        });
        assert_eq!(t.sync, [SYNC_NONE, SYNC_COMPUTE_SHADING]);
        assert_eq!(t.access, [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS]);
        assert_eq!(t.layout, [LAYOUT_GENERIC_READ, LAYOUT_UNORDERED_ACCESS]);

        // LAYOUT_UNDEFINED forces SYNC_NONE + ACCESS_NO_ACCESS.
        let u = sanitize_compute_texture(&Texture {
            sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        });
        assert_eq!(u.sync, [SYNC_NONE, SYNC_COMPUTE_SHADING]);
        assert_eq!(u.access, [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS]);

        // DIRECT_QUEUE_GENERIC_READ (19) maps to COMPUTE_QUEUE_GENERIC_READ (25) and
        // strips graphics-only access bits while keeping SHADER_RESOURCE.
        let d = sanitize_compute_texture(&Texture {
            sync: [0x10, SYNC_COPY],
            access: [0x40 | ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST],
            layout: [LAYOUT_DIRECT_GENERIC_READ, LAYOUT_COPY_DEST],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        });
        assert_eq!(d.sync, [SYNC_COMPUTE_SHADING, SYNC_COPY]);
        assert_eq!(d.access, [ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST]);
        assert_eq!(d.layout, [25, LAYOUT_COPY_DEST]);
    }

    #[test]
    fn compute_layouts_and_access_masks_match_the_sdk() {
        use windows::Win32::Graphics::Direct3D12::*;
        let read = ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE;
        let common = read | ACCESS_COPY_DEST;
        let pairs = [
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON, common | ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ, read),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE, ACCESS_COPY_SOURCE),
            (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST, ACCESS_COPY_DEST),
        ];
        for (direct, compute, mask) in pairs {
            let expected = compute.0 as u32;
            for layout in [direct.0 as u32, expected] {
                assert_eq!(compute_texture_side(SYNC_ALL, ACCESS_IMAGE, layout), (SYNC_ALL, mask, expected));
                assert_eq!(written_layout(layout), matches!(expected, 26 | 29));
                for access in [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] {
                    assert_eq!(holds(layout, access), mask & access != 0);
                }
            }
        }
        for layout in [LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_READ.0 as u32, D3D12_BARRIER_LAYOUT_VIDEO_ENCODE_WRITE.0 as u32] {
            assert_eq!(compute_texture_side(SYNC_ALL, ACCESS_IMAGE, layout), (SYNC_ALL, common, LAYOUT_COMMON));
        }
        assert!(!holds(LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS));
        assert_eq!(compute_texture_side(SYNC_COMPUTE_SHADING, ACCESS_COMMON, 19), (SYNC_COMPUTE_SHADING | SYNC_COPY, read, 25));
        assert_eq!(compute_global_side(SYNC_ALL, 0x30_c000), (SYNC_ALL, 0xc000));
        assert_eq!(compute_sync(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32), 0x8000);
    }

    #[test]
    fn queue_specific_srv_sides_promote_to_generic_read_for_copy_source() {
        let srv_copy = ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE;
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false),
            (LAYOUT_DIRECT_GENERIC_READ, srv_copy, SYNC_PIXEL_SHADING | SYNC_COPY)
        );
        assert_eq!(
            side(LAYOUT_COMPUTE_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING, false),
            (LAYOUT_COMPUTE_GENERIC_READ, srv_copy, SYNC_COMPUTE_SHADING | SYNC_COPY)
        );
        assert_eq!(
            side(LAYOUT_COMPUTE_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING, false),
            (LAYOUT_COMPUTE_GENERIC_READ, srv_copy, SYNC_COMPUTE_SHADING | SYNC_COPY)
        );
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_DIRECT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE)
        );
        assert_eq!(
            side(LAYOUT_COMPUTE_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_COMPUTE_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE)
        );
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_ALL, false),
            (LAYOUT_DIRECT_GENERIC_READ, srv_copy, SYNC_ALL)
        );
        // SYNC_SPLIT must never be combined with SYNC_COPY.
        assert_eq!(
            side(LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_SPLIT, false),
            (LAYOUT_DIRECT_GENERIC_READ, srv_copy, SYNC_SPLIT)
        );
        assert_eq!(
            side(LAYOUT_COMPUTE_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_SPLIT, false),
            (LAYOUT_COMPUTE_GENERIC_READ, srv_copy, SYNC_SPLIT)
        );
        // Raw queue-specific SRV layouts keep their SDK access masks (no COPY_SOURCE).
        assert_eq!(texture_access_mask(LAYOUT_DIRECT_SHADER_RESOURCE), ACCESS_SHADER_RESOURCE);
        assert_eq!(texture_access_mask(LAYOUT_COMPUTE_SHADER_RESOURCE), ACCESS_SHADER_RESOURCE);
        assert!(holds(LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE));
        assert!(holds(LAYOUT_COMPUTE_GENERIC_READ, ACCESS_COPY_SOURCE));
    }

    #[test]
    fn direct_compute_direct_tracks_emitted_mips_and_folded_batches() {
        // Each side is (sync, access, layout). Queue-specific layouts stay
        // local to their queue. Both handoffs use a shared layout.
        type Side = (u32, u32, u32);
        let mut layouts = [LAYOUT_RENDER_TARGET; 3];
        let mut submit = |compute: bool, sub: [u32; 6], input: [Side; 2], expected: [Side; 2], written: bool| {
            let record = TextureRecord {
                sync: input.map(|s| s.0),
                access: input.map(|s| s.1),
                layout: input.map(|s| s.2),
                resource: 1,
                sub,
                flags: 0,
                _pad: 0,
            };
            let mut read = Read::default();
            read.push_texture(0, std::ptr::null_mut(), &record, false, false);
            read.prepare_for_list(compute);
            let folded = Batch::new(&read.kept, &read.textures);
            assert!(!folded.full());
            let (at, stated, write) = read.statements().next().unwrap();
            assert_eq!((at, write), (0, written));
            for texture in [stated, &folded.textures[0]] {
                assert_eq!(texture.sync, expected.map(|s| s.0));
                assert_eq!(texture.access, expected.map(|s| s.1));
                assert_eq!(texture.layout, expected.map(|s| s.2));
                assert_eq!(texture.sub, sub);
            }
            let shape = [3, 1, 1];
            for (mip, layout) in layouts.iter_mut().enumerate() {
                if subresource_in_range(shape, sub, mip as u32) {
                    assert_eq!(*layout, stated.layout[0], "mip {mip} before transition");
                }
                let entries = [(stated.sub, stated.layout[1])];
                *layout = resolve_subresource_layout(shape, *layout, entries, mip as u32).unwrap();
            }
            layouts
        };
        let target = (SYNC_RENDER_TARGET, 0x8, LAYOUT_RENDER_TARGET);
        let common = (SYNC_ALL, ACCESS_COMMON, LAYOUT_COMMON);
        let first_two = [0, 2, 0, 1, 0, 1];
        let mip0 = [0; 6];
        let mip1 = [1, 0, 0, 0, 0, 0];
        let uav = (SYNC_PIXEL_SHADING, ACCESS_UNORDERED_ACCESS, 20);
        let srv = (SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE, 21);
        let srv_read = (SYNC_PIXEL_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, 19);
        let src = (SYNC_COPY, ACCESS_COPY_SOURCE, 22);
        let dst = (SYNC_COPY, ACCESS_COPY_DEST, 23);
        let cuav = (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, 26);
        let csrv = (SYNC_COMPUTE_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, 25);
        let csrc = (SYNC_COPY, ACCESS_COPY_SOURCE, 28);
        let cdst = (SYNC_COPY, ACCESS_COPY_DEST, 29);
        assert_eq!(submit(false, WHOLE, [target, common], [target, common], false), [0; 3]);
        assert_eq!(submit(true, first_two, [common, uav], [common, cuav], true), [26, 26, 0]);
        assert_eq!(submit(true, mip0, [uav, srv], [cuav, csrv], false), [25, 26, 0]);
        assert_eq!(submit(true, mip0, [srv, src], [csrv, csrc], false), [28, 26, 0]);
        assert_eq!(submit(true, mip1, [uav, dst], [cuav, cdst], true), [28, 29, 0]);
        assert_eq!(submit(true, mip0, [src, common], [csrc, common], false), [0, 29, 0]);
        assert_eq!(submit(true, mip1, [dst, common], [cdst, common], false), [0; 3]);
        assert_eq!(submit(false, WHOLE, [common, uav], [common, uav], true), [20; 3]);
        assert_eq!(submit(false, WHOLE, [uav, srv], [uav, srv_read], false), [19; 3]);
    }

    #[test]
    fn scoped_copy_waits_cover_both_buffers_and_leave_self_copies_global() {
        let src = std::ptr::without_provenance_mut(1);
        let dst = std::ptr::without_provenance_mut(2);
        let (before, n) = copy_scope(Wait::CopyBefore, src, Some(dst)).unwrap();
        let (after, m) = copy_scope(Wait::CopyAfter, src, Some(dst)).unwrap();
        assert_eq!((n, m), (2, 2));
        for (i, (resource, access)) in [(src, ACCESS_COPY_SOURCE), (dst, ACCESS_COPY_DEST)].into_iter().enumerate() {
            let (a, b) = (before[i], after[i]);
            assert_eq!((a.resource, b.resource), (resource, resource));
            assert_eq!((a.offset, a.size, b.offset, b.size), (0, u64::MAX, 0, u64::MAX));
            assert_eq!(a.sync, [SYNC_ALL, SYNC_COPY]);
            assert_eq!(b.sync, [SYNC_COPY, SYNC_ALL]);
            assert_eq!(a.access, [ACCESS_COMMON, access]);
            assert_eq!(b.access, [access, ACCESS_COMMON]);
            assert_eq!(compute_global_side(SYNC_COPY, access), (SYNC_COPY, access));
        }
        let (read, n) = copy_scope(Wait::CopyBefore, src, None).unwrap();
        assert_eq!((n, read[0].resource, read[0].access), (1, src, [ACCESS_COMMON, ACCESS_COPY_SOURCE]));
        for wait in [Wait::CopyBefore, Wait::CopyBetween, Wait::CopyAfter] {
            assert!(copy_scope(wait, src, Some(src)).is_none());
        }
    }

    #[test]
    fn prepended_common_upload_cannot_leave_all_before_a_narrow_title_barrier() {
        let resource = std::ptr::without_provenance_mut(1);
        let untouched = [1, 0, 0, 0, 0, 0];
        for layout in [LAYOUT_COMMON, 18] {
            for sub in [WHOLE, untouched] {
                // The helper and the title list share one ExecuteCommandLists.
                // Only mip 0 was copied, but layouts() can also name mip 1.
                let back = bracket_range(resource, sub, layout, ACCESS_COPY_DEST).map(|[_, from]| from);
                assert!(can_prepend_upload(back.as_slice(), true));
                let mut title = Read::default();
                let record = TextureRecord {
                    sync: [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
                    access: [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
                    layout: [layout, LAYOUT_RENDER_TARGET],
                    resource: 1,
                    sub: untouched,
                    flags: 0,
                    _pad: 0,
                };
                title.push_texture(0, resource, &record, false, false);
                title.prepare_for_list(false);
                // The global copy wait must leave the title's narrow barrier
                // as the first texture barrier on this mip in the batch.
                let mut sequence = back.iter().chain(&title.textures)
                    .filter(|t| t.resource == resource && subresources_overlap(t.sub, untouched));
                let first = sequence.next().unwrap();
                assert_eq!(first.sync[0], SYNC_PIXEL_SHADING);
                assert!(!sync_covers(first.sync[0], SYNC_ALL));
                assert!(sequence.next().is_none());
            }
        }
    }

    #[test]
    fn scoped_upload_with_a_required_layout_return_stays_out_of_the_title_batch() {
        let resource = std::ptr::without_provenance_mut(1);
        for layout in [LAYOUT_COMMON, 18, 24, LAYOUT_COPY_DEST, 23, 29] {
            assert!(bracket_range(resource, WHOLE, layout, ACCESS_COPY_DEST).is_none());
        }
        let mip = [1, 0, 0, 0, 0, 0];
        let [to, back] = bracket_range(resource, mip, LAYOUT_GENERIC_READ, ACCESS_COPY_DEST).unwrap();
        assert_eq!(to.layout, [LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST]);
        assert_eq!(back.layout, [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ]);
        assert_eq!(back.sub, mip);
        let (_, _, before) = side(LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false);
        assert!(!sync_covers(before, back.sync[1]));
        assert!(!can_prepend_upload(&[back], true));
        assert!(can_prepend_upload(&[back], false));
    }

    #[test]
    fn scoped_barriers_defaults_on_with_zero_escape_hatch() {
        use std::ffi::OsStr;
        assert!(scoped_barriers_asked(None));
        assert!(scoped_barriers_asked(Some(OsStr::new(""))));
        assert!(scoped_barriers_asked(Some(OsStr::new("1"))));
        assert!(scoped_barriers_asked(Some(OsStr::new("true"))));
        assert!(!scoped_barriers_asked(Some(OsStr::new("0"))));
        assert!(!scoped_barriers_asked(Some(OsStr::new("off"))));
        assert!(!scoped_barriers_asked(Some(OsStr::new("false"))));
    }

    #[test]
    fn resting_scopes_preserve_common_undefined_and_queue_specific_layouts() {
        for scoped in [true, false] {
            assert_eq!(resting_scope(LAYOUT_UNDEFINED, scoped), (SYNC_NONE, ACCESS_NO_ACCESS));
            for layout in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, 18, 19, 24, 25, 31] {
                assert_eq!(resting_scope(layout, scoped), (SYNC_ALL, ACCESS_COMMON));
            }
        }
        for (layout, sync, access) in [
            (LAYOUT_RENDER_TARGET, SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
            (LAYOUT_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
            (LAYOUT_DEPTH_STENCIL_READ, SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
            (LAYOUT_RESOLVE_SOURCE, SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
            (LAYOUT_RESOLVE_DEST, SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
            (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
            (LAYOUT_UNORDERED_ACCESS, SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
            (LAYOUT_COPY_DEST, SYNC_COPY, ACCESS_COPY_DEST),
            (LAYOUT_COPY_SOURCE, SYNC_COPY, ACCESS_COPY_SOURCE),
        ] {
            assert_eq!(resting_scope(layout, false), (SYNC_ALL, ACCESS_COMMON));
            assert_eq!(resting_scope(layout, true), (sync, access));
        }
        for layout in 20..=23 {
            let (sync, access) = resting_scope(layout, true);
            assert_eq!(access, texture_access_mask(layout));
            assert_eq!(compute_texture_side(sync, access, layout), (sync, access, layout + 6));
            assert_eq!(resting_scope(layout + 6, true), (sync, access));
        }
    }

    #[test]
    fn mutual_coverage_globals_keep_earliest_in_both_orders() {
        let a = Global { sync: [0x1000; 2], access: [ACCESS_UNORDERED_ACCESS; 2] };
        let b = Global { sync: [0x1080; 2], access: [ACCESS_UNORDERED_ACCESS; 2] };
        let mut ab = vec![a, b];
        dedup_globals_with(&mut ab, true);
        assert_eq!(ab, vec![a]);
        let mut ba = vec![b, a];
        dedup_globals_with(&mut ba, true);
        assert_eq!(ba, vec![b]);
    }

    #[test]
    fn a_pooled_texture_with_unordered_access_alone_is_made_clearable() {
        const TARGET: u32 = 1;
        const DEPTH: u32 = 2;
        const UNORDERED: u32 = 4;
        const DENY_SHADER_RESOURCE: u32 = 8;
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let any = |_: u32| true;
        assert!(clearable_with(UNORDERED, R11G11B10, 1, any));
        assert!(clearable_with(UNORDERED | DENY_SHADER_RESOURCE, R11G11B10, 1, any));
        assert!(!clearable_with(TARGET | UNORDERED, R11G11B10, 1, any));
        assert!(!clearable_with(DEPTH | UNORDERED, 40, 1, any));
        assert!(!clearable_with(0, R11G11B10, 1, any));
        assert!(!clearable_with(TARGET, R11G11B10, 1, any));
        assert!(!clearable_with(UNORDERED, R11G11B10, 4, any));
        assert!(!clearable_with(UNORDERED, RGBA8_TYPELESS, 1, any));
        assert!(!clearable_with(UNORDERED, R11G11B10, 1, |_| false));
        assert!(clearable_with(UNORDERED, R11G11B10, 1, |format| format == R11G11B10));
        assert!(!clearable_with(UNORDERED, 28, 1, |format| format == R11G11B10));
    }

    #[test]
    fn bracketed_legacy_state_matches_resting_common_and_generic_read_layouts() {
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_COMMON, ACCESS_COPY_SOURCE),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_GENERIC_READ, ACCESS_COPY_SOURCE),
            D3D12_RESOURCE_STATE_GENERIC_READ
        );
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_DIRECT_GENERIC_READ, ACCESS_COPY_SOURCE),
            D3D12_RESOURCE_STATE_GENERIC_READ
        );
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_COPY_SOURCE, ACCESS_COPY_SOURCE),
            D3D12_RESOURCE_STATE_COPY_SOURCE
        );
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_RENDER_TARGET, ACCESS_COPY_SOURCE),
            D3D12_RESOURCE_STATE_COPY_SOURCE
        );
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_COMMON, ACCESS_SHADER_RESOURCE),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_COMPUTE_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE),
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        );
        assert_eq!(
            legacy_state_after_bracket(LAYOUT_RENDER_TARGET, ACCESS_SHADER_RESOURCE),
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE
        );
    }

    #[test]
    fn the_flag_the_rule_adds_moves_a_texture_from_the_copy_to_the_clear() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED,
        };
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let layout = [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS];
        assert!(clearable_with(4, R11G11B10, 1, |_| true));
        assert_eq!(taken(layout, 1, UNORDERED, R11G11B10, 1), Some(Taken::Copied));
        assert_eq!(taken(layout, 1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Cleared));
        assert!(!clearable_with(4, RGBA8_TYPELESS, 1, |_| true));
        assert_eq!(taken(layout, 1, UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Copied));
    }

    #[test]
    fn card_copy_barriers_are_scoped_without_sync_all() {
        let src = 0x1000usize as *mut core::ffi::c_void;
        let dst = 0x2000usize as *mut core::ffi::c_void;
        let readable = ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE;
        let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;

        for (compute, expected_shader_sync, expected_dst_read_sync) in [
            (false, SYNC_ALL_SHADING, SYNC_DRAW | SYNC_ALL_SHADING),
            (true, SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING),
        ] {
            let expected_writer_sync = expected_shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
            assert_eq!(expected_writer_sync & SYNC_ALL, 0);
            assert_eq!(expected_dst_read_sync & SYNC_ALL, 0);

            let (before, n) = card_copy_barriers_before(compute, Some(src), dst, false);
            assert_eq!(n, 1);
            assert_eq!(before[0].sync, [expected_writer_sync, SYNC_COPY]);
            assert_eq!(before[0].access, [writer_access, ACCESS_COPY_SOURCE]);

            let (before, n) = card_copy_barriers_before(compute, Some(src), dst, true);
            assert_eq!(n, 2);
            assert_eq!(before[0].sync, [expected_dst_read_sync, SYNC_COPY]);
            assert_eq!(before[0].access, [readable, ACCESS_COPY_DEST]);
            assert_eq!(before[1].sync, [expected_writer_sync, SYNC_COPY]);
            assert_eq!(before[1].access, [writer_access, ACCESS_COPY_SOURCE]);

            let (after, n) = card_copy_barriers_after(compute, Some(src), dst);
            assert_eq!(n, 2);
            assert_eq!(after[0].sync, [SYNC_COPY, expected_dst_read_sync]);
            assert_eq!(after[0].access, [ACCESS_COPY_DEST, readable]);
            assert_eq!(after[1].sync, [SYNC_COPY, expected_writer_sync]);
            assert_eq!(after[1].access, [ACCESS_COPY_SOURCE, writer_access]);

            let src2 = 0x3000usize as *mut core::ffi::c_void;
            let batch = card_copy_after_batch_barriers(compute, &[src, src2], dst);
            assert_eq!(batch.len(), 3);
            assert_eq!(batch[0].resource, dst);
            assert_eq!(batch[0].sync, [SYNC_COPY, expected_dst_read_sync]);
            assert_eq!(batch[1].resource, src);
            assert_eq!(batch[1].sync, [SYNC_COPY, expected_writer_sync]);
            assert_eq!(batch[2].resource, src2);
            assert_eq!(batch[2].sync, [SYNC_COPY, expected_writer_sync]);
        }
    }

    #[test]
    fn exposure_wait_tracks_intel_platform_and_hash() {
        for intel in [false, true] {
            for wine in [false, true] {
                let expected = if !intel {
                    ExposureMode::None
                } else if wine {
                    ExposureMode::Histogram
                } else {
                    ExposureMode::Full
                };
                assert_eq!(exposure_mode(intel, wine, ""), expected);
                assert_eq!(exposure_mode(intel, wine, " 0"), ExposureMode::None);
                assert_eq!(exposure_mode(intel, wine, "1\t"), ExposureMode::Full);
            }
        }
        assert_eq!(exposure_barriers(ExposureMode::None, "214cae4f6e1ef745").1, 0);
        let (h, n) = exposure_barriers(ExposureMode::Histogram, "214cae4f6e1ef745");
        assert_eq!((n, h[0]), (1, HISTOGRAM_WAIT));
        assert_eq!(exposure_barriers(ExposureMode::Histogram, "e622b718b6d9b057").1, 0);
        let (f, n) = exposure_barriers(ExposureMode::Full, "214CAE4F6E1EF745");
        assert_eq!((n, f[0], f[1]), (2, METER_WAIT, HISTOGRAM_WAIT));
        let (m, n) = exposure_barriers(ExposureMode::Full, "e622b718b6d9b057");
        assert_eq!((n, m[0]), (1, METER_WAIT));
        assert_eq!(exposure_barriers(ExposureMode::Full, "d511f57ab09c0a90").1, 0);
    }

    #[test]
    fn clear_format_maps_all_rtv_typeless_formats_and_rejects_non_rtv() {
        for (typeless, concrete) in [
            (1, 2),
            (9, 10),
            (15, 16),
            (23, 24),
            (27, 28),
            (33, 34),
            (39, 41),
            (48, 49),
            (53, 54),
            (60, 61),
            (90, 87),
            (92, 88),
        ] {
            assert_eq!(clear_format(typeless), Some(concrete), "typeless {typeless}");
            assert_eq!(clear_format(concrete), Some(concrete), "concrete {concrete}");
        }
        for non_rtv in [5, 19, 44, 70, 73, 76, 79, 82, 94, 97] {
            assert_eq!(clear_format(non_rtv), None, "non-rtv typeless {non_rtv}");
        }
    }

    #[test]
    fn clear_format_from_clear_value_accepts_concrete_color_and_rejects_typeless_depth_bc() {
        for ok in [2, 10, 16, 24, 26, 28, 29, 34, 41, 49, 54, 61, 87, 88, 91, 93, 115] {
            assert_eq!(clear_format_from_clear_value(ok), Some(ok), "concrete color {ok}");
        }
        for bad in [0, 1, 6, 9, 19, 20, 27, 40, 44, 45, 55, 70, 71, 77, 90, 97, 98, 103] {
            assert_eq!(clear_format_from_clear_value(bad), None, "rejected clear fmt {bad}");
        }
    }

    #[test]
    fn discard_zero_batches_sync_after_none_and_skip_split_barriers() {
        let mut layout_only = Texture {
            sync: [SYNC_NONE, SYNC_NONE],
            access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            resource: 0x3000usize as *mut core::ffi::c_void,
            sub: WHOLE,
            flags: BARRIER_FLAG_DISCARD,
        };
        let mut scratch = BatchScratch::new();
        zeroed_batch(&[layout_only], &[0], &mut scratch);
        assert_eq!(scratch.cleared, vec![0]);
        assert_eq!(scratch.then.len(), 1);
        assert_eq!(scratch.then[0].sync, [SYNC_RENDER_TARGET, SYNC_ALL]);
        assert_eq!(scratch.then[0].access, [ACCESS_RENDER_TARGET, ACCESS_COMMON]);

        let (there, back) = copied_batch(&[layout_only], &[0]);
        assert_eq!(there.len(), 1);
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].sync, [SYNC_COPY, SYNC_ALL]);
        assert_eq!(back[0].access, [ACCESS_COPY_DEST, ACCESS_COMMON]);

        // Split barrier begin (`SyncAfter == SYNC_SPLIT`) must NEVER be rewritten by zeroed/copied batches.
        layout_only.sync = [SYNC_NONE, SYNC_SPLIT];
        zeroed_batch(&[layout_only], &[0], &mut scratch);
        assert!(scratch.cleared.is_empty());
        assert!(scratch.then.is_empty());
        let (there, back) = copied_batch(&[layout_only], &[0]);
        assert!(there.is_empty());
        assert!(back.is_empty());
    }

    #[test]
    fn written_layout_and_taken_cover_compute_queue_write_layouts() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert!(written_layout(LAYOUT_COMPUTE_UNORDERED_ACCESS));
        assert!(written_layout(LAYOUT_COMPUTE_COPY_DEST));
        assert!(!written_layout(LAYOUT_COMPUTE_SHADER_RESOURCE));
        assert!(!written_layout(LAYOUT_COMPUTE_COPY_SOURCE));
        assert!(!written_layout(LAYOUT_COMPUTE_GENERIC_READ));
        // Compute-queue UAV discard classifies as Copied (not Written), matching direct UAV.
        assert_eq!(
            taken(
                [LAYOUT_UNDEFINED, LAYOUT_COMPUTE_UNORDERED_ACCESS],
                BARRIER_FLAG_DISCARD,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                28,
                1,
            ),
            Some(Taken::Copied)
        );
        // Compute-queue COPY_DEST discard classifies as Written.
        assert_eq!(
            taken(
                [LAYOUT_UNDEFINED, LAYOUT_COMPUTE_COPY_DEST],
                BARRIER_FLAG_DISCARD,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                28,
                1,
            ),
            Some(Taken::Written)
        );
    }
}
