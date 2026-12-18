//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`). The shim keeps separate pools by size and use,
//! and takes a piece back when the host destroys the texture placed in it
//! (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, flags: u32, heaps: *mut *mut c_void) -> HRESULT;
    #[cfg(test)]
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_texture_budgeted(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        may_grow: extern "C" fn(u64) -> i32,
        release_grow: extern "C" fn(),
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    // LarpCity PR #5691: heap compaction.
    fn larp_d3d12ma_where(heaps: *mut c_void, texture: *mut c_void, heap: *mut u64, taken: *mut u64, size: *mut u64);
    fn larp_d3d12ma_sparse(heaps: *mut c_void, most: u64, sparse: *mut u64, cap: u64, count: *mut u64, free: *mut u64);
    fn larp_d3d12ma_relocate(
        heaps: *mut c_void,
        device: *mut c_void,
        old: *mut c_void,
        state: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_set_over_budget(over: i32);
    fn larp_d3d12ma_trim_empty_stats(heaps: *mut c_void, freed_blocks: *mut u32) -> u64;
    #[cfg(test)]
    fn larp_d3d12ma_info_key_equal(a: *const D3D12_RESOURCE_DESC, b: *const D3D12_RESOURCE_DESC) -> i32;
}

/// `larp_d3d12ma_create`'s flags (`d3d12ma/shim.cpp`).
const INFO_CACHE: u32 = 1;
const NARROW_SEARCH: u32 = 2;
const BLOCK_RAMP: u32 = 4;
const RESIDENCY_TIERS: u32 = 8;

/// Whether the device's answers for a description are kept, and a
/// texture's bytes taken from its placing.
fn info_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXTURE_ALLOC_INFO_CACHE", "placed textures' allocation info asked once")
}

/// Whether the allocator's search of a heap looks only where a texture could fit.
fn narrow_search() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXHEAP_FAST_SEARCH", "placed textures' heap search narrowed")
}

fn block_ramp_for(value: Option<&std::ffi::OsStr>, small_vram: bool) -> bool {
    match value.and_then(|v| v.to_str()).map(str::trim) {
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no") =>
        {
            false
        }
        Some(v) if !v.is_empty() => true,
        _ => small_vram,
    }
}

/// Whether D3D12MA custom pools ramp block sizes from 1/8 up to the configured cap.
/// Defaults on for `<= 6656 MiB` adapters (`cardmem::is_small_vram()`), off otherwise;
/// `LARP_TEX_BLOCK_RAMP=1|0|on|off|true|false` always overrides.
fn block_ramp_with(small_vram: bool) -> bool {
    let on = block_ramp_for(std::env::var_os("LARP_TEX_BLOCK_RAMP").as_deref(), small_vram);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        if on {
            tracing::info!(
                small_vram,
                "placed textures: block size ramp-up enabled (LARP_TEX_BLOCK_RAMP)"
            );
        }
    });
    on
}

fn allocator_flags_for(info_cache: bool, narrow: bool, ramp: bool, residency_tiers: bool) -> u32 {
    u32::from(info_cache) * INFO_CACHE
        | u32::from(narrow) * NARROW_SEARCH
        | u32::from(ramp) * BLOCK_RAMP
        | u32::from(residency_tiers) * RESIDENCY_TIERS
}

fn allocator_flags_for_device(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    dedicated: u64,
) -> u32 {
    let tiers = crate::residency::tiers_enabled() && crate::residency::enabled_for_device(device);
    let small_vram = (dedicated != 0 && dedicated <= SMALL_VRAM_THRESHOLD) || crate::cardmem::is_small_vram();
    allocator_flags_for(info_cache(), narrow_search(), block_ramp_with(small_vram), tiers)
}

// Larger blocks amortize driver heap creation, but each size pool can
// retain an empty block and compaction waits for three top blocks of slack.
// The choice lasts for the run. Allow for a 10-12 GiB launch budget falling
// below 10 GiB while streaming (#871), even with ample room at startup.
const BLOCK: u64 = 64 << 20;
const BLOCK_COMPACT: u64 = 32 << 20;
const BLOCK_SMALL_VRAM: u64 = 16 << 20;
const BLOCK_STREAMING: u64 = 128 << 20;
const SMALL_VRAM_THRESHOLD: u64 = 6656 << 20;

fn select_block_size_for(
    override_mb: Option<&str>,
    figures: Option<crate::cardmem::Figures>,
    dedicated: u64,
) -> u64 {
    if let Some(raw) = override_mb
        && let Ok(mb) = raw.trim().parse::<u64>()
        && (8..=256).contains(&mb)
    {
        return mb << 20;
    }
    if dedicated != 0 && dedicated <= SMALL_VRAM_THRESHOLD {
        return BLOCK_SMALL_VRAM;
    }
    match figures {
        Some(f) if f.budget < 10 << 30 || f.target().saturating_sub(f.used) < 4 << 30 => {
            BLOCK_COMPACT
        }
        Some(f) if f.budget > 12 << 30 => BLOCK_STREAMING,
        _ => BLOCK,
    }
}

#[cfg(test)]
fn select_block_size(override_mb: Option<&str>, figures: Option<crate::cardmem::Figures>) -> u64 {
    select_block_size_for(override_mb, figures, 0)
}

/// The heap size of the pools now: the allocator's base block
/// (`Allocator::block`), or the default before the first texture.
/// (`crate::mips` `compact` sizes the stranded space by it.)
pub(crate) fn block() -> u64 {
    ALLOCATOR.get().map_or(BLOCK, |a| a.block)
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator {
    raw: *mut c_void,
    block: u64,
}
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Allocator> = OnceLock::new();
static ALLOCATOR_INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    if let Some(a) = ALLOCATOR.get() {
        return Some(a);
    }
    // Query budget before entering initialization to avoid any re-entrancy
    // through `cardmem::look() -> texheap::bytes()`.
    let override_mb = std::env::var("LARP_TEX_BLOCK_MB").ok();
    let block = select_block_size_for(override_mb.as_deref(), crate::cardmem::figures(), host.adapter_memory());
    let _guard = ALLOCATOR_INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = ALLOCATOR.get() {
        return Some(a);
    }
    // SAFETY: plain queries and object creation; the allocator holds the device
    // and adapter it is given. Transient failures are not latched (LarpCity #4950).
    let made = unsafe {
        (|| -> windows::core::Result<Allocator> {
            let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
            let mut allocator = std::ptr::null_mut();
            larp_d3d12ma_create(
                host.device.as_raw(),
                adapter.as_raw(),
                block,
                allocator_flags_for_device(&host.device, host.adapter_memory()),
                &mut allocator,
            )
            .ok()?;
            Ok(Allocator { raw: allocator, block })
        })()
    };
    match made {
        Ok(allocator) => {
            tracing::info!(
                "placed textures: host textures cut from D3D12 Memory Allocator's size-segregated pools \
                 (top block {} MiB)",
                block >> 20
            );
            let _ = ALLOCATOR.set(allocator);
            ALLOCATOR.get()
        }
        Err(e) => {
            tracing::error!(error = %e, "placed textures: no allocator for their host textures: will retry");
            None
        }
    }
}

static OVER_BUDGET: AtomicBool = AtomicBool::new(false);

thread_local! {
    static ACTIVE_GROW: Cell<Option<crate::cardmem::PlaceReservation>> = const { Cell::new(None) };
}

extern "C" fn may_grow_cb(bytes: u64) -> i32 {
    match crate::cardmem::reserve_grow(bytes) {
        Some(res) => {
            if let Some(prev) = ACTIVE_GROW.with(|slot| slot.replace(Some(res))) {
                crate::cardmem::release_place(prev);
            }
            1
        }
        None => 0,
    }
}

extern "C" fn release_grow_cb() {
    if let Some(res) = ACTIVE_GROW.with(Cell::take) {
        crate::cardmem::release_place(res);
    }
}

struct ActiveGrowGuard;

impl Drop for ActiveGrowGuard {
    fn drop(&mut self) {
        release_grow_cb();
    }
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let _grow_guard = ActiveGrowGuard;
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours. `may_grow_cb`
    // receives the destination pool's actual block size (`sizes[pool]`)
    // before `poolLock` is acquired, and `release_grow_cb` releases the
    // temporary reservation once `AllocateMemory` completes.
    let made = unsafe {
        larp_d3d12ma_texture_budgeted(
            allocator.raw,
            host.device.as_raw(),
            desc,
            state.0,
            may_grow_cb,
            release_grow_cb,
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    drop(_grow_guard);
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.raw, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The heap `texture` was placed in, as a number (never 0); `None` for a
/// texture with a heap of its own, or one not placed here.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn heap_of(texture: &ID3D12Resource) -> Option<u64> {
    let allocator = ALLOCATOR.get()?;
    let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run, the texture is the caller's
    // live reference; the out pointers are ours.
    unsafe { larp_d3d12ma_where(allocator.raw, texture.as_raw(), &mut heap, &mut taken, &mut size) };
    (heap != 0).then_some(heap)
}

/// The heaps of the pools for textures that are no targets that hold at
/// most `most_milli` thousandths of their size, those that hold least first
/// (at most `cap`), and the free bytes of the other heaps of those pools.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn sparse(most_milli: u64, cap: usize) -> Option<(Vec<u64>, u64)> {
    let allocator = ALLOCATOR.get()?;
    let mut heaps = vec![0u64; cap];
    let (mut count, mut free) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; `heaps` has room for `cap`
    // numbers; the out pointers are ours.
    unsafe { larp_d3d12ma_sparse(allocator.raw, most_milli, heaps.as_mut_ptr(), cap as u64, &mut count, &mut free) };
    heaps.truncate(count as usize);
    Some((heaps, free))
}

/// A texture like `old` (its description, in the copy-destination state),
/// placed in the free space of a heap that holds more than `old`'s heap: no
/// heap is made for it. `None` where there is no such room, or `old` was not
/// placed in a pool's heap. `old` is left as it is: the caller copies it into
/// the new texture and lets it go, and its heap empties with the last.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn relocate(host: &crate::host::Host, old: &ID3D12Resource) -> Option<(ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST;
    let allocator = ALLOCATOR.get()?;
    let mut texture = std::ptr::null_mut();
    let mut bytes = 0u64;
    // SAFETY: the allocator, the device and `old` are live; the out pointers
    // are ours.
    let made = unsafe {
        larp_d3d12ma_relocate(
            allocator.raw,
            host.device.as_raw(),
            old.as_raw(),
            D3D12_RESOURCE_STATE_COPY_DEST.0,
            &mut texture,
            &mut bytes,
        )
    };
    if made.is_err() || texture.is_null() {
        return None;
    }
    crate::made::at("texture moved to a fuller heap", bytes);
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// Whether the pools' heaps hold enough free space for their textures to be
/// moved together ([`sparse`], `crate::mips` `compact`): `heaps` bytes of
/// heaps, `taken` of them in pieces. Past [`COMPACT_SLACK_BLOCKS`] heaps'
/// worth and a quarter of the heaps, the free space is stranded in heaps
/// that hold a few textures each. With the card past its target
/// (`card_over`), the quarter is not waited for: the streaming pressure
/// thins textures then.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn compaction_wanted(heaps: u64, taken: u64, block: u64, card_over: bool) -> bool {
    compaction_wanted_for(heaps, taken, block, card_over, block != 0 && block <= BLOCK_SMALL_VRAM)
}

fn compaction_wanted_for(heaps: u64, taken: u64, block: u64, card_over: bool, small_vram: bool) -> bool {
    let free = heaps.saturating_sub(taken);
    let slack = if small_vram { COMPACT_SLACK_BLOCKS_SMALL } else { COMPACT_SLACK_BLOCKS };
    block != 0 && free >= block * slack && (card_over || free * 4 >= heaps)
}

/// [`compaction_wanted`]'s free space, in heaps. (LarpCity PR #5691.)
const COMPACT_SLACK_BLOCKS: u64 = 3;
/// Tighter compaction slack on `<= 6656 MiB` adapters (`cardmem::is_small_vram`).
const COMPACT_SLACK_BLOCKS_SMALL: u64 = 2;

/// Same pass, including allocated bytes for compaction.
pub(crate) fn block_usage() -> Option<[u64; 4]> {
    let allocator = ALLOCATOR.get()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.raw, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.raw, &mut all, &mut taken);
    }
    Some([count, pooled, all, taken])
}

/// Updates D3D12MA's over-budget empty-block trim flag (lock-free atomic store).
/// Returns `true` on the `false -> true` transition so the caller can trim
/// outside `cardmem::LOOK`.
pub(crate) fn set_over_budget(over: bool) -> bool {
    // SAFETY: plain atomic flag update in `d3d12ma/shim.cpp`.
    unsafe { larp_d3d12ma_set_over_budget(i32::from(over)) };
    let prev = OVER_BUDGET.swap(over, Ordering::Relaxed);
    over && !prev
}

/// Releases all empty retained texture-pool blocks above `MinBlockCount`.
/// Must be called outside `cardmem::LOOK`.
pub(crate) fn trim_empty() -> u64 {
    let Some(allocator) = ALLOCATOR.get() else {
        return 0;
    };
    let mut freed_blocks = 0u32;
    // SAFETY: the allocator lives for the duration of the process.
    let freed = unsafe { larp_d3d12ma_trim_empty_stats(allocator.raw, &mut freed_blocks) };
    if freed > 0 || freed_blocks > 0 {
        tracing::debug!(
            freed_blocks,
            freed_mb = freed >> 20,
            "texheap: trimmed empty blocks while over VRAM target"
        );
    }
    freed
}

/// Refreshes card-memory figures (which syncs D3D12MA's over-budget flag under
/// `cardmem::LOOK`) and releases empty retained texture-pool blocks whenever
/// card usage exceeds `target` (`f.used > f.target()`), or past `placement_cap`
/// on `<= 6656 MiB` adapters (`cardmem::is_small_vram`), or when Windows commit
/// headroom drops below 2 GiB (`LARP_COMMIT_PRESSURE`, default on).
pub(crate) fn trim_empty_if_over_target() -> u64 {
    const COMMIT_LOW_BYTES: u64 = 2 << 30;
    static COMMIT_TRIM: OnceLock<bool> = OnceLock::new();
    let commit_trim = *COMMIT_TRIM.get_or_init(|| {
        !std::env::var("LARP_COMMIT_PRESSURE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    });
    let small_vram = crate::cardmem::is_small_vram();
    let over = crate::cardmem::figures().is_some_and(|f| {
        (f.budget != 0 && f.used > f.target())
            || (small_vram && crate::cardmem::over_placement_cap(f))
    });
    let commit_tight = commit_trim
        && crate::host::available_commit_headroom().is_some_and(|avail| avail < COMMIT_LOW_BYTES);
    if !over && !commit_tight {
        return 0;
    }
    trim_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cache's key holds every field of a description: two that differ
    /// in any one are two keys.
    #[cfg(windows)]
    #[test]
    fn every_field_of_a_description_is_in_its_key() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let base = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 512,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let equal = |a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC| {
            // SAFETY: two whole descriptions.
            unsafe { larp_d3d12ma_info_key_equal(a, b) == 1 }
        };
        assert!(equal(&base, &base.clone()));
        let changes: [fn(&mut D3D12_RESOURCE_DESC); 11] = [
            |d| d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            |d| d.Alignment = 4096,
            |d| d.Width = 1024,
            |d| d.Height = 512,
            |d| d.DepthOrArraySize = 6,
            |d| d.MipLevels = 9,
            |d| d.Format = DXGI_FORMAT_R8G8B8A8_UNORM,
            |d| d.SampleDesc.Count = 4,
            |d| d.SampleDesc.Quality = 1,
            |d| d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            |d| d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut other = base;
            change(&mut other);
            assert!(!equal(&base, &other), "field {i}");
        }
    }

    // LarpCity PR #5691: heap compaction.
    #[test]
    fn compaction_waits_for_stranded_space() {
        const B: u64 = 32 << 20;
        // Full heaps, or one heap's worth free: nothing to gain.
        assert!(!super::compaction_wanted(20 * B, 20 * B, B, false));
        assert!(!super::compaction_wanted(20 * B, 19 * B, B, false));
        // A drive on a 6 GB card: 37 heaps holding 16 heaps' worth.
        assert!(super::compaction_wanted(37 * B, 16 * B, B, false));
        // Three heaps free of forty: under a quarter.
        assert!(!super::compaction_wanted(40 * B, 37 * B, B, false));
        // No heaps, or an allocator not made.
        assert!(!super::compaction_wanted(0, 0, B, false));
        assert!(!super::compaction_wanted(10 * B, 0, 0, false));
    }

    // LarpCity PR #5691: heap compaction.
    #[test]
    fn past_the_cards_target_the_slack_alone_decides() {
        const B: u64 = 32 << 20;
        // 31 heaps with 182 MB free: under a quarter, taken only when the card is over.
        let (heaps, taken) = (31 * B, 31 * B - (182 << 20));
        assert!(!super::compaction_wanted(heaps, taken, B, false));
        assert!(super::compaction_wanted(heaps, taken, B, true));
        // The allocator's own slack is never moved for on >= 8 GB cards.
        assert!(!super::compaction_wanted(40 * B, 38 * B, B, true));
        assert!(!super::compaction_wanted(10 * B, 0, 0, true));
        // On <= 6656 MiB adapters, slack lowers from 3 blocks to 2 blocks.
        assert!(super::compaction_wanted_for(40 * B, 38 * B, B, true, true));
        assert!(!super::compaction_wanted_for(40 * B, 39 * B, B, true, true));
    }

    unsafe extern "C" {
        fn larp_d3d12ma_fail_growths(count: i32);
    }

    /// The shim's counts of its heaps grow a map and a list, which throw where
    /// memory is short: the shim answers a failure and gives the allocator's
    /// piece back, and nothing is thrown across to Rust (which would end the
    /// process). On WARP, which every Windows has.
    /// (LarpCity PR #5691.)
    #[test]
    fn a_failed_growth_of_the_shims_counts_is_an_answer_and_gives_the_piece_back() {
        use windows::Win32::Foundation::E_OUTOFMEMORY;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
        // SAFETY: plain DXGI and D3D12 calls; the shim's on a device and
        // allocator made here, with pointers to live locals.
        unsafe {
            let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
                eprintln!("no WARP adapter: skipped");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no WARP device: skipped");
                return;
            }
            let device = device.expect("device");
            let mut heaps = std::ptr::null_mut();
            let flags = allocator_flags_for(info_cache(), narrow_search(), false, false);
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK_COMPACT, flags, &mut heaps).ok().expect("allocator");
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let place = |texture: &mut *mut c_void| {
                let (mut bytes, mut how, mut saved) = (0, 0, 0);
                larp_d3d12ma_texture(heaps, device.as_raw(), &desc, D3D12_RESOURCE_STATE_COMMON.0, 1, texture, &mut bytes, &mut how, &mut saved)
            };
            let taken = || {
                let (mut all, mut taken) = (0, 0);
                larp_d3d12ma_bytes(heaps, &mut all, &mut taken);
                taken
            };

            // Both tries (on 4 KiB, then at the default alignment) fail to count their piece.
            larp_d3d12ma_fail_growths(2);
            let mut texture = std::ptr::null_mut();
            assert_eq!(place(&mut texture), E_OUTOFMEMORY);
            assert!(texture.is_null());
            assert_eq!(taken(), 0, "the allocator's piece is given back");

            // And the shim works on: no lock is left taken, nothing is counted twice.
            larp_d3d12ma_fail_growths(0);
            place(&mut texture).ok().expect("placed once memory is there");
            let texture = ID3D12Resource::from_raw(texture);
            assert!(taken() > 0);

            // The sparse heaps' list cannot grow: none is found, nothing is free.
            let (mut sparse, mut count, mut free) = ([0u64; 4], 7, 7);
            larp_d3d12ma_fail_growths(1);
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!((count, free), (0, 0));
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!(count, 1, "the heap the texture is in, once the list can grow");

            drop(texture);
            assert_eq!(taken(), 0);
        }
    }

    #[test]
    fn streaming_blocks_require_budget_and_headroom() {
        const GIB: u64 = 1 << 30;
        let card = |budget, used| Some(crate::cardmem::Figures { budget, used, system: 16 * GIB });
        assert_eq!(select_block_size(None, None), BLOCK);
        assert_eq!(select_block_size(None, card(7 * GIB, GIB)), BLOCK_COMPACT);
        assert_eq!(select_block_size(None, card(10 * GIB - 1, 0)), BLOCK_COMPACT);
        assert_eq!(select_block_size(None, card(10 * GIB, 0)), BLOCK);
        assert_eq!(select_block_size(None, card(12 * GIB, 0)), BLOCK);
        assert_eq!(select_block_size(None, card(12 * GIB + 1, 0)), BLOCK_STREAMING);
        for (budget, expected) in [(11 * GIB, BLOCK), (16 * GIB, BLOCK_STREAMING)] {
            let used = card(budget, 0).unwrap().target() - 4 * GIB;
            assert_eq!(select_block_size(None, card(budget, used)), expected);
            assert_eq!(select_block_size(None, card(budget, used + 1)), BLOCK_COMPACT);
            assert_eq!(select_block_size(None, card(budget, budget + 1)), BLOCK_COMPACT);
        }
    }

    #[test]
    fn launch_block_allows_compaction_after_a_budget_drop() {
        // #871: the budget fell to 9864 MiB with 10195 MiB in use. The
        // original 128 MiB blocks left 375 MiB just below the slack gate.
        let launch = crate::cardmem::Figures {
            budget: 11175 << 20,
            system: 11175 << 20,
            used: 1295 << 20,
        };
        let block = select_block_size(None, Some(launch));
        assert_eq!(block, BLOCK);
        assert!(compaction_wanted(1408 << 20, 1033 << 20, block, true));
        assert!(!compaction_wanted(1408 << 20, 1033 << 20, BLOCK_STREAMING, true));
    }

    #[test]
    fn explicit_block_size_takes_precedence_over_budget() {
        let small = Some(crate::cardmem::Figures { budget: 5 << 30, used: 0, system: 16 << 30 });
        let roomy = Some(crate::cardmem::Figures { budget: 16 << 30, used: 0, system: 16 << 30 });
        assert_eq!(select_block_size(Some(" 8 "), roomy), 8 << 20);
        assert_eq!(select_block_size(Some("256"), small), 256 << 20);
        assert_eq!(select_block_size(Some("128"), None), BLOCK_STREAMING);
        assert_eq!(select_block_size(Some("auto"), None), BLOCK);
        assert_eq!(select_block_size(Some("7"), small), BLOCK_COMPACT);
        assert_eq!(select_block_size(Some("257"), roomy), BLOCK_STREAMING);
        // <= 6656 MiB adapters cap D3D12MA pool block size at 16 MiB; >= 8 GB stays unaffected.
        assert_eq!(select_block_size_for(None, small, 6 << 30), BLOCK_SMALL_VRAM);
        assert_eq!(select_block_size_for(None, small, SMALL_VRAM_THRESHOLD), BLOCK_SMALL_VRAM);
        assert_eq!(select_block_size_for(None, small, SMALL_VRAM_THRESHOLD + 1), BLOCK_COMPACT);
        assert_eq!(select_block_size_for(None, small, 8 << 30), BLOCK_COMPACT);
        assert_eq!(select_block_size_for(Some("32"), small, 6 << 30), BLOCK_COMPACT);
    }

    #[test]
    fn block_ramp_defaults_on_for_small_vram_and_honors_overrides() {
        use std::ffi::OsStr;
        assert!(block_ramp_for(None, true));
        assert!(!block_ramp_for(None, false));
        assert!(block_ramp_for(Some(OsStr::new("")), true));
        assert!(!block_ramp_for(Some(OsStr::new("  ")), false));
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!block_ramp_for(Some(OsStr::new(off)), true), "{off:?}");
            assert!(!block_ramp_for(Some(OsStr::new(off)), false), "{off:?}");
        }
        for on in ["1", "on", "ON", "true", "yes", " 1 "] {
            assert!(block_ramp_for(Some(OsStr::new(on)), true), "{on:?}");
            assert!(block_ramp_for(Some(OsStr::new(on)), false), "{on:?}");
        }
    }

    #[test]
    fn allocator_flags_encode_ramp_and_residency_tiers() {
        assert_eq!(allocator_flags_for(false, false, false, false), 0);
        assert_eq!(allocator_flags_for(true, false, false, false), INFO_CACHE);
        assert_eq!(allocator_flags_for(false, true, false, false), NARROW_SEARCH);
        assert_eq!(allocator_flags_for(false, false, true, false), BLOCK_RAMP);
        assert_eq!(allocator_flags_for(false, false, false, true), RESIDENCY_TIERS);
        assert_eq!(
            allocator_flags_for(true, true, true, true),
            INFO_CACHE | NARROW_SEARCH | BLOCK_RAMP | RESIDENCY_TIERS
        );
    }

    #[test]
    fn rt_ds_targets_split_into_small_and_large_subpools_and_stay_excluded_from_sparse() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
        // SAFETY: isolated WARP device and shim allocator with live locals.
        unsafe {
            let Ok(adapter) =
                CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
            else {
                eprintln!("no WARP adapter: skipped");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no WARP device: skipped");
                return;
            }
            let device = device.expect("device");
            let mut heaps = std::ptr::null_mut();
            let flags = allocator_flags_for(info_cache(), narrow_search(), false, false);
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK_COMPACT, flags, &mut heaps)
                .ok()
                .expect("allocator");
            let rt_desc = |w: u64, h: u32| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let make_rt = |desc: &D3D12_RESOURCE_DESC| {
                let mut texture = std::ptr::null_mut();
                let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
                larp_d3d12ma_texture(
                    heaps,
                    device.as_raw(),
                    desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET.0,
                    1,
                    &mut texture,
                    &mut bytes,
                    &mut how,
                    &mut saved,
                )
                .ok()
                .expect("placed RT");
                ID3D12Resource::from_raw(texture)
            };
            let small_rt = make_rt(&rt_desc(64, 64)); // <= 2 MiB -> pool 1 (8 MiB block)
            let large_rt = make_rt(&rt_desc(1024, 1024)); // 4 MiB (> 2 MiB) -> pool 5 (32 MiB block)
            let (mut sh, mut st, mut ss) = (0u64, 0u64, 0u64);
            let (mut lh, mut lt, mut ls) = (0u64, 0u64, 0u64);
            larp_d3d12ma_where(heaps, small_rt.as_raw(), &mut sh, &mut st, &mut ss);
            larp_d3d12ma_where(heaps, large_rt.as_raw(), &mut lh, &mut lt, &mut ls);
            assert_ne!(sh, 0);
            assert_ne!(lh, 0);
            assert_ne!(sh, lh, "small and large RT/DS must reside in distinct sub-pools");
            assert_eq!(ss, BLOCK_COMPACT / 4, "small RT/DS sub-pool uses 8 MiB on 32 MiB base");
            assert_eq!(ls, BLOCK_COMPACT, "large RT/DS sub-pool uses 32 MiB on 32 MiB base");
            assert!(st > 0 && lt > 0);
            let (mut sparse, mut count, mut free) = ([0u64; 4], 9u64, 9u64);
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!((count, free), (0, 0), "neither RT/DS sub-pool may be compacted");
            drop((small_rt, large_rt));
        }
    }

    #[test]
    fn block_ramp_stores_per_heap_block_size_for_where_and_sparse() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
        // SAFETY: isolated WARP device and shim allocator with live locals.
        unsafe {
            let Ok(adapter) =
                CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
            else {
                eprintln!("no WARP adapter: skipped");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no WARP device: skipped");
                return;
            }
            let device = device.expect("device");
            let mut heaps = std::ptr::null_mut();
            let flags = allocator_flags_for(false, false, true, false);
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK_COMPACT, flags, &mut heaps)
                .ok()
                .expect("allocator");
            // 512x512 RGBA8 = 1 MiB -> pool 0 (max block 16 MiB); with ramp-up D3D12MA allocates 2 MiB (1/8).
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let mut texture = std::ptr::null_mut();
            let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
            larp_d3d12ma_texture(
                heaps,
                device.as_raw(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON.0,
                1,
                &mut texture,
                &mut bytes,
                &mut how,
                &mut saved,
            )
            .ok()
            .expect("placed texture");
            let texture = ID3D12Resource::from_raw(texture);
            let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
            larp_d3d12ma_where(heaps, texture.as_raw(), &mut heap, &mut taken, &mut size);
            assert_ne!(heap, 0);
            assert_eq!(size, (BLOCK_COMPACT / 2) / 8, "ramp-up block ({size}) must start at 1/8 of pool max (2 MiB)");
            assert!(size >= bytes, "recorded block_size ({size}) must cover allocation ({bytes})");
            // Using actual `held.block_size` instead of pool max (16 MiB) produces the true
            // occupancy threshold; using pool max would falsely classify the ramped heap as sparse.
            let occ_milli = (taken * 1000).div_ceil(size);
            let pool_max_milli = (taken * 1000) / (BLOCK_COMPACT / 2);
            assert!(occ_milli > pool_max_milli);
            let (mut sparse, mut count, mut free) = ([0u64; 4], 9u64, 9u64);
            larp_d3d12ma_sparse(heaps, occ_milli.saturating_sub(1), sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!(count, 0, "sparse() must compare against held.block_size, not pool max size");
            larp_d3d12ma_sparse(heaps, occ_milli, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!(count, 1, "at exact occupancy threshold the ramped heap is included");
            drop(texture);
        }
    }
}
