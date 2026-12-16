//! Video-memory residency management:
//! 1. Asynchronous paging for committed, read-only textures (adapted from iPixzl/larp, a0267cf).
//! 2. Tiered WDDM residency priorities (`ID3D12Device1::SetResidencyPriority`,
//!    #1450 / #4650 / #3764).
//!
//! By default every D3D12 heap and committed resource receives
//! `D3D12_RESIDENCY_PRIORITY_NORMAL`. Tiered priorities are enabled by default
//! only on adapters reporting at least 7 GiB of dedicated VRAM (#3764), keeping
//! <= 6 GiB GPUs on WDDM defaults unless `LARP_RESIDENCY_PRIORITY=1` is set
//! (or `LARP_RESIDENCY_BY_CARD=0` disables the card-size guard).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{E_NOINTERFACE, E_NOTIMPL};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};
use windows::core::Interface;

// Committed read-only textures can be created before paging completes.
// Submitted lists wait on the GPU. A descriptor rewritten in place may
// already be visible to an earlier list, so its writer waits on the CPU.
// Placed resources stay under their heap's existing residency policy.

/// Maximum idle paging fences retained in [`Paging::free`].
const MAX_FREE_FENCES: usize = 32;

#[derive(Default)]
struct WaitedQueues {
    keys: [usize; 4],
    len: u8,
}

impl WaitedQueues {
    fn contains(&self, key: usize) -> bool {
        self.keys[..self.len as usize].contains(&key)
    }

    fn insert(&mut self, key: usize) {
        let len = self.len as usize;
        if len < self.keys.len() && !self.keys[..len].contains(&key) {
            self.keys[len] = key;
            self.len += 1;
        }
    }
}

struct PagingFence {
    fence: ID3D12Fence,
    value: u64,
}

/// Keep the resource alive until its fence signals. Record a wait only
/// once per queue, even across concurrent command list submissions.
struct Pending {
    resource: ID3D12Resource,
    fence: ID3D12Fence,
    value: u64,
    waited: WaitedQueues,
}

struct Paging {
    /// Fences whose last signal came, for the next enqueue (one fence per
    /// enqueue in flight: the paging queue need not signal them in order).
    free: Vec<PagingFence>,
    pending: Vec<Pending>,
}

// NeoVI owns one device for the lifetime of the process.
static DEVICE: OnceLock<Option<ID3D12Device3>> = OnceLock::new();
static PAGING: Mutex<Paging> = Mutex::new(Paging {
    free: Vec::new(),
    pending: Vec::new(),
});

/// Entries in [`Paging::pending`]: 0 lets [`gate`] and [`settle`] go by
/// without the lock.
static PENDING: AtomicU64 = AtomicU64::new(0);

/// Textures made resident asynchronously, enqueues refused, CPU waits in
/// [`settle`], queue waits put by [`gate`].
static ASYNC_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn paging() -> std::sync::MutexGuard<'static, Paging> {
    PAGING.lock().unwrap_or_else(|e| e.into_inner())
}

/// A resource created with CREATE_NOT_RESIDENT must be enqueued before
/// publication. Older drivers keep the resident creation path.
pub(crate) fn texture_heap_flag(device: &ID3D12Device) -> D3D12_HEAP_FLAGS {
    let paging = DEVICE.get_or_init(|| {
        if !crate::perf_flags::async_resident() {
            return None;
        }
        device
            .cast::<ID3D12Device3>()
            .map_err(|err| {
                tracing::info!(%err, "ID3D12Device3 unavailable, using synchronous texture residency");
            })
            .ok()
    });
    if paging.is_some() {
        D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

/// Hands `resource`, created not resident ([`texture_heap_flag`]), to the
/// paging queue. `false` where that was refused: the caller lets it go and
/// creates it resident, as before.
pub(crate) fn enqueue(device: &ID3D12Device, resource: &ID3D12Resource) -> bool {
    let Ok(pageable) = resource.cast::<ID3D12Pageable>() else {
        return false;
    };
    let Some(Some(paging_device)) = DEVICE.get() else {
        return false;
    };
    // Creation and enqueue can enter the driver. Keep them out of the lock
    // used by queue submission. The caller has yet to publish the texture.
    let (free, retired, excess_fences) = {
        let mut p = paging();
        let mut retired = Vec::new();
        let mut excess_fences = Vec::new();
        if p.free.is_empty() && !p.pending.is_empty() {
            prune(&mut p, &mut retired, &mut excess_fences);
        }
        (p.free.pop(), retired, excess_fences)
    };
    drop(retired);
    drop(excess_fences);
    let mut f = match free {
        Some(f) => f,
        // SAFETY: a plain creation.
        None => match unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(fence) => PagingFence { fence, value: 0 },
            Err(_) => {
                ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                return false;
            }
        },
    };
    let value = f.value + 1;
    // SAFETY: a live pageable of the device and a fence of ours, used by
    // this enqueue alone; the paging queue signals `value` once it is resident.
    let asked = unsafe { paging_device.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &[Some(pageable)], &f.fence, value) };
    let mut p = paging();
    if let Err(e) = asked {
        let excess = if p.free.len() < MAX_FREE_FENCES {
            p.free.push(f);
            None
        } else {
            Some(f)
        };
        drop(p);
        drop(excess);
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::info!(error = %e, "residency: EnqueueMakeResident refused; that texture made resident at its creation (said once)");
        }
        return false;
    }
    f.value = value;
    p.pending.push(Pending {
        resource: resource.clone(),
        fence: f.fence,
        value,
        waited: WaitedQueues::default(),
    });
    PENDING.store(p.pending.len() as u64, Ordering::Release);
    ASYNC_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    true
}

/// Takes the entries whose fence came out of the table, their fences back
/// for the next enqueues (capped at [`MAX_FREE_FENCES`]).
fn prune(
    p: &mut Paging,
    retired: &mut Vec<ID3D12Resource>,
    excess_fences: &mut Vec<ID3D12Fence>,
) {
    let mut i = 0;
    while i < p.pending.len() {
        // SAFETY: a plain query (`u64::MAX` once the device is removed).
        if unsafe { p.pending[i].fence.GetCompletedValue() } >= p.pending[i].value {
            let done = p.pending.swap_remove(i);
            retired.push(done.resource);
            if p.free.len() < MAX_FREE_FENCES {
                p.free.push(PagingFence {
                    fence: done.fence,
                    value: done.value,
                });
            } else {
                excess_fences.push(done.fence);
            }
        } else {
            i += 1;
        }
    }
    if p.free.len() > MAX_FREE_FENCES {
        excess_fences.extend(p.free.drain(MAX_FREE_FENCES..).map(|f| f.fence));
    }
    PENDING.store(p.pending.len() as u64, Ordering::Release);
}

/// Reclaims completed asynchronous paging entries and trims excess idle paging
/// fences, routing COM drops through `crate::host::retire` outside the paging lock.
pub(crate) fn prune_idle() {
    let mut retired = Vec::new();
    let mut excess_fences = Vec::new();
    {
        let mut p = paging();
        if !p.pending.is_empty() {
            prune(&mut p, &mut retired, &mut excess_fences);
        }
        if p.free.len() > MAX_FREE_FENCES {
            excess_fences.extend(p.free.drain(MAX_FREE_FENCES..).map(|f| f.fence));
        }
        if p.pending.is_empty() && p.pending.capacity() > 64 {
            p.pending.shrink_to_fit();
        }
    }
    for resource in retired {
        crate::host::retire(resource);
    }
    if !excess_fences.is_empty() {
        crate::host::retire(excess_fences);
    }
}

/// Submit a host command list batch behind pending texture paging work.
///
/// # Safety
/// The lists must be closed, valid for this queue, and their resources
/// kept alive until the GPU completes the batch.
pub(crate) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    gate(queue);
    // SAFETY: the caller meets ExecuteCommandLists' requirements.
    unsafe { queue.ExecuteCommandLists(lists) };
}

fn gate(queue: &ID3D12CommandQueue) {
    if PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut retired = Vec::new(); // Release COM references outside the paging lock.
    let mut excess_fences = Vec::new();
    let key = queue.as_raw() as usize;
    let mut p = paging();
    prune(&mut p, &mut retired, &mut excess_fences);
    let mut fallback: Option<Vec<(ID3D12Fence, u64)>> = None;
    for e in &mut p.pending {
        if e.waited.contains(key) {
            continue;
        }
        // SAFETY: our queue and a fence of ours.
        match unsafe { queue.Wait(&e.fence, e.value) } {
            Ok(()) => {
                e.waited.insert(key);
                ASYNC_COUNTS[3].fetch_add(1, Ordering::Relaxed);
            }
            Err(err) => {
                // Never submit a reference to memory that is still being paged in.
                fallback.get_or_insert_with(Vec::new).push((e.fence.clone(), e.value));
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!(error = %err, "residency: a queue could not be told to wait for a texture's residency (said once)");
                }
            }
        }
    }
    drop(p);
    drop(retired);
    drop(excess_fences);
    if let Some(fallback) = fallback {
        for (fence, value) in fallback {
            wait_for(&fence, value);
        }
    }
}

/// Before a view of `resource` is written where a list already sent may
/// read it: waits (on this thread) until the resource is resident, if its
/// residency is still pending.
pub(crate) fn settle(resource: &ID3D12Resource) {
    if PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut retired = Vec::new();
    let mut excess_fences = Vec::new();
    let key = resource.as_raw() as usize;
    let wait = {
        let mut p = paging();
        prune(&mut p, &mut retired, &mut excess_fences);
        p.pending
            .iter()
            .find(|e| e.resource.as_raw() as usize == key)
            .map(|e| (e.fence.clone(), e.value))
    };
    drop(retired);
    drop(excess_fences);
    if let Some((fence, value)) = wait {
        ASYNC_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        let _zone = larp_tracy::zone!("residency: a view waits for its texture");
        wait_for(&fence, value);
    }
}

fn wait_for(fence: &ID3D12Fence, value: u64) {
    // SAFETY: a null event waits synchronously. On failure, poll until
    // completion or device removal (GetCompletedValue returns u64::MAX).
    unsafe {
        if fence
            .SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
            .is_err()
        {
            while fence.GetCompletedValue() < value {
                std::thread::yield_now();
            }
        }
    }
}

/// For the line of `crate::made`: textures made resident asynchronously,
/// enqueues refused, views that waited, queue waits.
pub(crate) fn async_counts() -> [u64; 4] {
    ASYNC_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

// ============================================================================
// Tiered WDDM residency priorities (ID3D12Device1::SetResidencyPriority)
// ============================================================================

/// Midpoint between `D3D12_RESIDENCY_PRIORITY_NORMAL` (`0x7800_0000`) and
/// `D3D12_RESIDENCY_PRIORITY_HIGH` (`0xA001_0000`).
const PRIORITY_ELEVATED: D3D12_RESIDENCY_PRIORITY = D3D12_RESIDENCY_PRIORITY(0x9000_0000_u32 as i32);

/// Minimum dedicated VRAM (7 GiB) before tiered residency priorities engage
/// automatically (#3764): 6 GiB adapters can regress if hot render targets are
/// pinned above streamed textures and staging allocations.
const MIN_DEFAULT_DEDICATED_VRAM_BYTES: u64 = 7 * 1024 * 1024 * 1024;

/// Residency tier for a committed resource or `ID3D12Heap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Priority {
    /// Render targets, depth-stencil buffers, frame-gen/sharpening surfaces,
    /// alias-pool heaps, and card-local buffer heaps (`D3D12_RESIDENCY_PRIORITY_HIGH`).
    Critical,
    /// Shader-writable UAV textures, card UAV buffers, and CPU-visible VRAM
    /// buffers (strictly above WDDM `NORMAL`, below `Critical`).
    Elevated,
    /// System-memory upload, read-back, and shared staging allocations
    /// (`D3D12_RESIDENCY_PRIORITY_LOW`).
    Low,
}

impl Priority {
    #[inline]
    pub(crate) const fn raw(self) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Self::Critical => D3D12_RESIDENCY_PRIORITY_HIGH,
            Self::Elevated => PRIORITY_ELEVATED,
            Self::Low => D3D12_RESIDENCY_PRIORITY_LOW,
        }
    }

    #[inline]
    const fn bucket(self) -> usize {
        match self {
            Self::Critical => 0,
            Self::Elevated => 1,
            Self::Low => 2,
        }
    }
}

/// Applied residency priority calls by tier (`[Critical, Elevated, Low]`) plus failures.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Cleared once if the runtime reports `ID3D12Device1` / `SetResidencyPriority` unsupported.
static SUPPORTED: AtomicBool = AtomicBool::new(true);

/// Parses an env override where unset or blank means `None` (fall back to policy),
/// explicit off words (`0`/`off`/`false`/`no`) return `Some(false)`, and `1`/`on`/`true`/`yes`
/// (or unrecognized non-empty values, with a warning) return `Some(true)`.
fn flag_setting(name: &str, value: Option<&std::ffi::OsStr>) -> Option<bool> {
    let raw = value?;
    let lossy = raw.to_string_lossy();
    let trimmed = lossy.trim();
    if trimmed.is_empty() {
        return None;
    }
    if matches!(trimmed.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes") {
        Some(true)
    } else if matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
        Some(false)
    } else {
        tracing::warn!("{name}: {raw:?} is not a switch word, read as on; use 1 or 0");
        Some(true)
    }
}

#[inline]
fn by_card_guard() -> bool {
    static BY_CARD: OnceLock<bool> = OnceLock::new();
    *BY_CARD.get_or_init(|| {
        flag_setting("LARP_RESIDENCY_BY_CARD", std::env::var_os("LARP_RESIDENCY_BY_CARD").as_deref())
            .unwrap_or(true)
    })
}

#[inline]
const fn default_enabled_for_dedicated_vram(dedicated_vram_bytes: u64) -> bool {
    dedicated_vram_bytes >= MIN_DEFAULT_DEDICATED_VRAM_BYTES
}

#[inline]
fn enabled_for_dedicated_vram(
    dedicated_vram_bytes: u64,
    priority_override: Option<bool>,
    by_card: bool,
) -> bool {
    match priority_override {
        Some(forced) => forced,
        None if !by_card => true,
        None => default_enabled_for_dedicated_vram(dedicated_vram_bytes),
    }
}

fn adapter_dedicated_vram(device: &ID3D12Device) -> Option<u64> {
    // SAFETY: `GetAdapterLuid` is a plain getter on a live `ID3D12Device`.
    let luid = unsafe { device.GetAdapterLuid() };
    // SAFETY: plain DXGI queries for the adapter backing `device`.
    let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok()?;
    let adapter: IDXGIAdapter1 = unsafe { factory.EnumAdapterByLuid(luid) }.ok()?;
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    Some(desc.DedicatedVideoMemory as u64)
}

fn cached_dedicated_vram(device: Option<&ID3D12Device>) -> Option<u64> {
    static VRAM: OnceLock<u64> = OnceLock::new();
    if let Some(&bytes) = VRAM.get() {
        return Some(bytes);
    }
    let dev = device?;
    let bytes = adapter_dedicated_vram(dev)?;
    Some(*VRAM.get_or_init(|| bytes))
}

fn enabled_for(device: Option<&ID3D12Device>) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }

    let priority_override =
        flag_setting("LARP_RESIDENCY_PRIORITY", std::env::var_os("LARP_RESIDENCY_PRIORITY").as_deref());
    let by_card = by_card_guard();

    // Without an explicit env override or `LARP_RESIDENCY_BY_CARD=0`, wait until we
    // have a device (or cached VRAM figure) before locking in the decision so early
    // calls do not permanently cache `false`.
    let vram = cached_dedicated_vram(device);
    let Some(dedicated_vram_bytes) = vram else {
        return match priority_override {
            Some(forced) => *ON.get_or_init(|| {
                tracing::info!(
                    on = forced,
                    override_setting = ?priority_override,
                    by_card,
                    "residency: WDDM tiered residency priorities (LARP_RESIDENCY_PRIORITY)"
                );
                forced
            }),
            None if !by_card => *ON.get_or_init(|| {
                tracing::info!(
                    on = true,
                    by_card,
                    "residency: WDDM tiered residency priorities enabled (LARP_RESIDENCY_BY_CARD=0)"
                );
                true
            }),
            None => false,
        };
    };

    let on = enabled_for_dedicated_vram(dedicated_vram_bytes, priority_override, by_card);
    *ON.get_or_init(|| {
        tracing::info!(
            on,
            dedicated_vram_mib = dedicated_vram_bytes / (1024 * 1024),
            by_card,
            override_setting = ?priority_override,
            "residency: WDDM tiered residency priorities (LARP_RESIDENCY_PRIORITY)"
        );
        on
    })
}

/// Whether WDDM residency priority tagging is active (default on at 7 GiB+
/// reported dedicated VRAM when `LARP_RESIDENCY_BY_CARD` is unset/`1`;
/// override with `LARP_RESIDENCY_PRIORITY=1|0`).
#[inline]
#[allow(dead_code)]
pub(crate) fn enabled() -> bool {
    enabled_for(None)
}

/// Checks whether tiered residency tagging is allowed for `device` (honoring
/// `LARP_RESIDENCY_PRIORITY` and the `<7 GiB` guard).
#[inline]
pub(crate) fn enabled_for_device(device: &ID3D12Device) -> bool {
    enabled_for(Some(device))
}

/// Whether opt-in heap residency tier tagging (`LARP_RESIDENCY_TIERS=1`) is
/// enabled for `placedrt`, `heaps`, `ownedslab`, and D3D12MA RT/DS pools.
/// Defaults to `false` until hardware A/B validation completes.
#[inline]
pub(crate) fn tiers_enabled() -> bool {
    static TIERS: OnceLock<bool> = OnceLock::new();
    *TIERS.get_or_init(|| {
        let on = flag_setting(
            "LARP_RESIDENCY_TIERS",
            std::env::var_os("LARP_RESIDENCY_TIERS").as_deref(),
        )
        .unwrap_or(false);
        if on {
            tracing::info!(
                on,
                "residency: opt-in tiered heap priorities enabled (LARP_RESIDENCY_TIERS)"
            );
        }
        on
    })
}

/// Sets the WDDM residency priority of an `ID3D12Heap` only when opt-in
/// `LARP_RESIDENCY_TIERS=1` is active (and `enabled_for_device(device)` allows it).
#[inline]
pub(crate) fn set_heap_tiered(device: &ID3D12Device, heap: &ID3D12Heap, priority: Priority) {
    if !tiers_enabled() {
        return;
    }
    set_heap(device, heap, priority);
}

/// Whether the shared alias pool's heaps (`crate::poolheap`) are tagged
/// [`Priority::Critical`] (`LARP_RESIDENCY_ALIAS_POOL`, default on when
/// tiered residency is active; `0` turns it off).
#[allow(dead_code)]
pub(crate) fn alias_pool_for(device: &ID3D12Device) -> bool {
    static ALIAS_SWITCH: OnceLock<bool> = OnceLock::new();
    let switch_on = *ALIAS_SWITCH.get_or_init(|| {
        let on = flag_setting(
            "LARP_RESIDENCY_ALIAS_POOL",
            std::env::var_os("LARP_RESIDENCY_ALIAS_POOL").as_deref(),
        )
        .unwrap_or(true);
        tracing::info!(
            on,
            "residency: the shared alias pool's heaps at render-target priority (LARP_RESIDENCY_ALIAS_POOL)"
        );
        on
    });
    enabled_for(Some(device)) && switch_on
}

/// Variant of [`alias_pool_for`] checking the already-resolved residency state.
#[allow(dead_code)]
pub(crate) fn alias_pool() -> bool {
    static ALIAS_SWITCH: OnceLock<bool> = OnceLock::new();
    let switch_on = *ALIAS_SWITCH.get_or_init(|| {
        flag_setting(
            "LARP_RESIDENCY_ALIAS_POOL",
            std::env::var_os("LARP_RESIDENCY_ALIAS_POOL").as_deref(),
        )
        .unwrap_or(true)
    });
    enabled() && switch_on
}

/// Classifies a committed texture's `D3D12_RESOURCE_FLAGS` bitmask into a
/// residency tier, or `None` to leave read-only/streamed textures at WDDM's
/// default `NORMAL` priority.
///
/// Bit definitions match `D3D12_RESOURCE_FLAGS`:
/// `0x1` = `ALLOW_RENDER_TARGET`, `0x2` = `ALLOW_DEPTH_STENCIL`,
/// `0x4` = `ALLOW_UNORDERED_ACCESS`.
#[inline]
#[allow(dead_code)]
pub(crate) const fn for_texture_flags(flags: u32) -> Option<Priority> {
    const ALLOW_RENDER_TARGET: u32 = 1;
    const ALLOW_DEPTH_STENCIL: u32 = 2;
    const ALLOW_UNORDERED_ACCESS: u32 = 4;
    if flags & (ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL) != 0 {
        Some(Priority::Critical)
    } else if flags & ALLOW_UNORDERED_ACCESS != 0 {
        Some(Priority::Elevated)
    } else {
        None
    }
}

/// Sets the WDDM residency priority of a **committed** `ID3D12Resource`.
///
/// Must not be called on placed resources (call [`set_heap`] on their owning
/// `ID3D12Heap` instead).
#[allow(dead_code)]
pub(crate) fn set_resource(device: &ID3D12Device, resource: &ID3D12Resource, priority: Priority) {
    if !enabled_for(Some(device)) || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

/// Sets the WDDM residency priority of an `ID3D12Heap` (covering all resources
/// placed inside it).
pub(crate) fn set_heap(device: &ID3D12Device, heap: &ID3D12Heap, priority: Priority) {
    if !enabled_for(Some(device)) || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(pageable) = heap.cast::<ID3D12Pageable>() {
        set_pageable(device, &pageable, priority);
    }
}

fn set_pageable(device: &ID3D12Device, pageable: &ID3D12Pageable, priority: Priority) {
    let Ok(device1) = device.cast::<ID3D12Device1>() else {
        if SUPPORTED.swap(false, Ordering::Relaxed) {
            tracing::info!("residency: ID3D12Device1 unavailable; leaving default residency priorities");
        }
        return;
    };
    let objects = [Some(pageable.clone())];
    let priorities = [priority.raw()];
    // SAFETY: `objects` and `priorities` are valid 1-element arrays backed by a live pageable.
    let result = unsafe { device1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) };
    match result {
        Ok(()) => {
            COUNTS[priority.bucket()].fetch_add(1, Ordering::Relaxed);
        }
        Err(e) if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE => {
            if SUPPORTED.swap(false, Ordering::Relaxed) {
                tracing::info!(error = %e, "residency: SetResidencyPriority unsupported; leaving default priorities");
            }
        }
        Err(e) => {
            COUNTS[3].fetch_add(1, Ordering::Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %e, ?priority, "residency: SetResidencyPriority failed (said once)");
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn counts() -> [u64; 4] {
    [
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        COUNTS[2].load(Ordering::Relaxed),
        COUNTS[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_NONE,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW,
        D3D12_RESIDENCY_PRIORITY_MAXIMUM, D3D12_RESIDENCY_PRIORITY_MINIMUM,
        D3D12_RESIDENCY_PRIORITY_NORMAL, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12CreateDevice,
        ID3D12Device, ID3D12Heap, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    use super::{
        Priority, counts, enabled_for_dedicated_vram, flag_setting, for_texture_flags, set_heap,
        set_resource,
    };

    #[test]
    fn waited_queues_tracks_four_inline_without_duplicates() {
        let mut waited = super::WaitedQueues::default();
        for key in [10, 20, 10, 30, 40] {
            waited.insert(key);
        }
        assert_eq!(waited.len, 4);
        assert!(waited.contains(10) && waited.contains(20) && waited.contains(30) && waited.contains(40));
        waited.insert(50);
        assert_eq!(waited.len, 4);
        assert!(!waited.contains(50));
    }

    #[test]
    fn env_flag_parses_explicit_overrides() {
        assert_eq!(flag_setting("LARP_RESIDENCY_PRIORITY", None), None);
        assert_eq!(flag_setting("LARP_RESIDENCY_PRIORITY", Some(OsStr::new(""))), None);
        assert_eq!(flag_setting("LARP_RESIDENCY_PRIORITY", Some(OsStr::new("   "))), None);
        assert_eq!(flag_setting("LARP_RESIDENCY_PRIORITY", Some(OsStr::new("1"))), Some(true));
        assert_eq!(flag_setting("LARP_RESIDENCY_PRIORITY", Some(OsStr::new("on"))), Some(true));
        assert_eq!(flag_setting("LARP_RESIDENCY_PRIORITY", Some(OsStr::new("true"))), Some(true));
        assert_eq!(flag_setting("LARP_RESIDENCY_PRIORITY", Some(OsStr::new("Yes"))), Some(true));
        for off in [
            "0", "off", "OFF", "false", "FALSE", "no", "NO", " 0 ", "off\r\n", "\tfalse ",
        ] {
            assert_eq!(
                flag_setting("LARP_RESIDENCY_PRIORITY", Some(OsStr::new(off))),
                Some(false),
                "{off:?} should disable residency priorities"
            );
        }
    }

    #[test]
    fn low_vram_guard_disables_under_7_gib_unless_forced_or_by_card_off() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        // Default (`LARP_RESIDENCY_BY_CARD` unset / 1): < 7 GiB disabled, >= 7 GiB enabled.
        assert!(!enabled_for_dedicated_vram(0, None, true));
        assert!(!enabled_for_dedicated_vram(6 * GIB, None, true));
        assert!(!enabled_for_dedicated_vram(7 * GIB - 1, None, true));
        assert!(enabled_for_dedicated_vram(7 * GIB, None, true));
        assert!(enabled_for_dedicated_vram(7_956 * MIB, None, true));
        assert!(enabled_for_dedicated_vram(8 * GIB, None, true));
        assert!(enabled_for_dedicated_vram(12 * GIB, None, true));
        // Explicit `LARP_RESIDENCY_PRIORITY` overrides always win.
        assert!(enabled_for_dedicated_vram(6 * GIB, Some(true), true));
        assert!(!enabled_for_dedicated_vram(12 * GIB, Some(false), true));
        // `LARP_RESIDENCY_BY_CARD=0` lifts the < 7 GiB guard unless `LARP_RESIDENCY_PRIORITY=0`.
        assert!(enabled_for_dedicated_vram(6 * GIB, None, false));
        assert!(enabled_for_dedicated_vram(0, None, false));
        assert!(!enabled_for_dedicated_vram(6 * GIB, Some(false), false));
    }

    #[test]
    fn alias_pool_switch_is_on_unless_turned_off() {
        assert!(flag_setting("LARP_RESIDENCY_ALIAS_POOL", None).unwrap_or(true));
        for on in ["", "   ", "1", "on", "ON", "true", "Yes", " 1 ", "on\r\n"] {
            assert!(
                flag_setting("LARP_RESIDENCY_ALIAS_POOL", Some(OsStr::new(on))).unwrap_or(true),
                "{on:?} should keep the alias pool's priority"
            );
        }
        for off in ["0", "off", "OFF", "false", "no", " 0 ", "0\r\n"] {
            assert!(
                !flag_setting("LARP_RESIDENCY_ALIAS_POOL", Some(OsStr::new(off))).unwrap_or(true),
                "{off:?} should leave the alias pool's priority alone"
            );
        }
    }

    #[test]
    fn residency_tiers_switch_is_opt_in_and_parses_overrides() {
        assert!(!flag_setting("LARP_RESIDENCY_TIERS", None).unwrap_or(false));
        for off in ["", "   ", "0", "off", "OFF", "false", "no", " 0 "] {
            assert!(
                !flag_setting("LARP_RESIDENCY_TIERS", Some(OsStr::new(off))).unwrap_or(false),
                "{off:?} should leave residency tiers disabled"
            );
        }
        for on in ["1", "on", "ON", "true", "Yes", " 1 "] {
            assert!(
                flag_setting("LARP_RESIDENCY_TIERS", Some(OsStr::new(on))).unwrap_or(false),
                "{on:?} should enable residency tiers"
            );
        }
    }

    #[test]
    fn priority_ordering_stays_within_d3d12_guaranteed_range() {
        let min = D3D12_RESIDENCY_PRIORITY_MINIMUM.0 as u32;
        let low = Priority::Low.raw().0 as u32;
        let normal = D3D12_RESIDENCY_PRIORITY_NORMAL.0 as u32;
        let elevated = Priority::Elevated.raw().0 as u32;
        let critical = Priority::Critical.raw().0 as u32;
        let max = D3D12_RESIDENCY_PRIORITY_MAXIMUM.0 as u32;

        assert_eq!(low, D3D12_RESIDENCY_PRIORITY_LOW.0 as u32);
        assert_eq!(critical, D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32);
        assert!(min < low);
        assert!(low < normal);
        assert!(normal < elevated);
        assert!(elevated < critical);
        assert!(critical < max);
    }

    #[test]
    fn texture_flags_classify_targets_uavs_and_read_only_textures() {
        // Plain read-only / streamed texture -> untouched WDDM NORMAL.
        assert_eq!(for_texture_flags(0), None);
        // Deny-shader-resource (0x8) without RT/DS/UAV -> untouched NORMAL.
        assert_eq!(for_texture_flags(0x8), None);
        // Render target, depth-stencil, or combined with UAV -> Critical.
        assert_eq!(for_texture_flags(0x1), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x2), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x1 | 0x4), Some(Priority::Critical));
        assert_eq!(for_texture_flags(0x2 | 0x4), Some(Priority::Critical));
        // Compute UAV-only texture -> Elevated.
        assert_eq!(for_texture_flags(0x4), Some(Priority::Elevated));
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn set_residency_priority_succeeds_for_all_tiers_on_hardware() {
        // SAFETY: this ignored hardware test is run in isolation; force the
        // opt-in so it still exercises SetResidencyPriority on low-VRAM hosts.
        unsafe { std::env::set_var("LARP_RESIDENCY_PRIORITY", "1") };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }
            .expect("D3D12CreateDevice failed");
        let device = device.expect("D3D12 device missing");

        let before = counts();

        // 1. Committed DEFAULT UAV buffer -> Elevated.
        let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let uav_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 65536,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut uav_buf: Option<ID3D12Resource> = None;
        // SAFETY: plain committed buffer creation.
        unsafe {
            device.CreateCommittedResource(
                &default_heap,
                D3D12_HEAP_FLAG_NONE,
                &uav_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut uav_buf,
            )
        }
        .expect("CreateCommittedResource (default) failed");
        set_resource(&device, uav_buf.as_ref().unwrap(), Priority::Elevated);

        // 2. Committed UPLOAD buffer -> Low.
        let upload_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let upload_desc = D3D12_RESOURCE_DESC { Flags: Default::default(), ..uav_desc };
        let mut upload_buf: Option<ID3D12Resource> = None;
        // SAFETY: plain committed upload buffer creation.
        unsafe {
            device.CreateCommittedResource(
                &upload_heap,
                D3D12_HEAP_FLAG_NONE,
                &upload_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut upload_buf,
            )
        }
        .expect("CreateCommittedResource (upload) failed");
        set_resource(&device, upload_buf.as_ref().unwrap(), Priority::Low);

        // 3. Card ID3D12Heap -> Critical.
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 65536,
            Properties: default_heap,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut card_heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation.
        unsafe { device.CreateHeap(&heap_desc, &mut card_heap) }.expect("CreateHeap failed");
        set_heap(&device, card_heap.as_ref().unwrap(), Priority::Critical);

        let after = counts();
        assert_eq!(after[0] - before[0], 1, "Critical heap priority should succeed");
        assert_eq!(after[1] - before[1], 1, "Elevated resource priority should succeed");
        assert_eq!(after[2] - before[2], 1, "Low resource priority should succeed");
        assert_eq!(after[3] - before[3], 0, "no SetResidencyPriority errors expected");
    }
}
