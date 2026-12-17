use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| {
            v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
                && !v.eq_ignore_ascii_case("no")
        })
}

fn enabled_with(var: &str, read: impl FnOnce(&str) -> Option<std::ffi::OsString>) -> bool {
    flag_on(read(var).as_deref())
}

fn enabled(var: &str) -> bool {
    let on = enabled_with(var, |k| std::env::var_os(k));
    tracing::info!(on, "perf: {var}");
    on
}

pub(crate) fn release_held() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| enabled("LARP_OPT_RELEASE_HELD"))
}

pub(crate) fn view_mirror() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| enabled("LARP_OPT_VIEW_MIRROR"))
}

// Streaming bursts can touch several thousand descriptors in one drain.
// Allocate the padded locks directly on the heap (up to 1 MiB for 16,384 stripes).
#[repr(align(64))]
struct Stripe(Mutex<()>);

pub(crate) struct Striped {
    locks: Box<[Stripe]>,
    stripes: crate::descriptor::host::stripes::Stripes,
    keys: Box<[AtomicU64]>,
}

/// The record keys of a host heap. All changes to a slot go through its
/// guard, which also protects the D3D12 descriptor and its registry state.
pub(crate) enum Made {
    Single(Mutex<Vec<u64>>),
    Striped(Box<Striped>),
}

pub(crate) enum MadeSlot<'a> {
    Single(MutexGuard<'a, Vec<u64>>, usize),
    Striped {
        _lock: MutexGuard<'a, ()>,
        key: &'a AtomicU64,
    },
}

impl Made {
    #[cfg(test)]
    pub(crate) fn new(count: usize) -> Self {
        Self::new_with_stripes(count, crate::descriptor::host::stripes::Stripes::new(count, 2))
    }

    pub(crate) fn new_with_stripes(
        count: usize,
        stripes: crate::descriptor::host::stripes::Stripes,
    ) -> Self {
        // Zooming rewrites thousands of texture views while the submission
        // thread drains earlier writes. Serialize by slot, so an unrelated
        // view cannot block the whole heap. Keep the old path for A/B tests.
        static STRIPED: OnceLock<bool> = OnceLock::new();
        let striped = *STRIPED.get_or_init(|| enabled("LARP_VIEW_STRIPES"));
        Self::with_stripes(count, striped, stripes)
    }

    fn with_stripes(
        count: usize,
        striped: bool,
        stripes: crate::descriptor::host::stripes::Stripes,
    ) -> Self {
        if striped {
            Self::Striped(Box::new(Striped {
                locks: (0..stripes.len()).map(|_| Stripe(Mutex::new(()))).collect(),
                stripes,
                keys: (0..count).map(|_| AtomicU64::new(0)).collect(),
            }))
        } else {
            Self::Single(Mutex::new(vec![0; count]))
        }
    }

    pub(crate) fn lock(&self, index: u32) -> MadeSlot<'_> {
        let slot = index as usize;
        match self {
            Self::Single(keys) => MadeSlot::Single(lock(keys), slot),
            Self::Striped(table) => MadeSlot::Striped {
                _lock: lock(&table.locks[table.stripes.at(index)].0),
                key: &table.keys[slot],
            },
        }
    }

    pub(crate) fn try_lock(&self, index: u32) -> Option<MadeSlot<'_>> {
        let slot = index as usize;
        match self {
            Self::Single(keys) => Some(MadeSlot::Single(try_lock(keys)?, slot)),
            Self::Striped(table) => Some(MadeSlot::Striped {
                _lock: try_lock(&table.locks[table.stripes.at(index)].0)?,
                key: &table.keys[slot],
            }),
        }
    }
}

impl MadeSlot<'_> {
    pub(crate) fn get(&self) -> u64 {
        match self {
            Self::Single(keys, index) => keys[*index],
            Self::Striped { key, .. } => key.load(Relaxed),
        }
    }

    pub(crate) fn set(&mut self, value: u64) {
        match self {
            Self::Single(keys, index) => keys[*index] = value,
            Self::Striped { key, .. } => key.store(value, Relaxed),
        }
    }
}

#[cfg(test)]
mod made_tests {
    use super::Made;
    use crate::descriptor::host::stripes::Stripes;

    #[test]
    fn unrelated_slots_can_progress_without_exposing_a_write_in_flight() {
        let made = Made::with_stripes(129, true, Stripes::new(129, 0));
        let mut first = made.lock(0);
        first.set(0x1234_5678_9abc_def0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(made.try_lock(0).is_none());
                assert!(made.try_lock(64).is_none());
                made.try_lock(1).expect("independent slot").set(123);
            });
        });
        drop(first);
        made.lock(64).set(456);
        assert_eq!(made.lock(0).get(), 0x1234_5678_9abc_def0);
        assert_eq!(made.lock(1).get(), 123);
        assert_eq!(made.lock(64).get(), 456);
    }

    #[test]
    fn single_lock_still_serializes_slots_and_preserves_keys() {
        let made = Made::with_stripes(2, false, Stripes::new(2, 2));
        let mut first = made.lock(0);
        first.set(42);
        std::thread::scope(|scope| {
            scope.spawn(|| assert!(made.try_lock(1).is_none()));
        });
        drop(first);
        assert_eq!(made.lock(0).get(), 42);
        assert_eq!(made.lock(1).get(), 0);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// State shared by the slot locks. A buffer word can contain bits from
/// several stripes, so membership changes are atomic.
pub(crate) struct Mirror {
    strides: Box<[AtomicU32]>,
    buffers: Box<[AtomicU64]>,
}

impl Mirror {
    pub(crate) fn new(words: usize, slots: usize) -> Option<Box<Self>> {
        Self::new_if(view_mirror(), words, slots)
    }

    fn new_if(enabled: bool, words: usize, slots: usize) -> Option<Box<Self>> {
        enabled.then(|| Box::new(Self::allocate(words, slots)))
    }

    pub(crate) fn allocate(words: usize, slots: usize) -> Self {
        Self {
            strides: (0..words).map(|_| AtomicU32::new(0)).collect(),
            buffers: (0..slots.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Only the slot's holder writes its word, both here and in the WC mapping.
    pub(crate) fn stride_changes(&self, index: u32, value: u32) -> bool {
        let cached = &self.strides[index as usize];
        if cached.load(Relaxed) == value {
            return false;
        }
        cached.store(value, Relaxed);
        true
    }

    pub(crate) fn is_buffer(&self, index: u32) -> bool {
        self.buffers[index as usize / 64].load(Relaxed) & (1 << (index % 64)) != 0
    }

    pub(crate) fn set_buffer(&self, index: u32, on: bool) {
        let word = &self.buffers[index as usize / 64];
        let bit = 1 << (index % 64);
        if on {
            word.fetch_or(bit, Relaxed);
        } else {
            word.fetch_and(!bit, Relaxed);
        }
    }
}

const MOST_OBJECTS: usize = 16_384;
const MOST_BYTES: u64 = 64 << 20;
const SLICE: usize = 256;

pub(crate) struct Reaped {
    resource: ID3D12Resource,
    bytes: u64,
}
// SAFETY: D3D12 resources are free-threaded. The worker drops these references.
unsafe impl Send for Reaped {}

/// Any fence-complete / idle GPU object (command lists, allocators, scratch
/// buffers, query chunks) whose COM teardown should run on `larp-reaper`
/// rather than blocking `submit: sweep` or `relay: land flights`.
struct ReapedAny(Box<dyn std::any::Any>);
// SAFETY: Same contract as `host::Retired` — D3D12 COM objects are
// free-threaded and safe to Release() on the reaper thread once idle/complete.
unsafe impl Send for ReapedAny {}

struct Backlog {
    pending: VecDeque<Reaped>,
    pending_any: VecDeque<ReapedAny>,
    objects: usize,
    bytes: u64,
}

static BACKLOG: Mutex<Backlog> = Mutex::new(Backlog {
    pending: VecDeque::new(),
    pending_any: VecDeque::new(),
    objects: 0,
    bytes: 0,
});
static WAKE: Condvar = Condvar::new();

enum FormatSize {
    Texel(u64),
    Block4x4(u64),
}

fn format_size(format: DXGI_FORMAT) -> FormatSize {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS
        | DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => FormatSize::Texel(16),
        DXGI_FORMAT_R32G32B32_TYPELESS
        | DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32B32_UINT
        | DXGI_FORMAT_R32G32B32_SINT => FormatSize::Texel(12),
        DXGI_FORMAT_R16G16B16A16_TYPELESS
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_UINT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16B16A16_SINT
        | DXGI_FORMAT_R32G32_TYPELESS
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT => FormatSize::Texel(8),
        DXGI_FORMAT_R10G10B10A2_TYPELESS
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R10G10B10A2_UINT
        | DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_UINT
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8B8A8_SINT
        | DXGI_FORMAT_R16G16_TYPELESS
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_SINT
        | DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R32_SINT
        | DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        | DXGI_FORMAT_X24_TYPELESS_G8_UINT
        | DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        | DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => FormatSize::Texel(4),
        DXGI_FORMAT_R8G8_TYPELESS
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8_SINT
        | DXGI_FORMAT_R16_TYPELESS
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_D16_UNORM
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_UINT
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16_SINT
        | DXGI_FORMAT_B5G6R5_UNORM
        | DXGI_FORMAT_B5G5R5A1_UNORM
        | DXGI_FORMAT_B4G4R4A4_UNORM => FormatSize::Texel(2),
        DXGI_FORMAT_R8_TYPELESS
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8_SINT
        | DXGI_FORMAT_A8_UNORM => FormatSize::Texel(1),
        DXGI_FORMAT_BC1_TYPELESS
        | DXGI_FORMAT_BC1_UNORM
        | DXGI_FORMAT_BC1_UNORM_SRGB
        | DXGI_FORMAT_BC4_TYPELESS
        | DXGI_FORMAT_BC4_UNORM
        | DXGI_FORMAT_BC4_SNORM => FormatSize::Block4x4(8),
        DXGI_FORMAT_BC2_TYPELESS
        | DXGI_FORMAT_BC2_UNORM
        | DXGI_FORMAT_BC2_UNORM_SRGB
        | DXGI_FORMAT_BC3_TYPELESS
        | DXGI_FORMAT_BC3_UNORM
        | DXGI_FORMAT_BC3_UNORM_SRGB
        | DXGI_FORMAT_BC5_TYPELESS
        | DXGI_FORMAT_BC5_UNORM
        | DXGI_FORMAT_BC5_SNORM
        | DXGI_FORMAT_BC6H_TYPELESS
        | DXGI_FORMAT_BC6H_UF16
        | DXGI_FORMAT_BC6H_SF16
        | DXGI_FORMAT_BC7_TYPELESS
        | DXGI_FORMAT_BC7_UNORM
        | DXGI_FORMAT_BC7_UNORM_SRGB => FormatSize::Block4x4(16),
        // Conservative fallback for uncommon formats.
        _ => FormatSize::Texel(4),
    }
}

fn estimated_resource_bytes(desc: &D3D12_RESOURCE_DESC) -> u64 {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return desc.Width;
    }
    let samples = u64::from(desc.SampleDesc.Count.max(1));
    let base = match format_size(desc.Format) {
        FormatSize::Texel(bpp) => desc
            .Width
            .saturating_mul(u64::from(desc.Height))
            .saturating_mul(u64::from(desc.DepthOrArraySize))
            .saturating_mul(bpp),
        FormatSize::Block4x4(bpb) => desc
            .Width
            .div_ceil(4)
            .saturating_mul(u64::from(desc.Height).div_ceil(4))
            .saturating_mul(u64::from(desc.DepthOrArraySize))
            .saturating_mul(bpb),
    };
    let with_samples = base.saturating_mul(samples);
    if desc.MipLevels > 1 {
        if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            with_samples.saturating_mul(2)
        } else {
            with_samples.saturating_mul(4) / 3
        }
    } else {
        with_samples
    }
}

impl Reaped {
    pub(crate) fn new(resource: ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Self {
        // Charge refs == 2 conservatively too: another holder may drop right after
        // enqueue, leaving the reaper as the sole owner releasing the GPU memory.
        let bytes = if crate::host::references(&resource) > 2 {
            0
        } else {
            estimated_resource_bytes(desc)
        };
        Self { resource, bytes }
    }
}

fn reaper() {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    crate::host::background_thread(true);
    // SAFETY: sets the priority of this worker only.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let mut slice = Vec::with_capacity(SLICE);
    let mut slice_any = Vec::with_capacity(SLICE);
    loop {
        {
            let mut backlog = lock(&BACKLOG);
            while backlog.pending.is_empty() && backlog.pending_any.is_empty() {
                backlog = WAKE.wait(backlog).unwrap_or_else(|e| e.into_inner());
            }
            let count = backlog.pending.len().min(SLICE);
            slice.extend(backlog.pending.drain(..count));
            let count_any = backlog.pending_any.len().min(SLICE);
            slice_any.extend(backlog.pending_any.drain(..count_any));
        }
        let count = slice.len() + slice_any.len();
        let bytes: u64 = slice.iter().map(|r: &Reaped| r.bytes).sum();
        for item in slice.drain(..) {
            drop(item.resource);
        }
        for item in slice_any.drain(..) {
            drop(item.0);
        }
        {
            let mut backlog = lock(&BACKLOG);
            backlog.objects -= count;
            backlog.bytes -= bytes;
        }
        std::thread::yield_now();
    }
}

fn ensure_reaper_started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| {
        std::thread::Builder::new()
            .name("larp-reaper".into())
            .spawn(reaper)
            .inspect_err(
                |e| tracing::warn!(error = %e, "could not start the D3D12 resource reaper"),
            )
            .is_ok()
    })
}

/// Drop fence-complete resources on the worker whenever its backlog has
/// room. A full backlog or unavailable worker falls back to dropping here.
pub(crate) fn reap(items: Vec<Reaped>) {
    if items.is_empty() {
        return;
    }
    if !ensure_reaper_started() {
        return;
    }
    let mut overflow = Vec::new();
    let mut backlog = lock(&BACKLOG);
    for item in items {
        if backlog.objects == MOST_OBJECTS || item.bytes > MOST_BYTES - backlog.bytes {
            overflow.push(item);
            continue;
        }
        backlog.objects += 1;
        backlog.bytes += item.bytes;
        backlog.pending.push_back(item);
    }
    let wake = !backlog.pending.is_empty() || !backlog.pending_any.is_empty();
    drop(backlog);
    if wake {
        WAKE.notify_one();
    }
    drop(overflow);
}

/// Drop any fence-complete or idle GPU object off the submission/relay thread.
pub(crate) fn reap_any<T: 'static>(item: T) {
    reap_boxed(Box::new(item));
}

pub(crate) fn reap_boxed(item: Box<dyn std::any::Any>) {
    if !release_held() || !ensure_reaper_started() {
        drop(item);
        return;
    }
    let mut backlog = lock(&BACKLOG);
    if backlog.objects >= MOST_OBJECTS {
        drop(backlog);
        drop(item);
        return;
    }
    backlog.objects += 1;
    backlog.pending_any.push_back(ReapedAny(item));
    drop(backlog);
    WAKE.notify_one();
}

#[cfg(test)]
mod switch_tests {
    use std::ffi::OsString;

    use super::{Mirror, enabled_with, flag_on, release_held, view_mirror};

    #[test]
    fn release_held_and_view_mirror_default_on_and_honor_kill_switches() {
        for var in ["LARP_OPT_RELEASE_HELD", "LARP_OPT_VIEW_MIRROR"] {
            assert!(enabled_with(var, |_| None), "{var} must default ON");
            for on in ["", "1", "on", "ON", "true", "yes", " 1 "] {
                assert!(
                    enabled_with(var, |_| Some(OsString::from(on))),
                    "{var}={on:?} should keep switch ON"
                );
            }
            for off in [
                "0", "off", "OFF", "Off", "false", "FALSE", "False", "no", "NO", " 0 ", " off\r\n",
                "\tfalse ",
            ] {
                assert!(
                    !enabled_with(var, |_| Some(OsString::from(off))),
                    "{var}={off:?} must disable switch"
                );
            }
        }
        assert!(flag_on(None));
        if std::env::var_os("LARP_OPT_RELEASE_HELD").is_none() {
            assert!(release_held());
        }
        if std::env::var_os("LARP_OPT_VIEW_MIRROR").is_none() {
            assert!(view_mirror());
            assert!(Mirror::new(4, 64).is_some());
        }
    }

    #[test]
    fn mirror_tracks_strides_and_buffer_membership_and_can_be_disabled() {
        assert!(Mirror::new_if(false, 4, 128).is_none());
        let mirror = Mirror::new_if(true, 4, 129).expect("mirror enabled");
        assert!(!mirror.stride_changes(0, 0));
        assert!(mirror.stride_changes(0, 16));
        assert!(!mirror.stride_changes(0, 16));
        assert!(mirror.stride_changes(0, 0));

        assert!(!mirror.is_buffer(65));
        mirror.set_buffer(65, true);
        assert!(mirror.is_buffer(65));
        assert!(!mirror.is_buffer(64));
        mirror.set_buffer(65, false);
        assert!(!mirror.is_buffer(65));
    }

    #[test]
    fn resource_bytes_uses_format_size_and_mips() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT, DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_D24_UNORM_S8_UINT,
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16_FLOAT,
            DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC,
        };
        let tex = |format: DXGI_FORMAT, mips: u16, samples: u32| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        };
        let buf = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            ..Default::default()
        };
        assert_eq!(super::estimated_resource_bytes(&buf), 4096);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R8_UNORM, 1, 1)), 256);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R16_FLOAT, 1, 1)), 512);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R8G8_UNORM, 1, 1)), 512);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1)), 1024);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R10G10B10A2_UNORM, 1, 1)), 1024);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R11G11B10_FLOAT, 1, 1)), 1024);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R32_FLOAT, 1, 1)), 1024);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_D32_FLOAT, 1, 1)), 1024);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_D24_UNORM_S8_UINT, 1, 1)), 1024);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1)), 2048);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R32G32_FLOAT, 1, 1)), 2048);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 1)), 4096);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_BC1_UNORM, 1, 1)), 128);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_BC7_UNORM, 1, 1)), 256);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 4)), 8192);
        assert_eq!(super::estimated_resource_bytes(&tex(DXGI_FORMAT_R32G32B32A32_FLOAT, 5, 1)), 4096 * 4 / 3);
    }
}
