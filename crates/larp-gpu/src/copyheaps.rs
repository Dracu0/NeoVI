//! Small host copies (`crate::shadow`) packed into shared 256 KiB heaps.
//!
//! Buffer object copies and small GPU-owned/taken copies are padded to 64 KiB;
//! committed allocations of 64 KiB on AMD and WDDM often reserve a full 256 KiB
//! (`SLAB`) segment each. Packing up to 4 × 64 KiB (or any combination summing
//! `<= 192 KiB` (`MOST`)) into a single 256 KiB `D3D12_HEAP_TYPE_GPU_UPLOAD` (or
//! `D3D12_HEAP_TYPE_DEFAULT`) heap cuts WDDM allocations and slack by up to 4×.
//!
//! Each placed buffer retains its parent `ID3D12Heap` via
//! `SetPrivateDataInterface` ([`hold`]), so once the last buffer in a slab is
//! retired/dropped the heap is automatically released back to the OS/VRAM pool.
//!
//! Lock order: [`FILLING`] / [`FILLING_MAPPED`] are leaf locks; no lock of
//! `crate::shadow` is taken while holding them, only `CreateHeap` on `Host`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD, ID3D12Heap, ID3D12Resource,
};

use crate::hostmem::Pool;

/// Heap size in bytes (256 KiB): matches a driver's minimum committed buffer segment.
pub(crate) const SLAB: u64 = 256 << 10;
/// Largest copy eligible for packing (192 KiB). Packing a full 256 KiB buffer saves nothing.
pub(crate) const MOST: u64 = SLAB - STEP;
/// Placement alignment for placed D3D12 buffers (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

const _: () = assert!(MOST.is_multiple_of(STEP));

/// Bump allocator tracking used bytes inside the active 256 KiB slab heap.
#[derive(Debug, Default)]
struct Cutter {
    used: u64,
}

impl Cutter {
    /// Returns the next aligned byte offset for a copy of `size` bytes, or `None`
    /// when `size > MOST` or the active slab lacks room.
    fn cut(&mut self, size: u64) -> Option<u64> {
        // Bounded before rounding: sizes near `u64::MAX` would overflow `next_multiple_of`.
        if size > MOST {
            return None;
        }
        let size = size.max(1).next_multiple_of(STEP);
        let at = self.used;
        if at + size > SLAB {
            return None;
        }
        self.used = at + size;
        Some(at)
    }
}

/// Whether `size` bytes can be packed into a 256 KiB slab without overflowing.
fn packed(size: u64) -> bool {
    size <= MOST
}

/// Active slab currently being packed.
struct Filling {
    heap: ID3D12Heap,
    cutter: Cutter,
}

static FILLING: Mutex<Option<Filling>> = Mutex::new(None);
static FILLING_MAPPED: Mutex<Option<Filling>> = Mutex::new(None);

static PLACED: AtomicU64 = AtomicU64::new(0);
static HEAPS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// Evaluates whether fallback default-heap copy packing (`LARP_PACK_COPIES`) is
/// enabled for a given env string (on by default unless explicitly `0`/`off`).
fn pack_copies_from(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether unmapped default-heap small-copy fallback packing is enabled
/// (`LARP_PACK_COPIES`, on by default unless `0` / `off`).
pub(crate) fn pack_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pack_copies_from(std::env::var("LARP_PACK_COPIES").ok().as_deref());
        tracing::info!(on, "host copies: 256 KiB packed fallback slabs (LARP_PACK_COPIES)");
        on
    })
}

/// Creates a 256 KiB buffer-only heap (`D3D12_HEAP_TYPE_GPU_UPLOAD` when `mapped`,
/// else `D3D12_HEAP_TYPE_DEFAULT`) via the initialized `Host` device.
fn create_slab_heap(mapped: bool) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    if mapped && !host.card_mapped_supported() {
        return None;
    }
    let heap_type = if mapped {
        D3D12_HEAP_TYPE_GPU_UPLOAD
    } else {
        D3D12_HEAP_TYPE_DEFAULT
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: SLAB,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: `desc` is a valid buffer-only heap descriptor on a live `ID3D12Device`.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.ok().and(heap) else {
        if !mapped {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!("host copies: could not create 256 KiB slab heap (said once)")
            });
        }
        return None;
    };
    crate::made::at("card buffer", SLAB);
    crate::hostmem::heap(Pool::Copies, &heap);
    let priority = if mapped {
        crate::residency::Priority::Elevated
    } else {
        crate::residency::Priority::Critical
    };
    crate::residency::set_heap(&host.device, &heap, priority);
    Some(heap)
}

fn place_in(
    filling: &Mutex<Option<Filling>>,
    size: u64,
    new_heap: impl FnOnce() -> Option<ID3D12Heap>,
) -> Option<(ID3D12Heap, u64)> {
    let mut filling = filling.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = filling.as_mut()
        && let Some(offset) = f.cutter.cut(size)
    {
        return Some((f.heap.clone(), offset));
    }
    let heap = new_heap()?;
    let mut cutter = Cutter::default();
    let offset = cutter.cut(size)?;
    *filling = Some(Filling {
        heap: heap.clone(),
        cutter,
    });
    Some((heap, offset))
}

fn said_first_heap() {
    if HEAPS.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            slab = SLAB,
            most = MOST,
            "host copies: packing copies up to {} KiB into {} KiB slab heaps",
            MOST >> 10,
            SLAB >> 10
        );
    }
}

/// Allocates and places a CPU-visible `D3D12_HEAP_TYPE_GPU_UPLOAD` buffer of
/// `size <= MOST` bytes inside a packed 256 KiB heap (`LARP_BUFOBJ_MAPPED`).
/// Returns `None` if `size > MOST`, ReBAR `GPU_UPLOAD` is unsupported, or placement fails.
pub(crate) fn mapped_buffer(
    size: u64,
    make: impl FnOnce(&ID3D12Heap, u64) -> Option<ID3D12Resource>,
) -> Option<ID3D12Resource> {
    if !packed(size) {
        return None;
    }
    let placed = place_in(&FILLING_MAPPED, size, || {
        let heap = create_slab_heap(true)?;
        crate::host::name(&heap, || {
            "small host copies the CPU writes, a heap of them in card memory it maps".to_owned()
        });
        said_first_heap();
        Some(heap)
    })
    .and_then(|(heap, offset)| make(&heap, offset).filter(|buffer| hold(buffer, &heap)));
    match placed {
        Some(_) => PLACED.fetch_add(1, Relaxed),
        None => REFUSED.fetch_add(1, Relaxed),
    };
    placed
}

/// Places a `D3D12_HEAP_TYPE_DEFAULT` copy of `size <= MOST` bytes inside a packed
/// 256 KiB heap when [`pack_copies`] is enabled and primary slab placement is unavailable.
pub(crate) fn buffer(
    size: u64,
    make: impl FnOnce(&ID3D12Heap, u64) -> Option<ID3D12Resource>,
) -> Option<ID3D12Resource> {
    if !packed(size) || !pack_copies() {
        return None;
    }
    let placed = place_in(&FILLING, size, || {
        let heap = create_slab_heap(false)?;
        crate::host::name(&heap, || "small host copies, a heap of them".to_owned());
        said_first_heap();
        Some(heap)
    })
    .and_then(|(heap, offset)| make(&heap, offset).filter(|buffer| hold(buffer, &heap)));
    match placed {
        Some(_) => PLACED.fetch_add(1, Relaxed),
        None => REFUSED.fetch_add(1, Relaxed),
    };
    placed
}

/// Counts since process start: placed copies, slab heaps made, and pack attempts refused.
#[allow(dead_code)]
pub(crate) fn counts() -> [u64; 3] {
    [PLACED.load(Relaxed), HEAPS.load(Relaxed), REFUSED.load(Relaxed)]
}

/// Attaches a COM reference to `heap` on `buffer` so `heap` lives until the last
/// placed buffer is released.
fn hold(buffer: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {3C7B1E52-9A40-4F0D-8B6E-2D5A91C0F7A3}
    const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x3c7b1e52_9a40_4f0d_8b6e_2d5a91c0f7a3);
    // SAFETY: `buffer` and `heap` are live COM objects; D3D12 retains `heap`
    // in `buffer`'s private data until `buffer` is destroyed.
    match unsafe { buffer.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    error = %e,
                    "host copies: a copy placed in a shared heap could not be made to hold it: made committed (said once)"
                );
            });
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Cutter, MOST, SLAB, pack_copies_from, packed};

    const K64: u64 = 64 << 10;

    #[test]
    fn four_copies_of_64_kib_fill_a_heap_and_a_fifth_needs_another() {
        let mut c = Cutter::default();
        assert_eq!(c.cut(K64), Some(0));
        assert_eq!(c.cut(K64), Some(K64));
        assert_eq!(c.cut(K64), Some(2 * K64));
        assert_eq!(c.cut(K64), Some(3 * K64));
        assert_eq!(c.cut(K64), None);
    }

    #[test]
    fn copies_are_placed_on_64_kib_and_never_past_the_heap() {
        let mut c = Cutter::default();
        assert_eq!(c.cut(1), Some(0));
        assert_eq!(c.cut(K64 + 1), Some(K64));
        assert_eq!(c.cut(K64), Some(3 * K64));
        assert_eq!(c.cut(1), None);

        let mut c = Cutter::default();
        assert_eq!(c.cut(3 * K64), Some(0));
        assert_eq!(c.cut(2 * K64), None, "no room left: a new heap");
        assert_eq!(c.cut(K64), Some(3 * K64), "what fits still goes in");
        assert_eq!(c.cut(K64), None);
    }

    #[test]
    fn only_copies_smaller_than_a_heap_are_packed() {
        assert!(packed(0));
        assert!(packed(K64));
        assert!(packed(MOST));
        assert!(!packed(MOST + 1));
        assert!(!packed(SLAB));
        assert!(!packed(16 << 20));
        assert_eq!(Cutter::default().cut(SLAB), None);
    }

    #[test]
    fn sizes_near_the_largest_u64_are_refused_without_overflow() {
        for size in [u64::MAX, u64::MAX - K64 + 2, u64::MAX - K64 + 1] {
            assert!(!packed(size), "{size:#x}");
            assert_eq!(Cutter::default().cut(size), None, "{size:#x}");
            let mut c = Cutter::default();
            assert_eq!(c.cut(K64), Some(0));
            assert_eq!(c.cut(size), None, "{size:#x}");
            assert_eq!(c.cut(K64), Some(K64), "a refused size leaves the heap as it was");
        }
    }

    #[test]
    fn pack_copies_env_defaults_on_and_honors_disable() {
        assert!(pack_copies_from(None));
        assert!(pack_copies_from(Some("1")));
        assert!(!pack_copies_from(Some("0")));
        assert!(!pack_copies_from(Some(" off ")));
        assert!(!pack_copies_from(Some("false")));
        assert!(!pack_copies_from(Some("NO")));
    }
}
