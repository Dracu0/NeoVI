//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{AcqRel, Relaxed}};
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap, ID3D12Resource,
};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
    }
}

struct PlacedInner {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for PlacedInner {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// A copy's place: kept with the copy and attached to its host buffer
/// ([`hold`]), counting the copy's bytes as alive and its heap as kept until
/// both the copy and every GPU reference to the buffer are gone
/// (`larpcity-neo` #309).
#[derive(Clone)]
pub(crate) struct Placed(#[allow(dead_code)] Arc<PlacedInner>);

#[repr(C)]
struct HoldPlaced {
    methods: &'static HoldMethods,
    refs: AtomicU32,
    _placed: Placed,
}

#[repr(C)]
struct HoldMethods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static HOLD_METHODS: HoldMethods = HoldMethods {
    query: HoldPlaced::query,
    add_ref: HoldPlaced::add_ref,
    release: HoldPlaced::release,
};

// {9D38E2F4-4B73-4F27-A612-C48B229C1E05}
const HOLD_KEY: GUID = GUID::from_u128(0x9d38_e2f4_4b73_4f27_a612_c48b_229c_1e05);

impl HoldPlaced {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        // SAFETY: caller passes output pointer and `this` points to a live `HoldPlaced`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                HoldPlaced::add_ref(this);
                *out = this;
                return S_OK;
            }
            *out = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: `this` points to a live `HoldPlaced`.
        unsafe { &*this.cast::<HoldPlaced>() }.refs.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: `this` points to a live `HoldPlaced`.
        let left = unsafe { &*this.cast::<HoldPlaced>() }.refs.fetch_sub(1, AcqRel) - 1;
        if left == 0 {
            // SAFETY: last COM reference; allocation came from `Box::into_raw` in `hold`.
            drop(unsafe { Box::from_raw(this.cast::<HoldPlaced>()) });
        }
        left
    }
}

/// Attaches `placed` to `resource` via COM private data so `Counts::live` and
/// `Counts::kept` remain charged as long as D3D12 command lists or retirement
/// queues retain `resource` (`larpcity-neo` #309).
pub(crate) fn hold(resource: &ID3D12Resource, placed: &Placed) -> bool {
    let holder = Box::into_raw(Box::new(HoldPlaced {
        methods: &HOLD_METHODS,
        refs: AtomicU32::new(1),
        _placed: placed.clone(),
    }));
    // SAFETY: `methods` is the first field of `#[repr(C)] HoldPlaced`, starting at refcount 1.
    let unknown = unsafe { IUnknown::from_raw(holder.cast()) };
    // SAFETY: plain COM call on a live D3D12 resource.
    unsafe { resource.SetPrivateDataInterface(&HOLD_KEY, &unknown) }.is_ok()
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
}

/// What a placement gave: the heap, offset, and `Placed` accounting token, plus
/// any retired/replaced `Now` heap to drop once the slab mutex is unlocked so
/// `ID3D12Heap::Release` never stalls other threads (`larp` #6276).
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
}

impl<H: Clone> Slabs<H> {
    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes, made by `make` if the last does not hold it; no
    /// placement for a copy to commit on its own, plus any prior `now` heap
    /// ready to drop outside the lock.
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None };
        if size == 0 || size > LARGEST {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit(n.next, bytes)
        {
            n.next = end;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed(Arc::new(PlacedInner {
                book: n.book.clone(),
                bytes,
            }));
            out.placed = Some((n.heap.clone(), at, placed));
            return out;
        }
        let Some((at, end)) = fit(0, bytes) else {
            return out;
        };
        // If no live copy still pins the previous `now` heap, drop its `Book`
        // before checking `may_grow` so `kept` reflects the freed heap while its
        // `ID3D12Heap` drops outside the mutex (#6276). If copies still pin it,
        // retain it as `last` for tail-serving if `may_grow` or `make` declines.
        let last = match self.now.take() {
            Some(n) if Arc::strong_count(&n.book) > 1 => Some(n),
            Some(empty) => {
                let Now { heap, book, .. } = empty;
                drop(book);
                out.gone = Some(heap);
                None
            }
            None => None,
        };
        if !may_grow(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes) {
            self.now = last;
            return out;
        }
        let Some(heap) = make() else {
            self.now = last;
            return out;
        };
        if let Some(old) = last {
            let Now { heap: old_heap, book: old_book, .. } = old;
            drop(old_book);
            out.gone = Some(old_heap);
        }
        counts.kept.fetch_add(HEAP, Relaxed);
        let book = Arc::new(Book { counts });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed(Arc::new(PlacedInner {
            book: book.clone(),
            bytes,
        }));
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
        });
        out.placed = Some((heap, at, placed));
        out
    }
}

fn place_in(
    slabs: &Mutex<Slabs<ID3D12Heap>>,
    size: u64,
    make_fn: impl FnOnce() -> Option<ID3D12Heap>,
) -> Option<(ID3D12Heap, u64, Placed)> {
    let p = slabs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .place(size, make_fn);
    // Drop the old/emptied `ID3D12Heap` outside the slab mutex (#6276).
    drop(p.gone);
    p.placed
}

// The two heap types have different budgets and mapping requirements.
// Do not let system memory occupancy prevent a VRAM allocation or vice
// versa. A slab never reuses a range, so a partial copy still starts zeroed.
static SHARED_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};
static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs { counts: &COUNTS, now: None });
static SHARED: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs { counts: &SHARED_COUNTS, now: None });

/// A fresh range for an owned copy, or None to commit on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    place_in(&SLABS, size, || make(false))
}

/// Adapted from larpcity/larp#5400 and larpcity-neo#309. Retain both the heap
/// and `Placed` on the resource itself before publishing it, including when it
/// is a staging buffer whose lifetime can extend past the shadow's.
pub(crate) fn shadow_buffer(size: u64, shared: bool) -> Option<(ID3D12Resource, Placed)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if size == 0 || size > LARGEST || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_SLABS", "pool small shadow buffers") {
        return None;
    }
    let (heap, offset, placed) = if shared {
        place_in(&SHARED, size, || make(true))?
    } else {
        place(size)?
    };
    let buffer = crate::host::host()?.uav_buffer_from(&heap, offset, size)?;
    if !crate::poolheap::hold(&buffer, &heap) || !hold(&buffer, &placed) {
        return None;
    }
    crate::host::note_buffer(if shared { "shared" } else { "unordered access" }, &buffer, size);
    Some((buffer, placed))
}

fn properties(shared: bool) -> D3D12_HEAP_PROPERTIES {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    };
    if shared {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    } else {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    }
}

fn make(shared: bool) -> Option<ID3D12Heap> {
    // No new heap in the card's memory while its use would pass the
    // layer's target: the copy is committed on its own, without a heap's
    // slack. (VODKA PR #975.)
    if !shared && !crate::cardmem::may_grow(HEAP) {
        return None;
    }
    let host = crate::host::host()?;
    let counts = if shared { &SHARED_COUNTS } else { &COUNTS };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: properties(shared),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SAID[usize::from(shared)].call_once(|| {
            tracing::warn!(error = ?made.err(), shared, "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || if shared { "shared buffer copies".to_owned() } else { "GPU buffer copies".to_owned() });
    tracing::debug!(
        shared,
        live_mb = counts.live.load(Relaxed) >> 20,
        kept_mb = (counts.kept.load(Relaxed) + HEAP) >> 20,
        "host copies: a heap made for buffer copies"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn shared_placements_match_the_committed_buffer_mapping_and_have_their_own_budget() {
        use windows::Win32::Graphics::Direct3D12::*;
        let shared = properties(true);
        assert_eq!(shared.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(shared.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(shared.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(properties(false).Type, D3D12_HEAP_TYPE_DEFAULT);
        assert!(!std::ptr::eq(&COUNTS, &SHARED_COUNTS));
        assert!(shadow_buffer(0, true).is_none());
        assert!(shadow_buffer(LARGEST + 1, false).is_none());
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let a = slabs.place(1, || Some(1)).placed.unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).placed.unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).placed.is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    #[test]
    fn a_heap_with_copies_keeps_serving_its_tail_while_no_next_one_is_made() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        // A heap filled but for its last 64 KiB, its copies alive.
        let mut held = Vec::new();
        for _ in 0..(HEAP / LARGEST - 1) {
            held.push(slabs.place(LARGEST, || Some(1)).placed.unwrap());
        }
        held.push(slabs.place(LARGEST - ALIGN, || unreachable!()).placed.unwrap());
        // A copy past the tail asks for a heap; none is made (the card is at
        // its target): the copy is committed on its own...
        assert!(slabs.place(ALIGN + 1, || None).placed.is_none());
        // ...and a copy that fits the tail is still placed in the last heap.
        let tail = slabs.place(ALIGN, || unreachable!()).placed.unwrap();
        assert_eq!((tail.0, tail.1), (1, HEAP - ALIGN));
        assert_eq!(c.kept.load(Relaxed), HEAP);
        // A heap no copy holds is let go as before, made or not.
        drop((held, tail));
        let empty = slabs.place(ALIGN + 1, || None);
        assert!(empty.placed.is_none());
        assert_eq!(empty.gone, Some(1));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    #[test]
    fn replaced_or_emptied_now_heap_drops_only_outside_slabs_place() {
        #[derive(Clone)]
        struct DropWatch(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for DropWatch {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }

        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = counts();
        let mut slabs = Slabs::<DropWatch> { counts: c, now: None };
        let mut held = Vec::new();
        for _ in 0..(HEAP / LARGEST) {
            let p = slabs.place(LARGEST, || Some(DropWatch(drops.clone())));
            assert!(p.gone.is_none());
            held.push(p.placed.unwrap());
        }
        // Replacing a full heap returns the old `Now` handle in `gone` rather
        // than dropping it inside `Slabs::place`.
        let next = slabs.place(LARGEST, || Some(DropWatch(drops.clone())));
        assert!(next.placed.is_some());
        assert!(next.gone.is_some());
        // `next` also holds a clone inside `next.placed.unwrap().0` and the first
        // heap had clones in `held`, so check drop count strictly tracks `gone`.
        let before_drop = drops.load(Relaxed);
        drop(next.gone);
        assert_eq!(drops.load(Relaxed), before_drop + 1);

        // Fill the rest of the second `Now` heap and drop all copies in it so
        // it is full AND empty; when `make` declines, `Slabs::place` must defer
        // dropping that emptied `Now` handle into `gone`.
        let mut second_held = vec![next.placed.unwrap()];
        for _ in 1..(HEAP / LARGEST) {
            let p = slabs.place(LARGEST, || panic!("still fits in second heap"));
            assert!(p.gone.is_none());
            second_held.push(p.placed.unwrap());
        }
        drop(second_held);
        let drops_at_empty = drops.load(Relaxed);
        let retired = slabs.place(LARGEST, || None);
        assert!(retired.placed.is_none());
        assert_eq!(drops.load(Relaxed), drops_at_empty, "must not drop inside Slabs::place");
        assert!(retired.gone.is_some());
        assert_eq!(c.kept.load(Relaxed), HEAP); // Only `held`'s first heap remains kept.
        drop(retired.gone);
        assert_eq!(drops.load(Relaxed), drops_at_empty + 1);
        drop(held);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    #[test]
    fn held_buffer_reference_prevents_early_drop_slab_cap_bypass() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, now: None };
        // Allocate one live copy in heap 1 and retain a second `Placed` handle
        // representing the `HoldPlaced` private-data COM ref on a GPU resource.
        let (h, _, placed) = slabs.place(LARGEST, || Some(1)).placed.unwrap();
        assert_eq!(h, 1);
        let com_held = placed.clone();
        // Dropping the caller's `Shadow` (`placed`) while the resource is still
        // held in flight must keep `live` and `kept` charged!
        drop(placed);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (LARGEST, HEAP));
        // Even if `Slabs::now` rotates away, `com_held` keeps heap 1 counted in `kept`
        // until the GPU resource itself releases its COM reference.
        slabs.now = None;
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (LARGEST, HEAP));
        // Verify slab cap formula denies growth once `kept + HEAP > 2*(live + size) + SLACK`.
        assert!(may_grow(LARGEST, HEAP, LARGEST));
        assert!(!may_grow(LARGEST, 2 * HEAP + SLACK, ALIGN));
        drop(com_held);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    #[cfg(windows)]
    #[test]
    fn hold_ties_placed_lifetime_to_d3d12_resource_on_warp() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

        // SAFETY: WARP D3D12 device and placed buffer created purely for private-data drop test.
        let Ok(adapter) = (unsafe { CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) }) else {
            eprintln!("no WARP adapter: skipped");
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain D3D12 WARP device creation.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
            eprintln!("no WARP device: skipped");
            return;
        }
        let device = device.expect("device");
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: HEAP,
            Properties: properties(false),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut raw_heap: Option<ID3D12Heap> = None;
        // SAFETY: valid device and heap description.
        if unsafe { device.CreateHeap(&desc, &mut raw_heap) }.is_err() {
            eprintln!("WARP CreateHeap failed: skipped");
            return;
        }
        let raw_heap = raw_heap.expect("heap");
        let c = counts();
        let mut slabs = Slabs::<ID3D12Heap> { counts: c, now: None };
        let (heap, offset, placed) = slabs.place(LARGEST, || Some(raw_heap)).placed.unwrap();
        let res_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: LARGEST,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: buffer placed within `heap` at valid aligned `offset`.
        unsafe { device.CreatePlacedResource(&heap, offset, &res_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res) }
            .expect("placed buffer");
        let res = res.expect("resource");
        assert!(hold(&res, &placed));
        drop(placed);
        slabs.now = None;
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (LARGEST, HEAP));
        drop(res);
        drop(heap);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
        };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)).placed {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }
}
