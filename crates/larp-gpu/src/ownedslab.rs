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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// Smaller heap size on `<= 6656 MiB` VRAM cards (`cardmem::is_small_vram`)
/// to cut stranded `Pool::Copies` slab slack.
const SMALL_VRAM_HEAP: u64 = 8 << 20;
/// The largest copy placed: one heap holds 16 of them at least (8 on small VRAM).
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;
/// Tighter slack for tight-budget / low-RAM situations, avoiding
/// pinning extra 16 MiB slab heaps when memory is tight.
const TIGHT_SLACK: u64 = 16 << 20;
/// Tightest slack for small-VRAM cards (`cardmem::is_small_vram`).
const SMALL_VRAM_SLACK: u64 = 8 << 20;
/// Idle retention window for an empty active slab heap when memory is healthy.
const SLAB_IDLE_MS: u64 = 15_000;

fn heap_size_for(small_vram: bool) -> u64 {
    if small_vram { SMALL_VRAM_HEAP } else { HEAP }
}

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
    heap_bytes: u64,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(self.heap_bytes, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    offset: u64,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap of `heap_size` bytes whose next free offset is `next` a
/// buffer of `size` bytes goes (the offset, and the next free one after it);
/// `None` if it does not fit.
fn fit_in(next: u64, size: u64, heap_size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= heap_size).then_some((at, end))
}

#[cfg(test)]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    fit_in(next, size, HEAP)
}

/// Whether one more heap of `heap_size` bytes may be made for a copy of `size`
/// bytes, with `live` bytes of copies alive, `kept` bytes of heaps kept, and
/// `slack`.
fn may_grow_with_slab(live: u64, kept: u64, size: u64, slack: u64, heap_size: u64) -> bool {
    kept.saturating_add(heap_size)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(slack)
}

#[cfg(test)]
fn may_grow_with_slack(live: u64, kept: u64, size: u64, slack: u64) -> bool {
    may_grow_with_slab(live, kept, size, slack, HEAP)
}

/// The heap placed in now, its next free offset, and its capacity.
struct Now<H> {
    heap: H,
    next: u64,
    size: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
    idle_since: Option<u64>,
}

/// Adapted from VODKA #1644 (larpcity/larp #6276, VictoryX-dev/Revive #110).
/// The old heap may call into the driver on final release, even if growth failed.
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
}

impl<H> Slabs<H> {
    fn take_idle(&mut self, pressure: bool, now: u64, idle_ms: u64) -> Option<H> {
        if self.now.is_none() || self.counts.live.load(Relaxed) != 0 {
            self.idle_since = None;
            return None;
        }
        if pressure {
            self.idle_since = None;
            return self.now.take().map(|n| n.heap);
        }
        let since = *self.idle_since.get_or_insert(now);
        if now.saturating_sub(since) >= idle_ms {
            self.idle_since = None;
            self.now.take().map(|n| n.heap)
        } else {
            None
        }
    }

    fn rewind_tail(&mut self, book: &Arc<Book>, offset: u64, bytes: u64) -> bool {
        let Some(end) = offset.checked_add(bytes) else {
            return false;
        };
        let Some(n) = self.now.as_mut() else {
            return false;
        };
        if n.next == end && Arc::ptr_eq(&n.book, book) {
            n.next = offset;
            return true;
        }
        false
    }
}

impl<H: Clone> Slabs<H> {
    #[cfg(test)]
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, Placed)> {
        self.place_with_gone(size, true, SLACK, HEAP, make).placed
    }

    /// A heap and an offset in it, never placed before, for a buffer of
    /// `size` bytes, made by `make` if the last does not hold it; `None`
    /// for a copy to commit on its own.
    fn place_with_gone(
        &mut self,
        size: u64,
        allow_grow: bool,
        slack: u64,
        heap_size: u64,
        make: impl FnOnce() -> Option<H>,
    ) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None };
        if size == 0 || size > LARGEST {
            return out;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit_in(n.next, bytes, n.size)
        {
            n.next = end;
            self.idle_since = None;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                offset: at,
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            return out;
        }
        // Keep the existing slab tail when growth is refused or heap creation
        // fails so smaller subsequent buffers still place instead of spilling
        // to committed allocations. Drop any replaced heap outside the lock.
        if !allow_grow
            || !may_grow_with_slab(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, slack, heap_size)
        {
            return out;
        }
        let Some((at, end)) = fit_in(0, bytes, heap_size) else { return out };
        let Some(heap) = make() else { return out };
        counts.kept.fetch_add(heap_size, Relaxed);
        let book = Arc::new(Book { counts, heap_bytes: heap_size });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            offset: at,
            bytes,
        };
        self.idle_since = None;
        out.gone = self
            .now
            .replace(Now {
                heap: heap.clone(),
                next: end,
                size: heap_size,
                book,
            })
            .map(|n| n.heap);
        out.placed = Some((heap, at, placed));
        out
    }
}

// The two heap types have different budgets and mapping requirements.
// Do not let system memory occupancy prevent a VRAM allocation or vice
// versa. A slab never reuses a range, so a partial copy still starts zeroed.
static SHARED_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};
static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs { counts: &COUNTS, now: None, idle_since: None });
static SHARED: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs { counts: &SHARED_COUNTS, now: None, idle_since: None });

fn allow_card_grow_for(tight: bool, figures: Option<crate::cardmem::Figures>, heap_size: u64) -> bool {
    !(tight && figures.is_some_and(|f| f.budget != 0 && f.used.saturating_add(heap_size) > f.target()))
}

#[cfg(test)]
fn allow_card_grow(tight: bool, figures: Option<crate::cardmem::Figures>) -> bool {
    allow_card_grow_for(tight, figures, HEAP)
}

fn trim_slabs<H>(slabs: &Mutex<Slabs<H>>, pressure: bool, now: u64, idle_ms: u64) -> Option<H> {
    slabs.try_lock().ok()?.take_idle(pressure, now, idle_ms)
}

/// Drops idle empty slab heaps (immediately under pressure, or after
/// [`SLAB_IDLE_MS`] with zero live placements). Existing buffers keep their
/// heap alive via `crate::poolheap::hold`.
pub(crate) fn trim_idle() {
    let now = crate::host::now_ms();
    let low_ram = crate::heaps::low_ram();
    let card_pressure = low_ram || crate::cardmem::under_pressure();
    let gone_card = trim_slabs(&SLABS, card_pressure, now, SLAB_IDLE_MS);
    let gone_shared = trim_slabs(&SHARED, low_ram, now, SLAB_IDLE_MS);
    if gone_card.is_some() || gone_shared.is_some() {
        crate::renderopt::reap_any((gone_card, gone_shared));
    }
}

/// Rewinds the active slab cursor after a failed buffer creation, hold, or map
/// when no subsequent placement or slab replacement has moved it. Callers must
/// drop any placed `ID3D12Resource` before calling this.
pub(crate) fn rewind(placed: Placed) {
    let slabs = if std::ptr::eq(placed.book.counts, &SHARED_COUNTS) {
        &SHARED
    } else {
        &SLABS
    };
    {
        let mut g = slabs.lock().unwrap_or_else(|e| e.into_inner());
        g.rewind_tail(&placed.book, placed.offset, placed.bytes);
    }
    drop(placed);
}

/// Owned-copy slab placement defaults on for NVIDIA/Intel and off on AMD
/// (`jaxe 82b5623879`: RX 7600/7900/9070 post-world-load GPU freezes). Explicit
/// `LARP_COPY_SLAB=1` / `=0` always overrides the default.
fn copy_slab_enabled_for(value: Option<&std::ffi::OsStr>, amd: bool) -> bool {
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
        _ => !amd,
    }
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let amd = larp_shader::emit::host_is_amd();
        let on = copy_slab_enabled_for(std::env::var_os("LARP_COPY_SLAB").as_deref(), amd);
        tracing::info!(on, amd, "perf: owned-copy slab heaps (LARP_COPY_SLAB)");
        on
    })
}

/// A fresh range for an owned copy, or None to commit on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    if !enabled() {
        return None;
    }
    let small_vram = crate::cardmem::is_small_vram();
    let heap_size = heap_size_for(small_vram);
    let tight = crate::cardmem::tight_budget();
    let allow_grow = allow_card_grow_for(tight, crate::cardmem::figures(), heap_size);
    let slack = if small_vram {
        SMALL_VRAM_SLACK
    } else if tight {
        TIGHT_SLACK
    } else {
        SLACK
    };
    place_owned_with_size(&SLABS, size, true, allow_grow, slack, heap_size, || make(false, heap_size))
}

#[cfg(test)]
fn place_owned<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    enabled: bool,
    allow_grow: bool,
    slack: u64,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, Placed)> {
    place_owned_with_size(slabs, size, enabled, allow_grow, slack, HEAP, make)
}

fn place_owned_with_size<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    enabled: bool,
    allow_grow: bool,
    slack: u64,
    heap_size: u64,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, u64, Placed)> {
    if !enabled {
        return None;
    }
    let out = slabs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .place_with_gone(size, allow_grow, slack, heap_size, make);
    drop(out.gone);
    out.placed
}

/// Adapted from larpcity/larp#5400. Retain the heap on the resource
/// itself before publishing it, including when it is a staging buffer
/// whose lifetime can extend past the shadow's.
pub(crate) fn shadow_buffer(size: u64, shared: bool) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Placed)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if size == 0 || size > LARGEST || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_SLABS", "pool small shadow buffers") {
        return None;
    }
    let (heap, offset, placed) = if shared {
        let low_ram = crate::heaps::low_ram();
        let slack = if low_ram { TIGHT_SLACK } else { SLACK };
        place_owned_with_size(&SHARED, size, true, !low_ram, slack, HEAP, || make(true, HEAP))?
    } else {
        place(size)?
    };
    let Some(buffer) = crate::host::host().and_then(|h| h.uav_buffer_from(&heap, offset, size)) else {
        rewind(placed);
        return None;
    };
    if !crate::poolheap::hold(&buffer, &heap) {
        drop(buffer);
        rewind(placed);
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

fn make(shared: bool, heap_size: u64) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let counts = if shared { &SHARED_COUNTS } else { &COUNTS };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_size,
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
    let priority = if shared {
        crate::residency::Priority::Low
    } else {
        crate::residency::Priority::Elevated
    };
    crate::residency::set_heap_tiered(&host.device, &heap, priority);
    tracing::debug!(
        shared,
        live_mb = counts.live.load(Relaxed) >> 20,
        kept_mb = (counts.kept.load(Relaxed) + heap_size) >> 20,
        "host copies: a heap made for buffer copies"
    );
    Some(heap)
}

#[cfg(test)]
mod copy_slab_flag_tests {
    use super::copy_slab_enabled_for;
    use std::ffi::OsStr;

    #[test]
    fn copy_slab_defaults_off_on_amd_and_honors_overrides() {
        assert!(copy_slab_enabled_for(None, false));
        assert!(!copy_slab_enabled_for(None, true));
        assert!(copy_slab_enabled_for(Some(OsStr::new("")), false));
        assert!(!copy_slab_enabled_for(Some(OsStr::new("  ")), true));
        for on in ["1", "on", "ON", "true", "yes", " 1 "] {
            assert!(copy_slab_enabled_for(Some(OsStr::new(on)), true), "{on:?}");
            assert!(copy_slab_enabled_for(Some(OsStr::new(on)), false), "{on:?}");
        }
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!copy_slab_enabled_for(Some(OsStr::new(off)), true), "{off:?}");
            assert!(!copy_slab_enabled_for(Some(OsStr::new(off)), false), "{off:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn replaced_heap_releases_after_unlock_even_when_growth_fails() {
        use std::sync::Weak;

        struct Probe(Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
        impl Drop for Probe {
            fn drop(&mut self) {
                if let Some(slabs) = self.0.upgrade() {
                    assert!(slabs.try_lock().is_ok(), "heap released under the placement lock");
                    self.1.fetch_add(1, Relaxed);
                }
            }
        }

        for grow in [true, false] {
            let c = counts();
            let slabs = Arc::new(Mutex::new(Slabs { counts: c, now: None, idle_since: None }));
            let released = Arc::new(AtomicU64::new(0));
            let make = || Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
            drop(place_owned(&slabs, ALIGN, true, true, SLACK, || Some(make())).unwrap());
            slabs.lock().unwrap().now.as_mut().unwrap().next = HEAP;
            let next = place_owned(&slabs, ALIGN, true, true, SLACK, || grow.then(make));
            assert_eq!(released.load(Relaxed), u64::from(grow));
            assert_eq!(next.is_some(), grow);
            assert!(slabs.lock().unwrap().now.is_some());
            assert_eq!(c.kept.load(Relaxed), HEAP);
            assert_eq!(c.live.load(Relaxed), if grow { ALIGN } else { 0 });
        }
    }

    #[test]
    fn failed_growth_preserves_outstanding_placements_and_allows_retry() {
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None, idle_since: None });
        let old = place_owned(&slabs, ALIGN, true, true, SLACK, || Some(1)).unwrap();
        slabs.lock().unwrap().now.as_mut().unwrap().next = HEAP;
        assert!(place_owned(&slabs, ALIGN, true, true, SLACK, || None).is_none());
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
        let new = place_owned(&slabs, ALIGN, true, true, SLACK, || Some(2)).unwrap();
        assert_eq!((new.0, new.1), (2, 0));
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
        drop(old);
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
    }

    #[test]
    fn disabled_copy_slabs_fall_back_without_allocating_or_consuming_a_range() {
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None, idle_since: None });
        assert!(place_owned(&slabs, ALIGN, false, true, SLACK, || unreachable!()).is_none());
        assert!(place_owned(&slabs, ALIGN, true, true, SLACK, || None).is_none());
        let a = place_owned(&slabs, ALIGN, true, true, SLACK, || Some(1u32)).unwrap();
        assert!(place_owned(&slabs, ALIGN, false, true, SLACK, || unreachable!()).is_none());
        let b = place_owned(&slabs, ALIGN, true, true, SLACK, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (2 * ALIGN, HEAP));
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
    fn small_vram_uses_8_mib_heap_and_8_mib_slack() {
        assert_eq!(heap_size_for(true), SMALL_VRAM_HEAP);
        assert_eq!(heap_size_for(false), HEAP);
        assert_eq!(SMALL_VRAM_HEAP, 8 << 20);
        assert_eq!(SMALL_VRAM_SLACK, 8 << 20);
        assert!(may_grow_with_slab(0, 0, ALIGN, SMALL_VRAM_SLACK, SMALL_VRAM_HEAP));
        assert!(!may_grow_with_slab(0, SMALL_VRAM_HEAP, ALIGN, SMALL_VRAM_SLACK, SMALL_VRAM_HEAP));
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None, idle_since: None });
        let a = place_owned_with_size(&slabs, ALIGN, true, true, SMALL_VRAM_SLACK, SMALL_VRAM_HEAP, || Some(1u32))
            .unwrap();
        assert_eq!((a.0, a.1), (1, 0));
        assert_eq!(c.kept.load(Relaxed), SMALL_VRAM_HEAP);
        assert_eq!(c.live.load(Relaxed), ALIGN);
        drop(a);
        slabs.lock().unwrap().now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
        assert_eq!(c.live.load(Relaxed), 0);
    }

    #[test]
    fn tight_budget_uses_smaller_slack_and_blocks_new_slab_growth() {
        assert!(!may_grow_with_slack(0, HEAP, ALIGN, TIGHT_SLACK));
        assert!(may_grow_with_slack(0, 0, ALIGN, TIGHT_SLACK));
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None, idle_since: None });
        assert!(place_owned(&slabs, ALIGN, true, false, TIGHT_SLACK, || unreachable!()).is_none());
        let a = place_owned(&slabs, ALIGN, true, true, TIGHT_SLACK, || Some(1u32)).unwrap();
        let b = place_owned(&slabs, ALIGN, true, false, TIGHT_SLACK, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(c.kept.load(Relaxed), HEAP);
        assert_eq!(c.live.load(Relaxed), 2 * ALIGN);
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
            idle_since: None,
        };
        let a = slabs.place(1, || Some(1)).unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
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
            idle_since: None,
        };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)) {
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

    #[test]
    fn trim_idle_drops_only_when_live_is_zero_and_idle_or_under_pressure() {
        let c = counts();
        let slabs = Mutex::new(Slabs { counts: c, now: None, idle_since: None });
        let p = place_owned(&slabs, ALIGN, true, true, SLACK, || Some(1u32)).unwrap();
        assert_eq!(trim_slabs(&slabs, true, 1_000, SLAB_IDLE_MS), None);
        drop(p);
        assert_eq!(trim_slabs(&slabs, false, 1_000, SLAB_IDLE_MS), None);
        assert_eq!(trim_slabs(&slabs, false, 1_000 + SLAB_IDLE_MS - 1, SLAB_IDLE_MS), None);
        // Reusing clears the idle timestamp.
        let p2 = place_owned(&slabs, ALIGN, true, true, SLACK, || unreachable!()).unwrap();
        drop(p2);
        assert_eq!(trim_slabs(&slabs, false, 1_000 + SLAB_IDLE_MS, SLAB_IDLE_MS), None);
        assert_eq!(trim_slabs(&slabs, false, 1_000 + 2 * SLAB_IDLE_MS, SLAB_IDLE_MS), Some(1));
        assert_eq!(c.kept.load(Relaxed), 0);

        let p3 = place_owned(&slabs, ALIGN, true, true, SLACK, || Some(2u32)).unwrap();
        drop(p3);
        assert_eq!(trim_slabs(&slabs, true, 2_000, SLAB_IDLE_MS), Some(2));
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    #[test]
    fn allow_card_grow_refuses_when_next_slab_would_exceed_target() {
        use crate::cardmem::Figures;
        let f = Figures { budget: 8 << 30, system: 12 << 30, used: 0 };
        let target = f.target();
        assert!(allow_card_grow(true, None));
        assert!(allow_card_grow(true, Some(Figures { used: target - HEAP, ..f })));
        assert!(!allow_card_grow(true, Some(Figures { used: target - HEAP + 1, ..f })));
        assert!(!allow_card_grow(true, Some(Figures { used: u64::MAX, ..f })));
        assert!(allow_card_grow(true, Some(Figures { budget: 0, system: 0, used: u64::MAX })));
        assert!(allow_card_grow(false, Some(Figures { used: target, ..f })));
    }

    #[test]
    fn rewind_tail_checks_cursor_and_slab_identity() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, now: None, idle_since: None };
        let (_, _, first) = slabs.place(ALIGN, || Some(1)).unwrap();
        assert!(slabs.rewind_tail(&first.book, first.offset, first.bytes));
        assert_eq!(slabs.now.as_ref().unwrap().next, 0);
        drop(first);

        let (_, _, a) = slabs.place(ALIGN, || unreachable!()).unwrap();
        let (_, _, b) = slabs.place(ALIGN, || unreachable!()).unwrap();
        assert!(!slabs.rewind_tail(&a.book, a.offset, a.bytes));
        assert_eq!(slabs.now.as_ref().unwrap().next, 2 * ALIGN);
        assert!(slabs.rewind_tail(&b.book, b.offset, b.bytes));
        assert_eq!(slabs.now.as_ref().unwrap().next, ALIGN);
        drop((a, b));

        // Same cursor on a different slab must not rewind the replacement.
        let (_, _, old) = slabs.place(ALIGN, || unreachable!()).unwrap();
        slabs.now.as_mut().unwrap().next = HEAP;
        let (_, _, new_slab) = slabs.place(ALIGN, || Some(2)).unwrap();
        slabs.now.as_mut().unwrap().next = old.offset + old.bytes;
        assert!(!slabs.rewind_tail(&old.book, old.offset, old.bytes));
        assert_eq!(slabs.now.as_ref().unwrap().next, old.offset + old.bytes);
        drop((old, new_slab));

        slabs.now = None;
        let (_, _, orphaned) = slabs.place(ALIGN, || Some(3)).unwrap();
        slabs.now = None;
        assert!(!slabs.rewind_tail(&orphaned.book, orphaned.offset, orphaned.bytes));
    }
}
