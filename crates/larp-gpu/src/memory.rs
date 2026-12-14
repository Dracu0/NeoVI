//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`larp_shader::emit::SLOT_MEMORY`: the
//! title's programs that walk the console's ray-tracing structures, the
//! only ones whose translations do; the structures lie in plain title
//! memory, in no buffer object, and nothing builds them).
//!
//! The copies are the ones every other access uses ([`crate::shadow`]: a
//! title buffer's copy, or the 4 MiB window of memory outside buffers), so
//! a root view and a raw address reach the same host bytes. This module
//! keeps what a shader needs to find them:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one buffer for all lists, entries only ever go from empty to
//!   filled;
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the copies exist from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs; the
//!   addresses a dispatch is given as root views are made ready before it.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. So before a dispatch the host makes ready everything it
//! can see the dispatch name: the whole copy around each root view, around
//! each pair of root constants that is a title address and around each
//! root constant that is one in 256-byte units, and the 4 MiB after each
//! (a structure may cross a window's end).
//!
//! shortcut: a copy that is numbered is kept until nothing named it for
//! [`IDLE_FRAMES`] frames, and there are at most [`COPIES`] of them (4 MiB
//! windows mostly: 4 GiB at most). Every list of such a shader brings up
//! to date the numbered copies something named in the last [`IDLE_FRAMES`]
//! frames and, if it can store by address, declares them written (the
//! bytes are compared on the CPU afterwards, as for any unordered access
//! view): a dirty-page mask written by the shader would bound both.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use larp_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES};
use windows::Win32::Graphics::Direct3D12::*;

use crate::askwhy::{Ask, Who};
use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer). A
/// listed frame of the opening cutscene names about 50 windows.
const COPIES: u32 = 1023;
/// A window of memory outside buffers (`shadow.rs`).
const CELL: u64 = 4 << 20;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// A buffer of pieces (`crate::pieces`) is numbered in sections of this
/// size (a large one is one section): a raw view reaches 2^27 dwords at
/// most, and a directory offset is 32 bits.
const SECTION: u64 = crate::pieces::LARGE;

struct Memory {
    /// Buffer, its mapping, its GPU address.
    directory: (ID3D12Resource, *mut u32, u64),
    faults: (ID3D12Resource, *mut u32, u64),
    /// Numbered copies and directory entries (`COPIES` slots at most).
    copies: Copies<Arc<Shadow>>,
    /// Per host view heap (by address): the first slot of its run, the
    /// hand-out whose view each slot shows (0: the null view), and
    /// `handed` when the run was last brought up to date.
    heaps: HashMap<usize, HeapRun>,
    /// The frame the faults were last read in.
    frame: u64,
    /// The frame now, for `Numbered::used`.
    now: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
}

trait CopyHandle {
    fn copy_ptr(&self) -> usize;
}

impl<T> CopyHandle for Arc<T> {
    fn copy_ptr(&self) -> usize {
        Arc::as_ptr(self) as usize
    }
}

struct Copies<S> {
    /// What the CPU wrote to the directory, two dwords a page: read here,
    /// not through the mapping (shaders never write the directory, and a
    /// directory in the card's memory is slow to read from the CPU).
    entries: Vec<u32>,
    /// Mapped directory pointer (`Memory::directory.1`), or a backing vector in tests.
    directory_ptr: *mut u32,
    /// Number of directory pages covered by `entries` / `directory_ptr`.
    directory_pages: u64,
    /// Copy `n` is `slots[n - 1]`; None: a number given back
    /// ([`Copies::give_back`]), free for the next copy.
    slots: Vec<Option<Numbered<S>>>,
    /// Numbered copies by their `Arc` (its address while numbered) and
    /// section ([`Numbered::section`]; `u64::MAX` for a whole copy).
    by_shadow: HashMap<(usize, u64), u32>,
    /// Numbers given back, free.
    free: Vec<u32>,
    /// Numbers handed out (or given back) so far: each hand-out's id
    /// (`Numbered::id`), bumped on give-back too so view heaps null out
    /// evicted slots on the next [`ready`].
    handed: u64,
}

// SAFETY: accessed only under `MEMORY` (or a single thread in unit tests).
unsafe impl<S: Send> Send for Copies<S> {}

/// A numbered copy.
struct Numbered<S = Arc<Shadow>> {
    shadow: S,
    /// Which hand-out of its number this is (unique over the run).
    id: u64,
    /// The last frame something named one of its pages (a root view, a
    /// constant, a fault).
    used: std::cell::Cell<u64>,
    /// The directory pages that show it.
    pages: Vec<u32>,
    /// Of a buffer of pieces: the section numbered, as its offset in the
    /// copy and its bytes; the directory's offsets and the
    /// raw view are the section's.
    section: Option<(u64, u64)>,
}

impl<S: CopyHandle> Numbered<S> {
    fn key(&self) -> (usize, u64) {
        (self.shadow.copy_ptr(), self.section.map_or(u64::MAX, |s| s.0))
    }
}

impl Numbered<Arc<Shadow>> {
    /// The title memory the number stands for: the copy's, or its section's.
    fn span(&self) -> (u64, u64) {
        let (start, len) = self.shadow.span();
        self.section.map_or((start, len), |(at, n)| (start + at, n))
    }
}

impl<S: CopyHandle> Copies<S> {
    fn new(directory_ptr: *mut u32, directory_pages: u64) -> Self {
        Self {
            entries: vec![0; (directory_pages as usize) * 2],
            directory_ptr,
            directory_pages,
            slots: Vec::new(),
            by_shadow: HashMap::new(),
            free: Vec::new(),
            handed: 0,
        }
    }

    /// Directory entry `page` as the CPU wrote it: the copy's number (0:
    /// none), the page's byte offset in it.
    fn entry(&self, page: u64) -> (u32, u32) {
        let at = page as usize * 2;
        (self.entries[at], self.entries[at + 1])
    }

    /// Fills directory entry `page`: the offset first, then the number, so
    /// that a shader that sees the number sees the offset too (the fence
    /// keeps the order for a directory in the card's memory, whose mapping
    /// combines writes).
    fn fill(&mut self, page: u64, n: u32, offset: u32) {
        let at = page as usize * 2;
        self.entries[at + 1] = offset;
        self.entries[at] = n;
        // SAFETY: inside the directory's mapping.
        unsafe {
            let entry = self.directory_ptr.add(at);
            entry.add(1).write_volatile(offset);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            entry.write_volatile(n);
        }
    }

    /// Empties directory entry `page`: the number first, so that a shader
    /// that sees no number reads no offset.
    fn empty(&mut self, page: u64) {
        let at = page as usize * 2;
        self.entries[at] = 0;
        self.entries[at + 1] = 0;
        // SAFETY: inside the directory's mapping.
        unsafe {
            let entry = self.directory_ptr.add(at);
            entry.write_volatile(0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            entry.add(1).write_volatile(0);
        }
    }

    /// A free number (index into `slots`, whose entry is then None): a
    /// new one while there are, else one given back, else the one whose
    /// copy was named longest ago, if that was [`IDLE_FRAMES`] or more ago.
    /// Any evicted copy is returned to drop outside the lock.
    fn number(&mut self, now: u64) -> Option<(usize, Option<S>)> {
        if let Some(n) = self.free.pop() {
            return Some((n as usize, None));
        }
        if self.slots.len() < COPIES as usize {
            self.slots.push(None);
            return Some((self.slots.len() - 1, None));
        }
        let n = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(n, c)| c.as_ref().map(|c| (n, c)))
            .filter(|(_, c)| now.saturating_sub(c.used.get()) >= IDLE_FRAMES)
            .min_by_key(|(_, c)| c.used.get())
            .map(|(n, _)| n)?;
        let evicted = self.give_back(n);
        self.free.pop().map(|n| (n as usize, evicted))
    }

    /// Takes number `n` (an index) from its copy: the directory pages that
    /// show it are emptied (a shader that reaches one notes a fault), the
    /// view heaps' slots show the next copy given the number (or null) when
    /// they are next brought up to date, and the copy handle is returned so
    /// the caller can drop/retire it outside [`MEMORY`].
    fn give_back(&mut self, n: usize) -> Option<S> {
        let c = self.slots.get_mut(n).and_then(Option::take)?;
        for &page in &c.pages {
            if self.entry(u64::from(page)).0 == n as u32 + 1 {
                self.empty(u64::from(page));
            }
        }
        self.by_shadow.remove(&c.key());
        self.free.push(n as u32);
        bump_handed(&mut self.handed);
        GIVEN_BACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(c.shadow)
    }

    /// Evicts every numbered copy nothing named for [`IDLE_FRAMES`] frames
    /// and returns their handles so the caller can drop/retire them outside
    /// [`MEMORY`].
    fn evict_idle(&mut self, now: u64) -> Vec<S> {
        let mut evicted = Vec::new();
        for n in 0..self.slots.len() {
            let idle = self.slots[n]
                .as_ref()
                .is_some_and(|c| now.saturating_sub(c.used.get()) >= IDLE_FRAMES);
            if idle && let Some(shadow) = self.give_back(n) {
                evicted.push(shadow);
            }
        }
        evicted
    }
}

struct HeapRun {
    base: u32,
    shown: Vec<u64>,
    handed: u64,
}

/// A number is given back only if nothing named its copy for this many
/// frames: lists recorded since have run by then, and none of those after
/// reaches the copy through the directory (they find the page empty, note
/// a fault, and it gets a number again).
const IDLE_FRAMES: u64 = 8;

/// Per frame: numbers given back, pages left without a copy for want of a
/// number (diagnostics).
static GIVEN_BACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NO_NUMBER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Per frame, what the lists of shaders that read title memory by address
/// asked of the refreshes ([`ready`]): lists that looked over the numbered
/// copies, then copies and bytes brought up to date, and left out as idle.
static WHOLE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const W_LISTS: usize = 0;
const W_REFRESHED: usize = 1;
const W_IDLE: usize = 3;

// SAFETY: the mappings are of buffers the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// What a draw binds.
#[derive(Clone)]
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let make = |dwords: u64, what: &str| {
            let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Bind, dwords * 4)?;
            crate::host::name(&buffer, || format!("title memory by address: {what}"));
            // SAFETY: a fresh mapping of at least that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, data.cast::<u32>(), gpu))
        };
        tracing::debug!("title memory by address: a shader reads or writes through raw addresses");
        let dwords = u64::from(MEMORY_PAGES) * 2;
        // The directory is in the card's memory where the host can map it
        // there: every access of a shader that walks a structure reads it
        // first, and the next node's address waits for the read. In the
        // PC's memory each was a trip over the bus.
        let directory = match host.card_mapped_buffer(crate::hostmem::Pool::Bind, dwords * 4) {
            Some((buffer, data)) => {
                crate::host::name(&buffer, || "title memory by address: directory, in the card's memory".into());
                // SAFETY: a fresh mapping of that many bytes.
                unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                tracing::debug!("title memory by address: the directory is in the card's memory");
                (buffer, data.cast::<u32>(), gpu)
            }
            None => {
                tracing::debug!(
                    "title memory by address: the host maps no buffer in the card's memory; the directory is in the PC's"
                );
                make(dwords, "directory")?
            }
        };
        #[cfg(feature = "diagnostics")]
        DIRECTORY_ON_CARD.store(
            if crate::host::heap_kind(&directory.0).contains("PC memory") { 1 } else { 2 },
            std::sync::atomic::Ordering::Relaxed,
        );
        // The faults: in the PC's memory. Shaders store to them only for a
        // page that has no copy, and the host reads them once a frame (16
        // KiB; from the card's write-combined memory that is a read over the
        // bus).
        let fault_dwords = u64::from(MEMORY_FAULTS);
        let faults = make(fault_dwords, "faults")?;
        let directory_ptr = directory.1;
        Some(Memory {
            directory,
            faults,
            copies: Copies::new(directory_ptr, u64::from(MEMORY_PAGES)),
            heaps: HashMap::new(),
            frame: u64::MAX,
            now: crate::frame::current(),
            refused: Default::default(),
        })
    }

    /// Gives the page of `address` its copy, if it has none and the memory
    /// is the title's; why not, if it has none after. A page that has one is
    /// noted used this frame.
    fn map(&mut self, address: u64, dropped: &mut Vec<Arc<Shadow>>) -> Result<(), &'static str> {
        let page = address / PAGE;
        // The last entry stays empty: addresses past the directory read it.
        if page >= self.copies.directory_pages - 1 {
            return Err("past the directory");
        }
        let n = self.copies.entry(page).0;
        if n != 0 {
            if let Some(Some(c)) = self.copies.slots.get(n as usize - 1) {
                c_used(c, self.now);
            }
            return Ok(());
        }
        let start = page * PAGE;
        // A shader's pointer, or a constant taken for an address, may be
        // anything: only memory the title has.
        if self.refused.contains(&page) {
            return Err("not the title's memory");
        }
        // A piece's address is no memory of the process's (`crate::pieces`).
        if !crate::pieces::holds(start, PAGE) && !crate::texture::committed(start as *const u8, PAGE as usize) {
            self.refused.insert(page);
            return Err("not the title's memory");
        }
        // The copy a root view at that address would get; a buffer that
        // ends inside the page is passed over for what holds all of it.
        let whole = |s: &Arc<Shadow>| s.offset_in(start).is_some_and(|_| s.left(start) >= PAGE);
        let Some(shadow) = crate::shadow::find(start, 1)
            .filter(whole)
            .or_else(|| crate::shadow::find(start, PAGE).filter(whole))
        else {
            return Err("no copy holds the page");
        };
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return Err("its copy cannot be written by shaders");
        }
        // A buffer of pieces: the section around the page.
        let section = shadow.pieces_buffer().then(|| {
            let (first, len) = shadow.span();
            let at = (start - first) / SECTION * SECTION;
            (at, SECTION.min(len - at))
        });
        let key = (shadow.copy_ptr(), section.map_or(u64::MAX, |s| s.0));
        let n = match self.copies.by_shadow.get(&key) {
            Some(&n) => n as usize,
            None => {
                let Some((n, evicted)) = self.copies.number(self.now) else {
                    NO_NUMBER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            COPIES,
                            "title memory by address: no number left for another copy (none given back: every \
                             numbered copy was named in the last frames); its pages read zeros"
                        )
                    });
                    return Err("no number left for another copy");
                };
                if let Some(evicted) = evicted {
                    dropped.push(evicted);
                }
                bump_handed(&mut self.copies.handed);
                self.copies.by_shadow.insert(key, n as u32);
                // Every page the copy holds whole, not only the one asked
                // for: a structure is more than 64 KiB.
                // shortcut: a page of a title buffer inside this one that
                // has a copy of its own is given this copy too.
                let mut pages = Vec::new();
                let (first, len) = {
                    let (first, len) = shadow.span();
                    section.map_or((first, len), |(at, n)| (first + at, n))
                };
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < self.copies.directory_pages - 1 {
                    if self.copies.entry(at / PAGE).0 == 0
                        && let Some(off) = directory_offset(at - first)
                    {
                        self.copies.fill(at / PAGE, n as u32 + 1, off);
                        pages.push((at / PAGE) as u32);
                    }
                    at += PAGE;
                }
                self.copies.slots[n] = Some(Numbered {
                    shadow: shadow.clone(),
                    id: self.copies.handed,
                    used: std::cell::Cell::new(self.now),
                    pages,
                    section,
                });
                n
            }
        };
        let offset = shadow.offset_in(start).unwrap_or(0) - section.map_or(0, |s| s.0);
        if self.copies.entry(page).0 == 0
            && let Some(off) = directory_offset(offset)
        {
            self.copies.fill(page, n as u32 + 1, off);
            if let Some(Some(c)) = self.copies.slots.get_mut(n) {
                c.pages.push(page as u32);
            }
        }
        if let Some(Some(c)) = self.copies.slots.get(n) {
            c_used(c, self.now);
        }
        Ok(())
    }

    /// The pages shaders found empty since the last frame: each gets its
    /// copy now.
    fn take_faults(&mut self, dropped: &mut Vec<Arc<Shadow>>) {
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing, a
            // number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(page);
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if !pages.is_empty() {
            // Each is an access that read 0 or was dropped.
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 50 {
                tracing::warn!(
                    pages = pages.len(),
                    first = format_args!("{:#x}", u64::from(pages[0]) * PAGE),
                    "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); the copies are made now"
                );
            }
        }
        for page in pages {
            let _ = self.map(u64::from(page) * PAGE, dropped);
        }
    }

    /// What a dispatch names: the copy around `address` and the 4 MiB
    /// after it.
    fn name(&mut self, address: u64, dropped: &mut Vec<Arc<Shadow>>) {
        let _ = self.map(address, dropped);
        let _ = self.map((address & !(CELL - 1)) + CELL, dropped);
    }
}

/// Notes copy `c` named in frame `now`.
fn c_used<S>(c: &Numbered<S>, now: u64) {
    c.used.set(c.used.get().max(now));
}

fn memory() -> std::sync::MutexGuard<'static, Option<Memory>> {
    MEMORY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Collects and unlinks numbered copies that nothing named for at least
/// [`IDLE_FRAMES`] frames, returning their [`Arc<Shadow>`] handles so the
/// caller can drop or retire them outside [`MEMORY`].
pub(crate) fn let_go_idle_collect() -> Vec<Arc<Shadow>> {
    let mut guard = memory();
    let Some(m) = guard.as_mut() else {
        return Vec::new();
    };
    let now = crate::frame::current().max(m.now);
    m.now = now;
    m.copies.evict_idle(now)
}

/// Lets go of numbered copies that nothing named for [`IDLE_FRAMES`] frames,
/// dropping or retiring their [`Shadow`] handles outside the [`MEMORY`] lock
/// so `shadow::let_go_idle()` can reclaim idle loose windows immediately.
/// Called from `host::sweep()`.
pub(crate) fn let_go_idle() {
    let evicted = let_go_idle_collect();
    if evicted.is_empty() {
        return;
    }
    let count = evicted.len();
    let bytes: u64 = evicted.iter().map(|s| s.span().1).sum();
    crate::host::trail(|| {
        format!("sweep: {count} numbered copies of title memory let go ({} KiB)", bytes >> 10)
    });
    for shadow in evicted {
        if let Ok(last) = Arc::try_unwrap(shadow) {
            crate::host::retire(last);
        }
    }
}

/// Drops the per-heap run record when a title descriptor heap's `HostHeap`
/// is destroyed (`crate::descriptor::Heap::drop`). Rare enough that the
/// lock is fine even when `MEMORY` was never made.
/// A directory offset that fits the entry's 32 bits, or `None` if a copy exceeds 4 GiB (larpcity/larp#4974).
fn directory_offset(offset: u64) -> Option<u32> {
    u32::try_from(offset).ok()
}

pub(crate) fn forget_heap(host: &HostHeap) {
    let gone = memory()
        .as_mut()
        .and_then(|m| m.heaps.remove(&(std::ptr::from_ref(host) as usize)));
    drop(gone);
}

/// Where the directory is (diagnostics): 0 not made yet, 1 the PC's
/// memory, 2 the card's.
#[cfg(feature = "diagnostics")]
static DIRECTORY_ON_CARD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the directory of title memory by address is in the PC's memory
/// (diagnostics; `None` before it is made).
#[cfg(feature = "diagnostics")]
pub(crate) fn directory_in_pc() -> Option<bool> {
    match DIRECTORY_ON_CARD.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// What a program that reads title memory by address may reach, for the
/// timing run's report on the slowest programs (diagnostics): the heaps of
/// the directory and the fault notes, and the numbered copies by
/// placement (how many, MB), with those named this frame apart.
#[cfg(feature = "diagnostics")]
pub(crate) fn where_text() -> String {
    let guard = memory();
    let Some(m) = guard.as_ref() else {
        return "directory not made yet".into();
    };
    let mut by: Vec<(&'static str, u64, u64, u64, u64)> = Vec::new();
    for c in m.copies.slots.iter().flatten() {
        let (_, len) = c.span();
        let now = c.used.get() == m.now;
        let place = c.shadow.placement();
        match by.iter_mut().find(|b| b.0 == place) {
            Some(b) => {
                b.1 += 1;
                b.2 += len;
                b.3 += u64::from(now);
                b.4 += if now { len } else { 0 };
            }
            None => by.push((place, 1, len, u64::from(now), if now { len } else { 0 })),
        }
    }
    let copies: Vec<String> = by
        .iter()
        .map(|(p, n, len, n_now, len_now)| {
            format!("{p} {n} ({:.1} MB; named this frame {n_now}, {:.1} MB)", *len as f64 / 1e6, *len_now as f64 / 1e6)
        })
        .collect();
    format!(
        "directory {}, fault notes {}, numbered copies by placement: {}",
        crate::host::heap_kind(&m.directory.0),
        crate::host::heap_kind(&m.faults.0),
        copies.join(", ")
    )
}

/// Copies numbered now, of them named in the last [`IDLE_FRAMES`] frames,
/// how many can be, and since the last call: numbers given back, pages
/// left without a copy for want of a number (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn numbered() -> (usize, usize, u32, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (now, recent) = memory().as_ref().map_or((0, 0), |m| {
        let now = crate::frame::current();
        let live = m.copies.slots.iter().flatten();
        (live.clone().count(), live.filter(|c| c.used.get() + IDLE_FRAMES > now).count())
    });
    (now, recent, COPIES, GIVEN_BACK.swap(0, Relaxed), NO_NUMBER.swap(0, Relaxed))
}

/// The report's line of title memory by address (diagnostics): the numbered copies and what
/// the lists of shaders that read it asked of the refreshes ([`WHOLE`]) since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if memory().is_none() {
        return;
    }
    let (copies, recent, cap, given_back, no_number) = numbered();
    let w: [u64; 5] = std::array::from_fn(|i| WHOLE[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / frames / (1 << 20) as f64;
    tracing::debug!(
        "  title memory by address: numbered copies {copies} of {cap}, {recent} of them named in the last \
         {IDLE_FRAMES} frames; per frame {:.1} numbers given back, {:.1} pages left without a copy for want of a \
         number, {:.1} lists looked over the numbered copies and brought {:.0} copies up to date ({:.1} MB), left \
         out {:.0} named by none in the last {IDLE_FRAMES} frames ({:.1} MB)",
        per(given_back),
        per(no_number),
        per(w[W_LISTS]),
        per(w[W_REFRESHED]),
        mb(w[W_REFRESHED + 1]),
        per(w[W_IDLE]),
        mb(w[W_IDLE + 1]),
    );
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name gets its copies (`addresses`: its root views;
/// `constants`: its root constants, see the module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted (and, with `writes`, copied back after). None if the host
/// cannot hold it; the draw is then dropped.
/// Moves at each new frame and at every hand-out or give-back of a copy
/// number (`Copies::handed`): `ready`'s answer for a list can change with
/// either, so [`ready_cached`] may reuse an answer only while this has not moved.
static MEMORY_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// One hand-out or give-back of a copy number: `handed` and [`MEMORY_GEN`].
fn bump_handed(handed: &mut u64) {
    *handed += 1;
    MEMORY_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Per-`State` cache for [`ready_cached`], cleared on `State::reset()` and
/// when the view heap changes.
#[derive(Clone)]
pub(crate) struct ReadyCache {
    list_id: u64,
    heap_key: usize,
    frame: u64,
    epoch: u64,
    addr_hash: u64,
    const_hash: u64,
    writes: bool,
    ready: Ready,
}

impl ReadyCache {
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        list_id: u64,
        heap_key: usize,
        frame: u64,
        epoch: u64,
        addr_hash: u64,
        const_hash: u64,
        writes: bool,
    ) -> bool {
        self.list_id == list_id
            && self.heap_key == heap_key
            && self.frame == frame
            && self.epoch == epoch
            && self.addr_hash == addr_hash
            && self.const_hash == const_hash
            && self.writes == writes
    }
}

fn slice_hash<T: std::hash::Hash>(slice: &[T]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    slice.hash(&mut h);
    h.finish()
}

/// Cached wrapper around [`ready`] that skips locking `memory()` when
/// `(list.id(), heap, frame, MEMORY_GEN, addresses, constants, writes)` is unchanged.
pub(crate) fn ready_cached(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    constants: &[u32],
    writes: bool,
    cache: &mut Option<ReadyCache>,
) -> Option<Ready> {
    let list_id = list.id();
    let heap_key = std::ptr::from_ref(heap) as usize;
    let frame = crate::frame::current();
    let epoch = MEMORY_GEN.load(std::sync::atomic::Ordering::Acquire);
    let addr_hash = slice_hash(addresses);
    let const_hash = slice_hash(constants);
    if let Some(c) = cache.as_ref()
        && c.matches(list_id, heap_key, frame, epoch, addr_hash, const_hash, writes)
    {
        return Some(c.ready.clone());
    }
    let r = ready(list, heap, addresses, constants, writes)?;
    *cache = Some(ReadyCache {
        list_id,
        heap_key,
        frame,
        epoch,
        addr_hash,
        const_hash,
        writes,
        ready: r.clone(),
    });
    Some(r)
}

pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    constants: &[u32],
    writes: bool,
) -> Option<Ready> {
    let mut guard = memory();
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    m.now = frame;
    let mut dropped = Vec::new();
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.take_faults(&mut dropped);
        MEMORY_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    for &address in addresses {
        m.name(address, &mut dropped);
    }
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units. A constant that only looks like one names
    // memory nothing reads; one that is not the title's memory is refused.
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0xFF).contains(&high)
            && c >= 0x1_0000
        {
            m.name(u64::from(c) | u64::from(high) << 32, &mut dropped);
        }
        if c >= 0x0100_0000 {
            m.name(u64::from(c) << 8, &mut dropped);
        }
    }
    let key = std::ptr::from_ref(heap) as usize;
    if !m.heaps.contains_key(&key) {
        // Held for the heap's life: not given back with a list's slots.
        let base = heap.dynamic(COPIES + 1)?;
        heap.null_raw_uav_at(base);
        m.heaps.insert(key, HeapRun { base, shown: Vec::new(), handed: 0 });
    }
    let handed = m.copies.handed;
    let slots = &m.copies.slots;
    let Some(run) = m.heaps.get_mut(&key) else {
        drop(guard);
        drop(dropped);
        return None;
    };
    if run.handed != handed {
        // Slots of numbers handed out (or given back) since: the copy that
        // has the number now, or the null view.
        run.shown.resize(slots.len(), 0);
        for (n, c) in slots.iter().enumerate() {
            let id = c.as_ref().map_or(0, |c| c.id);
            if run.shown[n] == id {
                continue;
            }
            match c {
                Some(c) => {
                    let (_, len) = c.span();
                    let at = c.section.map_or(0, |s| s.0);
                    heap.raw_uav_at(run.base + 1 + n as u32, &c.shadow.buffer, at, len);
                }
                None => heap.null_raw_uav_at(run.base + 1 + n as u32),
            }
            run.shown[n] = id;
        }
        run.handed = handed;
    }
    let base = run.base;
    const READ: usize = usize::MAX - 0x6d;
    let first_read = list.first_use(READ);
    // Each copy once per list, whichever list numbered it. The title records
    // its lists on several threads, so a copy can be numbered by another list
    // (or by the frame's fault notes) after this list's first dispatch: this
    // list's shaders reach it through the directory all the same, and a copy
    // it has not brought up to date, or not declared written, would be read
    // as it stands and its stores never looked for. Keyed by hand-out (a
    // number given back and handed out again is another copy), and looked
    // over only when numbers were handed out since the list last looked.
    // Keys: bits 63 and 62 set, then the kind in bits 61..59, apart from
    // textures' and the others'.
    //
    // Not every numbered copy: not one nothing named in the last
    // [`IDLE_FRAMES`] frames (by a root view, a constant or a fault). Before,
    // every list with such a shader brought all of them up to date: the 1,023
    // copies of one run, over 4 GB a list, most of the 31 GB a frame asked of
    // the refreshes.
    // shortcut: a shader that reaches a page of an idle copy through a
    // pointer it read (no root view, no constant, no fault: the page has its
    // copy) reads it as it stands; the copy is brought up to date again once
    // something names it.
    let key = |kind: usize, value: u64| 3 << 62 | kind << 59 | (value as usize & ((1 << 59) - 1));
    let looks = [(0, 2, true), (1, 3, writes)];
    let now = m.now;
    for (epoch, each, wanted) in looks {
        if !wanted || !list.first_use(key(epoch, handed)) {
            continue;
        }
        let count = |w: usize, bytes: u64| {
            WHOLE[w].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WHOLE[w + 1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        };
        if each == 2 {
            WHOLE[W_LISTS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for c in m.copies.slots.iter().flatten() {
            if !list.first_use(key(each, c.id)) {
                continue;
            }
            let (start, len) = c.span();
            if now.saturating_sub(c.used.get()) >= IDLE_FRAMES {
                if each == 2 {
                    count(W_IDLE, len);
                }
                continue;
            }
            if each == 2 {
                count(W_REFRESHED, len);
                c.shadow.refresh(list, start, len, Ask::sizeless(Who::RtWhole));
            } else if c.shadow.uploaded() {
                // A buffer object the title made for the CPU to write and the
                // GPU to read: that a program storing by address could reach
                // its copy through the directory is not a write of it
                // (counted).
                crate::bufobj::directory_declared();
            } else {
                c.shadow.gpu_writes(list, start, len);
            }
        }
    }
    if first_read {
        list.keep(&m.directory.0);
        list.keep(&m.faults.0);
    }
    let directory = m.directory.2;
    let faults = m.faults.2;
    drop(guard);
    drop(dropped);
    Some(Ready { directory, faults, base })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn insert_copy(
        copies: &mut Copies<Arc<u32>>,
        shadow: &Arc<u32>,
        pages: &[u32],
        used: u64,
        section: Option<(u64, u64)>,
    ) -> usize {
        let (slot, evicted) = copies.number(used).expect("slot");
        assert!(evicted.is_none());
        copies.handed += 1;
        let key = (shadow.copy_ptr(), section.map_or(u64::MAX, |s| s.0));
        copies.by_shadow.insert(key, slot as u32);
        for (idx, &page) in pages.iter().enumerate() {
            copies.fill(u64::from(page), slot as u32 + 1, (idx as u32) * (PAGE as u32));
        }
        copies.slots[slot] = Some(Numbered {
            shadow: shadow.clone(),
            id: copies.handed,
            used: std::cell::Cell::new(used),
            pages: pages.to_vec(),
            section,
        });
        slot
    }

    #[test]
    fn evict_idle_drops_stale_copies_and_keeps_active_ones() {
        const PAGES: u64 = 16;
        let mut backing = vec![0u32; (PAGES as usize) * 2];
        let mut copies = Copies::<Arc<u32>>::new(backing.as_mut_ptr(), PAGES);

        let idle_shadow = Arc::new(10u32);
        let active_shadow = Arc::new(20u32);
        let idle_slot = insert_copy(&mut copies, &idle_shadow, &[1, 2], 10, None);
        let active_slot = insert_copy(&mut copies, &active_shadow, &[4, 5], 15, Some((0, 2 * PAGE)));
        assert_eq!(idle_slot, 0);
        assert_eq!(active_slot, 1);
        assert_eq!(copies.entry(1), (1, 0));
        assert_eq!(copies.entry(2), (1, PAGE as u32));
        assert_eq!(copies.entry(4), (2, 0));
        assert_eq!(Arc::strong_count(&idle_shadow), 2);
        assert_eq!(Arc::strong_count(&active_shadow), 2);

        // Before IDLE_FRAMES (8), neither copy is evicted.
        let early = copies.evict_idle(10 + IDLE_FRAMES - 1);
        assert!(early.is_empty());
        assert_eq!(copies.slots.iter().flatten().count(), 2);

        // At 10 + IDLE_FRAMES, idle_shadow is evicted while active_shadow stays.
        let handed_before = copies.handed;
        let evicted = copies.evict_idle(10 + IDLE_FRAMES);
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0], &idle_shadow));
        assert!(copies.handed > handed_before, "give_back must advance handed so heaps null out slot");
        assert!(copies.slots[idle_slot].is_none());
        assert!(copies.slots[active_slot].is_some());
        assert_eq!(copies.entry(1), (0, 0));
        assert_eq!(copies.entry(2), (0, 0));
        assert_eq!(backing[2], 0);
        assert_eq!(backing[4], 0);
        assert_eq!(copies.entry(4), (2, 0));
        assert_eq!(copies.entry(5), (2, PAGE as u32));
        assert!(!copies.by_shadow.contains_key(&(idle_shadow.copy_ptr(), u64::MAX)));
        assert!(copies.by_shadow.contains_key(&(active_shadow.copy_ptr(), 0)));
        assert_eq!(copies.free, vec![idle_slot as u32]);

        // Dropping collected handles outside the lock releases the pin on the underlying shadow.
        drop(evicted);
        assert_eq!(Arc::strong_count(&idle_shadow), 1);
        assert_eq!(Arc::strong_count(&active_shadow), 2);

        // Next number allocation reuses the freed slot.
        let replacement = Arc::new(30u32);
        let reused_slot = insert_copy(&mut copies, &replacement, &[7], 20, None);
        assert_eq!(reused_slot, idle_slot);
        assert_eq!(copies.entry(7), (idle_slot as u32 + 1, 0));
        assert!(copies.free.is_empty());
    }

    #[test]
    fn evict_idle_handles_now_before_used_and_preserves_directory_owned_by_other_slot() {
        const PAGES: u64 = 8;
        let mut backing = vec![0u32; (PAGES as usize) * 2];
        let mut copies = Copies::<Arc<u32>>::new(backing.as_mut_ptr(), PAGES);

        let a = Arc::new(1u32);
        let b = Arc::new(2u32);
        let slot_a = insert_copy(&mut copies, &a, &[2], 12, None);
        let slot_b = insert_copy(&mut copies, &b, &[3], 15, None);
        // Simulate page 2 later overwritten in directory by slot_b (e.g. mixed buffer boundary).
        copies.fill(2, slot_b as u32 + 1, 0);

        // Safe when `now < used` (saturating_sub).
        assert!(copies.evict_idle(0).is_empty());

        let evicted = copies.evict_idle(12 + IDLE_FRAMES);
        assert_eq!(evicted.len(), 1);
        assert!(copies.slots[slot_a].is_none());
        // Directory entry 2 now belongs to slot_b, so evicting slot_a must not clear it.
        assert_eq!(copies.entry(2), (slot_b as u32 + 1, 0));
        assert_eq!(copies.entry(3), (slot_b as u32 + 1, 0));
        assert_eq!(backing[4], slot_b as u32 + 1);
    }

    #[test]
    fn ready_cache_requires_matching_heap_key() {
        let entry = ReadyCache {
            list_id: 7,
            heap_key: 0x1000,
            frame: 42,
            epoch: 9,
            addr_hash: 11,
            const_hash: 13,
            writes: true,
            ready: Ready { directory: 0x2000, faults: 0x3000, base: 5 },
        };
        assert!(entry.matches(7, 0x1000, 42, 9, 11, 13, true));
        assert!(!entry.matches(7, 0x2000, 42, 9, 11, 13, true));
    }
}
