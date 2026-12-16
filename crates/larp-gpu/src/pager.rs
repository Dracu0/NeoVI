//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and
//! maps pool pages under them with page-mapping calls on its own copy
//! queue. Here the windows are one
//! arena of ordinary title memory, write-watched like any plain reservation
//! (`crate::watch`), and nothing is mapped or unmapped in it: the
//! front end replaces the pager's entry points whole (`apps/larp`
//! `hooks::stream_pager`) and they call this module. `xmem_pager_init`
//! publishes the arena as both windows, so every address the title derives
//! from them (window B to A and back) is the arena address itself; the
//! title's own windows stay reserved and idle.
//!
//! **The arena.** A reservation of the window's size in the title's own
//! window's address range, made by the runtime as the title's plain
//! reservations are (`larp_hle` xmem `XMemVirtualAlloc`, registered in
//! `crate::regions`). Its pages are committed where the title's pager
//! mapped pool pages and decommitted where it unmapped them: a block's
//! first pages, as many as its chunk's size rounded to 64 KiB (the title
//! maps no more of a block), and a small page, at the hand-out; all of them
//! when the block or the emptied small page goes back to the free ones
//! (one a storage read still writes: when it leaves its rest). So what the
//! process has committed of the arena is what is handed out, and a title
//! or layer access to memory given back faults as it would on the console
//! once the unmap ran, where it read whatever the next owner wrote. The
//! layer's own reads of title memory at an address it holds from before a
//! release go through the kernel and fail there (`crate::safecopy`). Two
//! of its accesses come after the recording. The rectangle expansion
//! (`crate::draw`) reads its vertices at the submission: a streamed
//! buffer's only where a pipeline got no rectangle stage and its vertex
//! buffer is a piece (the pieces' line counts those reads). It reads a
//! piece's system copy with a copy that fails instead of faulting
//! (`crate::safecopy` `copy_known`): a page decommitted by then leaves the
//! rectangles zeroed and not drawn (counted in the pieces' line), and one
//! handed out again holds the next owner's bytes, as on the console. A
//! read-back's rows (`crate::host` `read_backs`) are written to the
//! address of the title's buffer object, which for a streamed buffer is
//! its piece's and no memory at all (`crate::pieces`).
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over the arena's pages ([`Buddy`]); the lowest free address
//!   that fits is taken.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! the title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block costs
//! its chunk's size rounded to 64 KiB, a new small page adds 64 KiB, and an
//! emptied small page takes it back. A map reserves its
//! blocks' budget first; small chunks reuse existing pages before charging
//! for a new one. Any budget refusal sets `g_mem_stream_starved`, and a
//! failed map returns its reservation and all its hand-outs. The peak is
//! kept. This module keeps its own count from what it holds, for the frame
//! line beside the title's.
//!
//! **The GPU side.** Nothing of the arena is on the card: a buffer whose
//! memory lies in it has a piece of the layer's buffers (`crate::pieces`),
//! made from its bytes there and released when the memory comes back here
//! (a block, a small page's slots), and the ray-tracing structures named
//! in that memory end with it (`crate::rt::released`). Mip levels hold no
//! range of the arena: they are held under handles (`crate::mips`). A
//! loaded texture's bytes come with its chunk and go to the card under a
//! handle at the place; the pages that hold nothing else stay handed out
//! and committed, their content given up (`crate::streamed::placed`). Where
//! the title's pager would have unmapped pages of window B, the texture
//! events hear it (`crate::texevents::unmapped`).
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! Here a block or an emptied small page that a read the layer serves still
//! writes ([`install`]'s question, answered by the storage queue) rests
//! until it does not, and is looked at again before the next block is taken.
//! The title's count leaves at the release, as the title's does.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused and said
//! loudly ([`breach`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{self, Relaxed}};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

/// Maximum committed bytes retained in the per-order warm LIFO pool under healthy commit headroom.
const WARM_CAP_NORMAL: u64 = 512 << 20;
/// Reduced warm pool cap when system commit headroom drops below [`HEADROOM_LOW`].
const WARM_CAP_LOW: u64 = 128 << 20;
/// Warm pool cap when system commit headroom drops below [`HEADROOM_CRITICAL`].
const WARM_CAP_CRITICAL: u64 = 0;
/// Idle age after which committed warm-pool blocks are reclaimed down to [`WARM_IDLE_TARGET`].
const WARM_IDLE_MS: u64 = 15_000;
/// Warm-pool byte target retained after healthy idle aging.
const WARM_IDLE_TARGET: u64 = 64 << 20;
/// Maximum blocks reclaimed per 1 s tick during healthy idle aging.
const WARM_IDLE_BATCH: usize = 32;
/// Maximum blocks reclaimed per 1 s tick under low-RAM pressure (target 0).
const WARM_LOW_RAM_BATCH: usize = 128;
/// Minimum capacity above which sparse warm-pool metadata collections shrink.
const WARM_SHRINK_MIN_CAP: usize = 64;
const HEADROOM_LOW: u64 = 6 << 30;
const HEADROOM_CRITICAL: u64 = 3 << 30;
const HEADROOM_REFRESH: Duration = Duration::from_millis(250);

static ARENA_GEN: AtomicU64 = AtomicU64::new(0);
static ARENA_LIFECYCLE: Mutex<()> = Mutex::new(());
static ACTIVE_DECOMMITS: AtomicUsize = AtomicUsize::new(0);
static DECOMMIT_WAIT: Mutex<()> = Mutex::new(());
static DECOMMIT_CV: Condvar = Condvar::new();
static WARM_CAP_CACHE: Mutex<Option<WarmCapCache>> = Mutex::new(None);
static LAST_WARM_CAP: AtomicU64 = AtomicU64::new(WARM_CAP_NORMAL);
const MAX_RECLAIM_RETRIES: usize = 2;

#[cfg(test)]
const TEST_HEADROOM_LIVE: u64 = u64::MAX;
#[cfg(test)]
const TEST_HEADROOM_NONE: u64 = u64::MAX - 1;
#[cfg(test)]
static TEST_HEADROOM: AtomicU64 = AtomicU64::new(TEST_HEADROOM_LIVE);

#[derive(Clone, Copy)]
struct WarmCapCache {
    checked: std::time::Instant,
    cap: u64,
}

fn explicit_keep_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let explicit = std::env::var("LARP_ARENA_KEEP").ok().and_then(|v| v.trim().parse::<u64>().ok())?;
        let bytes = explicit.min(1 << 20) << 20;
        tracing::info!(
            mb = explicit,
            "streamed memory: warm arena pool capped at {explicit} MB (LARP_ARENA_KEEP)"
        );
        Some(bytes)
    })
}

fn warm_cap_for_headroom(headroom: Option<u64>) -> u64 {
    match headroom {
        None => WARM_CAP_NORMAL,
        Some(h) if h < HEADROOM_CRITICAL => WARM_CAP_CRITICAL,
        Some(h) if h < HEADROOM_LOW => WARM_CAP_LOW,
        Some(_) => WARM_CAP_NORMAL,
    }
}

fn read_commit_headroom() -> Option<u64> {
    #[cfg(test)]
    {
        let v = TEST_HEADROOM.load(Relaxed);
        if v == TEST_HEADROOM_NONE {
            return None;
        }
        if v != TEST_HEADROOM_LIVE {
            return Some(v);
        }
    }
    crate::host::available_commit_headroom()
}

/// Samples the warm pool byte cap using a 250 ms cached system commit reading.
/// Must be called outside `STATE` and `Locked`.
fn cached_warm_cap() -> u64 {
    #[cfg(test)]
    if TEST_HEADROOM.load(Relaxed) != TEST_HEADROOM_LIVE {
        return warm_cap_for_headroom(read_commit_headroom());
    }
    if crate::heaps::low_ram() {
        return WARM_CAP_CRITICAL;
    }
    let apply_explicit = |cap: u64| match explicit_keep_cap() {
        Some(limit) if cap > 0 => cap.min(limit),
        _ => cap,
    };
    let now = std::time::Instant::now();
    if let Ok(guard) = WARM_CAP_CACHE.try_lock() {
        if let Some(c) = *guard
            && now.saturating_duration_since(c.checked) < HEADROOM_REFRESH
        {
            return apply_explicit(c.cap);
        }
        drop(guard);
        let cap = warm_cap_for_headroom(read_commit_headroom());
        LAST_WARM_CAP.store(cap, Relaxed);
        if let Ok(mut guard) = WARM_CAP_CACHE.try_lock() {
            *guard = Some(WarmCapCache { checked: now, cap });
        }
        return apply_explicit(cap);
    }
    apply_explicit(LAST_WARM_CAP.load(Relaxed))
}

const WARM_NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct WarmNode {
    page: u32,
    order: u8,
    committed: u32,
    returned_ms: u64,
    age_prev: u32,
    age_next: u32,
    ord_prev: u32,
    ord_next: u32,
    exact_prev: u32,
    exact_next: u32,
}

#[derive(Clone, Copy, Debug)]
struct PendingDecommit {
    page: u32,
    order: Option<usize>,
    committed: u32,
}

struct DecommitGuard;

impl DecommitGuard {
    fn acquire() -> Self {
        ACTIVE_DECOMMITS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for DecommitGuard {
    fn drop(&mut self) {
        if ACTIVE_DECOMMITS.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = DECOMMIT_WAIT.lock().unwrap_or_else(|e| e.into_inner());
            DECOMMIT_CV.notify_all();
        }
    }
}

fn wait_pending_decommits() {
    if ACTIVE_DECOMMITS.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = DECOMMIT_WAIT.lock().unwrap_or_else(|e| e.into_inner());
    while ACTIVE_DECOMMITS.load(Ordering::Acquire) != 0 {
        guard = DECOMMIT_CV.wait(guard).unwrap_or_else(|e| e.into_inner());
    }
}

struct PendingBatch {
    base: usize,
    arena_gen: u64,
    items: Vec<PendingDecommit>,
    _guard: DecommitGuard,
}

/// Per-order LIFO pool of committed-but-unused arena blocks with O(1) exact
/// `(order, committed)` lookup and O(1) global oldest eviction.
struct WarmPool {
    nodes: Vec<WarmNode>,
    free_indices: Vec<u32>,
    age_head: u32,
    age_tail: u32,
    by_order: [u32; MAX_ORDER + 1],
    by_exact: HashMap<(u8, u32), u32>,
    bytes: u64,
    len: usize,
}

impl WarmPool {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_indices: Vec::new(),
            age_head: WARM_NONE,
            age_tail: WARM_NONE,
            by_order: [WARM_NONE; MAX_ORDER + 1],
            by_exact: HashMap::new(),
            bytes: 0,
            len: 0,
        }
    }

    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, page: u32, order: usize, committed: u32) -> bool {
        self.push_at(page, order, committed, crate::host::now_ms())
    }

    fn push_at(&mut self, page: u32, order: usize, committed: u32, returned_ms: u64) -> bool {
        let Some(order_u8) = u8::try_from(order).ok().filter(|_| order <= MAX_ORDER) else {
            return false;
        };
        if committed == 0 || committed > (1u32 << order) {
            return false;
        }
        let reused = self.free_indices.pop();
        let idx = match reused {
            Some(idx) => idx,
            None => {
                let Some(idx) = u32::try_from(self.nodes.len()).ok().filter(|&i| i != WARM_NONE) else {
                    return false;
                };
                idx
            }
        };

        let age_prev = self.age_tail;
        if age_prev != WARM_NONE {
            self.nodes[age_prev as usize].age_next = idx;
        } else {
            self.age_head = idx;
        }
        self.age_tail = idx;

        let ord_prev = self.by_order[order];
        if ord_prev != WARM_NONE {
            self.nodes[ord_prev as usize].ord_next = idx;
        }
        self.by_order[order] = idx;

        let exact_prev = if order > 0 {
            let prev = self.by_exact.insert((order_u8, committed), idx).unwrap_or(WARM_NONE);
            if prev != WARM_NONE {
                self.nodes[prev as usize].exact_next = idx;
            }
            prev
        } else {
            WARM_NONE
        };

        let node = WarmNode {
            page,
            order: order_u8,
            committed,
            returned_ms,
            age_prev,
            age_next: WARM_NONE,
            ord_prev,
            ord_next: WARM_NONE,
            exact_prev,
            exact_next: WARM_NONE,
        };
        if reused.is_some() {
            self.nodes[idx as usize] = node;
        } else {
            self.nodes.push(node);
        }

        let block_bytes = u64::from(committed).saturating_mul(PAGE as u64);
        self.bytes = self.bytes.saturating_add(block_bytes);
        self.len += 1;
        true
    }

    fn unlink(&mut self, idx: u32) -> (u32, usize, u32) {
        let node = self.nodes[idx as usize];
        let order = usize::from(node.order);

        if node.age_prev != WARM_NONE {
            self.nodes[node.age_prev as usize].age_next = node.age_next;
        } else {
            self.age_head = node.age_next;
        }
        if node.age_next != WARM_NONE {
            self.nodes[node.age_next as usize].age_prev = node.age_prev;
        } else {
            self.age_tail = node.age_prev;
        }

        if node.ord_prev != WARM_NONE {
            self.nodes[node.ord_prev as usize].ord_next = node.ord_next;
        }
        if node.ord_next != WARM_NONE {
            self.nodes[node.ord_next as usize].ord_prev = node.ord_prev;
        } else {
            self.by_order[order] = node.ord_prev;
        }

        if node.order > 0 {
            if node.exact_prev != WARM_NONE {
                self.nodes[node.exact_prev as usize].exact_next = node.exact_next;
            }
            if node.exact_next != WARM_NONE {
                self.nodes[node.exact_next as usize].exact_prev = node.exact_prev;
            } else if node.exact_prev != WARM_NONE {
                if let Some(tail) = self.by_exact.get_mut(&(node.order, node.committed)) {
                    *tail = node.exact_prev;
                }
            } else {
                self.by_exact.remove(&(node.order, node.committed));
            }
        }

        let slot = &mut self.nodes[idx as usize];
        slot.age_prev = WARM_NONE;
        slot.age_next = WARM_NONE;
        slot.ord_prev = WARM_NONE;
        slot.ord_next = WARM_NONE;
        slot.exact_prev = WARM_NONE;
        slot.exact_next = WARM_NONE;
        self.free_indices.push(idx);
        self.len -= 1;
        let bytes = u64::from(node.committed).saturating_mul(PAGE as u64);
        self.bytes = self.bytes.saturating_sub(bytes);
        (node.page, order, node.committed)
    }

    /// Pops the newest exact `(order, needed_committed)` warm block in O(1), or falls back to
    /// the newest warm block in `order` when no exact match is present.
    fn pop_for(&mut self, order: usize, needed_committed: u32) -> Option<(u32, u32)> {
        let top = *self.by_order.get(order)?;
        if top == WARM_NONE {
            return None;
        }
        let chosen = if self.nodes[top as usize].committed == needed_committed {
            top
        } else if order > 0 {
            self.by_exact.get(&(order as u8, needed_committed)).copied().unwrap_or(top)
        } else {
            top
        };
        let (page, _, committed) = self.unlink(chosen);
        Some((page, committed))
    }

    fn evict_oldest(&mut self, pending: &mut Vec<PendingDecommit>) -> bool {
        if self.age_head == WARM_NONE {
            return false;
        }
        let (page, order, committed) = self.unlink(self.age_head);
        pending.push(PendingDecommit { page, order: Some(order), committed });
        add(WARM_EVICTED, 1);
        true
    }

    fn evict_over(&mut self, cap: u64, pending: &mut Vec<PendingDecommit>) {
        while self.bytes > cap {
            if !self.evict_oldest(pending) {
                break;
            }
        }
        self.shrink_if_sparse();
    }

    fn evict_idle(
        &mut self,
        now_ms: u64,
        max_idle_ms: u64,
        target_bytes: u64,
        max_blocks: usize,
        pending: &mut Vec<PendingDecommit>,
    ) {
        let mut evicted = 0usize;
        while evicted < max_blocks && self.bytes > target_bytes {
            let head = self.age_head;
            if head == WARM_NONE {
                break;
            }
            if max_idle_ms > 0
                && now_ms.saturating_sub(self.nodes[head as usize].returned_ms) < max_idle_ms
            {
                break;
            }
            if !self.evict_oldest(pending) {
                break;
            }
            evicted += 1;
        }
        self.shrink_if_sparse();
    }

    fn shrink_if_sparse(&mut self) {
        if self.len == 0 {
            self.nodes.clear();
            self.free_indices.clear();
            self.by_exact.clear();
            if self.nodes.capacity() > WARM_SHRINK_MIN_CAP {
                self.nodes.shrink_to_fit();
            }
            if self.free_indices.capacity() > WARM_SHRINK_MIN_CAP {
                self.free_indices.shrink_to_fit();
            }
            if self.by_exact.capacity() > WARM_SHRINK_MIN_CAP {
                self.by_exact.shrink_to_fit();
            }
            return;
        }
        if self.by_exact.capacity() > WARM_SHRINK_MIN_CAP
            && self.by_exact.len().saturating_mul(4) < self.by_exact.capacity()
        {
            self.by_exact.shrink_to_fit();
        }
        if self.nodes.len() > WARM_SHRINK_MIN_CAP
            && self.len.saturating_mul(4) < self.nodes.len()
        {
            self.compact_nodes();
        }
    }

    fn compact_nodes(&mut self) {
        let mut rebuilt = WarmPool::new();
        rebuilt.nodes.reserve(self.len);
        let mut cur = self.age_head;
        while cur != WARM_NONE {
            let n = self.nodes[cur as usize];
            let ok = rebuilt.push_at(n.page, usize::from(n.order), n.committed, n.returned_ms);
            debug_assert!(ok);
            cur = n.age_next;
        }
        *self = rebuilt;
    }

    fn drain_all(&mut self, pending: &mut Vec<PendingDecommit>) -> u64 {
        let mut drained = 0u64;
        let mut cur = self.age_head;
        while cur != WARM_NONE {
            let node = self.nodes[cur as usize];
            pending.push(PendingDecommit {
                page: node.page,
                order: Some(usize::from(node.order)),
                committed: node.committed,
            });
            drained += 1;
            cur = node.age_next;
        }
        self.nodes.clear();
        self.free_indices.clear();
        self.age_head = WARM_NONE;
        self.age_tail = WARM_NONE;
        self.by_order.fill(WARM_NONE);
        self.by_exact.clear();
        self.bytes = 0;
        self.len = 0;
        self.shrink_if_sparse();
        drained
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        assert_eq!(self.len + self.free_indices.len(), self.nodes.len());
        let mut is_free = vec![false; self.nodes.len()];
        for &idx in &self.free_indices {
            let i = idx as usize;
            assert!(i < self.nodes.len(), "free index {idx} out of bounds");
            assert!(!is_free[i], "duplicate free index {idx}");
            is_free[i] = true;
            let n = self.nodes[i];
            assert_eq!(n.age_prev, WARM_NONE);
            assert_eq!(n.age_next, WARM_NONE);
            assert_eq!(n.ord_prev, WARM_NONE);
            assert_eq!(n.ord_next, WARM_NONE);
            assert_eq!(n.exact_prev, WARM_NONE);
            assert_eq!(n.exact_next, WARM_NONE);
        }

        let mut age_rank = vec![usize::MAX; self.nodes.len()];
        let mut age_order = Vec::with_capacity(self.len);
        let mut sum_bytes = 0u64;
        if self.len == 0 {
            assert_eq!(self.age_head, WARM_NONE);
            assert_eq!(self.age_tail, WARM_NONE);
            assert_eq!(self.bytes, 0);
        } else {
            assert_ne!(self.age_head, WARM_NONE);
            assert_ne!(self.age_tail, WARM_NONE);
            let mut cur = self.age_head;
            let mut prev = WARM_NONE;
            while cur != WARM_NONE {
                assert!(age_order.len() < self.nodes.len(), "cycle in age list");
                let i = cur as usize;
                assert!(!is_free[i], "freed node {cur} in age list");
                assert_eq!(age_rank[i], usize::MAX, "duplicate node {cur} in age list");
                let n = self.nodes[i];
                assert_eq!(n.age_prev, prev);
                assert!(usize::from(n.order) <= MAX_ORDER);
                assert!(n.committed > 0 && n.committed <= (1u32 << n.order));
                if n.order == 0 {
                    assert_eq!(n.exact_prev, WARM_NONE);
                    assert_eq!(n.exact_next, WARM_NONE);
                }
                age_rank[i] = age_order.len();
                age_order.push(cur);
                sum_bytes += u64::from(n.committed) * PAGE as u64;
                prev = cur;
                cur = n.age_next;
            }
            assert_eq!(prev, self.age_tail);
        }
        assert_eq!(age_order.len(), self.len);
        assert_eq!(sum_bytes, self.bytes);

        let mut back_cur = self.age_tail;
        for &expected in age_order.iter().rev() {
            assert_eq!(back_cur, expected);
            back_cur = self.nodes[back_cur as usize].age_prev;
        }
        assert_eq!(back_cur, WARM_NONE);

        let mut visited_ord = vec![false; self.nodes.len()];
        let mut ord_count = 0usize;
        for (order, &tail) in self.by_order.iter().enumerate() {
            if tail == WARM_NONE {
                continue;
            }
            assert_eq!(self.nodes[tail as usize].ord_next, WARM_NONE);
            let mut rev_nodes = Vec::new();
            let mut cur = tail;
            let mut next = WARM_NONE;
            while cur != WARM_NONE {
                assert!(rev_nodes.len() < self.nodes.len(), "cycle in ord list {order}");
                let i = cur as usize;
                assert!(!is_free[i]);
                assert!(!visited_ord[i]);
                visited_ord[i] = true;
                let n = self.nodes[i];
                assert_eq!(usize::from(n.order), order);
                assert_eq!(n.ord_next, next);
                rev_nodes.push(cur);
                next = cur;
                cur = n.ord_prev;
            }
            let mut prev_rank = None;
            let mut fwd_cur = *rev_nodes.last().unwrap();
            for &expected in rev_nodes.iter().rev() {
                assert_eq!(fwd_cur, expected);
                let rank = age_rank[fwd_cur as usize];
                if let Some(pr) = prev_rank {
                    assert!(pr < rank, "ord list {order} out of LIFO/age order");
                }
                prev_rank = Some(rank);
                fwd_cur = self.nodes[fwd_cur as usize].ord_next;
            }
            assert_eq!(fwd_cur, WARM_NONE);
            ord_count += rev_nodes.len();
        }
        assert_eq!(ord_count, self.len);

        let mut expected_exact: HashMap<(u8, u32), usize> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if !is_free[i] && n.order > 0 {
                *expected_exact.entry((n.order, n.committed)).or_insert(0) += 1;
            }
        }
        assert_eq!(self.by_exact.len(), expected_exact.len());
        let mut visited_exact = vec![false; self.nodes.len()];
        for (&(k_order, k_committed), &tail) in &self.by_exact {
            assert!(k_order > 0 && usize::from(k_order) <= MAX_ORDER);
            assert_ne!(tail, WARM_NONE);
            assert_eq!(self.nodes[tail as usize].exact_next, WARM_NONE);
            let mut rev_nodes = Vec::new();
            let mut cur = tail;
            let mut next = WARM_NONE;
            while cur != WARM_NONE {
                assert!(rev_nodes.len() < self.nodes.len(), "cycle in exact list");
                let i = cur as usize;
                assert!(!is_free[i]);
                assert!(!visited_exact[i]);
                visited_exact[i] = true;
                let n = self.nodes[i];
                assert_eq!(n.order, k_order);
                assert_eq!(n.committed, k_committed);
                assert_eq!(n.exact_next, next);
                rev_nodes.push(cur);
                next = cur;
                cur = n.exact_prev;
            }
            let mut prev_rank = None;
            let mut fwd_cur = *rev_nodes.last().unwrap();
            for &expected in rev_nodes.iter().rev() {
                assert_eq!(fwd_cur, expected);
                let rank = age_rank[fwd_cur as usize];
                if let Some(pr) = prev_rank {
                    assert!(pr < rank, "exact list out of LIFO/age order");
                }
                prev_rank = Some(rank);
                fwd_cur = self.nodes[fwd_cur as usize].exact_next;
            }
            assert_eq!(fwd_cur, WARM_NONE);
            assert_eq!(expected_exact.get(&(k_order, k_committed)), Some(&rev_nodes.len()));
        }
        for (i, n) in self.nodes.iter().enumerate() {
            assert_eq!(visited_exact[i], !is_free[i] && n.order > 0);
        }
    }
}

/// Decommits pending blocks outside both `STATE` and `Locked`, then briefly locks `STATE` to
/// return buddy-owned blocks if the same arena generation is still open. Keeping `_guard` alive
/// until all `VirtualFree` calls finish blocks `clear_arena`/`open` from reusing the range.
fn finish_decommits(batch: Option<PendingBatch>) {
    let Some(batch) = batch else {
        return;
    };
    if batch.items.is_empty() {
        return;
    }
    let mut needs_buddy = false;
    for item in &batch.items {
        State::decommit_at(batch.base, item.page, item.committed);
        needs_buddy |= item.order.is_some();
    }
    if needs_buddy {
        let mut g = state();
        if let Some(st) = g
            .as_mut()
            .filter(|s| s.arena_gen == batch.arena_gen && s.base == batch.base)
        {
            for item in &batch.items {
                if let Some(order) = item.order {
                    st.buddy.give(item.page, order);
                }
            }
        }
    }
    drop(batch);
}

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_mem_stream_category_budgets`: [`CATEGORIES`] budgets of eight
    /// bytes each.
    pub categories: usize,
}

/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// The category-scaling target in bytes. Zero uses the automatic target.
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Whether a storage read the layer serves, not finished, writes `[at, at +
/// len)` (`larp_hle` dstorage `destination_in_flight`).
static IN_FLIGHT: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();
/// The arena's start and length, from [`open`].
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The length of the reservation [`open`] was given, which the title is told as its windows'
/// size (the arena is its whole 64 KiB pages).
static RESERVED: AtomicUsize = AtomicUsize::new(0);

/// Whether any of `[at, at + len)` lies in the address range of streamed memory: the
/// reservation published as the pager's windows, `[base, base + its size)` as the title tests
/// an address against them (false before [`open`]). No buffer of `crate::rt` that holds
/// ray-tracing structures has a card range that meets it, so a structure's card address is
/// never a prebuilt structure's title address, nor an address the title would rebase as one
/// of its windows'.
pub(crate) fn meets_window(at: u64, len: u64) -> bool {
    let size = RESERVED.load(Ordering::Acquire) as u64;
    if size == 0 {
        return false;
    }
    let base = ARENA[0].load(Relaxed) as u64;
    at < base + size && base < at.saturating_add(len.max(1))
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    let size = ARENA[1].load(Ordering::Acquire);
    if size == 0 {
        return false;
    }
    let base = ARENA[0].load(Relaxed);
    at >= base && at.checked_add(len).is_some_and(|end| end <= base + size)
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `in_flight` whether a storage read
/// still writes a range, and `budget` the launch's category-scaling target.
/// Call before the title runs.
pub fn install(title: Title, in_flight: fn(usize, usize) -> bool, budget: Option<u64>) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
    ASKED.store(budget.unwrap_or(0), Relaxed);
}

/// The target for scaling streaming categories, rounded to 64 KiB:
/// 1. Explicit `--stream-budget` (`asked != 0`) always wins.
/// 2. UMA / iGPU (`clancy acf39481fb`): size from `Figures::system / 3`
///    (process GPU memory budget) rather than a tiny BIOS carve-out.
/// 3. `nvidia_wine` (discrete NVIDIA under Wine/Proton): a third of the lesser
///    of dedicated memory and process budget, capped at [`NVIDIA_WINE_MOST`]
///    (`3000 << 20`, avoiding `intermapRegisterDmaMapping` failures).
/// 4. Discrete adapter <= 6656 MiB (~6.5 GiB): `min(1600 MiB, 3/4 * min(budget, dedicated))`.
/// 5. Discrete adapter under 10 GiB (> 6656 MiB): `min(budget, dedicated).saturating_sub(4 GiB).max(2400 MiB)`,
///    capped at `3/4 * min(budget, dedicated)`.
const SMALL_VRAM_THRESHOLD: u64 = 6656 << 20;
const SMALL_VRAM_CATEGORY_TARGET: u64 = 1600 << 20;

fn auto_category_target(
    asked: u64,
    process_budget: u64,
    system_budget: u64,
    physical: u64,
    uma: bool,
    nvidia_wine: bool,
) -> u64 {
    if asked != 0 {
        return asked;
    }
    if uma {
        return (system_budget / 3) & !0xFFFF;
    }
    if physical == 0 {
        return 0;
    }
    let cap = process_budget.min(physical);
    if nvidia_wine {
        let third = (cap / 3) & !0xFFFF;
        return third.min(NVIDIA_WINE_MOST);
    }
    if physical >= (10 << 30) {
        return 0;
    }
    if physical <= SMALL_VRAM_THRESHOLD {
        return SMALL_VRAM_CATEGORY_TARGET.min((cap / 4) * 3) & !0xFFFF;
    }
    cap.saturating_sub(4 << 30)
        .max(2400 << 20)
        .min((cap / 4) * 3)
        & !0xFFFF
}

/// [`auto_category_target`]'s most on a discrete NVIDIA card under Wine.
const NVIDIA_WINE_MOST: u64 = 3000 << 20;

/// Small categories below 64 MiB stay untouched when scaling pool budgets so
/// script/metadata pools cannot crash (`+0x3de62ca`).
const CATEGORY_FLOOR: u64 = 64 << 20;

/// The target the launch asked for (`larp run --stream-budget`) lowers
/// the category budgets in its ratio to the console pool. Where the
/// launch asked for none and the adapter's dedicated
/// memory is under 10 GiB, a third of the smaller of that and the
/// process's card budget is used instead ([`auto_category_target`]).
///
/// The title's budgets are constants its graphics init sets by the console
/// it sees (`xmem_set_stream_budgets`). When a category is over budget,
/// the title lowers the level caps of the lowest-priority owners in it.
///
/// Keep the native total pool: it also admits loads that category fitting
/// cannot discard, including the resources needed to finish opening a map
/// or phone. Lowering that pool to the card's streaming target can leave
/// those loads retrying forever even after category caps have been lowered.
/// The total pool is host memory, not a hard limit on host VRAM; the card's
/// allocations still obey the separate card-memory budget.
///
/// Called from [`open`]: the title's init calls the pager's init right
/// after it has set the budgets and has read the pool's for nothing but
/// that call's arguments, and no hand-out comes before it. A budget is a
/// multiple of 64 KiB. A target at or above the native pool changes nothing.
fn lower_categories() {
    let mut asked = ASKED.load(Relaxed) & !0xFFFF;
    let mut source = if asked != 0 { "--stream-budget" } else { "auto for this card's memory" };
    if asked == 0
        && let Ok(raw) = std::env::var("LARP_STREAM_BUDGET")
        && let Ok(mb) = raw.trim().parse::<u64>()
        && mb > 0
    {
        asked = (mb.min(1 << 20) << 20) & !0xFFFF;
        source = "LARP_STREAM_BUDGET";
    }
    let physical = crate::host::host().map_or(0, |h| h.adapter_memory());
    let (process, system) = crate::cardmem::figures().map_or((0, 0), |f| (f.budget, f.system));
    let uma = crate::cardmem::is_uma();
    // Apply PR #746 only to a discrete NVIDIA adapter under Wine.
    let nvidia_wine = !uma && physical != 0 && crate::host::on_wine() && larp_shader::emit::host_nvidia();
    let asked = auto_category_target(asked, process, system, physical, uma, nvidia_wine);
    if asked == 0 {
        return;
    }
    let t = title();
    // SAFETY: init is paused and the title's native pool counter is live.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if own == 0 || asked >= own {
        tracing::warn!(
            asked_mb = asked >> 20,
            title_mb = own >> 20,
            "streamed memory: the category target ({}) is not below the native pool; category budgets stay unchanged",
            source
        );
        return;
    }
    // SAFETY: init is paused in the pager's open, before any hand-out;
    // the resolved counters and ten categories are live title memory.
    let Some(categories) = (unsafe { scale_categories(t, asked) }) else { return };
    let mb = |i: usize| categories.iter().map(|c| format!("{:.1}", c[i] as f64 / 1048576.0)).collect::<Vec<_>>().join(", ");
    tracing::info!(
        "streamed memory: the native total pool stays {} MB; category target {} MB ({}), category budgets from {} MB to {} MB",
        own >> 20,
        asked >> 20,
        source,
        mb(0),
        mb(1)
    );
}

/// Lowers category targets without restricting the admission of required loads.
/// Returns each category's old and new budget, or None for no reduction.
///
/// # Safety
/// The title's counters and category array are live and init is paused
/// before any streaming worker can use them.
unsafe fn scale_categories(t: &Title, asked: u64) -> Option<[[u64; 2]; CATEGORIES]> {
    // SAFETY: the caller provides the native total pool counter.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if asked == 0 || own == 0 || asked >= own {
        return None;
    }
    let mut categories = [[0u64; 2]; CATEGORIES];
    for (i, c) in categories.iter_mut().enumerate() {
        let at = (t.categories + i * 8) as *mut u64;
        // SAFETY: the title's ten budgets, eight bytes each, in its mapped
        // image; its init thread is in the pager's init and nothing reads
        // them before a hand-out.
        unsafe {
            c[0] = at.read_volatile();
            c[1] = if c[0] < CATEGORY_FLOOR {
                c[0]
            } else {
                ((u128::from(c[0]) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF
            };
            at.write_volatile(c[1]);
        }
    }
    Some(categories)
}

fn close_current_arena_locked(_lifecycle: &std::sync::MutexGuard<'_, ()>) {
    // Release pairs with Acquire loads of `RESERVED` and `ARENA[1]` in window/arena queries.
    RESERVED.store(0, Ordering::Release);
    ARENA[1].store(0, Ordering::Release);
    ARENA[0].store(0, Relaxed);
    let prev = {
        let mut g = state();
        ARENA_GEN.fetch_add(1, Ordering::AcqRel);
        g.take()
    };
    drop(prev);
    wait_pending_decommits();
}

#[cfg(test)]
fn clear_arena() {
    let lifecycle = ARENA_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    close_current_arena_locked(&lifecycle);
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
pub fn open(base: usize, len: usize) {
    let pages = (len / PAGE) as u32;
    let arena_len = (pages as usize).saturating_mul(PAGE);
    let lifecycle = ARENA_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    close_current_arena_locked(&lifecycle);
    // Publish `ARENA[0]` before the lengths so Acquire readers of `ARENA[1]` or
    // `RESERVED` see the matching base.
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(arena_len, Ordering::Release);
    RESERVED.store(len, Ordering::Release);
    *state() = Some(State::new(base, pages));
    drop(lifecycle);
    lower_categories();
    elastic_arm(pages as u64 * PAGE as u64);
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", arena_len),
        "streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both of the pager's \
         windows)"
    );
    // A structure buffer made before the range was known may meet it (counted).
    crate::rt::window_opened(base as u64, len as u64);
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE.get().expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked<'a>(&'a Title);

impl Locked<'static> {
    fn take() -> Self {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        // SAFETY: as above.
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

impl Locked<'_> {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    // Adapted from borxR's #1689. A bad counter must never turn a
    // release into a near-u64::MAX charge.
    fn release_used(&self, bytes: u64) {
        let used = self.used();
        if bytes > used {
            breach(format_args!("release of {bytes} bytes exceeds the {used} bytes charged"));
        }
        self.set_used(used.saturating_sub(bytes));
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    /// Checks additional committed bytes, not space reused in a small page.
    fn allows(&self, bytes: u64) -> bool {
        if self.used().checked_add(bytes).is_some_and(|used| used <= self.budget()) {
            return true;
        }
        self.starve();
        add(REFUSED_BUDGET, 1);
        refused_for_budget();
        false
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Its first pages that are committed: its chunk's.
    committed: u32,
}

/// A small page: whether it holds GPU chunks, and which of its 16 slots are
/// handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    used: u16,
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at % (1 << k) == 0 && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        let (mut k, at) =
            (order..=MAX_ORDER).filter_map(|k| Some((k, *self.free[k].first()?))).min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them.
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

struct State {
    arena_gen: u64,
    base: usize,
    pages: u32,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Blocks given back while a storage read still wrote them (first
    /// page, order and committed pages): free again once it does not
    /// ([`State::settle_for_take`]).
    resting: Vec<(u32, usize, u32)>,
    /// Per-order LIFO cache of committed-but-unused blocks kept warm against
    /// VirtualAlloc/VirtualFree churn under [`cached_warm_cap`].
    warm: WarmPool,
    /// Blocks evicted from warm/resting waiting for [`finish_decommits`] outside locks.
    pending_decommits: Vec<PendingDecommit>,
    /// What is handed out, by the allocator's own count: blocks of chunks
    /// (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
    counted: u64,
}

// JamesCicada's #1675: leave more room for streaming on smaller hosts.
#[cfg(test)]
fn keep_mb(explicit: Option<u64>, total: Option<u64>) -> u64 {
    explicit.unwrap_or(if total.is_some_and(|n| n <= 16 << 30) { 64 } else { 256 })
}

/// Settles resting blocks in place, keeping the vector's allocation for later waits.
fn settle_resting(
    resting: &mut Vec<(u32, usize, u32)>,
    mut written: impl FnMut(u32, usize) -> bool,
    mut release: impl FnMut(u32, usize, u32),
) {
    let mut i = 0;
    while i < resting.len() {
        let (page, order, committed) = resting[i];
        if written(page, order) {
            i += 1;
        } else {
            resting.swap_remove(i);
            release(page, order, committed);
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl Drop for State {
    fn drop(&mut self) {
        self.warm.drain_all(&mut self.pending_decommits);
        for item in self.pending_decommits.drain(..) {
            Self::decommit_at(self.base, item.page, item.committed);
        }
    }
}

/// Called by the host memory sweep. Never wait behind a streaming hand-out,
/// and decommit outside `STATE`.
#[cfg(test)]
pub(crate) fn reclaim_kept() {
    let batch = {
        let Ok(mut guard) = STATE.try_lock() else {
            return;
        };
        guard.as_mut().and_then(|st| {
            st.reclaim_warm_batch(16);
            st.take_pending()
        })
    };
    finish_decommits(batch);
}

/// Called every second by [`crate::heaps::second`]. Never waits behind a
/// streaming hand-out, and decommits outside `STATE`.
pub(crate) fn reclaim_idle(low_ram: bool) {
    let now = crate::host::now_ms();
    let batch = {
        let Ok(mut guard) = STATE.try_lock() else {
            return;
        };
        guard.as_mut().and_then(|st| {
            if low_ram {
                st.warm.evict_idle(now, 0, 0, WARM_LOW_RAM_BATCH, &mut st.pending_decommits);
            } else {
                st.warm.evict_idle(now, WARM_IDLE_MS, WARM_IDLE_TARGET, WARM_IDLE_BATCH, &mut st.pending_decommits);
            }
            st.take_pending()
        })
    };
    finish_decommits(batch);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TakePage {
    Page { page: u32, from_warm: bool },
    NeedReclaim,
    NoRoom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocOutcome {
    Addr { addr: usize, from_warm: bool },
    NeedReclaim,
    Refused,
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        let arena_gen = ARENA_GEN.fetch_add(1, Relaxed).saturating_add(1);
        State {
            arena_gen,
            base,
            pages,
            buddy: Buddy::new(pages),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting: Vec::new(),
            warm: WarmPool::new(),
            pending_decommits: Vec::new(),
            counted: 0,
        }
    }

    fn take_pending(&mut self) -> Option<PendingBatch> {
        if self.pending_decommits.is_empty() {
            return None;
        }
        Some(PendingBatch {
            base: self.base,
            arena_gen: self.arena_gen,
            items: std::mem::take(&mut self.pending_decommits),
            _guard: DecommitGuard::acquire(),
        })
    }

    #[cfg(test)]
    fn reclaim_warm_batch(&mut self, max_blocks: usize) {
        for _ in 0..max_blocks {
            if !self.warm.evict_oldest(&mut self.pending_decommits) {
                break;
            }
        }
        self.warm.shrink_if_sparse();
    }

    fn drain_warm_to_pending(&mut self) {
        let drained = self.warm.drain_all(&mut self.pending_decommits);
        if drained > 0 {
            add(WARM_EVICTED, drained);
        }
    }

    /// Re-absorbs a queued out-of-lock shrinking tail trim belonging to `(page, order, committed)`
    /// when a failing map rolls back within the same `STATE` lock acquisition.
    fn absorb_pending_tail(&mut self, page: u32, order: usize, committed: u32) -> u32 {
        let Some(tail_start) = page.checked_add(committed) else {
            return committed;
        };
        let block_end = page.saturating_add(1u32 << order);
        let Some(idx) = self.pending_decommits.iter().position(|item| {
            item.order.is_none()
                && item.page == tail_start
                && item.page.checked_add(item.committed).is_some_and(|end| end <= block_end)
        }) else {
            return committed;
        };
        let tail = self.pending_decommits.swap_remove(idx);
        committed.saturating_add(tail.committed)
    }

    fn release_or_stage(&mut self, page: u32, order: usize, committed: u32, warm_cap: u64) {
        if committed == 0 {
            self.buddy.give(page, order);
            return;
        }
        self.warm.evict_over(warm_cap, &mut self.pending_decommits);
        let block_bytes = u64::from(committed).saturating_mul(PAGE as u64);
        if warm_cap == 0 || block_bytes > warm_cap {
            self.pending_decommits.push(PendingDecommit { page, order: Some(order), committed });
            return;
        }
        while self.warm.bytes().saturating_add(block_bytes) > warm_cap {
            if !self.warm.evict_oldest(&mut self.pending_decommits) {
                break;
            }
        }
        if !self.warm.push(page, order, committed) {
            self.pending_decommits.push(PendingDecommit { page, order: Some(order), committed });
        }
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = (off / PAGE) as u32;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes the block of 2^`order` pages at
    /// `page`. Each ask walks the storage requests under the scheduler's
    /// lock, with this allocator's held: counted, with its time.
    fn written(&self, page: u32, order: usize) -> bool {
        Self::written_at(self.base, page, order)
    }

    fn written_at(base: usize, page: u32, order: usize) -> bool {
        let Some(f) = IN_FLIGHT.get() else { return false };
        let started = std::time::Instant::now();
        let written = f(base + page as usize * PAGE, PAGE << order);
        add(IN_FLIGHT_ASKS, 1);
        add(IN_FLIGHT_NS, started.elapsed().as_nanos() as u64);
        written
    }

    /// A block nothing holds any more, its first `committed` pages committed,
    /// enters the bounded warm pool (or deferred decommit list if over cap)
    /// unless a storage read still writes it: then it rests as it is.
    fn give_with_cap(&mut self, page: u32, order: usize, committed: u32, warm_cap: u64) {
        if self.written(page, order) {
            self.resting.push((page, order, committed));
            add(RESTED, 1);
        } else {
            self.release_or_stage(page, order, committed, warm_cap);
        }
    }

    /// Settles completed resting blocks without evicting existing warm entries before
    /// [`take_pages`] checks `warm.pop_for(needed_order, ...)`.
    fn settle_for_take(&mut self, needed_order: usize, warm_cap: u64) {
        let base = self.base;
        let mut ready = Vec::new();
        settle_resting(
            &mut self.resting,
            |page, order| Self::written_at(base, page, order),
            |page, order, committed| ready.push((page, order, committed)),
        );
        for (page, r_order, committed) in ready {
            if committed == 0 {
                self.buddy.give(page, r_order);
            } else if warm_cap == 0 && r_order != needed_order {
                self.pending_decommits.push(PendingDecommit { page, order: Some(r_order), committed });
            } else if !self.warm.push(page, r_order, committed) {
                self.pending_decommits.push(PendingDecommit { page, order: Some(r_order), committed });
            }
        }
    }

    fn take_pages(
        &mut self,
        order: usize,
        needed_committed: u32,
        warm_cap: u64,
        allow_reclaim: bool,
        prior_warm_used: bool,
    ) -> TakePage {
        self.settle_for_take(order, warm_cap);
        let popped = self.warm.pop_for(order, needed_committed);
        self.warm.evict_over(warm_cap, &mut self.pending_decommits);
        if let Some((page, had_committed)) = popped {
            add(WARM_HITS, 1);
            if had_committed < needed_committed {
                if !self.commit(page + had_committed, needed_committed - had_committed) {
                    self.pending_decommits.push(PendingDecommit {
                        page,
                        order: Some(order),
                        committed: had_committed,
                    });
                    return TakePage::NoRoom;
                }
            } else if had_committed > needed_committed {
                // Stage trailing pages for out-of-lock VirtualFree before returning from alloc_map.
                self.pending_decommits.push(PendingDecommit {
                    page: page + needed_committed,
                    order: None,
                    committed: had_committed - needed_committed,
                });
            }
            return TakePage::Page { page, from_warm: true };
        }
        add(WARM_MISSES, 1);
        let Some(page) = self.buddy.take(order) else {
            let fits_arena = u32::try_from(order)
                .ok()
                .and_then(|o| 1u32.checked_shl(o))
                .is_some_and(|pages| pages <= self.pages);
            let has_reclaimable = prior_warm_used
                || !self.warm.is_empty()
                || self.pending_decommits.iter().any(|p| p.order.is_some());
            if allow_reclaim && fits_arena && has_reclaimable {
                return TakePage::NeedReclaim;
            }
            return TakePage::NoRoom;
        };
        if !self.commit(page, needed_committed) {
            self.buddy.give(page, order);
            return TakePage::NoRoom;
        }
        TakePage::Page { page, from_warm: false }
    }

    /// Commits `pages` pages from `page`, which a hand-out takes from the
    /// free ones (none of them committed); false if the host refused.
    fn commit(&mut self, page: u32, pages: u32) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages committed");
        let started = std::time::Instant::now();
        let (at, len) = (self.address(page), pages as usize * PAGE);
        // SAFETY: inside the arena's reservation, which is ours.
        let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if done.is_null() {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        true
    }

    fn decommit_at(base: usize, page: u32, pages: u32) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages decommitted");
        let started = std::time::Instant::now();
        let (at, len) = (base + page as usize * PAGE, pages as usize * PAGE);
        // SAFETY: pages of the arena's reservation that nothing is handed
        // out in and no storage read writes (`give`, `settle`).
        let done = unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) } != 0;
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return false;
        }
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(len as u64, Relaxed);
        true
    }

    /// The buddy reserves a power of two, but only whole pages covering
    /// the chunk are committed and charged.
    fn block_with_cap(
        &mut self,
        bytes: u64,
        kind: Kind,
        warm_cap: u64,
        allow_reclaim: bool,
        prior_warm_used: bool,
    ) -> AllocOutcome {
        if bytes == 0 {
            add(REFUSED_ROOM, 1);
            refused_any();
            return AllocOutcome::Refused;
        }
        let order = order_for(bytes);
        if order > MAX_ORDER {
            add(REFUSED_ROOM, 1);
            refused_any();
            return AllocOutcome::Refused;
        }
        let Some(committed) = u32::try_from(bytes.div_ceil(PAGE as u64)).ok() else {
            add(REFUSED_ROOM, 1);
            refused_any();
            return AllocOutcome::Refused;
        };
        let (page, from_warm) = match self.take_pages(order, committed, warm_cap, allow_reclaim, prior_warm_used) {
            TakePage::Page { page, from_warm } => (page, from_warm),
            TakePage::NeedReclaim => return AllocOutcome::NeedReclaim,
            TakePage::NoRoom => {
                add(REFUSED_ROOM, 1);
                refused_any();
                return AllocOutcome::Refused;
            }
        };
        self.blocks.insert(page, Block { order: order as u8, kind, committed });
        self.counted += u64::from(committed) * PAGE as u64;
        AllocOutcome::Addr { addr: self.address(page), from_warm }
    }

    /// Gives back the block at `address` that was handed out as `kind` for
    /// `bytes`: its bytes counted, or None (said) if no such block is live.
    fn unblock_with_cap(
        &mut self,
        address: usize,
        bytes: u64,
        kind: Kind,
        what: &str,
        warm_cap: u64,
    ) -> Option<Block> {
        let page = self.page_of(address).filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!("{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"));
            return None;
        };
        // Compare page counts before removal. Rounding a malformed byte
        // count up to a byte boundary could wrap.
        let charged = u64::from(b.committed) * PAGE as u64;
        if b.kind != kind || bytes.div_ceil(PAGE as u64) != u64::from(b.committed) {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, {:#x} bytes); \
                 nothing is given back",
                b.kind,
                charged
            ));
            return None;
        }
        // Notify pieces and RT before releasing the block so a concurrent copy
        // holding the pieces lock cannot observe a decommitted/reused block (clancy 50eb1f7).
        crate::pieces::released(address, PAGE << b.order);
        crate::rt::released(address, PAGE << b.order);
        crate::watch::evict_range(address, PAGE << b.order);
        self.blocks.remove(&page);
        let full_committed = self.absorb_pending_tail(page, b.order as usize, b.committed);
        self.give_with_cap(page, b.order as usize, full_committed, warm_cap);
        self.counted = self.counted.saturating_sub(charged);
        Some(b)
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let run = if s.used == u16::MAX { 0 } else { longest_free(s.used).1 } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// `n` slots (1 to 16) in a small page of the class, from an existing
    /// page if one has them; a new page adds 64 KiB to the title's count,
    /// if that fits within the budget.
    fn slots_with_cap(
        &mut self,
        t: &Locked,
        n: u32,
        gpu: bool,
        warm_cap: u64,
        allow_reclaim: bool,
        prior_warm_used: bool,
    ) -> AllocOutcome {
        if n <= 15 {
            let found = (n as usize..=16)
                .filter_map(|run| self.runs[usize::from(gpu)][run].first().copied())
                .min();
            if let Some(page) = found {
                let mut s = self.small[&page];
                let slot = first_fit(s.used, n).expect("a page indexed by its longest free run has it");
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                return AllocOutcome::Addr { addr: self.address(page) + slot as usize * SLOT, from_warm: false };
            }
        }
        if !t.allows(PAGE as u64) {
            return AllocOutcome::Refused;
        }
        let (page, from_warm) = match self.take_pages(0, 1, warm_cap, allow_reclaim, prior_warm_used) {
            TakePage::Page { page, from_warm } => (page, from_warm),
            TakePage::NeedReclaim => return AllocOutcome::NeedReclaim,
            TakePage::NoRoom => {
                add(REFUSED_ROOM, 1);
                refused_any();
                return AllocOutcome::Refused;
            }
        };
        t.set_used(t.used() + PAGE as u64);
        self.counted += PAGE as u64;
        self.set_small(page, Small { gpu, used: ((1u32 << n) - 1) as u16 });
        add(SMALL_PAGES, 1);
        AllocOutcome::Addr { addr: self.address(page), from_warm }
    }

    #[cfg(test)]
    fn slots(&mut self, t: &Locked, n: u32, gpu: bool) -> Option<usize> {
        match self.slots_with_cap(t, n, gpu, WARM_CAP_NORMAL, false, false) {
            AllocOutcome::Addr { addr, .. } => Some(addr),
            AllocOutcome::NeedReclaim | AllocOutcome::Refused => None,
        }
    }

    /// Gives back `n` slots from `address` (the title's
    /// `xmem_pager_free_small`): a page handed out as a one-page block
    /// becomes a small page first, all of its slots handed out; a small page
    /// emptied goes back, and takes 64 KiB from the title's count. Returns the
    /// resulting contiguous free slot run on the touched small-page class.
    fn unslot_with_cap(
        &mut self,
        t: &Locked,
        address: usize,
        n: u32,
        what: &str,
        warm_cap: u64,
    ) -> FreedSlots {
        let Some(page) = self.page_of(address) else {
            breach(format_args!("{what}: {address:#x} is outside the arena; nothing is given back"));
            return FreedSlots::default();
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || address % SLOT != 0 {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return FreedSlots::default();
        }
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    self.blocks.remove(&page);
                    // Its 64 KiB stay counted, as the small page's.
                    self.set_small(page, Small { gpu, used: u16::MAX });
                    add(MADE_SMALL, 1);
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return FreedSlots::default();
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return FreedSlots::default();
        }
        // Finish any deferred vertex copy and invalidate piece identity before
        // publishing free slots (LarpCity #6285; matches `unblock` above).
        crate::pieces::released(address, (n as usize) << 12);
        crate::rt::released(address, (n as usize) << 12);
        crate::watch::evict_range(address, (n as usize) << 12);
        s.used &= !mask;
        if s.used != 0 {
            self.set_small(page, s);
            return FreedSlots::single(s.gpu, longest_free(s.used).1);
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give_with_cap(page, 0, 1, warm_cap);
        t.release_used(PAGE as u64);
        self.counted = self.counted.saturating_sub(PAGE as u64);
        add(SMALL_EMPTIED, 1);
        // The title's pager unmaps it for both processors.
        let at = self.address(page);
        crate::texevents::unmapped(at, PAGE);
        FreedSlots::single(s.gpu, MAX_REUSABLE_SLOTS as u32)
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

/// Maximum contiguous slot run that can fit inside an already-charged small
/// page. A 16-slot request (`61441` bytes) always needs a fresh 64 KiB page
/// and therefore waits on [`BUDGET_FREE`] rather than slot releases.
const MAX_REUSABLE_SLOTS: usize = 15;
const REFUSAL_KINDS: usize = 1 + 2 * MAX_REUSABLE_SLOTS;

/// Largest contiguous free slot run left in a small page touched by
/// [`free_map`], split by CPU (`gpu = false`) and GPU (`gpu = true`) class.
#[derive(Clone, Copy, Default)]
struct FreedSlots {
    cpu_run: u32,
    gpu_run: u32,
}

impl FreedSlots {
    fn single(gpu: bool, run: u32) -> Self {
        if gpu {
            Self { cpu_run: 0, gpu_run: run }
        } else {
            Self { cpu_run: run, gpu_run: 0 }
        }
    }

    fn merge(&mut self, other: Self) {
        self.cpu_run = self.cpu_run.max(other.cpu_run);
        self.gpu_run = self.gpu_run.max(other.gpu_run);
    }
}

/// Generation and condvar family woken by [`free_map`] after releasing the
/// title's pager lock (`larpcity/larp#3746`).
struct FreeSignal<const N: usize> {
    generations: [AtomicU64; N],
    waiters: [AtomicUsize; N],
    wait: (Mutex<u64>, Condvar),
}

impl<const N: usize> FreeSignal<N> {
    const fn new() -> Self {
        Self {
            generations: [const { AtomicU64::new(0) }; N],
            waiters: [const { AtomicUsize::new(0) }; N],
            wait: (Mutex::new(0), Condvar::new()),
        }
    }

    fn epoch(&self, idx: usize) -> u64 {
        self.generations[idx].load(Ordering::Acquire)
    }

    fn notify_up_to(&self, count: usize) {
        let limit = count.min(N);
        if limit == 0 {
            return;
        }
        let mut last = 0u64;
        for g in &self.generations[..limit] {
            last = g.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        }
        if self.waiters[..limit].iter().any(|w| w.load(Ordering::SeqCst) != 0) {
            let mut guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
            *guard = last;
            self.wait.1.notify_all();
        }
    }

    fn wait_timeout_with_hook(
        &self,
        idx: usize,
        epoch: u64,
        backoff: Duration,
        on_enter_wait: impl FnOnce(),
    ) {
        let guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
        let waiter = WaiterGuard::enter(&self.waiters[idx]);
        if self.generations[idx].load(Ordering::SeqCst) == epoch {
            on_enter_wait();
            let (guard, _) = self
                .wait
                .1
                .wait_timeout_while(guard, backoff, |_| self.generations[idx].load(Ordering::Acquire) == epoch)
                .unwrap_or_else(|e| e.into_inner());
            drop(waiter);
            drop(guard);
        } else {
            drop(waiter);
            drop(guard);
        }
    }
}

static BUDGET_FREE: FreeSignal<1> = FreeSignal::new();
static CPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();
static GPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RefusalKind {
    Budget,
    CpuSlots(u32),
    GpuSlots(u32),
}

impl RefusalKind {
    fn for_failed_chunk(size: u64, gpu: bool) -> Self {
        if size >= BIG {
            return Self::Budget;
        }
        let slots = slots_for(size);
        if slots > MAX_REUSABLE_SLOTS as u32 {
            return Self::Budget;
        }
        if gpu { Self::GpuSlots(slots) } else { Self::CpuSlots(slots) }
    }

    fn slot_index(n: u32) -> usize {
        (n as usize).saturating_sub(1).min(MAX_REUSABLE_SLOTS - 1)
    }

    fn spin_index(self) -> usize {
        match self {
            Self::Budget => 0,
            Self::CpuSlots(n) => 1 + Self::slot_index(n),
            Self::GpuSlots(n) => 1 + MAX_REUSABLE_SLOTS + Self::slot_index(n),
        }
    }

    fn epoch(self) -> u64 {
        match self {
            Self::Budget => BUDGET_FREE.epoch(0),
            Self::CpuSlots(n) => CPU_SLOT_FREE.epoch(Self::slot_index(n)),
            Self::GpuSlots(n) => GPU_SLOT_FREE.epoch(Self::slot_index(n)),
        }
    }

    fn wait_timeout_with_hook(self, epoch: u64, backoff: Duration, on_enter_wait: impl FnOnce()) {
        match self {
            Self::Budget => BUDGET_FREE.wait_timeout_with_hook(0, epoch, backoff, on_enter_wait),
            Self::CpuSlots(n) => {
                CPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
            Self::GpuSlots(n) => {
                GPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
        }
    }
}

const REFUSAL_SPIN_THRESHOLD: u32 = 16;
const REFUSAL_BACKOFF: Duration = Duration::from_millis(1);

fn notify_freed(freed_budget: bool, freed_slots: FreedSlots) {
    if freed_budget {
        BUDGET_FREE.notify_up_to(1);
        CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
    } else {
        CPU_SLOT_FREE.notify_up_to(freed_slots.cpu_run as usize);
        GPU_SLOT_FREE.notify_up_to(freed_slots.gpu_run as usize);
    }
}

#[derive(Clone, Copy, Default)]
struct RefusalSpin {
    epoch: u64,
    streak: u32,
}

thread_local! {
    static REFUSAL_SPIN: std::cell::RefCell<[RefusalSpin; REFUSAL_KINDS]> = const {
        std::cell::RefCell::new([RefusalSpin { epoch: 0, streak: 0 }; REFUSAL_KINDS])
    };
    static REFUSAL_SPIN_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reset_refusal_spin() {
    if REFUSAL_SPIN_ACTIVE.replace(false) {
        REFUSAL_SPIN.with(|cell| {
            for spin in cell.borrow_mut().iter_mut() {
                spin.streak = 0;
            }
        });
    }
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Throttles tight title streaming spin-loops that hammer [`alloc_map`] after
/// the pool budget or arena room is exhausted. Must be called AFTER dropping
/// [`Locked`] and [`state()`].
fn backoff_refusal_with_hook(kind: RefusalKind, backoff: Duration, on_enter_wait: impl FnOnce()) {
    if backoff.is_zero() {
        return;
    }
    let epoch = kind.epoch();
    if !note_refusal(kind, epoch) {
        return;
    }
    kind.wait_timeout_with_hook(epoch, backoff, on_enter_wait);
}

/// Counts one refusal of `kind` against this thread's streak at `epoch`;
/// true once the streak is past [`REFUSAL_SPIN_THRESHOLD`].
fn note_refusal(kind: RefusalKind, epoch: u64) -> bool {
    let idx = kind.spin_index();
    let past_threshold = REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[idx];
        if spin.streak == 0 || spin.epoch != epoch {
            spin.epoch = epoch;
            spin.streak = 1;
            false
        } else {
            spin.streak = spin.streak.saturating_add(1);
            spin.streak > REFUSAL_SPIN_THRESHOLD
        }
    });
    REFUSAL_SPIN_ACTIVE.set(true);
    past_threshold
}

fn backoff_refusal_with(kind: RefusalKind, backoff: Duration) {
    backoff_refusal_with_hook(kind, backoff, || {});
}

/// `LARP_REFUSAL_PARK=1|on|true|yes`: park (timed, up to 1 ms) past the burst as #5963 did.
/// A timed park rounds up to the OS timer tick (~15.6 ms on Windows), so on the title's
/// frame thread every refusal can cost a tick: 0.5-4 s freezes on a full pool (larpcity/larp#6659).
fn refusal_park() -> bool {
    static PARK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PARK.get_or_init(|| {
        std::env::var("LARP_REFUSAL_PARK").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

/// In-game refusal path: past the burst, yield the core instead of sleeping (#6659).
fn backoff_refusal(kind: RefusalKind) {
    if refusal_park() {
        backoff_refusal_with(kind, REFUSAL_BACKOFF);
    } else if note_refusal(kind, kind.epoch()) {
        std::thread::yield_now();
    }
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// # Safety
enum Handed {
    Done,
    ReclaimAndRetry,
    Refused(RefusalKind),
}

/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    for attempt in 0..=MAX_RECLAIM_RETRIES {
        let warm_cap = cached_warm_cap();
        let allow_reclaim = attempt < MAX_RECLAIM_RETRIES;
        let t = Locked::take();
        let mut g = state();
        let Some(st) = g.as_mut() else {
            breach(format_args!("a resource map's hand-out before the arena was opened; it is refused"));
            return false;
        };
        // SAFETY: the caller's map, with the title's lock held.
        let (handed, pending) = unsafe { alloc_map_locked_inner(&t, st, map, warm_cap, allow_reclaim) };
        drop(g);
        drop(t);
        finish_decommits(pending);
        match handed {
            Handed::Done => {
                reset_refusal_spin();
                return true;
            }
            Handed::ReclaimAndRetry => continue,
            Handed::Refused(kind) => {
                backoff_refusal(kind);
                return false;
            }
        }
    }
    false
}

/// Allocates a resource map while the title's lock and allocator state are held.
///
/// # Safety
/// As [`alloc_map`].
#[cfg(test)]
unsafe fn alloc_map_locked(t: &Locked, st: &mut State, map: *mut u8) -> bool {
    // SAFETY: as [`alloc_map`].
    let (handed, pending) = unsafe { alloc_map_locked_inner(t, st, map, WARM_CAP_NORMAL, false) };
    finish_decommits(pending);
    matches!(handed, Handed::Done)
}

/// Allocates a resource map while the title's lock and allocator state are held,
/// returning the outcome and any out-of-lock decommit batch.
///
/// # Safety
/// As [`alloc_map`].
unsafe fn alloc_map_locked_inner(
    t: &Locked,
    st: &mut State,
    map: *mut u8,
    warm_cap: u64,
    allow_reclaim: bool,
) -> (Handed, Option<PendingBatch>) {
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let count = virtuals + physicals;
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    let mut blocks = 0u64;
    for i in 0..count {
        let s = size(i);
        if s >= BIG {
            let Some(total) = s
                .checked_add(0xFFFF)
                .and_then(|rounded| blocks.checked_add(rounded & !0xFFFF))
            else {
                t.starve();
                add(REFUSED_BUDGET, 1);
                refused_for_budget();
                return (Handed::Refused(RefusalKind::Budget), None);
            };
            blocks = total;
        }
    }
    if !t.allows(blocks) {
        return (Handed::Refused(RefusalKind::Budget), None);
    }
    t.set_used(t.used() + blocks);
    let mut done = 0;
    let mut need_reclaim = false;
    let mut used_warm = false;
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        let outcome = if s < BIG {
            st.slots_with_cap(t, slots_for(s), gpu, warm_cap, allow_reclaim, used_warm)
        } else {
            let kind = if gpu { Kind::Gpu } else { Kind::Cpu };
            st.block_with_cap(s, kind, warm_cap, allow_reclaim, used_warm)
        };
        let at = match outcome {
            AllocOutcome::Addr { addr, from_warm } => {
                used_warm |= from_warm;
                addr
            }
            AllocOutcome::NeedReclaim => {
                need_reclaim = true;
                break;
            }
            AllocOutcome::Refused => break,
        };
        // SAFETY: the current chunk belongs to the caller's live map.
        unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
        done += 1;
    }
    if need_reclaim {
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                let _ = st.unslot_with_cap(t, at, slots_for(s), "a reclaim rollback's hand-out back", warm_cap);
            } else {
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock_with_cap(at, s, kind, "a reclaim rollback's hand-out back", warm_cap);
            }
        }
        t.release_used(blocks);
        st.drain_warm_to_pending();
        return (Handed::ReclaimAndRetry, st.take_pending());
    }
    if done < count {
        let refusal_kind = RefusalKind::for_failed_chunk(size(done), done >= virtuals);
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                let _ = st.unslot_with_cap(t, at, slots_for(s), "a refused map's hand-out back", warm_cap);
            } else {
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock_with_cap(at, s, kind, "a refused map's hand-out back", warm_cap);
            }
        }
        // The reservation includes blocks after the failed chunk too.
        t.release_used(blocks);
        add(REFUSED_MAPS, 1);
        return (Handed::Refused(refusal_kind), st.take_pending());
    }
    let pending = st.take_pending();
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        if s >= BIG {
            add(if gpu { BLOCKS_GPU } else { BLOCKS_CPU }, 1);
        } else {
            add(if gpu { SLOTS_GPU } else { SLOTS_CPU }, 1);
        }
    }
    t.peak();
    // SAFETY: as above; the title's map takes its first chunk's address as
    // its base (whatever +24 holds when the map is empty).
    unsafe { map.add(8).cast::<u64>().write_unaligned(map.add(24).cast::<u64>().read_unaligned()) };
    (Handed::Done, pending)
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    size.div_ceil(SLOT as u64).clamp(1, 16) as u32
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks
/// go back, but with a page count at +2 (`small_pages`) the last virtual
/// chunk keeps its first `small_pages` slots (as a small page), and the
/// title's loop then walks one chunk fewer from the first.
///
/// # Safety
/// As [`alloc_map`].
pub unsafe fn free_map(map: *mut u8) {
    let warm_cap = cached_warm_cap();
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read()), map.add(2).cast::<u16>().read_unaligned()) };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's release before the arena was opened; nothing is given back"));
        return;
    };
    let used_before = t.used();
    let mut freed_slots = FreedSlots::default();
    // The first physical chunk, as the header says.
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        freed_slots.merge(trim_with_cap(st, &t, at, size, kept, warm_cap));
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!("a map with a page count and no virtual chunk; the count is not read"));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            freed_slots.merge(st.unslot_with_cap(&t, at, slots_for(size), "a map's small chunk", warm_cap));
            add(if gpu { FREED_SLOTS_GPU } else { FREED_SLOTS_CPU }, 1);
            continue;
        }
        let kind = if gpu { Kind::Gpu } else { Kind::Cpu };
        let Some(block) = st.unblock_with_cap(at, size, kind, "a map's chunk", warm_cap) else {
            continue;
        };
        let bytes = u64::from(block.committed) * PAGE as u64;
        t.release_used(bytes);
        add(if gpu { FREED_GPU } else { FREED_CPU }, 1);
        if gpu {
            unmap_block(at, bytes as usize);
        }
    }
    let pending = st.take_pending();
    let freed_budget = t.used() < used_before;
    drop(g);
    drop(t);
    finish_decommits(pending);
    notify_freed(freed_budget, freed_slots);
}

fn unmap_block(at: usize, len: usize) {
    #[cfg(test)]
    tests::LAST_BLOCK_UNMAP.set(Some((at, len)));
    crate::texevents::unmapped(at, len);
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
/// (the title's release of a map with a page count): the 64 KiB pages past
/// the kept slots' go back (and leave the title's count), and the kept
/// slots' last page becomes a small page whose slots past them go back.
/// Returns any resulting free slot run on the touched small-page class.
fn trim_with_cap(st: &mut State, t: &Locked, at: usize, size: u64, kept: u16, warm_cap: u64) -> FreedSlots {
    add(TRIMS, 1);

    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        if b.kind != Kind::Cpu || b.order != 0 || size > PAGE as u64 || kept > 16 {
            // The title's trim writer trims chunks of at most 64 KiB, which
            // are one page.
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                1u32 << b.order
            ));
            return FreedSlots::default();
        }
        if kept & 0xF != 0 {
            return st.unslot_with_cap(t, at + (usize::from(kept) << 12), 16 - u32::from(kept & 0xF), "a trim", warm_cap);
        }
        return FreedSlots::default();
    }
    // A chunk of slots: the slots past the kept ones go back. Under 61441
    // bytes the title's own arithmetic would also give back a range of
    // pages that is not there (its 64 KiB rounding of the size is 0 and of
    // the kept slots is not).
    if size <= 15 * SLOT as u64 || kept > 16 {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        return st.unslot_with_cap(
            t,
            at + (usize::from(kept) << 12),
            n - u32::from(kept),
            "a trim of a small chunk",
            warm_cap,
        );
    }
    FreedSlots::default()
}

/// Something the allocator was asked that does not match what it holds:
/// said loudly (the first [`SAID`] of them), counted for the report.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        tracing::error!("streamed memory: {what} (an invariant of the allocator broken; {} so far)", n + 1);
    } else if n == SAID {
        tracing::error!("streamed memory: further broken invariants are counted in the report only");
    }
}

// Per-frame counts.
const BLOCKS_CPU: usize = 0;
const BLOCKS_GPU: usize = 1;
const SLOTS_CPU: usize = 2;
const SLOTS_GPU: usize = 3;
const FREED_CPU: usize = 5;
const FREED_GPU: usize = 6;
const FREED_SLOTS_CPU: usize = 7;
const FREED_SLOTS_GPU: usize = 8;
const SMALL_PAGES: usize = 10;
const SMALL_EMPTIED: usize = 11;
const MADE_SMALL: usize = 12;
const TRIMS: usize = 13;
const REFUSED_BUDGET: usize = 14;
const REFUSED_MAPS: usize = 15;
const REFUSED_ROOM: usize = 16;
const WARM_HITS: usize = 17;
const WARM_MISSES: usize = 18;
const WARM_EVICTED: usize = 19;
const RESTED: usize = 21;
const COMMITS: usize = 22;
const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a block ([`State::written`]), and
/// the nanoseconds in them.
const IN_FLIGHT_ASKS: usize = 25;
const IN_FLIGHT_NS: usize = 26;
const COUNTS: usize = 27;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
static COMMITTED: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}
// ---------------------------------------------------------------------------
// The streaming pressure's figures and the elastic budget.
// (LarpCity PR #5691.)
//
// Refusals are counted twice: per reason above, and here as totals since
// the start that never reset, so a reader takes differences (`crate::cardmem`
// `pressure_tick`).

/// Count disjoint causes. A failure racing a sample belongs to this
/// frame or the next, never both, even if only one frame grows the pool.
static REFUSED_FOR_BUDGET: AtomicU64 = AtomicU64::new(0);
static REFUSED_FOR_SPACE: AtomicU64 = AtomicU64::new(0);

fn refused_any() {
    REFUSED_FOR_SPACE.fetch_add(1, Relaxed);
}

fn refused_for_budget() {
    REFUSED_FOR_BUDGET.fetch_add(1, Relaxed);
}

/// The title's pool use and budget, in bytes; read without its lock, for
/// the pressure.
fn title_use() -> (u64, u64) {
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image.
    unsafe { ((t.used as *const u64).read_volatile(), (t.budget as *const u64).read_volatile()) }
}

/// Cumulative budget and space refusals, pool use and budget in bytes. `None`
/// before the arena is open (the title's counters are not known yet).
pub(crate) fn pressure_sample() -> Option<(u64, u64, u64, u64)> {
    if ARENA[1].load(Relaxed) == 0 {
        return None;
    }
    let (used, budget) = title_use();
    Some((REFUSED_FOR_BUDGET.load(Relaxed), REFUSED_FOR_SPACE.load(Relaxed), used, budget))
}

// ---------------------------------------------------------------------------
// The elastic budget.
//
// The pool budget the title runs with is its own; a new scene asks for more
// at once, while the old one's memory is still held. At the budget the
// title's pager refuses, and the title retries until its own fit has let the
// old scene go. So while the title is refused for the budget and the card
// has room under its target, the budget rises by [`ELASTIC_STEP`] a frame,
// up to the arena (within which hand-outs come), and once the refusals have
// stopped for [`ELASTIC_CALM`] frames, or the card is past its target, it
// goes back down by a step a frame toward the title's own, never under what
// the pool holds then: a budget lowered under the pool's use had the title
// retry tens of thousands of times a frame and shed slowly
// (`crate::cardmem` module comment), one at its use refuses only what is
// new, as at any budget.
//
// The card's use counts the free space in the texture heaps
// (`crate::texheap`), which the pool's next textures are placed in before
// any heap is made. That room, less the allocator's one spare heap, counts
// as room under the target.

/// The title's own pool budget, and the most the elastic one rises to (the
/// arena's size where it is larger); 0: the arena is not open, nothing moves.
static ELASTIC_BASE: AtomicU64 = AtomicU64::new(0);
static ELASTIC_MOST: AtomicU64 = AtomicU64::new(0);
/// Frames since a budget refusal.
static ELASTIC_CALM_FRAMES: AtomicU64 = AtomicU64::new(0);
const ELASTIC_STEP: u64 = 32 << 20;
const ELASTIC_CALM: u64 = 300;

/// Arms the elastic budget when the arena of `arena` bytes opens: the
/// title's own pool budget is the floor, the arena's size the ceiling
/// where it is larger (else nothing moves).
fn elastic_arm(arena: u64) {
    // SAFETY: the title's pool budget, eight bytes in its image; read
    // without its lock, for the elastic budget's bounds.
    let own = unsafe { (title().budget as *const u64).read_volatile() };
    ELASTIC_BASE.store(own, Relaxed);
    ELASTIC_MOST.store(own.max(arena), Relaxed);
}

/// The elastic budget's next value: `budget` now, `base` and `most` its
/// bounds, the pool's use `used`, refusals for the budget this frame,
/// `calm` frames without any, and the card's use against its target, of it
/// `room` free in the texture heaps for the pool's next textures.
#[allow(clippy::too_many_arguments)]
fn elastic_next(
    budget: u64,
    base: u64,
    most: u64,
    used: u64,
    refused: u64,
    calm: u64,
    card: u64,
    room: u64,
    target: u64,
) -> u64 {
    if refused > 0 && card.saturating_sub(room) + ELASTIC_STEP <= target && budget < most {
        return (budget + ELASTIC_STEP).min(most);
    }
    if budget > base && refused == 0 && (calm >= ELASTIC_CALM || card > target) {
        // Never under the pool's use, rounded up to a step.
        let floor = base.max(used.div_ceil(ELASTIC_STEP) * ELASTIC_STEP);
        return budget.saturating_sub(ELASTIC_STEP).max(floor).min(budget);
    }
    budget
}

/// One frame's step of the elastic budget (comment above), with the card's
/// use, the free space in the texture heaps and the target: the new budget
/// if it moved.
pub(crate) fn elastic_tick(card: u64, room: u64, target: u64, refused: u64) -> Option<u64> {
    let base = ELASTIC_BASE.load(Relaxed);
    if base == 0 || ARENA[1].load(Relaxed) == 0 {
        return None;
    }
    let calm = if refused > 0 {
        ELASTIC_CALM_FRAMES.store(0, Relaxed);
        0
    } else {
        ELASTIC_CALM_FRAMES.fetch_add(1, Relaxed) + 1
    };
    let most = ELASTIC_MOST.load(Relaxed);
    let next = |used, budget| elastic_next(budget, base, most, used, refused, calm, card, room, target);
    let (used, budget) = title_use();
    if next(used, budget) == budget {
        return None;
    }
    apply_elastic_step(&Locked::take(), next)
}

// The unlocked sample only avoids taking the lock on steady frames.
// An allocation can have used the last step while this thread waited.
fn apply_elastic_step(l: &Locked<'_>, step: impl FnOnce(u64, u64) -> u64) -> Option<u64> {
    let budget = l.budget();
    let next = step(l.used(), budget);
    if next == budget {
        return None;
    }
    // SAFETY: the title's pool budget, eight bytes in its image, written
    // under its lock as its pager reads it.
    unsafe { (l.0.budget as *mut u64).write_volatile(next) };
    Some(next)
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    if ARENA[1].load(Relaxed) == 0 {
        return;
    }
    let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let (counted, resting, warm_bytes) =
        state().as_ref().map_or((0, 0, 0), |s| (s.counted, s.resting.len(), s.warm.bytes()));
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image; read
    // without its lock, for the log.
    let (used, budget) =
        unsafe { ((t.used as *const u64).read_volatile(), (t.budget as *const u64).read_volatile()) };
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let (textures, texture_bytes, texture_pages) =
        crate::texevents::placed_in(ARENA[0].load(Relaxed) as u64, ARENA[1].load(Relaxed) as u64);
    tracing::debug!(
        "streamed memory per frame (the layer's allocator): handed out {:.1} CPU blocks, {:.1} GPU blocks, {:.1} CPU \
         slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU blocks, \
         {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made small \
         pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena; blocks given back \
         under a read {:.2} (resting now {}); now in use {:.1} MB by its count, {:.1} MB by the title's \
         (g_mem_stream_pool_used, budget {:.1} MB), arena committed {:.1} MB ({:.1} commits and {:.1} decommits a \
         frame, {:.3} ms in them), warm pool {:.1} MB ({:.1} hits, {:.1} misses, {:.1} evicted); {:.1} asks whether \
         a storage read writes a block, {:.3} ms in them; textures placed in it now {} of \
         {:.1} MB, {:.1} MB of that on pages that hold nothing else; loaded textures' pages given up to the system \
         since the start {:.1} MB; broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[RESTED],
        resting,
        mb(counted),
        mb(used),
        mb(budget),
        mb(COMMITTED.load(Relaxed)),
        c[COMMITS],
        c[DECOMMITS],
        c[SYSTEM_NS] / 1e6,
        mb(warm_bytes),
        c[WARM_HITS],
        c[WARM_MISSES],
        c[WARM_EVICTED],
        c[IN_FLIGHT_ASKS],
        c[IN_FLIGHT_NS] / 1e6,
        textures,
        mb(texture_bytes),
        mb(texture_pages),
        mb(crate::mips::given_up_bytes()),
        BREACHES.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_map_pool(mut budget: u64, pages: u32, test: impl FnOnce(&Locked, &mut State)) {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        struct Arena(*mut std::ffi::c_void);
        impl Drop for Arena {
            fn drop(&mut self) {
                // SAFETY: the reservation made below, no longer in use.
                assert_ne!(unsafe { VirtualFree(self.0, 0, MEM_RELEASE) }, 0);
            }
        }
        // SAFETY: reserves a private arena; State commits only its pages.
        let arena = Arena(unsafe {
            VirtualAlloc(std::ptr::null(), pages as usize * PAGE, MEM_RESERVE, PAGE_READWRITE)
        });
        assert!(!arena.0.is_null());
        let (mut used, mut peak, mut starved) = (0u64, 0u64, 0u8);
        extern "system" fn unlock(_: usize) {}
        let title = Title {
            lock: 0,
            lock_fn: 0,
            unlock_fn: unlock as *const () as usize,
            used: (&raw mut used) as usize,
            budget: (&raw mut budget) as usize,
            starved: (&raw mut starved) as usize,
            peak: (&raw mut peak) as usize,
            categories: 0,
        };
        // This isolated pool has no concurrent users and needs no title lock.
        let t = Locked(&title);
        let mut st = State::new(arena.0 as usize, pages);
        test(&t, &mut st);
        assert!(t.used() <= t.budget());
        assert_eq!(t.used(), st.counted);
    }

    fn resource_map(virtuals: u8, sizes: &[u64]) -> Vec<u64> {
        let mut map = vec![0; 2 + 3 * sizes.len()];
        map[0] = u64::from(virtuals) | ((sizes.len() as u64 - u64::from(virtuals)) << 8);
        for (i, &size) in sizes.iter().enumerate() {
            map[4 + 3 * i] = size;
        }
        map
    }

    #[test]
    fn elastic_shrink_rechecks_allocations_under_the_title_lock() {
        let base = ELASTIC_STEP;
        let raised = base * 2;
        let step = |used, budget| elastic_next(budget, base, raised, used, 0, ELASTIC_CALM, 0, 0, raised);
        with_map_pool(raised, 1, |t, _| {
            assert_eq!(step(t.used(), t.budget()), base);
            // A hand-out crosses the proposed budget before the updater gets the lock.
            t.set_used(base + PAGE as u64);
            assert_eq!(apply_elastic_step(t, step), None);
            assert_eq!(t.budget(), raised);
            assert!(t.allows(0));
            t.set_used(0);
            assert_eq!(apply_elastic_step(t, step), Some(base));
            assert_eq!(t.budget(), base);
        });
    }

    #[test]
    fn the_elastic_budget_rises_for_a_scene_while_the_card_has_room_and_never_drops_under_the_use() {
        // (LarpCity PR #5691: the elastic budget.)
        const MB: u64 = 1 << 20;
        let (base, most) = (2400 * MB, 3968 * MB);
        let target = 4899 * MB;
        // Refused at the budget, the card with room: one step up a frame.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, 2700 * MB, 0, target), base + ELASTIC_STEP);
        // Not past the title's own.
        assert_eq!(elastic_next(most, base, most, most, 500, 0, 2700 * MB, 0, target), most);
        // The card at its target: refused as before, no rise.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, target, 0, target), base);
        // At its target with room in the texture heaps: that room counts.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, target, 200 * MB, target), base + ELASTIC_STEP);
        // Less room than a step: no rise.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, target, ELASTIC_STEP / 2, target), base);
        // Room never lowers it: calm or past the target it goes down as before.
        assert_eq!(elastic_next(3000 * MB, base, most, 1500 * MB, 0, 1, target + MB, 500 * MB, target), 3000 * MB - ELASTIC_STEP);
        // Calm: a step down a frame, toward the lowered budget.
        let raised = 3000 * MB;
        assert_eq!(elastic_next(raised, base, most, 1500 * MB, 0, ELASTIC_CALM, 4000 * MB, 0, target), raised - ELASTIC_STEP);
        // Never under the pool's use (rounded up to a step).
        assert_eq!(elastic_next(raised, base, most, 2990 * MB, 0, ELASTIC_CALM, 4000 * MB, 0, target), raised);
        // The card past its target lowers it without the calm, still not under the use.
        assert_eq!(elastic_next(raised, base, most, 2500 * MB, 0, 1, 5000 * MB, 0, target), raised - ELASTIC_STEP);
        // Not calm yet and the card with room: it stays.
        assert_eq!(elastic_next(raised, base, most, 1500 * MB, 0, 10, 4000 * MB, 0, target), raised);
        // At the lowered budget nothing goes lower.
        assert_eq!(elastic_next(base, base, most, 100 * MB, 0, ELASTIC_CALM, 6000 * MB, 0, target), base);
    }

    #[test]
    fn category_scaling_preserves_the_native_pool_for_required_loads() {
        const MIB: u64 = 1 << 20;
        with_map_pool(3977 * MIB, 2, |t, _| {
            // Captured from the Series S session that stalled at a 2500 MiB
            // total pool and recovered with only that total restored.
            let mut categories = [1029, 96, 100, 80, 100, 16, 8, 16, 1, 0].map(|mb| mb * MIB);
            let title = Title { categories: (&raw mut categories) as usize, ..*t.0 };
            // SAFETY: isolated live counters and category array, no workers.
            let changed = unsafe { scale_categories(&title, 2500 * MIB) }.unwrap();
            assert_eq!(categories, [
                678232064, 63242240, 65863680, 52690944, 65863680,
                16 * MIB, 8 * MIB, 16 * MIB, 1 * MIB, 0,
            ]);
            assert_eq!(changed[0], [1029 * MIB, categories[0]]);
            assert_eq!(t.budget(), 3977 * MIB);
            // The recovered session needed about 3799 MiB despite those
            // reduced category targets. Its required loads must still fit.
            assert!(t.allows(3799 * MIB));
        });
    }

    #[test]
    fn category_scaling_leaves_default_and_nonreducing_targets_alone() {
        const MIB: u64 = 1 << 20;
        for (native, target) in [
            (3977 * MIB, 0),
            (3977 * MIB, 3977 * MIB),
            (3977 * MIB, 6000 * MIB),
            (0, 2500 * MIB),
        ] {
            with_map_pool(native, 1, |t, _| {
                let original = [1029, 96, 100, 80, 100, 16, 8, 16, 1, 0].map(|mb| mb * MIB);
                let mut categories = original;
                let title = Title { categories: (&raw mut categories) as usize, ..*t.0 };
                // SAFETY: isolated live counters and category array.
                assert_eq!(unsafe { scale_categories(&title, target) }, None);
                assert_eq!(categories, original);
                assert_eq!(t.budget(), native);
            });
        }
    }

    #[test]
    fn map_reuses_both_small_page_classes_at_the_budget() {
        with_map_pool(2 * PAGE as u64, 4, |t, st| {
            let cpu = st.slots(t, 1, false).unwrap();
            let gpu = st.slots(t, 1, true).unwrap();
            assert_eq!(t.used(), t.budget());
            let mut map = resource_map(1, &[SLOT as u64, SLOT as u64]);
            // SAFETY: a live map with two chunks and an isolated pool.
            assert!(unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(map[3] as usize, cpu + SLOT);
            assert_eq!(map[6] as usize, gpu + SLOT);
            assert_eq!(t.used(), 2 * PAGE as u64);
        });
    }

    #[test]
    fn map_reserves_blocks_before_charging_small_pages() {
        with_map_pool(2 * PAGE as u64, 4, |t, st| {
            // One block and separate CPU/GPU small pages need three pages.
            let mut map = resource_map(2, &[PAGE as u64, SLOT as u64, SLOT as u64]);
            // SAFETY: a live map with three chunks and an isolated pool.
            assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), 0);
            assert!(st.blocks.is_empty());
            assert!(st.small.is_empty());
        });
        with_map_pool(3 * PAGE as u64, 4, |t, st| {
            let mut map = resource_map(2, &[PAGE as u64, SLOT as u64, SLOT as u64]);
            // SAFETY: the same map fits when all three pages can be charged.
            assert!(unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), 3 * PAGE as u64);
            assert_eq!(st.blocks.len(), 1);
            assert_eq!(st.small.len(), 2);
        });
    }

    #[test]
    fn map_signals_pressure_when_separate_small_pages_exhaust_the_budget() {
        with_map_pool(PAGE as u64, 4, |t, st| {
            let mut map = resource_map(1, &[SLOT as u64, SLOT as u64]);
            // SAFETY: a live map with two chunks and an isolated pool.
            assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), 0);
            assert!(st.small.is_empty());
            // SAFETY: the fixture's live pressure byte.
            assert_eq!(unsafe { (t.0.starved as *const u8).read() }, 1);
        });
    }

    #[test]
    fn map_does_not_treat_fragmented_slots_as_a_free_page() {
        with_map_pool(PAGE as u64, 4, |t, st| {
            let live = st.slots(t, 15, false).unwrap();
            let mut map = resource_map(1, &[2 * SLOT as u64]);
            // SAFETY: a live map with one chunk and an isolated pool.
            assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), PAGE as u64);
            assert_eq!(st.small[&st.page_of(live).unwrap()].used, 0x7fff);
        });
    }

    #[test]
    fn map_rollback_preserves_slots_owned_by_an_earlier_map() {
        with_map_pool(PAGE as u64, 4, |t, st| {
            let live = st.slots(t, 1, false).unwrap();
            let mut map = resource_map(1, &[SLOT as u64, SLOT as u64]);
            // SAFETY: CPU slots fit, but the GPU chunk needs another page.
            assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), PAGE as u64);
            assert_eq!(st.small.len(), 1);
            assert_eq!(st.small[&st.page_of(live).unwrap()].used, 1);
        });
    }

    #[test]
    fn map_returns_reserved_block_budget_after_arena_exhaustion() {
        with_map_pool(4 * PAGE as u64, 2, |t, st| {
            let mut map = resource_map(1, &[PAGE as u64; 3]);
            // SAFETY: a live map with three chunks and an isolated pool.
            assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), 0);
            assert!(st.blocks.is_empty());
        });
    }

    fn assert_overflowing_map_refused_before_allocation(sizes: &[u64]) {
        with_map_pool(u64::MAX, 4, |t, st| {
            let mut map = resource_map(1, sizes);
            let before = map.clone();
            // SAFETY: a live map and isolated pool; rejected sizes must not
            // reach the arena allocator, even with an unrestricted budget.
            assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), 0);
            assert!(st.blocks.is_empty());
            assert!(st.small.is_empty());
            // SAFETY: the fixture's live pressure byte.
            assert_eq!(unsafe { (t.0.starved as *const u8).read() }, 1);
            assert_eq!(map, before, "even an earlier valid chunk must stay untouched");
        });
    }

    #[test]
    fn map_refuses_chunk_rounding_overflow_before_allocating() {
        for size in [u64::MAX, u64::MAX - 4095, u64::MAX - 0xFFFE] {
            assert_overflowing_map_refused_before_allocation(&[PAGE as u64, size]);
        }
    }

    #[test]
    fn map_refuses_block_reservation_sum_overflow_before_allocating() {
        // Each chunk can be rounded individually, but their sum cannot.
        assert_overflowing_map_refused_before_allocation(&[1 << 63, 1 << 63]);
        assert_overflowing_map_refused_before_allocation(&[
            PAGE as u64,
            u64::MAX - 0xFFFF,
        ]);
    }

    #[test]
    fn map_accepts_largest_roundable_size_before_checking_arena_capacity() {
        with_map_pool(u64::MAX, 2, |t, st| {
            let mut map = resource_map(1, &[u64::MAX - 0xFFFF]);
            let before = map.clone();
            // SAFETY: the size can be rounded and reserved without overflow;
            // the isolated two-page arena must refuse it for lack of room.
            assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
            assert_eq!(t.used(), 0);
            assert!(st.blocks.is_empty());
            // SAFETY: the fixture's live pressure byte. This is an arena
            // capacity refusal, not an invalid budget estimate.
            assert_eq!(unsafe { (t.0.starved as *const u8).read() }, 0);
            assert_eq!(map, before);
        });
    }

    #[test]
    fn category_scaling_preserves_categories_below_64_mib_floor() {
        const MIB: u64 = 1 << 20;
        with_map_pool(3977 * MIB, 2, |t, _| {
            let mut categories = [1029, 64, 63, 32, 16, 8, 4, 2, 1, 0].map(|mb| mb * MIB);
            let title = Title { categories: (&raw mut categories) as usize, ..*t.0 };
            // SAFETY: isolated live counters and category array, no workers.
            let changed = unsafe { scale_categories(&title, 2000 * MIB) }.unwrap();
            let expected_1029 = ((u128::from(1029 * MIB) * u128::from(2000 * MIB) / u128::from(3977 * MIB)) as u64) & !0xFFFF;
            let expected_64 = ((u128::from(64 * MIB) * u128::from(2000 * MIB) / u128::from(3977 * MIB)) as u64) & !0xFFFF;
            assert_eq!(categories[0], expected_1029);
            assert_eq!(categories[1], expected_64);
            for (i, &mb) in [63u64, 32, 16, 8, 4, 2, 1, 0].iter().enumerate() {
                assert_eq!(categories[i + 2], mb * MIB, "category {} below 64 MiB must stay intact", i + 2);
                assert_eq!(changed[i + 2], [mb * MIB, mb * MIB]);
            }
            assert_eq!(t.budget(), 3977 * MIB);
        });
    }

    #[test]
    fn auto_category_target_covers_explicit_uma_nvidia_wine_and_discrete_tiers() {
        const MIB: u64 = 1 << 20;
        // 1. Explicit --stream-budget always wins.
        assert_eq!(auto_category_target(2000 * MIB, 8 << 30, 8 << 30, 8 << 30, false, false), 2000 * MIB);
        assert_eq!(auto_category_target(2000 * MIB, 16 << 30, 16 << 30, 16 << 30, false, false), 2000 * MIB);
        assert_eq!(auto_category_target(2000 * MIB, 4 << 30, 12 << 30, 512 * MIB, true, false), 2000 * MIB);
        // 2. UMA sizes from Figures::system / 3 regardless of tiny carve-out.
        assert_eq!(auto_category_target(0, 4 << 30, 9 << 30, 512 * MIB, true, false), 3 << 30);
        assert_eq!(auto_category_target(0, 4 << 30, 16 << 30, 0, true, false), ((16 << 30) / 3) & !0xFFFF);
        assert_eq!(auto_category_target(0, 0, 0, 512 * MIB, true, false), 0);
        // 3. Discrete <= 6656 MiB uses 1600 MiB target (capped at 3/4 * cap);
        //    8 GiB keeps (cap - 4 GiB).max(2400 MiB).min(3/4 * cap).
        assert_eq!(auto_category_target(0, 5226 * MIB, 5226 * MIB, 6 << 30, false, false), 1600 * MIB);
        assert_eq!(auto_category_target(0, 6 << 30, 6 << 30, 6 << 30, false, false), 1600 * MIB);
        assert_eq!(auto_category_target(0, 6656 * MIB, 6656 * MIB, 6656 * MIB, false, false), 1600 * MIB);
        assert_eq!(auto_category_target(0, 6657 * MIB, 6657 * MIB, 6657 * MIB, false, false), 2561 * MIB);
        assert_eq!(auto_category_target(0, 7200 * MIB, 7200 * MIB, 8 << 30, false, false), 3104 * MIB);
        assert_eq!(auto_category_target(0, 8 << 30, 8 << 30, 8 << 30, false, false), 4 << 30);
        assert_eq!(auto_category_target(0, 2 << 30, 2 << 30, 4 << 30, false, false), (2 << 30) / 4 * 3);
        // 4. Discrete >= 10 GiB (including 12 GiB) stays unscaled.
        assert_eq!(auto_category_target(0, 8 << 30, 8 << 30, 12 << 30, false, false), 0);
        assert_eq!(auto_category_target(0, 8 << 30, 8 << 30, 16 << 30, false, false), 0);
        assert_eq!(auto_category_target(0, 4 << 30, 4 << 30, 16 << 30, false, false), 0);
        assert_eq!(auto_category_target(0, 10 << 30, 10 << 30, 10 << 30, false, false), 0);
        assert_eq!(auto_category_target(0, 0, 0, 0, false, false), 0);
        assert_eq!(auto_category_target(0, 8 << 30, 8 << 30, 0, false, false), 0);
    }

    #[test]
    fn auto_category_target_on_nvidia_under_wine_is_a_third_at_most_3000_mb() {
        const MIB: u64 = 1 << 20;
        // An asked-for target still stands.
        assert_eq!(auto_category_target(5000 * MIB, 10 << 30, 10 << 30, 12 << 30, false, true), 5000 * MIB);
        // Any card size: a third, at most 3000 MB.
        assert_eq!(auto_category_target(0, 10302 * MIB, 10302 * MIB, 12 << 30, false, true), 3000 * MIB);
        assert_eq!(auto_category_target(0, 22 << 30, 22 << 30, 24 << 30, false, true), 3000 * MIB);
        assert_eq!(auto_category_target(0, 7 << 30, 7 << 30, 8 << 30, false, true), ((7 << 30) / 3) & !0xFFFF);
        assert_eq!(auto_category_target(0, 0, 0, 0, false, true), 0);
    }

    static TEST_SERIAL: Mutex<()> = Mutex::new(());
    thread_local! {
        pub(super) static LAST_BLOCK_UNMAP: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    }
    static TEST_TITLE_LOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static TEST_USED: AtomicU64 = AtomicU64::new(0);
    static TEST_BUDGET: AtomicU64 = AtomicU64::new(0);
    static TEST_STARVED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static TEST_PEAK: AtomicU64 = AtomicU64::new(0);
    static TEST_CATEGORIES: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];

    extern "system" fn test_lock(addr: usize) {
        let flag = unsafe { &*(addr as *const std::sync::atomic::AtomicBool) };
        while flag.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            std::hint::spin_loop();
        }
    }

    extern "system" fn test_unlock(addr: usize) {
        let flag = unsafe { &*(addr as *const std::sync::atomic::AtomicBool) };
        flag.store(false, Ordering::Release);
    }

    struct TestArena {
        base: usize,
    }

    impl TestArena {
        fn open(pages: usize, budget: u64) -> Self {
            use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
            TEST_TITLE_LOCK.store(false, Ordering::Release);
            TEST_USED.store(0, Relaxed);
            TEST_BUDGET.store(budget, Relaxed);
            TEST_STARVED.store(0, Relaxed);
            TEST_PEAK.store(0, Relaxed);
            install(
                Title {
                    lock: std::ptr::addr_of!(TEST_TITLE_LOCK) as usize,
                    lock_fn: (test_lock as extern "system" fn(usize)) as usize,
                    unlock_fn: (test_unlock as extern "system" fn(usize)) as usize,
                    used: TEST_USED.as_ptr() as usize,
                    budget: TEST_BUDGET.as_ptr() as usize,
                    starved: TEST_STARVED.as_ptr() as usize,
                    peak: TEST_PEAK.as_ptr() as usize,
                    categories: TEST_CATEGORIES[0].as_ptr() as usize,
                },
                |_, _| false,
                None,
            );
            let len = pages * PAGE;
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!ptr.is_null(), "VirtualAlloc reserve failed");
            let base = ptr as usize;
            open(base, len);
            Self { base }
        }
    }

    impl Drop for TestArena {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            clear_arena();
            let ok = unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
            assert_ne!(ok, 0, "VirtualFree release failed");
        }
    }

    const WAIT_READY_TIMEOUT: Duration = Duration::from_secs(5);

    impl RefusalKind {
        fn waiters(self) -> &'static AtomicUsize {
            match self {
                Self::Budget => &BUDGET_FREE.waiters[0],
                Self::CpuSlots(n) => &CPU_SLOT_FREE.waiters[Self::slot_index(n)],
                Self::GpuSlots(n) => &GPU_SLOT_FREE.waiters[Self::slot_index(n)],
            }
        }

        fn wait_lock(self) -> &'static Mutex<u64> {
            match self {
                Self::Budget => &BUDGET_FREE.wait.0,
                Self::CpuSlots(_) => &CPU_SLOT_FREE.wait.0,
                Self::GpuSlots(_) => &GPU_SLOT_FREE.wait.0,
            }
        }
    }

    struct ParkedWaiter {
        kind: RefusalKind,
        handle: Option<std::thread::JoinHandle<Duration>>,
    }

    impl ParkedWaiter {
        fn join(mut self) -> Duration {
            self.handle.take().expect("waiter already joined").join().expect("waiter thread should join")
        }
    }

    impl Drop for ParkedWaiter {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                match self.kind {
                    RefusalKind::Budget => BUDGET_FREE.notify_up_to(1),
                    RefusalKind::CpuSlots(_) => CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
                    RefusalKind::GpuSlots(_) => GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
                }
                let _ = handle.join();
            }
        }
    }

    fn spawn_parked_waiter(kind: RefusalKind, backoff: Duration) -> ParkedWaiter {
        let waiters_before = kind.waiters().load(Ordering::SeqCst);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let handle = std::thread::spawn(move || {
            reset_refusal_spin();
            for _ in 0..REFUSAL_SPIN_THRESHOLD {
                backoff_refusal_with(kind, backoff);
            }
            let wait_start = std::time::Instant::now();
            backoff_refusal_with_hook(kind, backoff, move || {
                let _ = ready_tx.send(());
            });
            wait_start.elapsed()
        });
        let waiter = ParkedWaiter { kind, handle: Some(handle) };
        ready_rx
            .recv_timeout(WAIT_READY_TIMEOUT)
            .expect("waiter should reach condvar wait boundary before timeout");
        let _guard = kind.wait_lock().lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            kind.waiters().load(Ordering::SeqCst),
            waiters_before + 1,
            "waiter exited condvar wait before the test thread acquired the wait-boundary lock"
        );
        waiter
    }

    fn assert_all_waiters_zero() {
        assert_eq!(BUDGET_FREE.waiters[0].load(Ordering::SeqCst), 0);
        assert!(CPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
        assert!(GPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
    }

    fn single_virtual_map(size: u64) -> [u8; 40] {
        let mut map = [0u8; 40];
        map[0] = 1;
        map[1] = 0;
        map[32..40].copy_from_slice(&size.to_le_bytes());
        map
    }

    fn single_physical_map(size: u64) -> [u8; 40] {
        let mut map = [0u8; 40];
        map[0] = 0;
        map[1] = 1;
        map[32..40].copy_from_slice(&size.to_le_bytes());
        map
    }

    fn mixed_small_map(virtual_size: u64, physical_size: u64) -> [u8; 64] {
        let mut map = [0u8; 64];
        map[0] = 1;
        map[1] = 1;
        map[32..40].copy_from_slice(&virtual_size.to_le_bytes());
        map[56..64].copy_from_slice(&physical_size.to_le_bytes());
        map
    }

    fn map_dest(map: &[u8; 40]) -> usize {
        u64::from_le_bytes(map[24..32].try_into().expect("destination slice is 8 bytes")) as usize
    }

    #[test]
    fn kept_page_limit_honours_explicit_budgets_and_small_hosts() {
        assert_eq!(keep_mb(None, Some(16 << 30)), 64);
        assert_eq!(keep_mb(None, Some((16 << 30) + 1)), 256);
        assert_eq!(keep_mb(None, None), 256);
        for mb in [0, 32, 512] {
            assert_eq!(keep_mb(Some(mb), Some(8 << 30)), mb);
        }
    }

    #[test]
    fn reclaim_is_bounded_and_only_decommits_returned_pages() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let _arena = TestArena::open(64, 64 * PAGE as u64);
        let mut live = Vec::new();
        let mut returned = Vec::new();
        for i in 0..40usize {
            let mut m = single_virtual_map(PAGE as u64);
            assert!(unsafe { alloc_map(m.as_mut_ptr()) });
            if i < 8 {
                live.push(m);
            } else {
                returned.push(m);
            }
        }
        for m in &mut returned {
            unsafe { free_map(m.as_mut_ptr()) };
        }
        assert_eq!(state().as_ref().unwrap().warm.bytes(), 32 * PAGE as u64);
        let before = COMMITTED.load(Relaxed);
        reclaim_kept();
        assert_eq!(state().as_ref().unwrap().warm.bytes(), 16 * PAGE as u64);
        assert_eq!(COMMITTED.load(Relaxed), before - 16 * PAGE as u64);
        reclaim_kept();
        assert_eq!(state().as_ref().unwrap().warm.bytes(), 0);
        assert_eq!(COMMITTED.load(Relaxed), before - 32 * PAGE as u64);
        for m in &mut live {
            let addr = map_dest(m);
            // SAFETY: live allocations were never returned and must remain committed.
            unsafe { (addr as *mut u8).write_volatile(1) };
            unsafe { free_map(m.as_mut_ptr()) };
        }
    }

    #[test]
    fn release_cannot_wrap_the_streaming_budget_counter() {
        with_map_pool(PAGE as u64, 1, |t, _| {
            let before = BREACHES.load(Relaxed);
            t.set_used(1);
            t.release_used(PAGE as u64);
            assert_eq!(t.used(), 0);
            assert_eq!(BREACHES.load(Relaxed), before + 1);
        });
    }

    #[test]
    fn three_page_map_rejects_bad_frees_then_returns_its_whole_buddy() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let page = PAGE as u64;
        let arena = TestArena::open(4, 4 * page);
        let before = BREACHES.load(Relaxed);
        let epochs = || [BUDGET_FREE.epoch(0), CPU_SLOT_FREE.epoch(14), GPU_SLOT_FREE.epoch(14)];
        let initial = epochs();
        let mut map = single_physical_map(2 * page + 1);
        assert!(unsafe { alloc_map(map.as_mut_ptr()) });
        assert_eq!(TEST_PEAK.load(Relaxed), 3 * page);
        LAST_BLOCK_UNMAP.set(None);
        for bad in [4 * page, 2 * page, u64::MAX, 0] {
            map[32..].copy_from_slice(&bad.to_le_bytes());
            unsafe { free_map(map.as_mut_ptr()) };
            assert_eq!(TEST_USED.load(Relaxed), 3 * page);
            assert_eq!(state().as_ref().unwrap().counted, 3 * page);
            assert_eq!(epochs(), initial);
            assert_eq!(LAST_BLOCK_UNMAP.get(), None);
        }
        map[32..].copy_from_slice(&(2 * page + 1).to_le_bytes());
        map[..2].copy_from_slice(&[1, 0]); // Wrong class.
        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(epochs(), initial);
        map[..2].copy_from_slice(&[0, 1]);
        let waiter = spawn_parked_waiter(RefusalKind::Budget, WAIT_READY_TIMEOUT);
        unsafe { free_map(map.as_mut_ptr()) };
        assert!(waiter.join() < Duration::from_secs(1));
        assert_eq!(LAST_BLOCK_UNMAP.take(), Some((arena.base, 3 * PAGE)));
        assert_eq!(epochs(), initial.map(|n| n + 1));
        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(LAST_BLOCK_UNMAP.get(), None);
        assert_eq!(epochs(), initial.map(|n| n + 1));
        assert_eq!(BREACHES.load(Relaxed), before + 6);
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_eq!(state().as_ref().unwrap().counted, 0);
        let mut full = single_virtual_map(4 * page);
        assert!(unsafe { alloc_map(full.as_mut_ptr()) });
        assert_eq!(map_dest(&full), arena.base);
        unsafe { free_map(full.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
    }

    #[test]
    fn mixed_rollback_returns_even_unattempted_blocks_and_preserves_prior_slots() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let page = PAGE as u64;
        let _arena = TestArena::open(8, 5 * page);
        let mut pinned = single_virtual_map(1);
        assert!(unsafe { alloc_map(pinned.as_mut_ptr()) });
        // CPU slot reuses pinned. The GPU slot needs a sixth charged
        // page once both blocks have been reserved.
        let mut map = resource_map(2, &[1, page, 1, 3 * page]);
        let epoch = BUDGET_FREE.epoch(0);
        assert!(!unsafe { alloc_map(map.as_mut_ptr().cast()) });
        assert_eq!(TEST_USED.load(Relaxed), page);
        assert_eq!(BUDGET_FREE.epoch(0), epoch);
        {
            let guard = state();
            let st = guard.as_ref().unwrap();
            assert_eq!(st.counted, page);
            assert!(st.blocks.is_empty());
            assert_eq!(st.small[&0].used, 1);
        }
        unsafe { free_map(pinned.as_mut_ptr()) };
        TEST_BUDGET.store(6 * page, Relaxed);
        assert!(unsafe { alloc_map(map.as_mut_ptr().cast()) });
        assert_eq!(TEST_USED.load(Relaxed), 6 * page);
        unsafe { free_map(map.as_mut_ptr().cast()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_eq!(state().as_ref().unwrap().counted, 0);
    }

    #[test]
    fn public_trim_wakes_only_fitting_cpu_slots_until_the_page_empties() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _arena = TestArena::open(1, PAGE as u64);
        let mut map = single_virtual_map(PAGE as u64);
        assert!(unsafe { alloc_map(map.as_mut_ptr()) });
        let epochs = || [BUDGET_FREE.epoch(0), CPU_SLOT_FREE.epoch(11), CPU_SLOT_FREE.epoch(12), GPU_SLOT_FREE.epoch(0)];
        let [budget, cpu12, cpu13, gpu] = epochs();
        map[2] = 4;
        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(epochs(), [budget, cpu12 + 1, cpu13, gpu]);
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        assert_eq!(state().as_ref().unwrap().small[&0].used, 15);
        map[2] = 0;
        map[32..].copy_from_slice(&((4 * SLOT) as u64).to_le_bytes());
        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(epochs(), [budget + 1, cpu12 + 2, cpu13 + 1, gpu + 1]);
        assert_eq!(TEST_USED.load(Relaxed), 0);
    }

    #[test]
    fn refusal_backoff_skips_short_bursts_and_times_out() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset_refusal_spin();

        let t0 = std::time::Instant::now();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
        }
        assert!(t0.elapsed() < Duration::from_millis(50), "short bursts must not sleep");

        reset_refusal_spin();
        let t1 = std::time::Instant::now();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
        }
        assert!(t1.elapsed() < Duration::from_millis(50), "reset_refusal_spin must restore burst budget");

        notify_freed(true, FreedSlots::default());
        let t2 = std::time::Instant::now();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
        }
        assert!(t2.elapsed() < Duration::from_millis(50), "notify_freed(true, _) must restore budget burst");

        let wait_start = std::time::Instant::now();
        backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(60));
        let waited = wait_start.elapsed();
        assert!(waited >= Duration::from_millis(35), "timeout path must park until backoff expires (waited {waited:?})");
        assert_all_waiters_zero();
    }

    #[test]
    fn refusal_backoff_wakes_promptly_at_wait_boundary() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        assert_all_waiters_zero();

        let waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(5));
        notify_freed(true, FreedSlots::default());

        let waited = waiter.join();
        assert!(waited < Duration::from_secs(1), "notify_freed should wake parked waiter promptly (waited {waited:?})");
        assert_all_waiters_zero();
    }

    #[test]
    fn slot_only_free_keeps_budget_backoff_throttled_until_last_slot_empties_page() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, (2 * PAGE) as u64);

        let mut map_a = single_virtual_map(SLOT as u64);
        let mut map_b = single_virtual_map(SLOT as u64);
        assert!(unsafe { alloc_map(map_a.as_mut_ptr()) });
        assert!(unsafe { alloc_map(map_b.as_mut_ptr()) });
        assert_eq!(map_dest(&map_a) / PAGE, map_dest(&map_b) / PAGE, "both small chunks must share one 64 KiB page");
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);

        let mut map_big = single_virtual_map((2 * PAGE) as u64);
        reset_refusal_spin();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            assert!(!unsafe { alloc_map(map_big.as_mut_ptr()) });
        }
        assert_eq!(TEST_STARVED.load(Relaxed), 1);

        let budget_epoch_before = BUDGET_FREE.epoch(0);
        let cpu_epoch_before = CPU_SLOT_FREE.epoch(0);
        let gpu_epoch_before = GPU_SLOT_FREE.epoch(0);

        let cpu_slot_waiter = spawn_parked_waiter(RefusalKind::CpuSlots(1), Duration::from_secs(5));
        let budget_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_millis(250));

        unsafe { free_map(map_a.as_mut_ptr()) };

        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64, "partially occupied small page stays charged");
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before, "slot-only free must not advance BUDGET_FREE");
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu_epoch_before, "CPU slot-only free must not advance GPU_SLOT_FREE");
        assert_eq!(CPU_SLOT_FREE.epoch(0), cpu_epoch_before + 1, "CPU slot-only free must advance CPU_SLOT_FREE");

        let cpu_waited = cpu_slot_waiter.join();
        assert!(cpu_waited < Duration::from_secs(1));
        let budget_waited = budget_waiter.join();
        assert!(budget_waited >= Duration::from_millis(120));

        let empty_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(5));
        unsafe { free_map(map_b.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before + 1);
        let empty_waited = empty_waiter.join();
        assert!(empty_waited < Duration::from_secs(1));

        assert!(unsafe { alloc_map(map_big.as_mut_ptr()) });
        unsafe { free_map(map_big.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before);
    }

    #[test]
    fn partial_handout_budget_refusal_stays_throttled_across_unrelated_slot_churn() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(6, (3 * PAGE) as u64);

        let mut cpu_pinned = single_virtual_map((15 * SLOT) as u64);
        let mut gpu_pinned_a = single_physical_map((15 * SLOT) as u64);
        let mut gpu_pinned_b = single_physical_map(SLOT as u64);
        assert!(unsafe { alloc_map(cpu_pinned.as_mut_ptr()) });
        assert!(unsafe { alloc_map(gpu_pinned_a.as_mut_ptr()) });
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

        let mut mixed = mixed_small_map((2 * SLOT) as u64, SLOT as u64);
        reset_refusal_spin();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        }
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

        let budget_epoch_before = BUDGET_FREE.epoch(0);
        let gpu1_epoch_before = GPU_SLOT_FREE.epoch(0);

        let gpu_slot_wake = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_secs(5));
        unsafe { free_map(gpu_pinned_b.as_mut_ptr()) };
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before);
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu1_epoch_before + 1);
        assert!(gpu_slot_wake.join() < Duration::from_secs(1));
        assert!(unsafe { alloc_map(mixed.as_mut_ptr()) });
        unsafe {
            free_map(mixed.as_mut_ptr());
            free_map(gpu_pinned_a.as_mut_ptr());
            free_map(cpu_pinned.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before);
    }

    struct HeadroomGuard;
    impl Drop for HeadroomGuard {
        fn drop(&mut self) {
            TEST_HEADROOM.store(TEST_HEADROOM_LIVE, Relaxed);
        }
    }

    fn with_headroom(bytes: Option<u64>) -> HeadroomGuard {
        TEST_HEADROOM.store(bytes.unwrap_or(TEST_HEADROOM_NONE), Relaxed);
        HeadroomGuard
    }

    fn map_of(sizes: &[u64]) -> Vec<u8> {
        let mut buf = vec![0u8; 16 + 24 * sizes.len()];
        buf[0] = sizes.len() as u8;
        for (i, &size) in sizes.iter().enumerate() {
            let off = 16 + 24 * i + 16;
            buf[off..off + 8].copy_from_slice(&size.to_le_bytes());
        }
        buf
    }

    fn query_page_state(addr: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut mbi = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();
        // SAFETY: `mbi` is writable for `size_of::<MEMORY_BASIC_INFORMATION>()`.
        let queried = unsafe {
            VirtualQuery(
                addr as *const _,
                mbi.as_mut_ptr(),
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert_ne!(queried, 0, "VirtualQuery failed");
        // SAFETY: initialized by `VirtualQuery`.
        unsafe { mbi.assume_init() }.State
    }

    #[test]
    fn warm_cap_scales_with_system_commit_headroom() {
        assert_eq!(warm_cap_for_headroom(None), WARM_CAP_NORMAL);
        assert_eq!(warm_cap_for_headroom(Some(16 << 30)), WARM_CAP_NORMAL);
        assert_eq!(warm_cap_for_headroom(Some(HEADROOM_LOW)), WARM_CAP_NORMAL);
        assert_eq!(warm_cap_for_headroom(Some(HEADROOM_LOW - 1)), WARM_CAP_LOW);
        assert_eq!(warm_cap_for_headroom(Some(HEADROOM_CRITICAL)), WARM_CAP_LOW);
        assert_eq!(warm_cap_for_headroom(Some(HEADROOM_CRITICAL - 1)), WARM_CAP_CRITICAL);
        assert_eq!(warm_cap_for_headroom(Some(0)), WARM_CAP_CRITICAL);
    }

    #[test]
    fn warm_pool_reuses_lifo_within_order_and_evicts_oldest_globally() {
        let mut pool = WarmPool::new();
        assert!(pool.is_empty());
        pool.push(1, 0, 1);
        pool.push(2, 1, 2);
        pool.push(5, 0, 1);
        assert_eq!(pool.bytes(), 4 * PAGE as u64);

        assert_eq!(pool.pop_for(0, 1), Some((5, 1)));
        assert_eq!(pool.bytes(), 3 * PAGE as u64);

        pool.push(8, 2, 4);
        assert_eq!(pool.bytes(), 7 * PAGE as u64);
        let mut pending = Vec::new();
        assert!(pool.evict_oldest(&mut pending));
        assert!(pool.evict_oldest(&mut pending));
        assert_eq!(
            pending.iter().map(|p| (p.page, p.order, p.committed)).collect::<Vec<_>>(),
            vec![(1, Some(0), 1), (2, Some(1), 2)]
        );
        assert_eq!(pool.bytes(), 4 * PAGE as u64);

        pool.evict_over(0, &mut pending);
        assert!(pool.is_empty());
        assert_eq!(pool.bytes(), 0);
        assert_eq!(pending.len(), 3);
    }

    #[test]
    fn warm_pool_evicts_only_aged_blocks_down_to_target_and_shrinks_after_drain() {
        let mut pool = WarmPool::new();
        for p in 0..100u32 {
            assert!(pool.push_at(p, 7, 1 + p, 1_000 + u64::from(p)));
        }
        let old_nodes_cap = pool.nodes.capacity();
        assert!(old_nodes_cap > WARM_SHRINK_MIN_CAP);
        assert!(pool.by_exact.capacity() > WARM_SHRINK_MIN_CAP);
        let mut pending = Vec::new();

        // Not old enough yet: nothing evicted.
        pool.evict_idle(1_000 + WARM_IDLE_MS - 1, WARM_IDLE_MS, 0, WARM_IDLE_BATCH, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(pool.len, 100);

        // At age boundary, respect batch limit and stop once head is fresh.
        pool.evict_idle(1_000 + WARM_IDLE_MS + 10, WARM_IDLE_MS, 0, WARM_IDLE_BATCH, &mut pending);
        assert_eq!(pending.len(), 11);
        assert_eq!(pool.len, 89);
        pool.assert_invariants();

        // Respect target_bytes even when all remaining blocks are old.
        let target: u64 = (20..100u32).map(|p| u64::from(1 + p) * PAGE as u64).sum();
        pool.evict_idle(100_000, WARM_IDLE_MS, target, WARM_LOW_RAM_BATCH, &mut pending);
        assert_eq!(pool.bytes(), target);
        assert_eq!(pool.len, 80);
        pool.assert_invariants();

        // Full eviction shrinks metadata vectors back down.
        pool.evict_idle(100_000, 0, 0, WARM_LOW_RAM_BATCH, &mut pending);
        assert!(pool.is_empty());
        assert_eq!(pool.nodes.capacity(), 0);
        assert_eq!(pool.free_indices.capacity(), 0);
        assert!(pool.by_exact.capacity() <= WARM_SHRINK_MIN_CAP);
        pool.assert_invariants();
    }

    #[test]
    fn warm_pool_compacts_sparse_nodes_preserving_order_and_invariants() {
        let mut pool = WarmPool::new();
        for p in 0..128u32 {
            let committed = 1 + (p % 4);
            assert!(pool.push_at(p, 2, committed, 10 + u64::from(p)));
        }
        let mut pending = Vec::new();
        pool.evict_idle(10_000, 0, 0, 110, &mut pending);
        assert_eq!(pool.len, 18);
        assert_eq!(pool.nodes.len(), 18);
        assert!(pool.free_indices.is_empty());
        pool.assert_invariants();
        let mut rest = Vec::new();
        pool.drain_all(&mut rest);
        assert_eq!(
            rest.iter().map(|p| p.page).collect::<Vec<_>>(),
            (110..128u32).collect::<Vec<_>>()
        );
        assert!(pool.nodes.capacity() <= WARM_SHRINK_MIN_CAP);
        assert_eq!(pool.free_indices.capacity(), 0);
        assert!(pool.by_exact.capacity() <= WARM_SHRINK_MIN_CAP);
    }

    #[test]
    fn warm_pool_exact_match_and_eviction_are_o1_with_mixed_committed_sizes() {
        let mut guards = WarmPool::new();
        assert!(!guards.push(0, MAX_ORDER + 1, 1));
        assert!(!guards.push(0, 2, 0));
        assert!(!guards.push(0, 2, 5));
        guards.assert_invariants();

        let mut order0 = WarmPool::new();
        for p in 0..32u32 {
            assert!(order0.push(p, 0, 1));
        }
        assert!(order0.by_exact.is_empty());
        assert_eq!(order0.pop_for(0, 1), Some((31, 1)));
        assert!(order0.by_exact.is_empty());
        order0.assert_invariants();

        let mut exact = WarmPool::new();
        assert!(exact.push(100, 3, 5));
        assert!(exact.push(101, 0, 1));
        assert!(exact.push(102, 3, 5));
        assert!(exact.push(103, 1, 2));
        assert!(exact.push(104, 3, 8));
        exact.assert_invariants();

        assert_eq!(exact.pop_for(3, 5), Some((102, 5)));
        exact.assert_invariants();
        assert_eq!(exact.pop_for(3, 5), Some((100, 5)));
        exact.assert_invariants();

        assert!(exact.push(105, 3, 7));
        assert_eq!(exact.pop_for(3, 6), Some((105, 7)));
        exact.assert_invariants();

        let mut evicted = Vec::new();
        assert!(exact.evict_oldest(&mut evicted));
        assert!(exact.evict_oldest(&mut evicted));
        assert!(exact.evict_oldest(&mut evicted));
        assert!(!exact.evict_oldest(&mut evicted));
        assert_eq!(
            evicted.iter().map(|p| (p.page, p.order, p.committed)).collect::<Vec<_>>(),
            vec![(101, Some(0), 1), (103, Some(1), 2), (104, Some(3), 8)]
        );
        exact.assert_invariants();

        let mut pool = WarmPool::new();
        let mut model: Vec<(u32, usize, u32)> = Vec::new();
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_page = 1u32;
        for _ in 0..5000usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let action = rng % 10;
            if action < 5 || model.len() < 32 {
                let order = ((rng >> 8) % 5) as usize;
                let max_c = 1u32 << order;
                let committed = 1 + (((rng >> 16) as u32) % max_c);
                let page = next_page;
                next_page += 1;
                assert!(pool.push(page, order, committed));
                model.push((page, order, committed));
            } else if action < 8 {
                let order = ((rng >> 8) % 5) as usize;
                let max_c = 1u32 << order;
                let needed = 1 + (((rng >> 16) as u32) % max_c);
                let expected = model
                    .iter()
                    .rposition(|&(_, o, c)| o == order && c == needed)
                    .or_else(|| model.iter().rposition(|&(_, o, _)| o == order))
                    .map(|idx| {
                        let (p, _, c) = model.remove(idx);
                        (p, c)
                    });
                assert_eq!(pool.pop_for(order, needed), expected);
            } else {
                let mut pend = Vec::new();
                if model.is_empty() {
                    assert!(!pool.evict_oldest(&mut pend));
                } else {
                    assert!(pool.evict_oldest(&mut pend));
                    let (p, o, c) = model.remove(0);
                    assert_eq!((pend[0].page, pend[0].order, pend[0].committed), (p, Some(o), c));
                }
            }
            pool.assert_invariants();
        }
        let mut final_pend = Vec::new();
        let got_drained = pool.drain_all(&mut final_pend);
        assert_eq!(got_drained as usize, model.len());
        for (got, exp) in final_pend.iter().zip(model.iter()) {
            assert_eq!((got.page, got.order, got.committed), (exp.0, Some(exp.1), exp.2));
        }
        pool.assert_invariants();
    }

    #[test]
    fn warm_pool_reuses_real_arena_blocks_and_small_pages_without_commit_churn() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let _arena = TestArena::open(8, 16 * PAGE as u64);

        let commits0 = FRAME[COMMITS].load(Relaxed);
        let decommits0 = FRAME[DECOMMITS].load(Relaxed);
        let hits0 = FRAME[WARM_HITS].load(Relaxed);
        let misses0 = FRAME[WARM_MISSES].load(Relaxed);
        let committed0 = COMMITTED.load(Relaxed);

        let mut map = map_of(&[2 * PAGE as u64, SLOT as u64]);
        assert!(unsafe { alloc_map(map.as_mut_ptr()) });
        let first_block = u64::from_le_bytes(map[24..32].try_into().unwrap());
        let first_small = u64::from_le_bytes(map[48..56].try_into().unwrap());
        assert_eq!(FRAME[WARM_MISSES].load(Relaxed), misses0 + 2);
        assert_eq!(FRAME[COMMITS].load(Relaxed), commits0 + 2);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

        let mut map2 = map_of(&[2 * PAGE as u64, SLOT as u64]);
        assert!(unsafe { alloc_map(map2.as_mut_ptr()) });
        assert_eq!(u64::from_le_bytes(map2[24..32].try_into().unwrap()), first_block);
        assert_eq!(u64::from_le_bytes(map2[48..56].try_into().unwrap()), first_small);
        assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 2);
        assert_eq!(FRAME[COMMITS].load(Relaxed), commits0 + 2);
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0);

        unsafe { free_map(map2.as_mut_ptr()) };
    }

    #[test]
    fn warm_pool_handles_partial_tail_commit_and_shrinking_reuse() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let _arena = TestArena::open(8, 16 * PAGE as u64);

        let commits0 = FRAME[COMMITS].load(Relaxed);
        let decommits0 = FRAME[DECOMMITS].load(Relaxed);
        let hits0 = FRAME[WARM_HITS].load(Relaxed);
        let committed0 = COMMITTED.load(Relaxed);

        let mut grow_map = map_of(&[3 * PAGE as u64]);
        assert!(unsafe { alloc_map(grow_map.as_mut_ptr()) });
        let base_addr = u64::from_le_bytes(grow_map[24..32].try_into().unwrap());
        unsafe { free_map(grow_map.as_mut_ptr()) };
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

        let mut full_map = map_of(&[4 * PAGE as u64]);
        assert!(unsafe { alloc_map(full_map.as_mut_ptr()) });
        assert_eq!(u64::from_le_bytes(full_map[24..32].try_into().unwrap()), base_addr);
        assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 1);
        assert_eq!(FRAME[COMMITS].load(Relaxed), commits0 + 2);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
        unsafe { free_map(full_map.as_mut_ptr()) };

        let mut shrink_map = map_of(&[3 * PAGE as u64]);
        assert!(unsafe { alloc_map(shrink_map.as_mut_ptr()) });
        assert_eq!(u64::from_le_bytes(shrink_map[24..32].try_into().unwrap()), base_addr);
        assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 2);
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

        unsafe { free_map(shrink_map.as_mut_ptr()) };
        assert_eq!(state().as_ref().expect("open").counted, 0);
    }

    #[test]
    fn warm_pool_evicts_on_critical_headroom_and_drains_on_buddy_miss_and_drop() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let arena = TestArena::open(4, 16 * PAGE as u64);
        let committed0 = COMMITTED.load(Relaxed);

        let mut four_ones = map_of(&[PAGE as u64, PAGE as u64, PAGE as u64, PAGE as u64]);
        assert!(unsafe { alloc_map(four_ones.as_mut_ptr()) });
        unsafe { free_map(four_ones.as_mut_ptr()) };
        assert_eq!(state().as_ref().expect("open").warm.bytes(), 4 * PAGE as u64);

        let decommits_before_drain = FRAME[DECOMMITS].load(Relaxed);
        let refused_room0 = FRAME[REFUSED_ROOM].load(Relaxed);
        let refused_space0 = REFUSED_FOR_SPACE.load(Relaxed);
        let mut whole = map_of(&[4 * PAGE as u64]);
        assert!(unsafe { alloc_map(whole.as_mut_ptr()) });
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits_before_drain + 4);
        assert_eq!(FRAME[REFUSED_ROOM].load(Relaxed), refused_room0);
        assert_eq!(REFUSED_FOR_SPACE.load(Relaxed), refused_space0);
        assert_eq!(state().as_ref().expect("open").warm.bytes(), 0);

        TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
        let decommits_before_crit = FRAME[DECOMMITS].load(Relaxed);
        unsafe { free_map(whole.as_mut_ptr()) };
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits_before_crit + 1);
        assert_eq!(COMMITTED.load(Relaxed), committed0);

        TEST_HEADROOM.store(8 << 30, Relaxed);
        let mut rewarm = map_of(&[2 * PAGE as u64]);
        assert!(unsafe { alloc_map(rewarm.as_mut_ptr()) });
        unsafe { free_map(rewarm.as_mut_ptr()) };
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 2 * PAGE as u64);

        drop(arena);
        assert_eq!(COMMITTED.load(Relaxed), committed0);
    }

    #[test]
    fn reopening_same_base_waits_for_in_flight_decommit_batch() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let len = 4 * PAGE;
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!ptr.is_null(), "VirtualAlloc reserve failed");
        let base = ptr as usize;

        struct RawArena(usize);
        impl Drop for RawArena {
            fn drop(&mut self) {
                clear_arena();
                let ok = unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
                assert_ne!(ok, 0, "VirtualFree release failed");
            }
        }
        let _guard = RawArena(base);
        TestArena::open(4, 16 * PAGE as u64);
        clear_arena();
        TEST_USED.store(0, Relaxed);
        TEST_BUDGET.store(16 * PAGE as u64, Relaxed);
        open(base, len);

        let committed0 = COMMITTED.load(Relaxed);
        let mut first = map_of(&[PAGE as u64]);
        assert!(unsafe { alloc_map(first.as_mut_ptr()) });
        let batch = {
            let mut g = state();
            let st = g.as_mut().expect("open");
            assert!(st.unblock_with_cap(base, PAGE as u64, Kind::Cpu, "test", 0).is_some());
            TEST_USED.store(0, Relaxed);
            st.take_pending()
        };
        assert!(batch.is_some());

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _ = entered_tx.send(());
            open(base, len);
            let mut reopen_map = map_of(&[PAGE as u64]);
            let ok = unsafe { alloc_map(reopen_map.as_mut_ptr()) };
            let _ = done_tx.send(ok);
        });

        entered_rx.recv().unwrap();
        assert!(
            done_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "same-base open must wait while an old decommit batch is in flight"
        );
        finish_decommits(batch);
        assert!(done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        worker.join().unwrap();

        assert_eq!(query_page_state(base), MEM_COMMIT);
        assert_eq!(state().as_ref().expect("open").counted, PAGE as u64);
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + PAGE as u64);
    }

    #[test]
    fn shrinking_reuse_rollback_absorbs_pending_tail_and_success_trims_outside_locks() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let _arena = TestArena::open(8, 16 * PAGE as u64);
        let committed0 = COMMITTED.load(Relaxed);

        let mut four = map_of(&[4 * PAGE as u64]);
        assert!(unsafe { alloc_map(four.as_mut_ptr()) });
        let base_addr = u64::from_le_bytes(four[24..32].try_into().unwrap()) as usize;
        unsafe { free_map(four.as_mut_ptr()) };

        let decommits0 = FRAME[DECOMMITS].load(Relaxed);
        let mut fail_after_shrink = map_of(&[3 * PAGE as u64, 10 * PAGE as u64]);
        assert!(!unsafe { alloc_map(fail_after_shrink.as_mut_ptr()) });
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
        assert_eq!(state().as_ref().expect("open").warm.bytes(), 4 * PAGE as u64);

        let mut three = map_of(&[3 * PAGE as u64]);
        assert!(unsafe { alloc_map(three.as_mut_ptr()) });
        assert_eq!(u64::from_le_bytes(three[24..32].try_into().unwrap()) as usize, base_addr);
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);
        for p in 0..3 {
            assert_eq!(query_page_state(base_addr + p * PAGE), MEM_COMMIT);
        }
        assert_eq!(query_page_state(base_addr + 3 * PAGE), MEM_RESERVE);

        unsafe { free_map(three.as_mut_ptr()) };
    }

    #[test]
    fn critical_headroom_with_completed_resting_block_preserves_matching_warm_block() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let _arena = TestArena::open(8, 16 * PAGE as u64);
        let committed0 = COMMITTED.load(Relaxed);

        let mut setup = map_of(&[2 * PAGE as u64, PAGE as u64]);
        assert!(unsafe { alloc_map(setup.as_mut_ptr()) });
        let warm_addr = u64::from_le_bytes(setup[24..32].try_into().unwrap()) as usize;
        let rest_addr = u64::from_le_bytes(setup[48..56].try_into().unwrap()) as usize;

        {
            let mut g = state();
            let st = g.as_mut().expect("open");
            let freed = st.unblock_with_cap(warm_addr, 2 * PAGE as u64, Kind::Cpu, "warm", 8 << 30);
            assert!(freed.is_some());
            let rest_page = st.page_of(rest_addr).expect("valid rest page");
            let b = st.blocks.remove(&rest_page).expect("live rest block");
            st.resting.push((rest_page, b.order as usize, b.committed));
            st.counted = st.counted.saturating_sub(PAGE as u64);
        }
        TEST_USED.store(0, Relaxed);

        TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
        let hits0 = FRAME[WARM_HITS].load(Relaxed);
        let commits0 = FRAME[COMMITS].load(Relaxed);
        let decommits0 = FRAME[DECOMMITS].load(Relaxed);
        let mut req = map_of(&[2 * PAGE as u64]);
        assert!(unsafe { alloc_map(req.as_mut_ptr()) });
        assert_eq!(u64::from_le_bytes(req[24..32].try_into().unwrap()) as usize, warm_addr);
        assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 1);
        assert_eq!(FRAME[COMMITS].load(Relaxed), commits0);
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
        assert_eq!(state().as_ref().expect("open").warm.bytes(), 0);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 2 * PAGE as u64);

        unsafe { free_map(req.as_mut_ptr()) };
    }

    #[test]
    fn warm_reuse_by_earlier_chunk_reclaims_for_buddy_coalescing_without_refusal() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _headroom = with_headroom(Some(8 << 30));
        let arena = TestArena::open(4, 16 * PAGE as u64);

        let mut p0 = map_of(&[PAGE as u64]);
        let mut p1 = map_of(&[PAGE as u64]);
        let mut p2 = map_of(&[PAGE as u64]);
        let mut p3 = map_of(&[PAGE as u64]);
        assert!(unsafe { alloc_map(p0.as_mut_ptr()) });
        assert!(unsafe { alloc_map(p1.as_mut_ptr()) });
        assert!(unsafe { alloc_map(p2.as_mut_ptr()) });
        assert!(unsafe { alloc_map(p3.as_mut_ptr()) });

        TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
        unsafe {
            free_map(p0.as_mut_ptr());
            free_map(p3.as_mut_ptr());
        }
        TEST_HEADROOM.store(8 << 30, Relaxed);
        unsafe { free_map(p2.as_mut_ptr()) };
        assert_eq!(state().as_ref().expect("open").warm.bytes(), PAGE as u64);

        let decommits0 = FRAME[DECOMMITS].load(Relaxed);
        let refused_room0 = FRAME[REFUSED_ROOM].load(Relaxed);
        let refused_maps0 = FRAME[REFUSED_MAPS].load(Relaxed);
        let refused_space0 = REFUSED_FOR_SPACE.load(Relaxed);

        let mut req = map_of(&[PAGE as u64, 2 * PAGE as u64]);
        assert!(unsafe { alloc_map(req.as_mut_ptr()) });
        assert_eq!(u64::from_le_bytes(req[24..32].try_into().unwrap()) as usize, arena.base);
        let pair_addr = u64::from_le_bytes(req[48..56].try_into().unwrap()) as usize;
        assert_eq!(pair_addr, arena.base + 2 * PAGE);
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
        assert_eq!(FRAME[REFUSED_ROOM].load(Relaxed), refused_room0);
        assert_eq!(FRAME[REFUSED_MAPS].load(Relaxed), refused_maps0);
        assert_eq!(REFUSED_FOR_SPACE.load(Relaxed), refused_space0);

        unsafe {
            free_map(req.as_mut_ptr());
            free_map(p1.as_mut_ptr());
        }
    }
}
