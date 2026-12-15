//! Per-thread scratch vector reuse for `rt::record_jobs` (`LARP_RT_RECORD_SCRATCH`,
//! on by default; `0` disables).
//!
//! Lifetimes: every vector is cleared (in reverse declaration order, matching local
//! drop order) before being returned to TLS so no `ID3D12Resource`, `Arc<Live>`,
//! `Arc<Range>`, `AcceptedBuild`, or `BuildDesc` lives past the call. The TLS slot
//! is only borrowed during `take()` and `give()`, so re-entrant calls on the same
//! thread cleanly allocate fresh lists without panicking.

use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::{AcceptedBuild, BuildDesc, InstanceTable, Range};

/// Whether `LARP_RT_RECORD_SCRATCH` is enabled (on by default; `0`/`off`/`false`/`no` disables).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_RECORD_SCRATCH")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// An instance table of `record_jobs` (job index, table metadata + `Arc<Live>`).
pub(super) type Table = (usize, InstanceTable);
/// Per-build scratch location (`Ok(title_gpu)` or `Err(())` for rehydrate ring),
/// scratch byte size, and result byte size (`BuildBatch`).
pub(super) type BuildMem = (Result<u64, ()>, u64, u64);

/// `record_jobs`' reusable lists.
#[derive(Default)]
pub(super) struct Lists {
    pub(super) written: Vec<ID3D12Resource>,
    pub(super) kept_written: Vec<ID3D12Resource>,
    pub(super) tables: Vec<Table>,
    pub(super) barriers: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) descs: Vec<BuildDesc>,
    pub(super) build_resources: Vec<ID3D12Resource>,
    pub(super) post_resources: Vec<ID3D12Resource>,
    pub(super) build_memory: Vec<BuildMem>,
    pub(super) writes: Vec<(usize, Arc<Range>)>,
    pub(super) accepted: Vec<AcceptedBuild>,
}

thread_local! {
    static KEPT: RefCell<Lists> = RefCell::new(Lists::default());
}

/// Takes this thread's cached lists from its last call (or fresh ones if off / re-entrant).
pub(super) fn take() -> Lists {
    if !on() {
        return Lists::default();
    }
    KEPT.try_with(|k| k.try_borrow_mut().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default())
        .unwrap_or_default()
}

impl Lists {
    /// Clears all lists in reverse declaration order so no GPU resources or `Arc`s
    /// outlive the call, then returns their heap allocations to TLS.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn give(
        mut self,
        written: Vec<ID3D12Resource>,
        kept_written: Vec<ID3D12Resource>,
        tables: Vec<Table>,
        barriers: Vec<D3D12_RESOURCE_BARRIER>,
        descs: Vec<BuildDesc>,
        build_resources: Vec<ID3D12Resource>,
        post_resources: Vec<ID3D12Resource>,
        build_memory: Vec<BuildMem>,
        writes: Vec<(usize, Arc<Range>)>,
        accepted: Vec<AcceptedBuild>,
    ) {
        (self.written, self.kept_written, self.tables, self.barriers, self.descs) =
            (written, kept_written, tables, barriers, descs);
        (self.build_resources, self.post_resources, self.build_memory, self.writes, self.accepted) =
            (build_resources, post_resources, build_memory, writes, accepted);
        self.accepted.clear();
        self.writes.clear();
        self.build_memory.clear();
        self.post_resources.clear();
        self.build_resources.clear();
        self.descs.clear();
        self.barriers.clear();
        self.tables.clear();
        self.kept_written.clear();
        self.written.clear();
        if on() {
            let _ = KEPT.try_with(|k| {
                if let Ok(mut g) = k.try_borrow_mut() {
                    *g = self;
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_reuses_capacity_and_clears_elements() {
        let mut lists = take();
        let mut build_memory = std::mem::take(&mut lists.build_memory);
        build_memory.reserve(64);
        build_memory.push((Ok(0x1000), 256, 512));
        build_memory.push((Err(()), 512, 1024));
        let cap = build_memory.capacity();

        lists.give(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            build_memory,
            Vec::new(),
            Vec::new(),
        );

        let reused = take();
        assert!(reused.build_memory.is_empty());
        assert!(reused.build_memory.capacity() >= cap);
        reused.give(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
    }

    #[test]
    fn scratch_reentrant_take_does_not_panic() {
        let first = take();
        let second = take();
        assert!(first.written.is_empty());
        assert!(second.written.is_empty());
        second.give(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        first.give(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
    }
}
