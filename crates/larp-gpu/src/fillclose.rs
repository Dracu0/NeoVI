//! Fills of table constant views done at the list's close, on the thread
//! that records it, instead of by the submitting thread at submission.
//! A fill the close does not take stays a step of the submission.
//!
//! A table's constant view reads its bytes from the list's scratch memory,
//! filled from title memory (`draw.rs` `table_constants`). A fill whose
//! source lies in the transient pool, the one reservation labelled GPU
//! execute-read (`crate::regions::in_execute_read`), is done when the
//! title closes the list (`HostList::close`, at the title's Close or at a
//! cut): the GPU never writes that memory, so no title copy, shader or
//! flight changes it and no step of a submission orders against it; its
//! pages are reused only once the GPU passed the submission that released
//! them; the title's upload functions write a range before they bind it;
//! and what the title hands its callers to write is written by the
//! recording context before it closes the list (the premise; the check
//! below counts it).

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Since the last report: fills done at a close and their bytes, their
/// microseconds summed over threads, the closes that did any; fills left
/// to the submission with the source outside the transient pool, and the
/// bytes of those left; fills held for a
/// close that the submission did (no close came); the check's fills
/// compared, different and their bytes that differ.
#[cfg(feature = "diagnostics")]
static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

#[cfg(feature = "diagnostics")]
mod at {
    pub(super) const DONE: usize = 0;
    pub(super) const DONE_BYTES: usize = 1;
    pub(super) const DONE_US: usize = 2;
    pub(super) const CLOSES: usize = 3;
    pub(super) const LEFT_ELSEWHERE: usize = 4;
    pub(super) const LEFT: usize = 5;
    pub(super) const LEFT_BYTES: usize = 6;
    pub(super) const UNCLOSED: usize = 7;
    pub(super) const COMPARED: usize = 8;
    pub(super) const DIFFERENT: usize = 9;
    pub(super) const DIFFERENT_BYTES: usize = 10;
}

#[cfg(feature = "diagnostics")]
fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// Copies each non-empty `(dst, src, len)` fill in place, pushing the index of
/// any fill whose read faulted into `failed`.
#[cfg(any(not(feature = "diagnostics"), test))]
fn copy_fills(fills: &[(usize, usize, usize)], failed: &mut Vec<usize>) {
    for (i, &(dst, src, len)) in fills.iter().enumerate() {
        if len > 0 && !crate::safecopy::copy_known(src as *const u8, dst as *mut u8, len) {
            failed.push(i);
        }
    }
}

/// A list's fills held for its close: (destination in its scratch memory,
/// source in title memory, bytes); with the check, the bytes each copied
/// and where they are kept.
#[derive(Default)]
pub(crate) struct AtClose {
    fills: Vec<(usize, usize, usize)>,
    #[cfg(feature = "diagnostics")]
    kept: Vec<u8>,
    /// (source, bytes, offset in `kept`).
    #[cfg(feature = "diagnostics")]
    copied: Vec<(usize, usize, usize)>,
}

impl AtClose {
    /// Whether a fill of `len` bytes from `src` (made by `from`) is held for
    /// the close, then held; else it stays a step of the submission.
    pub(crate) fn hold(&mut self, dst: usize, src: usize, len: usize, from: crate::host::StepFrom) -> bool {
        if from != crate::host::StepFrom::FillTable {
            return false;
        }
        if !crate::regions::in_execute_read(src, len) {
            #[cfg(feature = "diagnostics")]
            {
                add(at::LEFT_ELSEWHERE, 1);
                add(at::LEFT, 1);
                add(at::LEFT_BYTES, len as u64);
            }
            return false;
        }
        self.fills.push((dst, src, len));
        true
    }

    /// The held fills, done now on this thread: at the list's close, or
    /// (`closed` false) by the submission for a list that came to it
    /// without one.
    pub(crate) fn run(&mut self, closed: bool) {
        if self.fills.is_empty() {
            return;
        }
        let _zone = larp_tracy::zone!("list: fills of table constant views at the close");
        #[cfg(feature = "diagnostics")]
        {
            let started = std::time::Instant::now();
            for &(dst, src, len) in &self.fills {
                // Its source in place where views the runtime mapped show it
                // (`crate::safecopy::read`), as the step at submission reads it.
                let read = crate::safecopy::step();
                // With the check, the bytes are kept for [`Self::check`].
                let offset = self.kept.len();
                self.kept.resize(offset + len, 0);
                crate::host::copy_mapped(self.kept[offset..].as_mut_ptr(), src as *const u8, len, false);
                // SAFETY: `dst` is `len` bytes of the list's scratch memory,
                // which it holds until its reset; `kept` is ours.
                unsafe { std::ptr::copy_nonoverlapping(self.kept[offset..].as_ptr(), dst as *mut u8, len) };
                self.copied.push((src, len, offset));
                crate::safecopy::count_step(crate::host::StepFrom::FillTable, read.how(), len);
                drop(read);
                add(if closed { at::DONE_BYTES } else { at::LEFT_BYTES }, len as u64);
            }
            let n = self.fills.len() as u64;
            if closed {
                add(at::DONE, n);
                add(at::CLOSES, 1);
                add(at::DONE_US, started.elapsed().as_micros() as u64);
            } else {
                add(at::UNCLOSED, n);
                add(at::LEFT, n);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = closed;
            // Batch the global lock checks (OWNED, COMMITTED, SPANS, VIEWS) once
            // across the bounding source span instead of acquiring 5 global locks
            // per 256 B–4 KB fill across all recording threads.
            let mut failed: Vec<usize> = Vec::new();
            let batched = if let Some((min_src, span)) = source_bounds(&self.fills) {
                if crate::regions::touches_taken(min_src, span) {
                    false
                } else if crate::regions::in_committed_heap(min_src, span) {
                    copy_fills(&self.fills, &mut failed);
                    true
                } else if let Some(_held) = crate::watch::title_memory_reading_now(min_src, span) {
                    if crate::titleviews::shown(min_src, span) {
                        copy_fills(&self.fills, &mut failed);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                self.fills.iter().all(|&(_, _, len)| len == 0)
            };
            // `_held` (title_memory_reading_now) is dropped above before any
            // `copy_mapped` fallback, preserving watch.rs's non-reentrant rule.
            if !batched {
                for &(dst, src, len) in &self.fills {
                    crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            } else if !failed.is_empty() {
                for i in failed {
                    let (dst, src, len) = self.fills[i];
                    crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            }
        }
        self.fills.clear();
    }

    /// Diagnostics builds, at the list's submission: each fill's bytes, kept
    /// at the close, against its source now, which the fill at submission
    /// would copy.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn check(&mut self) {
        if self.copied.is_empty() {
            return;
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        let mut now: Vec<u8> = Vec::new();
        for &(src, len, offset) in &self.copied {
            now.clear();
            now.resize(len, 0);
            // Read as the fill at submission reads it.
            let read = crate::safecopy::step();
            crate::host::copy_mapped(now.as_mut_ptr(), src as *const u8, len, false);
            drop(read);
            add(at::COMPARED, 1);
            let then = &self.kept[offset..offset + len];
            if then != now.as_slice() {
                let differ = then.iter().zip(&now).filter(|(a, b)| a != b).count();
                let first = then.iter().zip(&now).position(|(a, b)| a != b).unwrap_or(0);
                add(at::DIFFERENT, 1);
                add(at::DIFFERENT_BYTES, differ as u64);
                if SAID.fetch_add(1, Relaxed) < 16 {
                    tracing::warn!(
                        "fills of table constant views: one filled at its list's close differs from its source at \
                         submission: {src:#x}+{len:#x}, {differ} bytes, the first at +{first:#x} ({}) (the first 16)",
                        crate::regions::describe(crate::regions::base_of(src))
                    );
                }
            }
        }
        self.kept.clear();
        self.copied.clear();
    }

    /// Whether no fill is held.
    pub(crate) fn is_empty(&self) -> bool {
        self.fills.is_empty()
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.fills.reuse();
        #[cfg(feature = "diagnostics")]
        {
            self.kept.reuse();
            self.copied.reuse();
        }
    }
}

/// Diagnostics: the report's line, per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    let f = |i: usize| c[i] / frames;
    if f(at::DONE) + f(at::LEFT) == 0.0 {
        return;
    }
    let check = format!(
        "; check: {:.0} compared with their source at submission, {:.1} different ({:.0} bytes)",
        f(at::COMPARED),
        f(at::DIFFERENT),
        f(at::DIFFERENT_BYTES)
    );
    tracing::debug!(
        "  fills of table constant views per frame: {:.0} done at their list's close ({:.2} MB, {:.2} ms summed over the \
         recording threads, at {:.0} closes); {:.0} left to the submission ({:.2} MB): {:.0} with the source \
         outside the transient pool, {:.0} held for a close that did not come{check}",
        f(at::DONE),
        f(at::DONE_BYTES) / 1e6,
        f(at::DONE_US) / 1e3,
        f(at::CLOSES),
        f(at::LEFT),
        f(at::LEFT_BYTES) / 1e6,
        f(at::LEFT_ELSEWHERE),
        f(at::UNCLOSED),
    );
}

/// The span of title memory the sources of `fills` (`(dst, src, len)`)
/// lie in: its start and length, from the first byte of the lowest to the
/// end of the highest, empty fills left out. None when every fill is
/// empty. The batched checks at the close look at it once for all the
/// fills: a span that touches what they refuse (gaps included) sends every
/// fill the per-fill way, as before.
#[cfg_attr(feature = "diagnostics", allow(dead_code))]
fn source_bounds(fills: &[(usize, usize, usize)]) -> Option<(usize, usize)> {
    let mut min_src = usize::MAX;
    let mut max_end = 0usize;
    for &(_, src, len) in fills {
        if len > 0 {
            min_src = min_src.min(src);
            max_end = max_end.max(src.saturating_add(len));
        }
    }
    (max_end > min_src).then(|| (min_src, max_end - min_src))
}

#[cfg(test)]
mod source_bounds_tests {
    use super::{AtClose, copy_fills, source_bounds};

    #[test]
    fn the_span_runs_from_the_lowest_source_to_the_highest_end() {
        assert_eq!(source_bounds(&[]), None);
        assert_eq!(source_bounds(&[(1, 0x5000, 0), (2, 0x9000, 0)]), None);
        assert_eq!(source_bounds(&[(1, 0x5000, 0x100)]), Some((0x5000, 0x100)));
        // Out of order, with a gap and an empty fill outside the others.
        assert_eq!(
            source_bounds(&[(1, 0x8000, 0x40), (2, 0x5000, 0x100), (3, 0x1000, 0), (4, 0x6000, 0x1000)]),
            Some((0x5000, 0x3040))
        );
        // A source at the top of memory does not wrap.
        assert_eq!(source_bounds(&[(1, usize::MAX - 4, 16)]), Some((usize::MAX - 4, 4)));
    }

    #[test]
    fn copy_fills_copies_valid_runs_and_records_only_faulting_indices() {
        let src_a = vec![0x11u8; 64];
        let src_b = vec![0x22u8; 32];
        let mut dst_a = vec![0u8; 64];
        let mut dst_b = vec![0u8; 32];
        let mut dst_bad = vec![0u8; 16];
        let fills = [
            (dst_a.as_mut_ptr() as usize, src_a.as_ptr() as usize, src_a.len()),
            (dst_bad.as_mut_ptr() as usize, 0usize, 16),
            (dst_b.as_mut_ptr() as usize, src_b.as_ptr() as usize, 0),
            (dst_b.as_mut_ptr() as usize, src_b.as_ptr() as usize, src_b.len()),
        ];
        let mut failed = Vec::new();
        copy_fills(&fills, &mut failed);
        assert_eq!(failed, vec![1]);
        assert_eq!(dst_a, src_a);
        assert_eq!(dst_b, src_b);
    }

    #[test]
    fn at_close_rejects_non_fill_table_and_clears_zero_length_runs() {
        let mut ac = AtClose::default();
        assert!(ac.is_empty());
        assert!(!ac.hold(0x1000, 0x2000, 64, crate::host::StepFrom::CopyRegion));
        assert!(ac.is_empty());

        let mut dst = [0xAAu8; 8];
        ac.fills.push((dst.as_mut_ptr() as usize, 0x2000, 0));
        assert!(!ac.is_empty());
        ac.run(true);
        assert!(ac.is_empty());
        assert_eq!(dst, [0xAAu8; 8]);
        ac.reuse();
        assert!(ac.is_empty());
    }
}
