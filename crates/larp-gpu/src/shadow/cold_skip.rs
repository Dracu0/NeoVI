//! Refreshes of host copies that pass over title memory nothing was written in
//! (`LARP_COLD_SKIP=0` disables, `LARP_COLD_SKIP=alt` alternates; on by default).
//!
//! A refresh walks every 64 KiB page of its range and compares the asking the
//! copy last took the page at with the asking that last found it written
//! (`crate::shadow::Shadow::copy_stale`). A large copy that many submissions
//! refresh is walked whole each time, mostly to find nothing.
//!
//! Each journal shard keeps, per 2 MiB chunk (`CHUNK_PAGES` 64 KiB pages,
//! aligned inside each 64 MiB shard), a monotonic mark of its last write note.
//! A copy keeps per chunk the mark seen when a walk of the whole chunk left
//! every page [`fresh`]. While that mark has not moved, no page of the chunk
//! can be stale, so the chunk is skipped in O(1).

use std::collections::BTreeMap;
use std::ops::Range;

/// Pages of a chunk: 2 MiB of 64 KiB pages.
pub(crate) const CHUNK_PAGES: usize = 32;

// watch batches 64 MiB journal stripes in ascending order into one Vec.
// Chunk numbers use at most usize::BITS - 21 bits. Tag a stripe's scalar
// floor separately so a real mark at its first chunk remains unambiguous.
const FLOOR_TAG: usize = 1 << (usize::BITS - 1);
const STRIPE_CHUNKS: usize = (64 << 20) / (65536 * CHUNK_PAGES);

fn prune_freed_pages(first: usize, last: usize) {
    // Partial frees share a journal page with live slots. The journal only
    // receives page bounds, so retain those words conservatively.
    if first < last {
        crate::list::prune_waited((first as u64) << 16, (last as u64) << 16);
    }
}

/// `LARP_COLD_SKIP`: 0 off, 1 on (default), 2 alternating (`alt`).
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let val = std::env::var("LARP_COLD_SKIP").ok();
        match val.as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "false" | "off" | "no") => 0,
            Some("alt") => 2,
            _ => 1,
        }
    })
}

/// Whether a page taken at asking `taken` (0: never) holds its last write,
/// found at asking `write` (0: none).
pub(crate) fn fresh(taken: u64, write: u64) -> bool {
    taken != 0 && write <= taken
}

/// A journal shard's written pages (`page -> asking`) together with per-2 MiB
/// chunk write marks when `LARP_COLD_SKIP` is active.
pub(crate) struct Written {
    pages: BTreeMap<usize, u64>,
    marks: BTreeMap<usize, u64>,
    notes: u64,
    /// Minimum mark for every chunk in this shard after a shard-wide
    /// eviction (`>= 4 GiB`), ensuring chunks not yet present in `marks`
    /// still advance past any copy's previously verified mark.
    floor: u64,
}

impl Written {
    /// Creates an empty journal shard.
    pub(crate) const fn new() -> Self {
        Written {
            pages: BTreeMap::new(),
            marks: BTreeMap::new(),
            notes: 0,
            floor: 0,
        }
    }

    /// Notes `page` found written at `asking`, returning any prior asking.
    pub(crate) fn insert(&mut self, page: usize, asking: u64) -> Option<u64> {
        self.note(page, asking, mode() != 0)
    }

    /// Clears tracked pages and chunk marks overlapping `[first, last)` in tests.
    #[cfg(test)]
    pub(crate) fn clear_range(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        let keys: Vec<usize> = self.pages.range(first..last).map(|(&p, _)| p).collect();
        for p in keys {
            self.pages.remove(&p);
        }
        let chunks = first / CHUNK_PAGES..last.div_ceil(CHUNK_PAGES);
        let mark_keys: Vec<usize> = self.marks.range(chunks).map(|(&c, _)| c).collect();
        for c in mark_keys {
            self.marks.remove(&c);
        }
    }

    /// Removes tracked pages in `[full_first, full_last)` and conservatively
    /// advances chunk marks overlapping `[touch_first, touch_last)` (never
    /// resetting them to `0`) so a remapped VA cannot spuriously skip a dirty
    /// upload.
    pub(crate) fn evict_range(
        &mut self,
        full_first: usize,
        full_last: usize,
        touch_first: usize,
        touch_last: usize,
    ) {
        prune_freed_pages(full_first, full_last);
        self.evict_marked(full_first, full_last, touch_first, touch_last, mode() != 0);
    }

    fn evict_marked(
        &mut self,
        full_first: usize,
        full_last: usize,
        touch_first: usize,
        touch_last: usize,
        mark: bool,
    ) {
        if full_first < full_last {
            let keys: Vec<usize> = self
                .pages
                .range(full_first..full_last)
                .map(|(&p, _)| p)
                .collect();
            for p in keys {
                self.pages.remove(&p);
            }
        }
        if touch_first < touch_last && mark {
            let first_chunk = touch_first / CHUNK_PAGES;
            let last_chunk = (touch_last - 1) / CHUNK_PAGES;
            for chunk in first_chunk..=last_chunk {
                self.notes += 1;
                self.marks.insert(chunk, self.notes);
            }
        }
    }

    /// Shard-wide variant of [`Self::evict_range`] for ranges spanning at
    /// least all journal stripes (`>= 4 GiB`).
    pub(crate) fn evict_range_wide(&mut self, full_first: usize, full_last: usize) {
        prune_freed_pages(full_first, full_last);
        self.evict_wide_marked(full_first, full_last, mode() != 0);
    }

    fn evict_wide_marked(&mut self, full_first: usize, full_last: usize, mark: bool) {
        if full_first < full_last {
            self.pages.retain(|&p, _| !(full_first <= p && p < full_last));
        }
        if mark {
            self.marks.clear();
            self.notes += 1;
            self.floor = self.notes;
        }
    }

    fn note(&mut self, page: usize, asking: u64, mark: bool) -> Option<u64> {
        if mark {
            self.notes += 1;
            self.marks.insert(page / CHUNK_PAGES, self.notes);
        }
        self.pages.insert(page, asking)
    }

    /// Appends `[first, last)` written `(page, asking)` entries into `out` and,
    /// when `marks` is `Some`, appends sparse covering `(chunk, mark)` pairs
    /// clamped by `self.floor`, returning `self.floor` separately so callers
    /// never need to materialize dense entries after `evict_range_wide`.
    pub(crate) fn extend_noted_with_floor(
        &self,
        first: usize,
        last: usize,
        marks: Option<&mut Vec<(usize, u64)>>,
        out: &mut Vec<(usize, u64)>,
    ) -> u64 {
        if let Some(marks) = marks {
            let first_chunk = first / CHUNK_PAGES;
            let last_chunk = last.div_ceil(CHUNK_PAGES);
            let floor = self.floor;
            marks.extend(
                self.marks
                    .range(first_chunk..last_chunk)
                    .map(|(&c, &m)| (c, m.max(floor))),
            );
        }
        out.extend(self.pages.range(first..last).map(|(&p, &w)| (p, w)));
        self.floor
    }

    /// Preserve the journal's shared vector interface across multiple stripes.
    pub(crate) fn extend_noted(
        &self,
        first: usize,
        last: usize,
        mut marks: Option<&mut Vec<(usize, u64)>>,
        out: &mut Vec<(usize, u64)>,
    ) {
        if self.floor != 0 && first < last && let Some(entries) = marks.as_mut() {
            entries.push((FLOOR_TAG | (first / CHUNK_PAGES), self.floor));
        }
        self.extend_noted_with_floor(first, last, marks, out);
    }
}

impl std::ops::Deref for Written {
    type Target = BTreeMap<usize, u64>;

    fn deref(&self) -> &Self::Target {
        &self.pages
    }
}

/// Pages `[first, last]` split at 2 MiB chunk boundaries.
pub(crate) fn spans(first: usize, last: usize) -> impl Iterator<Item = Range<usize>> {
    (first / CHUNK_PAGES..=last / CHUNK_PAGES).map(move |chunk| {
        (chunk * CHUNK_PAGES).max(first)..((chunk + 1) * CHUNK_PAGES).min(last + 1)
    })
}

/// Per-chunk verification cursor for a single `copy_stale` pass.
pub(crate) struct Chunks<'a> {
    pages: Range<usize>,
    verified: &'a mut Vec<u64>,
    marks: &'a [(usize, u64)],
    floor: u64,
}

impl<'a> Chunks<'a> {
    /// Initializes a chunk cursor over `pages` using `verified` and journal `marks`.
    pub(crate) fn new(
        verified: &'a mut Vec<u64>,
        pages: Range<usize>,
        marks: &'a [(usize, u64)],
    ) -> Self {
        Self::with_floor(verified, pages, marks, 0)
    }

    /// Initializes a chunk cursor with a separate shard-wide `floor` scalar so
    /// sparse `marks` remain monotonic after `evict_range_wide`.
    pub(crate) fn with_floor(
        verified: &'a mut Vec<u64>,
        pages: Range<usize>,
        marks: &'a [(usize, u64)],
        floor: u64,
    ) -> Self {
        let count = pages
            .end
            .div_ceil(CHUNK_PAGES)
            .saturating_sub(pages.start / CHUNK_PAGES);
        verified.resize(count, 0);
        Chunks {
            pages,
            verified,
            marks,
            floor,
        }
    }

    fn of(&self, page: usize) -> (usize, u64) {
        let chunk = page / CHUNK_PAGES;
        let mark = self
            .marks
            .binary_search_by_key(&(chunk, true), |&(key, _)| (key & !FLOOR_TAG, key & FLOOR_TAG == 0))
            .map_or_else(
                |i| {
                    let stripe = chunk / STRIPE_CHUNKS;
                    let first = self.marks[..i].partition_point(|&(key, _)| (key & !FLOOR_TAG) / STRIPE_CHUNKS < stripe);
                    self.marks[..i].get(first)
                        .filter(|&&(key, _)| key & FLOOR_TAG != 0)
                        .map_or(self.floor, |&(_, floor)| floor)
                },
                |i| self.marks[i].1.max(self.floor),
            );
        (chunk.saturating_sub(self.pages.start / CHUNK_PAGES), mark)
    }

    /// True if every page of `span` was verified fresh and its chunk mark has
    /// not advanced since.
    pub(crate) fn unchanged(&self, span: &Range<usize>) -> bool {
        let (at, mark) = self.of(span.start);
        self.verified.get(at).is_some_and(|&v| v != 0 && mark < v)
    }

    /// Records completion of `span`: stores `mark + 1` if all pages in the
    /// copy's slice of this chunk were walked and left fresh.
    pub(crate) fn walked(&mut self, span: &Range<usize>, all_fresh: bool) {
        let chunk = span.start / CHUNK_PAGES;
        let whole = span.start <= (chunk * CHUNK_PAGES).max(self.pages.start)
            && span.end >= ((chunk + 1) * CHUNK_PAGES).min(self.pages.end);
        if all_fresh && whole {
            let (at, mark) = self.of(span.start);
            if let Some(slot) = self.verified.get_mut(at) {
                *slot = mark + 1;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;

    struct Rig {
        pages: Range<usize>,
        copied: Vec<u64>,
        verified: Vec<u64>,
        written: Written,
        asked: u64,
    }

    type Walk = (Vec<Range<usize>>, usize);

    impl Rig {
        fn new(base: usize, pages: usize) -> Self {
            Rig {
                pages: base..base + pages,
                copied: vec![0; pages],
                verified: Vec::new(),
                written: Written::new(),
                asked: 0,
            }
        }

        fn ask(&mut self) -> u64 {
            self.asked += 1;
            self.asked
        }

        fn write(&mut self, page: usize) {
            let asking = self.ask();
            self.written.note(page, asking, true);
        }

        fn refresh(&mut self, first: usize, last: usize, skip: bool) -> Walk {
            let now = self.ask();
            self.refresh_at(now, first, last, skip, |_| true)
        }

        fn refresh_at(
            &mut self,
            now: u64,
            first: usize,
            last: usize,
            skip: bool,
            whole: impl Fn(usize) -> bool,
        ) -> Walk {
            let mut marks = Vec::new();
            let mut noted = Vec::new();
            self.written
                .extend_noted(first, last + 1, skip.then_some(&mut marks), &mut noted);
            let written: BTreeMap<_, _> = noted.into_iter().collect();
            let mut chunks =
                skip.then(|| Chunks::new(&mut self.verified, self.pages.clone(), &marks));
            let (mut runs, mut run, mut passed) = (Vec::new(), None, 0);
            for span in spans(first, last) {
                if chunks.as_ref().is_some_and(|c| c.unchanged(&span)) {
                    runs.extend(run.take().map(|a| a..span.start));
                    passed += span.len();
                    continue;
                }
                let mut all_fresh = true;
                for page in span.clone() {
                    let write = written.get(&page).copied().unwrap_or(0);
                    let at = &mut self.copied[page - self.pages.start];
                    if !fresh(*at, write) {
                        if whole(page) {
                            *at = now;
                        }
                        all_fresh &= fresh(*at, write);
                        run.get_or_insert(page);
                    } else {
                        runs.extend(run.take().map(|a| a..page));
                    }
                }
                if let Some(chunks) = chunks.as_mut() {
                    chunks.walked(&span, all_fresh);
                }
            }
            runs.extend(run.map(|a| a..last + 1));
            (runs, passed)
        }
    }

    #[test]
    fn spans_are_cut_where_chunks_begin() {
        assert_eq!(spans(5, 5).collect::<Vec<_>>(), [5..6]);
        assert_eq!(
            spans(31, 64).collect::<Vec<_>>(),
            [31..32, 32..64, 64..65]
        );
    }

    #[test]
    fn the_first_walk_takes_all_and_the_next_passes_over_all() {
        let mut r = Rig::new(40, 100);
        assert_eq!(r.refresh(40, 139, true), (vec![40..140], 0));
        assert_eq!(r.refresh(40, 139, true), (vec![], 100));
    }

    #[test]
    fn a_write_has_its_chunk_walked_and_no_other() {
        let mut r = Rig::new(0, 128);
        r.refresh(0, 127, true);
        r.write(70);
        assert_eq!(r.refresh(0, 127, true), (vec![70..71], 96));
        assert_eq!(r.refresh(0, 127, true), (vec![], 128));
    }

    #[test]
    fn a_chunk_walked_in_part_is_not_remembered() {
        let mut r = Rig::new(0, 64);
        r.refresh(0, 39, true);
        assert_eq!(r.refresh(0, 63, true), (vec![40..64], 32));
    }

    #[test]
    fn a_page_taken_in_part_keeps_its_chunk_walked() {
        let mut r = Rig::new(0, 32);
        let now = r.ask();
        r.refresh_at(now, 0, 31, true, |p| p != 5);
        assert_eq!(r.refresh(0, 31, true), (vec![5..6], 0));
    }

    #[test]
    fn a_write_numbered_after_the_standing_asking_keeps_its_chunk_walked() {
        let mut r = Rig::new(0, 32);
        r.refresh(0, 31, true);
        let standing = r.ask();
        r.write(3);
        for _ in 0..2 {
            assert_eq!(
                r.refresh_at(standing, 0, 31, true, |_| true),
                (vec![3..4], 0)
            );
        }
        assert_eq!(r.refresh(0, 31, true), (vec![3..4], 0));
        assert_eq!(r.refresh(0, 31, true), (vec![], 32));
    }

    #[test]
    fn a_passed_over_chunk_ends_a_run_where_it_starts() {
        let mut r = Rig::new(0, 96);
        r.refresh(32, 63, true);
        assert_eq!(r.refresh(0, 95, true), (vec![0..32, 64..96], 32));
    }

    #[test]
    fn the_same_runs_with_and_without_the_skip() {
        let (mut on, mut off) = (Rig::new(17, 300), Rig::new(17, 300));
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let (mut standing, mut passed) = (None, 0);
        for _ in 0..20_000 {
            match next(8) {
                0 | 1 => {
                    let p = 17 + next(300);
                    on.write(p);
                    off.write(p);
                }
                2 => {
                    let asking = on.ask();
                    assert_eq!(asking, off.ask());
                    standing = Some(asking);
                }
                3 => standing = None,
                _ => {
                    let a = 17 + next(300);
                    let b = (a + next(200)).min(316);
                    let new = on.ask();
                    assert_eq!(new, off.ask());
                    let now = standing.unwrap_or(new);
                    let (head, tail) = (next(2) == 0, next(2) == 0);
                    let whole = move |p| !(p == a && head || p == b && tail);
                    let (runs_on, skipped) = on.refresh_at(now, a, b, true, whole);
                    let (runs_off, none) = off.refresh_at(now, a, b, false, whole);
                    assert_eq!(runs_on, runs_off);
                    assert_eq!(on.copied, off.copied);
                    assert_eq!(none, 0);
                    passed += skipped;
                }
            }
        }
        assert!(passed > 0);
    }

    #[test]
    fn every_note_moves_its_chunks_mark_and_none_while_off() {
        let mut w = Written::new();
        w.note(3, 9, false);
        let mut marks = Vec::new();
        let mut noted = Vec::new();
        w.extend_noted(0, 64, Some(&mut marks), &mut noted);
        assert_eq!(noted, [(3, 9)]);
        assert!(marks.is_empty());
        w.note(3, 9, true);
        w.note(33, 9, true);
        noted.clear();
        w.extend_noted(0, 64, Some(&mut marks), &mut noted);
        assert_eq!(marks, [(0, 1), (1, 2)]);
        w.note(3, 9, true);
        marks.clear();
        noted.clear();
        w.extend_noted(0, 32, Some(&mut marks), &mut noted);
        assert_eq!(marks, [(0, 3)]);
        assert_eq!(w.get(&33), Some(&9), "read as the map it holds");
    }

    #[test]
    fn evict_removes_full_pages_and_conservatively_advances_marks() {
        let mut r = Rig::new(0, 64);
        r.refresh(0, 63, true);
        r.write(3);
        r.refresh(0, 63, true);
        assert_eq!(r.refresh(0, 63, true), (vec![], 64));

        // Evict full page 3 and partially touch page 33 (chunk 1 had mark 0).
        r.written.evict_marked(3, 4, 3, 4, true);
        r.written.evict_marked(34, 34, 33, 34, true);
        assert_eq!(r.written.get(&3), None);
        let mut marks = Vec::new();
        let mut noted = Vec::new();
        r.written.extend_noted(0, 64, Some(&mut marks), &mut noted);
        assert!(noted.is_empty());
        assert_eq!(marks.len(), 2);
        assert!(marks[0].1 > 1, "chunk 0 mark must advance past prior mark 1");
        assert!(marks[1].1 > 0, "chunk 1 mark must become non-zero");

        let c = Chunks::new(&mut r.verified, 0..64, &marks);
        assert!(!c.unchanged(&(0..32)));
        assert!(!c.unchanged(&(32..64)));

        // Re-verify, then exercise shard-wide eviction floor.
        r.refresh(0, 63, true);
        assert_eq!(r.refresh(0, 63, true), (vec![], 64));
        r.written.evict_wide_marked(0, 64, true);
        marks.clear();
        noted.clear();
        r.written.extend_noted(0, 64, Some(&mut marks), &mut noted);
        assert_eq!(marks, [(FLOOR_TAG, r.written.floor)]);
        let c_wide = Chunks::new(&mut r.verified, 0..64, &marks);
        assert!(!c_wide.unchanged(&(0..32)));
        assert!(!c_wide.unchanged(&(32..64)));
    }

    #[test]
    fn journal_floors_are_sparse_and_do_not_leak_between_stripes() {
        let pages = STRIPE_CHUNKS * CHUNK_PAGES;
        let mut a = Written::new();
        a.evict_wide_marked(0, pages, true);
        a.note(0, 1, true);
        let mut marks = Vec::new();
        let mut noted = Vec::new();
        a.extend_noted(0, pages, Some(&mut marks), &mut noted);
        Written::new().extend_noted(pages, pages * 2, Some(&mut marks), &mut noted);
        assert_eq!(marks.len(), 2);
        let mut verified = Vec::new();
        let cursor = Chunks::new(&mut verified, 0..pages * 2, &marks);
        assert_eq!(cursor.of(0).1, 2);
        assert_eq!(cursor.of(CHUNK_PAGES).1, 1);
        assert_eq!(cursor.of(pages).1, 0);
    }

    #[test]
    fn extend_noted_with_floor_stays_sparse_and_monotonic_after_wide_evict() {
        let mut r = Rig::new(0, 128);
        r.refresh(0, 127, true);
        assert_eq!(r.refresh(0, 127, true), (vec![], 128));

        r.written.evict_wide_marked(0, 128, true);
        // Touch only chunk 2 after wide eviction; chunks 0, 1, 3 must not be materialized.
        r.written.note(2 * CHUNK_PAGES + 1, 5, true);

        let mut marks = Vec::new();
        let mut noted = Vec::new();
        let floor = r.written.extend_noted_with_floor(0, 128, Some(&mut marks), &mut noted);
        assert!(floor > 0, "wide eviction must advance scalar floor");
        assert_eq!(marks.len(), 1, "only touched chunk should be emitted sparsely");
        assert_eq!(marks[0].0, 2);
        assert!(marks[0].1 >= floor, "entry mark must stay >= floor");

        let c = Chunks::with_floor(&mut r.verified, 0..128, &marks, floor);
        for chunk in 0..4 {
            let span = (chunk * CHUNK_PAGES)..((chunk + 1) * CHUNK_PAGES);
            assert!(!c.unchanged(&span), "chunk {chunk} must invalidate against floor/mark");
        }
    }
}
