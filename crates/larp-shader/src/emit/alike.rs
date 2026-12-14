//! What every lane of a console wave holds alike, and where the whole wave stands together.
//!
//! A console wave64 compute program run as two host waves of 32 is exact only if the two
//! halves agree on everything the console has once per wave: its scalar registers, and the way
//! it goes at every branch it takes as one. The halves can only give each other values where
//! both stand (a group barrier must be reached by every thread), so the lowering has to know
//!
//! - which blocks every lane of the console wave runs together ([`Alike::all`]): no branch at
//!   which lanes may part lies between the entry and the block;
//! - which values are the same in every lane of the console wave ([`Alike::holds`]): a scalar
//!   made of such values, a VGPR written lane by lane from them, a load at such an address, a
//!   join of them where the lanes arrive together, a value the halves exchange. The compiler
//!   keeps wave-uniform data in VGPRs and fetches it with `v_readfirstlane`; of such a value
//!   each lane's own copy is the first lane's, and nothing needs exchanging.
//!
//! The two depend on each other (a branch on values alike in every lane is taken by the whole
//! wave; a join is alike only where the lanes arrive together), so they are found together as
//! the greatest fixed point: everything is taken to be alike and the wave to stay together,
//! and whatever a rule does not carry is struck until nothing changes. That is sound because
//! each rule only relies on what happened earlier in the wave's run: the first instruction to
//! make two lanes differ, or the first branch at which lanes part, would have to be one whose
//! rule holds, with everything before it alike.
//!
//! Scalars count too. Structurisation gives every lane its own copy of the scalar registers,
//! and trusts a branch on SCC to go one way for the whole wave. That is not so for a scalar
//! joined behind a branch lanes take differently, or carried out of a loop lanes leave at
//! different rounds, or taken from one host wave only (a wave OR that steers a loop over own
//! bits): a branch on such a scalar counts as one at which lanes may part, so no barrier is
//! put behind it.
//!
//! Also used to remove redundant first-lane reads when a compute wave runs natively.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;

use super::bitcode::{FxHashMap, FxHasher};
use super::wave::{self, Shape};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

type FxHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

/// A natural loop: its blocks, and its blocks that end in a branch with a way out.
struct Loop {
    blocks: Vec<bool>,
    exits: Vec<usize>,
}

pub(super) struct Alike {
    /// Values (scalars, SCC, VGPR dwords) alike in every lane of the console wave where they
    /// are written, indexed by `Value.0`.
    same: Vec<bool>,
    /// Block writing each value, indexed by `Value.0` (`usize::MAX`: a program input or absent).
    def: Vec<usize>,
    loops: Vec<Loop>,
    /// Per block: the loops it lies in.
    inside: Vec<Vec<usize>>,
    /// Per loop: every branch out of it is taken by the whole wave.
    left_together: Vec<bool>,
    /// Per block closed by a branch: the whole wave goes one way.
    pub together: Vec<bool>,
    /// Per branch block: the blocks only reached one way from it (its region).
    regions: Vec<(usize, Vec<bool>)>,
    /// Per block: every lane of the console wave that has not ended runs it together.
    pub all: Vec<bool>,
    /// The `v_readfirstlane` results that are the lane's own value (`find`'s `own_reads`).
    own: Vec<Value>,
    /// Whole-wave sections cached from [`find`] when available.
    sections: FxHashMap<usize, HashMap<usize, wave::Section>>,
    sections_built: bool,
}

impl Alike {
    /// Whether `v` is the same in every lane of the console wave that reads it in block `at`.
    #[inline]
    pub(super) fn holds(&self, v: Value, at: usize) -> bool {
        self.same.get(v.0 as usize).copied().unwrap_or(false) && self.one_round(v, at)
    }

    /// Whether the lanes in block `at` all hold `v` from the same round of every loop around
    /// its writer: `at` is in the loop, or the wave leaves the loop together.
    #[inline]
    fn one_round(&self, v: Value, at: usize) -> bool {
        match self.def.get(v.0 as usize).copied().unwrap_or(usize::MAX) {
            usize::MAX => true,
            d => self.inside[d].iter().all(|&l| self.loops[l].blocks[at] || self.left_together[l]),
        }
    }

    /// The branches on lane masks (by block) to take by the whole wave next: those at which
    /// lanes may part whose regions hold a block of `needs`, and those whose regions hold a
    /// place where a scalar that such a region's branch goes by is made ([`Alike::makers`]).
    ///
    /// A branch on a scalar the lanes do not hold alike is not one the halves can vote on. It
    /// may only be so because the wave does not stand together where the scalar is made (a
    /// first-lane read behind a branch on a lane mask, a wave OR that steers the loop the
    /// branch closes): the branches on lane masks around those places are taken by the wave
    /// first, and the branch is looked at again.
    pub(super) fn branches_around(
        &self,
        p: &Program,
        st: &Structured,
        needs: &[usize],
    ) -> Option<Vec<usize>> {
        let wave_any = |d: usize| st.wave_any.get(d).copied().flatten().is_some();
        let mut out = Vec::new();
        let mut made = vec![false; p.blocks.len()];
        let mut seen = FxHashSet::default();
        let mut sections: FxHashMap<usize, HashMap<usize, wave::Section>> = FxHashMap::default();
        for (d, region) in &self.regions {
            if self.together[*d]
                || !needs
                    .iter()
                    .any(|&b| region.get(b).copied().unwrap_or(false))
            {
                continue;
            }
            if wave_any(*d) {
                out.push(*d);
            } else if let LaneExit::Branch { when, .. } = st.exits[*d] {
                for atom in st.bools.support(when) {
                    if let Atom::Uniform(v) | Atom::Lane(v) = atom
                        && !self.holds(v, *d)
                    {
                        self.makers(p, st, v, &mut made, &mut seen, &mut sections);
                    }
                }
            }
        }
        for (d, region) in &self.regions {
            if !self.together[*d]
                && wave_any(*d)
                && !out.contains(d)
                && region.iter().zip(&made).any(|(&inside, &m)| inside && m)
            {
                out.push(*d);
            }
        }
        Some(out)
    }

    /// Marks in `made` the blocks not every lane runs where the wave would have to stand
    /// together for `v` to be alike, by the rules [`find`] judges values with: a value a
    /// whole-wave section leaves by its shape (a reduction over the wave: the section's
    /// block), any other by [`rule`]: a first-lane or lane read (the halves give it where both
    /// stand), a mask operation whose SCC or number is read as data, the writer of a lane mask
    /// a ballot reads, and the blocks a join is reached from. Through the values not alike that
    /// `v` is made of: operands, not EXEC (it only masks); for a lane mask as an operand, the
    /// lane bits it stands for. What `rule` takes as alike nowhere ([`alike_nowhere`], and a
    /// lane's own first-lane read: a waterfall loop's) marks nothing and is not followed.
    fn makers(
        &self,
        p: &Program,
        st: &Structured,
        v: Value,
        made: &mut [bool],
        seen: &mut FxHashSet<Value>,
        sections: &mut FxHashMap<usize, HashMap<usize, wave::Section>>,
    ) {
        let is_mask = |x: Value| st.masks.contains_key(&x) || st.highs.contains_key(&x);
        let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
        let mut mark = |b: usize| {
            if !self.all[b] {
                made[b] = true;
            }
        };
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            // (a value once: SSA values have one writer, and a loop's joins lead back to
            // values already followed)
            if !seen.insert(v) {
                continue;
            }
            let Some(&d) = self.def.get(v.0 as usize).filter(|&&d| d != usize::MAX) else {
                continue;
            };
            let block = &p.blocks[d];
            if let Some(phi) = block.phis.iter().find(|ph| ph.value == v) {
                for (&q, &arg) in block.preds.iter().zip(&phi.args) {
                    mark(q);
                    if !self.holds(arg, q) {
                        work.push(arg);
                    }
                }
                continue;
            }
            let Some(i) = block
                .insts
                .iter()
                .position(|i| i.writes.iter().any(|w| w.1 == v))
            else {
                continue;
            };
            let inst = &block.insts[i];
            // inside a whole-wave section: by what the simulation found the value to be, as
            // `find` judges it (before any rule)
            let in_block = if self.sections_built {
                self.sections.get(&d)
            } else {
                Some(&*sections.entry(d).or_insert_with(|| wave::sections(p, d)))
            };
            if let Some(in_block) = in_block
                && let Some((_, sec)) = in_block.iter().find(|(s, sec)| i > **s && i < sec.end)
            {
                match sec.shapes.get(&v) {
                    Some(&Shape::Value(x)) => {
                        if !self.holds(x, d) {
                            work.push(x);
                        }
                    }
                    // a reduction over the wave: the halves exchange it where both stand
                    Some(Shape::Active(..) | Shape::ActiveF64(..)) => mark(d),
                    // a constant is alike, any other shape alike nowhere
                    _ => {}
                }
                continue;
            }
            if alike_nowhere(inst) {
                continue;
            }
            match (&inst.fields, inst.name()) {
                (Fields::Valu(_), "v_readfirstlane_b32") => {
                    if !self.own.contains(&v) {
                        mark(d);
                    }
                    continue;
                }
                (Fields::Valu(_), "v_readlane_b32") => {
                    mark(d);
                    continue;
                }
                (Fields::Sop { .. }, _)
                    if inst
                        .writes
                        .iter()
                        .any(|&(r, w)| matches!(r, Reg::S(_)) && (is_mask(w) || exec(r))) =>
                {
                    mark(d);
                    continue;
                }
                (Fields::Sop { .. }, _) if super::lower::reads_mask_as_data(st, inst) => {
                    for &(r, x) in &inst.reads {
                        if exec(r) || is_mask(x) {
                            let lo = st.highs.get(&x).copied().unwrap_or(x);
                            if let Some(&w) = self.def.get(lo.0 as usize).filter(|&&w| w != usize::MAX) {
                                mark(w);
                            }
                        } else if !self.holds(x, d) {
                            work.push(x);
                        }
                    }
                }
                _ => {
                    for &(r, x) in inst.reads.iter().filter(|r| !exec(r.0)) {
                        let lo = st.highs.get(&x).copied().unwrap_or(x);
                        match st.masks.get(&lo) {
                            Some(&m) if matches!(r, Reg::S(_)) && is_mask(x) => {
                                for a in st.bools.support(m) {
                                    if let Atom::Uniform(u) | Atom::Lane(u) = a
                                        && !self.holds(u, d)
                                    {
                                        work.push(u);
                                    }
                                }
                            }
                            _ => {
                                if !self.holds(x, d) {
                                    work.push(x);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

struct Cache<'a> {
    p: &'a Program,
    st: &'a Structured,
    /// Per `Bool`: `Some(vals)` when its support has only `Atom::Uniform`/`Atom::Lane`, else `None`.
    support: FxHashMap<Bool, Option<Vec<Value>>>,
    /// Per `(block, inst)`: index into `operand_pool` (`u32::MAX` when uncomputed).
    operand_slot: Vec<Vec<u32>>,
    /// Pre-filtered operand reads (`vals`, `mask_bools`), or `None` if an operand mask has no
    /// entry in `st.masks` (statically false).
    operand_pool: Vec<Option<(Vec<Value>, Vec<Bool>)>>,
}

fn bool_alike_cached(
    st: &Structured,
    support: &mut FxHashMap<Bool, Option<Vec<Value>>>,
    a: &Alike,
    b: Bool,
    at: usize,
) -> bool {
    let vals = support.entry(b).or_insert_with(|| {
        let atoms = st.bools.support(b);
        let mut out = Vec::with_capacity(atoms.len());
        for atom in atoms {
            match atom {
                Atom::Uniform(v) | Atom::Lane(v) => out.push(v),
                _ => return None,
            }
        }
        Some(out)
    });
    vals.as_deref()
        .is_some_and(|vs| vs.iter().all(|&v| a.holds(v, at)))
}

impl<'a> Cache<'a> {
    fn new(p: &'a Program, st: &'a Structured) -> Self {
        Cache {
            p,
            st,
            support: FxHashMap::default(),
            operand_slot: vec![Vec::new(); p.blocks.len()],
            operand_pool: Vec::new(),
        }
    }

    fn bool_alike(&mut self, a: &Alike, b: Bool, at: usize) -> bool {
        bool_alike_cached(self.st, &mut self.support, a, b, at)
    }

    fn operands_alike(&mut self, a: &Alike, b: usize, i: usize, inst: &Inst) -> bool {
        const UNSEEN: u32 = u32::MAX;
        let row = &mut self.operand_slot[b];
        if row.is_empty() {
            row.resize(self.p.blocks[b].insts.len(), UNSEEN);
        }
        let idx = if row[i] != UNSEEN {
            row[i] as usize
        } else {
            let p = self.p;
            let st = self.st;
            let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
            let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
            let regs = crate::ir::operand_reads(p, inst);
            let mut vals = Vec::new();
            let mut bools = Vec::new();
            let mut ok = true;
            for &(reg, x) in &inst.reads {
                if !regs.contains(&reg) || exec(reg) {
                    continue;
                }
                match reg {
                    Reg::S(_) if is_mask(x) => {
                        let lo = st.highs.get(&x).copied().unwrap_or(x);
                        match st.masks.get(&lo) {
                            Some(&m) => bools.push(m),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    _ => vals.push(x),
                }
            }
            let slot = self.operand_pool.len();
            self.operand_pool.push(ok.then_some((vals, bools)));
            row[i] = slot as u32;
            slot
        };
        let Some((vals, bools)) = self.operand_pool[idx].as_ref() else {
            return false;
        };
        if !vals.iter().all(|&x| a.holds(x, b)) {
            return false;
        }
        bools
            .iter()
            .all(|&m| bool_alike_cached(self.st, &mut self.support, a, m, b))
    }
}

/// The analysis of `p` as `st` structures it. `own_reads`: `v_readfirstlane` results that are
/// the lane's own value by another rule (a waterfall loop's descriptor dwords), which differ
/// from lane to lane. `None` with an indirect exit.
pub(super) fn find(p: &Program, st: &Structured, own_reads: &[Value]) -> Option<Alike> {
    if st.exits.iter().any(|e| matches!(e, LaneExit::Indirect)) {
        return None;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut sections: FxHashMap<usize, HashMap<usize, wave::Section>> = FxHashMap::default();
    for b in 0..p.blocks.len() {
        let found = wave::sections(p, b);
        if !found.is_empty() {
            sections.insert(b, found);
        }
    }
    let mut a = find_with(p, st, own_reads, &order, &sections)?;
    a.sections = sections;
    a.sections_built = true;
    Some(a)
}

/// [`find`] reusing precomputed reverse postorder and whole-wave sections.
pub(super) fn find_with(
    p: &Program,
    st: &Structured,
    own_reads: &[Value],
    order: &[usize],
    sections: &FxHashMap<usize, HashMap<usize, wave::Section>>,
) -> Option<Alike> {
    let n = p.blocks.len();
    let regions = super::lower::branch_regions(st, true)?;
    let mut index = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        index[b] = k;
    }
    let idom = crate::ir::idoms(&p.blocks, order, &index);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            break true;
        }
        let d = idom.get(b).copied().unwrap_or(usize::MAX);
        if d == b || d == usize::MAX {
            break false;
        }
        b = d;
    };
    let reached = |b: usize| index[b] != usize::MAX;
    // ---- loops ----
    let mut loops: Vec<Loop> = Vec::new();
    let mut loop_members: Vec<Vec<usize>> = Vec::new();
    let mut loop_of_header: Vec<Option<usize>> = vec![None; n];
    let mut work: Vec<usize> = Vec::new();
    for &h in order {
        work.clear();
        work.extend(
            p.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&q| reached(q) && dominates(h, q)),
        );
        if work.is_empty() {
            continue;
        }
        let mut blocks = vec![false; n];
        blocks[h] = true;
        let mut members = vec![h];
        while let Some(b) = work.pop() {
            if !blocks[b] {
                blocks[b] = true;
                members.push(b);
                work.extend(p.blocks[b].preds.iter().copied().filter(|&q| reached(q)));
            }
        }
        let exits = members
            .iter()
            .copied()
            .filter(|&b| match st.exits[b] {
                LaneExit::Branch { taken, not_taken, .. } => !blocks[taken] || !blocks[not_taken],
                _ => false,
            })
            .collect();
        loop_of_header[h] = Some(loops.len());
        loops.push(Loop { blocks, exits });
        loop_members.push(members);
    }
    let mut inside: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (l, members) in loop_members.iter().enumerate() {
        for &b in members {
            inside[b].push(l);
        }
    }
    // ---- the non-wide branch blocks between each join and its dominator ----
    // (from the dominator on without passing the join, and from which the join is reached
    // without passing the dominator: where the lanes arriving at the join may have parted)
    let is_narrow_branch = |x: usize| {
        matches!(st.exits[x], LaneExit::Branch { .. }) && !st.wide.contains(&x)
    };
    let mut fwd = vec![false; n];
    let mut back = vec![false; n];
    let mut fwd_touched: Vec<usize> = Vec::new();
    let mut back_touched: Vec<usize> = Vec::new();
    let mut join_checks: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in order {
        let block = &p.blocks[b];
        if block.phis.is_empty() {
            continue;
        }
        let lp = loop_of_header[b];
        let mut need_between = true;
        if let Some(l) = lp {
            let latches = block
                .preds
                .iter()
                .filter(|&&q| reached(q) && dominates(b, q))
                .count();
            let entries = block.preds.iter().filter(|&&q| reached(q)).count() - latches;
            if latches > 1 {
                join_checks[b].extend(
                    loop_members[l]
                        .iter()
                        .copied()
                        .filter(|&x| is_narrow_branch(x)),
                );
            }
            if entries <= 1 {
                need_between = false;
            }
        }
        if !need_between {
            continue;
        }
        let d = idom[b];
        if d == usize::MAX || d == b {
            continue;
        }
        work.clear();
        work.extend_from_slice(&block.preds);
        while let Some(x) = work.pop() {
            if back[x] || !reached(x) {
                continue;
            }
            back[x] = true;
            back_touched.push(x);
            if x != d {
                work.extend_from_slice(&p.blocks[x].preds);
            }
        }
        // Every simple path from `d` to a block in `fwd ∩ back` avoiding `b` stays inside `back`,
        // since `st.exits` has the exact same CFG edges as `p.blocks[..].preds`.
        if back[d] {
            work.clear();
            work.push(d);
            while let Some(x) = work.pop() {
                if !back[x] || fwd[x] || x == b {
                    continue;
                }
                fwd[x] = true;
                fwd_touched.push(x);
                match st.exits[x] {
                    LaneExit::Jump(t) => work.push(t),
                    LaneExit::Branch { taken, not_taken, .. } => {
                        work.push(taken);
                        work.push(not_taken);
                    }
                    LaneExit::End | LaneExit::Indirect => {}
                }
            }
        }
        match lp {
            Some(l) => {
                let lo_blocks = &loops[l].blocks;
                join_checks[b].extend(
                    fwd_touched
                        .iter()
                        .copied()
                        .filter(|&x| !lo_blocks[x] && is_narrow_branch(x)),
                );
            }
            None => {
                join_checks[b].extend(
                    fwd_touched
                        .iter()
                        .copied()
                        .filter(|&x| is_narrow_branch(x)),
                );
            }
        }
        for x in fwd_touched.drain(..) {
            fwd[x] = false;
        }
        for x in back_touched.drain(..) {
            back[x] = false;
        }
    }
    // ---- everything alike until a rule says otherwise ----
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let own_set: FxHashSet<Value> = own_reads.iter().copied().collect();
    let mut max_v: Option<u32> = None;
    let mut note = |v: Value| {
        if v != crate::ir::NONE {
            max_v = Some(max_v.map_or(v.0, |m| m.max(v.0)));
        }
    };
    for &(_, v) in &p.inputs {
        note(v);
    }
    for block in &p.blocks {
        for phi in &block.phis {
            note(phi.value);
        }
        for inst in &block.insts {
            for &(_, w) in &inst.writes {
                note(w);
            }
        }
    }
    let val_len = max_v.map_or(0, |m| m as usize + 1);
    let mut def: Vec<usize> = vec![usize::MAX; val_len];
    let mut same: Vec<bool> = vec![false; val_len];
    for &(reg, v) in &p.inputs {
        // (the wave's scalars on entry; not the lanes' thread ids)
        if matches!(reg, Reg::S(c) if c != EXEC && c != EXEC + 1) && v != crate::ir::NONE {
            same[v.0 as usize] = true;
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        let b_reached = reached(b);
        for phi in &block.phis {
            if phi.value != crate::ir::NONE {
                def[phi.value.0 as usize] = b;
                if b_reached
                    && !matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                    && !is_mask(phi.value)
                {
                    same[phi.value.0 as usize] = true;
                }
            }
        }
        for inst in &block.insts {
            for &(reg, w) in &inst.writes {
                if w != crate::ir::NONE {
                    def[w.0 as usize] = b;
                    // A lane mask is no number. One a compare wrote stands for the lanes' own bits
                    // of the compare (`Atom::Lane`), alike when what it compares is.
                    let compare = matches!(inst.fields, Fields::Valu(_))
                        && matches!(reg, Reg::S(_))
                        && is_mask(w);
                    if b_reached
                        && (compare || !is_mask(w))
                        && !matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                    {
                        same[w.0 as usize] = true;
                    }
                }
            }
        }
    }
    let mut active_phi_blocks: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut active_insts: Vec<(usize, usize, Option<&wave::Section>)> = Vec::new();
    for &b in order {
        let block = &p.blocks[b];
        if !block.phis.is_empty() {
            let phis: Vec<usize> = block
                .phis
                .iter()
                .enumerate()
                .filter_map(|(pi, phi)| {
                    same.get(phi.value.0 as usize)
                        .copied()
                        .unwrap_or(false)
                        .then_some(pi)
                })
                .collect();
            if !phis.is_empty() {
                active_phi_blocks.push((b, phis));
            }
        }
        let b_secs = sections.get(&b);
        for (i, inst) in block.insts.iter().enumerate() {
            if !inst
                .writes
                .iter()
                .any(|w| same.get(w.1.0 as usize).copied().unwrap_or(false))
            {
                continue;
            }
            let sec = b_secs.and_then(|m| {
                m.iter()
                    .find(|&(s, sec)| i > *s && i < sec.end)
                    .map(|(_, sec)| sec)
            });
            active_insts.push((b, i, sec));
        }
    }
    let narrow_branches: Vec<(usize, Bool)> = (0..n)
        .filter_map(|b| match st.exits[b] {
            LaneExit::Branch { when, .. } if !st.wide.contains(&b) => Some((b, when)),
            _ => None,
        })
        .collect();
    let mut a = Alike {
        same,
        def,
        left_together: vec![true; loops.len()],
        loops,
        inside,
        together: vec![true; n],
        regions,
        all: vec![true; n],
        own: own_reads.to_vec(),
        sections: FxHashMap::default(),
        sections_built: false,
    };
    let mut cache = Cache::new(p, st);
    let mut region_applied = vec![false; a.regions.len()];
    let mut flip: Vec<usize> = Vec::new();
    let mut struck: Vec<Value> = Vec::new();
    loop {
        // the branches the whole wave takes one way, and where it stands together
        flip.clear();
        for &(b, when) in &narrow_branches {
            if a.together[b] && !cache.bool_alike(&a, when, b) {
                flip.push(b);
            }
        }
        if !flip.is_empty() {
            for b in flip.drain(..) {
                a.together[b] = false;
            }
            for (l, lo) in a.loops.iter().enumerate() {
                if a.left_together[l] && !lo.exits.iter().all(|&e| a.together[e]) {
                    a.left_together[l] = false;
                }
            }
            for (idx, (d, region)) in a.regions.iter().enumerate() {
                if !a.together[*d] && !region_applied[idx] {
                    region_applied[idx] = true;
                    for (b, &inside_region) in region.iter().enumerate() {
                        if inside_region {
                            a.all[b] = false;
                        }
                    }
                }
            }
        }
        struck.clear();
        for (b, phi_idxs) in &active_phi_blocks {
            let b = *b;
            let block = &p.blocks[b];
            let arrive = join_checks[b].iter().all(|&x| a.together[x]);
            for &pi in phi_idxs {
                let phi = &block.phis[pi];
                let ok = arrive
                    && block
                        .preds
                        .iter()
                        .zip(&phi.args)
                        .all(|(&q, &arg)| !reached(q) || a.holds(arg, q));
                if !ok {
                    struck.push(phi.value);
                }
            }
        }
        for &(b, i, sec) in &active_insts {
            let inst = &p.blocks[b].insts[i];
            // inside a whole-wave section: by what the simulation found the value to be
            if let Some(sec) = sec {
                for &(_, w) in &inst.writes {
                    if !a.same.get(w.0 as usize).copied().unwrap_or(false) {
                        continue;
                    }
                    let ok = match sec.shapes.get(&w) {
                        Some(&Shape::K(_)) => true,
                        Some(&Shape::Value(v)) => a.holds(v, b),
                        // a reduction over the wave: the halves exchange it where both stand
                        Some(&Shape::Active(..) | &Shape::ActiveF64(..)) => a.all[b],
                        _ => false,
                    };
                    if !ok {
                        struck.push(w);
                    }
                }
                continue;
            }
            let (numbers, bits) = rule(st, &a, b, i, inst, &own_set, &mut cache);
            for &(reg, w) in &inst.writes {
                if !a.same.get(w.0 as usize).copied().unwrap_or(false) {
                    continue;
                }
                let compare =
                    matches!(inst.fields, Fields::Valu(_)) && matches!(reg, Reg::S(_)) && is_mask(w);
                let ok = if compare { bits } else { numbers };
                if !ok {
                    struck.push(w);
                }
            }
        }
        if struck.is_empty() {
            return Some(a);
        }
        for v in struck.drain(..) {
            if let Some(slot) = a.same.get_mut(v.0 as usize) {
                *slot = false;
            }
        }
        active_phi_blocks.retain_mut(|(b, phi_idxs)| {
            let phis = &p.blocks[*b].phis;
            phi_idxs.retain(|&pi| a.same.get(phis[pi].value.0 as usize).copied().unwrap_or(false));
            !phi_idxs.is_empty()
        });
        active_insts.retain(|&(b, i, _)| {
            p.blocks[b].insts[i]
                .writes
                .iter()
                .any(|w| a.same.get(w.1.0 as usize).copied().unwrap_or(false))
        });
    }
}

/// Whether instruction `i` of block `b` writes numbers alike in every lane of the console
/// wave, and (a compare, a carry) lane bits alike in every lane, given what is alike so far.
#[allow(clippy::too_many_arguments)]
fn rule(
    st: &Structured,
    a: &Alike,
    b: usize,
    i: usize,
    inst: &Inst,
    own_reads: &FxHashSet<Value>,
    cache: &mut Cache<'_>,
) -> (bool, bool) {
    let name = inst.name();
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    // a lane mask as an operand: every lane's bit of it alike
    let mask_alike = |cache: &mut Cache<'_>, v: Value| {
        let lo = st.highs.get(&v).copied().unwrap_or(v);
        st.masks.get(&lo).is_some_and(|&m| cache.bool_alike(a, m, b))
    };
    // lanes outside EXEC keep the old value: alike only if every lane is outside or none is,
    // and the old value is alike too
    let guard = |cache: &mut Cache<'_>| match st.guards[b][i] {
        None => true,
        Some(g) => {
            cache.bool_alike(a, g, b)
                && inst
                    .writes
                    .iter()
                    .filter(|w| matches!(w.0, Reg::V(_)))
                    .all(|w| inst.read(w.0).is_none_or(|old| a.holds(old, b)))
        }
    };
    match &inst.fields {
        Fields::Sop { .. } => {
            let masky = inst
                .writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && (is_mask(w) || exec(r)));
            if masky {
                // SCC of a mask operation as data is "some lane of the wave has it": the halves
                // exchange it where both stand
                (a.all[b], false)
            } else if super::lower::reads_mask_as_data(st, inst) {
                // a ballot: the halves exchange it where the mask is written, if both stand
                // there
                let ok = inst.reads.iter().all(|&(reg, x)| {
                    if exec(reg) || is_mask(x) {
                        let lo = st.highs.get(&x).copied().unwrap_or(x);
                        a.def
                            .get(lo.0 as usize)
                            .copied()
                            .filter(|&d| d != usize::MAX)
                            .is_none_or(|d| a.all[d])
                    } else {
                        a.holds(x, b)
                    }
                });
                (ok, false)
            } else {
                (inst.reads.iter().all(|&(_, x)| a.holds(x, b)), false)
            }
        }
        Fields::Smem { .. } => (inst.reads.iter().all(|&(_, x)| a.holds(x, b)), false),
        Fields::Valu(v) => {
            match name {
                "v_readfirstlane_b32" if v.dpp.is_none() && v.sdwa.is_none() => {
                    if inst.writes.iter().any(|w| own_reads.contains(&w.1)) {
                        return (false, false);
                    }
                    // of a value alike in every lane, the lane's own; else the halves
                    // exchange the first lane's where both stand
                    let src = match v.src.first() {
                        Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                        _ => None,
                    };
                    return (src.is_some_and(|x| a.holds(x, b)) || a.all[b], false);
                }
                // the lane that holds it gives it to both halves where both stand
                "v_readlane_b32" => return (a.all[b], false),
                _ => {}
            }
            if alike_nowhere(inst) {
                return (false, false);
            }
            let accumulator = match name {
                "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                    matches!(v.dst, Some(Operand::Vector { reg, .. })
                        if inst.read(Reg::V(reg)).is_some_and(|x| a.holds(x, b)))
                }
                _ => true,
            };
            let lane_bit = if name == "v_cndmask_b32" || name.contains("_co_ci_") {
                matches!(v.src.get(2), Some(Operand::Scalar { code, .. })
                    if inst.read(Reg::S(*code)).is_some_and(|x| mask_alike(cache, x)))
            } else if name.starts_with("v_div_fmas_") {
                inst.read(Reg::S(VCC)).is_some_and(|x| mask_alike(cache, x))
            } else {
                true
            };
            let ops = accumulator && lane_bit && cache.operands_alike(a, b, i, inst);
            (ops && guard(cache), ops)
        }
        // a load at an address alike in every lane reads one value
        Fields::Buffer { .. } | Fields::Image { .. } if !alike_nowhere(inst) => {
            let ops = cache.operands_alike(a, b, i, inst);
            (ops && guard(cache), false)
        }
        _ => (false, false),
    }
}

/// Whether [`rule`] takes what `inst` writes as alike nowhere, whatever else is alike and
/// wherever the wave stands. [`Alike::makers`] neither marks nor follows such a value.
fn alike_nowhere(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Sop { .. } | Fields::Smem { .. } => false,
        Fields::Valu(v) => {
            let reads_lane_state = v.src.iter().any(|o| match *o {
                Operand::Scalar { code, .. } => code == EXEC || code == EXEC + 1,
                Operand::Const(251 | 252 | 254) => true,
                _ => false,
            });
            !matches!(name, "v_readfirstlane_b32" | "v_readlane_b32")
                && (v.dpp.is_some()
                    || v.sdwa.is_some()
                    || name.starts_with("v_mbcnt")
                    || name.starts_with("v_cmpx")
                    || name.starts_with("v_interp")
                    || name.starts_with("v_movrel")
                    || matches!(name, "v_swap_b32" | "v_swaprel_b32")
                    || name.contains("lane")
                    || reads_lane_state)
        }
        Fields::Buffer { .. } => !name.starts_with("buffer_load_"),
        Fields::Image { .. } => !matches!(
            name,
            "image_load"
                | "image_load_mip"
                | "image_sample_lz"
                | "image_sample_lz_o"
                | "image_sample_l"
                | "image_sample_c_lz"
                | "image_sample_d"
                | "image_sample_d_cl"
                | "image_gather4_lz"
                | "image_gather4_lz_o"
                | "image_gather4_l"
                | "image_gather4_l_o"
        ),
        _ => true,
    }
}

#[cfg(test)]
#[test]
fn scalar_math_propagates_through_vgprs_without_marking_lane_inputs_uniform() {
    let code: Vec<_> = [
        0xD504_0089u32, 0x0000_160F, // v_sub_f32 v137, s15, s11
        0xD504_008A, 0x0000_1789, // v_sub_f32 v138, v137, s11
        0x7E18_058A, // v_readfirstlane_b32 s12, v138
        0xD504_008B, 0x0000_1700, // v_sub_f32 v139, v0, s11
        0xD52B_008B, 0x0000_160F, // v_fmac_f32 v139, s15, s11
        0x7E1A_058B, // v_readfirstlane_b32 s13, v139
        0xBF81_0000, // s_endpgm
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    let program = crate::ir::build(&code, false, 140).unwrap();
    let structured = crate::structure::structure(&program).unwrap();
    let alike = find(&program, &structured, &[]).unwrap();
    let insts = &program.blocks[0].insts;
    assert!(alike.holds(insts[2].read(Reg::V(138)).unwrap(), 0));
    assert!(!alike.holds(insts[5].read(Reg::V(139)).unwrap(), 0));
}
