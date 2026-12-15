//! Conservative uniformity proofs for values and loop recurrences.

use crate::det::HashSet;

use super::opt::Tree;
use super::{Const, Module, Op, Term, V};

/// Whether `v` is provably uniform across every active lane of the group.
pub(super) fn uniform(m: &Module, v: V, memo: &mut [Option<bool>], depth: u32) -> bool {
    match v {
        V::Const(i) => match &m.consts[i as usize].1 {
            Const::Undef => false,
            Const::Aggregate(fields) => {
                fields.iter().all(|&i| uniform(m, V::Const(i), memo, depth))
            }
            _ => true,
        },
        V::Inst(i) if depth != 0 => {
            let i = i as usize;
            if let Some(value) = memo[i] {
                return value;
            }
            let mut same = |v| uniform(m, v, memo, depth - 1);
            let value = match &m.insts[i].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => same(*a) && same(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => same(*v),
                Op::Select(c, a, b) => same(*c) && same(*a) && same(*b),
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let pure_unary = name.starts_with("dx.op.unary.")
                        && !args
                            .first()
                            .and_then(|&op| m.int_k(op))
                            .is_some_and(|(_, code)| matches!(code, 83..=86));
                    // Note: wave ops are uniform only within the same dynamic loop iteration
                    // (see `uniform_at` below); context-free `uniform()` only admits shader-global
                    // read-only slot-table loads (`SLOT_TABLES`/`SLOT_SHIFTS`/`SLOT_STRIDES`).
                    let slot_table_load = crate::emit::e3_uniform_viewid_enabled()
                        && name.starts_with("dx.op.rawBufferLoad.")
                        && args.len() >= 3
                        && m.is_uniform_slot_table_handle(args[1])
                        && same(args[1])
                        && same(args[2]);
                    if slot_table_load {
                        true
                    } else {
                        (matches!(
                            name,
                            "dx.op.groupId.i32"
                                | "dx.op.createHandleFromBinding"
                                | "dx.op.createHandle"
                                | "dx.op.createHandleFromHeap"
                                | "dx.op.annotateHandle"
                                | "dx.op.binaryWithTwoOuts.i32"
                        ) || name.starts_with("dx.op.cbufferLoadLegacy.")
                            || name.starts_with("dx.op.getDimensions.")
                            || name.starts_with("dx.op.binary.")
                            || pure_unary
                            || name.starts_with("dx.op.tertiary."))
                            && args.iter().copied().all(same)
                    }
                }
                _ => false,
            };
            memo[i] = Some(value);
            value
        }
        _ => false,
    }
}

/// Natural loop with a single outside entry (`entry -> header`) and reducible body.
pub(super) struct Loop {
    pub(super) header: usize,
    pub(super) entry: usize,
    pub(super) body: HashSet<usize>,
}

/// Dominance, loop nesting, and SSA definition placement for a [`Module`].
pub(super) struct Control {
    pub(super) tree: Tree,
    pub(super) owner: Vec<usize>,
    pub(super) loops: Vec<Loop>,
    spans: Vec<(usize, usize)>,
    #[allow(dead_code)]
    containing: Vec<Vec<usize>>,
    #[allow(dead_code)]
    reducible: bool,
}

impl Control {
    /// Analyzes dominance intervals and natural loops of `m`.
    pub(super) fn new(m: &Module) -> Self {
        let tree = m.dominator_tree();
        let mut spans = vec![(0, 0); m.blocks.len()];
        let mut sequence = 0;
        let mut work = vec![(0, false)];
        while let Some((b, exit)) = work.pop() {
            if exit {
                spans[b].1 = sequence;
            } else {
                spans[b].0 = sequence;
                sequence += 1;
                work.push((b, true));
                work.extend(tree.children[b].iter().rev().map(|&child| (child, false)));
            }
        }
        let mut owner = vec![usize::MAX; m.insts.len()];
        for &b in &tree.order {
            for &i in m.blocks[b].body.iter().chain(&m.blocks[b].phis) {
                owner[i as usize] = b;
            }
        }
        let mut rank = vec![0; m.blocks.len()];
        for (i, &b) in tree.order.iter().enumerate() {
            rank[b] = i;
        }
        let mut control = Self {
            tree,
            owner,
            loops: Vec::new(),
            spans,
            containing: vec![Vec::new(); m.blocks.len()],
            reducible: true,
        };
        for &header in &control.tree.order {
            let (mut pending, entries): (Vec<_>, Vec<_>) = control.tree.preds[header]
                .iter()
                .copied()
                .partition(|&p| control.dominates(header, p));
            control.reducible &= entries.iter().all(|&p| rank[p] < rank[header]);
            if pending.is_empty() {
                continue;
            }
            let mut body = HashSet::from_iter([header]);
            while let Some(b) = pending.pop() {
                if body.insert(b) {
                    pending.extend(control.tree.preds[b].iter().copied());
                }
            }
            for &b in &body {
                control.containing[b].push(header);
            }
            if let [entry] = entries[..]
                && body.iter().all(|&b| control.dominates(header, b))
            {
                control.loops.push(Loop {
                    header,
                    entry,
                    body,
                });
            }
        }
        control
    }

    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        self.spans[a].0 <= self.spans[b].0 && self.spans[b].0 < self.spans[a].1
    }

    pub(super) fn available(&self, v: V, block: usize) -> bool {
        match v {
            V::Inst(i) => {
                let owner = self.owner[i as usize];
                owner != usize::MAX && self.dominates(owner, block)
            }
            _ => true,
        }
    }

    // A wave value defined in a loop may come from a different iteration in
    // each lane after the exit reconverges. Within that loop, a dominated
    // use can only see the defining dynamic iteration.
    #[allow(dead_code)]
    pub(super) fn same_iteration(&self, from: usize, to: usize) -> bool {
        from == to
            || (self.reducible
                && self.dominates(from, to)
                && self.containing[from]
                    .iter()
                    .all(|header| self.containing[to].contains(header)))
    }

    pub(super) fn uniform_phis(&self, m: &Module) -> Vec<Option<bool>> {
        let mut proven = vec![None; m.insts.len()];
        for lp in &self.loops {
            let mut phis = m.blocks[lp.header].phis.clone();
            while !phis.is_empty() {
                let mut assumed = proven.clone();
                for &i in &phis {
                    assumed[i as usize] = Some(true);
                }
                let mut same = |v| uniform(m, v, &mut assumed, 48);
                let count = phis.len();
                phis.retain(|&i| {
                    let Op::Phi(incoming) = &m.insts[i as usize].op else {
                        unreachable!()
                    };
                    incoming.iter().all(|&(v, _)| same(v))
                });
                if phis.len() != count {
                    continue;
                }
                // A varying exit or backedge can desynchronize otherwise
                // identical recurrences.
                let mut body: Vec<usize> = lp.body.iter().copied().collect();
                body.sort_unstable();
                if body.into_iter().all(|b| match m.blocks[b].term {
                    Some(Term::CondBr(c, t, f)) if t != f => same(c),
                    _ => true,
                }) {
                    for i in phis {
                        proven[i as usize] = Some(true);
                    }
                }
                break;
            }
        }
        proven
    }
}

impl Module {
    pub(super) fn is_uniform_slot_table_handle(&self, h: V) -> bool {
        use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};
        let V::Inst(a) = h else { return false };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[*fa as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Inst(b)) = a_args.get(1) else {
            return false;
        };
        let Op::Call(fb, b_args) = &self.insts[b as usize].op else {
            return false;
        };
        if self.funcs[*fb as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(&V::Const(bind)) = b_args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
        field(0).is_some_and(|s| tables.contains(&s))
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0)
    }

    /// Epoch-3 Lever #10: `ReadLaneElimination` — replaces `dx.op.waveReadLaneFirst(u)`
    /// directly with `u` whenever `u` is provably wave-uniform at the use block (including
    /// requiring `Control::same_iteration` for every wave-derived definition in `u`'s slice).
    pub(super) fn pass_read_lane_elim(&mut self) -> bool {
        if !crate::emit::e3_uniform_viewid_enabled() || self.blocks.is_empty() {
            return false;
        }
        fn uniform_at(
            m: &Module,
            ctrl: &Control,
            use_blk: usize,
            v: V,
            base_memo: &mut [Option<bool>],
            depth: u32,
        ) -> bool {
            if uniform(m, v, base_memo, depth) {
                return true;
            }
            let V::Inst(i) = v else { return false };
            if depth == 0 {
                return false;
            }
            let idx = i as usize;
            let owner = ctrl.owner[idx];
            if owner == usize::MAX {
                return false;
            }
            match &m.insts[idx].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    uniform_at(m, ctrl, use_blk, *a, base_memo, depth - 1)
                        && uniform_at(m, ctrl, use_blk, *b, base_memo, depth - 1)
                }
                Op::Cast(_, x) | Op::Extract(x, _) => {
                    uniform_at(m, ctrl, use_blk, *x, base_memo, depth - 1)
                }
                Op::Select(c, a, b) => {
                    uniform_at(m, ctrl, use_blk, *c, base_memo, depth - 1)
                        && uniform_at(m, ctrl, use_blk, *a, base_memo, depth - 1)
                        && uniform_at(m, ctrl, use_blk, *b, base_memo, depth - 1)
                }
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let wave_unif = name.starts_with("dx.op.waveReadLaneFirst.")
                        || name.starts_with("dx.op.waveActiveOp.")
                        || name.starts_with("dx.op.waveActiveBit.")
                        || name.starts_with("dx.op.waveActiveAllEqual.")
                        || matches!(
                            name,
                            "dx.op.waveActiveBallot" | "dx.op.waveAnyTrue" | "dx.op.waveAllTrue"
                        );
                    if wave_unif {
                        // P1 fix: a wave-derived value is only guaranteed uniform across lanes
                        // at `use_blk` if all lanes observe the same dynamic loop iteration.
                        return ctrl.same_iteration(owner, use_blk);
                    }
                    let pure_unary = name.starts_with("dx.op.unary.")
                        && !args
                            .first()
                            .and_then(|&op| m.int_k(op))
                            .is_some_and(|(_, code)| matches!(code, 83..=86));
                    let same_fn = pure_unary
                        || name.starts_with("dx.op.binary.")
                        || name.starts_with("dx.op.tertiary.")
                        || name.starts_with("dx.op.cbufferLoadLegacy.")
                        || (name.starts_with("dx.op.rawBufferLoad.")
                            && args.len() >= 3
                            && m.is_uniform_slot_table_handle(args[1]));
                    same_fn
                        && args
                            .iter()
                            .all(|&a| uniform_at(m, ctrl, use_blk, a, base_memo, depth - 1))
                }
                _ => false,
            }
        }
        let n = self.insts.len();
        let ctrl = Control::new(self);
        let reached = self.reached();
        #[cfg(test)]
        {
            use super::uniform_analysis::{Level, Scope, oracle};
            if oracle::armed() {
                let mut memo = vec![None; n];
                let mut values = vec![false; n];
                let mut sites = Vec::new();
                for (b, blk) in self.blocks.iter().enumerate() {
                    if !reached[b] {
                        continue;
                    }
                    for &i in blk.phis.iter().chain(&blk.body) {
                        values[i as usize] = uniform_at(self, &ctrl, b, V::Inst(i), &mut memo, 16);
                    }
                    for &i in &blk.body {
                        if let Op::Call(f, args) = &self.insts[i as usize].op
                            && self.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.")
                            && args.len() == 2
                            && self.int_k(args[0]) == Some((32, 118))
                        {
                            sites.push((args[1], b, uniform_at(self, &ctrl, b, args[1], &mut memo, 16)));
                        }
                    }
                }
                oracle::values(self, Scope::plain(), &[("uniform_at.values", Level::Wave, values.as_slice())]);
                oracle::sites(self, Scope::plain(), "uniform_at.rlf_sites", Level::Wave, &sites);
            }
        }
        let mut base_memo = vec![None; n];
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize]
                        .name
                        .starts_with("dx.op.waveReadLaneFirst.")
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 118))
                {
                    let src = args[1];
                    if uniform_at(self, &ctrl, b, src, &mut base_memo, 16) {
                        repl[i as usize] = Some(src);
                        any = true;
                    }
                }
            }
        }
        if !any {
            return false;
        }
        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                super::map_operands(&mut self.insts[p as usize].op, |v| *v = super::opt::resolve(&repl, *v));
            }
            for &i in &self.blocks[b].body {
                super::map_operands(&mut self.insts[i as usize].op, |v| *v = super::opt::resolve(&repl, *v));
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(super::opt::resolve(&repl, c), t, f));
            }
            self.blocks[b].body.retain(|&i| repl[i as usize].is_none());
        }
        true
    }
}
