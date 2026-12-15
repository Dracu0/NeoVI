#![allow(dead_code)]
use std::cell::RefCell;

use super::pressure::{Use, natural_loops, post_dominators, pure_alu, weight};
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Fetch {
    Texture,
    Buffer,
    Constant,
}

pub(super) struct Flow {
    pub tree: Tree,
    pub defs: Vec<usize>,
    pub keys: Vec<Option<u64>>,
    span: Vec<(u32, u32)>,
    onward: RefCell<Vec<Option<Vec<bool>>>>,
    pub pd: Vec<usize>,
    pub loops: Vec<Vec<bool>>,
    pub loops_of: Vec<Vec<usize>>,
    pub writes: Vec<bool>,
    pub every: bool,
    fixed: FixedFuncs,
}

impl Flow {
    pub fn new(m: &Module) -> Option<Self> {
        if m.blocks.is_empty() {
            return None;
        }
        let tree = m.dominator_tree();
        let mut defs = vec![usize::MAX; m.insts.len()];
        for &b in &tree.order {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                defs[i as usize] = b;
            }
        }
        let loops = natural_loops(&tree);
        let loops_of = (0..m.blocks.len())
            .map(|b| (0..loops.len()).filter(|&l| loops[l][b]).collect())
            .collect();
        let effects = m.effects();
        let writes: Vec<_> = m
            .blocks
            .iter()
            .map(|b| {
                b.body.iter().any(|&i| {
                    m.class(&effects, i) == Effect::Writes
                        && !matches!(m.insts[i as usize].op, Op::Store(..))
                })
            })
            .collect();
        Some(Self {
            pd: post_dominators(m, &tree),
            every: !tree.order.iter().any(|&b| writes[b]),
            fixed: m.fixed_funcs(),
            span: dominator_spans(&tree),
            onward: RefCell::new(vec![None; m.blocks.len()]),
            keys: Vec::new(),
            defs,
            tree,
            loops,
            loops_of,
            writes,
        })
    }

    pub fn dom(&self, a: usize, b: usize) -> bool {
        if a == b {
            return a != usize::MAX;
        }
        if a == usize::MAX || b == usize::MAX {
            return false;
        }
        let ((from, to), (at, _)) = (self.span[a], self.span[b]);
        from < at && at < to
    }

    pub fn pdom(&self, a: usize, b: usize) -> bool {
        super::pressure::dominates(&self.pd, a, b)
    }

    pub fn lca(&self, a: usize, mut b: usize) -> usize {
        while !self.dom(b, a) {
            b = self.tree.idom[b];
        }
        b
    }

    pub fn unchanging(&self, m: &Module, i: u32) -> bool {
        self.every || m.fixed_read(i, false, &self.fixed)
    }

    pub fn clean_corridor(&self, from: usize, to: usize) -> bool {
        let mut seen = vec![false; self.writes.len()];
        let mut work = vec![to];
        let mut clean = !self.writes[from];
        while let Some(b) = work.pop() {
            if b == from || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            clean &= !self.writes[b];
            work.extend(&self.tree.preds[b]);
        }
        clean
    }

    pub fn anticipated(&self, m: &Module, from: usize, at: &[usize]) -> bool {
        let mut met = vec![false; m.blocks.len()];
        for &b in at {
            met[b] = true;
        }
        let mut seen = vec![false; m.blocks.len()];
        let mut work = vec![from];
        let mut first = true;
        while let Some(b) = work.pop() {
            if !first && met[b] || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            first = false;
            let next = successors(m.blocks[b].term);
            if next.is_empty() {
                return false;
            }
            work.extend(next.iter().copied());
        }
        true
    }

    pub fn reaches(&self, m: &Module, from: usize, to: usize) -> bool {
        self.onward.borrow_mut()[from].get_or_insert_with(|| {
            let mut seen = vec![false; m.blocks.len()];
            let mut work = vec![from];
            while let Some(b) = work.pop() {
                for &s in successors(m.blocks[b].term).iter() {
                    if !std::mem::replace(&mut seen[s], true) {
                        work.push(s);
                    }
                }
            }
            seen
        })[to]
    }
}

fn dominator_spans(tree: &Tree) -> Vec<(u32, u32)> {
    let mut span = vec![(0, 0); tree.idom.len()];
    let mut clock = 1;
    let mut work = vec![(0, false)];
    while let Some((b, done)) = work.pop() {
        if done {
            span[b].1 = clock;
        } else {
            span[b].0 = clock;
            work.push((b, true));
            work.extend(tree.children[b].iter().map(|&c| (c, false)));
        }
        clock += 1;
    }
    span
}

struct LiveOut {
    words: usize,
    bits: Vec<u64>,
    weight_of: Vec<isize>,
    place: Vec<u32>,
}

impl LiveOut {
    fn holds(&self, block: usize, value: u32) -> bool {
        let at = self.place[value as usize] as usize;
        at != u32::MAX as usize && self.bits[block * self.words + at / 64] >> (at % 64) & 1 == 1
    }

    fn weight(&self, block: usize) -> isize {
        self.bits[block * self.words..][..self.words]
            .iter()
            .zip(&self.weight_of)
            .map(|(bits, w)| bits.count_ones() as isize * w)
            .sum()
    }
}

impl Flow {
    fn live_out(&self, m: &Module, weights: &[isize]) -> LiveOut {
        let tree = &self.tree;
        let n = m.blocks.len();
        let mut place = vec![u32::MAX; m.insts.len()];
        let mut crossing = Vec::new();
        let mut arrive = vec![Vec::new(); n];
        let mut depart = vec![Vec::new(); n];
        for &b in &tree.order {
            let block = &m.blocks[b];
            let mut note = |v, at: usize, leaves: bool| {
                if let V::Inst(i) = v
                    && (leaves || self.defs[i as usize] != at)
                {
                    if std::mem::replace(&mut place[i as usize], 0) == u32::MAX {
                        crossing.push(i);
                    }
                    let side = if leaves { &mut depart } else { &mut arrive };
                    side[at].push(i);
                }
            };
            for &i in &block.body {
                for_each_operand(&m.insts[i as usize].op, |v| note(v, b, false));
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, b, false);
            }
            for &i in &block.phis {
                if let Op::Phi(incoming) = &m.insts[i as usize].op {
                    for &(v, pred) in incoming {
                        if tree.idom[pred] != usize::MAX {
                            note(v, pred, true);
                        }
                    }
                }
            }
        }
        let weight_at = |i: u32| weights[m.insts[i as usize].ty.0 as usize];
        crossing.sort_unstable_by_key(|&i| (weight_at(i), i));
        let mut weight_of = Vec::new();
        let mut next = 0;
        let mut made = vec![Vec::new(); n];
        for &i in &crossing {
            if next % 64 == 0 || weight_of.last() != Some(&weight_at(i)) {
                next = 64 * weight_of.len();
                weight_of.push(weight_at(i));
            }
            place[i as usize] = next as u32;
            next += 1;
            if let Some(made) = made.get_mut(self.defs[i as usize]) {
                made.push(i);
            }
        }
        let words = weight_of.len();
        let mut bits = vec![0u64; n * words];
        let spot = |i: u32| {
            (
                place[i as usize] as usize / 64,
                1 << (place[i as usize] % 64),
            )
        };
        for &b in &tree.order {
            for &i in &depart[b] {
                let (word, bit) = spot(i);
                bits[b * words + word] |= bit;
            }
        }
        let mut pending = vec![false; n];
        for &b in &tree.order {
            pending[b] = true;
        }
        let mut entering = vec![0u64; words];
        while pending.contains(&true) {
            for &b in tree.order.iter().rev() {
                if !std::mem::take(&mut pending[b]) {
                    continue;
                }
                entering.copy_from_slice(&bits[b * words..][..words]);
                for &i in &made[b] {
                    let (word, bit) = spot(i);
                    entering[word] &= !bit;
                }
                for &i in &arrive[b] {
                    let (word, bit) = spot(i);
                    entering[word] |= bit;
                }
                for &p in &tree.preds[b] {
                    let mut grew = 0;
                    for (out, &new) in bits[p * words..][..words].iter_mut().zip(&entering) {
                        grew |= new & !*out;
                        *out |= new;
                    }
                    pending[p] |= grew != 0;
                }
            }
        }
        LiveOut {
            words,
            bits,
            weight_of,
            place,
        }
    }

    pub fn peak(&self, m: &Module) -> usize {
        let weights: Vec<_> = (0..m.types.len())
            .map(|t| weight(m, Ty(t as _)) as isize)
            .collect();
        let live = self.live_out(m, &weights);
        let mut ends = vec![0; m.insts.len()];
        let mut touched = Vec::new();
        let mut delta = Vec::new();
        let mut peak = 0;
        for &b in &self.tree.order {
            let block = &m.blocks[b];
            let last = block.body.len() + 1;
            delta.clear();
            delta.resize(last + 1, 0isize);
            let mut note = |v, end: usize| {
                if let V::Inst(i) = v
                    && !live.holds(b, i)
                {
                    if ends[i as usize] == 0 {
                        touched.push(i);
                    }
                    ends[i as usize] = end.max(ends[i as usize]);
                }
            };
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, last);
            }
            for (at, &i) in block.body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| note(v, at + 1));
            }
            let weight_at = |i: u32| weights[m.insts[i as usize].ty.0 as usize];
            let mut sum = live.weight(b);
            for (at, &i) in block.body.iter().enumerate() {
                let end = std::mem::take(&mut ends[i as usize]);
                if live.holds(b, i) {
                    sum -= weight_at(i);
                    delta[at + 1] += weight_at(i);
                } else if at + 1 < end {
                    delta[at + 1] += weight_at(i);
                    delta[end] -= weight_at(i);
                }
            }
            for i in touched.drain(..) {
                let end = std::mem::take(&mut ends[i as usize]);
                sum += weight_at(i) * isize::from(end != 0);
                delta[end] -= weight_at(i) * isize::from(end != 0);
            }
            for d in &delta[..last] {
                sum += d;
                peak = peak.max(sum as usize);
            }
        }
        peak
    }
}

impl Module {
    pub(super) fn uses_of(&self, f: &Flow) -> Vec<Vec<Use>> {
        let mut uses = vec![Vec::new(); self.insts.len()];
        for &b in &f.tree.order {
            let block = &self.blocks[b];
            let mut note = |v, block, instruction| {
                if let V::Inst(i) = v {
                    uses[i as usize].push(Use { block, instruction });
                }
            };
            for &i in &block.body {
                for_each_operand(&self.insts[i as usize].op, |v| note(v, b, Some(i)));
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, b, None);
            }
            for &i in &block.phis {
                if let Op::Phi(incoming) = &self.insts[i as usize].op {
                    for &(v, pred) in incoming {
                        if f.tree.idom[pred] != usize::MAX {
                            note(v, pred, None);
                        }
                    }
                }
            }
        }
        uses
    }

    pub(super) fn op_name(&self, i: u32) -> &str {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                name.strip_prefix("dx.op.").unwrap_or(name)
            }
            _ => "",
        }
    }

    pub(super) fn explicit_fetch(&self, i: u32) -> Option<Fetch> {
        let name = self.op_name(i);
        let stem = name.split('.').next().unwrap_or(name);
        match stem {
            "sampleLevel" | "sampleGrad" | "sampleCmpLevelZero" | "sampleCmpLevel"
            | "sampleCmpGrad" | "textureLoad" | "textureGather" | "textureGatherCmp"
            | "textureGatherRaw" => Some(Fetch::Texture),
            "rawBufferLoad" | "bufferLoad" => Some(Fetch::Buffer),
            "cbufferLoadLegacy" => Some(Fetch::Constant),
            _ => None,
        }
    }

    pub(super) fn reads_bound_buffer(&self, i: u32) -> bool {
        self.explicit_fetch(i) == Some(Fetch::Buffer)
            && matches!(&self.insts[i as usize].op, Op::Call(_, args)
                if args.get(1).is_some_and(|&h| self.bound_handle(h)))
    }

    pub(super) fn makes_handle(&self, i: u32) -> bool {
        matches!(self.op_name(i), "createHandleFromHeap" | "annotateHandle")
    }

    pub(super) fn needs_neighbours(&self, i: u32) -> bool {
        let name = self.op_name(i);
        let stem = name.split('.').next().unwrap_or(name);
        matches!(
            stem,
            "sample"
                | "sampleBias"
                | "sampleCmp"
                | "sampleCmpBias"
                | "calculateLOD"
                | "waveReadLaneAt"
        ) || stem == "unary" && self.screen_derivative(i)
            || stem.starts_with("deriv")
            || stem.starts_with("quad")
            || stem.starts_with("writeSamplerFeedback")
    }

    fn screen_derivative(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(_, args)
            if args
                .first()
                .and_then(|&v| self.int_k(v))
                .is_some_and(|(_, op)| (83..=86).contains(&op)))
    }

    pub(super) fn relocatable(&self, i: u32) -> bool {
        matches!(self.insts[i as usize].op, Op::Extract(..))
            || pure_alu(self, &self.insts[i as usize].op) && !self.needs_neighbours(i)
            || self.makes_handle(i)
            || self.explicit_fetch(i).is_some()
    }

    pub(super) fn may_trap(&self, i: u32) -> bool {
        let Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, by) = self.insts[i as usize].op else {
            return false;
        };
        self.int_bits(self.type_of(by)).is_some()
            && !self
                .int_k(by)
                .is_some_and(|(bits, k)| (1..mask(bits)).contains(&k))
    }

    pub(super) fn bound_handle(&self, mut v: V) -> bool {
        while let V::Inst(i) = v {
            let Op::Call(_, args) = &self.insts[i as usize].op else {
                return false;
            };
            match self.op_name(i) {
                "createHandleFromBinding" => return true,
                "annotateHandle" => v = args[1],
                _ => return false,
            }
        }
        false
    }

    pub(super) fn per_lane_handle(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(_, args)
            if self.op_name(i) == "createHandleFromHeap"
                && args.get(3).is_some_and(|&v| self.int_k(v) == Some((1, 1))))
    }
}
