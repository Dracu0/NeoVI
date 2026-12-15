#![allow(dead_code)]
use std::collections::BTreeSet;
use std::ops::Range;

use super::*;

/// Reserve one live-in dword for each register that must be recovered.
/// Only the measured near-cliff windows are eligible. The cap is a
/// scheduling heuristic, never a prediction of the driver allocation.
pub(super) fn cliff_cap(regs: u8, ctx: &OptContext) -> Option<usize> {
    let target = match regs {
        81..=88 => 80,
        97..=112 => 96,
        129..=152 => 128,
        169..=192 => 168,
        _ => return None,
    };
    // One block must actually fit in the extra warps. Refuse unknown
    // shared-memory partitions instead of assuming the largest carveout.
    if ctx.total_lds_dwords != 0 || ctx.host_wave != 32 {
        return None;
    }
    let warps = match ctx.threads {
        Some([x, y, z]) => x.checked_mul(y)?.checked_mul(z)?.div_ceil(32),
        None if !ctx.is_compute && !ctx.is_mesh => 1,
        _ => return None,
    };
    if warps == 0 || warps > 32 {
        return None;
    }
    let resident = |n: u8| (4 * (512 / u32::from(n).next_multiple_of(8))) / warps;
    if resident(target) <= resident(regs) {
        return None;
    }
    Some(32 - usize::from(regs - target))
}

impl Module {
    pub(in crate::emit::bitcode) fn cliff_width(&self, id: u32) -> usize {
        weight(self, self.insts[id as usize].ty).div_ceil(HALF_REG).max(1)
    }
}

pub(super) const HALF_REG: usize = 2;
pub(super) const HOT_WINDOW: usize = 24 * HALF_REG;

#[derive(Clone, Copy)]
pub(super) struct Use {
    pub block: usize,
    pub instruction: Option<u32>,
}

pub(super) struct Pressure {
    pub tree: Tree,
    pub defs: Vec<usize>,
    pub uses: Vec<Vec<Use>>,
    pub weights: Vec<usize>,
    pub live_in: Vec<BTreeSet<u32>>,
    pub spans: Vec<Vec<(usize, Range<usize>)>>,
    pub points: Vec<Vec<usize>>,
    pub peaks: Vec<usize>,
    pub peak: usize,
}

impl Pressure {
    pub fn new(m: &Module) -> Option<Self> {
        if m.blocks.is_empty() {
            return None;
        }
        let tree = m.dominator_tree();
        let n = m.blocks.len();
        let mut defs = vec![usize::MAX; m.insts.len()];
        let mut uses = vec![Vec::new(); m.insts.len()];
        for &b in &tree.order {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                defs[i as usize] = b;
            }
        }

        let mut edge = vec![BTreeSet::new(); n];
        let mut local = vec![BTreeSet::new(); n];
        for &b in &tree.order {
            let block = &m.blocks[b];
            let mut note = |v, at: usize, instruction| {
                if let V::Inst(i) = v {
                    uses[i as usize].push(Use {
                        block: at,
                        instruction,
                    });
                    if defs[i as usize] != at {
                        local[at].insert(i);
                    }
                }
            };
            for &i in &block.body {
                for_each_operand(&m.insts[i as usize].op, |v| note(v, b, Some(i)));
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, b, None);
            }
            for &i in &block.phis {
                if let Op::Phi(incoming) = &m.insts[i as usize].op {
                    for &(v, pred) in incoming {
                        if tree.idom[pred] != usize::MAX {
                            note(v, pred, None);
                            if let V::Inst(source) = v {
                                edge[pred].insert(source);
                            }
                        }
                    }
                }
            }
        }
        let mut live_in = local.clone();
        let mut live_out = edge.clone();
        loop {
            let mut changed = false;
            for &b in tree.order.iter().rev() {
                for &s in successors(m.blocks[b].term).iter() {
                    live_out[b].extend(&live_in[s]);
                }
                for &i in &live_out[b] {
                    if defs[i as usize] != b {
                        changed |= live_in[b].insert(i);
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let weights: Vec<_> = m.insts.iter().map(|i| weight(m, i.ty)).collect();
        let mut spans = vec![Vec::new(); m.insts.len()];
        let mut peaks = vec![0; n];
        let mut points = vec![Vec::new(); n];
        let mut ends = vec![0; m.insts.len()];
        let mut touched = Vec::new();
        for &b in &tree.order {
            let block = &m.blocks[b];
            let last = block.body.len() + 1;
            let mut delta = vec![0isize; last + 1];
            let mut note = |v, end: usize| {
                if let V::Inst(i) = v {
                    let i = i as usize;
                    if ends[i] == 0 {
                        touched.push(i);
                    }
                    ends[i] = end.max(ends[i]);
                }
            };
            for &i in &live_out[b] {
                note(V::Inst(i), last);
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                note(v, last);
            }
            for (at, &i) in block.body.iter().enumerate() {
                for_each_operand(&m.insts[i as usize].op, |v| note(v, at + 1));
            }
            let mut span = |i: usize, start: usize| {
                let end = std::mem::take(&mut ends[i]);
                if start < end {
                    let w = weights[i] as isize;
                    delta[start] += w;
                    delta[end] -= w;
                    spans[i].push((b, start..end));
                }
            };
            for (at, &i) in block.body.iter().enumerate() {
                span(i as usize, at + 1);
            }
            for i in touched.drain(..) {
                span(i, 0);
            }
            let mut sum = 0;
            points[b] = delta[..last]
                .iter()
                .map(|d| {
                    sum += d;
                    sum as usize
                })
                .collect();
            peaks[b] = *points[b].iter().max().unwrap();
        }
        let peak = *peaks.iter().max().unwrap();
        Some(Self {
            tree,
            defs,
            uses,
            weights,
            live_in,
            spans,
            points,
            peaks,
            peak,
        })
    }
}

pub(super) fn weight(m: &Module, ty: Ty) -> usize {
    match &m.types[ty.0 as usize] {
        TypeDef::Void | TypeDef::Int(1) | TypeDef::Func(..) => 0,
        TypeDef::Half | TypeDef::Int(2..=16) => 1,
        TypeDef::Double | TypeDef::Int(33..) | TypeDef::Ptr(..) => 4,
        TypeDef::Float | TypeDef::Int(..) => HALF_REG,
        TypeDef::Struct(Some(name), _) if name == "dx.types.Handle" => HALF_REG,
        TypeDef::Struct(_, fields) => fields.iter().map(|&t| weight(m, t)).sum(),
        TypeDef::Array(n, element) | TypeDef::Vector(n, element) => *n as usize * weight(m, *element),
    }
}

pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    while b != usize::MAX {
        if a == b {
            return true;
        }
        if idom[b] == b {
            break;
        }
        b = idom[b];
    }
    false
}

pub(super) fn natural_loops(tree: &Tree) -> Vec<Vec<bool>> {
    let mut loops = Vec::new();
    for &header in &tree.order {
        let mut work: Vec<_> = tree.preds[header]
            .iter()
            .copied()
            .filter(|&b| dominates(&tree.idom, header, b))
            .collect();
        if work.is_empty() {
            continue;
        }
        let mut body = vec![false; tree.preds.len()];
        body[header] = true;
        while let Some(b) = work.pop() {
            if !std::mem::replace(&mut body[b], true) {
                work.extend(&tree.preds[b]);
            }
        }
        loops.push(body);
    }
    loops
}

pub(super) fn post_dominators(m: &Module, tree: &Tree) -> Vec<usize> {
    let exit = m.blocks.len();
    let mut reverse = tree.preds.clone();
    reverse.push(Vec::new());
    for &b in &tree.order {
        if successors(m.blocks[b].term).is_empty() {
            reverse[exit].push(b);
        }
    }
    let mut seen = vec![false; exit + 1];
    let mut order = reverse_postorder(&reverse, exit, &mut seen);
    reverse[exit].extend(tree.order.iter().copied().filter(|&b| !seen[b]));
    if order.len() <= tree.order.len() {
        seen.fill(false);
        order = reverse_postorder(&reverse, exit, &mut seen);
    }
    let mut preds: Vec<Vec<_>> = m
        .blocks
        .iter()
        .map(|b| successors(b.term).iter().copied().collect())
        .collect();
    preds.push(Vec::new());
    for &b in &reverse[exit] {
        preds[b].push(exit);
    }
    immediate_dominators(&order, &preds)
}

fn reverse_postorder(succ: &[Vec<usize>], root: usize, seen: &mut [bool]) -> Vec<usize> {
    let mut stack = vec![(root, 0)];
    let mut order = Vec::new();
    seen[root] = true;
    while let Some((b, next)) = stack.last_mut() {
        if let Some(&s) = succ[*b].get(*next) {
            *next += 1;
            if !std::mem::replace(&mut seen[s], true) {
                stack.push((s, 0));
            }
        } else {
            order.push(*b);
            stack.pop();
        }
    }
    order.reverse();
    order
}

fn immediate_dominators(order: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut number = vec![usize::MAX; preds.len()];
    for (rank, &b) in order.iter().enumerate() {
        number[b] = rank;
    }
    let mut idom = vec![usize::MAX; preds.len()];
    idom[order[0]] = order[0];
    loop {
        let mut changed = false;
        for &b in &order[1..] {
            let mut predecessors = preds[b].iter().copied().filter(|&p| idom[p] != usize::MAX);
            let mut common = predecessors.next().unwrap();
            for mut other in predecessors {
                while common != other {
                    if number[common] > number[other] {
                        common = idom[common];
                    } else {
                        other = idom[other];
                    }
                }
            }
            changed |= std::mem::replace(&mut idom[b], common) != common;
        }
        if !changed {
            return idom;
        }
    }
}

pub(super) fn binding_space(m: &Module, mut handle: V) -> Option<u32> {
    while let V::Inst(i) = handle {
        let Op::Call(f, args) = &m.insts[i as usize].op else {
            return None;
        };
        match m.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => handle = *args.get(1)?,
            "dx.op.createHandleFromBinding" => {
                let V::Const(c) = *args.get(1)? else {
                    return None;
                };
                let Const::Aggregate(fields) = &m.consts[c as usize].1 else {
                    return None;
                };
                let (_, class) = m.int_k(V::Const(*fields.get(3)?))?;
                if class != 2 {
                    return None;
                }
                return m
                    .int_k(V::Const(*fields.get(2)?))
                    .map(|(_, space)| space as u32);
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn pure_alu(m: &Module, op: &Op) -> bool {
    match op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
        Op::Call(f, _) => {
            let f = &m.funcs[*f as usize];
            f.attr == Some(Attr::ReadNone)
                && [
                    "unary.",
                    "unaryBits.",
                    "binary.",
                    "tertiary.",
                    "isSpecialFloat.",
                    "dot",
                ]
                .iter()
                .any(|prefix| {
                    f.name
                        .strip_prefix("dx.op.")
                        .is_some_and(|n| n.starts_with(prefix))
                })
        }
        _ => false,
    }
}

#[test]
fn blackwell_only_budgets_cliffs_that_fit_more_groups() {
    let mut ctx = OptContext { host_wave: 32, ..OptContext::default() };
    for r in [80, 89, 96, 113, 128, 153, 168, 193, 248, 255] {
        assert_eq!(cliff_cap(r, &ctx), None);
    }
    for r in [81, 88, 97, 112, 129, 152, 169, 192] {
        assert!(cliff_cap(r, &ctx).is_some());
    }
    ctx.is_compute = true;
    ctx.threads = Some([16, 16, 1]);
    assert_eq!(cliff_cap(169, &ctx), None);
    assert_eq!(cliff_cap(97, &ctx), None);
    assert_eq!(cliff_cap(129, &ctx), Some(31));
    ctx.total_lds_dwords = 1;
    assert_eq!(cliff_cap(129, &ctx), None);
    ctx.total_lds_dwords = 0;
    ctx.host_wave = 64;
    assert_eq!(cliff_cap(129, &ctx), None);
}
