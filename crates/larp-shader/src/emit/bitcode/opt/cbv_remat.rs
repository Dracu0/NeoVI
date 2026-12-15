//! W32 M2 Lever 2 (`LARP_W32_CBV_REMAT`): Zero-ALU constant-bank `cbufferLoadLegacy`
//! and single-op constant-offset integer rematerialization across high-pressure (`>= 120r`)
//! Blackwell `sm_120` hotspots.
//!
//! Strictly bit-exact (`0` ULP) & cold-review hardened:
//! - Class 1 clones ONLY invocation-immutable host constant-bank `dx.op.cbufferLoadLegacy.*`
//!   (`ResBind` class == CBV `2` AND `space == 0` (`cb0` root constants) or `space == 3`
//!   (host flat descriptor table), never writable/volatile guest `space2` buffers) together
//!   with its `Op::Extract` lanes right before the first use in each distant target block.
//! - Class 2 clones single-op integer `Bin(Add|Sub|Or|And|Shl|LShr, base, const)` ONLY when
//!   `base` is ALREADY live through the use position in `use_b` (never extends `base`'s live
//!   range) and the original instruction has no PHI-edge uses (never overlaps a PHI-kept copy).
//! - Both classes reject any `use_b` reachable from itself without revisiting `def_b`
//!   (blocks BOTH deeper natural loops AND irreducible multi-entry cycles).

use std::collections::{BTreeMap, BTreeSet};
use crate::det::{HashMap, HashSet};

use super::pressure::{HALF_REG, Pressure, natural_loops};
use super::*;

const CLIFF_THRESHOLD: usize = 120 * HALF_REG;

fn is_immutable_host_cbv_handle(m: &Module, mut v: V) -> bool {
    let mut hops = 0usize;
    while let V::Inst(id) = v {
        if hops >= 4 {
            return false;
        }
        hops += 1;
        match &m.insts[id as usize].op {
            Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                "dx.op.annotateHandle" => {
                    let Some(&inner) = args.get(1) else {
                        return false;
                    };
                    v = inner;
                }
                "dx.op.createHandleFromBinding" => {
                    let Some(&V::Const(c)) = args.get(1) else {
                        return false;
                    };
                    let Const::Aggregate(fields) = &m.consts[c as usize].1 else {
                        return false;
                    };
                    // ResBind fields: [lower, upper, space, class].
                    // Class 2 == CBV; restrict strictly to invocation-immutable host spaces:
                    // space 0 (`cb0` root user data) and space 3 (host flat descriptor table).
                    let is_cbv = fields
                        .get(3)
                        .and_then(|&fc| m.int_k(V::Const(fc)))
                        .is_some_and(|(_, cls)| cls == 2);
                    let is_host_const_space = fields
                        .get(2)
                        .and_then(|&fc| m.int_k(V::Const(fc)))
                        .is_some_and(|(_, sp)| sp == 0 || sp == 3);
                    return is_cbv && is_host_const_space;
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

fn is_remat_cbv_load(m: &Module, id: u32) -> Option<u32> {
    let Op::Call(f, args) = &m.insts[id as usize].op else {
        return None;
    };
    if !m.funcs[*f as usize]
        .name
        .starts_with("dx.op.cbufferLoadLegacy.")
    {
        return None;
    }
    if args.len() < 3 || m.int_k(args[2]).is_none() {
        return None;
    }
    let V::Inst(h_id) = args[1] else {
        return None;
    };
    if !is_immutable_host_cbv_handle(m, V::Inst(h_id)) {
        return None;
    }
    Some(h_id)
}

fn is_single_op_const_offset(m: &Module, id: u32) -> Option<u32> {
    let inst = &m.insts[id as usize];
    m.int_bits(inst.ty)?;
    let Op::Bin(op, a, b) = &inst.op else {
        return None;
    };
    match (op, a, b) {
        (
            Bin::Add | Bin::Sub | Bin::Or | Bin::And | Bin::Shl | Bin::LShr,
            V::Inst(base),
            V::Const(_),
        ) => Some(*base),
        (Bin::Add | Bin::Or | Bin::And, V::Const(_), V::Inst(base)) => Some(*base),
        _ => None,
    }
}

fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    let mut steps = 0usize;
    let n = idom.len();
    while b < n && steps <= n {
        if b == a {
            return true;
        }
        let next = idom[b];
        if next == b || next == usize::MAX {
            break;
        }
        b = next;
        steps += 1;
    }
    false
}

/// Returns `true` if `use_b` can reach itself again along CFG edges without
/// revisiting `def_b` (blocks both deeper natural loops and irreducible cycles).
fn can_revisit_without(m: &Module, use_b: usize, def_b: usize) -> bool {
    let n = m.blocks.len();
    let mut seen = vec![false; n];
    let mut stack = Vec::new();
    for &s in successors(m.blocks[use_b].term).iter() {
        if s == use_b {
            return true;
        }
        if s != def_b && !seen[s] {
            seen[s] = true;
            stack.push(s);
        }
    }
    while let Some(cur) = stack.pop() {
        for &s in successors(m.blocks[cur].term).iter() {
            if s == use_b {
                return true;
            }
            if s != def_b && !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    false
}

impl Module {
    pub(crate) fn pass_w32_cbv_remat(&mut self) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let Some(p) = Pressure::new(self) else {
            return false;
        };
        if p.peak < CLIFF_THRESHOLD {
            return false;
        }

        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let loops = natural_loops(&p.tree);
        let loops_of: Vec<Vec<usize>> = (0..n_blocks)
            .map(|b| (0..loops.len()).filter(|&l| loops[l][b]).collect())
            .collect();
        let mut revisit_cache: HashMap<(usize, usize), bool> = HashMap::default();
        let mut safe_freq = |def_b: usize, use_b: usize| -> bool {
            if !loops_of[use_b]
                .iter()
                .all(|l| loops_of[def_b].binary_search(l).is_ok())
            {
                return false;
            }
            !*revisit_cache
                .entry((use_b, def_b))
                .or_insert_with(|| can_revisit_without(self, use_b, def_b))
        };

        // Track which values cross at least one hot block (peak >= CLIFF_THRESHOLD).
        let mut crosses_hot = vec![false; n_insts];
        for &b in &p.tree.order {
            if p.peaks[b] >= CLIFF_THRESHOLD {
                for &v in &p.live_in[b] {
                    if (v as usize) < n_insts {
                        crosses_hot[v as usize] = true;
                    }
                }
            }
        }

        // Track values referenced by any Op::Phi (so Class 2 never overlaps a PHI-kept original).
        let mut has_phi_use = vec![false; n_insts];
        for &b in &p.tree.order {
            for &phi_id in &self.blocks[b].phis {
                if let Op::Phi(ref inc) = self.insts[phi_id as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(u) = v
                            && (u as usize) < n_insts
                        {
                            has_phi_use[u as usize] = true;
                        }
                    }
                }
            }
        }

        // Collect per-block non-PHI uses: map (val_id, use_b) -> (first_pos, last_pos).
        let mut non_phi_use_pos: HashMap<(u32, usize), (usize, usize)> = HashMap::default();
        for &b in &p.tree.order {
            let term_pos = self.blocks[b].body.len();
            for (pos, &inst_id) in self.blocks[b].body.iter().enumerate() {
                for_each_operand(&self.insts[inst_id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && (u as usize) < n_insts
                    {
                        non_phi_use_pos
                            .entry((u, b))
                            .and_modify(|e| {
                                e.0 = e.0.min(pos);
                                e.1 = e.1.max(pos);
                            })
                            .or_insert((pos, pos));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = self.blocks[b].term
                && (u as usize) < n_insts
            {
                non_phi_use_pos
                    .entry((u, b))
                    .and_modify(|e| e.1 = e.1.max(term_pos))
                    .or_insert((usize::MAX, term_pos));
            }
        }

        // Helper: is `val_id` already live through position `pos` in `use_b` (so cloning at `pos`
        // does not extend `val_id`'s live range inside `use_b`)?
        let live_at_pos = |val_id: u32, use_b: usize, pos: usize| -> bool {
            let pt = if pos == usize::MAX {
                self.blocks[use_b].body.len()
            } else {
                pos + 1
            };
            p.spans[val_id as usize]
                .iter()
                .any(|(sb, r)| *sb == use_b && r.start <= pt && pt <= r.end)
        };

        // Index Class 1: immutable host CBV loads (`space0`/`space3`) and their Op::Extract children.
        let mut cbv_handle: HashMap<u32, u32> = HashMap::default();
        for id in 0..n_insts as u32 {
            if p.defs[id as usize] != usize::MAX
                && let Some(h_id) = is_remat_cbv_load(self, id)
            {
                cbv_handle.insert(id, h_id);
            }
        }

        // Plan Class 1 clones: (use_b, cb_id) -> (earliest_pos, BTreeSet<(extract_id, lane)>)
        let mut cbv_plans: BTreeMap<(usize, u32), (usize, BTreeSet<(u32, u32)>)> = BTreeMap::new();
        for id in 0..n_insts as u32 {
            let def_b = p.defs[id as usize];
            if def_b == usize::MAX || !crosses_hot[id as usize] {
                continue;
            }
            let Op::Extract(V::Inst(cb_id), lane) = self.insts[id as usize].op else {
                continue;
            };
            let Some(&h_id) = cbv_handle.get(&cb_id) else {
                continue;
            };
            let cb_def_b = p.defs[cb_id as usize];
            let h_def_b = p.defs[h_id as usize];
            if cb_def_b == usize::MAX || h_def_b == usize::MAX {
                continue;
            }
            for u in &p.uses[id as usize] {
                let use_b = u.block;
                if use_b == def_b || use_b == cb_def_b {
                    continue;
                }
                if !safe_freq(cb_def_b, use_b) {
                    continue;
                }
                if !dominates(&p.tree.idom, h_def_b, use_b) {
                    continue;
                }
                // Handle must already be live at use_b (or defined in block 0, zero-cost constant handle).
                if h_def_b != 0 && !p.live_in[use_b].contains(&h_id) {
                    continue;
                }
                let Some(&(first_pos, _)) = non_phi_use_pos.get(&(id, use_b)) else {
                    continue;
                };
                let entry = cbv_plans
                    .entry((use_b, cb_id))
                    .or_insert_with(|| (first_pos, BTreeSet::new()));
                entry.0 = entry.0.min(first_pos);
                entry.1.insert((id, lane));
            }
        }

        // Plan Class 2 clones: (use_b, bin_id) -> earliest_pos
        let mut bin_plans: BTreeMap<(usize, u32), usize> = BTreeMap::new();
        for id in 0..n_insts as u32 {
            let def_b = p.defs[id as usize];
            if def_b == usize::MAX || !crosses_hot[id as usize] || has_phi_use[id as usize] {
                continue;
            }
            let Some(base_id) = is_single_op_const_offset(self, id) else {
                continue;
            };
            let base_def_b = p.defs[base_id as usize];
            if base_def_b == usize::MAX {
                continue;
            }
            for u in &p.uses[id as usize] {
                let use_b = u.block;
                if use_b == def_b || !safe_freq(def_b, use_b) {
                    continue;
                }
                if !dominates(&p.tree.idom, base_def_b, use_b) {
                    continue;
                }
                let Some(&(first_pos, _)) = non_phi_use_pos.get(&(id, use_b)) else {
                    continue;
                };
                // Strict register reduction: base must ALREADY be live through first_pos in use_b!
                if !p.live_in[use_b].contains(&base_id) || !live_at_pos(base_id, use_b, first_pos) {
                    continue;
                }
                bin_plans
                    .entry((use_b, id))
                    .and_modify(|e| *e = (*e).min(first_pos))
                    .or_insert(first_pos);
            }
        }

        // Avoid cloning chained single-op offsets in the same block (keeps every clone 1-hop off root base).
        let planned_bins: HashSet<(usize, u32)> = bin_plans.keys().copied().collect();
        bin_plans.retain(|&(use_b, bin_id), _| {
            is_single_op_const_offset(self, bin_id)
                .is_none_or(|base_id| !planned_bins.contains(&(use_b, base_id)))
        });

        if cbv_plans.is_empty() && bin_plans.is_empty() {
            return false;
        }

        // Materialize clones per block, inserting immediately before earliest use position.
        // Also track each cloned extract's insert position so any cloned bin_inst in the same
        // block using that extract rewrites its operand cleanly (and keeps CBV insert <= bin pos).
        let mut inserts_by_blk: BTreeMap<usize, Vec<(usize, Vec<u32>)>> = BTreeMap::new();
        let mut rewrite_map: HashMap<(usize, u32), u32> = HashMap::default();
        let mut cbv_ext_pos: HashMap<(usize, u32), usize> = HashMap::default();

        for ((use_b, cb_id), (pos, extracts)) in cbv_plans {
            let cb_inst = self.insts[cb_id as usize].clone();
            let new_cb_id = self.insts.len() as u32;
            self.insts.push(cb_inst);
            let mut batch = vec![new_cb_id];
            for (ext_id, lane) in extracts {
                let ext_ty = self.insts[ext_id as usize].ty;
                let new_ext_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: ext_ty,
                    op: Op::Extract(V::Inst(new_cb_id), lane),
                });
                batch.push(new_ext_id);
                rewrite_map.insert((use_b, ext_id), new_ext_id);
                cbv_ext_pos.insert((use_b, ext_id), pos);
            }
            inserts_by_blk.entry(use_b).or_default().push((pos, batch));
        }

        for ((use_b, bin_id), pos) in bin_plans {
            let mut bin_inst = self.insts[bin_id as usize].clone();
            // Rewrite operand if it references a cloned CBV extract already inserted at <= pos.
            map_operands(&mut bin_inst.op, |v| {
                if let V::Inst(u) = v
                    && let Some(&rep) = rewrite_map.get(&(use_b, u))
                    && cbv_ext_pos.get(&(use_b, u)).is_some_and(|&ep| ep <= pos)
                {
                    V::Inst(rep)
                } else {
                    v
                }
            });
            let new_bin_id = self.insts.len() as u32;
            self.insts.push(bin_inst);
            rewrite_map.insert((use_b, bin_id), new_bin_id);
            inserts_by_blk
                .entry(use_b)
                .or_default()
                .push((pos, vec![new_bin_id]));
        }

        // Rewrite non-PHI uses in each touched block and splice cloned instructions in place.
        let mut touched_blks: HashSet<usize> = HashSet::default();
        for &(use_b, _) in rewrite_map.keys() {
            touched_blks.insert(use_b);
        }
        for use_b in touched_blks {
            let old_body = std::mem::take(&mut self.blocks[use_b].body);
            for &inst_id in &old_body {
                map_operands(&mut self.insts[inst_id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && let Some(&rep) = rewrite_map.get(&(use_b, u))
                    {
                        V::Inst(rep)
                    } else {
                        v
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), t, f)) = self.blocks[use_b].term
                && let Some(&rep) = rewrite_map.get(&(use_b, u))
            {
                self.blocks[use_b].term = Some(Term::CondBr(V::Inst(rep), t, f));
            }
            let mut by_pos: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            if let Some(groups) = inserts_by_blk.remove(&use_b) {
                for (pos, ids) in groups {
                    by_pos.entry(pos).or_default().extend(ids);
                }
            }
            let mut new_body = Vec::with_capacity(old_body.len() + 16);
            for (idx, inst_id) in old_body.into_iter().enumerate() {
                if let Some(pre_ids) = by_pos.remove(&idx) {
                    new_body.extend(pre_ids);
                }
                new_body.push(inst_id);
            }
            for (_, tail_ids) in by_pos {
                new_body.extend(tail_ids);
            }
            self.blocks[use_b].body = new_body;
        }

        let effects = self.effects();
        self.drop_dead_insts(&effects);
        true
    }
}
