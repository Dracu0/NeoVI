//! Zero-CPU-tax structural DXIL bitcode passes:
//! - [`Module::sink_t253_shifts`] (`W5-T253-BYPASS`): sinks unconditional `SLOT_SHIFTS` (`t253`)
//!   `rawBufferLoad` chains (`UMin` + `Shl` + `rawBufferLoad` + `Extract` + optional `Bitcast`)
//!   into a `CondBr(in_heap, join_bb, load_bb)` diamond so `BYTES_IN_HEAP` table views skip the
//!   `t253` load on the GPU with zero host CPU packing cost.
//! - [`Module::strip_dead_lds`] (`W5-RAYQUERY-DEAD-LDS`): strips provably unread/write-only
//!   `addrspace(3)` groupshared allocations and compacts sparse or high-offset leftover BVH-stack
//!   `lds` arrays while keeping `PSV0` shared-memory metadata synchronized.

use crate::det::{HashMap, HashSet};

use super::{
    Bin, Block, Cast, Const, Inst, MdDef, Module, Op, Term, TypeDef, V, for_each_operand,
    map_operands, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS};

impl Module {
    fn is_t253_raw_load(&self, inst_idx: u32) -> bool {
        let call = |v: V, expected: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == expected).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        if !name.starts_with("dx.op.rawBufferLoad.") {
            return false;
        }
        let Some(annotated) = args.get(1).and_then(|&h| call(h, "dx.op.annotateHandle")) else {
            return false;
        };
        let Some(made) = annotated
            .get(1)
            .and_then(|&h| call(h, "dx.op.createHandleFromBinding"))
        else {
            return false;
        };
        let Some(&V::Const(bind)) = made.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        field(0) == Some(u64::from(SLOT_SHIFTS))
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0)
    }

    /// Unwraps `shift_v` into `(cast_opt, ext_i, load_i)` when `shift_v` is `Extract(load_t253, 0)`
    /// or `Cast(Bitcast, Extract(load_t253, 0))`.
    fn match_t253_shift_chain(&self, shift_v: V) -> Option<(Option<u32>, u32, u32)> {
        let V::Inst(top_i) = shift_v else { return None };
        let (cast_opt, ext_i) = match self.insts[top_i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(e)) => (Some(top_i), e),
            _ => (None, top_i),
        };
        let Op::Extract(V::Inst(load_i), 0) = self.insts[ext_i as usize].op else {
            return None;
        };
        self.is_t253_raw_load(load_i)
            .then_some((cast_opt, ext_i, load_i))
    }

    fn structural_inst_use_counts(&self, reached: &[bool]) -> Vec<u32> {
        let mut counts = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        counts[u as usize] = counts[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                counts[c as usize] = counts[c as usize].saturating_add(1);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Inst(u)) = md {
                counts[*u as usize] = counts[*u as usize].saturating_add(1);
            }
        }
        counts
    }

    /// Sinks `SLOT_SHIFTS` (`t253`) `rawBufferLoad` calls feeding `Select(in_heap, offset, shift)`
    /// into a conditional `!in_heap` branch diamond (`W5-T253-BYPASS`).
    #[allow(dead_code)]
    pub(crate) fn sink_t253_shifts(&mut self) -> usize {
        let reached = self.reached();
        let mut use_counts = self.structural_inst_use_counts(&reached);
        let mut sunk = 0usize;

        let mut all_select_false_users = vec![true; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                match &self.insts[i as usize].op {
                    Op::Select(cond, t_val, f_val) => {
                        if let V::Inst(u) = *cond {
                            all_select_false_users[u as usize] = false;
                        }
                        if let V::Inst(u) = *t_val {
                            all_select_false_users[u as usize] = false;
                        }
                        if let V::Inst(u) = *f_val
                            && (*cond == V::Inst(u) || *t_val == V::Inst(u))
                        {
                            all_select_false_users[u as usize] = false;
                        }
                    }
                    op => {
                        for_each_operand(op, |v| {
                            if let V::Inst(u) = v {
                                all_select_false_users[u as usize] = false;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = blk.term {
                all_select_false_users[u as usize] = false;
            }
        }

        let orig_blocks = self.blocks.len();
        let mut to_remove_dead = HashSet::default();

        for start_b in 0..orig_blocks {
            if !reached[start_b] {
                continue;
            }
            let mut cur_b = start_b;
            loop {
                let mut split_target = None;
                for (pos, &inst_id) in self.blocks[cur_b].body.iter().enumerate() {
                    let Op::Select(in_heap, offset, shift_v) = self.insts[inst_id as usize].op
                    else {
                        continue;
                    };
                    let Some((cast_opt, ext_i, load_i)) = self.match_t253_shift_chain(shift_v)
                    else {
                        continue;
                    };
                    if use_counts[load_i as usize] != 1 {
                        continue;
                    }
                    let top_i = cast_opt.unwrap_or(ext_i);
                    let chain_single = cast_opt.is_none_or(|_| use_counts[ext_i as usize] == 1);
                    if !chain_single {
                        continue;
                    }
                    let prefix = &self.blocks[cur_b].body[..pos];
                    let single_local = use_counts[top_i as usize] == 1
                        && prefix.contains(&load_i)
                        && prefix.contains(&ext_i)
                        && cast_opt.is_none_or(|c| prefix.contains(&c));
                    let cloneable =
                        use_counts[top_i as usize] > 1 && all_select_false_users[top_i as usize];
                    if single_local || cloneable {
                        split_target = Some((
                            pos,
                            inst_id,
                            in_heap,
                            offset,
                            cast_opt,
                            ext_i,
                            load_i,
                            single_local,
                        ));
                        break;
                    }
                }

                let Some((pos, sel_i, in_heap, offset, cast_opt, ext_i, load_i, single_local)) =
                    split_target
                else {
                    break;
                };

                let load_bb = self.new_block();
                let join_bb = self.new_block();

                let (sunk_val, move_set) = if single_local {
                    let mut move_set = HashSet::from_iter([load_i, ext_i]);
                    if let Some(c) = cast_opt {
                        move_set.insert(c);
                    }
                    // Also sink single-use `byte = Shl(slot, 2)` and `slot = UMin(index, max)` in `cur_b`.
                    if let Op::Call(_, ref args) = self.insts[load_i as usize].op
                        && let Some(&V::Inst(byte_i)) = args.get(2)
                        && use_counts[byte_i as usize] == 1
                        && self.blocks[cur_b].body[..pos].contains(&byte_i)
                        && let Op::Bin(Bin::Shl, slot_v, _) = self.insts[byte_i as usize].op
                    {
                        move_set.insert(byte_i);
                        if let V::Inst(slot_i) = slot_v
                            && use_counts[slot_i as usize] == 1
                            && self.blocks[cur_b].body[..pos].contains(&slot_i)
                            && let Op::Call(f, _) = self.insts[slot_i as usize].op
                            && self.funcs[f as usize].name == "dx.op.binary.i32"
                        {
                            move_set.insert(slot_i);
                        }
                    }
                    let mut moved_in_order = Vec::with_capacity(move_set.len());
                    for &id in &self.blocks[cur_b].body[..pos] {
                        if move_set.contains(&id) {
                            moved_in_order.push(id);
                        }
                    }
                    self.blocks[load_bb].body = moved_in_order;
                    let top_i = cast_opt.unwrap_or(ext_i);
                    (V::Inst(top_i), move_set)
                } else {
                    let cloned_load = self.insts.len() as u32;
                    let load_inst = self.insts[load_i as usize].clone();
                    self.insts.push(load_inst);
                    let ext_ty = self.insts[ext_i as usize].ty;
                    let cloned_ext = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ext_ty,
                        op: Op::Extract(V::Inst(cloned_load), 0),
                    });
                    let mut body = vec![cloned_load, cloned_ext];
                    let out_v = if let Some(c_i) = cast_opt {
                        let c_ty = self.insts[c_i as usize].ty;
                        let cloned_cast = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: c_ty,
                            op: Op::Cast(Cast::Bitcast, V::Inst(cloned_ext)),
                        });
                        body.push(cloned_cast);
                        V::Inst(cloned_cast)
                    } else {
                        V::Inst(cloned_ext)
                    };
                    self.blocks[load_bb].body = body;
                    let top_i = cast_opt.unwrap_or(ext_i);
                    use_counts[top_i as usize] = use_counts[top_i as usize].saturating_sub(1);
                    if use_counts[top_i as usize] == 0 {
                        if let Some(c_i) = cast_opt {
                            to_remove_dead.insert(c_i);
                        }
                        to_remove_dead.insert(ext_i);
                        to_remove_dead.insert(load_i);
                    }
                    (out_v, HashSet::default())
                };

                self.blocks[load_bb].term = Some(Term::Br(join_bb));

                let tail_body = self.blocks[cur_b].body[pos + 1..].to_vec();
                self.blocks[cur_b].body.truncate(pos);
                if !move_set.is_empty() {
                    self.blocks[cur_b].body.retain(|id| !move_set.contains(id));
                }
                let old_term = self.blocks[cur_b].term.take();
                self.blocks[cur_b].term = Some(Term::CondBr(in_heap, join_bb, load_bb));

                self.insts[sel_i as usize].op = Op::Phi(vec![(offset, cur_b), (sunk_val, load_bb)]);
                self.blocks[join_bb] = Block {
                    phis: vec![sel_i],
                    body: tail_body,
                    term: old_term,
                };

                let succs: Vec<usize> = successors(old_term).iter().copied().collect();
                for succ in succs {
                    let phi_ids = self.blocks[succ].phis.clone();
                    for phi_id in phi_ids {
                        if let Op::Phi(ref mut incoming) = self.insts[phi_id as usize].op {
                            for pair in incoming.iter_mut() {
                                if pair.1 == cur_b {
                                    pair.1 = join_bb;
                                }
                            }
                        }
                    }
                }

                sunk += 1;
                cur_b = join_bb;
            }
        }

        if !to_remove_dead.is_empty() {
            for blk in &mut self.blocks {
                blk.body.retain(|id| !to_remove_dead.contains(id));
            }
        }
        sunk
    }

    /// Strips provably unread/write-only `addrspace(3)` (`lds`) globals and compacts constant or
    /// offset-bounded leftover BVH-stack `lds` arrays (`W5-RAYQUERY-DEAD-LDS`).
    /// Returns the updated `lds_dwords` count.
    pub(crate) fn strip_dead_lds(&mut self, current_lds_dwords: u32) -> u32 {
        let lds_globals: Vec<usize> = self
            .globals
            .iter()
            .enumerate()
            .filter_map(|(i, g)| (g.space == 3 && g.init.is_none()).then_some(i))
            .collect();
        let &[g_idx] = lds_globals.as_slice() else {
            return current_lds_dwords;
        };
        let arr_ty = self.globals[g_idx].ty;
        let TypeDef::Array(len, elem_ty) = self.types[arr_ty.0 as usize] else {
            return current_lds_dwords;
        };
        if len == 0 || self.types[elem_ty.0 as usize] != TypeDef::Int(32) {
            return current_lds_dwords;
        }

        let reached = self.reached();
        let g_val = V::Global(g_idx as u32);
        for md in &self.mds {
            if matches!(md, MdDef::Value(_, v) if *v == g_val) {
                return current_lds_dwords;
            }
        }

        let mut gep_indices: HashMap<u32, V> = HashMap::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let mut mentions_g = false;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    mentions_g |= v == g_val;
                });
                if !mentions_g {
                    continue;
                }
                match &self.insts[i as usize].op {
                    Op::Gep(ty, base, idxs)
                        if *ty == arr_ty
                            && *base == g_val
                            && idxs.len() == 2
                            && self.int_value(idxs[0]) == Some(0) =>
                    {
                        gep_indices.insert(i, idxs[1]);
                    }
                    _ => return current_lds_dwords,
                }
            }
        }

        let mut gep_reads: HashMap<u32, u32> = HashMap::default();
        let mut gep_writes: HashMap<u32, u32> = HashMap::default();
        let mut gep_atomics: HashMap<u32, u32> = HashMap::default();

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                let mut gep_operands = Vec::new();
                for_each_operand(op, |v| {
                    if let V::Inst(u) = v
                        && gep_indices.contains_key(&u)
                    {
                        gep_operands.push(u);
                    }
                });
                if gep_operands.is_empty() {
                    continue;
                }
                match op {
                    Op::Load(V::Inst(u)) if gep_operands.as_slice() == [*u] => {
                        *gep_reads.entry(*u).or_insert(0) += 1;
                    }
                    Op::Store(V::Inst(u), val)
                        if gep_operands.as_slice() == [*u]
                            && !matches!(val, V::Inst(vu) if gep_indices.contains_key(vu)) =>
                    {
                        *gep_writes.entry(*u).or_insert(0) += 1;
                    }
                    Op::AtomicRmw(_, V::Inst(u), val)
                        if gep_operands.as_slice() == [*u]
                            && !matches!(val, V::Inst(vu) if gep_indices.contains_key(vu)) =>
                    {
                        *gep_atomics.entry(*u).or_insert(0) += 1;
                    }
                    Op::CmpXchg(V::Inst(u), cmp_v, new_v)
                        if gep_operands.as_slice() == [*u]
                            && !matches!(cmp_v, V::Inst(vu) if gep_indices.contains_key(vu))
                            && !matches!(new_v, V::Inst(vu) if gep_indices.contains_key(vu)) =>
                    {
                        *gep_atomics.entry(*u).or_insert(0) += 1;
                    }
                    _ => return current_lds_dwords,
                }
            }
        }

        // Case 1: 100% unread / write-only LDS (zero loads and zero atomics).
        if gep_reads.is_empty() && gep_atomics.is_empty() {
            for (b, blk) in self.blocks.iter_mut().enumerate() {
                if reached[b] {
                    blk.body.retain(|&i| {
                        !matches!(self.insts[i as usize].op, Op::Store(V::Inst(u), _) if gep_indices.contains_key(&u))
                    });
                }
            }
            self.drop_dead();
            self.drop_unused_globals_all();
            return 0;
        }

        let mut active_geps: Vec<(u32, V)> = gep_indices
            .iter()
            .filter(|&(u, _)| {
                gep_reads.contains_key(u)
                    || gep_writes.contains_key(u)
                    || gep_atomics.contains_key(u)
            })
            .map(|(&u, &idx_v)| (u, idx_v))
            .collect();
        active_geps.sort_unstable_by_key(|&(u, _)| u);

        // Case 2: Every active GEP uses a compile-time constant index in `0..len`.
        let all_const = active_geps.iter().all(|&(_, idx_v)| {
            self.int_value(idx_v)
                .is_some_and(|k| k >= 0 && (k as u64) < u64::from(len))
        });
        if all_const {
            let mut read_or_atomic_consts = HashSet::default();
            for &(u, idx_v) in &active_geps {
                if gep_reads.contains_key(&u) || gep_atomics.contains_key(&u) {
                    let k = self.int_value(idx_v).unwrap() as u32;
                    read_or_atomic_consts.insert(k);
                }
            }
            let dead_write_geps: HashSet<u32> = active_geps
                .iter()
                .filter_map(|&(u, idx_v)| {
                    let k = self.int_value(idx_v).unwrap() as u32;
                    (!read_or_atomic_consts.contains(&k)).then_some(u)
                })
                .collect();
            if !dead_write_geps.is_empty() {
                for (b, blk) in self.blocks.iter_mut().enumerate() {
                    if reached[b] {
                        blk.body.retain(|&i| {
                            !matches!(self.insts[i as usize].op, Op::Store(V::Inst(u), _) if dead_write_geps.contains(&u))
                        });
                    }
                }
            }
            let mut live_ks: Vec<u32> = read_or_atomic_consts.into_iter().collect();
            live_ks.sort_unstable();
            if live_ks.is_empty() {
                self.drop_dead();
                self.drop_unused_globals_all();
                return 0;
            }
            let new_len = live_ks.len() as u32;
            if new_len < len {
                let new_arr = self.array(new_len, elem_ty);
                let new_ptr = self.ptr_in(new_arr, 3);
                self.globals[g_idx].ty = new_arr;
                self.globals[g_idx].ptr = new_ptr;
                let zero = self.i32(0);
                for &(u, idx_v) in &active_geps {
                    if dead_write_geps.contains(&u) {
                        continue;
                    }
                    let old_k = self.int_value(idx_v).unwrap() as u32;
                    let mapped = live_ks.binary_search(&old_k).unwrap() as u32;
                    let mapped_v = self.i32(mapped);
                    self.insts[u as usize].op = Op::Gep(new_arr, g_val, vec![zero, mapped_v]);
                }
                self.drop_dead();
                return new_len;
            }
            if !dead_write_geps.is_empty() {
                self.drop_dead();
            }
            return current_lds_dwords;
        }

        // Case 3: Interval-bounded dynamic indices `[min_lo ..= max_hi]`.
        let mut memo = HashMap::default();
        let mut min_lo = u32::MAX;
        let mut max_hi = 0u32;
        for &(_, idx_v) in &active_geps {
            let (lo, hi) = self.u32_bounds(idx_v, &mut memo);
            min_lo = min_lo.min(lo);
            max_hi = max_hi.max(hi);
        }
        max_hi = max_hi.min(len - 1);
        if min_lo <= max_hi && (min_lo > 0 || max_hi + 1 < len) {
            let new_len = max_hi - min_lo + 1;
            let new_arr = self.array(new_len, elem_ty);
            let new_ptr = self.ptr_in(new_arr, 3);
            self.globals[g_idx].ty = new_arr;
            self.globals[g_idx].ptr = new_ptr;
            let zero = self.i32(0);
            let i32_ty = self.int(32);
            let base_v = (min_lo > 0).then(|| self.i32(min_lo));
            let active_map: HashMap<u32, V> = active_geps.into_iter().collect();

            for (b, is_reached) in reached.iter().copied().enumerate() {
                if !is_reached {
                    continue;
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    if let Some(&idx_v) = active_map.get(&i) {
                        let shifted = if let Some(bv) = base_v {
                            if let Some(k) = self.int_value(idx_v) {
                                self.i32((k as u32).wrapping_sub(min_lo))
                            } else {
                                let sub_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i32_ty,
                                    op: Op::Bin(Bin::Sub, idx_v, bv),
                                });
                                new_body.push(sub_id);
                                V::Inst(sub_id)
                            }
                        } else {
                            idx_v
                        };
                        self.insts[i as usize].op = Op::Gep(new_arr, g_val, vec![zero, shifted]);
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
            self.drop_dead();
            return new_len;
        }

        current_lds_dwords
    }

    fn u32_bounds_children(&self, i: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut push_v = |v: V| {
            if let V::Inst(c) = v { out.push(c); }
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::And | Bin::Or, a, b) => { push_v(*a); push_v(*b); }
            Op::Bin(Bin::LShr | Bin::Shl, a, _) => push_v(*a),
            Op::Select(_, t_v, f_v) => { push_v(*t_v); push_v(*f_v); }
            Op::Phi(args) if !args.is_empty() => {
                for &(av, _) in args { push_v(av); }
            }
            Op::Call(f, args) => {
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && matches!(args.first().and_then(|&op| self.int_value(op)), Some(39 | 40))
                    && args.len() >= 3
                {
                    push_v(args[1]);
                    push_v(args[2]);
                }
            }
            _ => {}
        }
        out
    }

    fn eval_u32_bounds(&self, i: u32, memo: &HashMap<V, (u32, u32)>) -> (u32, u32) {
        let vb = |v: V| -> (u32, u32) {
            memo.get(&v).copied().or_else(|| self.int_value(v).map(|k| (k as u32, k as u32))).unwrap_or((0, u32::MAX))
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                let ((alo, ahi), (blo, bhi)) = (vb(*a), vb(*b));
                match (alo.checked_add(blo), ahi.checked_add(bhi)) {
                    (Some(lo), Some(hi)) => (lo, hi),
                    _ => (0, u32::MAX),
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                let (alo, ahi) = vb(*a);
                if let Some(sh) = self.int_value(*b).map(|x| (x as u32) & 31) {
                    (alo >> sh, ahi >> sh)
                } else { (0, ahi) }
            }
            Op::Bin(Bin::Shl, a, b) => {
                let (alo, ahi) = vb(*a);
                if let Some(sh) = self.int_value(*b).map(|x| (x as u32) & 31) {
                    if sh == 0 || (ahi >> (32 - sh)) == 0 { (alo << sh, ahi << sh) } else { (0, u32::MAX) }
                } else { (0, u32::MAX) }
            }
            Op::Bin(Bin::And, a, b) => (0, vb(*a).1.min(vb(*b).1)),
            Op::Bin(Bin::Or, a, b) => {
                let ((alo, ahi), (blo, bhi)) = (vb(*a), vb(*b));
                let m = ahi.max(bhi);
                (alo.max(blo), if m == 0 { 0 } else { u32::MAX >> m.leading_zeros() })
            }
            Op::Select(_, t_v, f_v) => {
                let ((tlo, thi), (flo, fhi)) = (vb(*t_v), vb(*f_v));
                (tlo.min(flo), thi.max(fhi))
            }
            Op::Phi(args) if !args.is_empty() => {
                args.iter().fold((u32::MAX, 0u32), |(lo, hi), &(av, _)| {
                    let (alo, ahi) = vb(av);
                    (lo.min(alo), hi.max(ahi))
                })
            }
            Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                "dx.op.waveGetLaneIndex" => (0, 63),
                "dx.op.flattenedThreadIdInGroup.i32" => (0, 1023),
                "dx.op.unaryBits.i32" if args.first().and_then(|&op| self.int_value(op)) == Some(31) => (0, 32),
                "dx.op.binary.i32" if args.len() >= 3 => match args.first().and_then(|&op| self.int_value(op)) {
                    Some(39) => { let ((alo, ahi), (blo, bhi)) = (vb(args[1]), vb(args[2])); (alo.max(blo), ahi.max(bhi)) }
                    Some(40) => { let ((alo, ahi), (blo, bhi)) = (vb(args[1]), vb(args[2])); (alo.min(blo), ahi.min(bhi)) }
                    _ => (0, u32::MAX),
                },
                _ => (0, u32::MAX),
            },
            _ => (0, u32::MAX),
        }
    }

    fn u32_bounds(&self, v: V, memo: &mut HashMap<V, (u32, u32)>) -> (u32, u32) {
        if let Some(&b) = memo.get(&v) { return b; }
        if let Some(k) = self.int_value(v) { return (k as u32, k as u32); }
        let V::Inst(root) = v else { return (0, u32::MAX); };
        let (mut index, mut lowlink, mut next_idx) = (HashMap::default(), HashMap::default(), 0usize);
        let (mut scc_stack, mut on_stack, mut dfs) = (Vec::new(), HashSet::default(), Vec::new());
        index.insert(root, next_idx); lowlink.insert(root, next_idx); next_idx += 1;
        scc_stack.push(root); on_stack.insert(root);
        dfs.push((root, self.u32_bounds_children(root), 0usize));
        while let Some(frame) = dfs.last_mut() {
            let u = frame.0;
            if frame.2 < frame.1.len() {
                let w = frame.1[frame.2];
                frame.2 += 1;
                if memo.contains_key(&V::Inst(w)) { continue; }
                if !index.contains_key(&w) {
                    index.insert(w, next_idx); lowlink.insert(w, next_idx); next_idx += 1;
                    scc_stack.push(w); on_stack.insert(w);
                    dfs.push((w, self.u32_bounds_children(w), 0));
                } else if on_stack.contains(&w) {
                    let lw = lowlink[&u].min(index[&w]);
                    lowlink.insert(u, lw);
                }
            } else {
                let (u, children, _) = dfs.pop().unwrap();
                if let Some(parent) = dfs.last() {
                    let lp = lowlink[&parent.0].min(lowlink[&u]);
                    lowlink.insert(parent.0, lp);
                }
                if lowlink[&u] == index[&u] {
                    let mut scc = Vec::new();
                    while let Some(m) = scc_stack.pop() {
                        on_stack.remove(&m);
                        scc.push(m);
                        if m == u { break; }
                    }
                    if scc.len() == 1 && !children.contains(&u) {
                        let b = self.eval_u32_bounds(u, memo);
                        memo.insert(V::Inst(u), b);
                    } else {
                        for &m in &scc { memo.insert(V::Inst(m), (0, u32::MAX)); }
                        for _ in 0..2 {
                            for &m in &scc {
                                let b = self.eval_u32_bounds(m, memo);
                                memo.insert(V::Inst(m), b);
                            }
                        }
                    }
                }
            }
        }
        memo.get(&v).copied().unwrap_or((0, u32::MAX))
    }

    /// Removes any global variable (including unreferenced `addrspace(3)` shared memory)
    /// that has zero remaining uses in instructions or metadata.
    fn drop_unused_globals_all(&mut self) {
        let mut used = vec![false; self.globals.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: &mut V| {
            if let V::Global(g) = *v
                && used[g as usize]
            {
                *v = V::Global(new[g as usize]);
            }
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                renumber(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Rmw, Term};
    use crate::emit::shader::Shader;

    #[test]
    fn strip_dead_lds_handles_write_only_sparse_const_and_bounded_dynamic_arrays() {
        // 1. Write-only [512 x i32] -> 0 dwords
        let mut s1 = Shader::new(false);
        s1.threads = Some([64, 1, 1]);
        s1.lds_dwords = 512;
        let e = s1.entry;
        let lds = s1.lds();
        let idx = s1.m.i32(17);
        let val = s1.m.i32(0xffff_ffff);
        let ptr = s1.m.element(e, lds, idx);
        s1.m.store(e, ptr, val);
        s1.m.terminate(e, Term::Ret);
        assert_eq!(s1.m.strip_dead_lds(s1.lds_dwords), 0);
        assert!(s1.m.globals.is_empty());

        // 2. Sparse constant indices [1024] and [1154] in [1155 x i32] -> 2 dwords
        let mut s2 = Shader::new(false);
        s2.threads = Some([64, 1, 1]);
        s2.lds_dwords = 1155;
        let e2 = s2.entry;
        let lds2 = s2.lds();
        let c1024 = s2.m.i32(1024);
        let c1154 = s2.m.i32(1154);
        let c5 = s2.m.i32(5);
        let dead_k = s2.m.i32(7);
        let p_dead = s2.m.element(e2, lds2, dead_k);
        s2.m.store(e2, p_dead, val);
        let p1024 = s2.m.element(e2, lds2, c1024);
        s2.m.store(e2, p1024, c5);
        let r1024 = s2.m.load(e2, p1024);
        let p1154 = s2.m.element(e2, lds2, c1154);
        let r1154 = s2.m.atomic(e2, Rmw::Add, p1154, r1024);
        let uav = s2.root_uav_handle(0);
        let z = s2.m.i32(0);
        let u = s2.m.undef(s2.t.i32);
        let m1 = s2.m.i8(1);
        let rf = s2.m.cast(e2, super::Cast::Bitcast, r1154, s2.t.f32);
        s2.op(
            e2,
            "bufferStore.f32",
            Attr::NoUnwind,
            s2.t.void,
            69,
            &[uav, z, u, rf, rf, rf, rf, m1],
        );
        s2.m.terminate(e2, Term::Ret);
        assert_eq!(s2.m.strip_dead_lds(s2.lds_dwords), 2);

        // 3. Interval-bounded dynamic indices 1024..=1026 in [1027 x i32] -> 3 dwords
        let mut s3 = Shader::new(false);
        s3.threads = Some([64, 1, 1]);
        s3.lds_dwords = 1027;
        let e3 = s3.entry;
        let lds3 = s3.lds();
        let lane = s3.op(e3, "waveGetLaneIndex", Attr::ReadNone, s3.t.i32, 4, &[]);
        let five = s3.m.i32(5);
        let half = s3.m.bin(e3, Bin::LShr, lane, five);
        let base1024 = s3.m.i32(1024);
        let dyn_idx = s3.m.bin(e3, Bin::Add, base1024, half);
        let p_dyn = s3.m.element(e3, lds3, dyn_idx);
        s3.m.store(e3, p_dyn, lane);
        let c1026 = s3.m.i32(1026);
        let p1026 = s3.m.element(e3, lds3, c1026);
        let loaded = s3.m.load(e3, p_dyn);
        let _ = s3.m.atomic(e3, Rmw::Add, p1026, loaded);
        s3.m.terminate(e3, Term::Ret);
        assert_eq!(s3.m.strip_dead_lds(s3.lds_dwords), 3);
    }

    #[test]
    fn u32_bounds_or_is_sound_on_non_disjoint_and_non_mask_intervals() {
        // B2 regression:
        // 1) a in 0..=4 (`(lane & 3) + 1` in 1..=4), b = 4 => `a | b` reaches `3 | 4 = 7` -> `[4 x i32]` (`404..=407`), NOT `[1 x i32]`.
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.lds_dwords = 512;
        let e = s.entry;
        let lds = s.lds();
        let lane = s.op(e, "waveGetLaneIndex", Attr::ReadNone, s.t.i32, 4, &[]);
        let c3 = s.m.i32(3);
        let c1 = s.m.i32(1);
        let c4 = s.m.i32(4);
        let c400 = s.m.i32(400);
        let masked = s.m.bin(e, Bin::And, lane, c3);
        let a = s.m.bin(e, Bin::Add, masked, c1);
        let ored = s.m.bin(e, Bin::Or, a, c4);
        let idx = s.m.bin(e, Bin::Add, ored, c400);
        let ptr = s.m.element(e, lds, idx);
        s.m.store(e, ptr, lane);
        let _ = s.m.load(e, ptr);
        s.m.terminate(e, Term::Ret);
        assert_eq!(s.m.strip_dead_lds(s.lds_dwords), 4);

        // 2) a <= 8, b <= 8 via UMin(tid, 8) | UMin(lane, 8) => hi == 15 -> 16 dwords (0..=15), NOT 9!
        let mut s2 = Shader::new(false);
        s2.threads = Some([64, 1, 1]);
        s2.lds_dwords = 512;
        let e2 = s2.entry;
        let lds2 = s2.lds();
        let tid = s2.op(
            e2,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s2.t.i32,
            96,
            &[],
        );
        let lane2 = s2.op(e2, "waveGetLaneIndex", Attr::ReadNone, s2.t.i32, 4, &[]);
        let c8 = s2.m.i32(8);
        let a8 = s2.op(e2, "binary.i32", Attr::ReadNone, s2.t.i32, 40, &[tid, c8]);
        let b8 = s2.op(e2, "binary.i32", Attr::ReadNone, s2.t.i32, 40, &[lane2, c8]);
        let or15 = s2.m.bin(e2, Bin::Or, a8, b8);
        let p2 = s2.m.element(e2, lds2, or15);
        s2.m.store(e2, p2, tid);
        let _ = s2.m.load(e2, p2);
        s2.m.terminate(e2, Term::Ret);
        assert_eq!(s2.m.strip_dead_lds(s2.lds_dwords), 16);

        // 3) UMin(tid, 100) | 32 at offset +200 => min_lo = 232, max_hi = 327 -> 96 dwords, NOT 69!
        let mut s3 = Shader::new(false);
        s3.threads = Some([128, 1, 1]);
        s3.lds_dwords = 512;
        let e3 = s3.entry;
        let lds3 = s3.lds();
        let tid3 = s3.op(
            e3,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s3.t.i32,
            96,
            &[],
        );
        let c100 = s3.m.i32(100);
        let c32 = s3.m.i32(32);
        let c200 = s3.m.i32(200);
        let u100 = s3.op(
            e3,
            "binary.i32",
            Attr::ReadNone,
            s3.t.i32,
            40,
            &[tid3, c100],
        );
        let or127 = s3.m.bin(e3, Bin::Or, u100, c32);
        let idx3 = s3.m.bin(e3, Bin::Add, or127, c200);
        let p3 = s3.m.element(e3, lds3, idx3);
        s3.m.store(e3, p3, tid3);
        let _ = s3.m.load(e3, p3);
        s3.m.terminate(e3, Term::Ret);
        assert_eq!(s3.m.strip_dead_lds(s3.lds_dwords), 96);
    }
}

#[cfg(test)]
mod u32_bounds_perf_tests {
    use super::super::{Attr, Bin, Term, pred};
    use crate::emit::shader::Shader;
    use std::time::Instant;

    #[test]
    fn u32_bounds_handles_deep_shared_select_and_phi_dags_in_linear_time() {
        let mut s_sel = Shader::new(false);
        s_sel.threads = Some([64, 1, 1]);
        s_sel.lds_dwords = 512;
        let e = s_sel.entry;
        let lds = s_sel.lds();
        let (c1, c0) = (s_sel.m.i32(1), s_sel.m.i32(0));
        let lane = s_sel.op(e, "waveGetLaneIndex", Attr::ReadNone, s_sel.t.i32, 4, &[]);
        let cond = s_sel.m.cmp(e, pred::EQ, lane, c0);
        let mut cur = c0;
        for _ in 0..40 {
            let plus = s_sel.m.bin(e, Bin::Add, cur, c1);
            cur = s_sel.m.select(e, cond, plus, cur);
        }
        let ptr = s_sel.m.element(e, lds, cur);
        s_sel.m.store(e, ptr, lane);
        let _ = s_sel.m.load(e, ptr);
        s_sel.m.terminate(e, Term::Ret);
        let t0 = Instant::now();
        assert_eq!(s_sel.m.strip_dead_lds(s_sel.lds_dwords), 41);
        assert!(t0.elapsed().as_millis() < 200, "depth-40 Select DAG took {:?}", t0.elapsed());

        let mut s_phi = Shader::new(false);
        s_phi.threads = Some([64, 1, 1]);
        s_phi.lds_dwords = 512;
        let e2 = s_phi.entry;
        let lds2 = s_phi.lds();
        let (one2, zero2) = (s_phi.m.i32(1), s_phi.m.i32(0));
        let lane2 = s_phi.op(e2, "waveGetLaneIndex", Attr::ReadNone, s_phi.t.i32, 4, &[]);
        let cond2 = s_phi.m.cmp(e2, pred::EQ, lane2, zero2);
        let (mut cur_blk, mut cur_val) = (e2, zero2);
        for _ in 0..40 {
            let then_b = s_phi.m.new_block();
            let join_b = s_phi.m.new_block();
            s_phi.m.terminate(cur_blk, Term::CondBr(cond2, then_b, join_b));
            let inc = s_phi.m.bin(then_b, Bin::Add, cur_val, one2);
            s_phi.m.terminate(then_b, Term::Br(join_b));
            let phi_v = s_phi.m.phi(join_b, s_phi.t.i32);
            s_phi.m.set_phi(phi_v, vec![(cur_val, cur_blk), (inc, then_b)]);
            cur_blk = join_b;
            cur_val = phi_v;
        }
        let ptr2 = s_phi.m.element(cur_blk, lds2, cur_val);
        s_phi.m.store(cur_blk, ptr2, lane2);
        let _ = s_phi.m.load(cur_blk, ptr2);
        s_phi.m.terminate(cur_blk, Term::Ret);
        let t1 = Instant::now();
        assert_eq!(s_phi.m.strip_dead_lds(s_phi.lds_dwords), 41);
        assert!(t1.elapsed().as_millis() < 200, "depth-40 Phi DAG took {:?}", t1.elapsed());
    }
}
