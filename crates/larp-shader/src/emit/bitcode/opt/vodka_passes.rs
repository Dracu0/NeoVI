//! Exact DXIL optimization passes ported from `vodka` (`dc1f203`):
//! - `simplify_integer`: unsigned address range analysis (`unsigned_max`,
//!   `add_cannot_wrap`, `low_bits_zero`) eliminating redundant `UMin`/`UMax`,
//!   wrap compares, redundant bitmasks, and cast chains.
//! - `remove_guarded_selects`: backward demand propagation across pure lane-local
//!   ALU to eliminate redundant per-lane register `Op::Select`s.
//! - `retype_float_joins`: retypes connected components of `i32` `Op::Phi` and
//!   `Op::Select` whose inputs are float bits and external uses bitcast to `f32`.

use super::{
    Bin, Cast, Const, Module, Op, Term, TypeDef, V, for_each_operand, map_operands, resolve,
};

impl Module {
    fn binary_i32_args(&self, op: &Op, code: u64) -> Option<(V, V)> {
        let Op::Call(f, args) = op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.binary.i32"
            && let &[c, a, b] = args.as_slice()
            && self.int_k(c) == Some((32, code))
        {
            Some((a, b))
        } else {
            None
        }
    }

    fn umin_limit_of(&self, op: &Op) -> Option<(V, u64)> {
        let (a, b) = self.binary_i32_args(op, 40)?;
        if let Some((_, k)) = self.int_k(b) {
            Some((a, k))
        } else if let Some((_, k)) = self.int_k(a) {
            Some((b, k))
        } else {
            None
        }
    }

    /// A conservative unsigned upper bound for integer address expressions.
    /// Epoch-3 Lever #4: Retypes connected components of `i32` `Op::Phi` and `Op::Select`
    /// whose inputs are low-16-bit half patterns (`zext(bitcast(h: half to i16) to i32)`
    /// or `u16` constants/undef) and whose external uses unpack back to `half` via
    /// `trunc(v to i16)` (optionally after `and(v, 0xFFFF)`) -> `bitcast(-> half)`.
    pub(super) fn retype_half_joins(&mut self) -> bool {
        let Some(half_ty) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Half)
            .map(|i| super::Ty(i as u32))
        else {
            return false;
        };
        let Some(i16t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(16))
            .map(|i| super::Ty(i as u32))
        else {
            return false;
        };
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| super::Ty(i as u32))
        else {
            return false;
        };
        let joins: Vec<u32> = self
            .blocks
            .iter()
            .flat_map(|b| b.phis.iter().chain(&b.body).copied())
            .filter(|&i| {
                let inst = &self.insts[i as usize];
                inst.ty == i32t && matches!(inst.op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        if joins.is_empty() {
            return false;
        }
        let mut index = vec![None; self.insts.len()];
        for (n, &i) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        let extract_half_in = |v: V| -> Option<V> {
            let V::Inst(zi) = v else { return None };
            let Op::Cast(Cast::ZExt, bits_v) = self.insts[zi as usize].op else {
                return None;
            };
            let V::Inst(bi) = bits_v else { return None };
            let Op::Cast(Cast::Bitcast, h_v) = self.insts[bi as usize].op else {
                return None;
            };
            (self.type_of(h_v) == half_ty).then_some(h_v)
        };
        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &i) in joins.iter().enumerate() {
            let mut input = |v: V| {
                if let Some(m) = join_index(v) {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                } else if matches!(v, V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                    || matches!(self.consts[ci as usize].1, Const::Int(k) if (k as u64 & !0xFFFF) == 0))
                {
                    // Constant u16 bits or undef convert losslessly to half.
                } else if extract_half_in(v).is_some() {
                    // Already `zext(bitcast(h: half -> i16) -> i32)`.
                } else {
                    blocked[n] = true;
                }
            };
            match &self.insts[i as usize].op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(v, _)| input(v)),
                &Op::Select(_, a, b) => {
                    input(a);
                    input(b);
                }
                _ => unreachable!(),
            }
        }
        // Identify external uses that strictly consume low-16 bits as `trunc(v -> i16)` -> `bitcast(-> half)`,
        // or `and(v, 0xFFFF)` feeding only `trunc(-> i16)`.
        let mut trunc_casts: Vec<(u32, usize)> = Vec::new();
        let mut and_set = vec![None; self.insts.len()];
        for b in &self.blocks {
            for &i in &b.body {
                let inst = &self.insts[i as usize];
                if let Op::Bin(Bin::And, a, b_op) = inst.op
                    && inst.ty == i32t
                {
                    if self.int_k(b_op) == Some((32, 0xFFFF))
                        && let Some(n) = join_index(a)
                    {
                        and_set[i as usize] = Some(n);
                    } else if self.int_k(a) == Some((32, 0xFFFF))
                        && let Some(n) = join_index(b_op)
                    {
                        and_set[i as usize] = Some(n);
                    }
                }
            }
        }
        let mut block_use = |v: V| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
            if let V::Inst(ai) = v
                && let Some(n) = and_set[ai as usize]
            {
                blocked[n] = true;
            }
        };
        let mut trunc_to_join = vec![None; self.insts.len()];
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                let inst = &self.insts[i as usize];
                if let Op::Cast(Cast::Trunc, v) = inst.op
                    && inst.ty == i16t
                {
                    if let Some(n) = join_index(v) {
                        trunc_to_join[i as usize] = Some(n);
                        trunc_casts.push((i, n));
                        continue;
                    }
                    if let V::Inst(ai) = v
                        && let Some(n) = and_set[ai as usize]
                    {
                        trunc_to_join[i as usize] = Some(n);
                        trunc_casts.push((i, n));
                        continue;
                    }
                }
                if and_set[i as usize].is_some() {
                    continue;
                }
                if index[i as usize].is_none() {
                    for_each_operand(&inst.op, &mut block_use);
                } else {
                    // P1 fix: even when `i` is itself another join (PHI/Select), any operand that
                    // is an `and_set` mask escapes as an integer and must block retyping `n`.
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(ai) = v && and_set[ai as usize].is_some() {
                            block_use(v);
                        }
                    });
                    if let Op::Select(c, _, _) = inst.op {
                        block_use(c);
                    }
                }
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                block_use(c);
            }
        }
        // Only allow trunc_casts whose uses are `bitcast(-> half)` (or rewrite trunc to `bitcast(h -> i16)` directly!).
        // Even better: since `Op::Cast(Cast::Trunc, join)` has type `i16`, rewriting it to
        // `Op::Cast(Cast::Bitcast, join_half)` ALSO has type `i16`, preserving ALL downstream i16 uses
        // while letting `FOLD` immediately collapse `bitcast(bitcast(h -> i16) -> half) -> h`!
        let mut seen = vec![false; joins.len()];
        let mut retype = vec![false; joins.len()];
        let mut any = false;
        for start in 0..joins.len() {
            if seen[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut stack = vec![start];
            seen[start] = true;
            let mut ok = true;
            while let Some(u) = stack.pop() {
                comp.push(u);
                if blocked[u] {
                    ok = false;
                }
                for &w in &neighbors[u] {
                    if !seen[w] {
                        seen[w] = true;
                        stack.push(w);
                    }
                }
            }
            if ok && comp.iter().any(|&u| trunc_casts.iter().any(|&(_, n)| n == u)) {
                for u in comp {
                    retype[u] = true;
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        let convert_in = |m: &mut Self, v: V| -> V {
            if let Some(m_idx) = match v {
                V::Inst(id) => index[id as usize],
                _ => None,
            } && retype[m_idx]
            {
                return v;
            }
            if let V::Const(ci) = v {
                return match m.consts[ci as usize].1 {
                    Const::Undef => m.undef(half_ty),
                    Const::Int(k) => m.f16((k as u64 & 0xFFFF) as u16),
                    _ => unreachable!(),
                };
            }
            let V::Inst(zi) = v else { unreachable!() };
            let Op::Cast(Cast::ZExt, V::Inst(bi)) = m.insts[zi as usize].op else {
                unreachable!()
            };
            let Op::Cast(Cast::Bitcast, h_v) = m.insts[bi as usize].op else {
                unreachable!()
            };
            h_v
        };
        for (n, &i) in joins.iter().enumerate() {
            if !retype[n] {
                continue;
            }
            self.insts[i as usize].ty = half_ty;
            match self.insts[i as usize].op.clone() {
                Op::Phi(inc) => {
                    let new_inc: Vec<(V, usize)> =
                        inc.into_iter().map(|(v, b)| (convert_in(self, v), b)).collect();
                    self.insts[i as usize].op = Op::Phi(new_inc);
                }
                Op::Select(c, a, b) => {
                    let na = convert_in(self, a);
                    let nb = convert_in(self, b);
                    self.insts[i as usize].op = Op::Select(c, na, nb);
                }
                _ => unreachable!(),
            }
        }
        for (ti, n) in trunc_casts {
            if retype[n] {
                let join_v = V::Inst(joins[n]);
                self.insts[ti as usize].op = Op::Cast(Cast::Bitcast, join_v);
            }
        }
        // Every remaining mask use would have blocked its connected component.
        // Remove the dead i32 operations before verification sees half operands.
        for block in &mut self.blocks {
            block.body.retain(|&i| !and_set[i as usize].is_some_and(|n| retype[n]));
        }
        true
    }

    /// Epoch-3 Lever #10: Monotone `hi: Vec<u32>` unsigned range lattice seeded with
    /// `threadIdInGroup` / `flattenedThreadIdInGroup` (`<= threads - 1`), `waveGetLaneIndex` (`<= 31`),
    /// `Ubfe`, `And`, `LShr`, `UMin`, and `ZExt`, stripping provably redundant `UMin(x, K)` clamps
    /// (including `0x7FFF_FFC0` / `CONSTANTS_REACH` buffer address clamps) when `hi[x] <= K`.
    pub(super) fn strip_redundant_u32_clamps(&mut self, ctx: &super::OptContext) -> bool {
        if !crate::emit::e3_uniform_viewid_enabled() || self.blocks.is_empty() {
            return false;
        }
        let n = self.insts.len();
        let reached = self.reached();
        let tree = self.dominator_tree();
        let mut hi = vec![u32::MAX; n];
        let val_hi = |m: &Self, v: V, hi: &[u32]| -> u32 {
            if let Some((_, k)) = m.int_k(v) {
                return (k & 0xFFFF_FFFF) as u32;
            }
            match v {
                V::Inst(i) => hi[i as usize],
                _ => u32::MAX,
            }
        };
        let thread_prod: Option<u32> = ctx
            .threads
            .map(|[x, y, z]| x.saturating_mul(y).saturating_mul(z).saturating_sub(1));
        for _ in 0..8 {
            let mut changed = false;
            for &b in &tree.order {
                if !reached[b] {
                    continue;
                }
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let idx = i as usize;
                    let ty_bits = match self.int_bits(self.insts[idx].ty) {
                        Some(bits) if bits > 0 && bits <= 32 => bits,
                        _ => continue,
                    };
                    let ty_max = if ty_bits == 32 { u32::MAX } else { (1u32 << ty_bits) - 1 };
                    let next = match &self.insts[idx].op {
                        Op::Bin(Bin::And, a, b_op) => {
                            val_hi(self, *a, &hi).min(val_hi(self, *b_op, &hi))
                        }
                        Op::Bin(Bin::Or | Bin::Xor, a, b_op) => {
                            let mask_up = |x: u32| {
                                if x == 0 {
                                    0
                                } else {
                                    u32::MAX >> x.leading_zeros()
                                }
                            };
                            mask_up(val_hi(self, *a, &hi)) | mask_up(val_hi(self, *b_op, &hi))
                        }
                        Op::Bin(Bin::LShr, a, b_op) => {
                            if let Some((_, sh)) = self.int_k(*b_op) && sh < 32 {
                                val_hi(self, *a, &hi) >> (sh as u32)
                            } else {
                                ty_max
                            }
                        }
                        Op::Bin(Bin::Shl, a, b_op) => {
                            if let Some((_, sh)) = self.int_k(*b_op) && sh < 32 {
                                let ha = val_hi(self, *a, &hi);
                                if ha <= (ty_max >> (sh as u32)) {
                                    ha << (sh as u32)
                                } else {
                                    ty_max
                                }
                            } else {
                                ty_max
                            }
                        }
                        Op::Bin(Bin::Add, a, b_op) => {
                            let ha = val_hi(self, *a, &hi);
                            let hb = val_hi(self, *b_op, &hi);
                            ha.checked_add(hb).map_or(ty_max, |s| s.min(ty_max))
                        }
                        Op::Bin(Bin::Mul, a, b_op) => {
                            let ha = val_hi(self, *a, &hi);
                            let hb = val_hi(self, *b_op, &hi);
                            ha.checked_mul(hb).map_or(ty_max, |s| s.min(ty_max))
                        }
                        Op::Bin(Bin::UDiv, a, b_op) => {
                            if let Some((_, d)) = self.int_k(*b_op) && d > 0 && d <= u64::from(u32::MAX) {
                                val_hi(self, *a, &hi) / (d as u32)
                            } else {
                                ty_max
                            }
                        }
                        Op::Bin(Bin::URem, _, b_op) => {
                            if let Some((_, d)) = self.int_k(*b_op) && d > 0 && d <= u64::from(u32::MAX) {
                                (d as u32) - 1
                            } else {
                                ty_max
                            }
                        }
                        Op::Cast(Cast::ZExt, src) => {
                            let src_max = self
                                .int_bits(self.type_of(*src))
                                .filter(|&b| b > 0 && b < 32)
                                .map_or(u32::MAX, |b| (1u32 << b) - 1);
                            val_hi(self, *src, &hi).min(src_max)
                        }
                        Op::Cast(Cast::Trunc, src) => val_hi(self, *src, &hi).min(ty_max),
                        Op::Select(_, a, b_op) => {
                            val_hi(self, *a, &hi).max(val_hi(self, *b_op, &hi))
                        }
                        Op::Phi(inc) if !inc.is_empty() => {
                            let mut m = 0u32;
                            for &(x, _) in inc {
                                m = m.max(val_hi(self, x, &hi));
                            }
                            m
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                            match (name, code) {
                                (_, Some(96)) => thread_prod.unwrap_or(ty_max), // flattenedThreadIdInGroup
                                (_, Some(95)) => {
                                    // threadIdInGroup(comp)
                                    let comp = args.get(1).and_then(|&a| self.int_k(a)).map(|(_, c)| c as usize);
                                    match (ctx.threads, comp) {
                                        (Some(t), Some(c)) if c < 3 => t[c].saturating_sub(1),
                                        _ => ty_max,
                                    }
                                }
                                // P1 fix: DXIL 111 = WaveGetLaneIndex (`0..=wave-1`), 112 = WaveGetLaneCount (`wave`).
                                (_, Some(111)) => {
                                    ctx.wave_size.unwrap_or(ctx.host_wave.max(32)).saturating_sub(1)
                                }
                                (_, Some(112)) => ctx.wave_size.unwrap_or(ctx.host_wave.max(32)),
                                ("dx.op.binary.i32", Some(40)) if args.len() == 3 => {
                                    val_hi(self, args[1], &hi).min(val_hi(self, args[2], &hi))
                                }
                                ("dx.op.binary.i32", Some(39)) if args.len() == 3 => {
                                    val_hi(self, args[1], &hi).max(val_hi(self, args[2], &hi))
                                }
                                ("dx.op.tertiary.i32", Some(52)) if args.len() == 4 => {
                                    // Ubfe(width, offset, val)
                                    if let Some((_, w)) = self.int_k(args[1]) {
                                        if w == 0 {
                                            0
                                        } else if w < 32 {
                                            (1u32 << w) - 1
                                        } else {
                                            u32::MAX
                                        }
                                    } else {
                                        ty_max
                                    }
                                }
                                ("dx.op.legacyF32ToF16", Some(130)) => 0xFFFF,
                                _ => ty_max,
                            }
                        }
                        _ => ty_max,
                    }
                    .min(ty_max);
                    if next < hi[idx] {
                        hi[idx] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any = false;
        for &b in &tree.order {
            if !reached[b] {
                continue;
            }
            for &i in &self.blocks[b].body {
                if let Some((x, limit)) = self.umin_limit_of(&self.insts[i as usize].op)
                    && limit <= u64::from(u32::MAX)
                    && val_hi(self, x, &hi) <= (limit as u32)
                {
                    repl[i as usize] = Some(x);
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
            }
            for &i in &self.blocks[b].body {
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
            self.blocks[b].body.retain(|&i| repl[i as usize].is_none());
        }
        true
    }
}
