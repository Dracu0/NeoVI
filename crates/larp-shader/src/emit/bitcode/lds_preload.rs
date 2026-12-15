
use std::collections::BTreeMap;
use crate::det::HashMap;

use crate::det::HashSet;

use super::{Attr, Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V, pred, successors};
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLES,
};

const SM120_MAX_SMEM_CARVEOUT_BYTES: u32 = 100 * 1024;
const SM120_DRIVER_RESERVED_BYTES_PER_CTA: u32 = 1024;
const SM120_SHARED_ALLOC_GRANULARITY: u32 = 128;
const SM120_MAX_WARPS_PER_SM: u32 = 48;
const SM120_MAX_CTAS_PER_SM: u32 = 32;
const D3D12_MAX_LDS_BYTES: u32 = 32 * 1024;
const HARD_MAX_TOTAL_LDS_BYTES: u32 = 16_384;
const _: () = assert!(HARD_MAX_TOTAL_LDS_BYTES <= D3D12_MAX_LDS_BYTES);

/// 64-byte guard band between guest declared LDS and preload slots so
/// unclamped guest OOB `ds_write` cannot corrupt preloaded uniform dwords.
const PRELOAD_GUARD_DWORDS: u32 = 16;

const MIN_LOOP_UNIFORM_LOAD_SITES: usize = 16;
const MIN_UNIQUE_PRELOAD_DWORDS: u32 = 8;
const PRELOAD_WARP_LANES: u32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct ExprId(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum SourceKey {
    Binding {
        bind: [i32; 4],
        index: ExprId,
        props: (i32, i32),
    },
    Heap {
        slot: ExprId,
        props: (i32, i32),
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SourceGroup {
    Binding {
        bind: [i32; 4],
        index: ExprId,
        props: (i32, i32),
        load_mask: u8,
    },
    Heap {
        props: (i32, i32),
        load_mask: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExprDef {
    Const(V),
    GroupId(u32),
    CBufLoad {
        bind: [i32; 4],
        bind_index: ExprId,
        props: (i32, i32),
        reg_index: ExprId,
        ret_ty: Ty,
        is_f32: bool,
    },
    Bin {
        ty: Ty,
        op: u8,
        a: ExprId,
        b: ExprId,
    },
    Cast {
        ty: Ty,
        op: u8,
        v: ExprId,
    },
    Cmp {
        pred: u8,
        a: ExprId,
        b: ExprId,
    },
    Select {
        ty: Ty,
        cond: ExprId,
        t: ExprId,
        f: ExprId,
    },
    Extract {
        ty: Ty,
        agg: ExprId,
        comp: u32,
    },
    DxPure {
        func: u32,
        ret_ty: Ty,
        args: Vec<ExprId>,
    },
    PreloadDword {
        cand_id: u32,
        comp: u8,
        ty: Ty,
    },
}

struct ExprTable {
    defs: Vec<ExprDef>,
    ids: HashMap<ExprDef, ExprId>,
    stages: Vec<u8>,
    entry_vals: Vec<Option<V>>,
}

impl ExprTable {
    fn new() -> Self {
        Self {
            defs: Vec::new(),
            ids: HashMap::default(),
            stages: Vec::new(),
            entry_vals: Vec::new(),
        }
    }

    fn intern(&mut self, def: ExprDef, stage: u8, entry_val: Option<V>) -> ExprId {
        if let Some(&id) = self.ids.get(&def) {
            if entry_val.is_some() && self.entry_vals[id.0 as usize].is_none() {
                self.entry_vals[id.0 as usize] = entry_val;
            }
            return id;
        }
        let id = ExprId(self.defs.len() as u32);
        self.ids.insert(def.clone(), id);
        self.defs.push(def);
        self.stages.push(stage);
        self.entry_vals.push(entry_val);
        id
    }

    fn stage(&self, id: ExprId) -> u8 {
        self.stages[id.0 as usize]
    }
}

#[derive(Clone)]
struct LoadCandidate {
    source: SourceKey,
    offset: ExprId,
    stage: u8,
    insts: Vec<u32>,
    min_align: u32,
    max_orig_mask: u8,
    pdom_orig_mask: u8,
}

pub(crate) fn sm120_lds_bytes_for_ctas(target_ctas: u32) -> usize {
    if target_ctas == 0 {
        return 0;
    }
    let max_billed_per_cta = SM120_MAX_SMEM_CARVEOUT_BYTES / target_ctas;
    if max_billed_per_cta <= SM120_DRIVER_RESERVED_BYTES_PER_CTA {
        return 0;
    }
    let user_ceiling = (max_billed_per_cta - SM120_DRIVER_RESERVED_BYTES_PER_CTA)
        & !(SM120_SHARED_ALLOC_GRANULARITY - 1);
    user_ceiling.min(HARD_MAX_TOTAL_LDS_BYTES) as usize
}

impl Module {
    fn sm120_lds_byte_ceiling(cta_threads: u32, existing_lds_dwords: u32) -> u32 {
        if cta_threads == 0 || cta_threads > 1024 {
            return 0;
        }
        let warps_per_cta = cta_threads.div_ceil(32).max(1);
        let max_ctas_threads = (SM120_MAX_WARPS_PER_SM / warps_per_cta)
            .min(SM120_MAX_CTAS_PER_SM)
            .max(1);
        let existing_bytes = existing_lds_dwords.saturating_mul(4);
        if existing_bytes >= HARD_MAX_TOTAL_LDS_BYTES {
            return 0;
        }
        let billed_existing = existing_bytes
            .next_multiple_of(SM120_SHARED_ALLOC_GRANULARITY)
            .saturating_add(SM120_DRIVER_RESERVED_BYTES_PER_CTA);
        let target_ctas = (SM120_MAX_SMEM_CARVEOUT_BYTES / billed_existing)
            .min(max_ctas_threads)
            .max(1);
        sm120_lds_bytes_for_ctas(target_ctas) as u32
    }

    pub(crate) fn blocks_postdominating_entry(
        &self,
        rpo: &[usize],
        preds: &[Vec<usize>],
    ) -> Option<Vec<bool>> {
        let n = self.blocks.len();
        let mut reaches_ret = vec![false; n];
        let mut work = Vec::new();
        for &b in rpo {
            if matches!(self.blocks[b].term, Some(Term::Ret)) {
                reaches_ret[b] = true;
                work.push(b);
            }
        }
        while let Some(u) = work.pop() {
            for &p in &preds[u] {
                if !reaches_ret[p] {
                    reaches_ret[p] = true;
                    work.push(p);
                }
            }
        }
        if !reaches_ret[0] {
            return None;
        }
        let is_sink: Vec<bool> = (0..n)
            .map(|b| {
                matches!(self.blocks[b].term, Some(Term::Ret) | None)
                    || successors(self.blocks[b].term).is_empty()
                    || !reaches_ret[b]
            })
            .collect();

        let mut pdom = vec![false; n];
        pdom[0] = true;
        let mut seen = vec![false; n];
        let mut stack = Vec::new();
        for &cand in rpo {
            if cand == 0 {
                continue;
            }
            seen.fill(false);
            seen[0] = true;
            seen[cand] = true;
            stack.clear();
            stack.push(0);
            let mut bypassed = false;
            while let Some(u) = stack.pop() {
                if is_sink[u] {
                    bypassed = true;
                    break;
                }
                for &s in successors(self.blocks[u].term).iter() {
                    if !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            pdom[cand] = !bypassed;
        }
        Some(pdom)
    }

    fn expr_byte_align(&self, id: ExprId, exprs: &ExprTable) -> u32 {
        fn rec(m: &Module, id: ExprId, exprs: &ExprTable, memo: &mut HashMap<ExprId, u32>) -> u32 {
            if let Some(&a) = memo.get(&id) {
                return a;
            }
            let align_u32 = |v: u32| -> u32 {
                if v == 0 {
                    16
                } else {
                    1u32 << v.trailing_zeros().min(4)
                }
            };
            let res = match &exprs.defs[id.0 as usize] {
                ExprDef::Const(v) => m
                    .int_value(*v)
                    .map(|x| align_u32(x as u32))
                    .unwrap_or(1),
                ExprDef::Bin { op, a, b, .. } => {
                    let aa = rec(m, *a, exprs, memo);
                    let ab = rec(m, *b, exprs, memo);
                    match *op {
                        x if x == Bin::Add as u8
                            || x == Bin::Sub as u8
                            || x == Bin::Or as u8
                            || x == Bin::Xor as u8 =>
                        {
                            aa.min(ab)
                        }
                        x if x == Bin::Mul as u8 => aa.saturating_mul(ab).min(16),
                        x if x == Bin::Shl as u8 => {
                            if let ExprDef::Const(cv) = exprs.defs[b.0 as usize]
                                && let Some(sh) = m.int_value(cv)
                                && (0..32).contains(&sh)
                            {
                                (aa.saturating_mul(1u32 << (sh as u32).min(4))).min(16)
                            } else {
                                1
                            }
                        }
                        x if x == Bin::And as u8 => aa.max(ab),
                        _ => 1,
                    }
                }
                ExprDef::Select { t, f, .. } => rec(m, *t, exprs, memo).min(rec(m, *f, exprs, memo)),
                ExprDef::DxPure { func, args, .. } => {
                    let fname = m.funcs[*func as usize].name.as_str();
                    if fname == "dx.op.binary.i32"
                        && args.len() == 3
                        && let ExprDef::Const(op_v) = exprs.defs[args[0].0 as usize]
                        && matches!(m.int_value(op_v), Some(39 | 40))
                    {
                        rec(m, args[1], exprs, memo).min(rec(m, args[2], exprs, memo))
                    } else {
                        1
                    }
                }
                _ => 1,
            };
            memo.insert(id, res);
            res
        }
        let mut memo = HashMap::default();
        rec(self, id, exprs, &mut memo)
    }

    fn expr_u32_max(&self, id: ExprId, exprs: &ExprTable) -> u64 {
        fn rec(m: &Module, id: ExprId, exprs: &ExprTable, memo: &mut HashMap<ExprId, u64>) -> u64 {
            if let Some(&hi) = memo.get(&id) {
                return hi;
            }
            let u32_max = u32::MAX as u64;
            let res = match &exprs.defs[id.0 as usize] {
                ExprDef::Const(v) => m
                    .int_value(*v)
                    .map(|x| (x as u32) as u64)
                    .unwrap_or(u32_max),
                ExprDef::Bin { op, a, b, .. } => {
                    let ha = rec(m, *a, exprs, memo);
                    let hb = rec(m, *b, exprs, memo);
                    match *op {
                        x if x == Bin::And as u8 => ha.min(hb),
                        x if x == Bin::LShr as u8 => {
                            if let ExprDef::Const(cv) = exprs.defs[b.0 as usize]
                                && let Some(sh) = m.int_value(cv)
                                && (0..32).contains(&sh)
                            {
                                ha >> (sh as u32)
                            } else {
                                u32_max
                            }
                        }
                        x if x == Bin::Shl as u8 => {
                            if let ExprDef::Const(cv) = exprs.defs[b.0 as usize]
                                && let Some(sh) = m.int_value(cv)
                                && (0..32).contains(&sh)
                                && (ha << (sh as u32)) <= u32_max
                            {
                                ha << (sh as u32)
                            } else {
                                u32_max
                            }
                        }
                        x if x == Bin::Add as u8 => {
                            if ha + hb <= u32_max {
                                ha + hb
                            } else {
                                u32_max
                            }
                        }
                        _ => u32_max,
                    }
                }
                ExprDef::Select { t, f, .. } => rec(m, *t, exprs, memo).max(rec(m, *f, exprs, memo)),
                ExprDef::DxPure { func, args, .. } => {
                    let fname = m.funcs[*func as usize].name.as_str();
                    if fname == "dx.op.binary.i32"
                        && args.len() == 3
                        && let ExprDef::Const(op_v) = exprs.defs[args[0].0 as usize]
                        && m.int_value(op_v) == Some(40)
                    {
                        rec(m, args[1], exprs, memo).min(rec(m, args[2], exprs, memo))
                    } else {
                        u32_max
                    }
                }
                _ => u32_max,
            };
            memo.insert(id, res);
            res
        }
        let mut memo = HashMap::default();
        rec(self, id, exprs, &mut memo)
    }

    fn dx_call(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let i32t = self.int(32);
        let mut params = vec![i32t];
        params.extend(args.iter().map(|&a| self.type_of(a)));
        let fty = self.func_ty(ret, params);
        self.ptr(fty);
        let full = if name.starts_with("dx.op.") {
            name.to_owned()
        } else {
            format!("dx.op.{name}")
        };
        let f = self.function(&full, fty, Some(attr), false);
        let mut all = Vec::with_capacity(args.len() + 1);
        all.push(self.i32(opcode));
        all.extend_from_slice(args);
        self.call(block, f, all)
    }

    fn decode_const_i32_fields(&self, v: V, len: usize) -> Option<Vec<i32>> {
        let V::Const(cid) = v else { return None };
        let Const::Aggregate(fields) = &self.consts[cid as usize].1 else {
            return None;
        };
        if fields.len() != len {
            return None;
        }
        let mut out = Vec::with_capacity(len);
        for &fid in fields.iter() {
            match self.consts[fid as usize].1 {
                Const::Int(x) => out.push(x as i32),
                _ => return None,
            }
        }
        Some(out)
    }

    fn is_scalar_val_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Half | TypeDef::Double
        )
    }

    pub(crate) fn preload_loop_uniform_lds(
        &mut self,
        threads: [u32; 3],
        lds_slot_global: &mut Option<V>,
        lds_dwords: &mut u32,
    ) -> bool {
        let cta_threads = threads[0]
            .saturating_mul(threads[1])
            .saturating_mul(threads[2]);
        if cta_threads <= PRELOAD_WARP_LANES {
            return false;
        }
        if matches!(*lds_slot_global, Some(v) if !matches!(v, V::Global(_))) {
            return false;
        }
        let existing_dwords = match self.resolve_lds_state() {
            super::LdsState::Valid { global, dwords } => {
                *lds_slot_global = Some(global);
                dwords.max(*lds_dwords)
            }
            super::LdsState::Absent => {
                if lds_slot_global.take().is_some() {
                    *lds_dwords = 0;
                }
                0
            }
            super::LdsState::Unsupported => return false,
        };
        let max_lds_bytes = Self::sm120_lds_byte_ceiling(cta_threads, existing_dwords)
            .min(D3D12_MAX_LDS_BYTES);
        let guard_dwords = if existing_dwords > 0 { PRELOAD_GUARD_DWORDS } else { 0 };
        let preload_base_dwords = existing_dwords.saturating_add(guard_dwords);
        let preload_base_bytes = preload_base_dwords.saturating_mul(4);
        if max_lds_bytes <= preload_base_bytes {
            return false;
        }
        let budget_dwords = (max_lds_bytes - preload_base_bytes) / 4;
        if budget_dwords < MIN_UNIQUE_PRELOAD_DWORDS {
            return false;
        }

        let (rpo, preds, idom) = self.analyze();
        if rpo.is_empty() || !preds[0].is_empty() || self.blocks[0].term.is_none() {
            return false;
        }
        let Some(entry_pdom) = self.blocks_postdominating_entry(&rpo, &preds) else {
            return false;
        };
        let dominates = |a: usize, mut b: usize| -> bool {
            loop {
                if a == b {
                    return true;
                }
                if b == 0 || idom[b] == usize::MAX {
                    return false;
                }
                b = idom[b];
            }
        };

        let n_blocks = self.blocks.len();
        let mut in_loop = vec![false; n_blocks];
        let mut loop_depth = vec![0u32; n_blocks];
        for &h in &rpo {
            let back: Vec<usize> = preds[h]
                .iter()
                .copied()
                .filter(|&u| dominates(h, u))
                .collect();
            if back.is_empty() {
                continue;
            }
            let mut body = vec![false; n_blocks];
            body[h] = true;
            let mut stack = back;
            while let Some(u) = stack.pop() {
                if idom[u] == usize::MAX || body[u] {
                    continue;
                }
                body[u] = true;
                for &p in &preds[u] {
                    if !body[p] {
                        stack.push(p);
                    }
                }
            }
            for b in 0..n_blocks {
                if body[b] {
                    in_loop[b] = true;
                    loop_depth[b] = loop_depth[b].saturating_add(1);
                }
            }
        }
        if !in_loop.iter().any(|&x| x) {
            return false;
        }

        let n_insts = self.insts.len();
        let mut inst_block: Vec<Option<usize>> = vec![None; n_insts];
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                inst_block[i as usize] = Some(b);
            }
        }
        let mut non_extract_use = vec![false; n_insts];
        let mut extract_users: Vec<Vec<(usize, u32, u8)>> = vec![Vec::new(); n_insts];
        for &b in &rpo {
            let blk = &self.blocks[b];
            for &p in &blk.phis {
                super::for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(k) = v {
                        non_extract_use[k as usize] = true;
                    }
                });
            }
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(src), comp) if *comp < 4 => {
                        extract_users[*src as usize].push((b, i, *comp as u8));
                    }
                    op => super::for_each_operand(op, |v| {
                        if let V::Inst(k) = v {
                            non_extract_use[k as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(k), ..)) = blk.term {
                non_extract_use[k as usize] = true;
            }
        }

        let any_buf_stores = self.has_any_buffer_stores();

        let mut exprs = ExprTable::new();
        let mut inst_expr: Vec<Option<ExprId>> = vec![None; n_insts];
        let mut inst_cand: Vec<Option<u32>> = vec![None; n_insts];
        let mut cands: Vec<LoadCandidate> = Vec::new();
        let mut cand_ids: HashMap<(SourceKey, ExprId), u32> = HashMap::default();
        let mut pdom_cbuf: HashSet<ExprId> = HashSet::default();
        let mut pdom_sources: HashSet<SourceKey> = HashSet::default();

        let val_expr = |v: V, exprs: &mut ExprTable, inst_expr: &[Option<ExprId>]| -> Option<ExprId> {
            match v {
                V::Const(_) => Some(exprs.intern(ExprDef::Const(v), 0, Some(v))),
                V::Inst(i) => inst_expr[i as usize],
                _ => None,
            }
        };

        for _pass in 0..4 {
            let mut changed = false;
            for &b in &rpo {
                for idx in 0..self.blocks[b].body.len() {
                    let i = self.blocks[b].body[idx];
                    let iu = i as usize;
                    if inst_expr[iu].is_some() || inst_cand[iu].is_some() {
                        continue;
                    }
                    let ty = self.insts[iu].ty;
                    let entry_v: Option<V> = None;

                    match &self.insts[iu].op {
                        Op::Bin(op, a, b_op) => {
                            if !self.is_scalar_val_ty(ty) {
                                continue;
                            }
                            if matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem)
                                && !self.int_value(*b_op).is_some_and(|v| v != 0)
                            {
                                continue;
                            }
                            let (Some(ea), Some(eb)) = (
                                val_expr(*a, &mut exprs, &inst_expr),
                                val_expr(*b_op, &mut exprs, &inst_expr),
                            ) else {
                                continue;
                            };
                            let (lhs, rhs) = if matches!(
                                op,
                                Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor
                            ) && matches!(self.types[ty.0 as usize], TypeDef::Int(_))
                                && eb < ea
                            {
                                (eb, ea)
                            } else {
                                (ea, eb)
                            };
                            let st = exprs.stage(lhs).max(exprs.stage(rhs));
                            let id = exprs.intern(
                                ExprDef::Bin {
                                    ty,
                                    op: *op as u8,
                                    a: lhs,
                                    b: rhs,
                                },
                                st,
                                entry_v,
                            );
                            inst_expr[iu] = Some(id);
                            changed = true;
                        }
                        Op::Cast(op, a) => {
                            if !self.is_scalar_val_ty(ty)
                                || !self.is_scalar_val_ty(self.type_of(*a))
                            {
                                continue;
                            }
                            let Some(ea) = val_expr(*a, &mut exprs, &inst_expr) else {
                                continue;
                            };
                            let st = exprs.stage(ea);
                            let id = exprs.intern(
                                ExprDef::Cast {
                                    ty,
                                    op: *op as u8,
                                    v: ea,
                                },
                                st,
                                entry_v,
                            );
                            inst_expr[iu] = Some(id);
                            changed = true;
                        }
                        Op::Cmp(p, a, b_op) => {
                            if !self.is_scalar_val_ty(self.type_of(*a)) {
                                continue;
                            }
                            let (Some(ea), Some(eb)) = (
                                val_expr(*a, &mut exprs, &inst_expr),
                                val_expr(*b_op, &mut exprs, &inst_expr),
                            ) else {
                                continue;
                            };
                            let st = exprs.stage(ea).max(exprs.stage(eb));
                            let id = exprs.intern(
                                ExprDef::Cmp {
                                    pred: *p,
                                    a: ea,
                                    b: eb,
                                },
                                st,
                                entry_v,
                            );
                            inst_expr[iu] = Some(id);
                            changed = true;
                        }
                        Op::Select(c, t, f) => {
                            if !self.is_scalar_val_ty(ty) {
                                continue;
                            }
                            let (Some(ec), Some(et), Some(ef)) = (
                                val_expr(*c, &mut exprs, &inst_expr),
                                val_expr(*t, &mut exprs, &inst_expr),
                                val_expr(*f, &mut exprs, &inst_expr),
                            ) else {
                                continue;
                            };
                            let st = exprs.stage(ec).max(exprs.stage(et)).max(exprs.stage(ef));
                            let id = exprs.intern(
                                ExprDef::Select {
                                    ty,
                                    cond: ec,
                                    t: et,
                                    f: ef,
                                },
                                st,
                                entry_v,
                            );
                            inst_expr[iu] = Some(id);
                            changed = true;
                        }
                        Op::Extract(agg, comp) => {
                            let comp_val = *comp;
                            let agg_val = *agg;
                            if let V::Inst(src_i) = agg_val {
                                if let Some(cid) = inst_cand[src_i as usize] {
                                    let load_st = cands[cid as usize].stage;
                                    if load_st <= 2 && comp_val < 4 {
                                        let id = exprs.intern(
                                            ExprDef::PreloadDword {
                                                cand_id: cid,
                                                comp: comp_val as u8,
                                                ty,
                                            },
                                            load_st + 1,
                                            None,
                                        );
                                        inst_expr[iu] = Some(id);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            if let Some(e_agg) = val_expr(agg_val, &mut exprs, &inst_expr) {
                                let st = exprs.stage(e_agg);
                                let id = exprs.intern(
                                    ExprDef::Extract {
                                        ty,
                                        agg: e_agg,
                                        comp: comp_val,
                                    },
                                    st,
                                    entry_v,
                                );
                                inst_expr[iu] = Some(id);
                                changed = true;
                            }
                        }
                        Op::Call(f, args) => {
                            let fname = self.funcs[*f as usize].name.clone();
                            let args_clone = args.clone();
                            let f_id = *f;
                            if fname == "dx.op.groupId.i32" && args_clone.len() == 2 {
                                if let Some(comp) = self.int_value(args_clone[1]) {
                                    let id = exprs.intern(
                                        ExprDef::GroupId(comp as u32),
                                        0,
                                        entry_v,
                                    );
                                    inst_expr[iu] = Some(id);
                                    changed = true;
                                }
                            } else if (fname == "dx.op.cbufferLoadLegacy.i32"
                                || fname == "dx.op.cbufferLoadLegacy.f32")
                                && args_clone.len() == 3
                            {
                                if let Some((bind, bind_idx, props, reg_idx, st)) =
                                    self.classify_uniform_cbuf_load(
                                        &args_clone,
                                        &mut exprs,
                                        &inst_expr,
                                    )
                                {
                                    let def = ExprDef::CBufLoad {
                                        bind,
                                        bind_index: bind_idx,
                                        props,
                                        reg_index: reg_idx,
                                        ret_ty: ty,
                                        is_f32: fname.ends_with(".f32"),
                                    };
                                    if entry_pdom[b] {
                                        let id = exprs.intern(def, st, entry_v);
                                        pdom_cbuf.insert(id);
                                        inst_expr[iu] = Some(id);
                                        changed = true;
                                    } else if let Some(&existing_id) = exprs.ids.get(&def)
                                        && pdom_cbuf.contains(&existing_id)
                                    {
                                        inst_expr[iu] = Some(existing_id);
                                        changed = true;
                                    }
                                }
                            } else if matches!(
                                fname.as_str(),
                                "dx.op.unary.i32"
                                    | "dx.op.unary.f32"
                                    | "dx.op.binary.i32"
                                    | "dx.op.binary.f32"
                                    | "dx.op.tertiary.i32"
                                    | "dx.op.tertiary.f32"
                                    | "dx.op.unaryBits.i32"
                            ) && !args_clone.is_empty()
                                && self.is_scalar_val_ty(ty)
                            {
                                let mut ear = Vec::with_capacity(args_clone.len());
                                let mut st = 0u8;
                                let mut ok = true;
                                for &av in &args_clone {
                                    if let Some(ev) = val_expr(av, &mut exprs, &inst_expr) {
                                        st = st.max(exprs.stage(ev));
                                        ear.push(ev);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    let id = exprs.intern(
                                        ExprDef::DxPure {
                                            func: f_id,
                                            ret_ty: ty,
                                            args: ear,
                                        },
                                        st,
                                        entry_v,
                                    );
                                    inst_expr[iu] = Some(id);
                                    changed = true;
                                }
                            } else if (fname == "dx.op.rawBufferLoad.f32"
                                || fname == "dx.op.rawBufferLoad.i32")
                                && args_clone.len() == 6
                            {
                                if let Some((source, off_expr, st, align, orig_mask)) =
                                    self.classify_uniform_raw_load(
                                        &args_clone,
                                        any_buf_stores,
                                        &mut exprs,
                                        &inst_expr,
                                    )
                                {
                                    if entry_pdom[b] {
                                        pdom_sources.insert(source.clone());
                                    }
                                    if st <= 2
                                        && !non_extract_use[iu]
                                        && !extract_users[iu].is_empty()
                                    {
                                        let pdom_mask = if entry_pdom[b] { orig_mask } else { 0 };
                                        let key = (source.clone(), off_expr);
                                        let cid = if let Some(&existing) = cand_ids.get(&key) {
                                            let c = &mut cands[existing as usize];
                                            c.insts.push(i);
                                            c.min_align = c.min_align.min(align);
                                            c.max_orig_mask = c.max_orig_mask.max(orig_mask);
                                            c.pdom_orig_mask = c.pdom_orig_mask.max(pdom_mask);
                                            existing
                                        } else {
                                            let id = cands.len() as u32;
                                            cands.push(LoadCandidate {
                                                source,
                                                offset: off_expr,
                                                stage: st,
                                                insts: vec![i],
                                                min_align: align,
                                                max_orig_mask: orig_mask,
                                                pdom_orig_mask: pdom_mask,
                                            });
                                            cand_ids.insert(key, id);
                                            id
                                        };
                                        inst_cand[iu] = Some(cid);
                                        changed = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
        #[cfg(test)]
        super::uniform_analysis::oracle::lds_preload(
            self,
            &inst_expr
                .iter()
                .zip(&inst_cand)
                .map(|(e, c)| e.is_some() || c.is_some())
                .collect::<Vec<bool>>(),
        );

        if cands.is_empty() {
            return false;
        }

        let n_cands = cands.len();
        let mut loop_sites = vec![0usize; n_cands];
        let mut loop_weight = vec![0u64; n_cands];
        let mut needed_mask = vec![0u8; n_cands];
        for (cid, cand) in cands.iter().enumerate() {
            for &inst_i in &cand.insts {
                let b_load = inst_block[inst_i as usize].unwrap_or(0);
                let mut used_in_loop = in_loop[b_load];
                for &(b_use, _, comp) in &extract_users[inst_i as usize] {
                    needed_mask[cid] |= 1u8 << comp;
                    if in_loop[b_use] {
                        used_in_loop = true;
                    }
                }
                if used_in_loop {
                    loop_sites[cid] += 1;
                    let d = loop_depth[b_load].max(1).min(6);
                    loop_weight[cid] += 1u64 << d;
                }
            }
        }

        let collect_deps = |root_cid: usize, exprs: &ExprTable, cands: &[LoadCandidate]| -> Vec<(usize, u8)> {
            let mut req_cands: HashMap<usize, u8> = HashMap::default();
            let mut expr_stack: Vec<ExprId> = Vec::new();
            let push_cand_inputs = |c: &LoadCandidate, stack: &mut Vec<ExprId>| {
                stack.push(c.offset);
                match &c.source {
                    SourceKey::Binding { index, .. } => stack.push(*index),
                    SourceKey::Heap { slot, .. } => stack.push(*slot),
                }
            };
            push_cand_inputs(&cands[root_cid], &mut expr_stack);
            let mut seen_expr = crate::det::HashSet::default();
            while let Some(eid) = expr_stack.pop() {
                if !seen_expr.insert(eid) {
                    continue;
                }
                match &exprs.defs[eid.0 as usize] {
                    ExprDef::Const(_) | ExprDef::GroupId(_) => {}
                    ExprDef::CBufLoad {
                        bind_index,
                        reg_index,
                        ..
                    } => {
                        expr_stack.push(*bind_index);
                        expr_stack.push(*reg_index);
                    }
                    ExprDef::Bin { a, b, .. } | ExprDef::Cmp { a, b, .. } => {
                        expr_stack.push(*a);
                        expr_stack.push(*b);
                    }
                    ExprDef::Cast { v, .. } | ExprDef::Extract { agg: v, .. } => {
                        expr_stack.push(*v);
                    }
                    ExprDef::Select { cond, t, f, .. } => {
                        expr_stack.push(*cond);
                        expr_stack.push(*t);
                        expr_stack.push(*f);
                    }
                    ExprDef::DxPure { args, .. } => {
                        expr_stack.extend(args.iter().copied());
                    }
                    ExprDef::PreloadDword { cand_id, comp, .. } => {
                        let dep = *cand_id as usize;
                        let prev = req_cands.entry(dep).or_insert(0);
                        let old = *prev;
                        *prev |= 1u8 << *comp;
                        if old == 0 {
                            push_cand_inputs(&cands[dep], &mut expr_stack);
                        }
                    }
                }
            }
            req_cands.into_iter().collect()
        };

        let mut order: Vec<usize> = (0..n_cands)
            .filter(|&cid| loop_sites[cid] > 0 && needed_mask[cid] != 0)
            .collect();
        order.sort_by(|&a, &b| loop_weight[b].cmp(&loop_weight[a]).then_with(|| a.cmp(&b)));

        let mut selected = vec![false; n_cands];
        let mut sel_mask = needed_mask.clone();
        let dwords_for_mask = |m: u8| -> u32 {
            if m == 0 {
                0
            } else {
                8 - m.leading_zeros()
            }
        };
        let mut used_dwords = 0u32;
        let mut selected_loop_sites = 0usize;

        let mut eff_align: Vec<u32> = cands.iter().map(|c| c.min_align).collect();
        let cand_execution_safe = |id: usize, req_mask: u8, cands: &[LoadCandidate]| -> Option<u32> {
            let req_comps = dwords_for_mask(req_mask);
            if req_comps == 0 || req_comps > 4 {
                return None;
            }
            let req_load_mask = ((1u32 << req_comps) - 1) as u8;
            let c = &cands[id];
            if req_load_mask > c.max_orig_mask {
                return None;
            }
            if req_load_mask <= c.pdom_orig_mask {
                return Some(c.min_align);
            }
            if !pdom_sources.contains(&c.source) {
                return None;
            }
            let proven_align = self.expr_byte_align(c.offset, &exprs);
            if proven_align < 4 {
                return None;
            }
            let safe_align = c.min_align.min(proven_align).clamp(4, 16);
            match &c.source {
                SourceKey::Heap { props: (11, 0), .. } => Some(safe_align),
                SourceKey::Binding {
                    bind,
                    props: (11, 0),
                    ..
                } if bind[2] == ROOT_CBV_SPACE as i32
                    && bind[0] == SLOT_TABLES as i32
                    && bind[0] == bind[1] =>
                {
                    Some(safe_align)
                }
                SourceKey::Binding {
                    bind,
                    props: (11, 0),
                    ..
                } if bind[2] == ROOT_CBV_SPACE as i32
                    && (bind[0] == SLOT_SHIFTS as i32 || bind[0] == SLOT_STRIDES as i32)
                    && bind[0] == bind[1] =>
                {
                    let max_off = self.expr_u32_max(c.offset, &exprs);
                    let limit_bytes = u64::from(SLOT_STRIDES_COUNT) * 4;
                    if max_off.saturating_add(u64::from(req_comps) * 4) <= limit_bytes {
                        Some(safe_align)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        for cid in order {
            let deps = collect_deps(cid, &exprs, &cands);
            let mut trial_masks: Vec<(usize, u8)> = Vec::with_capacity(deps.len() + 1);
            trial_masks.push((cid, sel_mask[cid]));
            for &(dep_id, dep_m) in &deps {
                let merged = sel_mask[dep_id] | dep_m;
                trial_masks.push((dep_id, merged));
            }
            let mut trial_aligns: Vec<(usize, u32)> = Vec::with_capacity(trial_masks.len());
            let mut all_safe = true;
            for &(id, new_m) in &trial_masks {
                if let Some(sa) = cand_execution_safe(id, new_m, &cands) {
                    trial_aligns.push((id, sa));
                } else {
                    all_safe = false;
                    break;
                }
            }
            if !all_safe {
                continue;
            }
            let mut delta_dwords = 0u32;
            for &(id, new_m) in &trial_masks {
                let old_d = if selected[id] {
                    dwords_for_mask(sel_mask[id])
                } else {
                    0
                };
                let new_d = dwords_for_mask(new_m);
                if new_d > old_d {
                    delta_dwords += new_d - old_d;
                }
            }
            if used_dwords + delta_dwords <= budget_dwords {
                for ((id, new_m), (_, sa)) in trial_masks.into_iter().zip(trial_aligns) {
                    if !selected[id] {
                        selected[id] = true;
                        selected_loop_sites += loop_sites[id];
                    }
                    sel_mask[id] = new_m;
                    eff_align[id] = eff_align[id].min(sa);
                }
                used_dwords += delta_dwords;
            }
        }

        if selected_loop_sites < MIN_LOOP_UNIFORM_LOAD_SITES
            || used_dwords < MIN_UNIQUE_PRELOAD_DWORDS
        {
            return false;
        }

        let lane_width = PRELOAD_WARP_LANES as usize;
        struct Batch {
            group: SourceGroup,
            cands: Vec<usize>,
            num_comps: u32,
            min_align: u32,
            lds_base: u32,
        }
        let mut stage_batches: [Vec<Batch>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut cand_lds_slot: Vec<[u32; 4]> = vec![[u32::MAX; 4]; n_cands];
        let mut next_lds_slot = preload_base_dwords;

        for st in 0..3u8 {
            let mut grouped: BTreeMap<usize, (SourceGroup, Vec<usize>)> = BTreeMap::new();
            let mut group_index: HashMap<SourceGroup, usize> = HashMap::default();
            for cid in 0..n_cands {
                if !selected[cid] || cands[cid].stage != st {
                    continue;
                }
                let n_comps = dwords_for_mask(sel_mask[cid]);
                if n_comps == 0 || n_comps > 4 {
                    continue;
                }
                let load_mask = ((1u32 << n_comps) - 1) as u8;
                debug_assert!(load_mask <= cands[cid].max_orig_mask);
                let grp = match &cands[cid].source {
                    SourceKey::Binding { bind, index, props } => SourceGroup::Binding {
                        bind: *bind,
                        index: *index,
                        props: *props,
                        load_mask,
                    },
                    SourceKey::Heap { props, .. } => SourceGroup::Heap {
                        props: *props,
                        load_mask,
                    },
                };
                let gidx = match group_index.get(&grp) {
                    Some(&idx) => idx,
                    None => {
                        let idx = grouped.len();
                        group_index.insert(grp.clone(), idx);
                        grouped.insert(idx, (grp, Vec::new()));
                        idx
                    }
                };
                grouped.get_mut(&gidx).unwrap().1.push(cid);
            }

            for (_, (grp, list)) in grouped {
                let load_mask = match &grp {
                    SourceGroup::Binding { load_mask, .. } | SourceGroup::Heap { load_mask, .. } => {
                        *load_mask
                    }
                };
                let num_comps = dwords_for_mask(load_mask);
                for chunk in list.chunks(lane_width) {
                    let b_len = chunk.len() as u32;
                    let base = next_lds_slot;
                    next_lds_slot += b_len * num_comps;
                    let mut min_align = 16u32;
                    for (lane_k, &cid) in chunk.iter().enumerate() {
                        min_align = min_align.min(eff_align[cid]);
                        for c in 0..num_comps {
                            cand_lds_slot[cid][c as usize] = base + c * b_len + lane_k as u32;
                        }
                    }
                    stage_batches[st as usize].push(Batch {
                        group: grp.clone(),
                        cands: chunk.to_vec(),
                        num_comps,
                        min_align,
                        lds_base: base,
                    });
                }
            }
        }

        let total_lds_dwords = next_lds_slot;
        debug_assert_eq!(total_lds_dwords - preload_base_dwords, used_dwords);
        debug_assert!(total_lds_dwords.saturating_mul(4) <= D3D12_MAX_LDS_BYTES);

        let i32t = self.int(32);
        let f32t = self.float();
        let void_ty = self.void();
        let new_arr_ty = self.array(total_lds_dwords, i32t);
        let lds_global = match *lds_slot_global {
            Some(V::Global(g)) => {
                let old_arr_ty = self.globals[g as usize].ty;
                let new_ptr_ty = self.ptr_in(new_arr_ty, 3);
                self.globals[g as usize].ty = new_arr_ty;
                self.globals[g as usize].ptr = new_ptr_ty;
                for inst in &mut self.insts {
                    if let Op::Gep(ty, ptr, _) = &mut inst.op
                        && *ptr == V::Global(g)
                        && *ty == old_arr_ty
                    {
                        *ty = new_arr_ty;
                    }
                }
                V::Global(g)
            }
            Some(_) => unreachable!(),
            None => {
                let g = self.global("lds", new_arr_ty, 3);
                *lds_slot_global = Some(g);
                g
            }
        };
        *lds_dwords = total_lds_dwords;

        let zero = self.i32(0);
        let one = self.i32(1);
        let mut extract_rewrites: HashMap<u32, u32> = HashMap::default();
        for cid in 0..n_cands {
            if !selected[cid] {
                continue;
            }
            for &load_i in &cands[cid].insts {
                for &(_, ext_i, comp) in &extract_users[load_i as usize] {
                    let slot = cand_lds_slot[cid][comp as usize];
                    debug_assert_ne!(slot, u32::MAX);
                    extract_rewrites.insert(ext_i, slot);
                }
            }
        }

        let ptr_i32_lds = self.ptr_in(i32t, 3);
        for b in 0..n_blocks {
            if self.blocks[b]
                .body
                .iter()
                .all(|i| !extract_rewrites.contains_key(i))
            {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + 8);
            for inst_i in old_body {
                if let Some(&slot) = extract_rewrites.get(&inst_i) {
                    let slot_v = self.i32(slot);
                    let gep_id = self.insts.len() as u32;
                    self.insts.push(super::Inst {
                        ty: ptr_i32_lds,
                        op: Op::Gep(new_arr_ty, lds_global, vec![zero, slot_v]),
                    });
                    new_body.push(gep_id);

                    let ext_ty = self.insts[inst_i as usize].ty;
                    if ext_ty == f32t {
                        let ld_id = self.insts.len() as u32;
                        self.insts.push(super::Inst {
                            ty: i32t,
                            op: Op::Load(V::Inst(gep_id)),
                        });
                        new_body.push(ld_id);
                        self.insts[inst_i as usize].op = Op::Cast(Cast::Bitcast, V::Inst(ld_id));
                        new_body.push(inst_i);
                    } else {
                        debug_assert_eq!(ext_ty, i32t);
                        self.insts[inst_i as usize].op = Op::Load(V::Inst(gep_id));
                        new_body.push(inst_i);
                    }
                } else {
                    new_body.push(inst_i);
                }
            }
            self.blocks[b].body = new_body;
        }

        let orig_entry_body = std::mem::take(&mut self.blocks[0].body);
        let orig_entry_term = self.blocks[0].term.take().expect("entry term");
        let tid = self.dx_call(
            0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let mut tid_bits = [zero; 5];
        for p in 0..5u32 {
            let shifted = if p == 0 {
                tid
            } else {
                let sh = self.i32(p);
                self.bin(0, Bin::LShr, tid, sh)
            };
            let bit = self.bin(0, Bin::And, shifted, one);
            tid_bits[p as usize] = self.cmp(0, pred::NE, bit, zero);
        }

        let i8t = self.int(8);
        let i8p = self.ptr(i8t);
        let handle_ty = self.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = self.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_ty = self.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret_i32 =
            self.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let mut cur_blk = 0usize;
        for st in 0..3usize {
            if stage_batches[st].is_empty() {
                continue;
            }
            let mut run_blk = self.new_block();
            let sync_blk = self.new_block();
            let w_const = self.i32(PRELOAD_WARP_LANES);
            let in_warp0 = self.cmp(cur_blk, pred::IULT, tid, w_const);
            self.terminate(cur_blk, Term::CondBr(in_warp0, run_blk, sync_blk));

            for batch in &stage_batches[st] {
                let mut memo: HashMap<ExprId, V> = HashMap::default();
                let b_len = batch.cands.len();
                let mut off_vals = Vec::with_capacity(b_len);
                let mut slot_vals = Vec::with_capacity(b_len);
                for &cid in &batch.cands {
                    let off_v = self.emit_preload_expr(
                        cands[cid].offset,
                        run_blk,
                        lds_global,
                        &exprs,
                        &cand_lds_slot,
                        handle_ty,
                        props_ty,
                        bind_ty,
                        &mut memo,
                    );
                    off_vals.push(off_v);
                    if let SourceKey::Heap { slot, .. } = &cands[cid].source {
                        let sl_v = self.emit_preload_expr(
                            *slot,
                            run_blk,
                            lds_global,
                            &exprs,
                            &cand_lds_slot,
                            handle_ty,
                            props_ty,
                            bind_ty,
                            &mut memo,
                        );
                        slot_vals.push(sl_v);
                    }
                }

                let lane_off = self.emit_lane_select_tree(run_blk, &off_vals, &tid_bits);
                let lane_slot = if !slot_vals.is_empty() {
                    Some(self.emit_lane_select_tree(run_blk, &slot_vals, &tid_bits))
                } else {
                    None
                };

                let bind_idx_val = if let SourceGroup::Binding { index, .. } = &batch.group {
                    Some(self.emit_preload_expr(
                        *index,
                        run_blk,
                        lds_global,
                        &exprs,
                        &cand_lds_slot,
                        handle_ty,
                        props_ty,
                        bind_ty,
                        &mut memo,
                    ))
                } else {
                    None
                };

                let (io_blk, after_blk) = if b_len < lane_width {
                    let body_b = self.new_block();
                    let join_b = self.new_block();
                    let lim = self.i32(b_len as u32);
                    let active_lane = self.cmp(run_blk, pred::IULT, tid, lim);
                    self.terminate(run_blk, Term::CondBr(active_lane, body_b, join_b));
                    (body_b, Some(join_b))
                } else {
                    (run_blk, None)
                };

                let (handle_v, load_mask) = match &batch.group {
                    SourceGroup::Binding {
                        bind,
                        index: _,
                        props,
                        load_mask,
                    } => {
                        let idx_v = bind_idx_val.expect("binding index");
                        let bind_fields = [
                            self.i32(bind[0] as u32),
                            self.i32(bind[1] as u32),
                            self.i32(bind[2] as u32),
                            self.i8(bind[3] as u8),
                        ];
                        let bind_agg = self.aggregate(bind_ty, &bind_fields);
                        let non_unif = self.bool(false);
                        let h0 = self.dx_call(
                            io_blk,
                            "createHandleFromBinding",
                            Attr::ReadNone,
                            handle_ty,
                            217,
                            &[bind_agg, idx_v, non_unif],
                        );
                        let prop_fields = [self.i32(props.0 as u32), self.i32(props.1 as u32)];
                        let prop_agg = self.aggregate(props_ty, &prop_fields);
                        let h = self.dx_call(
                            io_blk,
                            "annotateHandle",
                            Attr::ReadNone,
                            handle_ty,
                            216,
                            &[h0, prop_agg],
                        );
                        (h, *load_mask)
                    }
                    SourceGroup::Heap { props, load_mask } => {
                        let sl_v = lane_slot.expect("heap slot");
                        let samp = self.bool(false);
                        let non_unif = self.bool(b_len > 1);
                        let h0 = self.dx_call(
                            io_blk,
                            "createHandleFromHeap",
                            Attr::ReadNone,
                            handle_ty,
                            218,
                            &[sl_v, samp, non_unif],
                        );
                        let prop_fields = [self.i32(props.0 as u32), self.i32(props.1 as u32)];
                        let prop_agg = self.aggregate(props_ty, &prop_fields);
                        let h = self.dx_call(
                            io_blk,
                            "annotateHandle",
                            Attr::ReadNone,
                            handle_ty,
                            216,
                            &[h0, prop_agg],
                        );
                        (h, *load_mask)
                    }
                };

                let undef_i32 = self.undef(i32t);
                let mask_v = self.i8(load_mask);
                let align_v = self.i32(batch.min_align);
                let res = self.dx_call(
                    io_blk,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    res_ret_i32,
                    139,
                    &[handle_v, lane_off, undef_i32, mask_v, align_v],
                );
                for c in 0..batch.num_comps {
                    let iv = self.extract(io_blk, res, c);
                    let base_c = self.i32(batch.lds_base + c * b_len as u32);
                    let dst_idx = if b_len == 1 {
                        base_c
                    } else {
                        self.bin(io_blk, Bin::Add, base_c, tid)
                    };
                    let ptr = self.element(io_blk, lds_global, dst_idx);
                    self.store(io_blk, ptr, iv);
                }

                if let Some(join_b) = after_blk {
                    self.terminate(io_blk, Term::Br(join_b));
                    run_blk = join_b;
                }
            }

            self.terminate(run_blk, Term::Br(sync_blk));
            cur_blk = sync_blk;

            let mode_tgsm_sync = self.i32(9);
            self.dx_call(
                cur_blk,
                "barrier",
                Attr::NoDuplicate,
                void_ty,
                80,
                &[mode_tgsm_sync],
            );
        }

        self.blocks[cur_blk].body.extend(orig_entry_body);
        self.terminate(cur_blk, orig_entry_term);
        if cur_blk != 0 {
            for &succ_b in successors(Some(orig_entry_term)).iter() {
                for pi in 0..self.blocks[succ_b].phis.len() {
                    let p = self.blocks[succ_b].phis[pi];
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        for &mut (_, ref mut from) in incoming.iter_mut() {
                            if *from == 0 {
                                *from = cur_blk;
                            }
                        }
                    }
                }
            }
        }

        self.drop_dead();
        true
    }

    fn emit_lane_select_tree(&mut self, block: usize, vals: &[V], tid_bits: &[V; 5]) -> V {
        debug_assert!(!vals.is_empty() && vals.len() <= 32);
        if vals.len() == 1 || vals.iter().all(|&x| x == vals[0]) {
            return vals[0];
        }
        let pow2 = vals.len().next_power_of_two();
        let mut layer: Vec<V> = Vec::with_capacity(pow2);
        layer.extend_from_slice(vals);
        layer.resize(pow2, vals[0]);
        let mut bit = 0usize;
        while layer.len() > 1 {
            let cond = tid_bits[bit];
            let mut next = Vec::with_capacity(layer.len() / 2);
            for pair in layer.chunks_exact(2) {
                if pair[0] == pair[1] {
                    next.push(pair[0]);
                } else {
                    next.push(self.select(block, cond, pair[1], pair[0]));
                }
            }
            layer = next;
            bit += 1;
        }
        layer[0]
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_preload_expr(
        &mut self,
        id: ExprId,
        block: usize,
        lds_global: V,
        exprs: &ExprTable,
        cand_lds_slot: &[[u32; 4]],
        handle_ty: Ty,
        props_ty: Ty,
        bind_ty: Ty,
        memo: &mut HashMap<ExprId, V>,
    ) -> V {
        if let Some(v) = exprs.entry_vals[id.0 as usize] {
            return v;
        }
        if let Some(&v) = memo.get(&id) {
            return v;
        }
        let v = match &exprs.defs[id.0 as usize] {
            ExprDef::Const(v) => *v,
            ExprDef::GroupId(comp) => {
                let i32t = self.int(32);
                let c = self.i32(*comp);
                self.dx_call(block, "groupId.i32", Attr::ReadNone, i32t, 94, &[c])
            }
            ExprDef::CBufLoad {
                bind,
                bind_index,
                props,
                reg_index,
                ret_ty,
                is_f32,
            } => {
                let idx_v = self.emit_preload_expr(
                    *bind_index,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let reg_v = self.emit_preload_expr(
                    *reg_index,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let bind_fields = [
                    self.i32(bind[0] as u32),
                    self.i32(bind[1] as u32),
                    self.i32(bind[2] as u32),
                    self.i8(bind[3] as u8),
                ];
                let bind_agg = self.aggregate(bind_ty, &bind_fields);
                let non_unif = self.bool(false);
                let h0 = self.dx_call(
                    block,
                    "createHandleFromBinding",
                    Attr::ReadNone,
                    handle_ty,
                    217,
                    &[bind_agg, idx_v, non_unif],
                );
                let prop_fields = [self.i32(props.0 as u32), self.i32(props.1 as u32)];
                let prop_agg = self.aggregate(props_ty, &prop_fields);
                let h = self.dx_call(
                    block,
                    "annotateHandle",
                    Attr::ReadNone,
                    handle_ty,
                    216,
                    &[h0, prop_agg],
                );
                let op_name = if *is_f32 {
                    "cbufferLoadLegacy.f32"
                } else {
                    "cbufferLoadLegacy.i32"
                };
                self.dx_call(block, op_name, Attr::ReadOnly, *ret_ty, 59, &[h, reg_v])
            }
            ExprDef::Bin { op, a, b, .. } => {
                let va = self.emit_preload_expr(
                    *a,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let vb = self.emit_preload_expr(
                    *b,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let bin_op = match *op {
                    0 => Bin::Add,
                    1 => Bin::Sub,
                    2 => Bin::Mul,
                    3 => Bin::UDiv,
                    4 => Bin::SDiv,
                    5 => Bin::URem,
                    7 => Bin::Shl,
                    8 => Bin::LShr,
                    9 => Bin::AShr,
                    10 => Bin::And,
                    11 => Bin::Or,
                    12 => Bin::Xor,
                    _ => unreachable!(),
                };
                self.bin(block, bin_op, va, vb)
            }
            ExprDef::Cast { ty, op, v } => {
                let vv = self.emit_preload_expr(
                    *v,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let cast_op = match *op {
                    0 => Cast::Trunc,
                    1 => Cast::ZExt,
                    2 => Cast::SExt,
                    3 => Cast::FpToUi,
                    4 => Cast::FpToSi,
                    5 => Cast::UiToFp,
                    6 => Cast::SiToFp,
                    7 => Cast::FpTrunc,
                    8 => Cast::FpExt,
                    11 => Cast::Bitcast,
                    _ => unreachable!(),
                };
                self.cast(block, cast_op, vv, *ty)
            }
            ExprDef::Cmp { pred: p, a, b } => {
                let va = self.emit_preload_expr(
                    *a,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let vb = self.emit_preload_expr(
                    *b,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                self.cmp(block, *p, va, vb)
            }
            ExprDef::Select { cond, t, f, .. } => {
                let vc = self.emit_preload_expr(
                    *cond,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let vt = self.emit_preload_expr(
                    *t,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                let vf = self.emit_preload_expr(
                    *f,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                self.select(block, vc, vt, vf)
            }
            ExprDef::Extract { agg, comp, .. } => {
                let va = self.emit_preload_expr(
                    *agg,
                    block,
                    lds_global,
                    exprs,
                    cand_lds_slot,
                    handle_ty,
                    props_ty,
                    bind_ty,
                    memo,
                );
                self.extract(block, va, *comp)
            }
            ExprDef::DxPure {
                func,
                ret_ty: _,
                args,
            } => {
                let mut vargs = Vec::with_capacity(args.len());
                for &a in args {
                    vargs.push(self.emit_preload_expr(
                        a,
                        block,
                        lds_global,
                        exprs,
                        cand_lds_slot,
                        handle_ty,
                        props_ty,
                        bind_ty,
                        memo,
                    ));
                }
                let fty = self.funcs[*func as usize].ty;
                self.ptr(fty);
                self.call(block, V::Func(*func), vargs)
            }
            ExprDef::PreloadDword { cand_id, comp, ty } => {
                let slot = cand_lds_slot[*cand_id as usize][*comp as usize];
                debug_assert_ne!(slot, u32::MAX);
                let i32t = self.int(32);
                let idx = self.i32(slot);
                let ptr = self.element(block, lds_global, idx);
                let ld = self.load(block, ptr);
                let unif = self.dx_call(
                    block,
                    "waveReadLaneFirst.i32",
                    Attr::NoUnwind,
                    i32t,
                    118,
                    &[ld],
                );
                if *ty == self.float() {
                    self.cast(block, Cast::Bitcast, unif, *ty)
                } else {
                    unif
                }
            }
        };
        memo.insert(id, v);
        v
    }

    fn classify_uniform_cbuf_load(
        &self,
        args: &[V],
        exprs: &mut ExprTable,
        inst_expr: &[Option<ExprId>],
    ) -> Option<([i32; 4], ExprId, (i32, i32), ExprId, u8)> {
        let reg_expr = match args[2] {
            V::Const(_) => exprs.intern(ExprDef::Const(args[2]), 0, Some(args[2])),
            V::Inst(k) => inst_expr[k as usize]?,
            _ => return None,
        };
        let V::Inst(ann_i) = args[1] else { return None };
        let Op::Call(ann_f, ann_args) = &self.insts[ann_i as usize].op else {
            return None;
        };
        if self.funcs[*ann_f as usize].name != "dx.op.annotateHandle" || ann_args.len() != 3 {
            return None;
        }
        let props_vec = self.decode_const_i32_fields(ann_args[2], 2)?;
        let props = (props_vec[0], props_vec[1]);
        let V::Inst(mk_i) = ann_args[1] else {
            return None;
        };
        let Op::Call(mk_f, mk_args) = &self.insts[mk_i as usize].op else {
            return None;
        };
        if self.funcs[*mk_f as usize].name != "dx.op.createHandleFromBinding" || mk_args.len() != 4
        {
            return None;
        }
        if self.int_value(mk_args[3]) != Some(0) {
            return None;
        }
        let bvec = self.decode_const_i32_fields(mk_args[1], 4)?;
        if bvec[3] != 2 {
            return None;
        }
        let idx_expr = match mk_args[2] {
            V::Const(_) => exprs.intern(ExprDef::Const(mk_args[2]), 0, Some(mk_args[2])),
            V::Inst(k) => inst_expr[k as usize]?,
            _ => return None,
        };
        let st = exprs.stage(idx_expr).max(exprs.stage(reg_expr));
        Some(([bvec[0], bvec[1], bvec[2], bvec[3]], idx_expr, props, reg_expr, st))
    }

    fn classify_uniform_raw_load(
        &self,
        args: &[V],
        any_buf_stores: bool,
        exprs: &mut ExprTable,
        inst_expr: &[Option<ExprId>],
    ) -> Option<(SourceKey, ExprId, u8, u32, u8)> {
        if args.len() != 6 {
            return None;
        }
        let off_expr = match args[2] {
            V::Const(_) => exprs.intern(ExprDef::Const(args[2]), 0, Some(args[2])),
            V::Inst(k) => inst_expr[k as usize]?,
            _ => return None,
        };
        let orig_mask = self.int_value(args[4])? as u8;
        if !matches!(orig_mask, 1 | 3 | 7 | 15) {
            return None;
        }
        let align = (self.int_value(args[5])? as u32).clamp(4, 16);

        let V::Inst(ann_i) = args[1] else { return None };
        let Op::Call(ann_f, ann_args) = &self.insts[ann_i as usize].op else {
            return None;
        };
        if self.funcs[*ann_f as usize].name != "dx.op.annotateHandle" || ann_args.len() != 3 {
            return None;
        }
        let props_vec = self.decode_const_i32_fields(ann_args[2], 2)?;
        let props = (props_vec[0], props_vec[1]);
        if props != (11, 0) {
            return None;
        }

        let V::Inst(mk_i) = ann_args[1] else {
            return None;
        };
        let Op::Call(mk_f, mk_args) = &self.insts[mk_i as usize].op else {
            return None;
        };
        let mk_name = self.funcs[*mk_f as usize].name.as_str();
        if mk_name == "dx.op.createHandleFromBinding" && mk_args.len() == 4 {
            if self.int_value(mk_args[3]) != Some(0) {
                return None;
            }
            let bvec = self.decode_const_i32_fields(mk_args[1], 4)?;
            if bvec[3] != 0 {
                return None;
            }
            let is_host_table = bvec[2] == ROOT_CBV_SPACE as i32
                && [SLOT_TABLES as i32, SLOT_SHIFTS as i32, SLOT_STRIDES as i32].contains(&bvec[0])
                && bvec[0] == bvec[1];
            if any_buf_stores && !is_host_table {
                return None;
            }
            let idx_expr = match mk_args[2] {
                V::Const(_) => exprs.intern(ExprDef::Const(mk_args[2]), 0, Some(mk_args[2])),
                V::Inst(k) => inst_expr[k as usize]?,
                _ => return None,
            };
            let st = exprs.stage(idx_expr).max(exprs.stage(off_expr));
            Some((
                SourceKey::Binding {
                    bind: [bvec[0], bvec[1], bvec[2], bvec[3]],
                    index: idx_expr,
                    props,
                },
                off_expr,
                st,
                align,
                orig_mask,
            ))
        } else if mk_name == "dx.op.createHandleFromHeap" && mk_args.len() == 4 {
            if any_buf_stores {
                return None;
            }
            if self.int_value(mk_args[2]) != Some(0) || self.int_value(mk_args[3]) != Some(0) {
                return None;
            }
            let slot_expr = match mk_args[1] {
                V::Const(_) => exprs.intern(ExprDef::Const(mk_args[1]), 0, Some(mk_args[1])),
                V::Inst(k) => inst_expr[k as usize]?,
                _ => return None,
            };
            let st = exprs.stage(slot_expr).max(exprs.stage(off_expr));
            Some((
                SourceKey::Heap {
                    slot: slot_expr,
                    props,
                },
                off_expr,
                st,
                align,
                orig_mask,
            ))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{SLOT_SHIFTS, SLOT_TABLES, Shader, flags};
    use std::fs;
    use std::path::Path;

    fn independent_cc120_resident_ctas(cta_threads: u32, user_smem_bytes: u32) -> u32 {
        assert!((1..=1024).contains(&cta_threads));
        if user_smem_bytes > 99 * 1024 {
            return 0;
        }
        let warps_per_cta = (cta_threads + 31) / 32;
        let by_warps = 48 / warps_per_cta;
        let by_threads = 1536 / cta_threads;
        let by_blocks = 32;
        let hw_cap = by_warps.min(by_threads).min(by_blocks);

        let aligned_user = if user_smem_bytes == 0 {
            0
        } else {
            ((user_smem_bytes + 127) / 128) * 128
        };
        let per_block = aligned_user + 1024;
        let carveouts_bytes: [u32; 6] = [0, 8 * 1024, 16 * 1024, 32 * 1024, 64 * 1024, 100 * 1024];
        let mut best = 0;
        for c in carveouts_bytes {
            best = best.max((c / per_block).min(hw_cap));
        }
        best
    }

    #[test]
    fn sm120_occupancy_ceiling_never_regresses_ctas_under_100kb_carveout() {
        assert_eq!(Module::sm120_lds_byte_ceiling(32, 0), 2176);
        assert_eq!(independent_cc120_resident_ctas(32, 2176), 32);
        assert!(independent_cc120_resident_ctas(32, 2176 + 128) < 32);

        assert_eq!(Module::sm120_lds_byte_ceiling(64, 130), 3200);
        assert_eq!(Module::sm120_lds_byte_ceiling(64, 386), 3200);
        assert_eq!(independent_cc120_resident_ctas(64, 3200), 24);
        assert!(independent_cc120_resident_ctas(64, 3200 + 128) < 24);

        for cta_threads in [32, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024] {
            for existing_dwords in (0..=4096).step_by(32) {
                let ceil = Module::sm120_lds_byte_ceiling(cta_threads, existing_dwords);
                let existing_bytes = existing_dwords * 4;
                if ceil > existing_bytes {
                    let before_ctas = independent_cc120_resident_ctas(cta_threads, existing_bytes);
                    let after_ctas = independent_cc120_resident_ctas(cta_threads, ceil);
                    assert_eq!(
                        after_ctas, before_ctas,
                        "CTA occupancy regressed for threads={cta_threads}, existing_bytes={existing_bytes}, ceil={ceil}"
                    );
                    if ceil < 16_384 {
                        assert!(
                            independent_cc120_resident_ctas(cta_threads, ceil + 128) < before_ctas,
                            "ceiling {ceil} was not tight for threads={cta_threads}, existing_bytes={existing_bytes}"
                        );
                    }
                }
            }
        }
        assert_eq!(Module::sm120_lds_byte_ceiling(256, 4096), 0);
    }

    #[test]
    fn guarded_conditional_heap_and_root_loads_are_not_speculatively_hoisted() {
        {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.wave_size = Some(32);
            s.user_data = 4;

            let e = s.entry;
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let ud_h = s.user_data_handle();
            let zero = s.m.i32(0);
            let cbuf = s.op(
                e,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[ud_h, zero],
            );
            let unproven_slot = s.m.extract(e, cbuf, 0);
            let trip = s.m.extract(e, cbuf, 1);

            let loop_hdr = s.m.new_block();
            let exit_blk = s.m.new_block();
            let has_work = s.m.cmp(e, pred::IUGT, trip, zero);
            s.m.terminate(e, Term::CondBr(has_work, loop_hdr, exit_blk));

            let iv = s.m.phi(loop_hdr, i32t);
            let acc = s.m.phi(loop_hdr, i32t);
            let mut sum = acc;
            let heap_srv = s.heap_handle(loop_hdr, unproven_slot, false, false, (11, 0));
            let iu = s.m.undef(i32t);
            let m1 = s.m.i8(1);
            let a4 = s.m.i32(4);
            for k in 0..20u32 {
                let off_k = s.m.i32(k * 4);
                let ld = s.op(
                    loop_hdr,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    s.t.res_ret,
                    139,
                    &[heap_srv, off_k, iu, m1, a4],
                );
                let fv = s.m.extract(loop_hdr, ld, 0);
                let val = s.m.cast(loop_hdr, Cast::Bitcast, fv, i32t);
                sum = s.m.bin(loop_hdr, Bin::Add, sum, val);
                let _ = f32t;
            }
            let one = s.m.i32(1);
            let next_iv = s.m.bin(loop_hdr, Bin::Add, iv, one);
            let cont = s.m.cmp(loop_hdr, pred::IULT, next_iv, trip);
            s.m.set_phi(iv, vec![(zero, e), (next_iv, loop_hdr)]);
            s.m.set_phi(acc, vec![(zero, e), (sum, loop_hdr)]);
            s.m.terminate(loop_hdr, Term::CondBr(cont, loop_hdr, exit_blk));

            let out_phi = s.m.phi(exit_blk, i32t);
            s.m.set_phi(out_phi, vec![(zero, e), (sum, loop_hdr)]);
            let uav_tex = s.heap_handle(exit_blk, one, false, false, (2 | 0x1000, 1033));
            let fv_out = s.m.cast(exit_blk, Cast::Bitcast, out_phi, f32t);
            let m15 = s.m.i8(15);
            s.op(
                exit_blk,
                "textureStore.f32",
                Attr::NoUnwind,
                s.t.void,
                67,
                &[uav_tex, zero, zero, iu, fv_out, fv_out, fv_out, fv_out, m15],
            );
            s.m.terminate(exit_blk, Term::Ret);

            let mut lds = None;
            let mut lds_dwords = 0;
            let changed = s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds, &mut lds_dwords);
            assert!(
                !changed && lds.is_none() && lds_dwords == 0,
                "guarded unproven heap descriptor loads must NOT be speculatively hoisted"
            );
        }

        {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.wave_size = Some(32);
            s.user_data = 4;

            let e = s.entry;
            let i32t = s.t.i32;
            let f32t = s.t.f32;
            let zero = s.m.i32(0);
            let one = s.m.i32(1);
            let iu = s.m.undef(i32t);
            let m1 = s.m.i8(1);
            let a4 = s.m.i32(4);
            let root_srv = s.root_srv_handle(0);
            let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let hdr_ld = s.op(
                e,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_ret_i32,
                139,
                &[root_srv, zero, iu, m1, a4],
            );
            let trip = s.m.extract(e, hdr_ld, 0);

            let loop_hdr = s.m.new_block();
            let exit_blk = s.m.new_block();
            let has_work = s.m.cmp(e, pred::IUGT, trip, zero);
            s.m.terminate(e, Term::CondBr(has_work, loop_hdr, exit_blk));

            let iv = s.m.phi(loop_hdr, i32t);
            let acc = s.m.phi(loop_hdr, i32t);
            let mut sum = acc;
            for k in 1..=20u32 {
                let off_k = s.m.i32(k * 4);
                let ld = s.op(
                    loop_hdr,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    s.t.res_ret,
                    139,
                    &[root_srv, off_k, iu, m1, a4],
                );
                let fv = s.m.extract(loop_hdr, ld, 0);
                let val = s.m.cast(loop_hdr, Cast::Bitcast, fv, i32t);
                sum = s.m.bin(loop_hdr, Bin::Add, sum, val);
            }
            let next_iv = s.m.bin(loop_hdr, Bin::Add, iv, one);
            let cont = s.m.cmp(loop_hdr, pred::IULT, next_iv, trip);
            s.m.set_phi(iv, vec![(zero, e), (next_iv, loop_hdr)]);
            s.m.set_phi(acc, vec![(zero, e), (sum, loop_hdr)]);
            s.m.terminate(loop_hdr, Term::CondBr(cont, loop_hdr, exit_blk));

            let out_phi = s.m.phi(exit_blk, i32t);
            s.m.set_phi(out_phi, vec![(zero, e), (sum, loop_hdr)]);
            let uav_tex = s.heap_handle(exit_blk, one, false, false, (2 | 0x1000, 1033));
            let fv_out = s.m.cast(exit_blk, Cast::Bitcast, out_phi, f32t);
            let m15 = s.m.i8(15);
            s.op(
                exit_blk,
                "textureStore.f32",
                Attr::NoUnwind,
                s.t.void,
                67,
                &[uav_tex, zero, zero, iu, fv_out, fv_out, fv_out, fv_out, m15],
            );
            s.m.terminate(exit_blk, Term::Ret);

            let mut lds = None;
            let mut lds_dwords = 0;
            let changed = s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds, &mut lds_dwords);
            assert!(
                !changed && lds.is_none() && lds_dwords == 0,
                "guarded Root SRV offsets must NOT be speculatively hoisted"
            );
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum GateSource {
        Heap,
        SlotShifts,
        TitleRootSrv,
    }

    #[derive(Clone, Copy, Debug)]
    enum GateOffset {
        Const,
        MaskedDwords,
        UnboundedDwords,
        UnalignedMasked,
    }

    fn preload_gate_case(
        source: GateSource,
        entry_load: bool,
        guarded: bool,
        offset: GateOffset,
    ) -> Option<u32> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.wave_size = Some(32);
        s.user_data = 4;

        let e = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let ud_h = s.user_data_handle();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let iu = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);
        let cbuf = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud_h, zero]);
        let slot = s.m.extract(e, cbuf, 0);
        let trip = s.m.extract(e, cbuf, 1);
        let base = s.m.extract(e, cbuf, 2);

        let source_handle = |s: &mut Shader, block: usize| match source {
            GateSource::Heap => s.heap_handle(block, slot, false, false, (11, 0)),
            GateSource::SlotShifts => s.root_srv_handle(SLOT_SHIFTS),
            GateSource::TitleRootSrv => s.root_srv_handle(0),
        };
        let mut sum0 = zero;
        if entry_load {
            let h = source_handle(&mut s, e);
            let ld = s.op(e, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, zero, iu, m1, a4]);
            let fv = s.m.extract(e, ld, 0);
            sum0 = s.m.cast(e, Cast::Bitcast, fv, i32t);
        }

        let loop_hdr = s.m.new_block();
        let exit_blk = s.m.new_block();
        if guarded {
            let has_work = s.m.cmp(e, pred::IUGT, trip, zero);
            s.m.terminate(e, Term::CondBr(has_work, loop_hdr, exit_blk));
        } else {
            s.m.terminate(e, Term::Br(loop_hdr));
        }

        let iv = s.m.phi(loop_hdr, i32t);
        let acc = s.m.phi(loop_hdr, i32t);
        let mut sum = acc;
        let h = source_handle(&mut s, loop_hdr);
        let dword_base = match offset {
            GateOffset::Const => zero,
            GateOffset::MaskedDwords | GateOffset::UnalignedMasked => {
                let mask = s.m.i32(0xffff);
                s.m.bin(loop_hdr, Bin::And, base, mask)
            }
            GateOffset::UnboundedDwords => base,
        };
        let byte_base = match offset {
            GateOffset::UnalignedMasked => dword_base,
            _ => {
                let two = s.m.i32(2);
                s.m.bin(loop_hdr, Bin::Shl, dword_base, two)
            }
        };
        for k in 1..=20u32 {
            let off_k = s.m.i32(k * 4);
            let off = s.m.bin(loop_hdr, Bin::Add, byte_base, off_k);
            let ld = s.op(loop_hdr, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, off, iu, m1, a4]);
            let fv = s.m.extract(loop_hdr, ld, 0);
            let val = s.m.cast(loop_hdr, Cast::Bitcast, fv, i32t);
            sum = s.m.bin(loop_hdr, Bin::Add, sum, val);
        }
        let next_iv = s.m.bin(loop_hdr, Bin::Add, iv, one);
        let cont = s.m.cmp(loop_hdr, pred::IULT, next_iv, trip);
        s.m.set_phi(iv, vec![(zero, e), (next_iv, loop_hdr)]);
        s.m.set_phi(acc, vec![(sum0, e), (sum, loop_hdr)]);
        s.m.terminate(loop_hdr, Term::CondBr(cont, loop_hdr, exit_blk));

        let out_phi = s.m.phi(exit_blk, i32t);
        if guarded {
            s.m.set_phi(out_phi, vec![(sum0, e), (sum, loop_hdr)]);
        } else {
            s.m.set_phi(out_phi, vec![(sum, loop_hdr)]);
        }
        let uav_tex = s.heap_handle(exit_blk, one, false, false, (2 | 0x1000, 1033));
        let fv_out = s.m.cast(exit_blk, Cast::Bitcast, out_phi, f32t);
        let m15 = s.m.i8(15);
        s.op(
            exit_blk,
            "textureStore.f32",
            Attr::NoUnwind,
            s.t.void,
            67,
            &[uav_tex, zero, zero, iu, fv_out, fv_out, fv_out, fv_out, m15],
        );
        s.m.terminate(exit_blk, Term::Ret);

        let mut lds = None;
        let mut lds_dwords = 0;
        let changed = s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds, &mut lds_dwords);
        assert_eq!(changed, lds.is_some());
        changed.then_some(lds_dwords)
    }

    #[test]
    fn preload_gate_hoists_only_loads_that_run_or_are_bounds_safe() {
        use GateOffset::*;
        use GateSource::*;
        let cases = [
            (Heap, false, false, Const, Some(20)),
            (Heap, false, true, Const, None),
            (Heap, true, true, Const, Some(20)),
            (Heap, true, true, UnboundedDwords, Some(20)),
            (Heap, true, true, UnalignedMasked, None),
            (TitleRootSrv, false, false, Const, Some(20)),
            (TitleRootSrv, true, false, UnboundedDwords, Some(20)),
            (TitleRootSrv, true, true, Const, None),
            (TitleRootSrv, true, true, MaskedDwords, None),
            (SlotShifts, false, false, UnboundedDwords, Some(20)),
            (SlotShifts, false, true, MaskedDwords, None),
            (SlotShifts, true, true, Const, Some(20)),
            (SlotShifts, true, true, MaskedDwords, Some(20)),
            (SlotShifts, true, true, UnboundedDwords, None),
            (SlotShifts, true, true, UnalignedMasked, None),
        ];
        let wrong: Vec<String> = cases
            .into_iter()
            .filter_map(|(source, entry_load, guarded, offset, want)| {
                let got = preload_gate_case(source, entry_load, guarded, offset);
                (got != want).then(|| {
                    format!("{source:?} entry_load={entry_load} guarded={guarded} {offset:?}: {got:?} != {want:?}")
                })
            })
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn buffer_store_hazard_blocks_heap_srv_but_allows_host_tables() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.wave_size = Some(32);
        s.user_data = 4;

        let e = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let ud_h = s.user_data_handle();
        let zero = s.m.i32(0);
        let cbuf = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud_h, zero]);
        let base_ud = s.m.extract(e, cbuf, 0);
        let trip = s.m.extract(e, cbuf, 1);
        let t252_h = s.root_srv_handle(SLOT_TABLES);
        let uav_h = s.heap_handle(e, zero, false, false, (11 | 0x1000, 0));

        let loop_hdr = s.m.new_block();
        let exit_blk = s.m.new_block();
        s.m.terminate(e, Term::Br(loop_hdr));

        let iv = s.m.phi(loop_hdr, i32t);
        let acc = s.m.phi(loop_hdr, i32t);
        let mut sum = acc;
        let iu = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);

        for k in 0..16u32 {
            let off_k = s.m.i32(k * 4);
            let t_off = s.m.bin(loop_hdr, Bin::Add, base_ud, off_k);
            let r_tbl = s.op(
                loop_hdr,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[t252_h, t_off, iu, m1, a4],
            );
            let tbl_f = s.m.extract(loop_hdr, r_tbl, 0);
            let tbl_i = s.m.cast(loop_hdr, Cast::Bitcast, tbl_f, i32t);
            sum = s.m.bin(loop_hdr, Bin::Add, sum, tbl_i);

            let slot_k = s.m.i32(100 + k);
            let heap_h = s.heap_handle(loop_hdr, slot_k, false, false, (11, 0));
            let r_hp = s.op(
                loop_hdr,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[heap_h, off_k, iu, m1, a4],
            );
            let hp_f = s.m.extract(loop_hdr, r_hp, 0);
            let hp_i = s.m.cast(loop_hdr, Cast::Bitcast, hp_f, i32t);
            sum = s.m.bin(loop_hdr, Bin::Add, sum, hp_i);
        }

        let one = s.m.i32(1);
        let next_iv = s.m.bin(loop_hdr, Bin::Add, iv, one);
        s.m.set_phi(iv, vec![(zero, e), (next_iv, loop_hdr)]);
        s.m.set_phi(acc, vec![(zero, e), (sum, loop_hdr)]);
        let cond = s.m.cmp(loop_hdr, pred::IULT, next_iv, trip);
        s.m.terminate(loop_hdr, Term::CondBr(cond, loop_hdr, exit_blk));

        let sum_f = s.m.cast(exit_blk, Cast::Bitcast, sum, f32t);
        let u_f = s.m.undef(f32t);
        s.op(
            exit_blk,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav_h, zero, iu, sum_f, u_f, u_f, u_f, m1, a4],
        );
        s.m.terminate(exit_blk, Term::Ret);

        assert!(s.m.has_any_buffer_stores());
        let mut lds_g = None;
        let mut lds_dw = 0u32;
        let changed = s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds_g, &mut lds_dw);
        assert!(changed, "host table t252 loads should still preload");
        assert_eq!(
            lds_dw, 16,
            "only the 16 t252 dwords may preload when buffer stores exist; 16 heap SRV dwords must stay in-loop"
        );
    }

    #[test]
    fn dynamic_division_in_loop_is_not_speculatively_hoisted() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.wave_size = Some(32);
        s.user_data = 4;

        let e = s.entry;
        let i32t = s.t.i32;
        let ud_h = s.user_data_handle();
        let zero = s.m.i32(0);
        let cbuf = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud_h, zero]);
        let denom = s.m.extract(e, cbuf, 0);
        let trip = s.m.extract(e, cbuf, 1);
        let t252_h = s.root_srv_handle(SLOT_TABLES);

        let loop_hdr = s.m.new_block();
        let exit_blk = s.m.new_block();
        s.m.terminate(e, Term::Br(loop_hdr));
        let iv = s.m.phi(loop_hdr, i32t);
        let acc = s.m.phi(loop_hdr, i32t);
        let mut sum = acc;
        let iu = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);

        for k in 1..=20u32 {
            let num = s.m.i32(k * 64);
            let q = s.m.bin(loop_hdr, Bin::UDiv, num, denom);
            let r_tbl = s.op(
                loop_hdr,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[t252_h, q, iu, m1, a4],
            );
            let f = s.m.extract(loop_hdr, r_tbl, 0);
            let v = s.m.cast(loop_hdr, Cast::Bitcast, f, i32t);
            sum = s.m.bin(loop_hdr, Bin::Add, sum, v);
        }
        let one = s.m.i32(1);
        let next_iv = s.m.bin(loop_hdr, Bin::Add, iv, one);
        s.m.set_phi(iv, vec![(zero, e), (next_iv, loop_hdr)]);
        s.m.set_phi(acc, vec![(zero, e), (sum, loop_hdr)]);
        let cond = s.m.cmp(loop_hdr, pred::IULT, next_iv, trip);
        s.m.terminate(loop_hdr, Term::CondBr(cond, loop_hdr, exit_blk));
        s.m.terminate(exit_blk, Term::Ret);

        let mut lds_g = None;
        let mut lds_dw = 0u32;
        assert!(
            !s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds_g, &mut lds_dw),
            "dynamic UDiv must not be hoisted unconditionally to entry"
        );
    }

    fn load_vsh2_compute_ll_into_shader(ll_text: &str) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        s.user_data = 8;
        s.samplers = 8;
        s.cmp_samplers = 0x80;
        s.flags = flags::TYPED_UAV_LOADS
            | flags::WAVE_OPS
            | flags::INT64
            | flags::RESOURCE_HEAP
            | flags::RAW_BUFFERS;
        let _ = s.root_srv_handle(SLOT_TABLES);
        let _ = s.root_srv_handle(SLOT_SHIFTS);

        let i1t = s.t.i1;
        let i8t = s.m.int(8);
        let i16t = s.m.int(16);
        let i32t = s.t.i32;
        let i64t = s.m.int(64);
        let f16t = s.m.half();
        let f32t = s.t.f32;
        let void_ty = s.t.void;
        let handle_ty = s.t.handle;
        let props_ty = s.t.props;
        let bind_ty = s.t.bind;
        let cbuf_ret = s.t.cbuf_ret;
        let res_ret_f32 = s.t.res_ret;
        let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let mut globals_map: HashMap<String, V> = HashMap::default();
        for line in ll_text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('@')
                && let Some((gname, rest)) = trimmed.split_once(" = internal constant [")
                && let Some((_, elems_part)) = rest.split_once("] [")
                && let Some((elems_str, _)) = elems_part.split_once(']')
            {
                let mut vals = Vec::new();
                for item in elems_str.split(',') {
                    let num_s = item.trim().strip_prefix("i32 ").unwrap().trim();
                    let n: i32 = num_s.parse().unwrap();
                    vals.push(s.m.i32(n as u32));
                }
                let arr_ty = s.m.array(vals.len() as u32, i32t);
                let init = s.m.aggregate(arr_ty, &vals);
                let g = s.m.constant_global(&gname[1..], init);
                globals_map.insert(gname.to_owned(), g);
            }
        }

        let mut func_attrs: HashMap<String, Attr> = HashMap::default();
        let mut attr_groups: HashMap<String, Attr> = HashMap::default();
        for line in ll_text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("attributes #")
                && let Some((id, body)) = rest.split_once('=')
            {
                let tag = format!("#{}", id.trim());
                let attr = if body.contains("readnone") {
                    Attr::ReadNone
                } else if body.contains("readonly") {
                    Attr::ReadOnly
                } else if body.contains("noduplicate") {
                    Attr::NoDuplicate
                } else {
                    Attr::NoUnwind
                };
                attr_groups.insert(tag, attr);
            }
        }
        for line in ll_text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("declare ")
                && let Some(at_pos) = rest.find('@')
            {
                let after_at = &rest[at_pos + 1..];
                let fname = &after_at[..after_at.find('(').unwrap()];
                let attr_tag = t.rsplit_once(' ').map(|x| x.1).unwrap_or("");
                let attr = attr_groups.get(attr_tag).copied().unwrap_or(Attr::NoUnwind);
                func_attrs.insert(fname.to_owned(), attr);
            }
        }

        let parse_ty = |ts: &str, m: &mut Module| -> Ty {
            match ts.trim() {
                "void" => void_ty,
                "i1" => i1t,
                "i8" => i8t,
                "i16" => i16t,
                "i32" => i32t,
                "i64" => i64t,
                "half" => f16t,
                "float" => f32t,
                "%dx.types.Handle" => handle_ty,
                "%dx.types.ResourceProperties" => props_ty,
                "%dx.types.ResBind" => bind_ty,
                "%dx.types.CBufRet.i32" => cbuf_ret,
                "%dx.types.ResRet.f32" => res_ret_f32,
                "%dx.types.ResRet.i32" => res_ret_i32,
                "i32*" => m.ptr(i32t),
                other => panic!("unhandled LL type: {other}"),
            }
        };

        let (_, after_main) = ll_text.split_once("define void @main() {\n").unwrap();
        let (body_str, _) = after_main.split_once("\n}").unwrap();

        let mut label_to_blk: HashMap<usize, usize> = HashMap::default();
        label_to_blk.insert(0, s.entry);
        for raw_line in body_str.lines() {
            let line = raw_line.trim();
            if let Some(rest) = line.strip_prefix("; <label>:") {
                let num_end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
                let lbl: usize = rest[..num_end].parse().unwrap();
                let blk = s.m.new_block();
                label_to_blk.insert(lbl, blk);
            }
        }

        let parse_val = |tok: &str, ty: Ty, m: &mut Module, vals: &HashMap<usize, V>, globals: &HashMap<String, V>| -> V {
            let tok = tok.trim();
            if let Some(rest) = tok.strip_prefix('%') {
                let id: usize = rest.parse().unwrap();
                return *vals.get(&id).unwrap_or_else(|| panic!("missing %{id}"));
            }
            if tok.starts_with('@') {
                return *globals.get(tok).unwrap_or_else(|| panic!("missing global {tok}"));
            }
            if tok == "undef" {
                return m.undef(ty);
            }
            if tok == "true" {
                return m.bool(true);
            }
            if tok == "false" {
                return m.bool(false);
            }
            if let Some(rest) = tok.strip_prefix("{ ") {
                let inner = rest.strip_suffix(" }").unwrap();
                let mut fields = Vec::new();
                for part in inner.split(',') {
                    let (fty_s, fval_s) = part.trim().split_once(' ').unwrap();
                    let fty = match fty_s.trim() {
                        "i32" => i32t,
                        "i8" => i8t,
                        other => panic!("agg field ty {other}"),
                    };
                    let n: i64 = fval_s.trim().parse().unwrap();
                    fields.push(m.int_const(fty, n));
                }
                return m.aggregate(ty, &fields);
            }
            if ty == f32t {
                if let Some(hex) = tok.strip_prefix("0x") {
                    let bits64 = u64::from_str_radix(hex, 16).unwrap();
                    let f = f64::from_bits(bits64) as f32;
                    return m.f32(f.to_bits());
                }
                let f: f32 = tok.parse().unwrap_or_else(|e| panic!("float `{tok}`: {e}"));
                return m.f32(f.to_bits());
            }
            let n: i64 = tok.parse().unwrap_or_else(|e| panic!("int `{tok}`: {e}"));
            m.int_const(ty, n)
        };

        let mut ssa_vals: HashMap<usize, V> = HashMap::default();
        let mut pending_phis: Vec<(V, Ty, String)> = Vec::new();
        let mut cur_blk = s.entry;
        for raw_line in body_str.lines() {
            let no_comment = raw_line.split("  ;").next().unwrap().trim();
            if no_comment.is_empty() {
                continue;
            }
            if let Some(rest) = raw_line.trim().strip_prefix("; <label>:") {
                let num_end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
                let lbl: usize = rest[..num_end].parse().unwrap();
                cur_blk = label_to_blk[&lbl];
                continue;
            }
            if let Some((lhs, rhs)) = no_comment.split_once(" = ")
                && let Some(phi_rest) = rhs.strip_prefix("phi ")
            {
                let id: usize = lhs.strip_prefix('%').unwrap().parse().unwrap();
                let bracket_pos = phi_rest.find('[').unwrap();
                let pty = parse_ty(&phi_rest[..bracket_pos], &mut s.m);
                let pv = s.m.phi(cur_blk, pty);
                ssa_vals.insert(id, pv);
                pending_phis.push((pv, pty, phi_rest[bracket_pos..].to_owned()));
            }
        }

        cur_blk = s.entry;
        for raw_line in body_str.lines() {
            if let Some(rest) = raw_line.trim().strip_prefix("; <label>:") {
                let num_end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
                let lbl: usize = rest[..num_end].parse().unwrap();
                cur_blk = label_to_blk[&lbl];
                continue;
            }
            let line = raw_line.split("  ;").next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            if line == "ret void" {
                s.m.terminate(cur_blk, Term::Ret);
                continue;
            }
            if let Some(br_rest) = line.strip_prefix("br ") {
                if let Some(lbl_s) = br_rest.strip_prefix("label %") {
                    let t: usize = lbl_s.trim().parse().unwrap();
                    s.m.terminate(cur_blk, Term::Br(label_to_blk[&t]));
                } else {
                    let parts: Vec<&str> = br_rest.split(',').collect();
                    let cond_s = parts[0].trim().strip_prefix("i1 ").unwrap();
                    let cond_v = parse_val(cond_s, i1t, &mut s.m, &ssa_vals, &globals_map);
                    let t: usize = parts[1].trim().strip_prefix("label %").unwrap().parse().unwrap();
                    let f: usize = parts[2].trim().strip_prefix("label %").unwrap().parse().unwrap();
                    s.m.terminate(cur_blk, Term::CondBr(cond_v, label_to_blk[&t], label_to_blk[&f]));
                }
                continue;
            }

            let (dst_id, rhs) = if let Some((l, r)) = line.split_once(" = ") {
                (Some(l.strip_prefix('%').unwrap().parse::<usize>().unwrap()), r.trim())
            } else {
                (None, line)
            };

            if rhs.starts_with("phi ") {
                continue;
            }

            let split_top_commas = |s_in: &str| -> Vec<String> {
                let mut out = Vec::new();
                let mut depth = 0i32;
                let mut start = 0usize;
                for (i, ch) in s_in.char_indices() {
                    match ch {
                        '{' | '(' | '[' => depth += 1,
                        '}' | ')' | ']' => depth -= 1,
                        ',' if depth == 0 => {
                            out.push(s_in[start..i].trim().to_owned());
                            start = i + 1;
                        }
                        _ => {}
                    }
                }
                let tail = s_in[start..].trim();
                if !tail.is_empty() {
                    out.push(tail.to_owned());
                }
                out
            };

            if let Some(call_rest) = rhs.strip_prefix("call ") {
                let at_pos = call_rest.find('@').unwrap();
                let ret_ty = parse_ty(&call_rest[..at_pos], &mut s.m);
                let after_at = &call_rest[at_pos + 1..];
                let open_p = after_at.find('(').unwrap();
                let close_p = after_at.rfind(')').unwrap();
                let fname = &after_at[..open_p];
                let args_str = &after_at[open_p + 1..close_p];
                let raw_args = split_top_commas(args_str);
                let mut param_tys = Vec::with_capacity(raw_args.len());
                let mut arg_vals = Vec::with_capacity(raw_args.len());
                for a in &raw_args {
                    let (aty_s, aval_s) = if let Some(p) = a.strip_prefix("%dx.types.ResBind ") {
                        ("%dx.types.ResBind", p)
                    } else if let Some(p) = a.strip_prefix("%dx.types.ResourceProperties ") {
                        ("%dx.types.ResourceProperties", p)
                    } else {
                        a.split_once(' ').unwrap()
                    };
                    let aty = parse_ty(aty_s, &mut s.m);
                    param_tys.push(aty);
                    arg_vals.push(parse_val(aval_s, aty, &mut s.m, &ssa_vals, &globals_map));
                }
                let fty = s.m.func_ty(ret_ty, param_tys);
                s.m.ptr(fty);
                let attr = func_attrs.get(fname).copied().unwrap_or(Attr::NoUnwind);
                let f = s.m.function(fname, fty, Some(attr), false);
                let res = s.m.call(cur_blk, f, arg_vals);
                if let Some(id) = dst_id {
                    ssa_vals.insert(id, res);
                }
                continue;
            }

            if let Some(ext_rest) = rhs.strip_prefix("extractvalue ") {
                let parts = split_top_commas(ext_rest);
                let (aty_s, aval_s) = parts[0].split_once(' ').unwrap();
                let aty = parse_ty(aty_s, &mut s.m);
                let av = parse_val(aval_s, aty, &mut s.m, &ssa_vals, &globals_map);
                let idx: u32 = parts[1].parse().unwrap();
                let res = s.m.extract(cur_blk, av, idx);
                ssa_vals.insert(dst_id.unwrap(), res);
                continue;
            }

            if let Some(sel_rest) = rhs.strip_prefix("select ") {
                let parts = split_top_commas(sel_rest);
                let cv = parse_val(parts[0].strip_prefix("i1 ").unwrap(), i1t, &mut s.m, &ssa_vals, &globals_map);
                let (tty_s, tval_s) = parts[1].split_once(' ').unwrap();
                let tty = parse_ty(tty_s, &mut s.m);
                let tv = parse_val(tval_s, tty, &mut s.m, &ssa_vals, &globals_map);
                let (_, fval_s) = parts[2].split_once(' ').unwrap();
                let fv = parse_val(fval_s, tty, &mut s.m, &ssa_vals, &globals_map);
                let res = s.m.select(cur_blk, cv, tv, fv);
                ssa_vals.insert(dst_id.unwrap(), res);
                continue;
            }

            if let Some(gep_rest) = rhs.strip_prefix("getelementptr ") {
                let gep_rest = gep_rest.strip_prefix("inbounds ").unwrap_or(gep_rest);
                let parts = split_top_commas(gep_rest);
                let (_, pval_s) = parts[1].rsplit_once(' ').unwrap();
                let pv = *globals_map.get(pval_s).unwrap();
                let (_, idx_s) = parts[3].split_once(' ').unwrap();
                let idx_v = parse_val(idx_s, i32t, &mut s.m, &ssa_vals, &globals_map);
                let res = s.m.element(cur_blk, pv, idx_v);
                ssa_vals.insert(dst_id.unwrap(), res);
                continue;
            }

            if let Some(ld_rest) = rhs.strip_prefix("load ") {
                let parts = split_top_commas(ld_rest);
                let (_, pval_s) = parts[1].rsplit_once(' ').unwrap();
                let pv = parse_val(pval_s, i32t, &mut s.m, &ssa_vals, &globals_map);
                let res = s.m.load(cur_blk, pv);
                ssa_vals.insert(dst_id.unwrap(), res);
                continue;
            }

            if let Some(cmp_rest) = rhs.strip_prefix("icmp ").or_else(|| rhs.strip_prefix("fcmp ")) {
                let is_fcmp = rhs.starts_with("fcmp ");
                let cmp_rest = cmp_rest.strip_prefix("fast ").unwrap_or(cmp_rest);
                let (pred_s, rest2) = cmp_rest.split_once(' ').unwrap();
                let p_code = match (is_fcmp, pred_s) {
                    (false, "eq") => pred::EQ,
                    (false, "ne") => pred::NE,
                    (false, "ugt") => pred::IUGT,
                    (false, "uge") => pred::IUGE,
                    (false, "ult") => pred::IULT,
                    (false, "ule") => pred::IULE,
                    (false, "sgt") => pred::SGT,
                    (false, "sge") => pred::SGE,
                    (false, "slt") => pred::SLT,
                    (false, "sle") => pred::SLE,
                    (true, "oeq") => pred::OEQ,
                    (true, "ogt") => pred::OGT,
                    (true, "oge") => pred::OGE,
                    (true, "olt") => pred::OLT,
                    (true, "ole") => pred::OLE,
                    (true, "ord") => pred::ORD,
                    (true, "uno") => pred::UNO,
                    (true, "ueq") => pred::UEQ,
                    (true, "ugt") => pred::UGT,
                    (true, "uge") => pred::UGE,
                    (true, "ult") => pred::ULT,
                    (true, "ule") => pred::ULE,
                    (true, "une") => pred::UNE,
                    _ => panic!("unhandled cmp pred: {is_fcmp} {pred_s}"),
                };
                let (op_ty_s, ops_s) = rest2.split_once(' ').unwrap();
                let op_ty = parse_ty(op_ty_s, &mut s.m);
                let (a_s, b_s) = ops_s.split_once(',').unwrap();
                let av = parse_val(a_s, op_ty, &mut s.m, &ssa_vals, &globals_map);
                let bv = parse_val(b_s, op_ty, &mut s.m, &ssa_vals, &globals_map);
                let res = s.m.cmp(cur_blk, p_code, av, bv);
                ssa_vals.insert(dst_id.unwrap(), res);
                continue;
            }

            let (op_tok, rest_tok) = rhs.split_once(' ').unwrap();
            if let Some(cast_op) = match op_tok {
                "trunc" => Some(Cast::Trunc),
                "zext" => Some(Cast::ZExt),
                "sext" => Some(Cast::SExt),
                "fptoui" => Some(Cast::FpToUi),
                "fptosi" => Some(Cast::FpToSi),
                "uitofp" => Some(Cast::UiToFp),
                "sitofp" => Some(Cast::SiToFp),
                "fptrunc" => Some(Cast::FpTrunc),
                "fpext" => Some(Cast::FpExt),
                "bitcast" => Some(Cast::Bitcast),
                _ => None,
            } {
                let (src_part, dst_ty_s) = rest_tok.split_once(" to ").unwrap();
                let (src_ty_s, src_val_s) = src_part.split_once(' ').unwrap();
                let src_ty = parse_ty(src_ty_s, &mut s.m);
                let dst_ty = parse_ty(dst_ty_s, &mut s.m);
                let sv = parse_val(src_val_s, src_ty, &mut s.m, &ssa_vals, &globals_map);
                let res = s.m.cast(cur_blk, cast_op, sv, dst_ty);
                ssa_vals.insert(dst_id.unwrap(), res);
                continue;
            }

            let bin_op = match op_tok {
                "add" | "fadd" => Bin::Add,
                "sub" | "fsub" => Bin::Sub,
                "mul" | "fmul" => Bin::Mul,
                "udiv" => Bin::UDiv,
                "sdiv" | "fdiv" => Bin::SDiv,
                "urem" => Bin::URem,
                "shl" => Bin::Shl,
                "lshr" => Bin::LShr,
                "ashr" => Bin::AShr,
                "and" => Bin::And,
                "or" => Bin::Or,
                "xor" => Bin::Xor,
                other => panic!("unhandled LL op `{other}` in `{line}`"),
            };
            let rest_tok = rest_tok.strip_prefix("fast ").unwrap_or(rest_tok);
            let (ty_s, ops_s) = rest_tok.split_once(' ').unwrap();
            let bty = parse_ty(ty_s, &mut s.m);
            let (a_s, b_s) = ops_s.split_once(',').unwrap();
            let av = parse_val(a_s, bty, &mut s.m, &ssa_vals, &globals_map);
            let bv = parse_val(b_s, bty, &mut s.m, &ssa_vals, &globals_map);
            let res = s.m.bin(cur_blk, bin_op, av, bv);
            ssa_vals.insert(dst_id.unwrap(), res);
        }

        for (pv, pty, inc_str) in pending_phis {
            let mut inc = Vec::new();
            let mut cur = inc_str.as_str();
            while let Some(open_b) = cur.find('[') {
                let close_b = cur[open_b..].find(']').unwrap() + open_b;
                let pair = &cur[open_b + 1..close_b];
                let (v_s, b_s) = pair.split_once(',').unwrap();
                let vv = parse_val(v_s.trim(), pty, &mut s.m, &ssa_vals, &globals_map);
                let b_lbl: usize = b_s.trim().strip_prefix('%').unwrap().parse().unwrap();
                inc.push((vv, label_to_blk[&b_lbl]));
                cur = &cur[close_b + 1..];
            }
            s.m.set_phi(pv, inc);
        }

        s
    }

    #[test]
    fn e2_skips_single_warp_037ba4fa_vsh2_and_exports_both_arms() {
        let ll_path = std::env::var_os("LARP_LDS_PRELOAD_FIXTURE")
            .map_or_else(|| Path::new("fixtures/037ba4fa5aecbf89.compute.ll").to_path_buf(), Into::into);
        if ll_path.is_file() {
            let ll_text = fs::read_to_string(&ll_path).unwrap();
            let base_dxil = crate::emit::with_w5_e2_lds_preload(false, || {
                load_vsh2_compute_ll_into_shader(&ll_text).finish()
            });
            let opt_dxil = crate::emit::with_w5_e2_lds_preload(true, || {
                load_vsh2_compute_ll_into_shader(&ll_text).finish()
            });
            assert_eq!(
                base_dxil, opt_dxil,
                "037ba4fa5aecbf89 runs one warp per CTA and must not trigger W5-E2-LDS-PRELOAD"
            );

            if let Some(dir) = std::env::var_os("W5_EXPORT_DIR") {
                let root = std::path::PathBuf::from(dir);
                let b_dir = root.join("vsh2_037ba4fa_before");
                let a_dir = root.join("vsh2_037ba4fa_after");
                fs::create_dir_all(&b_dir).unwrap();
                fs::create_dir_all(&a_dir).unwrap();
                fs::write(b_dir.join("037ba4fa5aecbf89.compute.dxil"), &base_dxil).unwrap();
                fs::write(a_dir.join("037ba4fa5aecbf89.compute.dxil"), &opt_dxil).unwrap();
            }
        }
    }

    fn e2_parity_fixture(guarded: bool) -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.wave_size = Some(32);
        s.user_data = 4;
        s.flags = flags::RAW_BUFFERS;
        let e = s.entry;
        let i32t = s.t.i32;
        let ud_h = s.user_data_handle();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let two = s.m.i32(2);
        let iu = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);
        let load = |s: &mut Shader, block: usize, h: V, off: V| -> V {
            let r = s.op(block, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, off, iu, m1, a4]);
            let f = s.m.extract(block, r, 0);
            s.m.cast(block, Cast::Bitcast, f, i32t)
        };
        let cbuf = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud_h, zero]);
        let table_dword = s.m.extract(e, cbuf, 0);
        let trip = s.m.extract(e, cbuf, 1);
        let heap_slot = s.m.extract(e, cbuf, 2);
        let heap_dword = s.m.extract(e, cbuf, 3);
        let table_byte = s.m.bin(e, Bin::Shl, table_dword, two);
        let heap_byte = s.m.bin(e, Bin::Shl, heap_dword, two);
        let tid = s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let gid = s.op(e, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
        let tables = s.root_srv_handle(SLOT_TABLES);
        let shifts = s.root_srv_handle(SLOT_SHIFTS);

        let mut init = tid;
        if guarded {
            let heap = s.heap_handle(e, heap_slot, false, false, (11, 0));
            for (h, off) in [(tables, table_byte), (shifts, zero), (heap, heap_byte)] {
                let v = load(&mut s, e, h, off);
                init = s.m.bin(e, Bin::Add, init, v);
            }
        }
        let hdr = s.m.new_block();
        let exit = s.m.new_block();
        if guarded {
            let has_work = s.m.cmp(e, pred::IUGT, trip, zero);
            s.m.terminate(e, Term::CondBr(has_work, hdr, exit));
        } else {
            s.m.terminate(e, Term::Br(hdr));
        }
        let iv = s.m.phi(hdr, i32t);
        let acc = s.m.phi(hdr, i32t);
        let mut cur = acc;
        let low_byte = s.m.i32(255);
        for k in 0..E2_FIXTURE_TABLE_LOADS {
            let k_bytes = s.m.i32(k * 4);
            let off = s.m.bin(hdr, Bin::Add, table_byte, k_bytes);
            let v = load(&mut s, hdr, tables, off);
            let mixed = s.m.bin(hdr, Bin::Xor, v, iv);
            cur = s.m.bin(hdr, Bin::Add, cur, mixed);
            if k < E2_FIXTURE_CHAINED_LOADS {
                let idx = s.m.bin(hdr, Bin::And, v, low_byte);
                let chained = s.m.bin(hdr, Bin::Shl, idx, two);
                let w = load(&mut s, hdr, shifts, chained);
                cur = s.m.bin(hdr, Bin::Add, cur, w);
            }
        }
        let heap = s.heap_handle(hdr, heap_slot, false, false, (11, 0));
        for k in 0..E2_FIXTURE_HEAP_LOADS {
            let k_bytes = s.m.i32(k * 4);
            let off = s.m.bin(hdr, Bin::Add, heap_byte, k_bytes);
            let v = load(&mut s, hdr, heap, off);
            cur = s.m.bin(hdr, Bin::Add, cur, v);
        }
        let next = s.m.bin(hdr, Bin::Add, iv, one);
        s.m.set_phi(iv, vec![(zero, e), (next, hdr)]);
        s.m.set_phi(acc, vec![(init, e), (cur, hdr)]);
        let again = s.m.cmp(hdr, pred::IULT, next, trip);
        s.m.terminate(hdr, Term::CondBr(again, hdr, exit));

        let result = s.m.phi(exit, i32t);
        if guarded {
            s.m.set_phi(result, vec![(init, e), (cur, hdr)]);
        } else {
            s.m.set_phi(result, vec![(cur, hdr)]);
        }
        let k64 = s.m.i32(64);
        let group_first = s.m.bin(exit, Bin::Mul, gid, k64);
        let column = s.m.bin(exit, Bin::Add, group_first, tid);
        let out_slot = s.m.i32(E2_FIXTURE_OUT_SLOT);
        let out = s.heap_handle(exit, out_slot, false, false, (2 | 0x1000, 0x105));
        let all = s.m.i8(15);
        s.op(
            exit,
            "textureStore.i32",
            Attr::NoUnwind,
            s.t.void,
            67,
            &[out, column, zero, iu, result, result, result, result, all],
        );
        s.m.terminate(exit, Term::Ret);
        s
    }

    const E2_FIXTURE_TABLE_LOADS: u32 = 40;
    const E2_FIXTURE_CHAINED_LOADS: u32 = 16;
    const E2_FIXTURE_HEAP_LOADS: u32 = 12;
    const E2_FIXTURE_OUT_SLOT: u32 = 10;

    #[test]
    fn e2_parity_fixture_preloads_full_and_partial_batches_chained_and_heap_loads() {
        let every_site =
            E2_FIXTURE_TABLE_LOADS + E2_FIXTURE_CHAINED_LOADS + E2_FIXTURE_HEAP_LOADS;
        for (guarded, name) in [(false, "e2_mix"), (true, "e2_mix_guarded")] {
            let mut s = e2_parity_fixture(guarded);
            let mut lds = None;
            let mut lds_dwords = 0;
            assert!(s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds, &mut lds_dwords), "{name}");
            assert_eq!(lds_dwords, every_site, "{name}");

            let off = crate::emit::with_w5_e2_lds_preload(false, || e2_parity_fixture(guarded).finish());
            let on = crate::emit::with_w5_e2_lds_preload(true, || e2_parity_fixture(guarded).finish());
            assert_ne!(off, on, "{name}");
            if let Some(dir) = std::env::var_os("W5_EXPORT_DIR") {
                let root = std::path::PathBuf::from(dir);
                for (arm, dxil) in [("before", &off), ("after", &on)] {
                    let d = root.join(arm);
                    fs::create_dir_all(&d).unwrap();
                    fs::write(d.join(format!("{name}.compute.dxil")), dxil).unwrap();
                }
            }
        }
    }

    #[test]
    fn e2_requires_more_than_one_warp_per_cta() {
        for (threads, expect) in [
            ([32, 1, 1], false),
            ([8, 4, 1], false),
            ([33, 1, 1], true),
            ([64, 1, 1], true),
            ([8, 8, 1], true),
        ] {
            let mut s = e2_parity_fixture(false);
            let mut lds = None;
            let mut lds_dwords = 0;
            let changed = s.m.preload_loop_uniform_lds(threads, &mut lds, &mut lds_dwords);
            assert_eq!(changed, expect, "{threads:?}");
            assert_eq!(lds.is_some(), expect, "{threads:?}");
        }
    }

    #[test]
    fn strip_dead_lds_clears_lds_handle_before_e2_preload() {
        let expected_e2_dwords =
            E2_FIXTURE_TABLE_LOADS + E2_FIXTURE_CHAINED_LOADS + E2_FIXTURE_HEAP_LOADS;
        let make = || {
            let mut s = e2_parity_fixture(false);
            s.lds_dwords = 512;
            let dead_lds = s.lds();
            let idx = s.m.i32(17);
            let val = s.m.i32(0xdead_beefu32);
            let ptr = s.m.element(s.entry, dead_lds, idx);
            s.m.store(s.entry, ptr, val);
            s
        };

        // Direct module-level check of the strip_dead_lds -> lds = None -> preload handoff.
        let mut s = make();
        let mut lds = Some(s.lds());
        assert_eq!(lds, Some(V::Global(0)));
        s.lds_dwords = s.m.strip_dead_lds(s.lds_dwords);
        assert_eq!(s.lds_dwords, 0);
        assert!(s.m.globals.is_empty());
        if s.lds_dwords == 0 {
            lds = None;
        }
        assert!(s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds, &mut s.lds_dwords));
        assert_eq!(s.lds_dwords, expected_e2_dwords);
        assert_eq!(lds, Some(V::Global(0)));
        assert_eq!(s.m.globals.len(), 1);
        assert_eq!(
            s.m.types[s.m.globals[0].ty.0 as usize],
            TypeDef::Array(expected_e2_dwords, s.t.i32)
        );

        // End-to-end Shader::finish() check across all 4 (W5-RAYQUERY-DEAD-LDS, W5-E2-LDS-PRELOAD) arms:
        // if Shader::finish() failed to clear `self.lds = None` when `strip_dead_lds` returned 0,
        // `both_on` would panic out-of-bounds indexing `self.globals[0]`.
        let run = |dead: bool, e2: bool| {
            crate::emit::with_rayquery_dead_lds(dead, || {
                crate::emit::with_w5_e2_lds_preload(e2, || make().finish())
            })
        };
        let both_off = run(false, false);
        let dead_only = run(true, false);
        let e2_only = run(false, true);
        let both_on = run(true, true);

        assert_ne!(dead_only, both_off);
        assert_ne!(both_on, dead_only);
        assert_ne!(both_on, e2_only);

        for (label, dxil, expect_preloaded) in [
            ("both_off", &both_off, false),
            ("dead_only", &dead_only, false),
            ("e2_only", &e2_only, true),
            ("both_on", &both_on, true),
        ] {
            let c = crate::Container::parse(dxil).expect(label);
            let part = c.part(crate::FourCC::DXIL).expect(label);
            let prog = crate::DxilProgram::parse(part.data).expect(label);
            assert!(prog.bitcode.len() > 4, "{label}");
            let sfi0 = u64::from_le_bytes(
                c.part(crate::FourCC::SFI0).expect(label).data[..8]
                    .try_into()
                    .unwrap(),
            );
            // SFI0 feature bits: WaveOps = 0x4000, ResourceDescriptorHeapIndexing = 0x200_0000.
            assert_eq!(sfi0 & 0x4000 != 0, expect_preloaded, "{label}: WaveOps SFI0");
            assert_ne!(sfi0 & 0x200_0000, 0, "{label}: ResourceDescriptorHeapIndexing");
        }
    }
    #[test]
    fn sparse_lds_compaction_and_dead_constant_global_renumbering_preserve_lds_identity_into_e2() {
        let expected_e2_dwords =
            E2_FIXTURE_TABLE_LOADS + E2_FIXTURE_CHAINED_LOADS + E2_FIXTURE_HEAP_LOADS;

        // Case (a): Complete dead-LDS removal ([512 x i32] -> 0, globals empty) with stale
        // `Some(V::Global(0))` handle passed directly into `preload_loop_uniform_lds` (must not OOB,
        // and must freshly allocate `[68 x i32]`).
        {
            let mut s_mod = e2_parity_fixture(false);
            s_mod.lds_dwords = 512;
            let stale_lds = s_mod.lds();
            assert_eq!(stale_lds, V::Global(0));
            let em = s_mod.entry;
            let m9 = s_mod.m.i32(9);
            let m55 = s_mod.m.i32(55);
            let dp = s_mod.m.element(em, stale_lds, m9);
            s_mod.m.store(em, dp, m55);
            s_mod.lds_dwords = s_mod.m.strip_dead_lds(s_mod.lds_dwords);
            assert_eq!(s_mod.lds_dwords, 0);
            assert!(s_mod.m.globals.is_empty());
            let mut slot = Some(stale_lds); // intentionally stale Some(Global(0))!
            assert!(s_mod.m.preload_loop_uniform_lds([64, 1, 1], &mut slot, &mut s_mod.lds_dwords));
            assert_eq!(slot, Some(V::Global(0)));
            assert_eq!(s_mod.lds_dwords, expected_e2_dwords);
            assert_eq!(
                s_mod.m.types[s_mod.m.globals[0].ty.0 as usize],
                TypeDef::Array(expected_e2_dwords, s_mod.t.i32)
            );
        }

        // Case (b): Sparse nonzero compaction ([512 x i32] with live [100] and [300] -> [2 x i32])
        // followed by E2 extension ([2 x i32] -> [70 x i32]).
        {
            let mut s = e2_parity_fixture(false);
            s.lds_dwords = 512;
            let lds = s.lds();
            let e = s.entry;
            let c4 = s.m.i32(4);
            let c99 = s.m.i32(99);
            let c100 = s.m.i32(100);
            let c300 = s.m.i32(300);
            let dead_ptr = s.m.element(e, lds, c4);
            s.m.store(e, dead_ptr, c99);
            let p100 = s.m.element(e, lds, c100);
            let v100 = s.m.load(e, p100);
            let p300 = s.m.element(e, lds, c300);
            let _ = s.m.atomic(e, super::super::Rmw::Add, p300, v100);

            let dxil = crate::emit::with_rayquery_dead_lds(true, || {
                crate::emit::with_w5_e2_lds_preload(true, || s.finish())
            });
            let c = crate::Container::parse(&dxil).unwrap();
            let prog = crate::DxilProgram::parse(c.part(crate::FourCC::DXIL).unwrap().data).unwrap();
            assert!(prog.bitcode.len() > 4);

            // Also verify direct module state: compacted [2 x i32] extends cleanly to [2 + 68 x i32].
            let mut s_mod = e2_parity_fixture(false);
            s_mod.lds_dwords = 512;
            let lds_m = s_mod.lds();
            let em = s_mod.entry;
            let m4 = s_mod.m.i32(4);
            let m99 = s_mod.m.i32(99);
            let m100 = s_mod.m.i32(100);
            let m300 = s_mod.m.i32(300);
            let dp = s_mod.m.element(em, lds_m, m4);
            s_mod.m.store(em, dp, m99);
            let ep100 = s_mod.m.element(em, lds_m, m100);
            let r100 = s_mod.m.load(em, ep100);
            let ep300 = s_mod.m.element(em, lds_m, m300);
            let _ = s_mod.m.atomic(em, super::super::Rmw::Add, ep300, r100);
            s_mod.lds_dwords = s_mod.m.strip_dead_lds(s_mod.lds_dwords);
            assert_eq!(s_mod.lds_dwords, 2);
            let mut slot = Some(lds_m);
            assert!(s_mod.m.preload_loop_uniform_lds([64, 1, 1], &mut slot, &mut s_mod.lds_dwords));
            assert_eq!(s_mod.lds_dwords, 2 + PRELOAD_GUARD_DWORDS + expected_e2_dwords);
            assert_eq!(
                s_mod.m.types[s_mod.m.globals[0].ty.0 as usize],
                TypeDef::Array(2 + PRELOAD_GUARD_DWORDS + expected_e2_dwords, s_mod.t.i32)
            );
        }

        // Case (c): Dead constant global (`Global(0)`) BEFORE live `@lds` (`Global(1)`) AND a live
        // constant global (`Global(2)`) AFTER `@lds`!
        {
            let make_renumber_case = || {
                let mut s = e2_parity_fixture(false);
                let e = s.entry;
                let arr2 = s.m.array(2, s.t.i32);
                let k11 = s.m.i32(11);
                let k22 = s.m.i32(22);
                let dead_init = s.m.aggregate(arr2, &[k11, k22]);
                let dead_tbl = s.m.constant_global("dead_tbl", dead_init);
                assert_eq!(dead_tbl, V::Global(0));

                s.lds_dwords = 512;
                let lds = s.lds();
                assert_eq!(lds, V::Global(1));

                let k33 = s.m.i32(33);
                let k44 = s.m.i32(44);
                let live_init = s.m.aggregate(arr2, &[k33, k44]);
                let live_tbl = s.m.constant_global("live_tbl", live_init);
                assert_eq!(live_tbl, V::Global(2));

                let z = s.m.i32(0);
                let c4 = s.m.i32(4);
                let c77 = s.m.i32(77);
                let c100 = s.m.i32(100);
                let c300 = s.m.i32(300);

                let dead_gep = s.m.element(e, dead_tbl, z);
                let _dead_val = s.m.load(e, dead_gep);
                let live_gep = s.m.element(e, live_tbl, z);
                let live_val = s.m.load(e, live_gep);

                let p_dead_lds = s.m.element(e, lds, c4);
                s.m.store(e, p_dead_lds, c77);
                let p100 = s.m.element(e, lds, c100);
                let v100 = s.m.load(e, p100);
                let combined = s.m.bin(e, Bin::Add, v100, live_val);
                let p300 = s.m.element(e, lds, c300);
                let _ = s.m.atomic(e, super::super::Rmw::Add, p300, combined);
                (s, lds, arr2)
            };

            let (mut s_mod, stale_lds, arr2) = make_renumber_case();
            s_mod.m.optimise(super::super::opt::DEAD);
            assert_eq!(s_mod.m.globals.len(), 2, "dead_tbl must be dropped, leaving @lds and live_tbl");
            assert_eq!(s_mod.m.globals[0].name, "lds");
            assert_eq!(s_mod.m.globals[0].space, 3);
            assert_eq!(s_mod.m.globals[1].name, "live_tbl");
            assert_eq!(s_mod.m.globals[1].space, 0);

            s_mod.lds_dwords = s_mod.m.strip_dead_lds(s_mod.lds_dwords);
            assert_eq!(s_mod.lds_dwords, 2);

            let mut slot = Some(stale_lds);
            assert_eq!(slot, Some(V::Global(1)));
            assert!(s_mod.m.preload_loop_uniform_lds([64, 1, 1], &mut slot, &mut s_mod.lds_dwords));
            assert_eq!(slot, Some(V::Global(0)), "slot must re-resolve to @lds at Global(0)");
            assert_eq!(s_mod.lds_dwords, 2 + PRELOAD_GUARD_DWORDS + expected_e2_dwords);
            assert_eq!(
                s_mod.m.types[s_mod.m.globals[0].ty.0 as usize],
                TypeDef::Array(2 + PRELOAD_GUARD_DWORDS + expected_e2_dwords, s_mod.t.i32)
            );
            assert_eq!(s_mod.m.globals[1].ty, arr2, "live_tbl at Global(1) must remain untouched");

            let (s_e2e, _, _) = make_renumber_case();
            let dxil = crate::emit::with_rayquery_dead_lds(true, || {
                crate::emit::with_w5_e2_lds_preload(true, || s_e2e.finish())
            });
            let c = crate::Container::parse(&dxil).unwrap();
            let prog = crate::DxilProgram::parse(c.part(crate::FourCC::DXIL).unwrap().data).unwrap();
            assert!(prog.bitcode.len() > 4);
        }
    }

    #[test]
    fn combined_t253_bypass_and_e2_preload_preserves_valid_cfg_and_phis() {
        let mut s = e2_parity_fixture(true);
        let e = s.entry;
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let two = s.m.i32(2);
        let c63 = s.m.i32(63);
        let iu = s.m.undef(i32t);
        let m1 = s.m.i8(1);
        let a4 = s.m.i32(4);
        let ud = s.user_data_handle();
        let cb = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud, zero]);
        let raw_entry = s.m.extract(e, cb, 0);
        let payload = s.m.extract(e, cb, 3);
        let in_heap = s.m.cmp(e, pred::NE, raw_entry, zero);
        let clamped = s.op(e, "binary.i32", Attr::ReadNone, i32t, 40, &[payload, c63]);
        let byte_off = s.m.bin(e, Bin::Shl, clamped, two);
        let t253 = s.root_srv_handle(SLOT_SHIFTS);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let ld = s.op(e, "rawBufferLoad.i32", Attr::ReadOnly, res_i32, 139, &[t253, byte_off, iu, m1, a4]);
        let shift = s.m.extract(e, ld, 0);
        let chosen = s.m.select(e, in_heap, payload, shift);
        let uav = s.root_uav_handle(0);
        s.op(
            e,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, zero, iu, chosen, zero, zero, zero, m1, a4],
        );

            crate::emit::with_w5_e2_lds_preload(true, || {
                s.m.optimise(super::super::opt::ALL);
                let blocks_after_t253 = s.m.blocks.len();
                let mut lds = None;
                let mut lds_dwords = 0;
                let preloaded = s.m.preload_loop_uniform_lds([64, 1, 1], &mut lds, &mut lds_dwords);
                assert!(preloaded, "E2 preload must still fire after t253 entry diamond");
                let blocks_after_e2 = s.m.blocks.len();
                assert!(blocks_after_e2 > blocks_after_t253);
                s.m.optimise_cleanup(super::super::opt::DEAD | super::super::opt::FOLD);
                assert!(
                    s.m.blocks.len() <= blocks_after_e2,
                    "post-E2 optimise_cleanup must NOT re-sink t253 and grow blocks"
                );

                let (rpo, preds, _) = s.m.analyze();
                assert!(!rpo.is_empty());
                for &b in &rpo {
                    assert!(s.m.blocks[b].term.is_some(), "block {b} missing terminator");
                    for &phi_i in &s.m.blocks[b].phis {
                        let Op::Phi(incoming) = &s.m.insts[phi_i as usize].op else {
                            panic!("non-phi in phis list");
                        };
                        let mut phi_blocks: Vec<usize> = incoming.iter().map(|&(_, pred_b)| pred_b).collect();
                        let mut cfg_preds = preds[b].clone();
                        phi_blocks.sort_unstable();
                        cfg_preds.sort_unstable();
                        assert_eq!(phi_blocks, cfg_preds, "PHI incoming blocks mismatch at block {b}");
                    }
                }

                let dxil = s.finish();
                let c = crate::Container::parse(&dxil).unwrap();
                let prog = crate::DxilProgram::parse(c.part(crate::FourCC::DXIL).unwrap().data).unwrap();
                assert!(prog.bitcode.len() > 4);
            })
    }

    #[test]
    fn preload_reserves_64_byte_guard_band_after_guest_lds_and_skips_when_over_budget() {
        // Case 1: guest declares 16 dwords of LDS -> preloaded slots must start at >= 32 (16 + 16).
        let mut s = e2_parity_fixture(false);
        let e = s.entry;
        s.lds_dwords = 16;
        let lds = s.lds();
        let c0 = s.m.i32(0);
        let c1 = s.m.i32(1);
        let p = s.m.element(e, lds, c0);
        s.m.store(e, p, c1);
        let mut slot = Some(lds);
        assert!(s.m.preload_loop_uniform_lds([64, 1, 1], &mut slot, &mut s.lds_dwords));
        assert!(s.lds_dwords >= 16 + PRELOAD_GUARD_DWORDS + MIN_UNIQUE_PRELOAD_DWORDS);
        assert!(s.lds_dwords * 4 <= D3D12_MAX_LDS_BYTES);
        // Every GEP inserted for preload (outside the guest index 0 store) must index >= 32.
        let mut preload_geps = 0usize;
        for inst in &s.m.insts {
            if let Op::Gep(_, ptr, idxs) = &inst.op
                && Some(*ptr) == slot
                && idxs.len() == 2
                && let Some(idx) = s.m.int_value(idxs[1])
                && idx > 0
            {
                assert!(
                    idx >= (16 + PRELOAD_GUARD_DWORDS) as i64,
                    "preloaded slot {idx} entered guest LDS + 64B guard band"
                );
                preload_geps += 1;
            }
        }
        assert!(preload_geps > 0);

        // Case 2: guest LDS leaves >= MIN_UNIQUE_PRELOAD_DWORDS before guard, but < MIN_UNIQUE_PRELOAD_DWORDS
        // once the 16-dword guard band is reserved (for 64 threads, ceiling is 3200 B = 800 dwords:
        // existing = 784 leaves 16 dwords raw, 0 after guard -> must skip!).
        let mut tight = e2_parity_fixture(false);
        let te = tight.entry;
        tight.lds_dwords = 784;
        let tlds = tight.lds();
        let tc0 = tight.m.i32(0);
        let tc1 = tight.m.i32(1);
        let tp = tight.m.element(te, tlds, tc0);
        tight.m.store(te, tp, tc1);
        let mut tslot = Some(tlds);
        assert!(!tight.m.preload_loop_uniform_lds([64, 1, 1], &mut tslot, &mut tight.lds_dwords));
        assert_eq!(tight.lds_dwords, 784);
    }
}
