//! Whole-wave sections (decision 0003): code between `s_or_saveexec -1`
//! (or `s_nand_saveexec 0`) and the restore of the saved mask runs in every lane of the console's
//! wave, the inactive ones included, which is how the compiler expands
//! HLSL wave reductions and prefix sums (an identity put into the inactive
//! lanes with `v_cndmask`, then DPP, `v_permlanex16` and `v_readlane`
//! steps). A host lane that is elsewhere cannot run that code, so each
//! section is simulated on the console's lanes with symbolic values, and a
//! value it leaves is lowered by what it turned out to be: the reduction or
//! prefix of one operation over the lanes' (masked) inputs, which DXIL's
//! wave operations compute over the host's active lanes. No instruction
//! sequence is matched; any step the simulation does not model leaves the
//! values it writes unknown.

use std::collections::HashMap;

use super::bitcode::FxHashMap;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};

/// An associative operation and its identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    AddU,
    AddF,
    /// A sum of 16-bit floats in the low halves (`v_add_f16`), each addition rounded to 16
    /// bits: not associative, so only the balanced tree over the lanes in their order is
    /// followed (see [`buddies`]), which is how the compiler sums a wave.
    AddH,
    MinU,
    MaxU,
    MinI,
    MaxI,
    MinF,
    MaxF,
    Or,
    And,
    Xor,
}

impl Op {
    fn of(name: &str) -> Option<Op> {
        Some(match name {
            // the low dword of a 64-bit sum (`v_add_co_ci_u32` carries into
            // the high one) is the 32-bit sum of the low dwords
            "v_add_nc_u32" | "v_add_co_u32" => Op::AddU,
            "v_add_f32" => Op::AddF,
            "v_add_f16" => Op::AddH,
            "v_min_u32" => Op::MinU,
            "v_max_u32" => Op::MaxU,
            "v_min_i32" => Op::MinI,
            "v_max_i32" => Op::MaxI,
            "v_min_f32" => Op::MinF,
            "v_max_f32" => Op::MaxF,
            "v_or_b32" => Op::Or,
            "v_and_b32" => Op::And,
            "v_xor_b32" => Op::Xor,
            _ => return None,
        })
    }

    /// Whether `k` leaves the other operand unchanged.
    fn identity(self, k: u32) -> bool {
        match self {
            Op::AddU | Op::AddH | Op::Or | Op::Xor | Op::MaxU => k == 0,
            Op::AddF => k == 0 || k == 0x8000_0000,
            Op::MinU | Op::And => k == u32::MAX,
            Op::MinI => k == 0x7FFF_FFFF,
            Op::MaxI => k == 0x8000_0000,
            Op::MinF => k == 0x7F80_0000,
            Op::MaxF => k == 0xFF80_0000,
        }
    }

    /// Counting a lane twice changes the result.
    fn counts(self) -> bool {
        matches!(self, Op::AddU | Op::AddF | Op::AddH | Op::Xor)
    }
}

/// Whether the lane sets `a` and `b` are the two halves of one aligned run of lanes: lanes
/// 2k and 2k+1, then two such pairs side by side, and so on up to the two halves of the
/// wave. Sums joined only that way form the balanced tree over the lanes in their order,
/// whichever of the two a lane adds to the other (the addition is commutative).
fn buddies(a: u64, b: u64) -> bool {
    let n = a.count_ones();
    if n != b.count_ones() || !n.is_power_of_two() || n == 64 {
        return false;
    }
    let run = |s: u64| {
        let first = s.trailing_zeros();
        (first.is_multiple_of(n) && s >> first == (1u64 << n) - 1).then_some(first)
    };
    match (run(a), run(b)) {
        (Some(x), Some(y)) => x.min(y) % (2 * n) == 0 && x.abs_diff(y) == n,
        _ => false,
    }
}

/// A lane's value inside a section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sym {
    Unknown,
    K(u32),
    /// The lane's own value of a VGPR value from before the section.
    Own(Value),
    /// A uniform value from before the section.
    Uni(Value),
    /// `op` over `lanes` of `mask ? src : ident` (`op` none: one lane).
    Red {
        op: Option<Op>,
        src: Value,
        mask: Value,
        ident: u32,
        lanes: u64,
    },
    /// Low (`!high`) or high (`high`) 32 bits of the 64-bit float sum over
    /// `lanes` of `mask ? f64(lo, hi) : 0.0`.
    Red64F {
        lo: Value,
        hi: Value,
        mask: Value,
        lanes: u64,
        high: bool,
    },
}

/// What a value a section leaves holds in every lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    K(u32),
    Value(Value),
    /// The lane's own `mask ? src : ident`.
    Masked(Value, Value, u32),
    /// `op` over every lane.
    Active(Op, Value, Value, u32),
    /// Low (`!high`) or high (`high`) 32 bits of the 64-bit float sum over every lane.
    ActiveF64(Value, Value, Value, bool),
    /// `op` over the lanes below (`inclusive`: and including) each lane.
    Prefix(Op, Value, Value, u32, bool),
}

/// The section starting at instruction `start` of a block: its restore
/// index and the shapes of the values it writes.
pub(crate) struct Section {
    pub end: usize,
    pub shapes: HashMap<Value, Shape>,
}

/// Every whole-wave section of `block`, by start index.
pub(crate) fn sections(p: &Program, block: usize) -> HashMap<usize, Section> {
    let insts = &p.blocks[block].insts;
    let wave: u32 = if p.wave64 { 64 } else { 32 };
    let mut out = HashMap::new();
    let mut i = 0;
    while i < insts.len() {
        let inst = &insts[i];
        // EXEC becomes every lane: `s_or_saveexec -1` or `s_nand_saveexec 0`.
        let all = match inst.name() {
            "s_or_saveexec_b64" | "s_or_saveexec_b32" => Some(Operand::Const(193)),
            "s_nand_saveexec_b64" | "s_nand_saveexec_b32" => Some(Operand::Const(128)),
            _ => None,
        };
        let start = all.is_some_and(
            |k| matches!(&inst.fields, Fields::Sop { src, .. } if src.first() == Some(&k)),
        );
        let saved = match &inst.fields {
            Fields::Sop {
                dst: Some(Operand::Scalar { code, .. }),
                ..
            } if start => inst.write(Reg::S(*code)),
            _ => None,
        };
        let Some(saved) = saved else {
            i += 1;
            continue;
        };
        let end = (i + 1..insts.len()).find(|&j| {
            insts[j].write(Reg::S(EXEC)).is_some()
                && insts[j].read(Reg::S(saved_code(inst))) == Some(saved)
        });
        let Some(end) = end else {
            break;
        };
        let shapes = simulate(&insts[i + 1..end], wave, saved);
        out.insert(i, Section { end, shapes });
        i = end + 1;
    }
    out
}

fn saved_code(inst: &Inst) -> u8 {
    match &inst.fields {
        Fields::Sop {
            dst: Some(Operand::Scalar { code, .. }),
            ..
        } => *code,
        _ => NULL,
    }
}

/// The lane `l` reads with DPP, whether it reads 0 instead, and whether it
/// writes; `None` for patterns not modelled.
fn dpp_lane(d: Dpp, l: u32) -> Option<(u32, bool, bool)> {
    match d {
        Dpp::Lanes { sel, .. } => Some(((l & !7) | (sel >> (3 * (l & 7)) & 7), false, true)),
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            ..
        } => {
            let (row, pos, n) = (l & !15, l & 15, u32::from(ctrl & 15));
            let enabled = row_mask >> (l >> 4 & 3) & 1 != 0 && bank_mask >> (l >> 2 & 3) & 1 != 0;
            let (src, inside) = match ctrl {
                0..=0xFF => ((l & !3) | (u32::from(ctrl) >> (2 * (l & 3)) & 3), true),
                0x101..=0x10F => (l + n, pos + n < 16),
                0x111..=0x11F => (l.wrapping_sub(n), pos >= n),
                0x121..=0x12F => (row | (pos.wrapping_sub(n) & 15), true),
                0x140 => (l ^ 15, true),
                0x141 => (l ^ 7, true),
                0x150..=0x15F => (row | n, true),
                0x160..=0x16F => (l ^ n, true),
                _ => return None,
            };
            match (inside, bound_ctrl) {
                (true, _) => Some((src, false, enabled)),
                (false, true) => Some((l, true, enabled)),
                (false, false) => Some((l, false, false)),
            }
        }
    }
}

fn combine(op: Op, a: Sym, b: Sym) -> Sym {
    match (a, b) {
        (Sym::K(k), x) | (x, Sym::K(k)) if op.identity(k) => x,
        (
            Sym::Red {
                op: oa,
                src,
                mask,
                ident,
                lanes: la,
            },
            Sym::Red {
                op: ob,
                src: sb,
                mask: mb,
                ident: ib,
                lanes: lb,
            },
        ) if (src, mask, ident) == (sb, mb, ib)
            && op.identity(ident)
            && oa.is_none_or(|o| o == op)
            && ob.is_none_or(|o| o == op)
            && (!op.counts() || la & lb == 0)
            && (op != Op::AddH || buddies(la, lb)) =>
        {
            Sym::Red {
                op: Some(op),
                src,
                mask,
                ident,
                lanes: la | lb,
            }
        }
        _ => Sym::Unknown,
    }
}

enum Tracked {
    Unknown,
    Lanes(Vec<Sym>),
}

#[derive(Clone, Copy)]
enum Src<'a> {
    Uniform(Sym),
    Own(Value),
    Lanes(&'a [Sym]),
}

impl Src<'_> {
    #[inline]
    fn get(self, l: usize) -> Sym {
        match self {
            Src::Uniform(s) => s,
            Src::Own(x) => Sym::Own(x),
            Src::Lanes(v) => v[l],
        }
    }
}

fn lanes<'a>(
    inst: &Inst,
    op: &Operand,
    vec: &'a FxHashMap<Value, Tracked>,
    uni: &FxHashMap<Value, Sym>,
) -> Src<'a> {
    match *op {
        Operand::Vector { reg, .. } => match inst.read(Reg::V(reg)) {
            Some(x) => match vec.get(&x) {
                Some(Tracked::Lanes(v)) => Src::Lanes(v),
                Some(Tracked::Unknown) => Src::Uniform(Sym::Unknown),
                None => Src::Own(x),
            },
            None => Src::Uniform(Sym::Unknown),
        },
        Operand::Scalar { code, .. } if code != NULL => match inst.read(Reg::S(code)) {
            Some(x) => Src::Uniform(uni.get(&x).copied().unwrap_or(Sym::Uni(x))),
            None => Src::Uniform(Sym::Unknown),
        },
        Operand::Const(c) => Src::Uniform(crate::resource::inline(c).map_or(Sym::Unknown, Sym::K)),
        Operand::Literal(x) => Src::Uniform(Sym::K(x)),
        _ => Src::Uniform(Sym::Unknown),
    }
}

fn pair_lanes<'a>(
    inst: &Inst,
    op: Option<&Operand>,
    vec: &'a FxHashMap<Value, Tracked>,
    uni: &FxHashMap<Value, Sym>,
) -> Option<(Src<'a>, Src<'a>)> {
    match *op? {
        Operand::Vector { reg, .. } => Some((
            lanes(inst, &Operand::Vector { reg, dwords: 1 }, vec, uni),
            lanes(inst, &Operand::Vector { reg: reg + 1, dwords: 1 }, vec, uni),
        )),
        Operand::Scalar { code, .. } if code != NULL => Some((
            lanes(inst, &Operand::Scalar { code, dwords: 1 }, vec, uni),
            lanes(inst, &Operand::Scalar { code: code + 1, dwords: 1 }, vec, uni),
        )),
        _ => None,
    }
}

fn simulate(insts: &[Inst], wave: u32, saved: Value) -> HashMap<Value, Shape> {
    let all = if wave == 64 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let mut exec = all;
    let mut vec: FxHashMap<Value, Tracked> = FxHashMap::default();
    let mut uni: FxHashMap<Value, Sym> = FxHashMap::default();
    // Masks the section derives from the saved EXEC (`s_and` with it).
    let mut masked = vec![saved];
    for inst in insts {
        let name = inst.name();
        if inst.write(Reg::S(EXEC)).is_some() {
            // Constant lane sets (prefix sums); anything else ends what
            // the simulation can follow.
            let lo = name
                .starts_with("s_mov_b")
                .then(|| constant(inst))
                .flatten();
            let Some(k) = lo else {
                return shapes(vec, uni, wave);
            };
            exec = (if name == "s_mov_b64" {
                k
            } else {
                (exec & !0xFFFF_FFFF) | (k & 0xFFFF_FFFF)
            }) & all;
            continue;
        }
        if inst.write(Reg::S(EXEC + 1)).is_some() {
            let Some(k) = name
                .starts_with("s_mov_b")
                .then(|| constant(inst))
                .flatten()
            else {
                return shapes(vec, uni, wave);
            };
            exec = ((exec & 0xFFFF_FFFF) | ((k & 0xFFFF_FFFF) << 32)) & all;
            continue;
        }
        if let Fields::Sop { dst, src, .. } = &inst.fields {
            if name.starts_with("s_and_b")
                && src.iter().any(|o| matches!(*o, Operand::Scalar { code, .. } if inst.read(Reg::S(code)).is_some_and(|v| masked.contains(&v))))
                && let Some(&(_, w)) = inst.writes.iter().find(|w| matches!(w.0, Reg::S(_)))
            {
                masked.push(w);
            }
            if name == "s_mov_b32"
                && let (Some(Operand::Scalar { code: dc, .. }), Some(s0)) = (dst, src.first())
                && *dc != NULL
                && let Some(w) = inst.write(Reg::S(*dc))
            {
                let sym = match *s0 {
                    Operand::Scalar { code, .. } if code != NULL => inst
                        .read(Reg::S(code))
                        .map_or(Sym::Unknown, |x| uni.get(&x).copied().unwrap_or(Sym::Uni(x))),
                    Operand::Const(c) => crate::resource::inline(c).map_or(Sym::Unknown, Sym::K),
                    Operand::Literal(x) => Sym::K(x),
                    _ => Sym::Unknown,
                };
                uni.insert(w, sym);
            }
            for &(_, w) in &inst.writes {
                uni.entry(w).or_insert(Sym::Unknown);
            }
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            for &(_, w) in &inst.writes {
                vec.insert(w, Tracked::Unknown);
            }
            continue;
        };
        let modifiers = v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some();
        if name == "v_readlane_b32" {
            let (Some(Operand::Scalar { code, .. }), Some(src), Some(lane)) =
                (v.dst, v.src.first(), v.src.get(1))
            else {
                continue;
            };
            let l = match *lane {
                Operand::Const(c) => crate::resource::inline(c),
                Operand::Literal(x) => Some(x),
                _ => None,
            };
            let x = lanes(inst, src, &vec, &uni);
            if let Some(w) = inst.write(Reg::S(code)) {
                let s = l
                    .filter(|&l| l < wave)
                    .map_or(Sym::Unknown, |l| x.get(l as usize));
                uni.insert(w, s);
            }
            continue;
        }
        if name == "v_add_f64"
            && !modifiers
            && v.dpp.is_none()
            && let Some(Operand::Vector { reg: dreg, .. }) = v.dst
            && let (Some(dst_lo), Some(dst_hi)) =
                (inst.write(Reg::V(dreg)), inst.write(Reg::V(dreg + 1)))
        {
            let f64_term = |lo_s: Sym, hi_s: Sym| -> Option<(Value, Value, Value, u64)> {
                match (lo_s, hi_s) {
                    (
                        Sym::Red {
                            op: None,
                            src: lo,
                            mask: ml,
                            ident: 0,
                            lanes: ll,
                        },
                        Sym::Red {
                            op: None,
                            src: hi,
                            mask: mh,
                            ident: 0,
                            lanes: lh,
                        },
                    ) if ml == mh && ll == lh => Some((lo, hi, ml, ll)),
                    (
                        Sym::Red64F {
                            lo: lo1,
                            hi: hi1,
                            mask: m1,
                            lanes: l1,
                            high: false,
                        },
                        Sym::Red64F {
                            lo: lo2,
                            hi: hi2,
                            mask: m2,
                            lanes: l2,
                            high: true,
                        },
                    ) if (lo1, hi1, m1, l1) == (lo2, hi2, m2, l2) => Some((lo1, hi1, m1, l1)),
                    _ => None,
                }
            };
            let (out_lo, out_hi) = if let (Some((alo, ahi)), Some((blo, bhi))) = (
                pair_lanes(inst, v.src.first(), &vec, &uni),
                pair_lanes(inst, v.src.get(1), &vec, &uni),
            ) {
                let old_lo = lanes(inst, &Operand::Vector { reg: dreg, dwords: 1 }, &vec, &uni);
                let old_hi = lanes(
                    inst,
                    &Operand::Vector {
                        reg: dreg + 1,
                        dwords: 1,
                    },
                    &vec,
                    &uni,
                );
                let mut lo_v: Option<Vec<Sym>> = None;
                let mut hi_v: Option<Vec<Sym>> = None;
                for l in 0..wave as usize {
                    let (rl, rh) = if exec >> l & 1 != 0 {
                        match (f64_term(alo.get(l), ahi.get(l)), f64_term(blo.get(l), bhi.get(l))) {
                            (Some((lo1, hi1, m1, la)), Some((lo2, hi2, m2, lb)))
                                if (lo1, hi1, m1) == (lo2, hi2, m2) && la & lb == 0 =>
                            {
                                (
                                    Sym::Red64F {
                                        lo: lo1,
                                        hi: hi1,
                                        mask: m1,
                                        lanes: la | lb,
                                        high: false,
                                    },
                                    Sym::Red64F {
                                        lo: lo1,
                                        hi: hi1,
                                        mask: m1,
                                        lanes: la | lb,
                                        high: true,
                                    },
                                )
                            }
                            _ => (Sym::Unknown, Sym::Unknown),
                        }
                    } else {
                        (old_lo.get(l), old_hi.get(l))
                    };
                    if rl != Sym::Unknown {
                        lo_v.get_or_insert_with(|| vec![Sym::Unknown; wave as usize])[l] = rl;
                    }
                    if rh != Sym::Unknown {
                        hi_v.get_or_insert_with(|| vec![Sym::Unknown; wave as usize])[l] = rh;
                    }
                }
                (
                    lo_v.map_or(Tracked::Unknown, Tracked::Lanes),
                    hi_v.map_or(Tracked::Unknown, Tracked::Lanes),
                )
            } else {
                (Tracked::Unknown, Tracked::Unknown)
            };
            vec.insert(dst_lo, out_lo);
            vec.insert(dst_hi, out_hi);
            continue;
        }
        let Some(Operand::Vector { reg: dreg, .. }) = v.dst else {
            for &(_, w) in &inst.writes {
                uni.insert(w, Sym::Unknown);
            }
            continue;
        };
        let Some(dst) = inst.write(Reg::V(dreg)) else {
            continue;
        };
        let old = lanes(
            inst,
            &Operand::Vector {
                reg: dreg,
                dwords: 1,
            },
            &vec,
            &uni,
        );
        // src0 as each lane fetches it (DPP), with the lanes that write.
        let src0 = v.src.first().map(|o| lanes(inst, o, &vec, &uni));
        let mut writes = exec;
        let dpp_buf: Option<Vec<Sym>> = match (v.dpp, src0) {
            (Some(d), Some(s)) => {
                if exec != all {
                    vec.insert(dst, Tracked::Unknown);
                    continue;
                }
                let mut f = Vec::with_capacity(wave as usize);
                let mut ok = true;
                for l in 0..wave {
                    match dpp_lane(d, l) {
                        Some((src, zero, on)) if src < wave => {
                            f.push(if zero { Sym::K(0) } else { s.get(src as usize) });
                            if !on {
                                writes &= !(1u64 << l);
                            }
                        }
                        _ => ok = false,
                    }
                }
                ok.then_some(f)
            }
            _ => None,
        };
        let tracked = if modifiers && writes == all {
            Tracked::Unknown
        } else if !modifiers && name == "v_mov_b32" && writes == all && dpp_buf.is_some() {
            match dpp_buf {
                Some(f) => Tracked::Lanes(f),
                None => unreachable!(),
            }
        } else {
            let fetched: Option<Src<'_>> = match dpp_buf.as_deref() {
                Some(f) => Some(Src::Lanes(f)),
                None if v.dpp.is_none() => src0,
                None => None,
            };
            let b = match (name, fetched) {
                ("v_cndmask_b32" | "v_sub_nc_u32", Some(_)) if !modifiers => {
                    v.src.get(1).map(|o| lanes(inst, o, &vec, &uni))
                }
                _ => None,
            };
            let mask = if !modifiers && name == "v_cndmask_b32" {
                match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                }
            } else {
                None
            };
            let perm_sel = if !modifiers && name == "v_permlanex16_b32" {
                // Lanes of each row read the other row of their half; lane
                // i's pick is nibble i of {src2, src1}.
                let sel = |k: usize| match v.src.get(k) {
                    Some(&Operand::Const(c)) => crate::resource::inline(c),
                    Some(&Operand::Literal(x)) => Some(x),
                    _ => None,
                };
                match (sel(1), sel(2)) {
                    (Some(s1), Some(s2)) => Some(u64::from(s1) | u64::from(s2) << 32),
                    _ => None,
                }
            } else {
                None
            };
            let op_b = if !modifiers
                && !matches!(
                    name,
                    "v_mov_b32"
                        | "v_bfrev_b32"
                        | "v_cndmask_b32"
                        | "v_permlanex16_b32"
                        | "v_sub_nc_u32"
                )
                && fetched.is_some()
            {
                Op::of(name).and_then(|op| v.src.get(1).map(|o| (op, lanes(inst, o, &vec, &uni))))
            } else {
                None
            };
            let mut out: Option<Vec<Sym>> = None;
            for l in 0..wave as usize {
                let s = if writes >> l & 1 == 0 {
                    old.get(l)
                } else if modifiers {
                    Sym::Unknown
                } else {
                    match (name, fetched) {
                        ("v_mov_b32", Some(a)) => a.get(l),
                        ("v_bfrev_b32", Some(a)) => match a.get(l) {
                            Sym::K(k) => Sym::K(k.reverse_bits()),
                            _ => Sym::Unknown,
                        },
                        ("v_cndmask_b32", Some(a)) => {
                            match (a.get(l), b.map(|b| b.get(l)), mask) {
                                (Sym::K(ident), Some(Sym::Own(x)), Some(m))
                                    if masked.contains(&m) =>
                                {
                                    Sym::Red {
                                        op: None,
                                        src: x,
                                        mask: m,
                                        ident,
                                        lanes: 1 << l,
                                    }
                                }
                                _ => Sym::Unknown,
                            }
                        }
                        ("v_permlanex16_b32", Some(a)) => match perm_sel {
                            Some(sel) => {
                                let lu = l as u32;
                                let other = (lu & !31) | ((lu & 16) ^ 16);
                                let pick = (sel >> (4 * (lu & 15)) & 15) as u32;
                                a.get((other | pick) as usize)
                            }
                            None => Sym::Unknown,
                        },
                        ("v_sub_nc_u32", Some(a)) => {
                            // A prefix sum less the lane's own term: the exclusive one.
                            match (a.get(l), b.map(|b| b.get(l))) {
                                (
                                    Sym::Red {
                                        op: None | Some(Op::AddU),
                                        src,
                                        mask,
                                        ident: 0,
                                        lanes,
                                    },
                                    Some(Sym::Red {
                                        op: None | Some(Op::AddU),
                                        src: s2,
                                        mask: m2,
                                        ident: 0,
                                        lanes: l2,
                                    }),
                                ) if (src, mask) == (s2, m2) && lanes & l2 == l2 => {
                                    let rest = lanes & !l2;
                                    if rest == 0 {
                                        Sym::K(0)
                                    } else {
                                        Sym::Red {
                                            op: Some(Op::AddU),
                                            src,
                                            mask,
                                            ident: 0,
                                            lanes: rest,
                                        }
                                    }
                                }
                                _ => Sym::Unknown,
                            }
                        }
                        (_, Some(a)) => match op_b {
                            Some((op, b)) => combine(op, a.get(l), b.get(l)),
                            None => Sym::Unknown,
                        },
                        _ => Sym::Unknown,
                    }
                };
                if s != Sym::Unknown {
                    out.get_or_insert_with(|| vec![Sym::Unknown; wave as usize])[l] = s;
                }
            }
            out.map_or(Tracked::Unknown, Tracked::Lanes)
        };
        vec.insert(dst, tracked);
    }
    shapes(vec, uni, wave)
}

fn constant(inst: &Inst) -> Option<u64> {
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    let wide = inst.name() == "s_mov_b64";
    match *src.first()? {
        Operand::Scalar { code: NULL, .. } => Some(0),
        Operand::Const(c @ 128..=208) => {
            let x = crate::resource::inline(c)?;
            Some(if wide {
                i64::from(x as i32) as u64
            } else {
                u64::from(x)
            })
        }
        Operand::Const(c) if !wide => crate::resource::inline(c).map(u64::from),
        Operand::Literal(x) => Some(u64::from(x)),
        _ => None,
    }
}

/// The shape of each value, where every lane agrees on one.
fn shapes(
    vec: FxHashMap<Value, Tracked>,
    uni: FxHashMap<Value, Sym>,
    wave: u32,
) -> HashMap<Value, Shape> {
    let all = if wave == 64 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let mut out = HashMap::new();
    let single = |s: Sym| match s {
        Sym::K(k) => Some(Shape::K(k)),
        Sym::Own(x) | Sym::Uni(x) => Some(Shape::Value(x)),
        Sym::Red {
            op: Some(op),
            src,
            mask,
            ident,
            lanes,
        } if lanes == all => Some(Shape::Active(op, src, mask, ident)),
        Sym::Red64F {
            lo,
            hi,
            mask,
            lanes,
            high,
        } if lanes == all => Some(Shape::ActiveF64(lo, hi, mask, high)),
        _ => None,
    };
    for (v, s) in uni {
        if let Some(sh) = single(s) {
            out.insert(v, sh);
        }
    }
    for (v, tracked) in vec {
        if let Tracked::Lanes(lanes) = tracked
            && let Some(sh) = per_lane(&lanes, all)
        {
            out.insert(v, sh);
        }
    }
    out
}

fn per_lane(lanes: &[Sym], all: u64) -> Option<Shape> {
    let first = lanes[0];
    let own = |l: usize, s: Sym| match s {
        Sym::Red {
            op: None,
            src,
            mask,
            ident,
            lanes,
        } if lanes == 1 << l => Some((src, mask, ident)),
        _ => None,
    };
    if let Some(m) = own(0, first)
        && lanes.iter().enumerate().all(|(l, &s)| own(l, s) == Some(m))
    {
        return Some(Shape::Masked(m.0, m.1, m.2));
    }
    if lanes.iter().all(|&s| s == first) {
        return match first {
            Sym::K(k) => Some(Shape::K(k)),
            Sym::Uni(x) | Sym::Own(x) => Some(Shape::Value(x)),
            Sym::Red {
                op: Some(op),
                src,
                mask,
                ident,
                lanes,
            } if lanes == all => Some(Shape::Active(op, src, mask, ident)),
            Sym::Red64F {
                lo,
                hi,
                mask,
                lanes,
                high,
            } if lanes == all => Some(Shape::ActiveF64(lo, hi, mask, high)),
            _ => None,
        };
    }
    // Prefixes: lane l holds lanes 0..l (exclusive) or 0..=l (inclusive).
    let mut meta: Option<(Value, Value, u32, bool)> = None;
    let mut op_found: Option<Op> = None;
    for (l, &s) in lanes.iter().enumerate() {
        let below = (1u64 << l) - 1;
        let (op, src, mask, ident, set) = match s {
            Sym::Red {
                op,
                src,
                mask,
                ident,
                lanes,
            } => (op, src, mask, ident, lanes),
            // Lane 0 of an exclusive prefix holds the identity.
            Sym::K(_) if l == 0 => continue,
            _ => return None,
        };
        let inclusive = set == below | (1u64 << l);
        if !inclusive && set != below {
            return None;
        }
        if l == 0 && !inclusive {
            return None;
        }
        if op.is_none() && set.count_ones() != 1 {
            return None;
        }
        let lane_meta = (src, mask, ident, inclusive);
        match meta {
            None => meta = Some(lane_meta),
            Some(prev) if prev == lane_meta => {}
            _ => return None,
        }
        if let Some(o) = op {
            match op_found {
                None => op_found = Some(o),
                Some(prev) if prev == o => {}
                _ => return None,
            }
        }
    }
    let (src, mask, ident, inclusive) = meta?;
    let op = op_found?;
    if !op.identity(ident) {
        return None;
    }
    match lanes[0] {
        Sym::K(k) if !inclusive && k == ident => {}
        Sym::Red { .. } if inclusive => {}
        _ => return None,
    }
    Some(Shape::Prefix(op, src, mask, ident, inclusive))
}
