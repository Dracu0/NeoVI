//! `W4-LOAD-VECTORIZE-ALIGN`: proven raw-buffer alignment propagation
//! (`align=8` / `align=16`) and basic-block contiguous `+4` scalar
//! `rawBufferLoad` coalescing (`v2` / `v3` / `v4`).
//!
//! Soundness invariants:
//! 1. **Hardware base alignment (`handle_base_tz`):**
//!    - `dx.op.createHandleFromHeap` (view heap): `descriptor::host::raw_window`
//!      rounds every raw buffer view start down to 16 bytes (`start - start % 16`),
//!      placing `start % 16` into `SLOT_SHIFTS` (`t253`), and whole-heap buffers
//!      are 64 KiB aligned => `base_tz = 4` (16-byte aligned).
//!    - Root UAVs (`createHandleFromBinding` class `1`): host binds at 16-byte
//!      aligned base with `USER_VIEW_BIAS`, and system UAVs are whole buffers
//!      => `base_tz = 4` (16-byte aligned).
//!    - System Root SRVs (`createHandleFromBinding` class `0`, `ROOT_CBV_SPACE`,
//!      register `>= SLOT_TABLES` = `252`): whole D3D12 host buffers => `base_tz = 4`.
//!    - Title Root SRVs (`register < SLOT_TABLES`): bound directly at the title's
//!      4-byte-aligned GPU VA (`!is_spilled`) => `base_tz = 2` (`align = 4` max;
//!      NEVER upgraded above 4).
//! 2. **Byte-offset alignment (`tz32`):**
//!    - Monotone greatest-fixed-point lattice over 32-bit SSA values (`0..=32`
//!      known trailing zero bits). Unaligned or runtime-shifted offsets (such as
//!      `t253` `SLOT_SHIFTS` or `USER_VIEW_BIAS` loads) evaluate to `tz = 0`,
//!      keeping `align = 4`.
//! 3. **Contiguous `+4` scalar load coalescing (`vectorize_raw_loads`):**
//!    - Partitioned strictly into write-free epochs inside each reachable basic
//!      block (every store, atomic, barrier, or other `Effect::Writes` call closes
//!      all open groups — zero reordering across side effects or synchronization).
//!    - Merges `W` (`2..=4`) scalar `mask=1` `rawBufferLoad.f32` calls sharing
//!      `(handle, base, shift, umin_clamp)` at offsets `d0 + 4*k` ONLY when:
//!      (a) every use of each member load is `Extract(_, 0)`,
//!      (b) `shift` (if present) is provably `<= CONSTANTS_REACH` (`0x7fff_0000`)
//!          so `off_k < 0x7fff_ffc0` implies `off_k + shift < 0xffff_ffc0 < 2^32`,
//!      (c) `off_0 + 4*(W - 1)` is provably wrap-free and cannot straddle the
//!          `0x7fff_ffc0` clamp boundary.

use crate::det::HashMap;

use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_TABLES};

use super::opt::{FOLD, LOADS, REUSE};
use super::{Bin, Cast, Const, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred};

const RAW_CLAMP_MAX: u32 = 0x7fff_ffc0;
const SHIFT_SAFE_MAX: u32 = 0x7fff_0000;
/// Maximum intra-block instruction span (`pos_max - pos_min`) for coalescing
/// scalar loads, preventing long-range register pressure stretches across large blocks.
const MAX_COALESCE_INST_SPAN: usize = 64;
/// Widened intra-block span for strictly wave-uniform loads (`UR*`-resident, zero per-lane VGPR bloat).
const MAX_UNIFORM_COALESCE_INST_SPAN: usize = 192;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GroupKey {
    load_func: u32,
    handle: V,
    base: Option<V>,
    shift: Option<V>,
    umin_func: Option<u32>,
}

#[derive(Clone, Copy)]
struct LoadCand {
    pos: usize,
    inst: u32,
    func: u32,
    delta: u32,
}

struct CoalescePlan {
    anchor_pos: usize,
    load_func: u32,
    umin_func: Option<u32>,
    handle: V,
    base: Option<V>,
    d0: u32,
    shift: Option<V>,
    members: Vec<u32>,
}

impl Module {
    pub(super) fn optimize_raw_loads_and_alignment(&mut self, passes: u32) {
        if passes & LOADS != 0 {
            let vectorized = self.vectorize_raw_loads();
            if vectorized && passes & (FOLD | REUSE) != 0 {
                self.merge_default(passes & (FOLD | REUSE));
            }
        }
        self.propagate_raw_alignment();
    }

    #[allow(dead_code)]
    pub(crate) fn note_table_word(&mut self, block: usize, base: V, k: u32, word: V) {
        self.table_words.push((block, base, k, word));
    }

    fn table_address_matches(&self, byte: V, base: V, displacement: u32) -> bool {
        // Shader::bound may have wrapped this in UMin with RAW_CLAMP_MAX.
        // Compressed table offsets are strictly below 2^29, so it is a no-op.
        let V::Inst(shl) = self.unpeel_raw_clamp(byte).0 else { return false };
        let Op::Bin(Bin::Shl, V::Inst(shr), two) = self.insts[shl as usize].op else { return false };
        let Op::Bin(Bin::LShr, V::Inst(add), five) = self.insts[shr as usize].op else { return false };
        let Op::Bin(Bin::Add, root, k) = self.insts[add as usize].op else { return false };
        root == base && self.u32_const(k) == Some(displacement)
            && self.u32_const(two) == Some(2) && self.u32_const(five) == Some(5)
    }

    /// Before ordinary CSE loses the guest address expression, group directly
    /// demanded words in a write-free block. Limit extra control flow to one
    /// diamond per block, preferring a full four-word read.
    pub(crate) fn join_table_words(&mut self) -> usize {
        if self.table_words.len() < 2 {
            return 0;
        }
        let effects = self.effects();
        let mut uses = vec![0u8; self.insts.len()];
        let mut count = |v| {
            if let V::Inst(i) = v {
                uses[i as usize] = uses[i as usize].saturating_add(1);
            }
        };
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, &mut count);
            }
            if let Some(Term::CondBr(cond, ..)) = block.term {
                count(cond);
            }
        }
        let mut blocks = std::collections::BTreeMap::new();
        for (b, base, k, word) in std::mem::take(&mut self.table_words) {
            let V::Inst(out) = word else { continue };
            let Op::Extract(V::Inst(raw), 0) = self.insts[out as usize].op else { continue };
            let Op::Call(f, args) = &self.insts[raw as usize].op else { continue };
            if self.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32"
                && args.len() == 6 && self.i8_const(args[4]) == Some(1)
                && self.u32_const(args[5]) == Some(4)
                && uses[raw as usize] == 1 && self.table_address_matches(args[2], base, k)
                && self.root_binding_info(args[1]) == Some((u32::from(SLOT_TABLES), 1, 0))
            {
                blocks.entry(b).or_insert_with(Vec::new).push((base, k, raw, out, args[1]));
            }
        }
        let mut joined = 0;
        for (b, words) in blocks {
            if words.len() < 2 || self.whole_quad.contains(&b) {
                continue;
            }
            let mut epoch = 0;
            let mut locations = HashMap::default();
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                if self.has_effect(&effects, id) {
                    epoch += 1;
                }
                locations.insert(id, (epoch, pos));
            }
            'width: for width in [4, 2] {
                for &(base, k, raw, word, handle) in &words {
                    let Some(&(version, start)) = locations.get(&raw) else { continue };
                    if !locations.get(&word).is_some_and(|&(e, pos)| e == version && pos > start) {
                        continue;
                    }
                    let mut members = vec![(raw, word)];
                    for n in 1..width {
                        let Some(&(_, _, id, out, _)) = words.iter().find(|&&(v, off, id, out, h)| {
                            base == v && handle == h && off == k.wrapping_add(32 * n)
                                && locations.get(&id).is_some_and(|&(e, pos)| {
                                    e == version && pos >= start && pos - start <= MAX_COALESCE_INST_SPAN
                                })
                                && locations.get(&out).is_some_and(|&(e, pos)| e == version && pos > start)
                        }) else { break };
                        members.push((id, out));
                    }
                    if members.len() == width as usize {
                        self.emit_table_span(b, start, &members);
                        joined += 1;
                        break 'width;
                    }
                }
            }
        }
        joined
    }

    // host_table_dword emits one private raw load and its sole channel-zero
    // projection. Keep the original scalar projection IDs as phis, so no
    // consumer can accidentally observe another channel or a status word.
    fn emit_table_span(&mut self, b: usize, start: usize, members: &[(u32, u32)]) {
        let Op::Call(f, mut args) = self.insts[members[0].0 as usize].op.clone() else { unreachable!() };
        let byte = args[2];
        let tail = self.split_tail(b, start);
        let wide = self.new_block();
        let slow = self.new_block();
        self.blocks[tail].body.retain(|id| !members.iter().any(|(r, out)| id == r || id == out));
        // ((guest + 32*n) mod 2^32 >> 5) << 2 equals
        // (byte + 4*n) mod 2^29. Even a wrapped base+k is legal.
        let mask = self.i32((1 << 29) - 1);
        let end = self.i32((1 << 29) - 4 * members.len() as u32);
        let safe = self.cmp(b, pred::IULE, byte, end);
        self.terminate(b, Term::CondBr(safe, wide, slow));
        let mut vec_args = args.clone();
        vec_args[4] = self.i8((1 << members.len()) - 1);
        let load = self.call(wide, V::Func(f), vec_args);
        for (n, &(_, out)) in members.iter().enumerate() {
            let lane = self.extract(wide, load, n as u32);
            let delta = self.i32(4 * n as u32);
            let at = self.bin(slow, Bin::Add, byte, delta);
            args[2] = self.bin(slow, Bin::And, at, mask);
            let single = self.call(slow, V::Func(f), args.clone());
            let scalar = self.extract(slow, single, 0);
            self.insts[out as usize].op = Op::Phi(vec![(lane, wide), (scalar, slow)]);
            self.blocks[tail].phis.push(out);
        }
        self.terminate(wide, Term::Br(tail));
        self.terminate(slow, Term::Br(tail));
    }

    fn is_i32(&self, ty: Ty) -> bool {
        self.types[ty.0 as usize] == TypeDef::Int(32)
    }

    fn u32_const(&self, v: V) -> Option<u32> {
        let V::Const(c) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[c as usize] else {
            return None;
        };
        self.is_i32(*ty).then_some(*x as u32)
    }

    fn i8_const(&self, v: V) -> Option<u8> {
        let V::Const(c) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[c as usize] else {
            return None;
        };
        (self.types[ty.0 as usize] == TypeDef::Int(8)).then_some(*x as u8)
    }

    fn push_into(&mut self, out: &mut Vec<u32>, ty: Ty, op: Op) -> V {
        let id = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        out.push(id);
        V::Inst(id)
    }

    /// Root binding descriptor `(first, space, class)` when `h` is an annotated
    /// `dx.op.createHandleFromBinding` handle (`class`: `0` SRV, `1` UAV, `2` CBV).
    fn root_binding_info(&self, h: V) -> Option<(u32, u32, u8)> {
        let V::Inst(ann_id) = h else { return None };
        let Op::Call(af, aargs) = &self.insts[ann_id as usize].op else {
            return None;
        };
        if self.funcs[*af as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Inst(mk_id) = *aargs.get(1)? else {
            return None;
        };
        let Op::Call(mf, margs) = &self.insts[mk_id as usize].op else {
            return None;
        };
        if self.funcs[*mf as usize].name != "dx.op.createHandleFromBinding" {
            return None;
        }
        let V::Const(bind_c) = *margs.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind_c as usize].1 else {
            return None;
        };
        let field_u32 = |idx: usize| match self.consts.get(*fields.get(idx)? as usize)?.1 {
            Const::Int(x) => Some(x as u32),
            _ => None,
        };
        Some((field_u32(0)?, field_u32(2)?, field_u32(3)? as u8))
    }

    /// Computes `(handle_tz, tz32, max_u32)` across reachable instructions:
    /// - `handle_tz[i]`: known trailing-zero bits (`2..=4`, i.e., `4B..=16B`)
    ///   of each handle's hardware base address on D3D12.
    /// - `tz32[i]`: known trailing-zero bits (`0..=32`; `v % 2^tz32 == 0`).
    /// - `max_u32[i]`: sound unsigned upper bound (`v <= max_u32[i]`).
    ///
    /// Fails closed to `(handle_tz = 2, tz32 = 0, max_u32 = u32::MAX)` if any
    /// 34-sweep fixed-point loop exits with `changed == true`.
    fn compute_lattices(&self, reached: &[bool]) -> (Vec<u8>, Vec<u8>, Vec<u32>) {
        let n = self.insts.len();
        let mut handle_tz = vec![2u8; n];
        let mut tz = vec![0u8; n];
        let mut hi = vec![u32::MAX; n];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                handle_tz[i as usize] = 4;
                if self.is_i32(self.insts[i as usize].ty) {
                    tz[i as usize] = 32;
                    hi[i as usize] = 0;
                }
            }
        }

        let val_htz = |htz: &[u8], v: V| -> u8 {
            match v {
                V::Inst(i) => htz[i as usize],
                _ => 2,
            }
        };
        let tz_of = |tz: &[u8], v: V| -> u8 {
            match v {
                V::Const(c) => match &self.consts[c as usize] {
                    (ty, Const::Int(x)) if self.is_i32(*ty) => (*x as u32).trailing_zeros() as u8,
                    _ => 0,
                },
                V::Inst(i) => tz[i as usize],
                _ => 0,
            }
        };
        let hi_of = |hi: &[u32], v: V| -> u32 {
            match v {
                V::Const(c) => match &self.consts[c as usize] {
                    (ty, Const::Int(x)) if self.is_i32(*ty) => *x as u32,
                    _ => u32::MAX,
                },
                V::Inst(i) => hi[i as usize],
                _ => u32::MAX,
            }
        };

        // 1. Greatest fixed point for `handle_tz` (`2..=4`), 34-sweep cap.
        let mut h_changed = false;
        for _ in 0..34 {
            h_changed = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    let Op::Phi(inc) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let next = inc
                        .iter()
                        .filter(|(_, from)| reached[*from])
                        .map(|&(v, _)| val_htz(&handle_tz, v))
                        .min()
                        .unwrap_or(2)
                        .clamp(2, 4);
                    if next != handle_tz[p as usize] {
                        handle_tz[p as usize] = next;
                        h_changed = true;
                    }
                }
                for &i in &blk.body {
                    let next = match &self.insts[i as usize].op {
                        Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                            "dx.op.createHandleFromHeap" => {
                                // `samplerHeap` == false => view heap (16B-aligned base).
                                if args.get(2).and_then(|&s| self.int_value(s)) == Some(0) {
                                    4
                                } else {
                                    2
                                }
                            }
                            "dx.op.createHandleFromBinding" => {
                                let bind = args.get(1).and_then(|&b| {
                                    let V::Const(c) = b else { return None };
                                    let Const::Aggregate(fields) = &self.consts[c as usize].1
                                    else {
                                        return None;
                                    };
                                    let f = |n: usize| match self.consts[*fields.get(n)? as usize].1
                                    {
                                        Const::Int(x) => Some(x as u32),
                                        _ => None,
                                    };
                                    Some((f(0)?, f(2)?, f(3)? as u8))
                                });
                                match bind {
                                    // Root UAVs: 16B-aligned on host (bias in USER_VIEW_BIAS).
                                    Some((_, _, 1)) => 4,
                                    // System Root SRVs (252..=255 in space 1): whole host buffers.
                                    Some((slot, space, 0))
                                        if space == ROOT_CBV_SPACE
                                            && slot >= u32::from(SLOT_TABLES) =>
                                    {
                                        4
                                    }
                                    // Title Root SRVs (< 252): 4B-aligned GPU VA.
                                    _ => 2,
                                }
                            }
                            "dx.op.annotateHandle" => {
                                args.get(1).map_or(2, |&h| val_htz(&handle_tz, h))
                            }
                            _ => 2,
                        },
                        Op::Select(_, t, f) => val_htz(&handle_tz, *t).min(val_htz(&handle_tz, *f)),
                        _ => 2,
                    };
                    if next != handle_tz[i as usize] {
                        handle_tz[i as usize] = next;
                        h_changed = true;
                    }
                }
            }
            if !h_changed {
                break;
            }
        }

        // 2. Greatest fixed point for `tz` (`0..=32`), 34-sweep cap.
        let mut tz_changed = false;
        for _ in 0..34 {
            tz_changed = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    if !self.is_i32(self.insts[p as usize].ty) {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let next = inc
                        .iter()
                        .filter(|(_, from)| reached[*from])
                        .map(|&(v, _)| tz_of(&tz, v))
                        .min()
                        .unwrap_or(0);
                    if next != tz[p as usize] {
                        tz[p as usize] = next;
                        tz_changed = true;
                    }
                }
                for &i in &blk.body {
                    let inst = &self.insts[i as usize];
                    if !self.is_i32(inst.ty) {
                        continue;
                    }
                    let next = match &inst.op {
                        Op::Bin(op, a, b) => match op {
                            Bin::Add | Bin::Sub | Bin::Or | Bin::Xor => {
                                tz_of(&tz, *a).min(tz_of(&tz, *b))
                            }
                            Bin::And => tz_of(&tz, *a).max(tz_of(&tz, *b)),
                            Bin::Mul => tz_of(&tz, *a).saturating_add(tz_of(&tz, *b)).min(32),
                            Bin::Shl => match self.u32_const(*b) {
                                Some(s) if s < 32 => tz_of(&tz, *a).saturating_add(s as u8).min(32),
                                _ => 0,
                            },
                            _ => 0,
                        },
                        Op::Select(_, t, f) => tz_of(&tz, *t).min(tz_of(&tz, *f)),
                        Op::Call(f, args) => {
                            if self.funcs[*f as usize].name == "dx.op.binary.i32"
                                && args.len() == 3
                                && matches!(self.u32_const(args[0]), Some(39 | 40))
                            {
                                tz_of(&tz, args[1]).min(tz_of(&tz, args[2]))
                            } else {
                                0
                            }
                        }
                        _ => 0,
                    };
                    if next != tz[i as usize] {
                        tz[i as usize] = next;
                        tz_changed = true;
                    }
                }
            }
            if !tz_changed {
                break;
            }
        }

        // 3. Least fixed point for `max_u32` (widening from pass 8), 34-sweep cap.
        let mut hi_changed = false;
        for iter in 0..34 {
            hi_changed = false;
            let widen = iter >= 8;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    if !self.is_i32(self.insts[p as usize].ty) {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let next = inc
                        .iter()
                        .filter(|(_, from)| reached[*from])
                        .map(|&(v, _)| hi_of(&hi, v))
                        .max()
                        .unwrap_or(u32::MAX);
                    if next > hi[p as usize] {
                        hi[p as usize] = if widen { u32::MAX } else { next };
                        hi_changed = true;
                    }
                }
                for &i in &blk.body {
                    let inst = &self.insts[i as usize];
                    if !self.is_i32(inst.ty) {
                        continue;
                    }
                    let next = match &inst.op {
                        Op::Bin(op, a, b) => {
                            let (ha, hb) = (hi_of(&hi, *a), hi_of(&hi, *b));
                            match op {
                                Bin::And => ha.min(hb),
                                Bin::LShr => match self.u32_const(*b) {
                                    Some(s) if s < 32 => ha >> s,
                                    _ => u32::MAX,
                                },
                                Bin::URem => match self.u32_const(*b) {
                                    Some(m) if m > 0 => ha.min(m - 1),
                                    _ => ha,
                                },
                                Bin::UDiv => match self.u32_const(*b) {
                                    Some(d) if d > 0 => ha / d,
                                    _ => ha,
                                },
                                Bin::Shl => match self.u32_const(*b) {
                                    Some(s) if s < 32 => {
                                        let p = u64::from(ha) << s;
                                        if p <= u64::from(u32::MAX) {
                                            p as u32
                                        } else {
                                            u32::MAX
                                        }
                                    }
                                    _ => u32::MAX,
                                },
                                Bin::Mul => {
                                    let p = u64::from(ha) * u64::from(hb);
                                    if p <= u64::from(u32::MAX) {
                                        p as u32
                                    } else {
                                        u32::MAX
                                    }
                                }
                                Bin::Add => {
                                    let s = u64::from(ha) + u64::from(hb);
                                    if s <= u64::from(u32::MAX) {
                                        s as u32
                                    } else {
                                        u32::MAX
                                    }
                                }
                                Bin::Or | Bin::Xor => {
                                    let top = ha | hb;
                                    if top == 0 {
                                        0
                                    } else {
                                        u32::MAX >> top.leading_zeros()
                                    }
                                }
                                _ => u32::MAX,
                            }
                        }
                        Op::Cast(Cast::ZExt, x) => match self.types[self.type_of(*x).0 as usize] {
                            TypeDef::Int(bits) if bits < 32 => ((1u64 << bits) - 1) as u32,
                            _ => u32::MAX,
                        },
                        Op::Select(_, t, f) => hi_of(&hi, *t).max(hi_of(&hi, *f)),
                        Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                            "dx.op.binary.i32"
                                if args.len() == 3 && self.u32_const(args[0]) == Some(40) =>
                            {
                                hi_of(&hi, args[1]).min(hi_of(&hi, args[2]))
                            }
                            "dx.op.threadIdInGroup.i32" | "dx.op.flattenedThreadIdInGroup.i32" => {
                                1023
                            }
                            "dx.op.waveGetLaneIndex" => 127,
                            _ => u32::MAX,
                        },
                        _ => u32::MAX,
                    };
                    if next > hi[i as usize] {
                        hi[i as usize] = if widen { u32::MAX } else { next };
                        hi_changed = true;
                    }
                }
            }
            if !hi_changed {
                break;
            }
        }

        // Fail closed across all three lattices if any 34-sweep cap failed to converge.
        if h_changed || tz_changed || hi_changed {
            handle_tz.fill(2);
            tz.fill(0);
            hi.fill(u32::MAX);
        }

        (handle_tz, tz, hi)
    }

    fn is_system_table_load(&self, v: V, expected_slot: u8, depth: u8) -> bool {
        if depth > 6 {
            return false;
        }
        let V::Inst(id) = v else { return false };
        match &self.insts[id as usize].op {
            Op::Cast(Cast::Bitcast, inner) => {
                let V::Inst(ext_id) = *inner else {
                    return false;
                };
                let Op::Extract(V::Inst(load_id), 0) = self.insts[ext_id as usize].op else {
                    return false;
                };
                let Op::Call(f, args) = &self.insts[load_id as usize].op else {
                    return false;
                };
                if !self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.rawBufferLoad")
                {
                    return false;
                }
                args.get(1)
                    .and_then(|&h| self.root_binding_info(h))
                    .is_some_and(|(slot, space, class)| {
                        slot == u32::from(expected_slot) && space == ROOT_CBV_SPACE && class == 0
                    })
            }
            Op::Select(_, t, f) => {
                self.is_system_table_load(*t, expected_slot, depth + 1)
                    && self.is_system_table_load(*f, expected_slot, depth + 1)
            }
            Op::Phi(inc) => {
                !inc.is_empty()
                    && inc
                        .iter()
                        .all(|&(x, _)| self.is_system_table_load(x, expected_slot, depth + 1))
            }
            _ => false,
        }
    }

    /// True when `s` is provably `<= SHIFT_SAFE_MAX` (`0x7fff_0000`), either by
    /// `max_u32` or because it is a host view-shift (`SLOT_SHIFTS` `t253` or
    /// `listed_shift` `select(in_heap, t252_word << 4, t253_shift)`).
    fn is_bounded_view_shift(&self, s: V, hi: &[u32], depth: u8) -> bool {
        if depth > 6 {
            return false;
        }
        let max_v = match s {
            V::Const(c) => match &self.consts[c as usize] {
                (ty, Const::Int(x)) if self.is_i32(*ty) => *x as u32,
                _ => u32::MAX,
            },
            V::Inst(i) => hi[i as usize],
            _ => u32::MAX,
        };
        if max_v <= SHIFT_SAFE_MAX {
            return true;
        }
        if self.is_system_table_load(s, SLOT_SHIFTS, 0) {
            return true;
        }
        let V::Inst(id) = s else { return false };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, w, sh) if self.u32_const(*sh) == Some(4) => {
                self.is_system_table_load(*w, SLOT_TABLES, 0)
            }
            Op::Select(_, t, f) => {
                self.is_bounded_view_shift(*t, hi, depth + 1)
                    && self.is_bounded_view_shift(*f, hi, depth + 1)
            }
            Op::Phi(inc) => {
                !inc.is_empty()
                    && inc
                        .iter()
                        .all(|&(x, _)| self.is_bounded_view_shift(x, hi, depth + 1))
            }
            _ => false,
        }
    }

    fn unpeel_raw_clamp(&self, v: V) -> (V, Option<u32>) {
        let V::Inst(id) = v else { return (v, None) };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return (v, None);
        };
        if self.funcs[*f as usize].name == "dx.op.binary.i32"
            && args.len() == 3
            && self.u32_const(args[0]) == Some(40)
        {
            if self.u32_const(args[2]) == Some(RAW_CLAMP_MAX) {
                return (args[1], Some(*f));
            }
            if self.u32_const(args[1]) == Some(RAW_CLAMP_MAX) {
                return (args[2], Some(*f));
            }
        }
        (v, None)
    }

    fn match_shifted(&self, v: V) -> Option<(V, V)> {
        let V::Inst(sel_id) = v else { return None };
        let Op::Select(cond, off_arm, biased_arm) = self.insts[sel_id as usize].op else {
            return None;
        };
        let V::Inst(cmp_id) = cond else { return None };
        let Op::Cmp(pred::IULT, cmp_lhs, shift_cand) = self.insts[cmp_id as usize].op else {
            return None;
        };
        if cmp_lhs != biased_arm {
            return None;
        }
        let V::Inst(add_id) = biased_arm else {
            return None;
        };
        let Op::Bin(Bin::Add, a, b) = self.insts[add_id as usize].op else {
            return None;
        };
        if (a == off_arm && b == shift_cand) || (b == off_arm && a == shift_cand) {
            Some((off_arm, shift_cand))
        } else {
            None
        }
    }

    fn peel_noop_umin(&self, v: V, hi: &[u32]) -> V {
        let V::Inst(id) = v else { return v };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return v;
        };
        if self.funcs[*f as usize].name == "dx.op.binary.i32"
            && args.len() == 3
            && self.u32_const(args[0]) == Some(40)
        {
            let hi_val = |x: V| match x {
                V::Const(_) => self.u32_const(x).unwrap_or(u32::MAX),
                V::Inst(i) => hi[i as usize],
                _ => u32::MAX,
            };
            if let Some(k) = self.u32_const(args[2])
                && hi_val(args[1]) <= k
            {
                return args[1];
            }
            if let Some(k) = self.u32_const(args[1])
                && hi_val(args[2]) <= k
            {
                return args[2];
            }
        }
        v
    }

    fn decompose_offset(&self, v: V, tz: &[u8], hi: &[u32], depth: u8) -> (Option<V>, u32) {
        if depth > 8 {
            return (Some(v), 0);
        }
        let v = self.peel_noop_umin(v, hi);
        if let Some(k) = self.u32_const(v) {
            return (None, k);
        }
        let V::Inst(id) = v else {
            return (Some(v), 0);
        };
        let tz_val = |x: V| -> u8 {
            match x {
                V::Const(_) => self.u32_const(x).map_or(0, |u| u.trailing_zeros() as u8),
                V::Inst(i) => tz[i as usize],
                _ => 0,
            }
        };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some(k) = self.u32_const(b) {
                    let (base, d) = self.decompose_offset(a, tz, hi, depth + 1);
                    return (base, d.wrapping_add(k));
                }
                if let Some(k) = self.u32_const(a) {
                    let (base, d) = self.decompose_offset(b, tz, hi, depth + 1);
                    return (base, d.wrapping_add(k));
                }
                (Some(v), 0)
            }
            Op::Bin(Bin::Or, a, b) => {
                if let Some(k) = self.u32_const(b) {
                    let ta = tz_val(a);
                    if ta > 0 && (ta >= 32 || k < (1u32 << ta)) {
                        let (base, d) = self.decompose_offset(a, tz, hi, depth + 1);
                        return (base, d.wrapping_add(k));
                    }
                }
                if let Some(k) = self.u32_const(a) {
                    let tb = tz_val(b);
                    if tb > 0 && (tb >= 32 || k < (1u32 << tb)) {
                        let (base, d) = self.decompose_offset(b, tz, hi, depth + 1);
                        return (base, d.wrapping_add(k));
                    }
                }
                (Some(v), 0)
            }
            _ => (Some(v), 0),
        }
    }

    fn view_shift_max(&self, s: V, hi: &[u32], depth: u8) -> Option<u64> {
        if depth > 6 {
            return None;
        }
        if self.is_system_table_load(s, SLOT_SHIFTS, 0) {
            return Some(12);
        }
        match s {
            V::Const(_) => self.u32_const(s).map(u64::from),
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Select(_, t, f) => {
                    let (t, f) = (*t, *f);
                    Some(self.view_shift_max(t, hi, depth + 1)?.max(self.view_shift_max(f, hi, depth + 1)?))
                }
                _ => Some(u64::from(hi[i as usize])),
            },
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn can_coalesce_span(
        &self,
        base: Option<V>,
        d0: u32,
        span_bytes: u32,
        shift: Option<V>,
        clamped: bool,
        tz: &[u8],
        hi: &[u32],
    ) -> bool {
        if let Some(s) = shift
            && !self.is_bounded_view_shift(s, hi, 0)
        {
            return false;
        }
        let (base_tz, base_hi) = match base {
            None => (32u8, 0u32),
            Some(V::Const(_)) => match self.u32_const(base.unwrap()) {
                Some(k) => (k.trailing_zeros() as u8, k),
                None => (0, u32::MAX),
            },
            Some(V::Inst(i)) => (tz[i as usize], hi[i as usize]),
            Some(_) => (0, u32::MAX),
        };
        let in_range = |extra: u64| {
            u64::from(base_hi) + u64::from(d0) + u64::from(span_bytes) + extra <= u64::from(RAW_CLAMP_MAX)
        };
        if clamped {
            let extra = match shift {
                None => Some(0),
                Some(s) => self.view_shift_max(s, hi, 0),
            };
            return extra.is_some_and(in_range);
        }
        if in_range(0) {
            return true;
        }
        if base_tz >= 4 && (d0 & 15) + span_bytes < 16 {
            return true;
        }
        if span_bytes == 4 && base_tz >= 3 && (d0 & 7) == 0 {
            return true;
        }
        false
    }

    /// Coalesces same-block contiguous `+4` scalar `mask=1` `rawBufferLoad.f32`
    /// instructions within write-free epochs into `mask=3/7/15` vector loads.
    pub(crate) fn vectorize_raw_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tune_span: Option<usize> = None;
        let reached = self.reached();
        let effects = self.effects();
        let (_, tz, hi) = self.compute_lattices(&reached);

        // Verify every use of a candidate scalar `rawBufferLoad.f32` is `Op::Extract(_, 0)`.
        let mut has_ch0_use = vec![false; self.insts.len()];
        let mut bad_use = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        bad_use[src as usize] = true;
                    }
                });
            }
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(src), 0) => has_ch0_use[*src as usize] = true,
                    Op::Extract(V::Inst(src), _) => bad_use[*src as usize] = true,
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            bad_use[src as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                bad_use[src as usize] = true;
            }
        }

        let i32t = self.int(32);
        let i1t = self.int(1);
        let mut consumed = vec![false; self.insts.len()];
        let mut merged_into: Vec<Option<(V, u32)>> = vec![None; self.insts.len()];
        let mut any_merged = false;
        let mut uni_memo: Vec<Option<bool>> = vec![None; self.insts.len()];
        #[cfg(test)]
        super::uniform_analysis::oracle::static_uniform(self, "uniform.load_vec", 16, &uni_memo);

        for b in 0..self.blocks.len() {
            if !reached[b] || self.blocks[b].body.len() < 2 {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[b].body);

            // Partition `old_body` into write-free epochs `[start..end]`.
            let mut epochs = Vec::new();
            let mut start = 0usize;
            for (pos, &inst_id) in old_body.iter().enumerate() {
                if self.has_effect(&effects, inst_id) {
                    if start < pos {
                        epochs.push((start, pos));
                    }
                    start = pos + 1;
                }
            }
            if start < old_body.len() {
                epochs.push((start, old_body.len()));
            }

            let mut plans_by_pos: HashMap<usize, Vec<CoalescePlan>> = HashMap::default();

            for (ep_start, ep_end) in epochs {
                let mut groups: HashMap<GroupKey, Vec<LoadCand>> = HashMap::default();
                let mut group_order: Vec<GroupKey> = Vec::new();

                for pos in ep_start..ep_end {
                    let inst_id = old_body[pos];
                    if bad_use[inst_id as usize] || !has_ch0_use[inst_id as usize] {
                        continue;
                    }
                    let Op::Call(f, args) = &self.insts[inst_id as usize].op else {
                        continue;
                    };
                    let fname = self.funcs[*f as usize].name.as_str();
                    let ok_name = fname == "dx.op.rawBufferLoad.f32"
                        || (crate::emit::e3_load_vec_wide_enabled()
                            && fname == "dx.op.rawBufferLoad.i32");
                    if !ok_name
                        || args.len() != 6
                        || self.u32_const(args[0]) != Some(139)
                        || self.i8_const(args[4]) != Some(1)
                    {
                        continue;
                    }
                    let handle = args[1];
                    let (inner, mut umin_func) = self.unpeel_raw_clamp(args[2]);
                    if umin_func.is_some() && self.peel_noop_umin(args[2], &hi) == inner {
                        umin_func = None;
                    }
                    let load_func = *f;

                    let mut push_cand = |key: GroupKey, delta: u32| {
                        let list = groups.entry(key).or_insert_with(|| {
                            group_order.push(key);
                            Vec::new()
                        });
                        if !list.iter().any(|c| c.delta == delta) {
                            list.push(LoadCand {
                                pos,
                                inst: inst_id,
                                func: load_func,
                                delta,
                            });
                        }
                    };

                    if let Some((off_arm, shift_v)) = self.match_shifted(inner) {
                        let (base, delta) = self.decompose_offset(off_arm, &tz, &hi, 0);
                        push_cand(
                            GroupKey {
                                load_func,
                                handle,
                                base,
                                shift: Some(shift_v),
                                umin_func,
                            },
                            delta,
                        );
                    } else {
                        let (base, delta) = self.decompose_offset(inner, &tz, &hi, 0);
                        push_cand(
                            GroupKey {
                                load_func,
                                handle,
                                base,
                                shift: None,
                                umin_func,
                            },
                            delta,
                        );
                        // `FOLD` simplifies `shifted(0, S)` to `S`; register it
                        // under `(base = None, shift = Some(S), delta = 0)` too.
                        if base == Some(inner)
                            && delta == 0
                            && self.is_bounded_view_shift(inner, &hi, 0)
                        {
                            push_cand(
                                GroupKey {
                                    load_func,
                                    handle,
                                    base: None,
                                    shift: Some(inner),
                                    umin_func,
                                },
                                0,
                            );
                        }
                    }
                }

                for key in &group_order {
                    if let Some(list) = groups.get_mut(key) {
                        list.sort_by_key(|c| c.delta);
                    }
                }

                // Prefer wider vectorization first (4 -> 3 -> 2).
                for target_w in [4usize, 3, 2] {
                    for key in &group_order {
                        let Some(list) = groups.get(key) else {
                            continue;
                        };
                        if list.len() < target_w {
                            continue;
                        }
                        let mut idx = 0usize;
                        while idx + target_w <= list.len() {
                            if consumed[list[idx].inst as usize] {
                                idx += 1;
                                continue;
                            }
                            let d0 = list[idx].delta;
                            let span = 4 * (target_w as u32 - 1);
                            let mut contiguous = true;
                            for lane in 1..target_w {
                                let cand = &list[idx + lane];
                                if consumed[cand.inst as usize]
                                    || u64::from(cand.delta)
                                        != u64::from(d0) + 4 * (lane as u64)
                                {
                                    contiguous = false;
                                    break;
                                }
                            }
                            if !contiguous
                                || !self.can_coalesce_span(
                                    key.base, d0, span, key.shift, key.umin_func.is_some(), &tz, &hi,
                                )
                            {
                                idx += 1;
                                continue;
                            }
                            let slice = &list[idx..idx + target_w];
                            let anchor_pos = slice.iter().map(|c| c.pos).min().unwrap();
                            let last_pos = slice.iter().map(|c| c.pos).max().unwrap();
                            let wide = tune_span.map_or_else(crate::emit::e3_load_vec_wide_enabled, |span| {
                                span > MAX_COALESCE_INST_SPAN
                            });
                            let max_span = if wide {
                                if uni_memo.len() < self.insts.len() {
                                    uni_memo.resize(self.insts.len(), None);
                                }
                                let is_unif = super::uniformity::uniform(
                                    self,
                                    key.handle,
                                    &mut uni_memo,
                                    16,
                                ) && key.base.is_none_or(|bv| {
                                    super::uniformity::uniform(self, bv, &mut uni_memo, 16)
                                }) && key.shift.is_none_or(|sv| {
                                    super::uniformity::uniform(self, sv, &mut uni_memo, 16)
                                });
                                if is_unif {
                                    tune_span.unwrap_or(MAX_UNIFORM_COALESCE_INST_SPAN)
                                } else {
                                    MAX_COALESCE_INST_SPAN
                                }
                            } else {
                                tune_span.unwrap_or(MAX_COALESCE_INST_SPAN)
                            };
                            if last_pos - anchor_pos > max_span {
                                idx += 1;
                                continue;
                            }
                            let members: Vec<u32> = slice.iter().map(|c| c.inst).collect();
                            for &m in &members {
                                consumed[m as usize] = true;
                            }
                            plans_by_pos.entry(anchor_pos).or_default().push(CoalescePlan {
                                anchor_pos,
                                load_func: slice[0].func,
                                umin_func: key.umin_func,
                                handle: key.handle,
                                base: key.base,
                                d0,
                                shift: key.shift,
                                members,
                            });
                            idx += target_w;
                        }
                    }
                }
            }

            if plans_by_pos.is_empty() {
                self.blocks[b].body = old_body;
                continue;
            }

            any_merged = true;
            let op_139 = self.i32(139);
            let op_40 = self.i32(40);
            let clamp_v = self.i32(RAW_CLAMP_MAX);
            let iu = self.undef(i32t);
            let align4 = self.i32(4);

            let mut new_body = Vec::with_capacity(old_body.len());
            for (pos, &inst_id) in old_body.iter().enumerate() {
                if let Some(plans) = plans_by_pos.remove(&pos) {
                    for plan in plans {
                        debug_assert_eq!(plan.anchor_pos, pos);
                        let ret_ty = self.insts[plan.members[0] as usize].ty;
                        let off0 = match (plan.base, plan.d0) {
                            (None, d) => self.i32(d),
                            (Some(base), 0) => base,
                            (Some(base), d) => {
                                let kd = self.i32(d);
                                self.push_into(&mut new_body, i32t, Op::Bin(Bin::Add, base, kd))
                            }
                        };
                        let shifted = match plan.shift {
                            None => off0,
                            Some(s) if plan.base.is_none() && plan.d0 == 0 => s,
                            Some(s) => {
                                let biased =
                                    self.push_into(&mut new_body, i32t, Op::Bin(Bin::Add, off0, s));
                                let wrapped = self.push_into(
                                    &mut new_body,
                                    i1t,
                                    Op::Cmp(pred::IULT, biased, s),
                                );
                                self.push_into(
                                    &mut new_body,
                                    i32t,
                                    Op::Select(wrapped, off0, biased),
                                )
                            }
                        };
                        let final_off = match plan.umin_func {
                            Some(uf) => self.push_into(
                                &mut new_body,
                                i32t,
                                Op::Call(uf, vec![op_40, shifted, clamp_v]),
                            ),
                            None => shifted,
                        };
                        let mask = self.i8((1u8 << plan.members.len()) - 1);
                        let wide = self.push_into(
                            &mut new_body,
                            ret_ty,
                            Op::Call(
                                plan.load_func,
                                vec![op_139, plan.handle, final_off, iu, mask, align4],
                            ),
                        );
                        merged_into.resize(self.insts.len(), None);
                        for (lane, &old_inst) in plan.members.iter().enumerate() {
                            merged_into[old_inst as usize] = Some((wide, lane as u32));
                        }
                    }
                }
                if inst_id as usize >= consumed.len() || !consumed[inst_id as usize] {
                    new_body.push(inst_id);
                }
            }
            self.blocks[b].body = new_body;
        }

        if any_merged {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), ch) = &mut inst.op
                    && *ch == 0
                    && let Some(Some((wide, lane))) = merged_into.get(*src as usize).copied()
                {
                    inst.op = Op::Extract(wide, lane);
                }
            }
        }

        any_merged
    }

    /// Upgrades `alignment` on wide `dx.op.rawBufferLoad.*` (`139`) and
    /// `dx.op.rawBufferStore.*` (`140`) calls to `8` or `16` when both the
    /// handle's hardware base and the byte offset are provably aligned.
    pub(crate) fn propagate_raw_alignment(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let reached = self.reached();
        let (handle_tz, tz, _) = self.compute_lattices(&reached);

        let htz_of = |v: V| -> u8 {
            match v {
                V::Inst(i) => handle_tz.get(i as usize).copied().unwrap_or(2),
                _ => 2,
            }
        };
        let otz_of = |v: V| -> u8 {
            match v {
                V::Const(_) => self.u32_const(v).map_or(0, |u| u.trailing_zeros() as u8),
                V::Inst(i) => tz.get(i as usize).copied().unwrap_or(0),
                _ => 0,
            }
        };

        let mut upgrades: Vec<(u32, usize, u32)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                let fname = self.funcs[*f as usize].name.as_str();
                let (mask_idx, align_idx) = if fname.starts_with("dx.op.rawBufferLoad")
                    && args.len() == 6
                    && self.u32_const(args[0]) == Some(139)
                {
                    (4usize, 5usize)
                } else if fname.starts_with("dx.op.rawBufferStore")
                    && args.len() == 10
                    && self.u32_const(args[0]) == Some(140)
                {
                    (8usize, 9usize)
                } else {
                    continue;
                };
                let Some(mask) = self.i8_const(args[mask_idx]).map(|m| m & 0xf) else {
                    continue;
                };
                let Some(cur_align) = self.u32_const(args[align_idx]) else {
                    continue;
                };
                let eff_tz = htz_of(args[1]).min(otz_of(args[2])).min(4);
                let target_align = match mask {
                    3 => {
                        if eff_tz >= 3 {
                            8
                        } else {
                            4
                        }
                    }
                    7 | 15 => {
                        if eff_tz >= 4 {
                            16
                        } else if eff_tz >= 3 {
                            8
                        } else {
                            4
                        }
                    }
                    _ => 4,
                };
                if target_align > cur_align {
                    upgrades.push((i, align_idx, target_align));
                }
            }
        }

        let count = upgrades.len();
        for (inst_id, align_idx, target_align) in upgrades {
            let align_v = self.i32(target_align);
            if let Op::Call(_, args) = &mut self.insts[inst_id as usize].op {
                args[align_idx] = align_v;
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{SLOT_MEMORY, Shader};
    use crate::emit::{bitcode::Attr, with_load_vectorize_align};

    #[test]
    fn table_span_requires_the_same_epoch_and_demanded_adjacent_words() {
        for (count, gap, negative, expected) in [(2, 32, 0, 1), (4, 32, 0, 1),
            (2, 64, 0, 0), (2, 32, 1, 0), (2, 32, 2, 0), (2, 32, 3, 0)] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let base = s.m.i32(u32::MAX - 31);
            let handle = s.root_srv_handle(SLOT_TABLES);
            let undef = s.m.undef(s.t.i32);
            let one = s.m.i8(1);
            let four = s.m.i32(4);
            let ret = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
            for i in 0..count {
                if i == 1 && negative == 1 {
                    s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[four]);
                }
                let k = s.m.i32(if i == 1 && negative == 2 { 64 } else { gap * i });
                let five = s.m.i32(5);
                let two = s.m.i32(2);
                let addr = s.m.bin(b, Bin::Add, base, k);
                let slot = s.m.bin(b, Bin::LShr, addr, five);
                let byte = s.m.bin(b, Bin::Shl, slot, two);
                let raw = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139,
                    &[handle, byte, undef, one, four]);
                let val = s.m.extract(b, raw, 0);
                if i == 1 && negative == 3 {
                    s.m.extract(b, raw, 4);
                }
                s.m.note_table_word(b, base, gap * i, val);
            }
            s.m.terminate(b, Term::Ret);
            assert_eq!(s.m.join_table_words(), expected, "count={count} gap={gap} negative={negative}");
            if expected != 0 {
                assert_eq!(s.m.blocks.iter().map(|b| b.phis.len()).sum::<usize>(), count as usize);
                assert!(s.m.well_formed().is_ok());
            }
        }
    }

    fn clamped_pair_masks(base_mask: Option<u32>, offsets: [u32; 2]) -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let four = s.m.i32(4);
        let limit = s.m.i32(RAW_CLAMP_MAX);
        let ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
        let raw = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret_i32, 139, &[srv, tid, u, m1, al4]);
        let mut word = s.m.extract(b, raw, 0);
        if let Some(mask) = base_mask {
            let mask_v = s.m.i32(mask);
            word = s.m.bin(b, Bin::And, word, mask_v);
        }
        let base = s.m.bin(b, Bin::Shl, word, four);
        for k in offsets {
            let kv = s.m.i32(k);
            let addr = s.m.bin(b, Bin::Add, base, kv);
            let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[addr, limit]);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, clamped, u, m1, al4]);
            s.m.extract(b, ld, 0);
        }
        s.m.terminate(b, Term::Ret);
        s.m.vectorize_raw_loads();
        raw_loads(&s.m).into_iter().map(|(mask, _)| mask).collect()
    }

    #[test]
    fn vectorizer_keeps_clamped_loads_apart_unless_the_clamp_is_proven_inactive() {
        for offsets in [[0, 4], [8, 12], [80, 84], [92, 96]] {
            assert_eq!(clamped_pair_masks(None, offsets), vec![1, 1], "{offsets:?}");
            assert_eq!(clamped_pair_masks(Some(0xFFFF), offsets), vec![3], "{offsets:?}");
        }
    }

    fn raw_loads(m: &Module) -> Vec<(u8, u32)> {
        let reached = m.reached();
        let mut out = Vec::new();
        for (b, blk) in m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, args) = &m.insts[i as usize].op
                    && m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32"
                {
                    let mask = m.i8_const(args[4]).unwrap();
                    let align = m.u32_const(args[5]).unwrap();
                    out.push((mask, align));
                }
            }
        }
        out
    }

    #[test]
    fn alignment_proof_distinguishes_aligned_heap_uav_and_unaligned_title_srv_or_shifted() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let four = s.m.i32(4);
        let mask15 = s.m.i8(15);
        let mask3 = s.m.i8(3);

        // 1. Heap handle at 16B-aligned offset (row * 16) => upgrades to align=16.
        let slot = s.m.i32(12);
        let h_heap = s.heap_handle(b, slot, false, false, (11, 0));
        let off_16 = s.m.i32(64);
        let l_heap = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_heap, off_16, undef, mask15, four],
        );
        let v0a = s.m.extract(b, l_heap, 0);
        let v0b = s.m.extract(b, l_heap, 1);
        let v0c = s.m.extract(b, l_heap, 2);
        let v0d = s.m.extract(b, l_heap, 3);
        let v0ab = s.m.bin(b, Bin::Add, v0a, v0b);
        let v0cd = s.m.bin(b, Bin::Add, v0c, v0d);
        let v0 = s.m.bin(b, Bin::Add, v0ab, v0cd);

        // 2. System Root SRV (SLOT_MEMORY = 254) at 8B-aligned offset (idx << 3) => align=8.
        let h_sys = s.root_srv_handle(SLOT_MEMORY);
        let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let k3 = s.m.i32(3);
        let off_8 = s.m.bin(b, Bin::Shl, tid, k3);
        let l_sys = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_sys, off_8, undef, mask3, four],
        );
        let v1a = s.m.extract(b, l_sys, 0);
        let v1b = s.m.extract(b, l_sys, 1);
        let v1 = s.m.bin(b, Bin::Add, v1a, v1b);

        // 3. Title Root SRV (slot 3 < 252) at byte 0 => MUST stay align=4!
        let h_title = s.root_srv_handle(3);
        let l_title = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_title, zero, undef, mask15, four],
        );
        let v2a = s.m.extract(b, l_title, 0);
        let v2b = s.m.extract(b, l_title, 1);
        let v2c = s.m.extract(b, l_title, 2);
        let v2d = s.m.extract(b, l_title, 3);
        let v2ab = s.m.bin(b, Bin::Add, v2a, v2b);
        let v2cd = s.m.bin(b, Bin::Add, v2c, v2d);
        let v2 = s.m.bin(b, Bin::Add, v2ab, v2cd);

        // 4. Heap handle with runtime t253 shift => MUST stay align=4!
        let h_shifts = s.root_srv_handle(SLOT_SHIFTS);
        let mask1 = s.m.i8(1);
        let shift_load = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_shifts, zero, undef, mask1, four],
        );
        let shift_f = s.m.extract(b, shift_load, 0);
        let shift_i = s.m.cast(b, Cast::Bitcast, shift_f, s.t.i32);
        let off_unaligned = s.m.bin(b, Bin::Add, off_16, shift_i);
        let l_shifted = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_heap, off_unaligned, undef, mask15, four],
        );
        let v3a = s.m.extract(b, l_shifted, 0);
        let v3b = s.m.extract(b, l_shifted, 1);
        let v3c = s.m.extract(b, l_shifted, 2);
        let v3d = s.m.extract(b, l_shifted, 3);
        let v3ab = s.m.bin(b, Bin::Add, v3a, v3b);
        let v3cd = s.m.bin(b, Bin::Add, v3c, v3d);
        let v3 = s.m.bin(b, Bin::Add, v3ab, v3cd);

        // 5. Root UAV store at 16B-aligned offset => upgrades rawBufferStore align=16.
        let h_uav = s.root_uav_handle(0);
        let sum01 = s.m.bin(b, Bin::Add, v0, v1);
        let sum23 = s.m.bin(b, Bin::Add, v2, v3);
        let vi0 = s.m.cast(b, Cast::Bitcast, sum01, s.t.i32);
        let vi1 = s.m.cast(b, Cast::Bitcast, sum23, s.t.i32);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, off_16, undef, vi0, vi1, vi0, vi1, mask15, four],
        );
        s.m.terminate(b, Term::Ret);

        with_load_vectorize_align(true, || s.m.optimise(super::super::opt::MODULE));

        assert_eq!(
            raw_loads(&s.m),
            vec![(15, 16), (3, 8), (15, 4), (1, 4), (15, 4)]
        );
        // Check that rawBufferStore upgraded to align=16 as well.
        let store_aligns: Vec<u32> = s
            .m
            .blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &s.m.insts[i as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferStore.i32" => {
                    s.m.u32_const(args[9])
                }
                _ => None,
            })
            .collect();
        assert_eq!(store_aligns, vec![16]);
    }

    #[test]
    fn coalesces_contiguous_scalar_runs_and_preserves_store_and_barrier_ordering() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let undef = s.m.undef(s.t.i32);
        let four = s.m.i32(4);
        let mask1 = s.m.i8(1);

        let slot = s.m.i32(5);
        let h_heap = s.heap_handle(b, slot, false, false, (11, 0));
        let h_uav = s.root_uav_handle(0);

        // Four contiguous scalar loads at 32, 36, 40, 44 => coalesces into 1x (mask=15, align=16).
        let mut vals = Vec::new();
        for off in [32u32, 36, 40, 44] {
            let at = s.m.i32(off);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_heap, at, undef, mask1, four],
            );
            vals.push(s.m.extract(b, r, 0));
        }

        // Two scalar loads split by a barrier => MUST NOT coalesce across the barrier!
        let at64 = s.m.i32(64);
        let r_pre = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_heap, at64, undef, mask1, four],
        );
        vals.push(s.m.extract(b, r_pre, 0));

        let mode = s.m.i32(9);
        s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);

        let at68 = s.m.i32(68);
        let r_post = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_heap, at68, undef, mask1, four],
        );
        vals.push(s.m.extract(b, r_post, 0));

        // Adversarial wrap-boundary pair at 0xffff_fffc and 0 => MUST NOT coalesce!
        for off in [0xffff_fffcu32, 0] {
            let at = s.m.i32(off);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_heap, at, undef, mask1, four],
            );
            vals.push(s.m.extract(b, r, 0));
        }

        let mut acc = vals[0];
        for &v in &vals[1..] {
            acc = s.m.bin(b, Bin::Add, acc, v);
        }
        let acc_i = s.m.cast(b, Cast::Bitcast, acc, s.t.i32);
        let zero = s.m.i32(0);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, zero, undef, acc_i, undef, undef, undef, mask1, four],
        );
        s.m.terminate(b, Term::Ret);

        with_load_vectorize_align(true, || s.m.optimise(super::super::opt::MODULE));

        // Expected surviving loads:
        // - 1x coalesced v4 at 32 (mask=15, align=16)
        // - 1x pre-barrier scalar at 64 (mask=1, align=4)
        // - 1x post-barrier scalar at 68 (mask=1, align=4)
        // - 2x wrap-boundary scalars at 0xffff_fffc and 0 (mask=1, align=4)
        assert_eq!(
            raw_loads(&s.m),
            vec![(15, 16), (1, 4), (1, 4), (1, 4), (1, 4)]
        );
    }

    #[test]
    fn coalesces_shifted_loads_including_folded_zero_lead_offset() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let undef = s.m.undef(s.t.i32);
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let mask1 = s.m.i8(1);

        let slot = s.m.i32(9);
        let h_heap = s.heap_handle(b, slot, false, false, (11, 0));
        let h_shifts = s.root_srv_handle(SLOT_SHIFTS);
        let shift_r = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h_shifts, zero, undef, mask1, four],
        );
        let shift_f = s.m.extract(b, shift_r, 0);
        let shift = s.m.cast(b, Cast::Bitcast, shift_f, s.t.i32);

        let mut vals = Vec::new();
        for off in [0u32, 4, 8, 12] {
            let off_v = s.m.i32(off);
            let biased = s.m.bin(b, Bin::Add, off_v, shift);
            let wrapped = s.m.cmp(b, pred::IULT, biased, shift);
            let sel = s.m.select(b, wrapped, off_v, biased);
            let r = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_heap, sel, undef, mask1, four],
            );
            vals.push(s.m.extract(b, r, 0));
        }

        let mut acc = vals[0];
        for &v in &vals[1..] {
            acc = s.m.bin(b, Bin::Add, acc, v);
        }
        let acc_i = s.m.cast(b, Cast::Bitcast, acc, s.t.i32);
        let h_uav = s.root_uav_handle(0);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, zero, undef, acc_i, undef, undef, undef, mask1, four],
        );
        s.m.terminate(b, Term::Ret);

        with_load_vectorize_align(true, || s.m.optimise(super::super::opt::MODULE));

        // 1x t253 shift load (mask=1, align=4) + 1x coalesced v4 shifted load (mask=15, align=4, NOT 16!).
        assert_eq!(raw_loads(&s.m), vec![(1, 4), (15, 4)]);
    }

    #[test]
    fn non_converging_over_34_sweep_cycle_fails_closed_to_align_4() {
        let build_reverse_cycle = |chain_len: usize| -> Shader {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let entry = s.entry;
            let i32t = s.t.i32;
            let undef = s.m.undef(i32t);
            let zero = s.m.i32(0);
            let four = s.m.i32(4);
            let c64 = s.m.i32(64);
            let mask15 = s.m.i8(15);
            let mask1 = s.m.i8(1);

            let slot = s.m.i32(7);
            let h_heap = s.heap_handle(entry, slot, false, false, (11, 0));
            let h_uav = s.root_uav_handle(0);
            let tid = s.op(
                entry,
                "flattenedThreadIdInGroup.i32",
                Attr::ReadNone,
                i32t,
                96,
                &[],
            );
            let ud_h = s.user_data_handle();
            let cb = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud_h, zero]);
            let cb0 = s.m.extract(entry, cb, 0);
            let cond = s.m.cmp(entry, pred::NE, cb0, zero);

            // Allocate blocks[0..chain_len] in ascending block-ID order, then wire
            // control flow backward (blocks[chain_len - 1] -> ... -> blocks[0] -> loop)
            // so each fixed-point sweep advances the unaligned `4` seed by only 1 hop.
            let mut step_blocks = Vec::with_capacity(chain_len);
            let mut bypass_blocks = Vec::with_capacity(chain_len);
            let mut phis = Vec::with_capacity(chain_len);
            for _ in 0..chain_len {
                let sb = s.m.new_block();
                let pb = s.m.new_block();
                let p = s.m.phi(sb, i32t);
                step_blocks.push(sb);
                bypass_blocks.push(pb);
                phis.push(p);
            }
            let exit_blk = s.m.new_block();

            let top = chain_len - 1;
            s.m.terminate(entry, Term::Br(step_blocks[top]));
            s.m.set_phi(phis[top], vec![(four, entry), (phis[0], step_blocks[0])]);

            for k in (0..top).rev() {
                let src_b = step_blocks[k + 1];
                let dst_b = step_blocks[k];
                let byp_b = bypass_blocks[k];
                let src_phi = phis[k + 1];
                s.m.terminate(src_b, Term::CondBr(cond, dst_b, byp_b));
                let bumped = s.m.bin(byp_b, Bin::Add, src_phi, c64);
                s.m.terminate(byp_b, Term::Br(dst_b));
                s.m.set_phi(phis[k], vec![(src_phi, src_b), (bumped, byp_b)]);
            }
            s.m.terminate(step_blocks[0], Term::CondBr(cond, step_blocks[top], exit_blk));

            // Load 1: uses `phis[0]`, whose runtime value is `4 + 64*m` (mod 16 == 4).
            // If >34 sweeps did not fail closed, `phis[0]` would still hold optimistic `tz = 6`!
            let r_cycle = s.op(
                exit_blk,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_heap, phis[0], undef, mask15, four],
            );
            let vc0 = s.m.extract(exit_blk, r_cycle, 0);
            let vc1 = s.m.extract(exit_blk, r_cycle, 1);
            let vc2 = s.m.extract(exit_blk, r_cycle, 2);
            let vc3 = s.m.extract(exit_blk, r_cycle, 3);
            let vcab = s.m.bin(exit_blk, Bin::Add, vc0, vc1);
            let vccd = s.m.bin(exit_blk, Bin::Add, vc2, vc3);
            let v_cycle = s.m.bin(exit_blk, Bin::Add, vcab, vccd);

            // Load 2: heap handle at constant 64 (`tz = 6`), testing `handle_tz = 2` fail-closed.
            let r_const = s.op(
                exit_blk,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_heap, c64, undef, mask15, four],
            );
            let vk0 = s.m.extract(exit_blk, r_const, 0);
            let vk1 = s.m.extract(exit_blk, r_const, 1);
            let vk2 = s.m.extract(exit_blk, r_const, 2);
            let vk3 = s.m.extract(exit_blk, r_const, 3);
            let vkab = s.m.bin(exit_blk, Bin::Add, vk0, vk1);
            let vkcd = s.m.bin(exit_blk, Bin::Add, vk2, vk3);
            let v_const = s.m.bin(exit_blk, Bin::Add, vkab, vkcd);

            // Loads 3 & 4: contiguous scalar loads at `tid` and `tid + 4`, testing `hi = u32::MAX` fail-closed.
            let tid_plus_4 = s.m.bin(exit_blk, Bin::Add, tid, four);
            let r_s0 = s.op(
                exit_blk,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_heap, tid, undef, mask1, four],
            );
            let r_s1 = s.op(
                exit_blk,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h_heap, tid_plus_4, undef, mask1, four],
            );
            let v_s0 = s.m.extract(exit_blk, r_s0, 0);
            let v_s1 = s.m.extract(exit_blk, r_s1, 0);

            let sum0 = s.m.bin(exit_blk, Bin::Add, v_cycle, v_const);
            let sum1 = s.m.bin(exit_blk, Bin::Add, v_s0, v_s1);
            let total = s.m.bin(exit_blk, Bin::Add, sum0, sum1);
            let total_i = s.m.cast(exit_blk, Cast::Bitcast, total, i32t);
            s.op(
                exit_blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, zero, undef, total_i, undef, undef, undef, mask1, four],
            );
            s.m.terminate(exit_blk, Term::Ret);
            s
        };

        // Control (`chain_len = 10`, converges in <34 sweeps):
        // - `r_cycle` (`phis[0]` = `4 + 64*m`) converges to `tz = 2` => `(15, 4)`
        // - `r_const` (`c64` on `h_heap`) upgrades to `(15, 16)`
        // - `r_s0, r_s1` (`tid <= 1023`) coalesce to `(3, 4)`
        let mut converged_shader = build_reverse_cycle(10);
        with_load_vectorize_align(true, || {
            converged_shader.m.optimise(super::super::opt::MODULE & !super::super::opt::WIDE);
        });
        assert_eq!(
            raw_loads(&converged_shader.m),
            vec![(15, 4), (15, 16), (3, 4)]
        );

        // Adversarial (`chain_len = 40`, exceeds 34-sweep cap):
        // Verify raw lattice fails closed to `(handle_tz = 2, tz = 0, hi = u32::MAX)`
        // and every load stays at `align = 4` with uncoalesced `tid` scalars!
        let mut unconverged_shader = build_reverse_cycle(40);
        let reached = unconverged_shader.m.reached();
        let (htz, tz, hi) = unconverged_shader.m.compute_lattices(&reached);
        assert!(htz.iter().all(|&x| x == 2));
        assert!(tz.iter().all(|&x| x == 0));
        assert!(hi.iter().all(|&x| x == u32::MAX));

        with_load_vectorize_align(true, || {
            unconverged_shader
                .m
                .optimize_raw_loads_and_alignment(super::super::opt::MODULE & !super::super::opt::WIDE);
        });
        assert_eq!(
            raw_loads(&unconverged_shader.m),
            vec![(15, 4), (15, 4), (1, 4), (1, 4)]
        );
    }
}
