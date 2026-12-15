//! `W14-FINITE-LEGACY-MUL` (`LEGACY_MUL=data` + `deccb2f` guard + hardened `f16` & `-0.0` safety,
//! cache tag `(8, 66)`):
//! Eliminates or narrows `v_mul_legacy_f32` / `v_mac_legacy_f32` / `v_mad_legacy_f32` zero-guards
//! (`select(a == 0 || b == 0, +0.0, a * b)`) using a finite-data fixpoint with `deccb2f`
//! integer exponent-mask guards, hardened `f16` exponent/overflow guards, and a backward
//! `-0.0f` sign-insensitivity proof so bit-exact `0`-ULP (`bv_eq_f32`) holds for all finite data.

use super::*;

/// Exponent bits of an IEEE-754 `f32` (`bits 30..23`).
const F32_EXP_MASK: u64 = 0x7F80_0000;
/// Exponent bits of an IEEE-754 `f16` in the low 16 bits (`bits 14..10`).
const F16_EXP_MASK: u64 = 0x7C00;

/// Monotone power-of-two exponent upper bound lattice (`-127..=127`, `128 = Unbounded`).
const EXP_BOT: i16 = -128;
const EXP_MIN: i16 = -127;
const EXP_MAX_FINITE: i16 = 127;
const EXP_UNBOUNDED: i16 = 128;

/// Exact integer power-of-two ceiling `e` such that `|k| <= 2^e` (`128` if non-finite or `> 2^127`).
fn exact_pow2_ceil_i16(k: f32) -> i16 {
    if !k.is_finite() {
        return EXP_UNBOUNDED;
    }
    let abs_bits = k.to_bits() & 0x7FFF_FFFF;
    if abs_bits == 0 {
        return EXP_MIN;
    }
    let exp = ((abs_bits >> 23) as i32) - 127;
    if exp < -126 {
        return -126;
    }
    let mant = abs_bits & 0x007F_FFFF;
    let ce = exp + i32::from(mant != 0);
    if ce > i32::from(EXP_MAX_FINITE) {
        EXP_UNBOUNDED
    } else {
        ce as i16
    }
}

/// Whether `dx.op` `code` reads finite data from constant buffers, buffers, or textures.
fn reads_data(code: u64) -> bool {
    matches!(code, 59 | 60..=66 | 68 | 73 | 74 | 139)
}

#[derive(Clone, Copy)]
struct FiniteState {
    /// `true` if the value may be `NaN` or `±Inf` as an `f32` (`(bits & 0x7F80_0000) == 0x7F80_0000`).
    nf_f32: bool,
    /// `true` if the value's low 16 bits may be `NaN` or `±Inf` as an `f16` (`(bits & 0x7C00) == 0x7C00`).
    nf_f16: bool,
}

impl FiniteState {
    const BOTH_FINITE: Self = Self {
        nf_f32: false,
        nf_f16: false,
    };
    const BOTH_BAD: Self = Self {
        nf_f32: true,
        nf_f16: true,
    };
}

/// Exact power-of-two ceiling exponent `e` such that `|k| <= 2^e` for finite `f32` `k`,
/// avoiding `f32::log2()` rounding error at exact powers of two.
fn exact_pow2_ceil(k: f32) -> f32 {
    let abs_bits = k.to_bits() & 0x7FFF_FFFF;
    if abs_bits == 0 {
        return -126.0;
    }
    let exp = ((abs_bits >> 23) as i32) - 127;
    if exp < -126 {
        return -126.0;
    }
    let mant = abs_bits & 0x007F_FFFF;
    (exp + i32::from(mant != 0)) as f32
}

/// Exact power-of-two floor exponent `e` such that `|k| >= 2^e` for normal finite `f32` `k`
/// (`|k| >= f32::MIN_POSITIVE`).
fn exact_pow2_floor(k: f32) -> f32 {
    let abs_bits = k.to_bits() & 0x7FFF_FFFF;
    (((abs_bits >> 23) as i32) - 127) as f32
}

impl Module {
    fn flm_is_float_ty(&self, ty: Ty) -> bool {
        matches!(self.types.get(ty.0 as usize), Some(TypeDef::Float))
    }

    fn flm_is_half_ty(&self, ty: Ty) -> bool {
        matches!(self.types.get(ty.0 as usize), Some(TypeDef::Half))
    }

    fn flm_float_bits_k(&self, v: V) -> Option<u32> {
        let mut cur = v;
        for _ in 0..4 {
            match cur {
                V::Const(i) => {
                    let (cty, cval) = self.consts.get(i as usize)?;
                    return match (self.types.get(cty.0 as usize), cval) {
                        (Some(TypeDef::Float), Const::Float(bits)) => Some(*bits),
                        (Some(TypeDef::Int(32)), Const::Int(bits)) => Some(*bits as u32),
                        _ => None,
                    };
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Cast(Cast::Bitcast, inner) => cur = inner,
                    _ => return None,
                },
                _ => return None,
            }
        }
        None
    }

    fn flm_float_k(&self, v: V) -> Option<f32> {
        self.flm_float_bits_k(v).map(f32::from_bits)
    }

    fn flm_const_finite_f32(&self, v: V) -> bool {
        if let V::Const(i) = v
            && self
                .consts
                .get(i as usize)
                .is_some_and(|(ty, _)| self.flm_is_half_ty(*ty))
        {
            return false;
        }
        if let Some(bits) = self.flm_float_bits_k(v) {
            return (bits as u64 & F32_EXP_MASK) != F32_EXP_MASK;
        }
        self.int_k(v)
            .is_some_and(|(bits, x)| bits != 32 || (x & F32_EXP_MASK) != F32_EXP_MASK)
    }

    fn flm_const_finite_f16(&self, v: V) -> bool {
        if let V::Const(i) = v
            && self
                .consts
                .get(i as usize)
                .is_some_and(|(ty, _)| self.flm_is_half_ty(*ty))
        {
            return false;
        }
        if let Some((_, x)) = self.int_k(v) {
            return (x & F16_EXP_MASK) != F16_EXP_MASK;
        }
        if let Some(bits) = self.flm_float_bits_k(v) {
            return (bits as u64 & F16_EXP_MASK) != F16_EXP_MASK;
        }
        false
    }

    fn flm_finite_f32(&self, v: V, st: &[FiniteState]) -> bool {
        match v {
            V::Inst(i) => !st.get(i as usize).is_none_or(|s| s.nf_f32),
            V::Const(_) => self.flm_const_finite_f32(v),
            _ => false,
        }
    }

    fn flm_finite_f16(&self, v: V, st: &[FiniteState]) -> bool {
        match v {
            V::Inst(i) => !st.get(i as usize).is_none_or(|s| s.nf_f16),
            V::Const(_) => self.flm_const_finite_f16(v),
            _ => false,
        }
    }

    /// Returns a power-of-two exponent `e` (`< 126.0`, so `2^e <= 2^125 < f32::MAX`) such that
    /// `|v| <= 2^e` with zero IEEE-754 overflow possible.
    /// When `st` is `None`, bounds hold unconditionally for arbitrary inputs (including `NaN`/`±Inf`).
    /// When `st` is `Some(st)`, bounds additionally leverage already-proven finite operands
    /// (e.g. `legacyF16ToF32` `<= 2^16`, `FpExt(half)` `<= 2^16`, `cos/sin/frc(finite)` `<= 2^0`,
    /// `sqrt/log/rsqrt` of finite domain-safe inputs), remaining strictly monotone in `st`.
    fn flm_bounded_in(
        &self,
        v: V,
        depth: u32,
        joins: bool,
        st: Option<&[FiniteState]>,
    ) -> Option<f32> {
        if let Some(k) = self.flm_float_k(v) {
            return k.is_finite().then(|| exact_pow2_ceil(k));
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |x: V| self.flm_bounded_in(x, depth, joins, st);
        if joins && !self.flm_is_float_ty(self.type_of(v)) {
            return match &self.insts[i as usize].op {
                Op::Phi(inc) if !inc.is_empty() => {
                    let mut most = f32::MIN;
                    for &(x, _) in inc {
                        most = most.max(of(x)?);
                    }
                    Some(most)
                }
                Op::Cast(Cast::Bitcast, x) if self.flm_is_float_ty(self.type_of(*x)) => of(*x),
                Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
                _ => None,
            };
        }
        if joins {
            match &self.insts[i as usize].op {
                Op::Phi(inc) if !inc.is_empty() => {
                    let mut most = f32::MIN;
                    for &(x, _) in inc {
                        most = most.max(of(x)?);
                    }
                    return Some(most);
                }
                Op::Cast(Cast::Bitcast, x) => {
                    if let Some(b) = of(*x) {
                        return Some(b);
                    }
                }
                _ => {}
            }
        }
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, src) => {
                self.int_bits(self.type_of(*src)).map(|b| b as f32)
            }
            Op::Cast(Cast::FpExt, x)
                if self.flm_is_half_ty(self.type_of(*x))
                    && st.is_some_and(|s| self.flm_finite_f16(*x, s)) =>
            {
                Some(16.0)
            }
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) if self.flm_is_float_ty(self.type_of(v)) => {
                held(of(*a)? + of(*b)?)
            }
            Op::Bin(Bin::Add | Bin::Sub, a, b) if self.flm_is_float_ty(self.type_of(v)) => {
                held(of(*a)?.max(of(*b)?) + 1.0)
            }
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if self.flm_is_float_ty(self.type_of(v)) => {
                let ea = of(*a)?;
                let eb = if let Some(k) = self.flm_float_k(*b) {
                    if k.is_finite() && k.abs() >= f32::MIN_POSITIVE {
                        exact_pow2_floor(k)
                    } else {
                        return None;
                    }
                } else if let Some(s) = st
                    && let Some(fl) = self.flm_floor(*b, s)
                    && fl >= f32::MIN_POSITIVE
                {
                    exact_pow2_floor(fl)
                } else {
                    return None;
                };
                held(ea - eb)
            }
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (117 | 118 | 122 | 123, [x, ..]) => of(*x),
                    (22 | 12 | 13, [x]) => {
                        if of(*x).is_some() || st.is_some_and(|s| self.flm_finite_f32(*x, s)) {
                            Some(0.0)
                        } else {
                            None
                        }
                    }
                    (24, [x]) => {
                        let s = st?;
                        if !self.flm_finite_f32(*x, s)
                            || !self.flm_floor(*x, s).is_some_and(|f| f >= 0.0)
                        {
                            return None;
                        }
                        Some(of(*x).map_or(64.0, |e| (e * 0.5).ceil().max(0.0)))
                    }
                    (23, [x]) => {
                        let s = st?;
                        (self.flm_finite_f32(*x, s)
                            && self
                                .flm_floor(*x, s)
                                .is_some_and(|f| f >= f32::MIN_POSITIVE))
                        .then_some(7.0)
                    }
                    (25, [x]) => {
                        let s = st?;
                        (self.flm_finite_f32(*x, s)
                            && self
                                .flm_floor(*x, s)
                                .is_some_and(|f| f >= f32::MIN_POSITIVE))
                        .then_some(63.0)
                    }
                    (131, [x]) => st.is_some_and(|s| self.flm_finite_f16(*x, s)).then_some(16.0),
                    // Rounding to integer: for |x| <= 2^e, |round(x)| <= 2^max(e, 0) (never e+1 for e<0!).
                    (26..=29, [x]) => held(of(*x)?.max(0.0)),
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.flm_float_k(*b).is_some() {
                                (*a, *b)
                            } else {
                                (*b, *a)
                            };
                            let kb = self.flm_float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, iargs) = &self.insts[j as usize].op else {
                                return None;
                            };
                            let (_, icode) = self.int_k(*iargs.first()?)?;
                            if icode != other {
                                return None;
                            }
                            let low = iargs[1..].iter().find(|x| self.flm_float_k(**x).is_some())?;
                            Some(kb.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn flm_strip(&self, mut v: V) -> V {
        while let V::Inst(i) = v {
            match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => v = x,
                _ => break,
            }
        }
        v
    }

    fn flm_is_loaded_data(&self, v: V) -> bool {
        let V::Inst(i) = self.flm_strip(v) else {
            return false;
        };
        match &self.insts[i as usize].op {
            Op::Extract(src, _) => match *src {
                V::Inst(j) => matches!(
                    &self.insts[j as usize].op,
                    Op::Call(_, args)
                        if args
                            .first()
                            .and_then(|a| self.int_k(*a))
                            .is_some_and(|(_, code)| reads_data(code))
                ),
                _ => false,
            },
            Op::Call(_, args) => args
                .first()
                .and_then(|a| self.int_k(*a))
                .is_some_and(|(_, code)| matches!(code, 4 | 137)),
            _ => false,
        }
    }

    fn flm_floor(&self, v: V, st: &[FiniteState]) -> Option<f32> {
        self.flm_floor_in(v, st, 12)
    }

    fn flm_floor_in(&self, v: V, st: &[FiniteState], depth: u32) -> Option<f32> {
        // Under DXIL SM 6.6 FTZ, subnormal constants and subnormal intermediate sums flush to 0.0.
        let ftz = |x: f32| if x.abs() < f32::MIN_POSITIVE { 0.0 } else { x };
        if let Some(k) = self.flm_float_k(v) {
            return k.is_finite().then(|| ftz(k));
        }
        let depth = depth.checked_sub(1)?;
        let V::Inst(i) = v else { return None };
        let fin = |x: V| self.flm_finite_f32(x, st);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, x) => self.flm_floor_in(*x, st, depth),
            Op::Bin(Bin::Mul, a, b)
                if self.flm_is_float_ty(self.insts[i as usize].ty)
                    && self.flm_strip(*a) == self.flm_strip(*b) =>
            {
                fin(*a).then_some(0.0)
            }
            Op::Bin(Bin::Add, a, b) if self.flm_is_float_ty(self.insts[i as usize].ty) => {
                let fa = ftz(self.flm_floor_in(*a, st, depth)?);
                let fb = ftz(self.flm_floor_in(*b, st, depth)?);
                let sum = ftz(fa + fb);
                sum.is_finite().then_some(sum)
            }
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    (35, [a, b]) => {
                        let (k, x) = match (self.flm_float_k(*a), self.flm_float_k(*b)) {
                            (Some(k), _) => (k, *b),
                            (_, Some(k)) => (k, *a),
                            _ => return None,
                        };
                        (k.is_finite() && fin(x)).then(|| ftz(k))
                    }
                    (6 | 7, [x]) => fin(*x).then_some(0.0),
                    (46, [a, b, c]) if self.flm_strip(*a) == self.flm_strip(*b) => {
                        let fc = ftz(self.flm_floor_in(*c, st, depth)?);
                        (fin(*a) && fc >= 0.0).then_some(fc)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn flm_eval_nonfinite(&self, i: usize, st: &[FiniteState]) -> FiniteState {
        let inst = &self.insts[i];
        let is_float = self.flm_is_float_ty(inst.ty);
        let bad32 = |x: V| !self.flm_finite_f32(x, st);
        let bad16 = |x: V| !self.flm_finite_f16(x, st);

        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => FiniteState {
                nf_f32: bad32(*x),
                nf_f16: bad16(*x),
            },
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => FiniteState {
                nf_f32: false,
                nf_f16: true,
            },
            Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => FiniteState::BOTH_BAD,
            Op::Cast(Cast::SExt, x) => {
                // Sign extension of a negative i16 sets bits 31..16 to 0xFFFF (all-1s f32 exp).
                let src_bits = self.int_bits(self.type_of(*x)).unwrap_or(0);
                FiniteState {
                    nf_f32: true,
                    nf_f16: if src_bits >= 16 { bad16(*x) } else { true },
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let src_bits = self.int_bits(self.type_of(*x)).unwrap_or(0);
                FiniteState {
                    nf_f32: src_bits > 16,
                    nf_f16: if src_bits <= 10 {
                        false
                    } else if src_bits >= 16 {
                        bad16(*x)
                    } else {
                        true
                    },
                }
            }
            Op::Cast(Cast::Trunc, x) => {
                let dst_bits = self.int_bits(inst.ty).unwrap_or(0);
                FiniteState {
                    nf_f32: true,
                    nf_f16: if dst_bits >= 16 { bad16(*x) } else { true },
                }
            }
            Op::Cast(Cast::FpTrunc, x) => {
                if self.flm_is_half_ty(inst.ty) {
                    FiniteState {
                        nf_f32: true,
                        nf_f16: !self
                            .flm_bounded_in(*x, 12, true, Some(st))
                            .is_some_and(|e| e <= 15.0),
                    }
                } else {
                    FiniteState::BOTH_BAD
                }
            }
            Op::Cast(Cast::FpExt, x) => {
                if self.flm_is_half_ty(self.type_of(*x)) {
                    FiniteState {
                        nf_f32: bad16(*x),
                        nf_f16: true,
                    }
                } else {
                    FiniteState::BOTH_BAD
                }
            }
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if is_float => {
                // Division cannot overflow when |divisor| >= 1.0, or when numerator/divisor
                // exponent difference is proven strictly below f32::MAX (< 2^126).
                let div_ge_one = self
                    .flm_float_k(*b)
                    .is_some_and(|k| k.is_finite() && k.abs() >= 1.0)
                    || self.flm_floor(*b, st).is_some_and(|f| f >= 1.0);
                let div_nonzero = div_ge_one
                    || self
                        .flm_float_k(*b)
                        .is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE)
                    || self.flm_floor(*b, st).is_some_and(|f| f >= f32::MIN_POSITIVE);
                let no_overflow = div_ge_one
                    || (div_nonzero
                        && self
                            .flm_bounded_in(V::Inst(i as u32), 12, true, Some(st))
                            .is_some());
                FiniteState {
                    nf_f32: bad32(*a) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Bin(Bin::Add | Bin::Sub, a, b) if is_float => {
                let no_overflow = self
                    .flm_bounded_in(V::Inst(i as u32), 12, true, Some(st))
                    .is_some();
                FiniteState {
                    nf_f32: bad32(*a) || bad32(*b) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Bin(Bin::Mul, a, b) if is_float => {
                // Product cannot overflow when both operands are bounded with sum of exponents
                // < 126, OR when either operand is proven |x| <= 1.0 (2^0) and both are finite.
                let no_overflow = self
                    .flm_bounded_in(V::Inst(i as u32), 12, true, Some(st))
                    .is_some()
                    || self
                        .flm_bounded_in(*a, 12, true, Some(st))
                        .is_some_and(|e| e <= 0.0)
                    || self
                        .flm_bounded_in(*b, 12, true, Some(st))
                        .is_some_and(|e| e <= 0.0);
                FiniteState {
                    nf_f32: bad32(*a) || bad32(*b) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Bin(_, _, _) if is_float => FiniteState::BOTH_BAD,
            // deccb2f integer bit-mask guard (hardened separately for f32 [30:23] and f16 [14:10]).
            Op::Bin(Bin::And, a, b) => {
                let ka = self.int_k(*a);
                let kb = self.int_k(*b);
                let nf_f32 = match (ka, kb) {
                    (_, Some((bits, k))) if bits == 32 && (k & F32_EXP_MASK) != F32_EXP_MASK => {
                        false
                    }
                    (Some((bits, k)), _) if bits == 32 && (k & F32_EXP_MASK) != F32_EXP_MASK => {
                        false
                    }
                    (_, Some(_)) => bad32(*a),
                    (Some(_), _) => bad32(*b),
                    _ => bad32(*a) && bad32(*b),
                };
                let nf_f16 = match (ka, kb) {
                    (_, Some((_, k))) if (k & F16_EXP_MASK) != F16_EXP_MASK => false,
                    (Some((_, k)), _) if (k & F16_EXP_MASK) != F16_EXP_MASK => false,
                    (_, Some(_)) => bad16(*a),
                    (Some(_), _) => bad16(*b),
                    _ => bad16(*a) && bad16(*b),
                };
                FiniteState { nf_f32, nf_f16 }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let ka = self.int_k(*a);
                let kb = self.int_k(*b);
                let nf_f32 = match (ka, kb) {
                    (_, Some((_, k))) if (k & F32_EXP_MASK) == 0 => bad32(*a),
                    (Some((_, k)), _) if (k & F32_EXP_MASK) == 0 => bad32(*b),
                    _ => true,
                };
                let nf_f16 = match (ka, kb) {
                    (_, Some((_, k))) if (k & F16_EXP_MASK) == 0 => bad16(*a),
                    (Some((_, k)), _) if (k & F16_EXP_MASK) == 0 => bad16(*b),
                    _ => true,
                };
                FiniteState { nf_f32, nf_f16 }
            }
            Op::Bin(Bin::LShr, a, b) => {
                // High f16 unpacked from a finite packed memory word (`loaded_i32 >> 16`).
                let high_f16_load =
                    self.int_k(*b).is_some_and(|(_, k)| k == 16) && self.flm_is_loaded_data(*a);
                FiniteState {
                    nf_f32: true,
                    nf_f16: !high_f16_load,
                }
            }
            Op::Bin(_, _, _) => FiniteState::BOTH_BAD,
            Op::Select(_, a, b) => FiniteState {
                nf_f32: bad32(*a) || bad32(*b),
                nf_f16: bad16(*a) || bad16(*b),
            },
            Op::Phi(inc) => FiniteState {
                nf_f32: inc.is_empty() || inc.iter().any(|&(x, _)| bad32(x)),
                nf_f16: inc.is_empty() || inc.iter().any(|&(x, _)| bad16(x)),
            },
            Op::Extract(src, _) => {
                let is_read = match *src {
                    V::Inst(j) => matches!(
                        &self.insts[j as usize].op,
                        Op::Call(_, args)
                            if args
                                .first()
                                .and_then(|a| self.int_k(*a))
                                .is_some_and(|(_, code)| reads_data(code))
                    ),
                    _ => false,
                };
                if is_read {
                    FiniteState::BOTH_FINITE
                } else {
                    FiniteState::BOTH_BAD
                }
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else {
                    return FiniteState::BOTH_BAD;
                };
                match (code, &args[1..]) {
                    // Inputs and system values.
                    (4 | 137 | 89 | 90 | 91, _) => FiniteState::BOTH_FINITE,
                    // Wave/quad lane reads preserve finiteness of the read value.
                    (117 | 118 | 122 | 123, [x, ..]) => FiniteState {
                        nf_f32: bad32(*x),
                        nf_f16: bad16(*x),
                    },
                    // Saturate always yields a finite float in [0, 1].
                    (7, [_]) => FiniteState {
                        nf_f32: false,
                        nf_f16: true,
                    },
                    // Clamp between two finite constants is unconditionally finite.
                    (35 | 36, [_, _])
                        if self
                            .flm_bounded_in(V::Inst(i as u32), 2, false, None)
                            .is_some() =>
                    {
                        FiniteState {
                            nf_f32: false,
                            nf_f16: true,
                        }
                    }
                    // Abs, frac, roundings, cos, sin preserve finiteness (bounded or magnitude-preserving).
                    (6 | 22 | 26..=29 | 12 | 13, [x]) => FiniteState {
                        nf_f32: bad32(*x),
                        nf_f16: true,
                    },
                    (35 | 36, [a, b]) => FiniteState {
                        nf_f32: bad32(*a) || bad32(*b),
                        nf_f16: true,
                    },
                    // FMad can overflow on unbounded finite inputs -> require overflow-free bound.
                    (46, [a, b, c]) => FiniteState {
                        nf_f32: bad32(*a)
                            || bad32(*b)
                            || bad32(*c)
                            || self
                                .flm_bounded_in(V::Inst(i as u32), 12, true, Some(st))
                                .is_none(),
                        nf_f16: true,
                    },
                    // sqrt(x) finite iff x finite and x >= 0; log(x)/rsqrt(x) finite iff x finite and x >= MIN_POSITIVE.
                    (24, [x]) => FiniteState {
                        nf_f32: bad32(*x) || !self.flm_floor(*x, st).is_some_and(|f| f >= 0.0),
                        nf_f16: true,
                    },
                    (23 | 25, [x]) => FiniteState {
                        nf_f32: bad32(*x)
                            || !self
                                .flm_floor(*x, st)
                                .is_some_and(|f| f >= f32::MIN_POSITIVE),
                        nf_f16: true,
                    },
                    // Hardened f32 -> f16: finite f16 ONLY if |x| <= 2^15 = 32768 (< 65504 max f16).
                    (130, [x]) => FiniteState {
                        nf_f32: true,
                        nf_f16: !self
                            .flm_bounded_in(*x, 12, true, Some(st))
                            .is_some_and(|exp| exp <= 15.0),
                    },
                    // Hardened f16 -> f32: finite f32 ONLY if low 16 bits have (bits & 0x7C00) != 0x7C00.
                    (131, [x]) => FiniteState {
                        nf_f32: bad16(*x),
                        nf_f16: true,
                    },
                    _ => FiniteState::BOTH_BAD,
                }
            }
            _ => FiniteState::BOTH_BAD,
        }
    }

    fn exp_hi_of_val(&self, v: V, exp_hi: &[i16]) -> i16 {
        if let Some(k) = self.flm_float_k(v) {
            return exact_pow2_ceil_i16(k);
        }
        match v {
            V::Inst(i) => exp_hi[i as usize],
            _ => EXP_UNBOUNDED,
        }
    }

    fn eval_exp_hi_inst(&self, i: usize, exp_hi: &[i16], st: &[FiniteState]) -> i16 {
        let is_float = self.flm_is_float_ty(self.insts[i].ty);
        let get = |v: V| self.exp_hi_of_val(v, exp_hi);
        let join = |a: i16, b: i16| -> i16 {
            if a == EXP_UNBOUNDED || b == EXP_UNBOUNDED {
                EXP_UNBOUNDED
            } else {
                a.max(b)
            }
        };
        let clamp_e = |e: i32| -> i16 {
            if e > i32::from(EXP_MAX_FINITE) {
                EXP_UNBOUNDED
            } else if e < i32::from(EXP_MIN) {
                EXP_MIN
            } else {
                e as i16
            }
        };
        match &self.insts[i].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, src) => {
                self.int_bits(self.type_of(*src))
                    .map_or(EXP_UNBOUNDED, |b| (b as i16).min(EXP_MAX_FINITE))
            }
            Op::Cast(Cast::FpExt, x)
                if self.flm_is_half_ty(self.type_of(*x)) && self.flm_finite_f16(*x, st) =>
            {
                16
            }
            Op::Cast(Cast::Bitcast, x) => {
                if self.flm_is_float_ty(self.type_of(*x)) || is_float {
                    get(*x)
                } else {
                    EXP_UNBOUNDED
                }
            }
            Op::Select(_, a, b) => join(get(*a), get(*b)),
            Op::Phi(inc) => {
                if inc.is_empty() {
                    return EXP_UNBOUNDED;
                }
                let mut best = EXP_BOT;
                for &(x, _) in inc {
                    let ex = get(x);
                    if ex == EXP_BOT {
                        continue;
                    }
                    if ex == EXP_UNBOUNDED {
                        return EXP_UNBOUNDED;
                    }
                    best = best.max(ex);
                }
                best
            }
            Op::Bin(Bin::Add | Bin::Sub, a, b) if is_float => {
                let (ea, eb) = (get(*a), get(*b));
                if ea == EXP_BOT || eb == EXP_BOT {
                    return EXP_BOT;
                }
                if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED {
                    return EXP_UNBOUNDED;
                }
                clamp_e(i32::from(ea.max(eb)) + 1)
            }
            Op::Bin(Bin::Mul, a, b) if is_float => {
                let (ea, eb) = (get(*a), get(*b));
                if ea == EXP_BOT || eb == EXP_BOT {
                    return EXP_BOT;
                }
                if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED {
                    return EXP_UNBOUNDED;
                }
                clamp_e(i32::from(ea) + i32::from(eb))
            }
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if is_float => {
                let ea = get(*a);
                if ea == EXP_BOT {
                    return EXP_BOT;
                }
                if ea == EXP_UNBOUNDED {
                    return EXP_UNBOUNDED;
                }
                let eb = if let Some(k) = self.flm_float_k(*b) {
                    if k.is_finite() && k.abs() >= f32::MIN_POSITIVE {
                        exact_pow2_floor(k) as i32
                    } else {
                        return EXP_UNBOUNDED;
                    }
                } else if let Some(fl) = self.flm_floor(*b, st)
                    && fl >= f32::MIN_POSITIVE
                {
                    exact_pow2_floor(fl) as i32
                } else {
                    return EXP_UNBOUNDED;
                };
                clamp_e(i32::from(ea) - eb)
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else {
                    return EXP_UNBOUNDED;
                };
                match (code, &args[1..]) {
                    (7, [_]) => 0, // Saturate -> [0, 1] => <= 2^0
                    (6, [x]) => get(*x), // FAbs
                    (117 | 118 | 122 | 123, [x, ..]) => get(*x), // Wave/Quad lane read
                    (12 | 13 | 22, [x]) => {
                        // Cos, Sin, Frac -> [-1, 1] when finite
                        let ex = get(*x);
                        if ex == EXP_BOT {
                            EXP_BOT
                        } else if ex < EXP_UNBOUNDED || self.flm_finite_f32(*x, st) {
                            0
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    (24, [x]) => {
                        if !self.flm_finite_f32(*x, st)
                            || !self.flm_floor(*x, st).is_some_and(|f| f >= 0.0)
                        {
                            EXP_UNBOUNDED
                        } else {
                            let ex = get(*x);
                            if ex == EXP_BOT {
                                EXP_BOT
                            } else if ex < EXP_UNBOUNDED {
                                ((i32::from(ex) + 1) >> 1).max(0) as i16
                            } else {
                                64
                            }
                        }
                    }
                    (23, [x]) => {
                        if self.flm_finite_f32(*x, st)
                            && self.flm_floor(*x, st).is_some_and(|f| f >= f32::MIN_POSITIVE)
                        {
                            7
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    (25, [x]) => {
                        if self.flm_finite_f32(*x, st)
                            && self.flm_floor(*x, st).is_some_and(|f| f >= f32::MIN_POSITIVE)
                        {
                            63
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    (131, [x]) => {
                        if self.flm_finite_f16(*x, st) {
                            16
                        } else {
                            EXP_UNBOUNDED
                        }
                    }
                    (26..=29, [x]) => {
                        let ex = get(*x);
                        if ex == EXP_BOT {
                            EXP_BOT
                        } else if ex == EXP_UNBOUNDED {
                            EXP_UNBOUNDED
                        } else {
                            ex.max(0)
                        }
                    }
                    (35 | 36, [a, b]) => {
                        let (ea, eb) = (get(*a), get(*b));
                        if ea < EXP_UNBOUNDED && eb < EXP_UNBOUNDED {
                            join(ea, eb)
                        } else {
                            // Clamp pair FMin(FMax(x, lo), hi) or FMax(FMin(x, hi), lo)
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.flm_float_k(*b).is_some() {
                                (*a, *b)
                            } else {
                                (*b, *a)
                            };
                            let Some(kf) = self.flm_float_k(k) else {
                                return EXP_UNBOUNDED;
                            };
                            let kb = exact_pow2_ceil_i16(kf);
                            if kb == EXP_UNBOUNDED {
                                return EXP_UNBOUNDED;
                            }
                            let V::Inst(j) = inner else {
                                return EXP_UNBOUNDED;
                            };
                            let Op::Call(_, iargs) = &self.insts[j as usize].op else {
                                return EXP_UNBOUNDED;
                            };
                            let Some((_, icode)) = iargs.first().and_then(|x| self.int_k(*x)) else {
                                return EXP_UNBOUNDED;
                            };
                            if icode != other {
                                return EXP_UNBOUNDED;
                            }
                            let Some(low) = iargs[1..].iter().find(|x| self.flm_float_k(**x).is_some()) else {
                                return EXP_UNBOUNDED;
                            };
                            let Some(lf) = self.flm_float_k(*low) else {
                                return EXP_UNBOUNDED;
                            };
                            let lb = exact_pow2_ceil_i16(lf);
                            join(kb, lb)
                        }
                    }
                    (46, [a, b, c]) => {
                        let (ea, eb, ec) = (get(*a), get(*b), get(*c));
                        if ea == EXP_BOT || eb == EXP_BOT || ec == EXP_BOT {
                            EXP_BOT
                        } else if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED || ec == EXP_UNBOUNDED {
                            EXP_UNBOUNDED
                        } else {
                            let prod = i32::from(ea) + i32::from(eb);
                            clamp_e(prod.max(i32::from(ec)) + 1)
                        }
                    }
                    (54 | 55 | 56, dot_args) if dot_args.len() % 2 == 0 && !dot_args.is_empty() => {
                        let half = dot_args.len() / 2;
                        let mut max_prod = i32::from(EXP_MIN);
                        for k in 0..half {
                            let (ea, eb) = (get(dot_args[k]), get(dot_args[k + half]));
                            if ea == EXP_BOT || eb == EXP_BOT {
                                return EXP_BOT;
                            }
                            if ea == EXP_UNBOUNDED || eb == EXP_UNBOUNDED {
                                return EXP_UNBOUNDED;
                            }
                            max_prod = max_prod.max(i32::from(ea) + i32::from(eb));
                        }
                        clamp_e(max_prod + 2)
                    }
                    _ => EXP_UNBOUNDED,
                }
            }
            _ => EXP_UNBOUNDED,
        }
    }

    /// Monotone power-of-two exponent upper-bound fixpoint (`-127..=127`, `128 = Unbounded`)
    /// with loop-PHI widening after 2 increases. Guarantees termination and mathematically
    /// eliminates unbounded loop / `1e15 * 1e15 * 1e15 * 0.0` overflow counterexamples.
    fn compute_exp_hi(&self, st: &[FiniteState]) -> Vec<i16> {
        let n = self.insts.len();
        let mut exp_hi = vec![EXP_BOT; n];
        let mut phi_bumps = vec![0u8; n];
        let order = self.dominator_tree().order;
        let num_phis: usize = order.iter().map(|&b| self.blocks[b].phis.len()).sum();
        // P1 fix: each PHI increases at most 3 times (BOT -> finite -> finite -> UNBOUNDED),
        // so `num_phis * 4 + 32` sweeps guarantees convergence on arbitrary PHI chains.
        let max_iters = (num_phis.saturating_mul(4).saturating_add(32)).max(64);
        let mut converged = false;
        for _iter in 0..max_iters {
            let mut changed = false;
            for &b in &order {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let idx = i as usize;
                    let cur = exp_hi[idx];
                    if cur == EXP_UNBOUNDED {
                        continue;
                    }
                    let mut next = self.eval_exp_hi_inst(idx, &exp_hi, st);
                    if next > cur {
                        if matches!(self.insts[idx].op, Op::Phi(_)) && cur != EXP_BOT {
                            phi_bumps[idx] = phi_bumps[idx].saturating_add(1);
                            if phi_bumps[idx] > 2 {
                                next = EXP_UNBOUNDED;
                            }
                        }
                        exp_hi[idx] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            exp_hi.fill(EXP_UNBOUNDED);
        }
        // Any unreachable or ungrounded self-PHI left at BOT becomes Unbounded.
        for e in &mut exp_hi {
            if *e == EXP_BOT {
                *e = EXP_UNBOUNDED;
            }
        }
        exp_hi
    }

    fn flm_eval_nonfinite_with_exp(&self, i: usize, st: &[FiniteState], exp_hi: &[i16]) -> FiniteState {
        let is_float = self.flm_is_float_ty(self.insts[i].ty);
        let bad32 = |v: V| !self.flm_finite_f32(v, st);
        let get_e = |v: V| self.exp_hi_of_val(v, exp_hi);
        match &self.insts[i].op {
            Op::Cast(Cast::FpTrunc, x) if self.flm_is_half_ty(self.insts[i].ty) => {
                FiniteState {
                    nf_f32: true,
                    nf_f16: get_e(*x) > 15,
                }
            }
            Op::Bin(Bin::Add | Bin::Sub, a, b) if is_float => {
                let no_overflow = exp_hi[i] <= EXP_MAX_FINITE;
                FiniteState {
                    nf_f32: bad32(*a) || bad32(*b) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Bin(Bin::Mul, a, b) if is_float => {
                let ea = get_e(*a);
                let eb = get_e(*b);
                let no_overflow = exp_hi[i] <= EXP_MAX_FINITE || ea <= 0 || eb <= 0;
                FiniteState {
                    nf_f32: bad32(*a) || bad32(*b) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if is_float => {
                let div_ge_one = self
                    .flm_float_k(*b)
                    .is_some_and(|k| k.is_finite() && k.abs() >= 1.0)
                    || self.flm_floor(*b, st).is_some_and(|f| f >= 1.0);
                let div_nonzero = div_ge_one
                    || self
                        .flm_float_k(*b)
                        .is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE)
                    || self.flm_floor(*b, st).is_some_and(|f| f >= f32::MIN_POSITIVE);
                let no_overflow = div_ge_one || (div_nonzero && exp_hi[i] <= EXP_MAX_FINITE);
                FiniteState {
                    nf_f32: bad32(*a) || !no_overflow,
                    nf_f16: true,
                }
            }
            Op::Call(_, args) => {
                if let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) {
                    match (code, &args[1..]) {
                        (46, [a, b, c]) => {
                            return FiniteState {
                                nf_f32: bad32(*a) || bad32(*b) || bad32(*c) || exp_hi[i] > EXP_MAX_FINITE,
                                nf_f16: true,
                            };
                        }
                        (130, [x]) => {
                            return FiniteState {
                                nf_f32: true,
                                nf_f16: get_e(*x) > 15,
                            };
                        }
                        _ => {}
                    }
                }
                self.flm_eval_nonfinite(i, st)
            }
            _ => self.flm_eval_nonfinite(i, st),
        }
    }

    fn compute_nonfinite_and_exp_hi(&self) -> (Vec<FiniteState>, Vec<i16>) {
        let n = self.insts.len();
        let mut st = vec![FiniteState::BOTH_FINITE; n];
        let mut exp_hi = self.compute_exp_hi(&st);
        for _round in 0..8 {
            let mut st_changed = false;
            loop {
                let mut inner = false;
                for i in 0..n {
                    let next = self.flm_eval_nonfinite_with_exp(i, &st, &exp_hi);
                    if (!st[i].nf_f32 && next.nf_f32) || (!st[i].nf_f16 && next.nf_f16) {
                        st[i].nf_f32 |= next.nf_f32;
                        st[i].nf_f16 |= next.nf_f16;
                        inner = true;
                        st_changed = true;
                    }
                }
                if !inner {
                    break;
                }
            }
            let next_exp = self.compute_exp_hi(&st);
            let mut exp_grew = false;
            for i in 0..n {
                if next_exp[i] > exp_hi[i] {
                    exp_hi[i] = next_exp[i];
                    exp_grew = true;
                }
            }
            if !exp_grew && !st_changed {
                break;
            }
        }
        (st, exp_hi)
    }

    fn compute_nonfinite(&self) -> Vec<FiniteState> {
        let mut st = vec![FiniteState::BOTH_FINITE; self.insts.len()];
        loop {
            let mut changed = false;
            for i in 0..self.insts.len() {
                let next = self.flm_eval_nonfinite(i, &st);
                if (!st[i].nf_f32 && next.nf_f32) || (!st[i].nf_f16 && next.nf_f16) {
                    st[i].nf_f32 |= next.nf_f32;
                    st[i].nf_f16 |= next.nf_f16;
                    changed = true;
                }
            }
            if !changed {
                return st;
            }
        }
    }

    /// Forward fixpoint for `(no_neg_zero, nonneg)` under DXIL SM 6.6 FTZ.
    /// `no_nz[i] == true` guarantees `ftz(val) != -0.0`.
    /// `nonneg[i] == true` guarantees `ftz(val) >= +0.0` (and not `-0.0` or `NaN`).
    fn compute_sign_facts(&self, st: &[FiniteState]) -> (Vec<bool>, Vec<bool>) {
        let n = self.insts.len();
        let mut no_nz = vec![false; n];
        let mut nonneg = vec![false; n];

        let const_facts = |v: V| -> Option<(bool, bool)> {
            let bits = self.flm_float_bits_k(v)?;
            let x = f32::from_bits(bits);
            if x.is_nan() {
                return Some((true, false));
            }
            let nz = bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE);
            let nn = nz && x >= 0.0;
            Some((nz, nn))
        };

        let get_no_nz = |v: V, no_nz: &[bool]| -> bool {
            match v {
                V::Inst(i) => no_nz[i as usize],
                V::Const(_) => const_facts(v).is_some_and(|(nz, _)| nz),
                _ => false,
            }
        };
        let get_nonneg = |v: V, nonneg: &[bool]| -> bool {
            match v {
                V::Inst(i) => nonneg[i as usize],
                V::Const(_) => const_facts(v).is_some_and(|(_, nn)| nn),
                _ => false,
            }
        };

        loop {
            let mut changed = false;
            for i in 0..n {
                let inst = &self.insts[i];
                let is_float = self.flm_is_float_ty(inst.ty);
                let (nz, nn) = match &inst.op {
                    Op::Cast(Cast::UiToFp, _) => (true, true),
                    Op::Cast(Cast::SiToFp, _) => (true, false),
                    Op::Cast(Cast::Bitcast, x) => (get_no_nz(*x, &no_nz), get_nonneg(*x, &nonneg)),
                    Op::Bin(Bin::Add, a, b) if is_float => {
                        // Under FTZ, adding opposite-sign tiny normals can cancel to a negative
                        // subnormal and flush to -0.0; require both operands non-negative.
                        let nn = get_nonneg(*a, &nonneg) && get_nonneg(*b, &nonneg);
                        (nn, nn)
                    }
                    Op::Bin(Bin::Mul, a, b) if is_float => {
                        if self.flm_strip(*a) == self.flm_strip(*b)
                            && self.flm_finite_f32(*a, st)
                        {
                            (true, true)
                        } else {
                            let nn = get_nonneg(*a, &nonneg)
                                && get_nonneg(*b, &nonneg)
                                && self.flm_finite_f32(*a, st)
                                && self.flm_finite_f32(*b, st);
                            (nn, nn)
                        }
                    }
                    Op::Select(_, a, b) => (
                        get_no_nz(*a, &no_nz) && get_no_nz(*b, &no_nz),
                        get_nonneg(*a, &nonneg) && get_nonneg(*b, &nonneg),
                    ),
                    Op::Call(_, args) => {
                        let code = args.first().and_then(|a| self.int_k(*a)).map(|k| k.1);
                        match (code, &args[1..]) {
                            (Some(7), [_]) => (true, true),
                            (Some(6), [x]) => (true, self.flm_finite_f32(*x, st)),
                            (Some(21), [x]) => {
                                let f = self.flm_finite_f32(*x, st);
                                (f, f)
                            }
                            (Some(35), [a, b]) => {
                                // Portable IEEE-754 FMax: do not assume fmax(-0.0, +0.0) == +0.0.
                                let pos_norm = |v: V| {
                                    self.flm_float_k(v)
                                        .is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE)
                                        || self
                                            .flm_floor(v, st)
                                            .is_some_and(|f| f >= f32::MIN_POSITIVE)
                                };
                                let a_nn = get_nonneg(*a, &nonneg);
                                let b_nn = get_nonneg(*b, &nonneg);
                                let a_nz = get_no_nz(*a, &no_nz);
                                let b_nz = get_no_nz(*b, &no_nz);
                                let pos = pos_norm(*a) || pos_norm(*b);
                                let nz = pos || (a_nz && b_nz);
                                let nn = pos || (a_nn && b_nn) || (a_nn && b_nz) || (b_nn && a_nz);
                                (nz, nn)
                            }
                            _ => (false, false),
                        }
                    }
                    _ => (false, false),
                };
                if (nz && !no_nz[i]) || (nn && !nonneg[i]) {
                    no_nz[i] |= nz;
                    nonneg[i] |= nn;
                    changed = true;
                }
            }
            if !changed {
                return (no_nz, nonneg);
            }
        }
    }

    /// Backward fixpoint: `nz_insens[s] == true` guarantees that flipping `s` between
    /// `-0.0` and `+0.0` produces bit-identical final outputs for every reachable consumer.
    fn compute_neg_zero_insensitive(&self, no_nz: &[bool]) -> Vec<bool> {
        let n = self.insts.len();
        let reached = self.reached();
        let mut has_use = vec![false; n];
        let mut nz_insens = vec![true; n];

        let val_no_nz = |v: V| -> bool {
            match v {
                V::Inst(i) => no_nz[i as usize],
                V::Const(_) => self.flm_float_bits_k(v).is_some_and(|bits| {
                    let x = f32::from_bits(bits);
                    bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE)
                }),
                _ => false,
            }
        };
        let is_nonzero_normal_const = |v: V| -> bool {
            self.flm_float_k(v)
                .is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE)
        };

        // Mark all values that actually have at least one reachable use, and mark terminator uses sensitive.
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                    }
                });
            }
            for &j in &blk.body {
                for_each_operand(&self.insts[j as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = blk.term {
                has_use[s as usize] = true;
                nz_insens[s as usize] = false;
            }
        }
        for i in 0..n {
            if !has_use[i] {
                nz_insens[i] = false;
            }
        }

        loop {
            let mut changed = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    if !nz_insens[p as usize] {
                        for_each_operand(&self.insts[p as usize].op, |v| {
                            if let V::Inst(s) = v
                                && nz_insens[s as usize]
                            {
                                nz_insens[s as usize] = false;
                                changed = true;
                            }
                        });
                    }
                }
                for &j in &blk.body {
                    let op = &self.insts[j as usize].op;
                    let j_ty = self.insts[j as usize].ty;
                    let j_insens = nz_insens[j as usize];
                    let is_float = self.flm_is_float_ty(j_ty);

                    let use_insensitive = |target: u32| -> bool {
                        match op {
                            Op::Cmp(p, _, _) if *p <= pred::TRUE => true,
                            Op::Cast(Cast::FpToSi | Cast::FpToUi, _) => true,
                            Op::Bin(Bin::Add, x, y) if is_float => {
                                if j_insens {
                                    return true;
                                }
                                let other = if *x == V::Inst(target) && *y != V::Inst(target) {
                                    Some(*y)
                                } else if *y == V::Inst(target) && *x != V::Inst(target) {
                                    Some(*x)
                                } else {
                                    None
                                };
                                other.is_some_and(val_no_nz)
                            }
                            Op::Bin(Bin::Sub, x, y) if is_float => {
                                if j_insens {
                                    return true;
                                }
                                if *x == V::Inst(target) && *y != V::Inst(target) {
                                    is_nonzero_normal_const(*y)
                                } else if *y == V::Inst(target) && *x != V::Inst(target) {
                                    val_no_nz(*x)
                                } else {
                                    false
                                }
                            }
                            Op::Bin(Bin::Mul, _, _) if is_float => j_insens,
                            Op::Select(cond, a, b) => {
                                *cond != V::Inst(target)
                                    && (*a == V::Inst(target) || *b == V::Inst(target))
                                    && j_insens
                            }
                            Op::Call(f, args) => {
                                let name = self.funcs[*f as usize].name.as_str();
                                let code = args.first().and_then(|v| self.int_k(*v)).map(|k| k.1);
                                match (name, code) {
                                    // FAbs(6), Saturate(7), Cos(12), Exp(21): identical on -0.0 and +0.0.
                                    ("dx.op.unary.f32", Some(6 | 7 | 12 | 21))
                                        if args.len() == 2 =>
                                    {
                                        args[1] == V::Inst(target)
                                    }
                                    // Sin(13), Sqrt(24), Round_*(26..=29): map ±0.0 -> ±0.0 only.
                                    ("dx.op.unary.f32", Some(13 | 24 | 26..=29))
                                        if args.len() == 2 =>
                                    {
                                        args[1] == V::Inst(target) && j_insens
                                    }
                                    // FMax(35): portable -0.0 insensitivity requires result insensitive or other >= MIN_POSITIVE.
                                    ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                        if j_insens {
                                            return true;
                                        }
                                        let other = if args[1] == V::Inst(target)
                                            && args[2] != V::Inst(target)
                                        {
                                            Some(args[2])
                                        } else if args[2] == V::Inst(target)
                                            && args[1] != V::Inst(target)
                                        {
                                            Some(args[1])
                                        } else {
                                            None
                                        };
                                        other.is_some_and(|o| {
                                            self.flm_float_k(o).is_some_and(|k| {
                                                k.is_finite() && k >= f32::MIN_POSITIVE
                                            })
                                        })
                                    }
                                    // FMin(36): insensitive if result insensitive or other <= -MIN_POSITIVE.
                                    ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                        if j_insens {
                                            return true;
                                        }
                                        let other = if args[1] == V::Inst(target)
                                            && args[2] != V::Inst(target)
                                        {
                                            Some(args[2])
                                        } else if args[2] == V::Inst(target)
                                            && args[1] != V::Inst(target)
                                        {
                                            Some(args[1])
                                        } else {
                                            None
                                        };
                                        other.is_some_and(|o| {
                                            self.flm_float_k(o).is_some_and(|k| {
                                                k.is_finite() && k <= -f32::MIN_POSITIVE
                                            })
                                        })
                                    }
                                    // FMad(46): maps ±0.0 -> ±0.0 only; if result insensitive or addend is no_nz.
                                    ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                        if j_insens {
                                            return true;
                                        }
                                        (args[1] == V::Inst(target) || args[2] == V::Inst(target))
                                            && args[3] != V::Inst(target)
                                            && val_no_nz(args[3])
                                    }
                                    _ => false,
                                }
                            }
                            _ => false,
                        }
                    };

                    for_each_operand(op, |v| {
                        if let V::Inst(s) = v
                            && nz_insens[s as usize]
                            && !use_insensitive(s)
                        {
                            nz_insens[s as usize] = false;
                            changed = true;
                        }
                    });
                }
            }
            if !changed {
                return nz_insens;
            }
        }
    }

    /// Runs `W14-FINITE-LEGACY-MUL` over all marked `legacy_mul_sites`.
    /// Returns `true` if any legacy multiply guard was dropped or narrowed.
    pub(super) fn simplify_finite_legacy_mul(&mut self) -> bool {
        if self.blocks.is_empty() || self.legacy_mul_sites.is_empty() {
            return false;
        }

        let use_e3 = crate::emit::e3_fmad_contract_enabled();
        let (st, exp_hi_opt) = if use_e3 {
            let (s, e) = self.compute_nonfinite_and_exp_hi();
            (s, Some(e))
        } else {
            (self.compute_nonfinite(), None)
        };
        let (no_nz, nonneg) = self.compute_sign_facts(&st);
        let nz_insens = self.compute_neg_zero_insensitive(&no_nz);

        let is_zero_f32 = |m: &Self, v: V| -> bool {
            m.flm_float_k(v).is_some_and(|k| k == 0.0 && !k.is_nan())
        };
        let oeq_zero_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(p, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if p != pred::OEQ {
                return None;
            }
            if is_zero_f32(m, y) {
                Some(x)
            } else if is_zero_f32(m, x) {
                Some(y)
            } else {
                None
            }
        };
        let is_nonzero_normal = |m: &Self, v: V| -> bool {
            m.flm_float_k(v)
                .is_some_and(|k| k.is_finite() && k.abs() >= f32::MIN_POSITIVE)
        };
        let val_no_nz = |m: &Self, v: V| -> bool {
            match v {
                V::Inst(i) => no_nz[i as usize],
                V::Const(_) => m.flm_float_bits_k(v).is_some_and(|bits| {
                    let x = f32::from_bits(bits);
                    bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE)
                }),
                _ => false,
            }
        };
        let val_nonneg = |m: &Self, v: V| -> bool {
            match v {
                V::Inst(i) => nonneg[i as usize],
                V::Const(_) => m.flm_float_bits_k(v).is_some_and(|bits| {
                    let x = f32::from_bits(bits);
                    bits != 0x8000_0000 && x >= 0.0
                }),
                _ => false,
            }
        };

        let n = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        let sites: Vec<u32> = self.legacy_mul_sites.iter().copied().collect();
        for i in sites {
            if (i as usize) >= n {
                continue;
            }
            let Op::Select(cond, t_v, f_v) = self.insts[i as usize].op else {
                continue;
            };
            if self.flm_float_bits_k(t_v) != Some(0) {
                continue;
            }
            let V::Inst(mi) = f_v else { continue };
            let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                continue;
            };

            enum GuardKind {
                Both(V, V),
                SingleA,
                SingleB,
            }
            let guard = if let Some(x) = oeq_zero_of(self, cond) {
                if x == a {
                    Some(GuardKind::SingleA)
                } else if x == b_op {
                    Some(GuardKind::SingleB)
                } else {
                    None
                }
            } else if let V::Inst(oi) = cond
                && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                && let (Some(x1), Some(x2)) = (oeq_zero_of(self, c1), oeq_zero_of(self, c2))
            {
                if x1 == a && x2 == b_op {
                    Some(GuardKind::Both(c1, c2))
                } else if x1 == b_op && x2 == a {
                    Some(GuardKind::Both(c2, c1))
                } else {
                    None
                }
            } else {
                None
            };
            let Some(guard) = guard else { continue };

            let fa = exp_hi_opt
                .as_ref()
                .map_or_else(
                    || self.flm_bounded_in(a, 12, true, None).is_some(),
                    |eh| self.exp_hi_of_val(a, eh) <= EXP_MAX_FINITE,
                )
                || self.flm_finite_f32(a, &st);
            let fb = exp_hi_opt
                .as_ref()
                .map_or_else(
                    || self.flm_bounded_in(b_op, 12, true, None).is_some(),
                    |eh| self.exp_hi_of_val(b_op, eh) <= EXP_MAX_FINITE,
                )
                || self.flm_finite_f32(b_op, &st);

            let nz_ok = nz_insens[i as usize];
            // Safe to drop `a == 0` guard without introducing observable `-0.0`?
            let a_zero_nz_safe = nz_ok
                || is_nonzero_normal(self, a)
                || (val_no_nz(self, a) && val_nonneg(self, b_op));
            // Safe to drop `b == 0` guard without introducing observable `-0.0`?
            let b_zero_nz_safe = nz_ok
                || is_nonzero_normal(self, b_op)
                || (val_no_nz(self, b_op) && val_nonneg(self, a));

            match guard {
                GuardKind::Both(cmp_a, cmp_b) => {
                    let drop_a = fb && a_zero_nz_safe;
                    let drop_b = fa && b_zero_nz_safe;
                    if drop_a && drop_b {
                        repl[i as usize] = Some(f_v);
                        changed = true;
                        #[cfg(test)]
                        FLM_DROPPED.set(FLM_DROPPED.get() + 1);
                    } else if drop_b {
                        // `a` is finite and `b == 0` cannot produce observable `-0.0`: keep `a == 0`.
                        self.insts[i as usize].op = Op::Select(cmp_a, t_v, f_v);
                        changed = true;
                        #[cfg(test)]
                        FLM_NARROWED.set(FLM_NARROWED.get() + 1);
                    } else if drop_a {
                        // `b` is finite and `a == 0` cannot produce observable `-0.0`: keep `b == 0`.
                        self.insts[i as usize].op = Op::Select(cmp_b, t_v, f_v);
                        changed = true;
                        #[cfg(test)]
                        FLM_NARROWED.set(FLM_NARROWED.get() + 1);
                    }
                }
                GuardKind::SingleA => {
                    if fb && a_zero_nz_safe {
                        repl[i as usize] = Some(f_v);
                        changed = true;
                        #[cfg(test)]
                        FLM_DROPPED.set(FLM_DROPPED.get() + 1);
                    }
                }
                GuardKind::SingleB => {
                    if fa && b_zero_nz_safe {
                        repl[i as usize] = Some(f_v);
                        changed = true;
                        #[cfg(test)]
                        FLM_DROPPED.set(FLM_DROPPED.get() + 1);
                    }
                }
            }
        }

        if changed && repl.iter().any(Option::is_some) {
            self.legacy_mul_sites
                .retain(|&s| repl.get(s as usize).is_none_or(Option::is_none));
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &j in &self.blocks[b].body {
                    map_operands(&mut self.insts[j as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                self.blocks[b]
                    .body
                    .retain(|&j| repl[j as usize].is_none());
            }
        }
        changed
    }

    /// Epoch-3 Lever #2: Contracts tagged console `v_mad_legacy_f32` / `v_mac_legacy_f32`
    /// `Add(Mul(a, b), c)` sites into `dx.op.tertiary.f32(46)` (`FMad` -> Blackwell `FFMA`)
    /// when `a, b` are provably finite with overflow-free product (`exp_hi(a) + exp_hi(b) < 127`),
    /// `-0.0`-insensitive (`nz_insens`), single-use `Mul`, and not directly feeding an unclamped
    /// negative-domain `sqrt`/`rsq`/`log2` sink.
    pub(super) fn contract_legacy_mads(&mut self) -> bool {
        if !crate::emit::e3_fmad_contract_enabled()
            || self.blocks.is_empty()
            || self.legacy_mad_sites.is_empty()
        {
            return false;
        }
        let (st, exp_hi) = self.compute_nonfinite_and_exp_hi();
        let (no_nz, _) = self.compute_sign_facts(&st);
        let nz_insens = self.compute_neg_zero_insensitive(&no_nz);

        let n = self.insts.len();
        let reached = self.reached();
        let mut in_body = vec![false; n];
        let mut uses = vec![0u32; n];
        let mut feeds_neg_domain_unary = vec![false; n];
        let mut taint_work: Vec<u32> = Vec::new();

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            for &i in &blk.body {
                in_body[i as usize] = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
                // Guard against skin/cloth NaN black patches (`sqrt(1 - dot(n,n))` -> `sqrt(-eps)`):
                // seed backward taint from every `sqrt(24)`, `rsq(25)`, `log2(23)` call.
                if let Op::Call(_, args) = &self.insts[i as usize].op
                    && let Some((_, code)) = args.first().and_then(|a| self.int_k(*a))
                    && matches!(code, 23 | 24 | 25)
                    && let Some(&V::Inst(src)) = args.get(1)
                {
                    if !feeds_neg_domain_unary[src as usize] {
                        feeds_neg_domain_unary[src as usize] = true;
                        taint_work.push(src);
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] = uses[u as usize].saturating_add(1);
            }
        }
        // P1 fix: propagate `sqrt`/`rsq`/`log2` domain-sensitivity backwards through PHIs,
        // selects, and unclamped arithmetic (stopping at `saturate(7)`, `fabs(6)`, `fmax(35)`).
        while let Some(cur) = taint_work.pop() {
            let propagates = match &self.insts[cur as usize].op {
                Op::Phi(_) | Op::Select(_, _, _) => true,
                Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv, _, _) => true,
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let code = args.first().and_then(|a| self.int_k(*a)).map(|(_, c)| c);
                    // Stop at non-negative clamping ops: fabs(6), saturate(7), fmax(35).
                    !(matches!(code, Some(6 | 7 | 35))
                        && (name.starts_with("dx.op.unary.") || name.starts_with("dx.op.binary.")))
                        && (name.starts_with("dx.op.tertiary.")
                            || name.starts_with("dx.op.unary.")
                            || name.starts_with("dx.op.binary."))
                }
                _ => false,
            };
            if !propagates {
                continue;
            }
            let op = self.insts[cur as usize].op.clone();
            match op {
                Op::Select(_, a, b) => {
                    for v in [a, b] {
                        if let V::Inst(u) = v && !feeds_neg_domain_unary[u as usize] {
                            feeds_neg_domain_unary[u as usize] = true;
                            taint_work.push(u);
                        }
                    }
                }
                _ => {
                    for_each_operand(&op, |v| {
                        if let V::Inst(u) = v && !feeds_neg_domain_unary[u as usize] {
                            feeds_neg_domain_unary[u as usize] = true;
                            taint_work.push(u);
                        }
                    });
                }
            }
        }

        let mut plan: Vec<(u32, V, V, V)> = Vec::new();
        let mut planned = vec![false; n];
        for &(add_i, tagged_mul) in &self.legacy_mad_sites {
            let idx = add_i as usize;
            if idx >= n || planned[idx] || !in_body[idx] || feeds_neg_domain_unary[idx] {
                continue;
            }
            if !self.flm_is_float_ty(self.insts[idx].ty) {
                continue;
            }
            let Op::Bin(Bin::Add, lhs, rhs) = self.insts[idx].op else {
                continue;
            };
            // P1 fix: contract ONLY the exact tagged console `v_mad_legacy`/`v_mac_legacy` product.
            let (mi, acc) = if lhs == V::Inst(tagged_mul) {
                (tagged_mul, rhs)
            } else if rhs == V::Inst(tagged_mul) {
                (tagged_mul, lhs)
            } else {
                continue;
            };
            if mi == add_i || uses[mi as usize] != 1 {
                continue;
            }
            let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op else {
                continue;
            };
            if !nz_insens[idx] && !nz_insens[mi as usize] {
                continue;
            }
            let ea = self.exp_hi_of_val(a, &exp_hi);
            let eb = self.exp_hi_of_val(b, &exp_hi);
            let prod_no_overflow = ea < EXP_MAX_FINITE
                && eb < EXP_MAX_FINITE
                && (i32::from(ea) + i32::from(eb)) < i32::from(EXP_MAX_FINITE);
            let unit_scaled = (self.flm_finite_f32(a, &st) && eb <= 0)
                || (self.flm_finite_f32(b, &st) && ea <= 0);
            if !(prod_no_overflow || unit_scaled) {
                continue;
            }
            planned[idx] = true;
            plan.push((add_i, a, b, acc));
        }
        if plan.is_empty() {
            return false;
        }
        let f32t = self.float();
        let i32t = self.int(32);
        let fty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let V::Func(fmad_fn) =
            self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false)
        else {
            return false;
        };
        let op46 = self.i32(46);
        for (add_i, a, b, acc) in plan {
            self.insts[add_i as usize].op = Op::Call(fmad_fn, vec![op46, a, b, acc]);
        }
        true
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static FLM_DROPPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(crate) static FLM_NARROWED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;
    use crate::emit::with_w14_finite_legacy_mul;

    fn emit_legacy(s: &mut Shader, b: usize, a: V, bb: V) -> V {
        let m = s.m.bin(b, Bin::Mul, a, bb);
        let z = s.m.f32(0);
        let az = s.m.cmp(b, pred::OEQ, a, z);
        let bz = s.m.cmp(b, pred::OEQ, bb, z);
        let or = s.m.bin(b, Bin::Or, az, bz);
        let sel = s.m.select(b, or, z, m);
        if let V::Inst(i) = sel {
            s.m.legacy_mul_sites.insert(i);
        }
        sel
    }

    fn load_data_f32(s: &mut Shader, b: usize, row: u32) -> V {
        let i = load_data_i32(s, b, row);
        let f32t = s.t.f32;
        s.m.cast(b, Cast::Bitcast, i, f32t)
    }

    fn load_data_i32(s: &mut Shader, b: usize, row: u32) -> V {
        let h = s.root_cbv_handle(0);
        let r = s.m.i32(row);
        let ld = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[h, r],
        );
        s.m.extract(b, ld, 0)
    }

    #[test]
    fn finite_data_drops_guard_for_neg_zero_insensitive_consumer_and_keeps_for_bitcast() {
        // Case 1: two loaded floats -> legacy_mul -> saturate (-0.0 insensitive) -> dropped!
        let mut s = Shader::new(false);
        let b = s.entry;
        let a = load_data_f32(&mut s, b, 0);
        let bb = load_data_f32(&mut s, b, 1);
        let prod = emit_legacy(&mut s, b, a, bb);
        let f32t = s.t.f32;
        let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[prod]);
        let uav = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let undef = s.m.undef(f32t);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, undef, sat, undef, undef, undef, mask, align],
        );
        s.m.terminate(b, Term::Ret);
        FLM_DROPPED.set(0);
        with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
        assert_eq!(FLM_DROPPED.get(), 1, "finite data feeding saturate must drop guard");

        // Case 2: two loaded floats -> legacy_mul -> bitcast to i32 (-0.0 sensitive) -> KEPT!
        let mut s2 = Shader::new(false);
        let b2 = s2.entry;
        let a2 = load_data_f32(&mut s2, b2, 0);
        let bb2 = load_data_f32(&mut s2, b2, 1);
        let prod2 = emit_legacy(&mut s2, b2, a2, bb2);
        let i32t = s2.t.i32;
        let bits = s2.m.cast(b2, Cast::Bitcast, prod2, i32t);
        let uav2 = s2.root_uav_handle(0);
        let zero2 = s2.m.i32(0);
        let undef2 = s2.m.undef(i32t);
        let mask2 = s2.m.i8(1);
        let align2 = s2.m.i32(4);
        let void2 = s2.t.void;
        s2.op(
            b2,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void2,
            140,
            &[uav2, zero2, undef2, bits, undef2, undef2, undef2, mask2, align2],
        );
        s2.m.terminate(b2, Term::Ret);
        FLM_DROPPED.set(0);
        with_w14_finite_legacy_mul(true, || s2.m.optimise(ALL));
        assert_eq!(FLM_DROPPED.get(), 0, "bitcast consumer observes -0.0 and must keep guard");
    }

    #[test]
    fn deccb2f_exponent_mask_and_f16_hardening_reject_constructed_infinities() {
        // 1. x | 0x7F800000 builds +Inf -> NOT finite -> guard kept (narrowed to 1 side only for other finite operand).
        let mut s = Shader::new(false);
        let b = s.entry;
        let x_i = load_data_i32(&mut s, b, 0);
        let inf_mask = s.m.i32(0x7F80_0000);
        let bad_i = s.m.bin(b, Bin::Or, x_i, inf_mask);
        let f32t = s.t.f32;
        let bad_f = s.m.cast(b, Cast::Bitcast, bad_i, f32t);
        let fin_f = load_data_f32(&mut s, b, 1);
        let prod = emit_legacy(&mut s, b, bad_f, fin_f);
        let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[prod]);
        let uav = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let undef = s.m.undef(f32t);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, undef, sat, undef, undef, undef, mask, align],
        );
        s.m.terminate(b, Term::Ret);
        FLM_DROPPED.set(0);
        FLM_NARROWED.set(0);
        with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
        assert_eq!(FLM_DROPPED.get(), 0, "x | 0x7F800000 must never drop both guards");
        assert_eq!(FLM_NARROWED.get(), 1, "finite second factor narrows to single zero check");

        // 2. Hardened f16 bug fix: integer constant 0x0000_7C00 widened via legacyF16ToF32 is +Inf!
        let mut s2 = Shader::new(false);
        let b2 = s2.entry;
        let f32t2 = s2.t.f32;
        let h_inf = s2.m.i32(0x0000_7C00);
        let inf_from_f16 = s2.op(b2, "legacyF16ToF32", Attr::ReadNone, f32t2, 131, &[h_inf]);
        let fin_f2 = load_data_f32(&mut s2, b2, 0);
        let prod2 = emit_legacy(&mut s2, b2, inf_from_f16, fin_f2);
        let sat2 = s2.op(b2, "unary.f32", Attr::ReadNone, f32t2, 7, &[prod2]);
        let uav2 = s2.root_uav_handle(0);
        let zero2 = s2.m.i32(0);
        let undef2 = s2.m.undef(f32t2);
        let mask2 = s2.m.i8(1);
        let align2 = s2.m.i32(4);
        let void2 = s2.t.void;
        s2.op(
            b2,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void2,
            140,
            &[uav2, zero2, undef2, sat2, undef2, undef2, undef2, mask2, align2],
        );
        s2.m.terminate(b2, Term::Ret);
        FLM_DROPPED.set(0);
        with_w14_finite_legacy_mul(true, || s2.m.optimise(ALL));
        assert_eq!(FLM_DROPPED.get(), 0, "legacyF16ToF32(0x7C00) is +Inf and must never drop both guards");

        // 3. Hardened f32->f16 overflow fix: loaded finite f32 (could be 100000.0) -> legacyF32ToF16 -> legacyF16ToF32 can be +Inf!
        let mut s3 = Shader::new(false);
        let b3 = s3.entry;
        let f32t3 = s3.t.f32;
        let i32t3 = s3.t.i32;
        let big = load_data_f32(&mut s3, b3, 0);
        let to_h = s3.op(b3, "legacyF32ToF16", Attr::ReadNone, i32t3, 130, &[big]);
        let back_f = s3.op(b3, "legacyF16ToF32", Attr::ReadNone, f32t3, 131, &[to_h]);
        let fin_f3 = load_data_f32(&mut s3, b3, 1);
        let prod3 = emit_legacy(&mut s3, b3, back_f, fin_f3);
        let sat3 = s3.op(b3, "unary.f32", Attr::ReadNone, f32t3, 7, &[prod3]);
        let uav3 = s3.root_uav_handle(0);
        let zero3 = s3.m.i32(0);
        let undef3 = s3.m.undef(f32t3);
        let mask3 = s3.m.i8(1);
        let align3 = s3.m.i32(4);
        let void3 = s3.t.void;
        s3.op(
            b3,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void3,
            140,
            &[uav3, zero3, undef3, sat3, undef3, undef3, undef3, mask3, align3],
        );
        s3.m.terminate(b3, Term::Ret);
        FLM_DROPPED.set(0);
        with_w14_finite_legacy_mul(true, || s3.m.optimise(ALL));
        assert_eq!(FLM_DROPPED.get(), 0, "unbounded f32->f16->f32 can overflow to +Inf and must not drop both guards");
    }

    fn store_f32_out(s: &mut Shader, b: usize, val: V) {
        let f32t = s.t.f32;
        let uav = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let undef = s.m.undef(f32t);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, undef, val, undef, undef, undef, mask, align],
        );
    }

    #[test]
    fn overflow_risk_arith_and_phi_loops_never_drop_both_guards() {
        // 1. P0-1 exact counterexample: x = cbufferLoad(0); s = fadd x, x; y = cbufferLoad(1);
        //    r = legacy_mul(s, y); o = fadd r, 1.0 -> rawBufferStore.
        //    For x = 3.0e38 (finite), s = +Inf, so dropping both guards turns 0.0 into NaN!
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let x = load_data_f32(&mut s, b, 0);
            let y = load_data_f32(&mut s, b, 1);
            let sum = s.m.bin(b, Bin::Add, x, x);
            let r = emit_legacy(&mut s, b, sum, y);
            let one = s.m.f32(1.0f32.to_bits());
            let o = s.m.bin(b, Bin::Add, r, one);
            store_f32_out(&mut s, b, o);
            s.m.terminate(b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(FLM_DROPPED.get(), 0, "unbounded fadd x+x can overflow to +Inf");
        }

        // 2. Unbounded fmul (x*x) and fdiv (x/0.25) can both overflow to +Inf -> FLM_DROPPED == 0.
        for use_div in [false, true] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let x = load_data_f32(&mut s, b, 0);
            let y = load_data_f32(&mut s, b, 1);
            let risky = if use_div {
                let q = s.m.f32(0.25f32.to_bits());
                s.m.bin(b, Bin::SDiv, x, q)
            } else {
                s.m.bin(b, Bin::Mul, x, x)
            };
            let r = emit_legacy(&mut s, b, risky, y);
            let f32t = s.t.f32;
            let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[r]);
            store_f32_out(&mut s, b, sat);
            s.m.terminate(b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(
                FLM_DROPPED.get(),
                0,
                "unbounded fmul/fdiv(0.25) can overflow to +Inf (use_div={use_div})"
            );
        }

        // 3. Phi loop `x = phi(data, x * 2.0)` grows unbounded -> must NOT drop both guards!
        {
            let mut s = Shader::new(false);
            let b0 = s.entry;
            let x0 = load_data_f32(&mut s, b0, 0);
            let y = load_data_f32(&mut s, b0, 1);
            let n_iters = load_data_i32(&mut s, b0, 2);
            let loop_b = s.m.new_block();
            let exit_b = s.m.new_block();
            s.m.terminate(b0, Term::Br(loop_b));

            let f32t = s.t.f32;
            let i32t = s.t.i32;
            let x_phi = s.m.phi(loop_b, f32t);
            let c_phi = s.m.phi(loop_b, i32t);
            let two = s.m.f32(2.0f32.to_bits());
            let x_next = s.m.bin(loop_b, Bin::Mul, x_phi, two);
            let one_i = s.m.i32(1);
            let c_next = s.m.bin(loop_b, Bin::Add, c_phi, one_i);
            let cont = s.m.cmp(loop_b, pred::IULT, c_next, n_iters);
            s.m.terminate(loop_b, Term::CondBr(cont, loop_b, exit_b));
            let zero_i = s.m.i32(0);
            s.m.set_phi(x_phi, vec![(x0, b0), (x_next, loop_b)]);
            s.m.set_phi(c_phi, vec![(zero_i, b0), (c_next, loop_b)]);

            let r = emit_legacy(&mut s, exit_b, x_phi, y);
            let sat = s.op(exit_b, "unary.f32", Attr::ReadNone, f32t, 7, &[r]);
            store_f32_out(&mut s, exit_b, sat);
            s.m.terminate(exit_b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(FLM_DROPPED.get(), 0, "unbounded phi loop x=phi(data, x*2) can overflow");
        }

        // 4. P1-1: FpTrunc(unbounded_f32 -> half) -> FpExt(half -> f32) can overflow to +Inf.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let x = load_data_f32(&mut s, b, 0);
            let y = load_data_f32(&mut s, b, 1);
            let f16t = s.m.ty(TypeDef::Half);
            let f32t = s.t.f32;
            let h = s.m.cast(b, Cast::FpTrunc, x, f16t);
            let back = s.m.cast(b, Cast::FpExt, h, f32t);
            let r = emit_legacy(&mut s, b, back, y);
            let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[r]);
            store_f32_out(&mut s, b, sat);
            s.m.terminate(b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(FLM_DROPPED.get(), 0, "FpTrunc(unbounded)->FpExt can overflow half to +Inf");
        }

        // 5. P1-2: Portable FMax(r, +0.0) -> bitcast must NOT assume NVIDIA fmax(-0,+0)=+0.
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let x = load_data_f32(&mut s, b, 0);
            let y = load_data_f32(&mut s, b, 1);
            let r = emit_legacy(&mut s, b, x, y);
            let pz = s.m.f32(0);
            let f32t = s.t.f32;
            let i32t = s.t.i32;
            let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[r, pz]);
            let bits = s.m.cast(b, Cast::Bitcast, mx, i32t);
            let uav = s.root_uav_handle(0);
            let zero = s.m.i32(0);
            let undef = s.m.undef(i32t);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let void = s.t.void;
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[uav, zero, undef, bits, undef, undef, undef, mask, align],
            );
            s.m.terminate(b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(FLM_DROPPED.get(), 0, "FMax(r, +0.0) must not rely on NVIDIA-only ±0 tie");
        }

        // 6. Positive overflow-safe controls: (finite * 0.5) and (sitofp + sitofp) and (finite / 2.0)
        //    are proven overflow-free -> MUST drop both guards when feeding saturate!
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let x = load_data_f32(&mut s, b, 0);
            let half = s.m.f32(0.5f32.to_bits());
            let scaled = s.m.bin(b, Bin::Mul, x, half);
            let two = s.m.f32(2.0f32.to_bits());
            let halved = s.m.bin(b, Bin::SDiv, x, two);
            let r = emit_legacy(&mut s, b, scaled, halved);
            let f32t = s.t.f32;
            let sat = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[r]);
            store_f32_out(&mut s, b, sat);
            s.m.terminate(b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(FLM_DROPPED.get(), 1, "overflow-free (x*0.5, x/2.0) must drop both guards");
        }

        // 7. P0-1b exact counterexample A: ceil(saturate(d) * 2^-20) * 70000 -> legacyF32ToF16 -> +Inf!
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let i32t = s.t.i32;
            let d = load_data_f32(&mut s, b, 0);
            let y = load_data_f32(&mut s, b, 1);
            let sat_d = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[d]);
            let tiny = s.m.f32(0x3580_0000); // 2^-20
            let t = s.m.bin(b, Bin::Mul, sat_d, tiny);
            let r = s.op(b, "unary.f32", Attr::ReadNone, f32t, 28, &[t]); // Round_pi (ceil)
            let big = s.m.f32(70000.0f32.to_bits());
            let m = s.m.bin(b, Bin::Mul, r, big);
            let hh = s.op(b, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[m]);
            let bk = s.op(b, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[hh]);
            let l = emit_legacy(&mut s, b, bk, y);
            let one = s.m.f32(1.0f32.to_bits());
            let o = s.m.bin(b, Bin::Add, l, one);
            store_f32_out(&mut s, b, o);
            s.m.terminate(b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(FLM_DROPPED.get(), 0, "ceil(tiny)*70000->f16 overflows to +Inf (P0-1b)");
        }

        // 8. P1-5 exact counterexample: subnormal literal 2^-127 + 2^-127 flushes to 0.0 under FTZ,
        //    so log(q) = -Inf and must NOT drop both guards!
        {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let d = load_data_f32(&mut s, b, 0);
            let y = load_data_f32(&mut s, b, 1);
            let sat_d = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[d]);
            let subn = s.m.f32(0x0040_0000); // 2^-127 (subnormal -> flushes to 0.0 under FTZ)
            let p = s.m.bin(b, Bin::Add, sat_d, subn);
            let q = s.m.bin(b, Bin::Add, p, subn);
            let lg = s.op(b, "unary.f32", Attr::ReadNone, f32t, 23, &[q]); // Log
            let l = emit_legacy(&mut s, b, lg, y);
            let one = s.m.f32(1.0f32.to_bits());
            let o = s.m.bin(b, Bin::Add, l, one);
            store_f32_out(&mut s, b, o);
            s.m.terminate(b, Term::Ret);
            FLM_DROPPED.set(0);
            with_w14_finite_legacy_mul(true, || s.m.optimise(ALL));
            assert_eq!(FLM_DROPPED.get(), 0, "FTZ subnormal sum 2^-127+2^-127 flushes to 0 -> log=-Inf (P1-5)");
        }
    }

    #[test]
    fn e3_exp_hi_rejects_1e15_overflow_and_growing_loop_phi_and_contracts_safe_fmad() {
        use crate::emit::with_e3_fmad_contract;
        // 1. 1e15 * 1e15 * 1e15 * 0.0 counterexample: exp_hi(1e15)=50 -> 100 -> 150(Unbounded!)
        //    so the final legacy_mul guard MUST NOT be dropped!
        let mut s = Shader::new(false);
        let b = s.entry;
        let c1e15 = s.m.f32(1e15f32.to_bits());
        let p0 = s.m.f32(0.0f32.to_bits());
        let t1 = s.m.bin(b, Bin::Mul, c1e15, c1e15);
        let t2 = s.m.bin(b, Bin::Mul, t1, c1e15); // overflows to +Inf!
        let prod = s.m.bin(b, Bin::Mul, t2, p0);
        let z2 = s.m.cmp(b, pred::OEQ, t2, p0);
        let z0 = s.m.cmp(b, pred::OEQ, p0, p0);
        let orz = s.m.bin(b, Bin::Or, z2, z0);
        let sel = s.m.select(b, orz, p0, prod);
        if let V::Inst(si) = sel {
            s.m.legacy_mul_sites.insert(si);
        }
        let add0 = s.m.bin(b, Bin::Add, sel, p0);
        let h = s.root_uav_handle(0);
        let u = s.m.undef(s.t.i32);
        let (zero, mask, align) = (s.m.i32(0), s.m.i8(1), s.m.i32(4));
        s.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, u, add0, u, u, u, mask, align],
        );
        s.m.terminate(b, Term::Ret);
        with_e3_fmad_contract(true, || {
            let _ = s.m.simplify_finite_legacy_mul();
        });
        // `t2` is NOT finite (overflowed to Inf), so the `p0 == 0` guard cannot be dropped!
        let V::Inst(si) = sel else { unreachable!() };
        assert!(
            matches!(s.m.insts[si as usize].op, Op::Select(..)),
            "1e15^3 * 0.0 guard must NOT be dropped!"
        );

        // 2. Safe bounded console legacy MAD (saturate(x) * 2.0 + c) contracts into dx.op.tertiary.f32(46)!
        let mut s2 = Shader::new(false);
        let b2 = s2.entry;
        let f32t = s2.t.f32;
        let (lz, lc, lu) = (s2.m.i32(0), s2.m.i8(0), s2.m.undef(s2.t.i32));
        let in_v = s2.op(b2, "loadInput.f32", Attr::ReadNone, f32t, 4, &[lz, lz, lc, lu]);
        let sat = s2.op(b2, "unary.f32", Attr::ReadNone, f32t, 7, &[in_v]);
        let two = s2.m.f32(2.0f32.to_bits());
        let p0_2 = s2.m.f32(0.0f32.to_bits());
        let mul = s2.m.bin(b2, Bin::Mul, sat, two);
        let add = s2.m.bin(b2, Bin::Add, mul, in_v);
        s2.m.mark_legacy_mad_site(add, mul);
        let add_obs = s2.m.bin(b2, Bin::Add, add, p0_2); // nz_insens
        let h2 = s2.root_uav_handle(0);
        let u2 = s2.m.undef(s2.t.i32);
        let (z_2, m_2, a_2) = (s2.m.i32(0), s2.m.i8(1), s2.m.i32(4));
        s2.op(b2, "rawBufferStore.f32", Attr::NoUnwind, s2.t.void, 140, &[h2, z_2, u2, add_obs, u2, u2, u2, m_2, a_2]);
        s2.m.terminate(b2, Term::Ret);
        let contracted = with_e3_fmad_contract(true, || s2.m.contract_legacy_mads());
        assert!(contracted, "bounded legacy MAD must contract to FMad(46)");
        let V::Inst(ai) = add else { unreachable!() };
        assert!(
            matches!(s2.m.insts[ai as usize].op, Op::Call(_, ref args) if args.first().and_then(|x| s2.m.int_value(*x)) == Some(46)),
            "contracted inst must be dx.op.tertiary.f32(46)"
        );
    }
}
