use super::*;

const ZERO: i16 = -256;
const LEAST: i16 = -150;
const UNBOUNDED: i16 = 128;
const WIDEN_AFTER: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpBound {
    pos: i16,
    neg: i16,
    nan: bool,
}

impl ExpBound {
    const TOP: Self = Self {
        pos: UNBOUNDED,
        neg: UNBOUNDED,
        nan: true,
    };

    fn of(k: f32) -> Self {
        if k.is_nan() {
            return Self {
                pos: ZERO,
                neg: ZERO,
                nan: true,
            };
        }
        let e = ceil_exp(k.abs());
        if k.is_sign_negative() {
            Self {
                pos: ZERO,
                neg: e,
                nan: false,
            }
        } else {
            Self {
                pos: e,
                neg: ZERO,
                nan: false,
            }
        }
    }

    pub(super) fn finite(self) -> bool {
        !self.nan && self.pos < UNBOUNDED && self.neg < UNBOUNDED
    }

    fn infinite(self) -> bool {
        self.pos == UNBOUNDED || self.neg == UNBOUNDED
    }

    fn magnitude(self) -> i16 {
        self.pos.max(self.neg)
    }

    fn join(self, o: Self) -> Self {
        Self {
            pos: self.pos.max(o.pos),
            neg: self.neg.max(o.neg),
            nan: self.nan || o.nan,
        }
    }

    fn negated(self) -> Self {
        Self {
            pos: self.neg,
            neg: self.pos,
            nan: self.nan,
        }
    }

    fn abs(self) -> Self {
        Self {
            pos: self.magnitude(),
            neg: ZERO,
            nan: self.nan,
        }
    }

    fn sides(self, f: impl Fn(i16) -> i16) -> Self {
        Self {
            pos: f(self.pos),
            neg: f(self.neg),
            nan: self.nan,
        }
    }

    fn add(self, o: Self) -> Self {
        let nan = self.nan
            || o.nan
            || (self.pos == UNBOUNDED && o.neg == UNBOUNDED)
            || (self.neg == UNBOUNDED && o.pos == UNBOUNDED);
        Self {
            pos: side_add(self.pos, o.pos),
            neg: side_add(self.neg, o.neg),
            nan,
        }
    }

    fn mul(self, o: Self) -> Self {
        Self {
            pos: side_mul(self.pos, o.pos).max(side_mul(self.neg, o.neg)),
            neg: side_mul(self.pos, o.neg).max(side_mul(self.neg, o.pos)),
            nan: self.nan || o.nan || self.infinite() || o.infinite(),
        }
    }

    fn min(self, o: Self) -> Self {
        let pos = match (self.nan, o.nan) {
            (false, false) => self.pos.min(o.pos),
            (true, false) => o.pos,
            (false, true) => self.pos,
            (true, true) => self.pos.max(o.pos),
        };
        Self {
            pos,
            neg: self.neg.max(o.neg),
            nan: self.nan && o.nan,
        }
    }

    fn max(self, o: Self) -> Self {
        self.negated().min(o.negated()).negated()
    }

    fn saturated(self) -> Self {
        let pos = if self.pos == ZERO {
            ZERO
        } else {
            self.pos.min(0)
        };
        Self {
            pos,
            neg: ZERO,
            nan: false,
        }
    }

    fn widened(self, old: Self) -> Self {
        Self {
            pos: if self.pos > old.pos {
                UNBOUNDED
            } else {
                self.pos
            },
            neg: if self.neg > old.neg {
                UNBOUNDED
            } else {
                self.neg
            },
            nan: self.nan,
        }
    }
}

fn clamp_exp(e: i32) -> i16 {
    if e >= i32::from(UNBOUNDED) {
        UNBOUNDED
    } else {
        e.max(i32::from(LEAST)) as i16
    }
}

fn side_add(a: i16, b: i16) -> i16 {
    if a == ZERO {
        return b;
    }
    if b == ZERO {
        return a;
    }
    if a == UNBOUNDED || b == UNBOUNDED {
        return UNBOUNDED;
    }
    clamp_exp(i32::from(a.max(b)) + 1)
}

fn side_mul(a: i16, b: i16) -> i16 {
    if a == ZERO || b == ZERO {
        return ZERO;
    }
    if a == UNBOUNDED || b == UNBOUNDED {
        return UNBOUNDED;
    }
    clamp_exp(i32::from(a) + i32::from(b))
}

fn side_shift(a: i16, by: i32) -> i16 {
    match a {
        ZERO | UNBOUNDED => a,
        _ => clamp_exp(i32::from(a) + by),
    }
}

fn ceil_exp(m: f32) -> i16 {
    if m == 0.0 {
        return ZERO;
    }
    if !m.is_finite() {
        return UNBOUNDED;
    }
    let bits = m.to_bits();
    let field = (bits >> 23) as i32;
    if field == 0 {
        return -126;
    }
    clamp_exp(field - 127 + i32::from(bits & 0x007f_ffff != 0))
}

fn floor_exp(m: f32) -> Option<i32> {
    m.is_normal()
        .then(|| ((m.abs().to_bits() >> 23) as i32) - 127)
}

fn ceil_log2(e: i16) -> i16 {
    let e = i32::from(e.max(1));
    (32 - (e - 1).leading_zeros()) as i16
}

impl Module {
    fn const_bound(&self, v: V) -> ExpBound {
        if let Some(k) = self.float_k(v) {
            return ExpBound::of(k);
        }
        match self.int_k(v) {
            Some((32, x)) => ExpBound::of(f32::from_bits(x as u32)),
            _ => ExpBound::TOP,
        }
    }

    fn bound_of(&self, v: V, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        match v {
            V::Inst(i) => st[i as usize],
            V::Const(_) => Some(self.const_bound(v)),
            _ => Some(ExpBound::TOP),
        }
    }

    pub(super) fn bounded_finite(&self, v: V, st: &[Option<ExpBound>]) -> bool {
        match v {
            V::Inst(i) => st[i as usize].is_some_and(ExpBound::finite),
            V::Const(_) => self.const_bound(v).finite(),
            _ => false,
        }
    }

    fn bits_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let get = |v: V| self.bound_of(v, st);
        let k = |v: V| self.int_k(v).map(|(_, x)| x);
        Some(match &self.insts[i].op {
            Op::Cast(Cast::Bitcast, x) if self.is_f32(self.type_of(*x)) => get(*x)?,
            Op::Bin(Bin::And, a, b) if k(*b) == Some(0x7fff_ffff) => get(*a)?.abs(),
            Op::Bin(Bin::And, a, b) if k(*a) == Some(0x7fff_ffff) => get(*b)?.abs(),
            Op::Bin(Bin::Xor, a, b) if k(*b) == Some(0x8000_0000) => get(*a)?.negated(),
            Op::Bin(Bin::Xor, a, b) if k(*a) == Some(0x8000_0000) => get(*b)?.negated(),
            Op::Bin(Bin::Or, a, b) if k(*b) == Some(0x8000_0000) => get(*a)?.abs().negated(),
            Op::Bin(Bin::Or, a, b) if k(*a) == Some(0x8000_0000) => get(*b)?.abs().negated(),
            Op::Bin(Bin::Xor | Bin::Or, a, b) if k(*b) == Some(0) => get(*a)?,
            Op::Bin(Bin::Xor | Bin::Or, a, b) if k(*a) == Some(0) => get(*b)?,
            Op::Call(_, args) => match (args.first().and_then(|&c| k(c)), &args[1..]) {
                (Some(117 | 118 | 122 | 123), [x, ..])
                    if self.int_bits(self.type_of(*x)) == Some(32) =>
                {
                    get(*x)?
                }
                _ => ExpBound::TOP,
            },
            _ => ExpBound::TOP,
        })
    }

    fn float_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let get = |v: V| self.bound_of(v, st);
        Some(match &self.insts[i].op {
            Op::Bin(Bin::Add, a, b) => get(*a)?.add(get(*b)?),
            Op::Bin(Bin::Sub, a, b) => get(*a)?.add(get(*b)?.negated()),
            Op::Bin(Bin::Mul, a, b) => get(*a)?.mul(get(*b)?),
            Op::Bin(Bin::SDiv, a, b) => match self.float_k(*b).and_then(floor_exp) {
                Some(f) => {
                    let q = get(*a)?.sides(|s| side_shift(s, -f));
                    if self.float_k(*b).is_some_and(|k| k < 0.0) {
                        q.negated()
                    } else {
                        q
                    }
                }
                None => ExpBound::TOP,
            },
            Op::Cast(Cast::Bitcast, x) if self.int_bits(self.type_of(*x)) == Some(32) => get(*x)?,
            Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(w) => ExpBound {
                    pos: clamp_exp(w as i32),
                    neg: ZERO,
                    nan: false,
                },
                None => ExpBound::TOP,
            },
            Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(w) => {
                    let e = clamp_exp(w as i32 - 1);
                    ExpBound {
                        pos: e,
                        neg: e,
                        nan: false,
                    }
                }
                None => ExpBound::TOP,
            },
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&c| self.int_k(c)) else {
                    return Some(ExpBound::TOP);
                };
                match (code, &args[1..]) {
                    (6, [x]) => get(*x)?.abs(),
                    (7, [x]) => get(*x)?.saturated(),
                    (12 | 13, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: 1,
                            neg: 1,
                            nan: x.nan || x.infinite(),
                        }
                    }
                    (22, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: 1,
                            neg: ZERO,
                            nan: x.nan || x.infinite(),
                        }
                    }
                    (26..=29, [x]) => get(*x)?.sides(|s| if s == ZERO { ZERO } else { s.max(0) }),
                    (21, [x]) => {
                        let x = get(*x)?;
                        let pos = match x.pos {
                            ZERO => 1,
                            p if p < 0 => 2,
                            p if p <= 6 => (1 << p) + 1,
                            _ => UNBOUNDED,
                        };
                        ExpBound {
                            pos,
                            neg: ZERO,
                            nan: x.nan,
                        }
                    }
                    (23, [x]) => {
                        let x = get(*x)?;
                        let pos = if x.pos == UNBOUNDED {
                            UNBOUNDED
                        } else {
                            ceil_log2(x.pos) + 1
                        };
                        ExpBound {
                            pos,
                            neg: UNBOUNDED,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    (24, [x]) => {
                        let x = get(*x)?;
                        let pos = match x.pos {
                            ZERO | UNBOUNDED => x.pos,
                            p => clamp_exp(i32::from(p).div_euclid(2) + 2),
                        };
                        ExpBound {
                            pos,
                            neg: ZERO,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    (25, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: UNBOUNDED,
                            neg: ZERO,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    (35, [a, b]) => get(*a)?.max(get(*b)?),
                    (36, [a, b]) => get(*a)?.min(get(*b)?),
                    (46, [a, b, c]) => get(*a)?.mul(get(*b)?).add(get(*c)?),
                    (83..=86, [x, ..]) => {
                        let x = get(*x)?;
                        x.add(x.negated())
                    }
                    (117 | 118 | 122 | 123, [x, ..]) => get(*x)?,
                    _ => ExpBound::TOP,
                }
            }
            Op::Extract(..) => ExpBound::TOP,
            _ => ExpBound::TOP,
        })
    }

    fn is_f32(&self, ty: Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float)
    }

    fn inst_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let ty = self.insts[i].ty;
        let float = self.is_f32(ty);
        if !float && self.int_bits(ty) != Some(32) {
            return Some(ExpBound::TOP);
        }
        match &self.insts[i].op {
            Op::Phi(inc) => inc
                .iter()
                .filter_map(|&(x, _)| self.bound_of(x, st))
                .reduce(ExpBound::join),
            Op::Select(_, a, b) => Some(self.bound_of(*a, st)?.join(self.bound_of(*b, st)?)),
            _ if float => self.float_bound(i, st),
            _ => self.bits_bound(i, st),
        }
    }

    pub(super) fn exp_bounds(&self) -> Vec<Option<ExpBound>> {
        let n = self.insts.len();
        let mut st: Vec<Option<ExpBound>> = vec![None; n];
        if self.blocks.is_empty() {
            return st;
        }
        let order = self.dominator_tree().order;
        let phis: usize = order.iter().map(|&b| self.blocks[b].phis.len()).sum();
        let mut bumps = vec![0u8; n];
        for _ in 0..(64 + 8 * phis) {
            let mut changed = false;
            for &b in &order {
                let blk = &self.blocks[b];
                for &i in blk.phis.iter().chain(&blk.body) {
                    let idx = i as usize;
                    let Some(new) = self.inst_bound(idx, &st) else {
                        continue;
                    };
                    let next = match st[idx] {
                        None => new,
                        Some(old) => {
                            let grown = old.join(new);
                            if grown != old && matches!(self.insts[idx].op, Op::Phi(_)) {
                                bumps[idx] = bumps[idx].saturating_add(1);
                                if bumps[idx] > WIDEN_AFTER {
                                    grown.widened(old)
                                } else {
                                    grown
                                }
                            } else {
                                grown
                            }
                        }
                    };
                    if st[idx] == Some(next) {
                        continue;
                    }
                    st[idx] = Some(next);
                    changed = true;
                }
            }
            if !changed {
                return st;
            }
        }
        vec![Some(ExpBound::TOP); n]
    }
}

#[cfg(test)]
mod tests {
    use super::super::pr3145_tests::run;
    use super::*;

    struct Shader {
        m: Module,
        b: usize,
        f32t: Ty,
        i32t: Ty,
        input: V,
        bits: V,
        sample: V,
        output: V,
    }

    impl Shader {
        fn new() -> Self {
            let mut m = Module::default();
            let i32t = m.int(32);
            let f32t = m.float();
            let void = m.void();
            let in_ty = m.func_ty(f32t, vec![i32t, i32t]);
            m.ptr(in_ty);
            let input = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
            let bits_ty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(bits_ty);
            let bits = m.function("dx.op.loadInput.i32", bits_ty, Some(Attr::ReadNone), false);
            let texel = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let sample_ty = m.func_ty(texel, vec![i32t, i32t]);
            m.ptr(sample_ty);
            let sample = m.function(
                "dx.op.sampleLevel.f32",
                sample_ty,
                Some(Attr::ReadOnly),
                false,
            );
            let out_ty = m.func_ty(void, vec![i32t, f32t]);
            m.ptr(out_ty);
            let output = m.function("dx.op.storeOutput.f32", out_ty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let b = m.new_block();
            Self {
                m,
                b,
                f32t,
                i32t,
                input,
                bits,
                sample,
                output,
            }
        }

        fn k(&mut self, x: f32) -> V {
            self.m.f32(x.to_bits())
        }

        fn input(&mut self, slot: u32) -> V {
            let (code, slot) = (self.m.i32(4), self.m.i32(slot));
            self.m.call(self.b, self.input, vec![code, slot])
        }

        fn input_bits(&mut self, slot: u32) -> V {
            let (code, slot) = (self.m.i32(4), self.m.i32(slot));
            let word = self.m.call(self.b, self.bits, vec![code, slot]);
            self.m.cast(self.b, Cast::Bitcast, word, self.f32t)
        }

        fn output(&mut self, slot: u32, v: V) {
            let slot = self.m.i32(slot);
            self.m.call(self.b, self.output, vec![slot, v]);
        }

        fn texel(&mut self, slot: u32) -> V {
            let (code, slot) = (self.m.i32(4), self.m.i32(slot));
            let ret = self.m.call(self.b, self.sample, vec![code, slot]);
            self.m.extract(self.b, ret, 0)
        }

        fn dx(&mut self, suffix: &str, code: u32, args: &[V]) -> V {
            self.m
                .emit_dx_op(self.b, suffix, Attr::ReadNone, self.f32t, code, args)
        }

        fn saturate(&mut self, x: V) -> V {
            self.dx("unary.f32", 7, &[x])
        }

        fn fmin(&mut self, a: V, b: V) -> V {
            self.dx("binary.f32", 36, &[a, b])
        }

        fn fmax(&mut self, a: V, b: V) -> V {
            self.dx("binary.f32", 35, &[a, b])
        }

        fn bin(&mut self, op: Bin, a: V, b: V) -> V {
            self.m.bin(self.b, op, a, b)
        }

        fn legacy_mul(&mut self, a: V, b: V) -> V {
            let product = self.bin(Bin::Mul, a, b);
            let (aa, bb) = (self.dx("unary.f32", 6, &[a]), self.dx("unary.f32", 6, &[b]));
            let asked = self.fmin(aa, bb);
            let zero = self.k(0.0);
            let is_zero = self.m.cmp(self.b, pred::OEQ, asked, zero);
            let guarded = self.m.select(self.b, is_zero, zero, product);
            self.m.mark_legacy_mul_guard(guarded);
            guarded
        }

        fn store(mut self, v: V) -> Module {
            let slot = self.m.i32(0);
            self.m.call(self.b, self.output, vec![slot, v]);
            self.m.terminate(self.b, Term::Ret);
            self.m
        }
    }

    fn guards(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| match m.insts[i as usize].op {
                Op::Select(_, z, _) => m.float_k(z) == Some(0.0),
                _ => false,
            })
            .count()
    }

    fn optimised(mut m: Module, sound: bool) -> Module {
        crate::emit::with_w14_finite_legacy_mul(false, || {
            crate::emit::with_flm_fmad(sound, || m.optimise(ALL))
        });
        m
    }

    fn stored(m: &Module, inputs: &[f32]) -> Vec<u32> {
        let bits: Vec<u32> = inputs.iter().map(|x| x.to_bits()).collect();
        run(m, &bits)
            .into_iter()
            .filter(|(name, _)| name == "dx.op.storeOutput.f32")
            .map(|(_, a)| a[1] as u32)
            .collect()
    }

    fn assert_kept(shape: fn() -> Module, inputs: &[f32]) {
        let legacy = stored(&shape(), inputs);
        assert_eq!(
            legacy,
            vec![0],
            "the legacy product of an overflow and a zero is +0"
        );
        let m = optimised(shape(), true);
        assert_eq!(guards(&m), 1, "sound mode keeps the guard");
        assert_eq!(stored(&m, inputs), legacy);
    }

    fn assert_stripped(shape: fn() -> Module, cases: &[&[f32]]) {
        let m = optimised(shape(), true);
        assert_eq!(
            guards(&m),
            0,
            "sound mode strips a guard over finite operands"
        );
        for inputs in cases {
            assert_eq!(
                stored(&m, inputs),
                stored(&shape(), inputs),
                "inputs {inputs:?}"
            );
        }
    }

    #[test]
    fn half_extension_propagates_overflow_into_the_legacy_zero_guard() {
        for (bits, tainted) in [(None, true), (Some(0x7c00), true), (Some(0x3c00), false)] {
            let mut s = Shader::new();
            let x = s.input(0);
            let y = s.saturate(x);
            let half = s.m.half();
            let h = match bits {
                Some(bits) => s.m.f16(bits),
                None => {
                    let overflow = s.k(131072.0);
                    s.m.cast(s.b, Cast::FpTrunc, overflow, half)
                }
            };
            let back = s.m.cast(s.b, Cast::FpExt, h, s.f32t);
            assert_eq!(s.m.may_produce_nonfinite(back, 64, None), tainted);
            let product = s.legacy_mul(y, back);
            let mut m = s.store(product);
            m.simplify_legacy_mul_guards(false, false);
            assert_eq!(guards(&m), usize::from(tainted), "{bits:?}");
        }
    }

    fn corona() -> Module {
        let mut s = Shader::new();
        let (a, b, c) = (s.input(0), s.input(1), s.input(2));
        let p = s.legacy_mul(a, b);
        let sum = s.bin(Bin::Add, p, c);
        s.output(1, sum);
        let cap = s.k(65000.0);
        let capped = s.fmin(cap, sum);
        s.store(capped)
    }

    const CORONA_OVERFLOW: [f32; 3] = [f32::INFINITY, 0.0, 0.0];

    fn signed_finite() -> Module {
        let mut s = Shader::new();
        let (a, b) = (s.input(0), s.input(1));
        let neg = s.k(-3.0);
        let sa = s.saturate(a);
        let x = s.bin(Bin::Mul, sa, neg);
        let y = s.saturate(b);
        let r = s.legacy_mul(x, y);
        s.store(r)
    }

    const NEGATIVE_TIMES_ZERO: [f32; 2] = [1.0, 0.0];

    #[test]
    fn zero_sign_keeps_plus_zero_for_finite_factors_of_either_sign() {
        assert_eq!(stored(&signed_finite(), &NEGATIVE_TIMES_ZERO), vec![0]);
        for sound in [false, true] {
            let m = crate::emit::with_legacy_mul_zero_sign(true, || optimised(signed_finite(), sound));
            assert_eq!(guards(&m), 1, "sound={sound}");
            assert_eq!(stored(&m, &NEGATIVE_TIMES_ZERO), vec![0], "sound={sound}");
        }
    }

    #[test]
    fn without_zero_sign_finite_factors_give_the_plain_product_and_its_sign() {
        for sound in [false, true] {
            let m = crate::emit::with_legacy_mul_zero_sign(false, || optimised(signed_finite(), sound));
            assert_eq!(guards(&m), 0, "sound={sound}");
            assert_eq!(stored(&m, &NEGATIVE_TIMES_ZERO), vec![0x8000_0000], "sound={sound}");
        }
    }

    #[test]
    fn sound_mode_keeps_the_guard_under_a_capped_sum_of_inputs() {
        let legacy = stored(&corona(), &CORONA_OVERFLOW);
        assert_eq!(
            legacy,
            vec![0, 0],
            "the legacy sum and its cap are +0, not NaN and 65000"
        );
        let m = optimised(corona(), true);
        assert_eq!(guards(&m), 1);
        assert_eq!(stored(&m, &CORONA_OVERFLOW), legacy);
    }

    fn add_overflow() -> Module {
        let mut s = Shader::new();
        let (a, b, c) = (s.input(0), s.input(1), s.input(2));
        let big = s.k(f32::from_bits(0x7f00_0000));
        let (sa, sb) = (s.saturate(a), s.saturate(b));
        let (x, y) = (s.bin(Bin::Mul, sa, big), s.bin(Bin::Mul, sb, big));
        let sum = s.bin(Bin::Add, x, y);
        let weight = s.saturate(c);
        let r = s.legacy_mul(sum, weight);
        s.store(r)
    }

    #[test]
    fn a_sum_of_two_halves_of_the_range_may_overflow() {
        assert_kept(add_overflow, &[1.0, 1.0, 0.0]);
    }

    fn mul_overflow() -> Module {
        let mut s = Shader::new();
        let (a, c) = (s.input(0), s.input(1));
        let scale = s.k(1e15);
        let sa = s.saturate(a);
        let x = s.bin(Bin::Mul, sa, scale);
        let x2 = s.bin(Bin::Mul, x, x);
        let x3 = s.bin(Bin::Mul, x2, x);
        let weight = s.saturate(c);
        let r = s.legacy_mul(x3, weight);
        s.store(r)
    }

    #[test]
    fn a_cube_of_a_bounded_value_may_overflow() {
        assert_kept(mul_overflow, &[1.0, 0.0]);
    }

    fn doubling_loop() -> Module {
        let mut s = Shader::new();
        let (a, c) = (s.input(0), s.input(1));
        let scale = s.k(1e15);
        let sa = s.saturate(a);
        let start = s.bin(Bin::Mul, sa, scale);
        let (entry, body, exit) = (s.b, s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::Br(body));
        s.b = body;
        let acc = s.m.phi(body, s.f32t);
        let n = s.m.phi(body, s.i32t);
        let half = s.k(0.5);
        let next = s.bin(Bin::SDiv, acc, half);
        let one = s.m.i32(1);
        let n1 = s.bin(Bin::Add, n, one);
        let limit = s.m.i32(200);
        let more = s.m.cmp(body, pred::SLT, n1, limit);
        s.m.terminate(body, Term::CondBr(more, body, exit));
        let zero = s.m.i32(0);
        s.m.set_phi(acc, vec![(start, entry), (next, body)]);
        s.m.set_phi(n, vec![(zero, entry), (n1, body)]);
        s.b = exit;
        let weight = s.saturate(c);
        let r = s.legacy_mul(next, weight);
        s.store(r)
    }

    #[test]
    fn a_join_that_keeps_growing_is_widened_to_unbounded() {
        assert_kept(doubling_loop, &[1.0, 0.0]);
    }

    fn capped_input() -> Module {
        let mut s = Shader::new();
        let (a, c) = (s.input_bits(0), s.input(1));
        let cap = s.k(65000.0);
        let capped = s.fmin(cap, a);
        let weight = s.saturate(c);
        let r = s.legacy_mul(capped, weight);
        s.store(r)
    }

    #[test]
    fn a_min_with_a_constant_bounds_only_the_top() {
        assert_kept(capped_input, &[f32::NEG_INFINITY, 0.0]);
    }

    fn texture_read() -> Module {
        let mut s = Shader::new();
        let (t, c) = (s.texel(0), s.input(1));
        let weight = s.saturate(c);
        let r = s.legacy_mul(t, weight);
        s.store(r)
    }

    #[test]
    fn a_texel_of_an_unknown_format_is_unbounded() {
        assert_kept(texture_read, &[f32::INFINITY, 0.0]);
    }

    fn clamped_operands() -> Module {
        let mut s = Shader::new();
        let (a, b) = (s.input(0), s.input(1));
        let (four, one, lo, hi) = (s.k(4.0), s.k(1.0), s.k(-8.0), s.k(8.0));
        let sa = s.saturate(a);
        let scaled = s.bin(Bin::Mul, sa, four);
        let x = s.bin(Bin::Add, scaled, one);
        let floor = s.fmax(b, lo);
        let y = s.fmin(floor, hi);
        let r = s.legacy_mul(x, y);
        s.store(r)
    }

    #[test]
    fn sound_mode_strips_a_guard_over_clamped_operands() {
        let inf = f32::INFINITY;
        assert_stripped(
            clamped_operands,
            &[
                &[0.5, 3.0],
                &[f32::NAN, inf],
                &[inf, -inf],
                &[2.0, 0.0],
                &[-3.0, f32::NAN],
                &[1e30, -1e30],
            ],
        );
    }

    fn bounded_loop() -> Module {
        let mut s = Shader::new();
        let (a, c) = (s.input(0), s.input(1));
        let start = s.saturate(a);
        let (entry, body, exit) = (s.b, s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::Br(body));
        s.b = body;
        let acc = s.m.phi(body, s.f32t);
        let n = s.m.phi(body, s.i32t);
        let (half, quarter) = (s.k(0.5), s.k(0.25));
        let decayed = s.bin(Bin::Mul, acc, half);
        let fed = s.bin(Bin::Add, decayed, quarter);
        let next = s.saturate(fed);
        let one = s.m.i32(1);
        let n1 = s.bin(Bin::Add, n, one);
        let limit = s.m.i32(20);
        let more = s.m.cmp(body, pred::SLT, n1, limit);
        s.m.terminate(body, Term::CondBr(more, body, exit));
        let zero = s.m.i32(0);
        s.m.set_phi(acc, vec![(start, entry), (next, body)]);
        s.m.set_phi(n, vec![(zero, entry), (n1, body)]);
        s.b = exit;
        let lo = s.k(-2.0);
        let floor = s.fmax(c, lo);
        let weight = s.fmin(floor, half);
        let r = s.legacy_mul(next, weight);
        s.store(r)
    }

    #[test]
    fn sound_mode_strips_a_guard_over_a_join_that_settles() {
        let inf = f32::INFINITY;
        assert_stripped(
            bounded_loop,
            &[&[0.3, 0.4], &[inf, -inf], &[f32::NAN, inf], &[-1.0, 0.0]],
        );
    }
}
