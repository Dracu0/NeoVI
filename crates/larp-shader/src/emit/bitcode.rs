//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

mod lds_preload;
mod load_vec;
pub mod loops;
mod mesh_fold;
pub mod opt;
mod pairs;
mod reuse;
mod structural;
mod uniform_analysis;
mod uniformity;

/// Fast, deterministic non-cryptographic hasher (FxHash) for internal lookup
/// tables that are never iterated (so output ordering never depends on hashes).
#[derive(Default)]
pub(super) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    pub(super) fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

pub(super) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Double,
    Half,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Vector(u32, Ty),
    Func(Ty, Vec<Ty>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LdsState {
    Absent,
    Valid { global: V, dwords: u32 },
    Unsupported,
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
    /// Internal and written: a per-invocation variable (`init` is undef).
    private: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Half(u16),
    Float(u32),
    Undef,
    Aggregate(std::sync::Arc<[u32]>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
    /// Never fused or given `fast` flags.
    #[allow(dead_code)]
    ExactAdd = 16,
    #[allow(dead_code)]
    ExactMul = 18,
}

impl Bin {
    fn code(self) -> u64 {
        match self {
            Bin::ExactAdd => Bin::Add as u64,
            Bin::ExactMul => Bin::Mul as u64,
            op => op as u64,
        }
    }
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    #[allow(dead_code)]
    FpTrunc = 7,
    #[allow(dead_code)]
    FpExt = 8,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // FALSE and TRUE are not emitted: WARP removes its device on them (and
    // DXC folds them away), so constant compares lower as constants.
    #[allow(dead_code)]
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    #[allow(dead_code)]
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// One Wave64-on-Wave32 LDS half-wave exchange site, emitted by
/// `exchange_halves` (`pairs = 1`, 1 store) or `exchange_halves_2` (`pairs = 2`, 2 stores).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExchangeSite {
    pub block: usize,
    pub bank_add: u32,
    pub stores: [u32; 2],
    pub store_count: u8,
    pub raw_sync: u32,
    pub trailing_sync: u32,
    pub pairs: u8,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

/// Memoized float-fact cache scoped to a read-only query or region between IR
/// mutations (call [`Self::clear`] after mutating any instruction op).
#[derive(Default)]
pub(crate) struct FloatFacts {
    nonneg: FxHashMap<(u32, u32), bool>,
    nonpos: FxHashMap<(u32, u32), bool>,
    bounds: FxHashMap<(u32, u32), Option<(f32, f32)>>,
    min_pos: FxHashMap<(u32, u32), Option<f32>>,
    nonzero: FxHashMap<(u32, u32), bool>,
}

impl FloatFacts {
    #[allow(dead_code)]
    pub(crate) fn clear(&mut self) {
        self.nonneg.clear();
        self.nonpos.clear();
        self.bounds.clear();
        self.min_pos.clear();
        self.nonzero.clear();
    }
}

fn f64_to_f32_down(x: f64) -> f32 {
    if !x.is_finite() {
        return x as f32;
    }
    let r = x as f32;
    if !r.is_finite() {
        return if x < 0.0 { f32::NEG_INFINITY } else { f32::MAX };
    }
    let r = if (r as f64) > x { r.next_down() } else { r };
    // Under FTZ a positive subnormal may flush to +0.0.
    if r > 0.0 && r < f32::MIN_POSITIVE { 0.0 } else { r }
}

fn f64_to_f32_up(x: f64) -> f32 {
    if !x.is_finite() {
        return x as f32;
    }
    let r = x as f32;
    if !r.is_finite() {
        return if x > 0.0 { f32::INFINITY } else { f32::MIN };
    }
    let r = if (r as f64) < x { r.next_up() } else { r };
    // Under FTZ a negative subnormal may flush to -0.0.
    if r < 0.0 && r > -f32::MIN_POSITIVE { 0.0 } else { r }
}

fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

fn sum_down_f32(a: f64, b: f64) -> f32 {
    let (s, e) = two_sum_f64(a, b);
    let s = if e < 0.0 { s.next_down() } else { s };
    f64_to_f32_down(s)
}

fn sum_up_f32(a: f64, b: f64) -> f32 {
    let (s, e) = two_sum_f64(a, b);
    let s = if e > 0.0 { s.next_up() } else { s };
    f64_to_f32_up(s)
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    /// Cached primitive type ids, populated on first insertion so `types` order
    /// is unchanged while hot queries (`i32`, `bool`, `void`, `f32`) avoid hashing.
    ty_void: Option<Ty>,
    ty_i1: Option<Ty>,
    ty_i8: Option<Ty>,
    ty_i32: Option<Ty>,
    ty_f32: Option<Ty>,
    /// Whether the module declares SM 6.2 native 16-bit types (`i8:8-i16:16-f16:16`
    /// data layout; ported from `larpcity/larp#3656` / `Revive 91cf2aa`).
    pub(crate) native_low_precision: bool,
    consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    fast_fp: bool,
    keep_first_lane: bool,
    keep_non_uniform: bool,
    /// Output signature IDs whose arithmetic must stay strictly IEEE-exact
    /// (`SV_Position`, `SV_Depth*`, `SV_ClipDistance`, `SV_CullDistance`) so
    /// depth prepass and G-buffer passes match bit-for-bit (`DepthFunc = EQUAL`).
    strict_outputs: Vec<u32>,
    /// Allows contracting single-use same-block non-strict `fmul + fadd` into
    /// `dx.op.tertiary.f32(FMad)` during optimisation (enabled by `Shader::finish`).
    allow_fmad_contract: bool,
    /// Pixel blocks where the lowerer proved the quad executes together.
    whole_quad: HashSet<usize>,
    /// A pixel program ([`Self::set_pixel_stage`]): what the passes of
    /// `LARP_GFX_REG_OPT` are for.
    pixel_stage: bool,
    /// `LARP_ABI_WIDE_LOADS` and `LARP_GFX_REG_OPT` as this module takes
    /// them (`None`: as the environment says); tests set both ways.
    abi_wide: Option<bool>,
    gfx_reg: Option<bool>,
    /// `LARP_WAVE_UNIFORM_OPT` as this module takes it, and whether the
    /// host is NVIDIA's for it (`None`: as the process says).
    wave_uniform: Option<(bool, bool)>,
    /// The values the program's float class checks test
    /// ([`Self::note_class_input`]): a check on the bits is integer code, which
    /// [`Self::strict_fp_insts`] does not see.
    class_inputs: Vec<V>,
    pub(crate) legacy_mul_sites: crate::det::HashSet<u32>,
    /// `Bin::Add` instruction ids emitted by console `v_mad_legacy_f32` /
    /// `v_mac_legacy_f32`, eligible for Bitwuzla-verified `FMad` contraction.
    pub(crate) legacy_mad_sites: Vec<(u32, u32)>,
    /// `Select` instruction ids emitted by `Lower::legacy_mul` eligible for post-FACTS
    /// elimination in `Module::simplify_legacy_mul_guards`.
    legacy_mul_guards: Vec<u32>,
    /// `Bin::Add` instruction ids emitted by `v_mad_legacy_f32`/`v_mac_legacy_f32` eligible
    /// for post-guard `FMad` fusion in `Module::fuse_fmad_candidates`.
    fmad_candidates: Vec<u32>,
    /// Synthetic `LOOP_LIMIT` compare instruction ids eligible for `Module::strip_bounded_loop_guards`.
    loop_limit_guards: Vec<u32>,
    /// Allows byte-loop stripping when exact mesh counts are active.
    allow_byte_loop: bool,
    /// Before CSE, direct t252 projections keyed by original base and byte displacement.
    table_words: Vec<(usize, V, u32, V)>,
    /// Set only for an all-lane, exact count plan with real count operands.
    pub(crate) exact_mesh_counts: bool,
    /// Optional live-in dword budget for a profiled cliff.
    cliff_cap: Option<usize>,
    /// Whether `Rule::LanePairs` pairing was applied to this module.
    pub(crate) lane_pairs: bool,
}

impl Module {
    pub(crate) fn mark_legacy_mad_site(&mut self, add: V, prod: V) {
        let V::Inst(add_i) = add else { return };
        let V::Inst(mut prod_i) = prod else { return };
        for _ in 0..4 {
            match self.insts[prod_i as usize].op {
                Op::Bin(Bin::Mul, _, _) => {
                    self.legacy_mad_sites.push((add_i, prod_i));
                    return;
                }
                Op::Select(_, a, b) => {
                    if let V::Inst(bi) = b
                        && matches!(self.insts[bi as usize].op, Op::Bin(Bin::Mul, _, _) | Op::Select(..))
                    {
                        prod_i = bi;
                    } else if let V::Inst(ai) = a
                        && matches!(self.insts[ai as usize].op, Op::Bin(Bin::Mul, _, _) | Op::Select(..))
                    {
                        prod_i = ai;
                    } else {
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    pub(crate) fn mark_legacy_mul_guard(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.legacy_mul_guards.push(i);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn mark_fmad_candidate(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.fmad_candidates.push(i);
        }
    }

    pub(crate) fn resolve_lds_state(&self) -> LdsState {
        let mut found: Option<(u32, u32)> = None;
        for (idx, g) in self.globals.iter().enumerate() {
            if g.space != 3 {
                continue;
            }
            if found.is_some() || g.init.is_some() || g.name != "lds" {
                return LdsState::Unsupported;
            }
            let TypeDef::Array(len, elem_ty) = self.types[g.ty.0 as usize] else {
                return LdsState::Unsupported;
            };
            if len == 0 || self.types[elem_ty.0 as usize] != TypeDef::Int(32) {
                return LdsState::Unsupported;
            }
            if !matches!(self.types[g.ptr.0 as usize], TypeDef::Ptr(ty, 3) if ty == g.ty) {
                return LdsState::Unsupported;
            }
            found = Some((idx as u32, len));
        }
        match found {
            None => LdsState::Absent,
            Some((idx, dwords)) => LdsState::Valid {
                global: V::Global(idx),
                dwords,
            },
        }
    }

    pub(crate) fn mark_loop_limit_guard(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.loop_limit_guards.push(i);
        }
    }
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = Ty(self.types.len() as u32);
        match def {
            TypeDef::Void => self.ty_void = Some(t),
            TypeDef::Int(1) => self.ty_i1 = Some(t),
            TypeDef::Int(8) => self.ty_i8 = Some(t),
            TypeDef::Int(32) => self.ty_i32 = Some(t),
            TypeDef::Float => self.ty_f32 = Some(t),
            _ => {}
        }
        self.types.push(def.clone());
        self.type_ids.insert(def, t.0);
        t
    }

    pub fn void(&mut self) -> Ty {
        if let Some(t) = self.ty_void {
            return t;
        }
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        match bits {
            1 => {
                if let Some(t) = self.ty_i1 {
                    return t;
                }
            }
            8 => {
                if let Some(t) = self.ty_i8 {
                    return t;
                }
            }
            32 => {
                if let Some(t) = self.ty_i32 {
                    return t;
                }
            }
            _ => {}
        }
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        if let Some(t) = self.ty_f32 {
            return t;
        }
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn vector(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Vector(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn f16(&mut self, bits: u16) -> V {
        let t = self.half();
        self.constant(t, Const::Half(bits))
    }
    pub(crate) fn half_bits(&self, v: V) -> Option<u16> {
        let V::Const(c) = v else { return None };
        match self.consts[c as usize].1 {
            Const::Half(bits) => Some(bits),
            _ => None,
        }
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids: std::sync::Arc<[u32]> = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// Rewrite pixel signature IDs before metadata and PSV0 are emitted.
    /// Keep the original row, column and vertex operands of each read.
    pub(super) fn remap_pixel_inputs(&mut self, map: &[(u32, u8)]) -> Option<()> {
        for i in 0..self.insts.len() {
            let Op::Call(f, args) = &self.insts[i].op else { continue };
            let name = &self.funcs[*f as usize].name;
            if !name.starts_with("dx.op.loadInput.") && !name.starts_with("dx.op.attributeAtVertex.") {
                continue;
            }
            let old = usize::try_from(self.int_value(*args.get(1)?)?).ok()?;
            let col = u8::try_from(self.int_value(*args.get(3)?)?).ok()?;
            let &(id, width) = map.get(old)?;
            if col >= width {
                return None;
            }
            let value = self.i32(id);
            if let Op::Call(_, args) = &mut self.insts[i].op {
                args[1] = value;
            }
        }
        Some(())
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The value of an f32 constant; `None` for anything else.
    pub fn f32_value(&self, v: V) -> Option<f32> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(f32::from_bits(bits)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The value of an f32 constant (unwrapping `bitcast` from `i32`); `None` for anything else.
    pub fn float_k(&self, mut v: V) -> Option<f32> {
        loop {
            match v {
                V::Const(i) => {
                    return match self.consts[i as usize].1 {
                        Const::Float(bits) => Some(f32::from_bits(bits)),
                        Const::Int(bits)
                            if matches!(self.types[self.consts[i as usize].0.0 as usize], TypeDef::Int(32)) =>
                        {
                            Some(f32::from_bits(bits as u32))
                        }
                        _ => None,
                    };
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Cast(Cast::Bitcast, inner) => v = inner,
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    /// Enables LLVM/DXIL `fast` math flags on non-position/non-depth f32 binary
    /// instructions and fast-math algebraic folding in [`Module::optimise`].
    pub fn set_fast_fp(&mut self, on: bool) {
        self.fast_fp = on;
    }

    /// Marks output signature IDs whose backward dataflow cone must stay
    /// strictly IEEE-exact (no LLVM `fast` flags and no `FMad` contraction).
    pub fn set_strict_outputs(&mut self, ids: Vec<u32>) {
        self.strict_outputs = ids;
    }

    pub(crate) fn set_keep_first_lane(&mut self, on: bool) {
        self.keep_first_lane = on;
    }

    pub(crate) fn set_keep_non_uniform(&mut self, on: bool) {
        self.keep_non_uniform = on;
    }

    /// `v` is tested by a float class check of the program.
    pub fn note_class_input(&mut self, v: V) {
        self.class_inputs.push(v);
    }

    /// Walks `Op::Gep` chains to find the base `Global` index, if statically known.
    fn root_global(&self, mut ptr: V) -> Option<u32> {
        let mut steps = 0usize;
        while let V::Inst(idx) = ptr {
            if steps >= self.insts.len() {
                return None;
            }
            steps += 1;
            match self.insts[idx as usize].op {
                Op::Gep(_, base, _) => ptr = base,
                _ => return None,
            }
        }
        match ptr {
            V::Global(g) => Some(g),
            _ => None,
        }
    }

    /// Seeds store values that may alias a load from `ptr` into `cone`/`work`.
    /// Constant tables (`!g.private && g.init.is_some()`) are skipped; resolvable
    /// globals only pull matching stores plus unresolvable stores; unresolvable
    /// loads fall back to all remaining stores.
    fn seed_stores_for_load(
        &self,
        ptr: V,
        stores: &mut Option<StoreIndex>,
        cone: &mut [bool],
        work: &mut Vec<u32>,
    ) {
        let mark = |v: V, cone: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !cone[idx as usize]
            {
                cone[idx as usize] = true;
                work.push(idx);
            }
        };
        let target = self.root_global(ptr);
        if let Some(g) = target {
            let glob = &self.globals[g as usize];
            if !glob.private && glob.init.is_some() {
                return;
            }
        }
        let idx = stores.get_or_insert_with(|| {
            let mut idx = StoreIndex {
                seeded_globals: vec![false; self.globals.len()],
                ..StoreIndex::default()
            };
            for blk in &self.blocks {
                for &s in &blk.body {
                    if let Op::Store(dst, val) = self.insts[s as usize].op {
                        match self.root_global(dst) {
                            Some(g) => idx.by_global.entry(g).or_default().push(val),
                            None => idx.unknown.push(val),
                        }
                    }
                }
            }
            if idx.by_global.is_empty() && idx.unknown.is_empty() {
                idx.seeded_all = true;
            }
            idx
        });
        if idx.seeded_all {
            return;
        }
        match target {
            Some(g) => {
                if let Some(seeded) = idx.seeded_globals.get_mut(g as usize)
                    && !*seeded
                {
                    *seeded = true;
                    if let Some(vals) = idx.by_global.get(&g) {
                        for &val in vals {
                            mark(val, cone, work);
                        }
                    }
                    if !idx.seeded_unknown {
                        idx.seeded_unknown = true;
                        for &val in &idx.unknown {
                            mark(val, cone, work);
                        }
                    }
                }
            }
            None => {
                idx.seeded_all = true;
                for (&g, vals) in &idx.by_global {
                    if !idx.seeded_globals.get(g as usize).copied().unwrap_or(false) {
                        for &val in vals {
                            mark(val, cone, work);
                        }
                    }
                }
                if !idx.seeded_unknown {
                    idx.seeded_unknown = true;
                    for &val in &idx.unknown {
                        mark(val, cone, work);
                    }
                }
            }
        }
    }

    /// Marks in `cone` every instruction `seeds` are computed from, through
    /// joins, and through potentially aliasing stores once a load is among them
    /// (as [`Self::strict_fp_insts`] follows its seeds).
    pub(super) fn backward_cone(&self, seeds: &[V], cone: &mut [bool]) {
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, cone: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !cone[idx as usize]
            {
                cone[idx as usize] = true;
                work.push(idx);
            }
        };
        for &v in seeds {
            mark(v, cone, &mut work);
        }
        let mut stores = None;
        while let Some(i) = work.pop() {
            if let Op::Load(ptr) = self.insts[i as usize].op {
                self.seed_stores_for_load(ptr, &mut stores, cone, &mut work);
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(v, cone, &mut work);
            });
        }
    }

    /// Enables safe non-strict `fmul + fadd -> FMad` contraction in
    /// [`Module::optimise`] (always skipping [`Self::strict_fp_insts`]).
    pub fn set_allow_fmad_contract(&mut self, on: bool) {
        self.allow_fmad_contract = on;
    }

    pub fn set_pixel_stage(&mut self) {
        self.pixel_stage = true;
    }

    #[cfg(test)]
    pub(crate) fn set_abi_wide(&mut self, on: bool) {
        self.abi_wide = Some(on);
    }

    #[cfg(test)]
    pub(crate) fn set_gfx_reg(&mut self, on: bool) {
        self.gfx_reg = Some(on);
    }

    #[cfg(test)]
    pub(crate) fn set_wave_uniform(&mut self, on: bool, nvidia: bool) {
        self.wave_uniform = Some((on, nvidia));
    }

    fn is_nonneg_prod_not_nan_cached(
        &self,
        a: V,
        b: V,
        depth: u32,
        facts: &mut FloatFacts,
    ) -> bool {
        if a == b && self.is_provably_finite_cached(a, depth, facts) {
            return true;
        }
        let a_pos = self.f32_value(a).is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE);
        let b_pos = self.f32_value(b).is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE);
        if !self.is_nonneg_not_nan_cached(a, depth, facts)
            || !self.is_nonneg_not_nan_cached(b, depth, facts)
        {
            return false;
        }
        a_pos
            || b_pos
            || (self.is_provably_finite_cached(a, depth, facts)
                && self.is_provably_finite_cached(b, depth, facts))
    }

    /// Proves `v >= 0.0` (possibly `+Inf`, never negative and never `NaN`).
    pub(crate) fn is_nonneg_not_nan(&self, v: V, depth: u32) -> bool {
        let mut facts = FloatFacts::default();
        self.is_nonneg_not_nan_cached(v, depth, &mut facts)
    }

    pub(crate) fn is_nonneg_not_nan_cached(
        &self,
        v: V,
        depth: u32,
        facts: &mut FloatFacts,
    ) -> bool {
        if let Some(x) = self.f32_value(v) {
            return x.is_finite() && x >= 0.0;
        }
        let V::Inst(idx) = v else { return false };
        let Some(next) = depth.checked_sub(1) else { return false };
        if let Some(&hit) = facts.nonneg.get(&(idx, depth)) {
            return hit;
        }
        let inst = &self.insts[idx as usize];
        let res = match &inst.op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Bin(Bin::Mul, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                self.is_nonneg_prod_not_nan_cached(*a, *b, next, facts)
            }
            Op::Bin(Bin::Add, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                self.is_nonneg_not_nan_cached(*a, next, facts)
                    && self.is_nonneg_not_nan_cached(*b, next, facts)
            }
            Op::Select(_, t, f) => {
                self.is_nonneg_not_nan_cached(*t, next, facts)
                    && self.is_nonneg_not_nan_cached(*f, next, facts)
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                match (name, args.first().and_then(|&op| self.int_value(op))) {
                    ("dx.op.unary.f32", Some(7)) => true,
                    ("dx.op.unary.f32", Some(6 | 21 | 22)) => {
                        args.get(1)
                            .is_some_and(|&a| self.is_provably_finite_cached(a, next, facts))
                    }
                    ("dx.op.unary.f32", Some(24 | 25)) => {
                        args.get(1)
                            .is_some_and(|&a| self.is_nonneg_not_nan_cached(a, next, facts))
                    }
                    ("dx.op.binary.f32", Some(35)) => {
                        args.get(1)
                            .is_some_and(|&a| self.is_nonneg_not_nan_cached(a, next, facts))
                            || args
                                .get(2)
                                .is_some_and(|&b| self.is_nonneg_not_nan_cached(b, next, facts))
                    }
                    ("dx.op.tertiary.f32", Some(46)) => {
                        if let [_, a, b, c] = args.as_slice() {
                            self.is_nonneg_prod_not_nan_cached(*a, *b, next, facts)
                                && self.is_nonneg_not_nan_cached(*c, next, facts)
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }
            _ => false,
        };
        facts.nonneg.insert((idx, depth), res);
        res
    }

    /// Proves `v <= 0.0` (possibly `-Inf`, never positive and never `NaN`).
    pub(crate) fn is_nonpos_not_nan(&self, v: V, depth: u32) -> bool {
        let mut facts = FloatFacts::default();
        self.is_nonpos_not_nan_cached(v, depth, &mut facts)
    }

    pub(crate) fn is_nonpos_not_nan_cached(
        &self,
        v: V,
        depth: u32,
        facts: &mut FloatFacts,
    ) -> bool {
        if let Some(x) = self.f32_value(v) {
            return x.is_finite() && x <= 0.0;
        }
        let V::Inst(idx) = v else { return false };
        let Some(next) = depth.checked_sub(1) else { return false };
        if let Some(&hit) = facts.nonpos.get(&(idx, depth)) {
            return hit;
        }
        let inst = &self.insts[idx as usize];
        let res = match &inst.op {
            Op::Bin(Bin::Sub, a, b)
                if matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                    && self.f32_value(*a) == Some(0.0) =>
            {
                self.is_nonneg_not_nan_cached(*b, next, facts)
            }
            Op::Bin(Bin::Mul, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                (self.f32_value(*a).is_some_and(|k| {
                    k.is_finite()
                        && (k <= -f32::MIN_POSITIVE
                            || (k <= 0.0 && self.is_provably_finite_cached(*b, next, facts)))
                }) && self.is_nonneg_not_nan_cached(*b, next, facts))
                    || (self.f32_value(*b).is_some_and(|k| {
                        k.is_finite()
                            && (k <= -f32::MIN_POSITIVE
                                || (k <= 0.0 && self.is_provably_finite_cached(*a, next, facts)))
                    }) && self.is_nonneg_not_nan_cached(*a, next, facts))
            }
            Op::Select(_, t, f) => {
                self.is_nonpos_not_nan_cached(*t, next, facts)
                    && self.is_nonpos_not_nan_cached(*f, next, facts)
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.f32"
                    && args.first().and_then(|&op| self.int_value(op)) == Some(36) =>
            {
                args.get(1)
                    .is_some_and(|&a| self.is_nonpos_not_nan_cached(a, next, facts))
                    || args
                        .get(2)
                        .is_some_and(|&b| self.is_nonpos_not_nan_cached(b, next, facts))
            }
            _ => false,
        };
        facts.nonpos.insert((idx, depth), res);
        res
    }

    /// Conservative guaranteed-finite interval `[lo, hi]` (`lo <= hi`, no NaN,
    /// no ±Inf) for f32 SSA value `v`, rounded outwardly in `f64` and accounting
    /// for FTZ and fused/unfused `FMad`.
    pub(crate) fn float_bounds(&self, v: V, depth: u32) -> Option<(f32, f32)> {
        let mut facts = FloatFacts::default();
        self.float_bounds_cached(v, depth, &mut facts)
    }

    pub(crate) fn float_bounds_cached(
        &self,
        v: V,
        depth: u32,
        facts: &mut FloatFacts,
    ) -> Option<(f32, f32)> {
        if let Some(x) = self.f32_value(v) {
            if !x.is_finite() {
                return None;
            }
            return if x > 0.0 && x < f32::MIN_POSITIVE {
                Some((0.0, x))
            } else if x < 0.0 && x > -f32::MIN_POSITIVE {
                Some((x, 0.0))
            } else {
                Some((x, x))
            };
        }
        let V::Inst(idx) = v else { return None };
        let next = depth.checked_sub(1)?;
        if let Some(&hit) = facts.bounds.get(&(idx, depth)) {
            return hit;
        }
        let inst = &self.insts[idx as usize];
        let mul_iv = |l1: f32, h1: f32, l2: f32, h2: f32| -> Option<(f32, f32)> {
            let p = [
                (l1 as f64) * (l2 as f64),
                (l1 as f64) * (h2 as f64),
                (h1 as f64) * (l2 as f64),
                (h1 as f64) * (h2 as f64),
            ];
            let lo = f64_to_f32_down(p.iter().copied().fold(f64::INFINITY, f64::min));
            let hi = f64_to_f32_up(p.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            (lo.is_finite() && hi.is_finite() && lo <= hi).then_some((lo, hi))
        };
        let sq_iv = |l: f32, h: f32| -> Option<(f32, f32)> {
            let a = (l as f64) * (l as f64);
            let b = (h as f64) * (h as f64);
            let lo = if l <= 0.0 && h >= 0.0 {
                0.0
            } else {
                f64_to_f32_down(a.min(b))
            };
            let hi = f64_to_f32_up(a.max(b));
            (lo.is_finite() && hi.is_finite() && lo <= hi).then_some((lo, hi))
        };
        let res = (|| match &inst.op {
            Op::Bin(Bin::Add, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                let (l1, h1) = self.float_bounds_cached(*a, next, facts)?;
                let (l2, h2) = self.float_bounds_cached(*b, next, facts)?;
                let lo = sum_down_f32(l1 as f64, l2 as f64);
                let hi = sum_up_f32(h1 as f64, h2 as f64);
                (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
            }
            Op::Bin(Bin::Sub, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                let (l1, h1) = self.float_bounds_cached(*a, next, facts)?;
                let (l2, h2) = self.float_bounds_cached(*b, next, facts)?;
                let lo = sum_down_f32(l1 as f64, -(h2 as f64));
                let hi = sum_up_f32(h1 as f64, -(l2 as f64));
                (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
            }
            Op::Bin(Bin::Mul, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                if a == b {
                    let (l, h) = self.float_bounds_cached(*a, next, facts)?;
                    sq_iv(l, h)
                } else {
                    let (l1, h1) = self.float_bounds_cached(*a, next, facts)?;
                    let (l2, h2) = self.float_bounds_cached(*b, next, facts)?;
                    mul_iv(l1, h1, l2, h2)
                }
            }
            Op::Cast(Cast::UiToFp, x) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                let TypeDef::Int(bits) = self.types[self.type_of(*x).0 as usize] else {
                    return None;
                };
                if bits == 0 || bits > 32 {
                    return None;
                }
                let hi = if bits == 32 { 4_294_967_296.0f32 } else { ((1u64 << bits) - 1) as f32 };
                let lo = if let V::Inst(xi) = *x
                    && let Op::Bin(Bin::Or, oa, ob) = self.insts[xi as usize].op
                    && (self.int_k(oa).is_some_and(|(_, k)| k != 0)
                        || self.int_k(ob).is_some_and(|(_, k)| k != 0))
                {
                    1.0f32
                } else {
                    0.0f32
                };
                Some((lo, hi))
            }
            Op::Cast(Cast::SiToFp, x) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                let TypeDef::Int(bits) = self.types[self.type_of(*x).0 as usize] else {
                    return None;
                };
                if bits == 0 || bits > 32 {
                    return None;
                }
                let hi = if bits == 32 { 2_147_483_648.0f32 } else { (1u64 << (bits - 1)) as f32 };
                Some((-hi, hi))
            }
            Op::Select(_, t, f) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                let (l1, h1) = self.float_bounds_cached(*t, next, facts)?;
                let (l2, h2) = self.float_bounds_cached(*f, next, facts)?;
                Some((l1.min(l2), h1.max(h2)))
            }
            Op::Phi(arms)
                if matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                    && !arms.is_empty()
                    && arms.len() <= 4 =>
            {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &(a, _) in arms {
                    let (al, ah) = self.float_bounds_cached(a, next, facts)?;
                    lo = lo.min(al);
                    hi = hi.max(ah);
                }
                (lo.is_finite() && hi.is_finite() && lo <= hi).then_some((lo, hi))
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                match (name, args.first().and_then(|&op| self.int_value(op))) {
                    ("dx.op.unary.f32", Some(7)) => Some((0.0, 1.0)),
                    ("dx.op.unary.f32", Some(6)) => {
                        let (l, h) = self.float_bounds_cached(*args.get(1)?, next, facts)?;
                        let lo = if l <= 0.0 && h >= 0.0 { 0.0 } else { l.abs().min(h.abs()) };
                        Some((lo, l.abs().max(h.abs())))
                    }
                    ("dx.op.unary.f32", Some(12 | 13)) => {
                        let _ = self.float_bounds_cached(*args.get(1)?, next, facts)?;
                        Some((-1.0, 1.0))
                    }
                    ("dx.op.unary.f32", Some(21)) => {
                        let (l, h) = self.float_bounds_cached(*args.get(1)?, next, facts)?;
                        if h <= 120.0 {
                            let lo = if l < -150.0 {
                                0.0
                            } else {
                                let ld = (l as f64).exp2();
                                f64_to_f32_down(ld.next_down().max(0.0))
                            };
                            let hi = f64_to_f32_up((h as f64).exp2().next_up());
                            (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
                        } else {
                            None
                        }
                    }
                    ("dx.op.unary.f32", Some(24)) => {
                        let (l, h) = self.float_bounds_cached(*args.get(1)?, next, facts)?;
                        if l < 0.0 {
                            return None;
                        }
                        let ld = l as f64;
                        let hd = h as f64;
                        let mut ls = ld.sqrt();
                        if ls * ls > ld {
                            ls = ls.next_down();
                        }
                        let mut hs = hd.sqrt();
                        if hs * hs < hd {
                            hs = hs.next_up();
                        }
                        Some((f64_to_f32_down(ls), f64_to_f32_up(hs)))
                    }
                    ("dx.op.binary.f32", Some(35)) => {
                        let (l1, h1) = self.float_bounds_cached(*args.get(1)?, next, facts)?;
                        let (l2, h2) = self.float_bounds_cached(*args.get(2)?, next, facts)?;
                        Some((l1.max(l2), h1.max(h2)))
                    }
                    ("dx.op.binary.f32", Some(36)) => {
                        let (l1, h1) = self.float_bounds_cached(*args.get(1)?, next, facts)?;
                        let (l2, h2) = self.float_bounds_cached(*args.get(2)?, next, facts)?;
                        Some((l1.min(l2), h1.min(h2)))
                    }
                    ("dx.op.tertiary.f32", Some(46)) => {
                        let [_, a, b, c] = args.as_slice() else { return None };
                        let (cl, ch) = self.float_bounds_cached(*c, next, facts)?;
                        let (lo, hi) = if a == b {
                            let (l, h) = self.float_bounds_cached(*a, next, facts)?;
                            let (pl, ph) = sq_iv(l, h)?;
                            (
                                sum_down_f32(pl as f64, cl as f64),
                                sum_up_f32(ph as f64, ch as f64),
                            )
                        } else {
                            let (l1, h1) = self.float_bounds_cached(*a, next, facts)?;
                            let (l2, h2) = self.float_bounds_cached(*b, next, facts)?;
                            let corners = [(l1, l2), (l1, h2), (h1, l2), (h1, h2)];
                            let mut lo = f32::INFINITY;
                            let mut hi = f32::NEG_INFINITY;
                            for (x, y) in corners {
                                let (xf, yf) = (x as f64, y as f64);
                                let p = xf * yf;
                                let (pl, ph) = (f64_to_f32_down(p), f64_to_f32_up(p));
                                if !pl.is_finite() || !ph.is_finite() {
                                    return None;
                                }
                                let fused_lo = {
                                    let f = xf.mul_add(yf, cl as f64);
                                    let (_, e) = two_sum_f64(p, cl as f64);
                                    f64_to_f32_down(if e < 0.0 { f.next_down() } else { f })
                                };
                                let fused_hi = {
                                    let f = xf.mul_add(yf, ch as f64);
                                    let (_, e) = two_sum_f64(p, ch as f64);
                                    f64_to_f32_up(if e > 0.0 { f.next_up() } else { f })
                                };
                                lo = lo.min(fused_lo.min(sum_down_f32(pl as f64, cl as f64)));
                                hi = hi.max(fused_hi.max(sum_up_f32(ph as f64, ch as f64)));
                            }
                            (lo, hi)
                        };
                        (lo.is_finite() && hi.is_finite() && lo <= hi).then_some((lo, hi))
                    }
                    _ => None,
                }
            }
            _ => None,
        })();
        facts.bounds.insert((idx, depth), res);
        res
    }

    /// Conservatively proves f32 SSA value `v` is strictly finite (never `NaN`
    /// and never `±Inf`). Returns `false` for `depth == 0`, loads, inputs,
    /// unknown ops, `Frac`, and unchecked overflow.
    pub(crate) fn is_provably_finite(&self, v: V, depth: u32) -> bool {
        let mut facts = FloatFacts::default();
        self.is_provably_finite_cached(v, depth, &mut facts)
    }

    pub(crate) fn is_provably_finite_cached(
        &self,
        v: V,
        depth: u32,
        facts: &mut FloatFacts,
    ) -> bool {
        depth > 0 && self.float_bounds_cached(v, depth, facts).is_some()
    }

    /// Proves float `v` is strictly positive and normal (`>= eps >= f32::MIN_POSITIVE`,
    /// never `0.0`, subnormal-flushed, negative, or `NaN`) for every possible input.
    pub(crate) fn min_positive_bound(&self, v: V, depth: u32) -> Option<f32> {
        let mut facts = FloatFacts::default();
        self.min_positive_bound_cached(v, depth, &mut facts)
    }

    pub(crate) fn min_positive_bound_cached(
        &self,
        v: V,
        depth: u32,
        facts: &mut FloatFacts,
    ) -> Option<f32> {
        if let Some(x) = self.f32_value(v) {
            return (x.is_finite() && x >= f32::MIN_POSITIVE).then_some(x);
        }
        let V::Inst(idx) = v else { return None };
        let next = depth.checked_sub(1)?;
        if let Some(&hit) = facts.min_pos.get(&(idx, depth)) {
            return hit;
        }
        let inst = &self.insts[idx as usize];
        let mut res = None;
        match &inst.op {
            Op::Bin(Bin::Add, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) => {
                if let Some(e) = self.min_positive_bound_cached(*a, next, facts)
                    && self.is_nonneg_not_nan_cached(*b, next, facts)
                {
                    res = Some(e);
                } else if let Some(e) = self.min_positive_bound_cached(*b, next, facts)
                    && self.is_nonneg_not_nan_cached(*a, next, facts)
                {
                    res = Some(e);
                }
            }
            Op::Select(_, t, f) => {
                if let (Some(a), Some(b)) = (
                    self.min_positive_bound_cached(*t, next, facts),
                    self.min_positive_bound_cached(*f, next, facts),
                ) {
                    res = Some(a.min(b));
                }
            }
            Op::Phi(arms) if !arms.is_empty() && arms.len() <= 4 => {
                let mut best = f32::INFINITY;
                let mut ok = true;
                for &(a, _) in arms {
                    if let Some(e) = self.min_positive_bound_cached(a, next, facts) {
                        best = best.min(e);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && best.is_finite() && best >= f32::MIN_POSITIVE {
                    res = Some(best);
                }
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                match (name, args.first().and_then(|&op| self.int_value(op))) {
                    ("dx.op.binary.f32", Some(35)) => {
                        let a = args
                            .get(1)
                            .and_then(|&x| self.min_positive_bound_cached(x, next, facts));
                        let b = args
                            .get(2)
                            .and_then(|&x| self.min_positive_bound_cached(x, next, facts));
                        res = match (a, b) {
                            (Some(x), Some(y)) => Some(x.max(y)),
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (None, None) => None,
                        };
                    }
                    ("dx.op.tertiary.f32", Some(46)) => {
                        if let [_, a, b, c] = args.as_slice()
                            && let Some(e) = self.min_positive_bound_cached(*c, next, facts)
                            && self.is_nonneg_prod_not_nan_cached(*a, *b, next, facts)
                        {
                            res = Some(e);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        if res.is_none() {
            res = self
                .float_bounds_cached(v, depth, facts)
                .and_then(|(lo, _)| (lo >= f32::MIN_POSITIVE).then_some(lo));
        }
        facts.min_pos.insert((idx, depth), res);
        res
    }

    /// Proves float `v` can never be `±0.0` (including FTZ-flushed subnormals),
    /// so `fcmp oeq v, 0.0` is always false.
    pub(crate) fn is_provably_nonzero_float(&self, v: V, depth: u32) -> bool {
        let mut facts = FloatFacts::default();
        self.is_provably_nonzero_float_cached(v, depth, &mut facts)
    }

    pub(crate) fn is_provably_nonzero_float_cached(
        &self,
        v: V,
        depth: u32,
        facts: &mut FloatFacts,
    ) -> bool {
        if let Some(x) = self.f32_value(v) {
            return x.is_finite() && x.abs() >= f32::MIN_POSITIVE;
        }
        if self.min_positive_bound_cached(v, depth, facts).is_some() {
            return true;
        }
        if self
            .float_bounds_cached(v, depth, facts)
            .is_some_and(|(lo, hi)| lo >= f32::MIN_POSITIVE || hi <= -f32::MIN_POSITIVE)
        {
            return true;
        }
        let V::Inst(idx) = v else { return false };
        let Some(next) = depth.checked_sub(1) else { return false };
        if let Some(&hit) = facts.nonzero.get(&(idx, depth)) {
            return hit;
        }
        let inst = &self.insts[idx as usize];
        let res = match &inst.op {
            Op::Select(_, t, f) => {
                self.is_provably_nonzero_float_cached(*t, next, facts)
                    && self.is_provably_nonzero_float_cached(*f, next, facts)
            }
            Op::Bin(Bin::Sub, a, b)
                if matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                    && self.f32_value(*a) == Some(0.0) =>
            {
                self.is_provably_nonzero_float_cached(*b, next, facts)
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.f32"
                    && args.first().and_then(|&op| self.int_value(op)) == Some(36) =>
            {
                args.get(1)
                    .and_then(|&a| self.f32_value(a))
                    .is_some_and(|k| k.is_finite() && k <= -f32::MIN_POSITIVE)
                    || args
                        .get(2)
                        .and_then(|&b| self.f32_value(b))
                        .is_some_and(|k| k.is_finite() && k <= -f32::MIN_POSITIVE)
            }
            _ => false,
        };
        facts.nonzero.insert((idx, depth), res);
        res
    }

    /// Whether `v` may hold a non-finite float (`±Inf` or `NaN`) from a direct
    /// non-finite-producing op (`fdiv`/`v_rcp_f32`, `log2`, `rsqrt`, `exp2`, or
    /// a non-finite constant), traced up to `depth` hops through selects, phis,
    /// bitcasts, negations, and `fabs`.
    pub(crate) fn may_be_non_finite(&self, v: V, depth: u32) -> bool {
        match v {
            V::Const(_) => self.f32_value(v).is_some_and(|x| !x.is_finite()),
            V::Inst(idx) => {
                let inst = &self.insts[idx as usize];
                match &inst.op {
                    Op::Bin(Bin::SDiv, a, b) => {
                        if !matches!(self.types[inst.ty.0 as usize], TypeDef::Float) {
                            return false;
                        }
                        !(depth > 0
                            && !self.may_be_non_finite(*a, depth - 1)
                            && (self.min_positive_bound(*b, depth - 1).is_some()
                                || self
                                    .float_bounds(*b, depth - 1)
                                    .is_some_and(|(_, hi)| hi <= -f32::MIN_POSITIVE)))
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name == "dx.op.unary.f32" {
                            match args.first().and_then(|&op| self.int_value(op)) {
                                // 21 = Exp: exp2(<= 120.0) is always finite (even for -Inf),
                                // and DXIL FMin(x, k) for finite k <= 120.0 clamps +Inf/NaN to k.
                                Some(21) => {
                                    let clamped_le_120 = |v: V| -> bool {
                                        let V::Inst(ci) = v else { return false };
                                        let Op::Call(cf, cargs) = &self.insts[ci as usize].op
                                        else {
                                            return false;
                                        };
                                        self.funcs[*cf as usize].name == "dx.op.binary.f32"
                                            && cargs.first().and_then(|&op| self.int_value(op))
                                                == Some(36)
                                            && (cargs
                                                .get(1)
                                                .and_then(|&x| self.f32_value(x))
                                                .is_some_and(|k| k.is_finite() && k <= 120.0)
                                                || cargs
                                                    .get(2)
                                                    .and_then(|&x| self.f32_value(x))
                                                    .is_some_and(|k| k.is_finite() && k <= 120.0))
                                    };
                                    !(depth > 0
                                        && args.get(1).is_some_and(|&a| {
                                            clamped_le_120(a)
                                                || self.is_nonpos_not_nan(a, depth - 1)
                                                || self
                                                    .float_bounds(a, depth - 1)
                                                    .is_some_and(|(_, hi)| hi <= 120.0)
                                        }))
                                }
                                // 23 = Log: log2(>= eps > 0) of a finite value is strictly finite.
                                Some(23) => {
                                    !(depth > 0
                                        && args.get(1).is_some_and(|&a| {
                                            !self.may_be_non_finite(a, depth - 1)
                                                && self.min_positive_bound(a, depth - 1).is_some()
                                        }))
                                }
                                // 25 = Rsqrt: rsqrt(>= eps > 0) is always finite.
                                Some(25) => {
                                    !(depth > 0
                                        && args
                                            .get(1)
                                            .and_then(|&a| self.min_positive_bound(a, depth - 1))
                                            .is_some())
                                }
                                // 6 = FAbs
                                Some(6) if depth > 0 => {
                                    args.get(1).is_some_and(|&a| self.may_be_non_finite(a, depth - 1))
                                }
                                _ => false,
                            }
                        } else {
                            false
                        }
                    }
                    Op::Bin(Bin::Sub, a, b)
                        if depth > 0
                            && matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                            && self.f32_value(*a) == Some(0.0) =>
                    {
                        self.may_be_non_finite(*b, depth - 1)
                    }
                    Op::Select(_, t, f) if depth > 0 => {
                        self.may_be_non_finite(*t, depth - 1)
                            || self.may_be_non_finite(*f, depth - 1)
                    }
                    Op::Phi(arms) if depth > 0 => {
                        arms.iter().any(|&(a, _)| self.may_be_non_finite(a, depth - 1))
                    }
                    Op::Cast(Cast::Bitcast, x) if depth > 0 => {
                        self.may_be_non_finite(*x, depth - 1)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Protect both the strict dataflow cone and local operations that can
    /// produce or consume non-finite values from `fast` and `FMad` contraction.
    pub(super) fn strict_fp_insts(&self) -> Vec<bool> {
        // Cone split adapted from Arkenoz's vodka PR #1141 (1dad346e).
        // The walk uses the strict bit as its visited marker. Setting it for
        // local guards first would stop the walk before their operands.
        let mut strict = self.strict_fp_cone();
        // Propagate non-finite taint forward to a fixpoint so multi-hop chains
        // from `fdiv`/`v_rcp_f32`, `log2`, `rsqrt`, `exp2`, or non-finite float
        // constants stay IEEE-exact beyond 2 hops (e.g. ShallowWaterSim,
        // PS_FoamIntensity, SSR).
        let is_nf = |may_nf: Option<&[bool]>, v: V| match v {
            V::Const(_) => self.f32_value(v).is_some_and(|x| !x.is_finite()),
            V::Inst(idx) => may_nf.is_some_and(|nf| nf[idx as usize]),
            _ => false,
        };
        let propagates_nf = |inst: &Inst, may_nf: Option<&[bool]>| -> bool {
            match &inst.op {
                Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv, a, b)
                    if matches!(self.types[inst.ty.0 as usize], TypeDef::Float) =>
                {
                    is_nf(may_nf, *a) || is_nf(may_nf, *b)
                }
                Op::Select(_, t, f) => is_nf(may_nf, *t) || is_nf(may_nf, *f),
                Op::Phi(arms) => arms.iter().any(|&(a, _)| is_nf(may_nf, a)),
                Op::Cast(Cast::Bitcast, x) => is_nf(may_nf, *x),
                Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                    // 6=FAbs, 12=Cos, 13=Sin, 21=Exp, 22=Frac, 23=Log, 24=Sqrt, 25=Rsqrt, 26..=29=Round*
                    "dx.op.unary.f32" => {
                        matches!(
                            args.first().and_then(|&op| self.int_value(op)),
                            Some(6 | 12 | 13 | 21..=29)
                        ) && args.get(1).is_some_and(|&a| is_nf(may_nf, a))
                    }
                    // 35=FMax, 36=FMin
                    "dx.op.binary.f32" => {
                        matches!(
                            args.first().and_then(|&op| self.int_value(op)),
                            Some(35 | 36)
                        ) && (args.get(1).is_some_and(|&a| is_nf(may_nf, a))
                            || args.get(2).is_some_and(|&b| is_nf(may_nf, b)))
                    }
                    // 46=FMad
                    "dx.op.tertiary.f32" => {
                        args.first().and_then(|&op| self.int_value(op)) == Some(46)
                            && args
                                .get(1..)
                                .is_some_and(|rest| rest.iter().any(|&a| is_nf(may_nf, a)))
                    }
                    _ => false,
                },
                _ => false,
            }
        };
        let n_insts = self.insts.len();
        let mut may_nf = vec![false; n_insts];
        let mut offsets = vec![0u32; n_insts + 1];
        let mut work: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                for_each_operand(&inst.op, |v| {
                    if let V::Inst(src) = v {
                        offsets[src as usize + 1] += 1;
                    }
                });
                let direct_producer = matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                    && !matches!(inst.op, Op::Phi(_))
                    && self.may_be_non_finite(V::Inst(i), 4);
                if direct_producer || propagates_nf(inst, None) {
                    may_nf[i as usize] = true;
                    work.push(i);
                }
            }
        }
        if !work.is_empty() {
            for k in 0..n_insts {
                offsets[k + 1] += offsets[k];
            }
            let total_edges = offsets[n_insts] as usize;
            let mut cursor = offsets[..n_insts].to_vec();
            let mut users = vec![0u32; total_edges];
            for blk in &self.blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(src) = v {
                            let slot = cursor[src as usize] as usize;
                            users[slot] = i;
                            cursor[src as usize] = (slot + 1) as u32;
                        }
                    });
                }
            }
            while let Some(src) = work.pop() {
                let start = offsets[src as usize] as usize;
                let end = offsets[src as usize + 1] as usize;
                for &u in &users[start..end] {
                    if !may_nf[u as usize] && propagates_nf(&self.insts[u as usize], Some(&may_nf)) {
                        may_nf[u as usize] = true;
                        work.push(u);
                    }
                }
            }
        }
        // Even outside the cone, keep expected infinities such as 1.0 / 0.0
        // in ShallowWaterSim and log2(0.0) * 0.25 in PS_FoamIntensity.
        for blk in &self.blocks {
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                if strict[i as usize] || !matches!(self.types[inst.ty.0 as usize], TypeDef::Float)
                {
                    continue;
                }
                strict[i as usize] = match &inst.op {
                    Op::Bin(Bin::SDiv, _, _) => true,
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) => {
                        is_nf(Some(&may_nf), *a) || is_nf(Some(&may_nf), *b)
                    }
                    Op::Call(f, args)
                        if self.funcs[*f as usize].name == "dx.op.tertiary.f32"
                            && args.first().and_then(|&op| self.int_value(op)) == Some(46) =>
                    {
                        args.get(1..).is_some_and(|rest| {
                            rest.iter().any(|&a| is_nf(Some(&may_nf), a))
                        })
                    }
                    _ => false,
                };
            }
        }
        strict
    }

    /// Instructions contributing to outputs and checks that require strict math:
    /// - The full backward dataflow cone of every `storeOutput` /
    ///   `storeVertexOutput` targeting `self.strict_outputs` (`SV_Position`,
    ///   `SV_Depth*`, `SV_ClipDistance`, `SV_CullDistance`), including through
    ///   LDS loads/stores.
    /// - The full backward dataflow cone of `dx.op.isSpecialFloat.*`,
    ///   `self.class_inputs`, narrowed IEEE integer bit-class tests, and
    ///   `fcmp ord` / `uno` so `nnan`/`ninf` never eliminates NaN/Inf checks
    ///   in iterative simulations (`ShallowWaterSim`, `PS_InteractionFoam`).
    /// - The backward dataflow cone of `dx.op.discard` conditions and of
    ///   coordinate/gradient/bias/LOD/ref/clamp arguments to `dx.op.sample*`,
    ///   `dx.op.textureGather.*`, and `dx.op.calculateLOD.*`.
    fn strict_fp_cone(&self) -> Vec<bool> {
        let mut strict = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |v: V, strict: &mut [bool], work: &mut Vec<u32>| {
            if let V::Inst(idx) = v
                && !strict[idx as usize]
            {
                strict[idx as usize] = true;
                work.push(idx);
            }
        };
        for &v in &self.class_inputs {
            mark(v, &mut strict, &mut work);
        }
        let i32_const = |v: V| {
            self.int_k(v)
                .and_then(|(bits, k)| (bits == 32).then_some(k as u32))
        };
        let is_ieee_special_const = |k: u32| {
            matches!(
                k,
                0xFF | 0x3880_0000
                    | 0x7f80_0000
                    | 0x7fff_ffff
                    | 0x8000_0000
                    | 0x7f7f_ffff
                    | 0x0080_0000
                    | 0x007f_ffff
            )
        };
        let is_ieee_zero_mask = |v: V| {
            let V::Inst(idx) = v else { return false };
            let Op::Bin(Bin::And, x, y) = self.insts[idx as usize].op else {
                return false;
            };
            let is_mask = |m: V| {
                i32_const(m).is_some_and(|k| matches!(k, 0x7fff_ffff | 0x7f80_0000 | 0x8000_0000))
            };
            is_mask(x) || is_mask(y)
        };
        let is_ieee_class_cmp = |p: u8, a: V, b: V| {
            let ka = i32_const(a);
            let kb = i32_const(b);
            if ka.is_some_and(is_ieee_special_const) || kb.is_some_and(is_ieee_special_const) {
                return true;
            }
            if kb == Some(0) && (matches!(p, pred::SLT | pred::SGE) || is_ieee_zero_mask(a)) {
                return true;
            }
            ka == Some(0) && (matches!(p, pred::SGT | pred::SLE) || is_ieee_zero_mask(b))
        };
        let mut has_stores = false;
        let mut int_work: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Store(..) => has_stores = true,
                    Op::Cmp(p, a, b) if matches!(*p, pred::ORD | pred::UNO) => {
                        mark(*a, &mut strict, &mut work);
                        mark(*b, &mut strict, &mut work);
                    }
                    // OWN-3 (narrowed): protect title-emitted IEEE bit-level
                    // float tests (`(asuint(f) & 0x7fffffff) > 0x7f800000`,
                    // `((bits >> 23) & 0xff) == 0xff`, `asint(f) < 0`, special
                    // IEEE constants, and `0` only after `& 0x7fff_ffff` /
                    // `& 0x7f80_0000` / `& 0x8000_0000`) without tainting bare
                    // `asuint(packed) == 0` checks.
                    Op::Cmp(p, a, b)
                        if matches!(*p, pred::EQ..=pred::SLE)
                            && is_ieee_class_cmp(*p, *a, *b) =>
                    {
                        for v in [*a, *b] {
                            if let V::Inst(idx) = v {
                                int_work.push(idx);
                            }
                        }
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if !self.strict_outputs.is_empty()
                            && (name.starts_with("dx.op.storeOutput.")
                                || name.starts_with("dx.op.storeVertexOutput."))
                            && let Some(&sig_v) = args.get(1)
                            && let Some(sig_id) = self.int_value(sig_v)
                            && u32::try_from(sig_id)
                                .ok()
                                .is_some_and(|id| self.strict_outputs.contains(&id))
                            && let Some(&val) = args.get(4)
                        {
                            mark(val, &mut strict, &mut work);
                        } else if name.starts_with("dx.op.isSpecialFloat.")
                            && let Some(&val) = args.get(1)
                        {
                            mark(val, &mut strict, &mut work);
                        } else if name == "dx.op.discard"
                            && let Some(&val) = args.get(1)
                        {
                            mark(val, &mut strict, &mut work);
                        } else if name.starts_with("dx.op.sample.")
                            || name.starts_with("dx.op.sampleBias.")
                            || name.starts_with("dx.op.sampleLevel.")
                            || name.starts_with("dx.op.sampleGrad.")
                            || name.starts_with("dx.op.sampleCmp.")
                            || name.starts_with("dx.op.sampleCmpLevelZero.")
                            || name.starts_with("dx.op.textureGather.")
                            || name.starts_with("dx.op.calculateLOD.")
                        {
                            // Keep sampling coordinates, gradients, bias, LOD, ref,
                            // and clamp strict; skip opcode (0), resource (1), sampler (2).
                            for &arg in args.iter().skip(3) {
                                mark(arg, &mut strict, &mut work);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Propagate bitcast-float class-test interest backward through integer
        // bitops (`And`/`Or`/`Xor`/`LShr`/`Shl`) to seed `Bitcast(f32 -> i32)`.
        if !int_work.is_empty() {
            let mut bitcast_float_uses = vec![false; self.insts.len()];
            for &idx in &int_work {
                bitcast_float_uses[idx as usize] = true;
            }
            while let Some(idx) = int_work.pop() {
                match self.insts[idx as usize].op {
                    Op::Cast(Cast::Bitcast, V::Inst(src))
                        if matches!(
                            self.types[self.insts[src as usize].ty.0 as usize],
                            TypeDef::Float
                        ) =>
                    {
                        mark(V::Inst(src), &mut strict, &mut work);
                    }
                    Op::Bin(Bin::And | Bin::Or | Bin::Xor | Bin::LShr | Bin::Shl, a, b) => {
                        for v in [a, b] {
                            if let V::Inst(u) = v
                                && !bitcast_float_uses[u as usize]
                            {
                                bitcast_float_uses[u as usize] = true;
                                int_work.push(u);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut stores = None;
        while let Some(i) = work.pop() {
            if has_stores
                && let Op::Load(ptr) = self.insts[i as usize].op
            {
                self.seed_stores_for_load(ptr, &mut stores, &mut strict, &mut work);
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(v, &mut strict, &mut work);
            });
        }
        strict
    }

    pub fn mark_whole_quad(&mut self, block: usize) {
        self.whole_quad.insert(block);
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// Looks up an already-declared `dx.op.<name>` function without allocating
    /// a `String` or parameter `Vec<Ty>` on hit, verifying its stored signature
    /// matches `(ret, [opcode_ty, args...])` so no type-table side effect is
    /// ever bypassed on a mismatch.
    pub(crate) fn existing_dx_op(
        &self,
        name: &str,
        ret: Ty,
        opcode_ty: Ty,
        args: &[V],
    ) -> Option<V> {
        let mut buf = [0u8; 64];
        let id = if 6 + name.len() <= buf.len() {
            buf[..6].copy_from_slice(b"dx.op.");
            buf[6..6 + name.len()].copy_from_slice(name.as_bytes());
            let key = std::str::from_utf8(&buf[..6 + name.len()]).ok()?;
            *self.func_ids.get(key)?
        } else {
            let full = format!("dx.op.{name}");
            *self.func_ids.get(&full)?
        };
        let fty = self.funcs[id as usize].ty;
        let TypeDef::Func(f_ret, ref f_params) = self.types[fty.0 as usize] else {
            return None;
        };
        if f_ret != ret || f_params.len() != 1 + args.len() || f_params[0] != opcode_ty {
            return None;
        }
        for (&p, &a) in f_params[1..].iter().zip(args) {
            if p != self.type_of(a) {
                return None;
            }
        }
        Some(V::Func(id))
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
            private: false,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// A per-invocation variable (an internal, written global, `static` in
    /// HLSL terms), first undefined.
    pub fn private_global(&mut self, name: &str, ty: Ty) -> V {
        let undef = self.undef(ty);
        let V::Const(u) = undef else { unreachable!() };
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(u);
            self.globals[n as usize].private = true;
        }
        g
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    /// Blocks made so far.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Instructions made so far (`LARP_F16_NATIVE`'s operation counts).
    pub fn inst_count(&self) -> usize {
        self.insts.len()
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        // Only scalar i32 identities (Darner 698373f469, GPL-3.0-or-later). Do not change
        // signed zero, NaNs, division, out-of-range shifts or floating point precision.
        // Keep explicit additions, including row zero + USER_ZERO on NVIDIA.
        if matches!(self.types[ty.0 as usize], TypeDef::Int(32)) {
            let (x, y) = (self.int_value(a), self.int_value(b));
            match (op, x, y) {
                (Bin::Or | Bin::Xor | Bin::Sub | Bin::Shl | Bin::LShr | Bin::AShr, _, Some(0))
                | (Bin::Mul, _, Some(1))
                | (Bin::And, _, Some(-1)) => return a,
                (Bin::Or | Bin::Xor, Some(0), _)
                | (Bin::Mul, Some(1), _)
                | (Bin::And, Some(-1), _) => return b,
                (Bin::And | Bin::Or, _, _) if a == b => return a,
                _ => {}
            }
        }
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        if t == f {
            return t;
        }
        if let Some(value) = self.int_value(c) {
            return if value & 1 != 0 { t } else { f };
        }
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        // Extracting the same component of an immutable SSA result twice
        // in one block is redundant. Keep reuse local to limit live ranges.
        if matches!(agg, V::Inst(_)) {
            for &id in self.blocks[block].body.iter().rev().take(8) {
                if let Op::Extract(v, lane) = &self.insts[id as usize].op
                    && *v == agg
                    && *lane == index
                {
                    return V::Inst(id);
                }
            }
        }
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn store_id(&mut self, block: usize, ptr: V, value: V) -> u32 {
        let void = self.void();
        let V::Inst(id) = self.push(block, void, Op::Store(ptr, value)) else {
            unreachable!()
        };
        id
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    /// Move the outgoing edges along with the suffix, preserving successor phis.
    #[allow(dead_code)]
    pub(super) fn split_tail(&mut self, block: usize, pos: usize) -> usize {
        let tail = self.new_block();
        self.blocks[tail].body = self.blocks[block].body.split_off(pos);
        self.blocks[tail].term = self.blocks[block].term.take();
        for &s in successors(self.blocks[tail].term).iter() {
            for &id in &self.blocks[s].phis {
                if let Op::Phi(inc) = &mut self.insts[id as usize].op {
                    for (_, p) in inc {
                        if *p == block {
                            *p = tail;
                        }
                    }
                }
            }
        }
        tail
    }

    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// How `block` ends, once it does.
    pub fn term(&self, block: usize) -> Option<Term> {
        self.blocks[block].term
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// Gives every loop one latch ([`Self::split_shared_latches`],
    /// [`Self::unify_latches`]) and changes nothing else: no value is
    /// rerouted or left undefined. dxil-spirv's structurizer (vkd3d-proton
    /// v3.1-83 and later) converts programs with several returns and loops
    /// of several exits as they are, but never finishes on a header with two
    /// back edges. Its legacy structurizer, in older vkd3d-proton builds, got
    /// loops leaving both to a return and to the code after them wrong, and
    /// the NVIDIA Linux driver crashed compiling what it made of them; the
    /// module is not reshaped for those builds.
    pub fn single_latches(&mut self) {
        let analysis = self.analyze();
        let split = self.split_shared_latches(&analysis.0, &analysis.2);
        if split {
            let analysis = self.analyze();
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        } else {
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        }
    }

    /// A block that branches back to two loop headers (the inner loop's,
    /// and the outer's: "continue the outer loop" from inside the inner one)
    /// gets a latch block of its own for the outer loop, so each loop has
    /// one. dxil-spirv's structurizer never finished on a compute program
    /// with such a block. Returns whether any latch was split.
    fn split_shared_latches(&mut self, rpo: &[usize], idom: &[usize]) -> bool {
        let mut changed = false;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &u in rpo {
            let Some(Term::CondBr(c, t, f)) = self.blocks[u].term else { continue };
            if t == f || !dominates(t, u) || !dominates(f, u) {
                continue;
            }
            // The outer header dominates the inner one.
            let outer_is_t = dominates(t, f);
            let outer = if outer_is_t { t } else { f };
            let latch = self.new_block();
            self.terminate(latch, Term::Br(outer));
            for p in self.blocks[outer].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == u) {
                        x.1 = latch;
                    }
                }
            }
            self.blocks[u].term = Some(if outer_is_t {
                Term::CondBr(c, latch, f)
            } else {
                Term::CondBr(c, t, latch)
            });
            changed = true;
        }
        changed
    }

    /// A loop header reached by two or more back edges ("continue" from
    /// two places) gets one latch block they all go through, as DXC's loops
    /// have (LLVM's loop-simplify). dxil-spirv's structurizer never finished
    /// on compute programs with such a header (the title's
    /// irradiance cache shading).
    fn unify_latches(&mut self, rpo: &[usize], preds: &[Vec<usize>], idom: &[usize]) {
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &h in rpo {
            let mut back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            back.sort_unstable();
            back.dedup();
            if back.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            self.terminate(latch, Term::Br(h));
            for p in self.blocks[h].phis.clone() {
                let ty = self.insts[p as usize].ty;
                let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { continue };
                let (round, mut kept): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| back.contains(&x.1));
                let Some(&(first, _)) = round.first() else { continue };
                let v = if round.iter().all(|x| x.0 == first) {
                    first
                } else {
                    let q = self.phi(latch, ty);
                    self.set_phi(q, round);
                    q
                };
                kept.push((v, latch));
                self.set_phi(V::Inst(p), kept);
            }
            let to = |b: usize| if b == h { latch } else { b };
            for &u in &back {
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(to(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to(t), to(f))),
                    other => other,
                };
            }
        }
    }

    /// Reverse postorder from the entry and each block's predecessors.
    fn rpo_and_preds(&self) -> (Vec<usize>, Vec<Vec<usize>>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut preds = vec![Vec::new(); n];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        (post, preds)
    }

    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let (rpo, preds) = self.rpo_and_preds();
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    /// Coalesces consecutive independent same-block Wave64 half-wave exchanges
    /// into a single `dx.op.barrier(80, 9)` by placing each merged exchange into
    /// a disjoint 2-dword pair slice (`+2`, `+4`, `+6`) of the anchor's ping-pong
    /// bank and hoisting its independent pure/wave pre-barrier slice above the
    /// anchor's barrier.
    pub(crate) fn coalesce_exchanges(
        &mut self,
        max_pairs: u8,
        sites: &[ExchangeSite],
        bank_adds: &mut HashSet<u32>,
        trailing_syncs: &mut HashSet<u32>,
    ) {
        if max_pairs < 2 || sites.len() < 2 {
            return;
        }
        let mut by_block: FxHashMap<usize, Vec<ExchangeSite>> = FxHashMap::default();
        for &site in sites {
            by_block.entry(site.block).or_default().push(site);
        }
        let mut block_ids: Vec<usize> = by_block.keys().copied().collect();
        block_ids.sort_unstable();
        let mut pos_in_post: FxHashMap<u32, usize> = FxHashMap::default();
        let mut sync_pos_map: FxHashMap<u32, usize> = FxHashMap::default();
        let mut need: Vec<bool> = Vec::new();
        for b in block_ids {
            let block_sites = &by_block[&b];
            if block_sites.len() < 2 {
                continue;
            }
            sync_pos_map.clear();
            for &site in block_sites {
                sync_pos_map.insert(site.raw_sync, usize::MAX);
            }
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                if let Some(slot) = sync_pos_map.get_mut(&id)
                    && *slot == usize::MAX
                {
                    *slot = pos;
                }
            }
            let mut anchor = block_sites[0];
            let mut used_pairs = anchor.pairs;
            for &cand in &block_sites[1..] {
                if used_pairs.saturating_add(cand.pairs) > max_pairs {
                    anchor = cand;
                    used_pairs = cand.pairs;
                    continue;
                }
                let Some(sync_pos) = sync_pos_map
                    .get(&anchor.raw_sync)
                    .copied()
                    .filter(|&p| p != usize::MAX)
                else {
                    anchor = cand;
                    used_pairs = cand.pairs;
                    continue;
                };
                let Some(cand_sync_pos) = sync_pos_map
                    .get(&cand.raw_sync)
                    .copied()
                    .filter(|&p| p != usize::MAX)
                else {
                    anchor = cand;
                    used_pairs = cand.pairs;
                    continue;
                };
                if cand_sync_pos <= sync_pos {
                    anchor = cand;
                    used_pairs = cand.pairs;
                    continue;
                }
                let body = &self.blocks[b].body;
                let post = &body[sync_pos + 1..cand_sync_pos];
                let cand_stores = &cand.stores[..usize::from(cand.store_count)];
                let mut blocked = false;
                for &id in post {
                    if trailing_syncs.contains(&id) || cand_stores.contains(&id) {
                        continue;
                    }
                    match &self.insts[id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                            blocked = true;
                            break;
                        }
                        Op::Call(f, _) => {
                            if let Some(code) = self.dx_code(id) {
                                let ok = matches!(
                                    code,
                                    1..=46
                                        | 59
                                        | 68
                                        | 82..=102
                                        | 111..=122
                                        | 131
                                        | 132
                                        | 139
                                        | 216..=218
                                );
                                if !ok {
                                    blocked = true;
                                    break;
                                }
                            } else if !matches!(self.funcs[*f as usize].attr, Some(Attr::ReadNone | Attr::ReadOnly)) {
                                blocked = true;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if blocked {
                    anchor = cand;
                    used_pairs = cand.pairs;
                    continue;
                }
                pos_in_post.clear();
                pos_in_post.reserve(post.len());
                for (i, &id) in post.iter().enumerate() {
                    pos_in_post.insert(id, i);
                }
                need.clear();
                need.resize(post.len(), false);
                let mut ok = true;
                for &st in cand_stores {
                    if let Some(&idx) = pos_in_post.get(&st) {
                        need[idx] = true;
                    } else {
                        ok = false;
                    }
                }
                if let Some(&idx) = pos_in_post.get(&cand.bank_add) {
                    need[idx] = true;
                } else {
                    ok = false;
                }
                if ok {
                    for i in (0..post.len()).rev() {
                        if !need[i] {
                            continue;
                        }
                        let id = post[i];
                        let is_cand_store = cand_stores.contains(&id);
                        let is_cand_bank = id == cand.bank_add;
                        let hoistable = is_cand_store
                            || is_cand_bank
                            || match &self.insts[id as usize].op {
                                Op::Bin(..)
                                | Op::Cast(..)
                                | Op::Cmp(..)
                                | Op::Select(..)
                                | Op::Extract(..)
                                | Op::Gep(..) => true,
                                Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(..) => {
                                    false
                                }
                                Op::Call(f, _) => {
                                    matches!(self.funcs[*f as usize].attr, Some(Attr::ReadNone | Attr::ReadOnly))
                                        || self.dx_code(id).is_some_and(|code| {
                                            matches!(code, 1..=46 | 59 | 82..=102 | 111..=122 | 131 | 132 | 216..=218)
                                        })
                                }
                            };
                        if !hoistable {
                            ok = false;
                            break;
                        }
                        if is_cand_bank {
                            continue;
                        }
                        let mark_v = |v: V, need: &mut [bool]| {
                            if let V::Inst(op_id) = v
                                && let Some(&p) = pos_in_post.get(&op_id)
                            {
                                need[p] = true;
                            }
                        };
                        match &self.insts[id as usize].op {
                            Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) => {
                                mark_v(*a, &mut need);
                                mark_v(*b, &mut need);
                            }
                            Op::Cast(_, a) | Op::Extract(a, _) => mark_v(*a, &mut need),
                            Op::Select(a, b, c) => {
                                mark_v(*a, &mut need);
                                mark_v(*b, &mut need);
                                mark_v(*c, &mut need);
                            }
                            Op::Gep(_, ptr, idxs) => {
                                mark_v(*ptr, &mut need);
                                for &idx in idxs {
                                    mark_v(idx, &mut need);
                                }
                            }
                            Op::Call(_, args) => {
                                for &arg in args {
                                    mark_v(arg, &mut need);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if !ok {
                    anchor = cand;
                    used_pairs = cand.pairs;
                    continue;
                }
                let offset_const = self.i32(u32::from(used_pairs) * 2);
                self.insts[cand.bank_add as usize].op =
                    Op::Bin(Bin::Add, V::Inst(anchor.bank_add), offset_const);
                bank_adds.remove(&cand.bank_add);
                trailing_syncs.insert(cand.trailing_sync);

                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for pos in sync_pos_map.values_mut() {
                    if *pos == sync_pos || *pos == cand_sync_pos {
                        *pos = usize::MAX;
                    } else if *pos != usize::MAX && *pos > cand_sync_pos {
                        *pos -= 1;
                    }
                }
                new_body.extend_from_slice(&old_body[..sync_pos]);
                let mut write_pos = sync_pos;
                for (i, &id) in old_body[sync_pos + 1..cand_sync_pos].iter().enumerate() {
                    if need[i] {
                        if let Some(slot) = sync_pos_map.get_mut(&id) {
                            *slot = write_pos;
                        }
                        new_body.push(id);
                        write_pos += 1;
                    }
                }
                if let Some(slot) = sync_pos_map.get_mut(&old_body[sync_pos]) {
                    *slot = write_pos;
                }
                new_body.push(old_body[sync_pos]);
                write_pos += 1;
                for (i, &id) in old_body[sync_pos + 1..cand_sync_pos].iter().enumerate() {
                    if !need[i] {
                        if let Some(slot) = sync_pos_map.get_mut(&id) {
                            *slot = write_pos;
                        }
                        new_body.push(id);
                        write_pos += 1;
                    }
                }
                new_body.extend_from_slice(&old_body[cand_sync_pos + 1..]);
                self.blocks[b].body = new_body;
                used_pairs += cand.pairs;
            }
        }
    }

    /// Splits `block` around `atomic_id` so it executes only when `cond` is true:
    /// `block` branches on `cond` to `then_blk` (containing `atomic_id`) or directly
    /// to `cont_blk`, which merges `(fallback, block)` and `(atomic_id, then_blk)`
    /// via a phi and carries the tail and terminator of `block`.
    ///
    /// All pre-existing phi incoming edges naming `block` are updated to `cont_blk`,
    /// and every use of `atomic_id` outside the new phi is rewritten to that phi.
    pub(crate) fn guard_atomic_on_cond(
        &mut self,
        block: usize,
        cond: V,
        atomic_id: u32,
        fallback: V,
    ) -> Option<(usize, usize)> {
        let old = V::Inst(atomic_id);
        if cond == old || fallback == old {
            return None;
        }
        let pos = self
            .blocks
            .get(block)?
            .body
            .iter()
            .position(|&id| id == atomic_id)?;
        debug_assert!(matches!(
            self.insts[atomic_id as usize].op,
            Op::AtomicRmw(..)
        ));
        let after = self.blocks[block].body.split_off(pos + 1);
        self.blocks[block].body.pop();
        let orig_term = self.blocks[block].term.take();

        let then_blk = self.new_block();
        let cont_blk = self.new_block();
        self.blocks[then_blk].body.push(atomic_id);
        self.blocks[then_blk].term = Some(Term::Br(cont_blk));
        self.blocks[cont_blk].body = after;
        self.blocks[cont_blk].term = orig_term;
        self.blocks[block].term = Some(Term::CondBr(cond, then_blk, cont_blk));

        for blk_idx in 0..self.blocks.len() {
            if blk_idx == cont_blk {
                continue;
            }
            for &pid in &self.blocks[blk_idx].phis {
                if let Op::Phi(ref mut arms) = self.insts[pid as usize].op {
                    for (_, pred) in arms {
                        if *pred == block {
                            *pred = cont_blk;
                        }
                    }
                }
            }
        }

        let ty = self.insts[atomic_id as usize].ty;
        let phi = self.phi(cont_blk, ty);
        let V::Inst(phi_id) = phi else { unreachable!() };
        self.set_phi(phi, vec![(fallback, block), (old, then_blk)]);

        for (i, inst) in self.insts.iter_mut().enumerate() {
            if i == phi_id as usize {
                continue;
            }
            map_operands(&mut inst.op, |v| {
                if *v == old {
                    *v = phi;
                }
            });
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term
                && c == old
            {
                blk.term = Some(Term::CondBr(phi, t, f));
            }
        }
        Some((then_blk, cont_blk))
    }

    /// Rewrites Wave64-on-Wave32 LDS exchange sites to alternate between two
    /// disjoint banks (`0` and `stride`) and drops every trailing WAR barrier.
    pub(crate) fn ping_pong_exchanges(
        &mut self,
        stride: u32,
        bank_adds: &HashSet<u32>,
        trailing_syncs: &HashSet<u32>,
    ) {
        if stride == 0 || bank_adds.is_empty() {
            return;
        }
        let (rpo, preds, _) = self.analyze();
        if rpo.is_empty() || !preds[0].is_empty() {
            return;
        }
        let n = self.blocks.len();
        let i32t = self.int(32);
        let zero = self.i32(0);
        let k_stride = self.i32(stride);

        let mut in_val: Vec<Option<V>> = vec![None; n];
        let mut out_val: Vec<Option<V>> = vec![None; n];
        let mut phi_blocks: Vec<usize> = Vec::new();
        for &b in &rpo {
            if b == 0 {
                in_val[b] = Some(zero);
            } else if preds[b].len() > 1 || (preds[b].len() == 1 && preds[b][0] == b) {
                let p = self.phi(b, i32t);
                in_val[b] = Some(p);
                phi_blocks.push(b);
            }
        }

        for &b in &rpo {
            let mut cur_p = match in_val[b] {
                Some(v) => v,
                None => out_val[preds[b][0]].expect("single predecessor precedes block in RPO"),
            };
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(body.len());
            for id in body {
                if trailing_syncs.contains(&id) {
                    continue;
                }
                if bank_adds.contains(&id) {
                    if let Op::Bin(Bin::Add, pair, _) = self.insts[id as usize].op {
                        self.insts[id as usize].op = Op::Bin(Bin::Add, pair, cur_p);
                    }
                    new_body.push(id);
                    let next_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32t,
                        op: Op::Bin(Bin::Xor, cur_p, k_stride),
                    });
                    new_body.push(next_id);
                    cur_p = V::Inst(next_id);
                } else {
                    new_body.push(id);
                }
            }
            self.blocks[b].body = new_body;
            out_val[b] = Some(cur_p);
        }

        for b in phi_blocks {
            let phi = in_val[b].expect("phi");
            let incoming: Vec<(V, usize)> = preds[b]
                .iter()
                .map(|&p| (out_val[p].expect("reachable predecessor"), p))
                .collect();
            self.set_phi(phi, incoming);
        }
    }

    pub(crate) fn clear_func_ids(&mut self) {
        self.func_ids = FxHashMap::default();
    }

    pub(crate) fn clear_id_maps(&mut self) {
        self.type_ids = FxHashMap::default();
        self.const_ids = FxHashMap::default();
        self.func_ids = FxHashMap::default();
    }

    pub(crate) fn estimated_bitcode_bytes(&self) -> usize {
        self.insts
            .len()
            .saturating_mul(4)
            .saturating_add(self.consts.len().saturating_mul(2))
            .saturating_add(self.mds.len().saturating_mul(4))
            .saturating_add(256)
            .saturating_mul(4)
    }

    #[cfg(test)]
    pub fn write(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_into(&mut out);
        out
    }

    pub(crate) fn write_into(&self, out: &mut Vec<u8>) {
        let mut w = Writer::into_vec(std::mem::take(out), self.estimated_bitcode_bytes());
        // Reusable scratch buffer for variable-length records across all blocks.
        let mut r: Vec<u64> = Vec::with_capacity(16);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            r.clear();
            r.extend([id, 0xFFFF_FFFF]);
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Vector(n, e) => w.record(12, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    r.clear();
                    r.push(0);
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record_bytes(19, &[], n.as_bytes());
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    r.clear();
                    r.extend([0, u64::from(ret.0)]);
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record_bytes(2, &[], b"dxil-ms-dx");
        w.record_bytes(
            3,
            &[],
            if self.native_low_precision {
                b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
            } else {
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
            },
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (u64::from(!g.private), first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Half(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    r.clear();
                    r.extend(ids.iter().map(|&i| const_id(i)));
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let (post, preds) = self.rpo_and_preds();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
                // Not into the latch of another loop: one block would close
                // two loops (see `split_shared_latches`).
                && !succs(*p).iter().any(|&s| s != b && pos[s] <= pos[*p])
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record_bytes(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    r.clear();
                    r.extend(ops.iter().map(|o| o.map_or(0, |m| u64::from(m.0) + 1)));
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record_bytes(4, &[], name.as_bytes());
            r.clear();
            r.extend(nodes.iter().map(|m| u64::from(m.0)));
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            w.record_bytes(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.record_bytes(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        let strict_fp = if self.fast_fp {
            self.strict_fp_insts()
        } else {
            Vec::new()
        };

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => {
                        // Emit LLVM 3.7 `fast` (`0x1f`) on non-position/non-depth f32
                        // arithmetic so NVIDIA's DXIL->SASS backend can emit 1-inst
                        // `MUFU.RCP` for `1.0 / x` and fuse `FFMA`, while keeping the
                        // entire `SV_Position` / `SV_Depth*` / clip / cull backward cone,
                        // `isSpecialFloat` / `ord` / `uno` inputs, and `fsub -0.0, x`
                        // sign-bit negations strictly IEEE-exact.
                        let is_fneg = *op == Bin::Sub
                            && (self.f32_value(*a) == Some(0.0)
                                || self.half_bits(*a).is_some_and(|bits| bits & 0x7FFF == 0));
                        if self.fast_fp
                            && !strict_fp[i as usize]
                            && !is_fneg
                            && matches!(
                                self.types[inst.ty.0 as usize],
                                TypeDef::Float | TypeDef::Half
                            )
                            && matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv)
                        {
                            w.record(2, &[rel(*a), rel(*b), op.code(), 0x1f]);
                        } else {
                            w.record(2, &[rel(*a), rel(*b), op.code()]);
                        }
                    }
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        *out = w.finish();
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

#[derive(Default)]
struct StoreIndex {
    by_global: FxHashMap<u32, Vec<V>>,
    unknown: Vec<V>,
    seeded_globals: Vec<bool>,
    seeded_unknown: bool,
    seeded_all: bool,
}

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, byte offset after its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    #[cfg(test)]
    fn with_capacity(words: usize) -> Self {
        Self::into_vec(Vec::new(), words.saturating_mul(4))
    }

    fn into_vec(mut bytes: Vec<u8>, cap_bytes: usize) -> Self {
        bytes.reserve(cap_bytes);
        Self {
            bytes,
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width <= 32 && (width == 64 || v >> width == 0));
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.bytes.extend_from_slice(&0u32.to_le_bytes());
        self.stack.push((width, self.bytes.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        let words = ((self.bytes.len() - start) / 4) as u32;
        self.bytes[start - 4..start].copy_from_slice(&words.to_le_bytes());
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_strict(strict: &[bool], value: V) -> bool {
        let V::Inst(i) = value else { unreachable!() };
        strict[i as usize]
    }

    #[test]
    fn strict_fp_traces_denominator_through_division() {
        let mut m = Module::default();
        let b = m.new_block();
        let float = m.float();
        let ptr = m.global("in", float, 3);
        let [a, x, y] = std::array::from_fn(|_| m.load(b, ptr));
        let one = m.f32(1.0f32.to_bits());
        let product = m.bin(b, Bin::Mul, a, x);
        let denominator = m.bin(b, Bin::Add, product, y);
        let reciprocal = m.bin(b, Bin::SDiv, one, denominator);
        m.cmp(b, pred::UNO, reciprocal, one);

        let strict = m.strict_fp_insts();
        assert!(is_strict(&strict, reciprocal));
        assert!(is_strict(&strict, denominator));
        assert!(is_strict(&strict, product));
    }

    #[test]
    fn strict_fp_traces_both_inputs_of_guarded_output_consumers() {
        for op in [Bin::Add, Bin::Sub, Bin::Mul] {
            let mut s = crate::emit::shader::Shader::new(false);
            let b = s.entry;
            let ptr = s.m.global("in", s.t.f32, 3);
            let [x, y] = std::array::from_fn(|_| s.m.load(b, ptr));
            let one = s.m.f32(1.0f32.to_bits());
            let denominator = s.m.bin(b, Bin::Add, x, one);
            let reciprocal = s.m.bin(b, Bin::SDiv, one, denominator);
            let scale = s.m.bin(b, Bin::Mul, x, y);
            let output = s.m.bin(b, op, reciprocal, scale);
            let zero = s.m.i32(0);
            let col = s.m.i8(0);
            s.op(
                b,
                "storeOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                5,
                &[zero, zero, col, output],
            );
            s.m.set_strict_outputs(vec![0]);

            let strict = s.m.strict_fp_insts();
            assert!(is_strict(&strict, output));
            assert!(is_strict(&strict, denominator));
            assert!(is_strict(&strict, scale));

            // Ordinary shading keeps the local guards without making their inputs strict.
            s.m.set_strict_outputs(vec![]);
            let local = s.m.strict_fp_insts();
            assert!(is_strict(&local, reciprocal));
            assert!(is_strict(&local, output));
            assert!(!is_strict(&local, denominator));
            assert!(!is_strict(&local, scale));
        }
    }

    #[test]
    fn strict_fp_propagates_non_finite_taint_beyond_two_hops() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("in", s.t.f32, 3);
        let x = s.m.load(b, ptr);
        let zero = s.m.f32(0.0f32.to_bits());
        let quarter = s.m.f32(0.25f32.to_bits());
        let one = s.m.f32(1.0f32.to_bits());
        let half = s.m.f32(0.5f32.to_bits());
        let inf = s.m.f32(f32::INFINITY.to_bits());
        let log0 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 23, &[zero]);
        let h1 = s.m.bin(b, Bin::Mul, log0, quarter);
        let h2 = s.m.bin(b, Bin::Add, h1, one);
        let h3 = s.m.bin(b, Bin::Mul, h2, half);
        let h4 = s.m.bin(b, Bin::Mul, h3, zero);
        let fmad = s.op(b, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[h3, zero, x]);
        let from_inf = s.m.bin(b, Bin::Add, x, inf);
        let clean = s.m.bin(b, Bin::Mul, x, half);
        // Integer exponent mask 0x7f80_0000 is Int(32), not Float +Inf.
        let i32_mask = s.m.i32(0x7f80_0000);
        let iptr = s.m.global("mask", s.t.i32, 3);
        let iv = s.m.load(b, iptr);
        let masked = s.m.bin(b, Bin::And, iv, i32_mask);
        let cast_f = s.m.cast(b, Cast::Bitcast, masked, s.t.f32);
        let after_mask = s.m.bin(b, Bin::Mul, cast_f, half);
        let strict = s.m.strict_fp_insts();
        for v in [h1, h2, h3, h4, fmad, from_inf] {
            assert!(is_strict(&strict, v));
        }
        assert!(!is_strict(&strict, clean));
        assert!(!is_strict(&strict, after_mask));
    }

    #[test]
    fn strict_fp_protects_sample_lod_and_discard_cones() {
        let mut s = crate::emit::shader::Shader::new(true);
        let b = s.entry;
        let ptr = s.m.global("in", s.t.f32, 3);
        let [u, v, alpha, shade] = std::array::from_fn(|_| s.m.load(b, ptr));
        let half = s.m.f32(0.5f32.to_bits());
        let cutoff = s.m.f32(0.5f32.to_bits());
        let uv_x = s.m.bin(b, Bin::Mul, u, half);
        let uv_y = s.m.bin(b, Bin::Add, v, half);
        let lod_x = s.m.bin(b, Bin::Mul, u, uv_x);
        let alpha_bias = s.m.bin(b, Bin::Sub, alpha, cutoff);
        let kill = s.m.cmp(b, pred::OLT, alpha_bias, cutoff);
        let shading = s.m.bin(b, Bin::Mul, shade, half);
        let tex = s.m.global("tex", s.t.handle, 0);
        let samp = s.m.global("samp", s.t.handle, 0);
        let h = s.m.load(b, tex);
        let sh = s.m.load(b, samp);
        let fu = s.m.undef(s.t.f32);
        let iu = s.m.undef(s.t.i32);
        let yes = s.m.bool(true);
        s.op(b, "sample.f32", Attr::ReadOnly, s.t.res_ret, 60, &[h, sh, uv_x, uv_y, fu, fu, iu, iu, iu, fu]);
        s.op(b, "calculateLOD.f32", Attr::ReadOnly, s.t.f32, 81, &[h, sh, lod_x, uv_y, fu, yes]);
        s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[kill]);
        let strict = s.m.strict_fp_insts();
        for v in [uv_x, uv_y, lod_x, alpha_bias] {
            assert!(is_strict(&strict, v));
        }
        assert!(!is_strict(&strict, shading));
    }

    #[test]
    fn writer_record_bytes_matches_record() {
        let payloads: &[(&[u64], &[u8])] = &[
            (&[], b""),
            (&[], b"dxil-ms-dx"),
            (&[0], b"dbg"),
            (&[42, 999], b"dx.op.rawBufferLoad.i32"),
            (
                &[],
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        ];
        for &(prefix, bytes) in payloads {
            let mut w_new = Writer::with_capacity(16);
            w_new.enter(MODULE_BLOCK, 3);
            w_new.record_bytes(6, prefix, bytes);
            w_new.exit();
            let got = w_new.finish();

            let mut w_ref = Writer::default();
            w_ref.enter(MODULE_BLOCK, 3);
            let mut ops = prefix.to_vec();
            ops.extend(bytes.iter().map(|&b| u64::from(b)));
            w_ref.record(6, &ops);
            w_ref.exit();
            assert_eq!(got, w_ref.finish());
        }
    }

    #[test]
    fn writer_preserves_nested_block_lengths_and_tail_padding() {
        let mut writer = Writer::default();
        writer.bytes(b"BC\xc0\xde");
        writer.enter(8, 3);
        writer.record(2, &[0, 31, 32, u64::MAX]);
        writer.enter(12, 4);
        writer.record_bytes(6, &[7], b"dx.op");
        writer.exit();
        writer.record(4, &[17, 63, 64]);
        writer.exit();
        writer.emit(5, 3);

        assert_eq!(
            writer.finish(),
            [
                0x42, 0x43, 0xc0, 0xde, 0x21, 0x0c, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
                0x13, 0x08, 0xe0, 0x03, 0x83, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0x27, 0x0c, 0x04, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x63,
                0x18, 0x07, 0x39, 0xe0, 0x83, 0x1b, 0xbc, 0x03, 0x3c, 0x00, 0x00, 0x23,
                0x86, 0xe8, 0x0f, 0x40, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
            ],
        );
    }

    #[test]
    fn primitive_type_cache_preserves_insertion_order_and_single_latches() {
        let mut m = Module::default();
        let f = m.float();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let void = m.void();
        assert_eq!(
            m.types,
            vec![
                TypeDef::Float,
                TypeDef::Int(32),
                TypeDef::Int(1),
                TypeDef::Int(8),
                TypeDef::Void,
            ]
        );
        assert_eq!(m.float(), f);
        assert_eq!(m.int(32), i32t);
        assert_eq!(m.int(1), i1t);
        assert_eq!(m.int(8), i8t);
        assert_eq!(m.void(), void);

        // Nested loop with shared latch (triggers split_shared_latches + unify_latches).
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let outer = m.new_block();
        let inner = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let zero = m.i32(0);
        let one = m.i32(1);
        let p_outer = m.phi(outer, i32t);
        let p_inner = m.phi(inner, i32t);
        let next = m.bin(latch, Bin::Add, p_inner, one);
        let c1 = m.cmp(latch, pred::IULT, next, one);
        let c2 = m.cmp(outer, pred::EQ, p_outer, zero);
        m.terminate(entry, Term::Br(outer));
        m.terminate(outer, Term::CondBr(c2, inner, exit));
        m.terminate(inner, Term::Br(latch));
        m.terminate(latch, Term::CondBr(c1, inner, outer));
        m.terminate(exit, Term::Ret);
        m.set_phi(p_outer, vec![(zero, entry), (next, latch)]);
        m.set_phi(p_inner, vec![(p_outer, outer), (next, latch)]);

        m.single_latches();
        let bytes = m.write();
        assert!(bytes.starts_with(b"BC\xC0\xDE"));
    }

    #[test]
    fn strict_fp_own3_narrows_int_compares_to_ieee_checks() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("in", s.t.f32, 3);
        let [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10] = std::array::from_fn(|_| s.m.load(b, ptr));
        let half = s.m.f32(0.5f32.to_bits());
        let zero = s.m.i32(0);
        let k_abs = s.m.i32(0x7fff_ffff);
        let k_exp = s.m.i32(0x7f80_0000);
        let k_sign = s.m.i32(0x8000_0000);
        let k_23 = s.m.i32(23);
        let k_ff = s.m.i32(0xff);
        let k_other_mask = s.m.i32(0x00ff_ffff);

        // Bare `asuint(packed) == 0`, `!= 0`, and unrelated masked zero checks must NOT taint.
        let packed_eq = s.m.bin(b, Bin::Mul, x0, half);
        let packed_eq_bits = s.m.cast(b, Cast::Bitcast, packed_eq, s.t.i32);
        s.m.cmp(b, pred::EQ, packed_eq_bits, zero);

        let packed_ne = s.m.bin(b, Bin::Mul, x1, half);
        let packed_ne_bits = s.m.cast(b, Cast::Bitcast, packed_ne, s.t.i32);
        s.m.cmp(b, pred::NE, packed_ne_bits, zero);

        let packed_other = s.m.bin(b, Bin::Mul, x2, half);
        let packed_other_bits = s.m.cast(b, Cast::Bitcast, packed_other, s.t.i32);
        let packed_other_masked = s.m.bin(b, Bin::And, packed_other_bits, k_other_mask);
        s.m.cmp(b, pred::EQ, packed_other_masked, zero);

        // Title-emitted IEEE bit-tests and `note_class_input` MUST still taint.
        let f_nan = s.m.bin(b, Bin::Mul, x3, half);
        let f_nan_bits = s.m.cast(b, Cast::Bitcast, f_nan, s.t.i32);
        let f_nan_abs = s.m.bin(b, Bin::And, f_nan_bits, k_abs);
        s.m.cmp(b, pred::IUGT, f_nan_abs, k_exp);

        let f_exp = s.m.bin(b, Bin::Mul, x4, half);
        let f_exp_bits = s.m.cast(b, Cast::Bitcast, f_exp, s.t.i32);
        let f_exp_sh = s.m.bin(b, Bin::LShr, f_exp_bits, k_23);
        let f_exp_byte = s.m.bin(b, Bin::And, f_exp_sh, k_ff);
        s.m.cmp(b, pred::EQ, f_exp_byte, k_ff);

        let f_neg = s.m.bin(b, Bin::Mul, x5, half);
        let f_neg_bits = s.m.cast(b, Cast::Bitcast, f_neg, s.t.i32);
        s.m.cmp(b, pred::SLT, f_neg_bits, zero);

        let f_exp_zero = s.m.bin(b, Bin::Mul, x6, half);
        let f_exp_zero_bits = s.m.cast(b, Cast::Bitcast, f_exp_zero, s.t.i32);
        let f_exp_zero_m = s.m.bin(b, Bin::And, f_exp_zero_bits, k_exp);
        s.m.cmp(b, pred::EQ, f_exp_zero_m, zero);

        let f_abs_zero = s.m.bin(b, Bin::Mul, x7, half);
        let f_abs_zero_bits = s.m.cast(b, Cast::Bitcast, f_abs_zero, s.t.i32);
        let f_abs_zero_m = s.m.bin(b, Bin::And, f_abs_zero_bits, k_abs);
        s.m.cmp(b, pred::EQ, zero, f_abs_zero_m);

        let f_sign_zero = s.m.bin(b, Bin::Mul, x8, half);
        let f_sign_zero_bits = s.m.cast(b, Cast::Bitcast, f_sign_zero, s.t.i32);
        let f_sign_zero_m = s.m.bin(b, Bin::And, f_sign_zero_bits, k_sign);
        s.m.cmp(b, pred::NE, f_sign_zero_m, zero);

        let f_neg_swap = s.m.bin(b, Bin::Mul, x9, half);
        let f_neg_swap_bits = s.m.cast(b, Cast::Bitcast, f_neg_swap, s.t.i32);
        s.m.cmp(b, pred::SGT, zero, f_neg_swap_bits);

        let f_noted = s.m.bin(b, Bin::Mul, x10, half);
        let f_noted_bits = s.m.cast(b, Cast::Bitcast, f_noted, s.t.i32);
        s.m.note_class_input(f_noted_bits);

        let strict = s.m.strict_fp_insts();
        for v in [packed_eq, packed_ne, packed_other] {
            assert!(!is_strict(&strict, v));
        }
        for v in [
            f_nan,
            f_exp,
            f_neg,
            f_exp_zero,
            f_abs_zero,
            f_sign_zero,
            f_neg_swap,
            f_noted,
        ] {
            assert!(is_strict(&strict, v));
        }
    }

    #[test]
    fn strict_fp_scopes_stores_by_global_and_proves_bounded_exp_and_depth4() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let in_ptr = s.m.global("in", s.t.f32, 3);
        let [x, y] = std::array::from_fn(|_| s.m.load(b, in_ptr));
        let idx_ptr = s.m.global("idx", s.t.i32, 3);
        let idx = s.m.load(b, idx_ptr);
        let zero_i = s.m.i32(0);
        let half = s.m.f32(0.5f32.to_bits());
        let one = s.m.f32(1.0f32.to_bits());
        let eps = s.m.f32(1e-5f32.to_bits());
        let neg10 = s.m.f32((-10.0f32).to_bits());
        let c80 = s.m.f32(80.0f32.to_bits());
        let c120 = s.m.f32(120.0f32.to_bits());
        let c128 = s.m.f32(128.0f32.to_bits());

        let arr = s.m.array(2, s.t.f32);
        let tbl_init = s.m.aggregate(arr, &[one, half]);
        let tbl = s.m.constant_global("tbl", tbl_init);
        let lds_a = s.m.global("lds_a", arr, 3);
        let lds_b = s.m.global("lds_b", arr, 3);
        let p_tbl = s.m.element(b, tbl, idx);
        let p_a = s.m.element(b, lds_a, idx);
        let p_b = s.m.element(b, lds_b, idx);

        let a_val = s.m.bin(b, Bin::Mul, x, half);
        let b_val = s.m.bin(b, Bin::Mul, y, half);
        s.m.store(b, p_a, a_val);
        s.m.store(b, p_b, b_val);

        // Constant-table load does not seed any store.
        let tbl_val = s.m.load(b, p_tbl);
        s.m.cmp(b, pred::UNO, tbl_val, one);
        let strict = s.m.strict_fp_insts();
        assert!(!is_strict(&strict, a_val));
        assert!(!is_strict(&strict, b_val));

        // Disjoint global load seeds only matching global's stores.
        let load_a = s.m.load(b, p_a);
        s.m.cmp(b, pred::UNO, load_a, one);
        let strict = s.m.strict_fp_insts();
        assert!(is_strict(&strict, a_val));
        assert!(!is_strict(&strict, b_val));

        // Exp(FMin(x, k)) for finite k <= 120.0 and depth-4 finite chains stay non-strict.
        let min80 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[x, c80]);
        let exp80 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 21, &[min80]);
        let mul80 = s.m.bin(b, Bin::Mul, exp80, half);
        let min120 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[c120, x]);
        let exp120 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 21, &[min120]);
        let mul120 = s.m.bin(b, Bin::Mul, exp120, half);
        let min128 = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[x, c128]);
        let exp128 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 21, &[min128]);
        let mul128 = s.m.bin(b, Bin::Mul, exp128, half);
        let sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[x]);
        let scaled = s.m.bin(b, Bin::Mul, sat, neg10);
        let exp_sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 21, &[scaled]);
        let mul_sat = s.m.bin(b, Bin::Mul, exp_sat, half);
        let sq = s.m.bin(b, Bin::Mul, x, x);
        let sq_eps = s.m.bin(b, Bin::Add, sq, eps);
        let log_sq = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 23, &[sq_eps]);
        let mul_log = s.m.bin(b, Bin::Mul, log_sq, half);
        let sq_sat = s.m.bin(b, Bin::Mul, sat, sat);
        let sq_sat_eps = s.m.bin(b, Bin::Add, sq_sat, eps);
        let log_sq_sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 23, &[sq_sat_eps]);
        let mul_log_sat = s.m.bin(b, Bin::Mul, log_sq_sat, half);

        let strict = s.m.strict_fp_insts();
        for v in [mul80, mul120, mul_sat, mul_log_sat] {
            assert!(!is_strict(&strict, v));
        }
        assert!(is_strict(&strict, mul_log));
        assert!(is_strict(&strict, mul128));

        // Unresolvable load pointer falls back to seeding all stores.
        let cond = s.m.cmp(b, pred::EQ, idx, zero_i);
        let p_sel = s.m.select(b, cond, p_a, p_b);
        let load_sel = s.m.load(b, p_sel);
        s.m.cmp(b, pred::UNO, load_sel, one);
        let strict = s.m.strict_fp_insts();
        assert!(is_strict(&strict, a_val));
        assert!(is_strict(&strict, b_val));
    }

    #[test]
    fn unbounded_load_is_not_provably_finite_or_nonneg_or_positive() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let ptr = s.m.global("in", s.t.f32, 3);
        let x = s.m.load(b, ptr);
        let one = s.m.f32(1.0f32.to_bits());
        let eps = s.m.f32(1e-5f32.to_bits());
        let nan = s.m.f32(f32::NAN.to_bits());
        let inf = s.m.f32(f32::INFINITY.to_bits());
        let max_f = s.m.f32(f32::MAX.to_bits());
        let overflow_mul = s.m.bin(b, Bin::Mul, max_f, max_f);

        let sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[x]);
        let fabs_x = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[x]);
        let exp_x = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 21, &[x]);
        let frac_x = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 22, &[x]);
        let sq_x = s.m.bin(b, Bin::Mul, x, x);
        let sq_x_eps = s.m.bin(b, Bin::Add, sq_x, eps);
        let fmad_x = s.op(b, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[x, x, eps]);

        let fabs_sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[sat]);
        let exp_sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 21, &[sat]);
        let frac_sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 22, &[sat]);
        let sq_sat = s.m.bin(b, Bin::Mul, sat, sat);
        let fmad_sat = s.op(b, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[sat, sat, eps]);

        assert!(!s.m.is_provably_finite(x, 6));
        assert!(!s.m.is_provably_finite(one, 0));
        assert!(s.m.is_provably_finite(one, 1));
        assert!(!s.m.is_provably_finite(sat, 0));
        assert!(s.m.is_provably_finite(sat, 1));
        assert!(!s.m.is_provably_finite(nan, 4));
        assert!(!s.m.is_provably_finite(inf, 4));
        assert!(!s.m.is_provably_finite(overflow_mul, 4));
        assert!(!s.m.is_provably_finite(frac_sat, 4));

        for v in [sq_x, fabs_x, exp_x, frac_x, fmad_x] {
            assert!(!s.m.is_nonneg_not_nan(v, 6));
        }
        assert!(s.m.min_positive_bound(sq_x_eps, 6).is_none());
        assert!(s.m.min_positive_bound(fmad_x, 6).is_none());

        for v in [sq_sat, fabs_sat, exp_sat, frac_sat] {
            assert!(s.m.is_nonneg_not_nan(v, 6));
        }
        assert_eq!(s.m.min_positive_bound(fmad_sat, 6), Some(1e-5f32));
    }

    #[test]
    fn fma_precision_counterexample_and_ftz_positivity() {
        let mut s = crate::emit::shader::Shader::new(false);
        let b = s.entry;
        let a = s.m.f32(0x3F80_0001); // 1.0 + 2^-23
        let c_b = s.m.f32(0x3F7F_FFFE); // 1.0 - 2^-23
        let neg1 = s.m.f32((-1.0f32).to_bits());
        let fma = s.op(b, "tertiary.f32", Attr::ReadNone, s.t.f32, 46, &[a, c_b, neg1]);
        let sq = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 24, &[fma]);

        // Exact a*b + c = -2^-46 < 0, so sqrt(fma) may be NaN.
        let (lo, _hi) = s.m.float_bounds(fma, 4).expect("fma of finite constants is finite");
        assert!(lo < 0.0, "expected negative lower bound on fma, got {lo}");
        assert!(!s.m.is_provably_finite(sq, 4));

        // Subnormal 1e-40 flushes to 0 under FTZ.
        let sub = s.m.f32(1e-40f32.to_bits());
        let neg_sub = s.m.f32((-1e-40f32).to_bits());
        let ptr = s.m.global("in_ftz", s.t.f32, 3);
        let x = s.m.load(b, ptr);
        let max_sub = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[x, sub]);
        let min_neg_sub = s.op(b, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[x, neg_sub]);
        assert!(s.m.min_positive_bound(sub, 4).is_none());
        assert!(s.m.min_positive_bound(max_sub, 4).is_none());
        assert!(!s.m.is_provably_nonzero_float(sub, 4));
        assert!(!s.m.is_provably_nonzero_float(max_sub, 4));
        assert!(!s.m.is_provably_nonzero_float(min_neg_sub, 4));
        let min_norm = s.m.f32(f32::MIN_POSITIVE.to_bits());
        assert_eq!(
            s.m.min_positive_bound(min_norm, 4),
            Some(f32::MIN_POSITIVE)
        );
    }

    #[test]
    fn guard_atomic_on_cond_splits_block_and_updates_phi_preds() {
        let mut s = crate::emit::shader::Shader::new(false);
        let e = s.entry;
        let next = s.m.new_block();
        let arr = s.m.array(4, s.t.i32);
        let lds = s.m.global("lds", arr, 3);
        let k0 = s.m.i32(0);
        let k32 = s.m.i32(32);
        let ptr = s.m.element(e, lds, k0);
        s.m.store(e, ptr, k0);
        let lane = s.op(e, "waveGetLaneIndex", Attr::ReadOnly, s.t.i32, 111, &[]);
        let first = s.m.cmp(e, pred::EQ, lane, k0);
        let old = s.m.atomic(e, Rmw::Add, ptr, k32);
        let V::Inst(old_id) = old else { unreachable!() };
        let base = s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[old]);
        let V::Inst(base_id) = base else { unreachable!() };
        s.m.terminate(e, Term::Br(next));

        let p_next = s.m.phi(next, s.t.i32);
        let V::Inst(p_next_id) = p_next else { unreachable!() };
        s.m.set_phi(p_next, vec![(base, e)]);
        s.m.store(next, ptr, p_next);
        s.m.terminate(next, Term::Ret);

        let (then_blk, cont_blk) = s
            .m
            .guard_atomic_on_cond(e, first, old_id, k0)
            .expect("atomic should be split into guarded block");

        assert_eq!(s.m.blocks[e].term, Some(Term::CondBr(first, then_blk, cont_blk)));
        assert!(!s.m.blocks[e].body.contains(&old_id));
        assert_eq!(s.m.blocks[then_blk].body, vec![old_id]);
        assert_eq!(s.m.blocks[then_blk].term, Some(Term::Br(cont_blk)));
        assert_eq!(s.m.blocks[cont_blk].phis.len(), 1);
        let phi_id = s.m.blocks[cont_blk].phis[0];
        let phi = V::Inst(phi_id);
        assert!(matches!(
            &s.m.insts[phi_id as usize].op,
            Op::Phi(arms) if arms == &vec![(k0, e), (old, then_blk)]
        ));
        assert_eq!(s.m.blocks[cont_blk].body, vec![base_id]);
        assert_eq!(s.m.blocks[cont_blk].term, Some(Term::Br(next)));
        assert!(matches!(
            &s.m.insts[base_id as usize].op,
            Op::Call(_, args) if args.get(1) == Some(&phi)
        ));
        assert!(matches!(
            &s.m.insts[p_next_id as usize].op,
            Op::Phi(arms) if arms == &vec![(base, cont_blk)]
        ));
    }

    #[test]
    fn extract_reuse_stays_in_block_and_lane() {
        let mut m = Module::default();
        let a = m.new_block();
        let b = m.new_block();
        let ty = m.int(32);
        let pair = m.array(2, ty);
        let value = m.push(a, pair, Op::Phi(Vec::new()));
        let first = m.extract(a, value, 0);
        assert_eq!(first, m.extract(a, value, 0));
        assert_ne!(first, m.extract(a, value, 1));
        assert_ne!(first, m.extract(b, value, 0));
    }

    #[test]
    fn identities_are_integer_only_and_selects_preserve_the_chosen_value() {
        let mut m = Module::default();
        let block = m.new_block();
        let (x, zero, ones, one) = (m.i32(17), m.i32(0), m.i32(u32::MAX), m.i32(1));
        let (yes, no) = (m.bool(true), m.bool(false));
        assert_eq!(m.bin(block, Bin::And, x, ones), x);
        assert_eq!(m.bin(block, Bin::Mul, one, x), x);
        assert_eq!(m.bin(block, Bin::Shl, x, zero), x);
        assert_eq!(m.select(block, yes, x, zero), x);
        assert_eq!(m.select(block, no, x, zero), zero);
        let (a, b) = (m.f32(0x80000000), m.f32(0));
        assert!(matches!(m.bin(block, Bin::Add, a, b), V::Inst(_)));
    }
}
