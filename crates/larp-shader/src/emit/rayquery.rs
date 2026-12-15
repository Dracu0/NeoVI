//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
//! of the sites with a candidate body (diagnostics builds).
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; t min <= t max):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//! ```

use super::super::sites::{self, Kind, Meaning, RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES, SPARES, Synthetic, Tmin, USER_RTAS};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Term, V, Why, pred};
use crate::native::RootType;

/// The farthest an origin's or direction's coordinate may be from 0 for its ray to be traced,
/// as the structures' own positions and transforms have it (clancy 34c733f0cb, GPL-3.0-or-later).
const RAY_REACH: f32 = 1e10;
/// A direction with no coordinate past this from 0 is none.
const RAY_STILL: f32 = 1e-20;

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by
/// `larp-gpu::rt` contain triangle geometry only (no procedural AABBs), so
/// setting this static flag lets the GPU driver/RT cores take the hardware
/// triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    handle: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

/// Validate, trace and sample the same interval in both traversal paths.
/// A negative t min (-0 and -inf included) becomes +0; NaNs are left for ray_valid to
/// reject. Decided on the bits: a float compare on a host that flushes denormals reads a
/// positive denormal t min as <= 0, where `ray_valid` keeps it (larp #4550).
pub(super) fn clamp_tmin(s: &mut super::Shader, c: usize, bits: V) -> V {
    // Negative and not NaN: 0x8000_0000 <= bits <= 0xff80_0000 (unsigned),
    // equivalent mod 2^32 to (bits - 0x8000_0000) <= 0x7f80_0000.
    s.m.note_class_input(bits);
    let sign = s.m.i32(0x8000_0000);
    let range = s.m.i32(0x7f80_0000);
    let shifted = s.m.bin(c, Bin::Sub, bits, sign);
    let negative = s.m.cmp(c, pred::IULE, shifted, range);
    let zero_bits = s.m.i32(0);
    s.m.select(c, negative, zero_bits, bits)
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for k in 0..SPARES {
                    self.write_placed(inst, Reg::V(s.spare + k), zero, None);
                }
                Ok(())
            }
            Kind::Query => {
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, s, site, guard)?;
                for &(reg, meaning) in site.outputs {
                    let v = self.output(inst, reg, meaning, q.hit, q.t)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    /// The value of output `reg` with this meaning after the query: `hit` and the committed
    /// t (when the site gives it), the register's value at E read from `inst`.
    fn output(&mut self, inst: &Inst, reg: u8, meaning: Meaning, hit: V, t: Option<V>) -> Result<V, Why> {
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        Ok(match meaning {
            Meaning::Hit => self.s.m.select(self.cur, hit, one, zero),
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let entry = inst.read(Reg::V(reg)).ok_or("an unread committed-t output")?;
                let entry = self.i32_of(entry)?;
                let t = t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, hit, t, entry)
            }
            _ => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// The query of site `s` in the lanes `guard` lets through ([`Traced`]). Ends in a block
    /// of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { handle, tmax, origin, direction, tmin, ray } = self.site_ray(inst, s, site)?;
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let fls = self.s.m.bool(false);
        let no_t = self.s.m.f32(0);
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let valid = self.ray_valid(tmin, tmax, ray[6], ray[7], origin, direction);
        let (trace, walk, done, join) =
            (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(valid, trace, join));
        let flags = self.s.m.i32(site.flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        let mask = self.s.m.i32(site.mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        self.s.m.terminate(trace, Term::Br(walk));
        // Every candidate is an opaque triangle: nothing to decide between the steps.
        let more = self.s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        self.s.m.terminate(walk, Term::CondBr(more, walk, done));
        let status = self.s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(done, pred::EQ, status, one);
        // (CommittedRayT) On Intel Xe2 under Windows (LARP_COMMITTED_GUARD, larpcity-neo 9b96336382),
        // only read CommittedRayT inside a block guarded by `hit`.
        let split_t = site.needs_t() && super::committed_guard();
        let (read_t, t_hit) = if split_t {
            let r = self.s.m.new_block();
            self.s.m.terminate(done, Term::CondBr(hit, r, join));
            (r, self.s.m.bool(true))
        } else {
            (done, hit)
        };
        let t = site.needs_t().then(|| self.s.op(read_t, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]));
        self.s.m.terminate(read_t, Term::Br(join));
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        if split_t {
            self.s.m.set_phi(phi, vec![(t_hit, read_t), (fls, done), (fls, c)]);
        } else {
            self.s.m.set_phi(phi, vec![(hit, done), (fls, c)]);
        }
        let mut values = vec![(phi, fls)];
        if let Some(t) = t {
            let phi_t = self.s.m.phi(join, f32t);
            if split_t {
                self.s.m.set_phi(phi_t, vec![(t, read_t), (no_t, done), (no_t, c)]);
            } else {
                self.s.m.set_phi(phi_t, vec![(t, done), (no_t, c)]);
            }
            values.push((phi_t, no_t));
        }
        let out = self.end_guarded(gate, &values);
        Ok(Traced { hit: out[0], t: t.map(|_| out[1]) })
    }

    /// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site) -> Result<Ray, Why> {
        let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
        if k >= u32::from(RTAS_VIEWS) {
            return Err("more structure views in a program than structure slots");
        }
        // The structure the site's view names: the host's, bound at `t<SLOT_RTAS + k>`; the
        // user-data dword tells the host which view that is.
        let (slot, dword) = self.rtas_view(site.view)?;
        self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
        let handle = self.s.rtas_handle(SLOT_RTAS + k as u8);
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(if f <= 0.0 { 0 } else { f.to_bits() }),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                let bits = self.i32_of(v)?;
                clamp_tmin(&mut self.s, self.cur, bits)
            }
        };
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            handle,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
        })
    }

    /// Whether the ray is valid: every input ordered, t min <= t max, every origin/direction
    /// component strictly inside `(-RAY_REACH, RAY_REACH)` (rejecting NaN/Inf), and at least one
    /// direction component with `|d| > RAY_STILL` (in `self.cur`; clancy 34c733f0cb).
    /// t min <= t max is compared on the endpoints' bits (two's-complement `SLE` with -0
    /// mapped to +0; safe because every caller clamps `tmin` into `[+0.0, +inf]` when
    /// `ORD(tmin, tmax)` holds), so the guard agrees with the range the host traces even
    /// where the GPU's float compare flushes subnormals to zero (SousaTrashBin/larp 188da6b,
    /// larp #4550).
    fn ray_valid(&mut self, tmin: V, tmax: V, tmin_bits: V, tmax_bits: V, origin: [V; 3], direction: [V; 3]) -> V {
        let c = self.cur;
        self.s.m.note_class_input(tmin_bits);
        self.s.m.note_class_input(tmax_bits);
        let neg_zero = self.s.m.i32((-0.0_f32).to_bits());
        let zero = self.s.m.i32(0);
        let is_neg_zero = self.s.m.cmp(c, pred::EQ, tmax_bits, neg_zero);
        let hi = self.s.m.select(c, is_neg_zero, zero, tmax_bits);
        let in_order = self.s.m.cmp(c, pred::SLE, tmin_bits, hi);
        let ordered = self.s.m.cmp(c, pred::ORD, tmin, tmax);
        let mut valid = self.s.m.bin(c, Bin::And, ordered, in_order);
        let (reach, back) = (self.s.m.f32(RAY_REACH.to_bits()), self.s.m.f32((-RAY_REACH).to_bits()));
        for &v in origin.iter().chain(&direction) {
            // (false for NaN and +/-Inf)
            let under = self.s.m.cmp(c, pred::OLT, v, reach);
            let over = self.s.m.cmp(c, pred::OGT, v, back);
            valid = self.s.m.bin(c, Bin::And, valid, under);
            valid = self.s.m.bin(c, Bin::And, valid, over);
        }
        let (still, still_back) = (self.s.m.f32(RAY_STILL.to_bits()), self.s.m.f32((-RAY_STILL).to_bits()));
        let mut goes = None;
        for &v in &direction {
            for (p, by) in [(pred::OGT, still), (pred::OLT, still_back)] {
                let moves = self.s.m.cmp(c, p, v, by);
                goes = Some(match goes {
                    None => moves,
                    Some(g) => self.s.m.bin(c, Bin::Or, g, moves),
                });
            }
        }
        let goes = goes.expect("a direction has coordinates");
        self.s.m.bin(c, Bin::And, valid, goes)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
            .ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid; diagnostics builds count them.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { handle, tmax, origin, direction, tmin, ray } = self.site_ray(inst, s, site)?;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let flags = self.s.m.i32(site.flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        let valid = self.ray_valid(tmin, tmax, ray[6], ray[7], origin, direction);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let mask = self.s.m.i32(site.mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        if sites::counted() {
            self.body_count(trace, s, 0);
        }
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray });
        Ok(())
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8]), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray))
    }

    /// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
    /// that traced), else 0, in every lane; diagnostics builds count the candidates.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, traced, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let fls = self.s.m.bool(false);
        let mut into = vec![(fls, c), (more, step)];
        if sites::counted() {
            let count = self.s.m.new_block();
            self.s.m.terminate(step, Term::CondBr(more, count, join));
            self.body_count(count, s, 1);
            self.s.m.terminate(count, Term::Br(join));
            into.push((more, count));
        } else {
            self.s.m.terminate(step, Term::Br(join));
        }
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, into);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The field registers' values from the query's getters (`committed`: the committed
    /// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`,
    /// together with the unshifted geometry index (opcode 203 or 209).
    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> (Vec<V>, V) {
        let i32t = self.s.t.i32;
        // (Candidate / Committed InstanceID, InstanceContributionToHitGroupIndex,
        // InstanceIndex, GeometryIndex, PrimitiveIndex)
        let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
        let mut out = Vec::with_capacity(ops.len());
        let mut geometry = None;
        for (slot, &(candidate, commit)) in ops.iter().enumerate() {
            let op = if committed { commit } else { candidate };
            let mut v = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
            if slot == 3 {
                geometry = Some(v);
                // (the geometry's word holds its index from bit 8)
                let eight = self.s.m.i32(8);
                v = self.s.m.bin(c, Bin::Shl, v, eight);
            }
            out.push(v);
        }
        (out, geometry.unwrap())
    }

    /// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
        [bi, bj]
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]);
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t),
                Meaning::HitKind => self.hit_kind(c, front),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg));
            values.push((v, zero));
        }
        for (reg, v) in s.candidate_fields().into_iter().zip(self.query_fields(c, rq, false).0) {
            regs.push(reg);
            values.push((v, zero));
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard; diagnostics builds count the commits.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let c = self.cur;
        let (p, value) = match body.commit {
            sites::Commit::Eq(k) => (pred::EQ, k),
            sites::Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        if sites::counted() {
            self.body_count(commit, s, 2);
        }
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        Ok(())
    }

    /// At X', under the guard: the outputs and the committed field registers from the
    /// committed hit, in lanes that traced; a miss elsewhere. Diagnostics builds count the
    /// hits and keep samples of them.
    fn ray_committed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let (rq, traced, ray) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let needs_sample = sites::counted() && s.site < SAMPLE_SITES;
        let (fls, zero, no_t) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.f32(0));
        // On Intel Xe2 under Windows (LARP_COMMITTED_GUARD, larpcity-neo 9b96336382),
        // only read committed fields inside the hit block.
        let (t, front, bary, fields, geometry) = if super::committed_guard() {
            let (read, after_hit) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(d, Term::CondBr(hit, read, after_hit));
            let t = self.s.op(read, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
            let front = self.s.op(read, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
            let bary = needs_bary.then(|| self.query_barycentrics(read, rq, true));
            let (fields, geometry) = self.query_fields(read, rq, true);
            self.s.m.terminate(read, Term::Br(after_hit));
            self.cur = after_hit;
            let phi_t = self.s.m.phi(after_hit, f32t);
            self.s.m.set_phi(phi_t, vec![(t, read), (no_t, d)]);
            let phi_front = self.s.m.phi(after_hit, i1);
            self.s.m.set_phi(phi_front, vec![(front, read), (fls, d)]);
            let phi_bary = bary.map(|[bi, bj]| {
                let pi = self.s.m.phi(after_hit, f32t);
                let pj = self.s.m.phi(after_hit, f32t);
                self.s.m.set_phi(pi, vec![(bi, read), (no_t, d)]);
                self.s.m.set_phi(pj, vec![(bj, read), (no_t, d)]);
                [pi, pj]
            });
            let phi_fields: Vec<V> = fields
                .into_iter()
                .map(|v| {
                    let p = self.s.m.phi(after_hit, i32t);
                    self.s.m.set_phi(p, vec![(v, read), (zero, d)]);
                    p
                })
                .collect();
            let phi_geom = if needs_sample {
                let p = self.s.m.phi(after_hit, i32t);
                self.s.m.set_phi(p, vec![(geometry, read), (zero, d)]);
                p
            } else {
                zero
            };
            (phi_t, phi_front, phi_bary, phi_fields, phi_geom)
        } else {
            let t = self.s.op(d, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
            let front = self.s.op(d, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
            let bary = needs_bary.then(|| self.query_barycentrics(d, rq, true));
            let (fields, geometry) = self.query_fields(d, rq, true);
            (t, front, bary, fields, geometry)
        };
        let mut values = vec![(hit, fls), (t, no_t), (front, fls)];
        if needs_sample {
            values.push((geometry, zero));
        }
        values.extend(bary.iter().flatten().map(|&v| (v, no_t)));
        values.extend(fields.iter().map(|&v| (v, zero)));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let (hit, t, front) = (out[0], self.as_int(out[1]), out[2]);
        let mut at = 3;
        let geometry = if needs_sample {
            let g = out[at];
            at += 1;
            Some(g)
        } else {
            None
        };
        let bary_end = at + 2 * usize::from(needs_bary);
        let bary: Vec<V> = out[at..bary_end].iter().map(|&v| self.as_int(v)).collect();
        let fields: Vec<V> = out[bary_end..].iter().map(|&v| self.s.m.select(j, hit, v, zero)).collect();
        let kind = self.hit_kind(j, front);
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        regs.extend(s.committed_fields());
        vals.extend(fields.iter().copied());
        if sites::counted() {
            let (count, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(j, Term::CondBr(hit, count, after));
            self.body_count(count, s, 3);
            self.s.m.terminate(count, Term::Br(after));
            self.cur = after;
            if let Some(geometry) = geometry {
                let front = self.s.m.cast(after, Cast::ZExt, front, i32t);
                let [index, id, primitive] = [fields[2], fields[0], fields[4]];
                let geometry = self.s.m.select(after, hit, geometry, zero);
                let none = self.s.m.i32(0);
                let record: Vec<V> =
                    ray.iter().copied().chain([t, index, id, geometry, primitive, front, none, none]).collect();
                self.body_sample(s, hit, &record);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Adds 1 to cell `cell` of site `s`'s counts, in block `block`.
    fn body_count(&mut self, block: usize, s: Synthetic, cell: u32) {
        let i32t = self.s.t.i32;
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let byte = self.s.m.i32((s.site * 4 + cell) * 4);
        let iu = self.s.m.undef(i32t);
        self.s.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, byte, iu, iu, one]);
    }

    /// A site with a candidate body, at X': where it hit, the lane's sample ([`SAMPLES_AT`])
    /// if it is among the first: `record` (the ray, the committed hit's t, instance index,
    /// instance ID, geometry, primitive and front face, two dwords 0).
    fn body_sample(&mut self, s: Synthetic, hit: V, record: &[V]) {
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let area = SAMPLES_AT + s.site * SITE_SAMPLES;
        let (take, store, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(hit, take, join));
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (iu, zero, one, four) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(4));
        let counter = self.s.m.i32(area * 4);
        let n = self.s.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, counter, iu, iu, one]);
        let limit = self.s.m.i32(SAMPLES_KEPT);
        let room = self.s.m.cmp(take, pred::IULT, n, limit);
        self.s.m.terminate(take, Term::CondBr(room, store, join));
        let stride = self.s.m.i32(SAMPLE_DWORDS);
        let first = self.s.m.i32(area + 1);
        let at = self.s.m.bin(store, Bin::Mul, n, stride);
        let at = self.s.m.bin(store, Bin::Add, first, at);
        let at = self.s.m.bin(store, Bin::Mul, at, four);
        let (mask, align) = (self.s.m.i8(0xF), self.s.m.i32(4));
        for (q, quad) in record.chunks(4).enumerate() {
            let off = self.s.m.i32(16 * q as u32);
            let byte = self.s.m.bin(store, Bin::Add, at, off);
            let mut args = vec![h, byte, iu];
            args.extend(quad);
            args.extend([mask, align]);
            self.s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.s.m.terminate(store, Term::Br(join));
        self.cur = join;
    }
}
