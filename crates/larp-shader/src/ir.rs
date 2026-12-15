//! One-to-one SSA form of a native program (decision 0003, step 1).
//!
//! Every machine instruction becomes one [`Inst`], except scheduling-only
//! ones (`s_nop`, `s_waitcnt*`, `s_inst_prefetch`...), which are dropped.
//! Each register dword is a variable: a read names the [`Value`] it sees, a
//! write defines a new one, and [`Phi`]s merge values where control flow
//! joins. Nothing is raised: an instruction keeps its opcode and decoded
//! fields, so its exact semantics stay with it.
//!
//! Implicit operands are explicit: SCC, M0, and EXEC, which every vector
//! instruction reads. A write to a VGPR also reads the register's old value,
//! because lanes disabled in EXEC keep it.
//!
//! M0-relative VGPR access (`v_movrels/d/sd_b32`, `v_swaprel_b32`) names its
//! operand's whole possible range: from the encoded register up to the
//! program's VGPR count, all read (and all written, for a destination).

use crate::ShaderError;
use crate::gfx10::{self, Fields, Flow, Instruction, Operand};

/// One register dword. Scalar codes as in [`Operand::Scalar`]: 0-105 SGPRs,
/// 106/107 VCC, 108-123 trap temporaries, 124 M0, 126/127 EXEC. Codes from
/// [`PARKED`] up are scalars the compiler parked in VGPR lanes (`unspill`):
/// no machine instruction names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reg {
    S(u8),
    Scc,
    V(u8),
}

pub const VCC: u8 = 106;
pub const M0: u8 = 124;
pub const EXEC: u8 = 126;
/// The first scalar code past the machine's (0-127): see [`Reg`].
pub const PARKED: u8 = 128;

/// An SSA value: the content of one register dword (SCC: one bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub wave64: bool,
    /// VGPRs v0 up to this exist; bounds M0-relative access.
    pub vgprs: u16,
    /// In code order, then copies made to give every loop one entry; block 0
    /// is the entry.
    pub blocks: Vec<Block>,
    /// Registers read before any write, with their value on entry: what the
    /// hardware or a called fetch routine set up (user SGPRs, system values,
    /// vertex inputs).
    pub inputs: Vec<(Reg, Value)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Byte offset of the block's first machine instruction (shared by a
    /// block and its copies).
    pub offset: usize,
    pub preds: Vec<usize>,
    pub phis: Vec<Phi>,
    pub insts: Vec<Inst>,
    pub exit: Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Jump(usize),
    /// `s_cbranch_*`, the block's last instruction.
    Branch {
        taken: usize,
        not_taken: usize,
    },
    /// `s_endpgm` and its variants.
    End,
    /// `s_setpc_b64` to an address held in registers, e.g. the handover to
    /// the next half of a merged hardware stage.
    Indirect,
}

/// Inline successor list for a basic block's [`Exit`] (0..=2 edges),
/// avoiding heap `Vec` allocations during CFG traversals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Successors {
    items: [usize; 2],
    len: u8,
}

impl Successors {
    #[inline]
    fn one(b: usize) -> Self {
        Self { items: [b, 0], len: 1 }
    }
}

impl std::ops::Deref for Successors {
    type Target = [usize];
    #[inline]
    fn deref(&self) -> &[usize] {
        &self.items[..usize::from(self.len)]
    }
}

impl IntoIterator for Successors {
    type Item = usize;
    type IntoIter = std::iter::Take<std::array::IntoIter<usize, 2>>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter().take(usize::from(self.len))
    }
}

impl Exit {
    #[inline]
    pub fn successors(&self) -> Successors {
        match *self {
            Exit::Jump(b) => Successors { items: [b, 0], len: 1 },
            Exit::Branch { taken, not_taken } => Successors { items: [taken, not_taken], len: 2 },
            Exit::End | Exit::Indirect => Successors { items: [0, 0], len: 0 },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phi {
    pub reg: Reg,
    pub value: Value,
    /// One per predecessor, in [`Block::preds`] order.
    pub args: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub machine: Instruction,
    pub fields: Fields,
    /// Every register dword read, with the value it holds.
    pub reads: Vec<(Reg, Value)>,
    /// Every register dword written, with the value it receives.
    pub writes: Vec<(Reg, Value)>,
}

impl Inst {
    pub fn name(&self) -> &'static str {
        self.machine.name().unwrap_or("")
    }

    /// The value `reg` holds when this instruction reads it.
    pub fn read(&self, reg: Reg) -> Option<Value> {
        self.reads.iter().find(|r| r.0 == reg).map(|r| r.1)
    }

    /// The value this instruction writes to `reg`.
    pub fn write(&self, reg: Reg) -> Option<Value> {
        self.writes.iter().find(|w| w.0 == reg).map(|w| w.1)
    }
}

/// Decodes `code` and builds its SSA form; `vgprs` is the program's VGPR
/// count. Fails on instructions the IR cannot express yet
/// ([`ShaderError::Unsupported`]).
pub fn build(code: &[u8], wave64: bool, vgprs: u16) -> Result<Program, ShaderError> {
    let mut list = gfx10::decode(code)?;
    let lanes = 1 + u8::from(wave64);
    let isa = |offset, reason| ShaderError::Isa { offset, reason };

    let mut flows = Vec::with_capacity(list.len());
    let mut leaders = vec![0];
    for (i, inst) in list.iter().enumerate() {
        let flow = gfx10::control(inst, code.len(), |at| {
            list[..list.partition_point(|i| i.offset < at)].last()
        })?;
        if let Flow::Jump(t) | Flow::Branch(t) = flow {
            leaders.push(t);
        }
        if flow != Flow::Next
            && let Some(next) = list.get(i + 1)
        {
            leaders.push(next.offset);
        }
        flows.push(flow);
    }
    leaders.sort_unstable();
    leaders.dedup();
    let (parked, mut cached) = unspill(&mut list, &leaders, &flows, wave64, lanes, vgprs);
    let block_at = |offset: usize| {
        leaders
            .binary_search(&offset)
            .map_err(|_| isa(offset, "jump into a block"))
    };

    let mut blocks: Vec<Block> = leaders
        .iter()
        .map(|&offset| Block {
            offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        })
        .collect();
    let mut iter = list.into_iter().zip(flows).enumerate().peekable();
    while let Some((n, (machine, flow))) = iter.next() {
        let next = iter.peek().map(|(_, (m, _))| m.offset);
        let b = leaders.partition_point(|&l| l <= machine.offset) - 1;
        let name = machine.name().ok_or(ShaderError::Unsupported {
            offset: machine.offset,
            what: "unknown opcode",
        })?;
        let (fields, computed) = match cached.get_mut(n).and_then(Option::take) {
            Some(pair) => pair,
            None => {
                let mut fields = machine.fields(wave64);
                // A move to or from a scalar parked in a VGPR lane (`unspill`): its register
                // codes may be ones the machine word cannot hold.
                if let Ok(k) = parked.binary_search_by_key(&n, |m| m.0)
                    && let Fields::Sop { dst: Some(Operand::Scalar { code: to, .. }), src, .. } = &mut fields
                    && let Some(Operand::Scalar { code: from, .. }) = src.first_mut()
                {
                    (*to, *from) = (parked[k].1, parked[k].2);
                }
                let eff = effects(&machine, &fields, name, lanes, vgprs)?;
                (fields, eff)
            }
        };
        let fallthrough = || block_at(next.ok_or(isa(machine.offset, "falls off the code"))?);
        let ends = flow != Flow::Next || next.is_none_or(|n| leaders.binary_search(&n).is_ok());
        if ends {
            blocks[b].exit = match flow {
                Flow::Next => Exit::Jump(fallthrough()?),
                Flow::Jump(t) => Exit::Jump(block_at(t)?),
                Flow::Branch(t) => Exit::Branch {
                    taken: block_at(t)?,
                    not_taken: fallthrough()?,
                },
                Flow::Stop if name == "s_setpc_b64" => Exit::Indirect,
                Flow::Stop => Exit::End,
            };
        }
        if let Some((mut reads, writes)) = computed {
            // Lanes disabled in EXEC keep the old value.
            append_written_vgprs(&mut reads, &writes);
            let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, NONE)).collect();
            blocks[b].insts.push(Inst {
                machine,
                fields,
                reads: unset(reads),
                writes: unset(writes),
            });
        }
    }
    link(&mut blocks);
    if !blocks[0].preds.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a branch to the program entry",
        });
    }
    split_irreducible(&mut blocks)?;

    Ok(rename(blocks, wave64, vgprs))
}

/// Scalar registers the compiler parked in lanes of a VGPR, as scalar moves.
///
/// When it runs out of SGPRs the console compiler saves one in a lane of a
/// spare VGPR (`v_writelane_b32 vN, sX, K`) and takes it back later
/// (`v_readlane_b32 sX, vN, K`). A VGPR whose every use in the program is one
/// of those two forms with a constant lane is such a store: lane K of it is a
/// scalar register by another name. Each (VGPR, lane) gets a register code
/// the program does not use (the trap temporaries first, then SGPRs it never
/// names, then codes from [`PARKED`] up, which no machine word can hold), and
/// the save and the restore become `s_mov_b32` to and from it. Returns those
/// moves (index in `list`, destination code, source code) in order, for
/// `build` to put the codes into the decoded fields. They are then copies for
/// every later stage: a parked descriptor is traced to its load, and nothing
/// is left of a cross-lane operation, which a console wave run as two host
/// waves could not do where not every lane runs (the lane may be in the other
/// wave, or not running).
/// A register pair parked in two neighbouring lanes (a lane mask, a 64-bit
/// address) moves as a pair (`s_mov_b64`) when every save and every restore
/// of the two lanes come together, so a parked lane mask comes back as the
/// mask it is; otherwise its halves come back as two scalars. A lane that holds other
/// scalars elsewhere (the compiler reuses lanes) has such pairs all the same, one by one: a
/// save of a pair into two lanes and the restores that read exactly that save, with no write
/// to the lanes on the way ([`site_pairs`]; ported from our VIctory commit 077f9da, Bruno
/// Magalhães).
type CachedEffects = Option<(Fields, Option<Effects>)>;

fn unspill(
    list: &mut [gfx10::Instruction],
    leaders: &[usize],
    flows: &[Flow],
    wave64: bool,
    lanes: u8,
    vgprs: u16,
) -> (Vec<(usize, u8, u8)>, Vec<CachedEffects>) {
    /// `v_writelane_b32 vN, sX, K` / `v_readlane_b32 sX, vN, K`: (save, N, X, K).
    fn parked(inst: &gfx10::Instruction, fields: &Fields) -> Option<(bool, u8, u8, u32)> {
        let Fields::Valu(v) = fields else { return None };
        if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return None;
        }
        let lane = |op: &Operand| match *op {
            Operand::Const(c @ 128..=191) => Some(u32::from(c) - 128),
            _ => None,
        };
        match (inst.name()?, v.dst?, v.src.as_slice()) {
            ("v_writelane_b32", Operand::Vector { reg, .. }, [Operand::Scalar { code, .. }, k]) if *code < 105 => {
                Some((true, reg, *code, lane(k)?))
            }
            ("v_readlane_b32", Operand::Scalar { code, .. }, [Operand::Vector { reg, .. }, k]) if code < 105 => {
                Some((false, *reg, code, lane(k)?))
            }
            _ => None,
        }
    }
    // Fast path: scalar parking only ever matches `v_writelane_b32` or
    // `v_readlane_b32`. Skip the full `fields()` + `effects()` pass for the
    // common case where no lane spill/reload exists.
    if !list
        .iter()
        .any(|inst| matches!(inst.name(), Some("v_writelane_b32" | "v_readlane_b32")))
    {
        return (Vec::new(), Vec::new());
    }
    // VGPRs used by parking alone, the scalar codes the program uses, and
    // per instruction the scalar codes (< 128) it writes and reads.
    let mut stores = [false; 256];
    let mut other = [false; 256];
    let mut used = [false; 128];
    let mut parks: Vec<Option<Park>> = Vec::with_capacity(list.len());
    let mut written: Vec<u128> = Vec::with_capacity(list.len());
    let mut read: Vec<u128> = Vec::with_capacity(list.len());
    let mut cached: Vec<CachedEffects> = Vec::with_capacity(list.len());
    for inst in list.iter() {
        let Some(name) = inst.name() else {
            return (Vec::new(), Vec::new());
        };
        let fields = inst.fields(wave64);
        let park = parked(inst, &fields);
        let Ok(eff) = effects(inst, &fields, name, lanes, vgprs) else {
            return (Vec::new(), Vec::new());
        };
        let mut w_mask = 0u128;
        let mut r_mask = 0u128;
        if let Some((reads, writes)) = &eff {
            for &reg in writes {
                if let Reg::S(c) = reg
                    && c < 128
                {
                    w_mask |= 1u128 << c;
                }
            }
            for &reg in reads {
                if let Reg::S(c) = reg
                    && c < 128
                {
                    r_mask |= 1u128 << c;
                }
            }
            // An M0-relative read (`v_movrels_b32`) names every VGPR from its
            // base up; the compiler indexes a small array with it, never the
            // lanes it parks scalars in, so it does not make those VGPRs
            // ordinary ones. (Relative writes still do.)
            let relative = name == "v_movrels_b32";
            for &reg in reads {
                if relative && matches!(reg, Reg::V(_)) {
                    continue;
                }
                match reg {
                    Reg::S(c) => used[usize::from(c)] = true,
                    Reg::V(r) if park.is_some_and(|p| p.1 == r) => stores[usize::from(r)] = true,
                    Reg::V(r) => other[usize::from(r)] = true,
                    Reg::Scc => {}
                }
            }
            for &reg in writes {
                match reg {
                    Reg::S(c) => used[usize::from(c)] = true,
                    Reg::V(r) if park.is_some_and(|p| p.1 == r) => stores[usize::from(r)] = true,
                    Reg::V(r) => other[usize::from(r)] = true,
                    Reg::Scc => {}
                }
            }
        }
        parks.push(park);
        written.push(w_mask);
        read.push(r_mask);
        cached.push(Some((fields, eff)));
    }
    for park in &mut parks {
        if park.is_some_and(|p| other[usize::from(p.1)]) {
            *park = None;
        }
    }
    if parks.iter().all(Option::is_none) {
        return (Vec::new(), cached);
    }
    let mut is_leader = vec![false; list.len()];
    {
        let mut li = 0usize;
        for (i, inst) in list.iter().enumerate() {
            while li < leaders.len() && leaders[li] < inst.offset {
                li += 1;
            }
            if li < leaders.len() && leaders[li] == inst.offset {
                is_leader[i] = true;
            }
        }
    }
    // Lane pairs (register, lower lane) that always move together: each
    // save of the lower lane is followed, in the same block and before its
    // register changes, by the save of the next register into the next
    // lane; each restore of the lower lane is followed at once by the
    // restore of the next lane into the next register.
    // The second save may come any number of instructions after the first (the
    // compiler puts loads and constants between the two: five instructions later
    // in the ped mesh programs). Only wave64 programs have pairs: a wave32 mask
    // is one dword, and a pair move of it with its neighbour would hide it.
    let mut slots: Vec<(u8, u32)> = parks.iter().flatten().map(|p| (p.1, p.3)).collect();
    slots.sort_unstable();
    slots.dedup();
    let mut slot_sites: Vec<Vec<usize>> = vec![Vec::new(); slots.len()];
    let mut slot_of = vec![u32::MAX; list.len()];
    for (i, park) in parks.iter().enumerate() {
        if let Some(p) = *park {
            let s = slots.binary_search(&(p.1, p.3)).expect("slot listed");
            slot_sites[s].push(i);
            slot_of[i] = s as u32;
        }
    }
    // instruction -> the instruction that completes its pair (`u32::MAX` = none)
    let mut partner_of = vec![u32::MAX; list.len()];
    for (i, park) in parks.iter().enumerate() {
        let Some((save, reg, code, lane)) = *park else {
            continue;
        };
        let pair_bits = (1u128 << code) | (1u128 << (code + 1));
        let hi_bit = 1u128 << (code + 1);
        let mut j = i + 1;
        while j < list.len() && !is_leader[j] {
            if parks[j] == Some((save, reg, code + 1, lane + 1)) {
                partner_of[i] = j as u32;
                break;
            }
            let clash = if save {
                parks[j].is_some_and(|p| p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || (written[j] & pair_bits) != 0
            } else {
                // The second restore may come a few instructions later (the
                // compiler schedules other work between the two): the pair is
                // restored at the first, so nothing between may read or write
                // the second register, write the first, or save into the lanes.
                parks[j].is_some_and(|p| p.0 && p.1 == reg && (p.3 == lane || p.3 == lane + 1))
                    || (written[j] & pair_bits) != 0
                    || (read[j] & hi_bit) != 0
            };
            if clash {
                break;
            }
            j += 1;
        }
    }
    let mut pairs: Vec<(u8, u32)> = Vec::new();
    let mut is_pair_slot = vec![false; slots.len()];
    let mut is_upper_pair_slot = vec![false; slots.len()];
    let mut distinct = Vec::new();
    for (s_idx, &(reg, lane)) in slots.iter().enumerate() {
        if !wave64 || is_upper_pair_slot[s_idx] {
            continue;
        }
        let Ok(upper_idx) = slots.binary_search(&(reg, lane + 1)) else {
            continue;
        };
        let lower = &slot_sites[s_idx];
        let upper = slot_sites[upper_idx].len();
        if upper != lower.len() {
            continue;
        }
        distinct.clear();
        let mut all_some = true;
        for &i in lower {
            let p = partner_of[i];
            if p == u32::MAX {
                all_some = false;
                break;
            }
            distinct.push(p as usize);
        }
        if !all_some {
            continue;
        }
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() == lower.len() {
            pairs.push((reg, lane));
            is_pair_slot[s_idx] = true;
            is_upper_pair_slot[upper_idx] = true;
        }
    }
    // Codes for the parked scalars: the trap temporaries (108..=123), then
    // user SGPRs the program never names, from the top, then the codes past
    // the machine's (`PARKED`..=254; 255 stays unused so that the code after a
    // parked one always exists). A material resolve program parks up to 63
    // scalars and leaves about 20 machine codes unused.
    let past = usize::from(PARKED);
    let mut free = [false; 256];
    for c in (0..105).chain(108..=123) {
        free[c] = !used[c];
    }
    free[past..255].fill(true);
    let take_pair = |free: &mut [bool; 256]| {
        let c = (108..123)
            .chain((0..104).rev())
            .chain(past..254)
            .find(|&c| free[c] && free[c + 1])?;
        (free[c], free[c + 1]) = (false, false);
        Some(c as u8)
    };
    let mut slot_code: Vec<Option<u8>> = vec![None; slots.len()];
    for &(reg, lane) in &pairs {
        // Not enough spare codes: leave the program as it is.
        let Some(c) = take_pair(&mut free) else {
            return (Vec::new(), cached);
        };
        let lo = slots.binary_search(&(reg, lane)).expect("pair lo");
        let hi = slots.binary_search(&(reg, lane + 1)).expect("pair hi");
        slot_code[lo] = Some(c);
        slot_code[hi] = Some(c + 1);
    }
    let graph = BlockGraph::new(list, leaders, flows);
    let candidates: Vec<(usize, usize)> = (0..slots.len())
        .filter(|&s_idx| {
            if !wave64 || is_pair_slot[s_idx] || is_upper_pair_slot[s_idx] {
                return false;
            }
            let (reg, lane) = slots[s_idx];
            if lane > 0
                && let Ok(prev_idx) = slots.binary_search(&(reg, lane - 1))
                && is_pair_slot[prev_idx]
            {
                return false;
            }
            let Ok(upper_idx) = slots.binary_search(&(reg, lane + 1)) else {
                return false;
            };
            !is_pair_slot[upper_idx] && !is_upper_pair_slot[upper_idx]
        })
        .map(|s_idx| {
            let (reg, lane) = slots[s_idx];
            let upper_idx = slots.binary_search(&(reg, lane + 1)).expect("upper slot");
            (s_idx, upper_idx)
        })
        .collect();
    let mut webs = site_webs(&candidates, &slot_sites, &parks, &partner_of, &graph);
    // A code of its own for every parked lane that has none yet, from the codes `left` has free.
    // Adapted from @frizzynero (nerofrizzy/Whiskey v0.1.1).
    let single_codes = |mut left: [bool; 256]| -> Option<Vec<(usize, u8)>> {
        let mut out = Vec::new();
        for (s_idx, code) in slot_code.iter().enumerate() {
            if code.is_some() {
                continue;
            }
            let c = (108..=123)
                .chain((0..105).rev())
                .chain(past..255)
                .find(|&c| left[c])?;
            left[c] = false;
            out.push((s_idx, c as u8));
        }
        Some(out)
    };
    // The webs take their pairs first. If they don't all get one, or leave a lane without a
    // code, no web keeps any: their sites move one scalar at a time like the others.
    let mut after_webs = free;
    let web_codes: Option<Vec<u8>> = webs.iter().map(|_| take_pair(&mut after_webs)).collect();
    let fitted = web_codes.and_then(|c| Some((c, single_codes(after_webs)?)));
    let singles = match fitted {
        Some((web_codes, singles)) => {
            for (web, c) in webs.iter_mut().zip(web_codes) {
                web.code = c;
            }
            singles
        }
        None if !crate::paired_shadows() => return (Vec::new(), cached),
        None => {
            webs.clear();
            let Some(singles) = single_codes(free) else {
                return (Vec::new(), cached);
            };
            singles
        }
    };
    for (s_idx, c) in singles {
        slot_code[s_idx] = Some(c);
    }
    let mut in_web = vec![false; list.len()];
    for site in webs.iter().flat_map(WebPair::sites) {
        in_web[site] = true;
    }
    let put = |list: &mut [gfx10::Instruction],
               cached: &mut [CachedEffects],
               i: usize,
               encoding,
               opcode: u16,
               word: u32| {
        list[i] = gfx10::Instruction {
            offset: list[i].offset,
            encoding,
            opcode,
            words: vec![word],
        };
        cached[i] = None;
    };
    // `s_mov_b32` / `s_mov_b64 dst, src` (SOP1, opcodes 3 and 4); `s_nop`. A code
    // from `PARKED` up does not fit the word: s0 stands in for it there.
    let field = |code: u8| if code < PARKED { u32::from(code) } else { 0 };
    let mov = |wide: bool, dst: u8, src: u8| 0xBE80_0000 | field(dst) << 16 | (3 + u32::from(wide)) << 8 | field(src);
    const NOP: u32 = 0xBF80_0000;
    let mut edits: Vec<(usize, Option<(bool, u8, u8)>)> =
        webs.iter().flat_map(|w| w.edits(&parks)).collect();
    for i in 0..list.len() {
        let Some((save, _reg, code, _lane)) = parks[i] else {
            continue;
        };
        if in_web[i] {
            continue;
        }
        let s_idx = slot_of[i] as usize;
        let Some(slot) = slot_code[s_idx] else {
            return (Vec::new(), cached);
        };
        if is_pair_slot[s_idx] {
            let p = partner_of[i];
            if p == u32::MAX {
                return (Vec::new(), cached);
            }
            let j = p as usize;
            // A save moves the pair where its second half is saved; a
            // restore where its first half is restored.
            let (at, gone) = if save { (j, i) } else { (i, j) };
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((at, Some((true, dst, src))));
            edits.push((gone, None));
        } else if is_upper_pair_slot[s_idx] {
            // the upper half of a pair: moved with the lower
        } else {
            let (dst, src) = if save { (slot, code) } else { (code, slot) };
            edits.push((i, Some((false, dst, src))));
        }
    }
    let mut moves = Vec::new();
    for (i, edit) in edits {
        match edit {
            Some((wide, dst, src)) => {
                put(list, &mut cached, i, gfx10::Encoding::Sop1, 3 + u16::from(wide), mov(wide, dst, src));
                moves.push((i, dst, src));
            }
            None => put(list, &mut cached, i, gfx10::Encoding::Sopp, 0, NOP),
        }
    }
    moves.sort_unstable();
    (moves, cached)
}

/// `v_writelane_b32` / `v_readlane_b32` of a parked scalar, as [`unspill`] reads it:
/// (save, VGPR, scalar code, lane).
type Park = (bool, u8, u8, u32);

/// A pair of scalars saved into two lanes at some sites and restored from them at others,
/// and nothing else of those lanes' content touches (see [`site_pairs`]). Its sites, as
/// instruction indices: each save or restore of the first lane with the one of the second.
#[derive(Debug)]
struct WebPair {
    saves: Vec<(usize, usize)>,
    restores: Vec<(usize, usize)>,
    /// The scalar code the pair is parked in, with the one after it.
    code: u8,
}

impl WebPair {
    fn sites(&self) -> impl Iterator<Item = usize> + '_ {
        self.saves
            .iter()
            .chain(&self.restores)
            .flat_map(|&(a, b)| [a, b])
    }

    /// The pair moves that stand for its sites, and the no-ops that take the other halves'
    /// places: a save moves the pair where its second half is saved, a restore where its
    /// first half is restored.
    fn edits(&self, parks: &[Option<Park>]) -> Vec<(usize, Option<(bool, u8, u8)>)> {
        let code_of = |i: usize| parks[i].map_or(0, |p| p.2);
        let mut edits = Vec::new();
        for &(first, second) in &self.saves {
            edits.push((second, Some((true, self.code, code_of(first)))));
            edits.push((first, None));
        }
        for &(first, second) in &self.restores {
            edits.push((first, Some((true, code_of(first), self.code))));
            edits.push((second, None));
        }
        edits
    }
}

/// The blocks of the decoded code, as `build` cuts it: each instruction's block (an index into
/// the leaders) and each block's successors.
struct BlockGraph {
    block_of: Vec<usize>,
    succ: Vec<Vec<usize>>,
}

impl BlockGraph {
    fn new(list: &[gfx10::Instruction], leaders: &[usize], flows: &[Flow]) -> Self {
        let mut block_of = Vec::with_capacity(list.len());
        let mut b = 0usize;
        for inst in list {
            while b + 1 < leaders.len() && leaders[b + 1] <= inst.offset {
                b += 1;
            }
            block_of.push(b);
        }
        let mut succ = vec![Vec::new(); leaders.len()];
        let block_at = |offset: usize| leaders.binary_search(&offset).ok();
        for (i, flow) in flows.iter().enumerate() {
            let b = block_of[i];
            let fall = block_of.get(i + 1).copied();
            if fall == Some(b) {
                continue;
            }
            match *flow {
                Flow::Next => succ[b].extend(fall),
                Flow::Jump(t) => succ[b].extend(block_at(t)),
                Flow::Branch(t) => {
                    succ[b].extend(block_at(t));
                    succ[b].extend(fall);
                }
                Flow::Stop => {}
            }
        }
        Self { block_of, succ }
    }
}

/// The saves (bit k for the k-th, `entry` for none) that can reach the start of each block,
/// when the block `b` leaves only `last_save[b]` if it saves at all.
fn reach_blocks(graph: &BlockGraph, last_save: &[Option<u64>], entry: u64) -> Vec<u64> {
    let mut reach = vec![0u64; graph.succ.len()];
    reach[0] = entry;
    let mut changed = true;
    while changed {
        changed = false;
        for (b, succ) in graph.succ.iter().enumerate() {
            let out = last_save[b].unwrap_or(reach[b]);
            for &s in succ {
                let seen = reach[s];
                reach[s] |= out;
                changed |= reach[s] != seen;
            }
        }
    }
    reach
}

/// For each restore of the parked `slot` (VGPR, lane), the saves that can reach it: `None`
/// for the program's entry, where the lane holds nothing. Gives up (`None`) on a lane saved
/// too often for the sets to be bit masks.
fn reaching_saves(
    parks: &[Option<Park>],
    graph: &BlockGraph,
    slot_sites: &[usize],
) -> Option<Vec<(usize, Vec<Option<usize>>)>> {
    let mut saves = Vec::new();
    let mut restores = Vec::new();
    for &i in slot_sites {
        if parks[i].is_some_and(|p| p.0) {
            saves.push(i);
        } else {
            restores.push(i);
        }
    }
    if saves.len() >= 63 {
        return None;
    }
    let mut last_save: Vec<Option<u64>> = vec![None; graph.succ.len()];
    for (k, &i) in saves.iter().enumerate() {
        last_save[graph.block_of[i]] = Some(1 << k);
    }
    let reach = reach_blocks(graph, &last_save, 1 << saves.len());
    let mut last_in_block = vec![usize::MAX; graph.succ.len()];
    let mut s_idx = 0usize;
    let mut out = Vec::with_capacity(restores.len());
    for r in restores {
        while s_idx < saves.len() && saves[s_idx] < r {
            last_in_block[graph.block_of[saves[s_idx]]] = s_idx;
            s_idx += 1;
        }
        let b = graph.block_of[r];
        let k = last_in_block[b];
        let bits = if k != usize::MAX { 1u64 << k } else { reach[b] };
        let defs = (0..=saves.len())
            .filter(|k| bits >> k & 1 != 0)
            .map(|k| saves.get(k).copied())
            .collect();
        out.push((r, defs));
    }
    Some(out)
}

fn root_of(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// The pairs of every candidate lane pair `(lower_slot, upper_slot)`, none sharing a site with
/// an earlier one.
fn site_webs(
    candidates: &[(usize, usize)],
    slot_sites: &[Vec<usize>],
    parks: &[Option<Park>],
    partner_of: &[u32],
    graph: &BlockGraph,
) -> Vec<WebPair> {
    let mut webs: Vec<WebPair> = Vec::new();
    let mut claimed = vec![false; parks.len()];
    for &(lo_idx, hi_idx) in candidates {
        let fresh = site_pairs(
            parks,
            partner_of,
            graph,
            &slot_sites[lo_idx],
            &slot_sites[hi_idx],
        );
        for web in fresh {
            if web.sites().any(|i| claimed[i]) {
                continue;
            }
            for i in web.sites() {
                claimed[i] = true;
            }
            webs.push(web);
        }
    }
    webs
}

/// Whether each restore pair (first, second) reads exactly the saves that go with the saves
/// its first restore reads: `reaching` (indexed by `at(i)`, sorted) gives the saves each
/// restore can see.
fn restores_read_their_pair(
    restores: &[(usize, usize)],
    reaching: &[Vec<Option<usize>>],
    at: impl Fn(usize) -> usize,
    partner: impl Fn(usize) -> Option<usize>,
) -> bool {
    let mut want = Vec::new();
    restores.iter().all(|&(first, second)| {
        want.clear();
        want.extend(reaching[at(first)].iter().map(|d| d.and_then(&partner)));
        want.sort_unstable();
        want == reaching[at(second)]
    })
}

/// The pairs (see [`WebPair`]) parked in the lanes `lane` and `lane + 1` of a VGPR that
/// `unspill` can move as one 64-bit register though the lanes hold other scalars at other
/// places. Sites are joined into webs: a save with the save of the next lane that goes with it
/// (`partner_of`), a restore likewise, and a save with every restore it can reach. A web is a
/// pair when every one of its sites has its partner in it, the saves match the restores one
/// to one, each restore pair reads exactly the saves of one save pair, and no path reaches a
/// restore without a save. Then nothing else reads what the web saves and the web reads
/// nothing else's, so it can have registers of its own.
fn site_pairs(
    parks: &[Option<Park>],
    partner_of: &[u32],
    graph: &BlockGraph,
    lower_sites: &[usize],
    upper_sites: &[usize],
) -> Vec<WebPair> {
    let partner = |i: usize| {
        let p = partner_of[i];
        (p != u32::MAX).then_some(p as usize)
    };
    let mut sites: Vec<usize> = Vec::with_capacity(lower_sites.len() + upper_sites.len());
    let mut is_lower: Vec<bool> = Vec::with_capacity(lower_sites.len() + upper_sites.len());
    let (mut li, mut ui) = (0usize, 0usize);
    while li < lower_sites.len() && ui < upper_sites.len() {
        if lower_sites[li] < upper_sites[ui] {
            sites.push(lower_sites[li]);
            is_lower.push(true);
            li += 1;
        } else {
            sites.push(upper_sites[ui]);
            is_lower.push(false);
            ui += 1;
        }
    }
    while li < lower_sites.len() {
        sites.push(lower_sites[li]);
        is_lower.push(true);
        li += 1;
    }
    while ui < upper_sites.len() {
        sites.push(upper_sites[ui]);
        is_lower.push(false);
        ui += 1;
    }
    let at = |i: usize| sites.binary_search(&i).expect("a site of the lanes");
    let is_save = |i: usize| parks[i].is_some_and(|p| p.0);
    let mut parent: Vec<usize> = (0..sites.len()).collect();
    let mut broken = vec![false; sites.len()];
    let join = |parent: &mut [usize], a: usize, b: usize| {
        let (a, b) = (root_of(parent, at(a)), root_of(parent, at(b)));
        parent[a] = b;
    };
    let mut is_partner = vec![false; sites.len()];
    for &i in lower_sites {
        match partner(i) {
            Some(j) => {
                join(&mut parent, i, j);
                is_partner[at(j)] = true;
            }
            None => broken[at(i)] = true,
        }
    }
    for &j in upper_sites {
        let idx = at(j);
        if !is_partner[idx] {
            broken[idx] = true;
        }
    }
    let mut reaching: Vec<Vec<Option<usize>>> = vec![Vec::new(); sites.len()];
    for slot_sites in [lower_sites, upper_sites] {
        let Some(found) = reaching_saves(parks, graph, slot_sites) else {
            return Vec::new();
        };
        for (r, mut defs) in found {
            for def in &defs {
                match def {
                    Some(d) => join(&mut parent, r, *d),
                    None => broken[at(r)] = true,
                }
            }
            defs.sort_unstable();
            reaching[at(r)] = defs;
        }
    }
    let roots: Vec<usize> = (0..sites.len()).map(|k| root_of(&mut parent, k)).collect();
    let mut components = roots.clone();
    components.sort_unstable();
    components.dedup();
    let mut comp_of_root = vec![usize::MAX; sites.len()];
    for (ci, &r) in components.iter().enumerate() {
        comp_of_root[r] = ci;
    }
    let mut members_by_comp: Vec<Vec<usize>> = vec![Vec::new(); components.len()];
    for (idx, &root) in roots.iter().enumerate() {
        members_by_comp[comp_of_root[root]].push(idx);
    }
    let mut webs = Vec::new();
    for members in members_by_comp {
        if members.iter().any(|&idx| broken[idx]) {
            continue;
        }
        let (mut saves, mut restores) = (Vec::new(), Vec::new());
        let (mut upper_saves, mut upper_restores) = (0usize, 0usize);
        for idx in members {
            let i = sites[idx];
            if is_lower[idx] {
                if is_save(i) {
                    saves.push(i);
                } else {
                    restores.push(i);
                }
            } else if is_save(i) {
                upper_saves += 1;
            } else {
                upper_restores += 1;
            }
        }
        if saves.is_empty()
            || restores.is_empty()
            || saves.len() != upper_saves
            || restores.len() != upper_restores
        {
            continue;
        }
        let to_pairs = |list: &[usize]| -> Vec<(usize, usize)> {
            list.iter().filter_map(|&i| Some((i, partner(i)?))).collect()
        };
        let restores = to_pairs(&restores);
        if restores_read_their_pair(&restores, &reaching, at, partner) {
            webs.push(WebPair {
                saves: to_pairs(&saves),
                restores,
                code: 0,
            });
        }
    }
    webs
}

/// Rename register reads and writes after changing edges in a reducible graph.
fn rename(mut blocks: Vec<Block>, wave64: bool, vgprs: u16) -> Program {
    let order = reverse_postorder(&blocks);
    let (live_in, live_out) = liveness(&blocks, &order);
    let mut values = 0u32;
    let mut new_value = || {
        values += 1;
        Value(values - 1)
    };
    let mut inputs = Vec::new();
    let mut outs: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    let mut current = [NONE; REGS];
    for &b in &order {
        current.fill(NONE);
        let block = &mut blocks[b];
        for reg in members(&live_in[b]) {
            current[index(reg)] = match block.preds[..] {
                [] => {
                    let v = new_value();
                    inputs.push((reg, v));
                    v
                }
                // A single predecessor comes earlier in reverse postorder.
                [p] => lookup(&outs[p], reg),
                _ => {
                    let value = new_value();
                    block.phis.push(Phi {
                        reg,
                        value,
                        args: Vec::new(),
                    });
                    value
                }
            };
        }
        for inst in &mut block.insts {
            for (reg, v) in &mut inst.reads {
                *v = current[index(*reg)];
                debug_assert_ne!(*v, NONE, "{reg:?} read at {:#x}", inst.machine.offset);
            }
            for (reg, v) in &mut inst.writes {
                *v = new_value();
                current[index(*reg)] = *v;
            }
        }
        outs[b] = members(&live_out[b])
            .map(|reg| (reg, current[index(reg)]))
            .collect();
    }
    for block in &mut blocks {
        for phi in &mut block.phis {
            phi.args = block
                .preds
                .iter()
                .map(|&p| lookup(&outs[p], phi.reg))
                .collect();
            debug_assert!(!phi.args.contains(&NONE), "{phi:?}");
        }
    }
    remove_trivial_phis(&mut blocks, values);
    Program {
        wave64,
        vgprs,
        blocks,
        inputs,
    }
}

/// `p` with its blocks changed by `edit` (`crate::emit::sites`), in SSA form anew: `edit` sees
/// the blocks without phis, their instructions' registers as before (the values are
/// renamed afterwards) and may change instructions and exits; the predecessors are
/// recomputed.
pub(crate) fn rebuilt(
    p: &Program,
    edit: impl FnOnce(&mut Vec<Block>) -> Result<(), &'static str>,
) -> Result<Program, ShaderError> {
    let mut blocks: Vec<Block> = p
        .blocks
        .iter()
        .map(|b| Block {
            offset: b.offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: b.insts.clone(),
            exit: b.exit,
        })
        .collect();
    edit(&mut blocks).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
    link(&mut blocks);
    split_irreducible(&mut blocks)?;
    Ok(rename(blocks, p.wave64, p.vgprs))
}

/// The IR instruction of `machine`, as [`build`] makes it (values unset); `None` if the IR
/// drops it.
pub(crate) fn inst_of(machine: Instruction, wave64: bool, vgprs: u16) -> Result<Option<Inst>, ShaderError> {
    let lanes = 1 + u8::from(wave64);
    let name = machine.name().ok_or(ShaderError::Unsupported {
        offset: machine.offset,
        what: "unknown opcode",
    })?;
    let fields = machine.fields(wave64);
    let Some((mut reads, writes)) = effects(&machine, &fields, name, lanes, vgprs)? else {
        return Ok(None);
    };
    append_written_vgprs(&mut reads, &writes);
    let unset = |regs: Vec<Reg>| regs.into_iter().map(|r| (r, NONE)).collect();
    Ok(Some(Inst {
        machine,
        fields,
        reads: unset(reads),
        writes: unset(writes),
    }))
}

/// Duplicate a join for each proven (predecessor, join, destination) edge.
/// The instructions still execute on that path and define fresh SSA values.
pub(crate) fn thread_edges(
    p: &Program,
    edges: &[(usize, usize, usize)],
) -> Result<Program, ShaderError> {
    let mut blocks: Vec<Block> = p
        .blocks
        .iter()
        .map(|b| Block {
            offset: b.offset,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: b.insts.clone(),
            exit: b.exit,
        })
        .collect();
    for &(pred, join, dest) in edges {
        let mut copy = blocks[join].clone();
        copy.exit = Exit::Jump(dest);
        let target = blocks.len();
        match &mut blocks[pred].exit {
            Exit::Jump(t) => *t = target,
            Exit::Branch { taken, not_taken } => {
                if *taken == join {
                    *taken = target;
                }
                if *not_taken == join {
                    *not_taken = target;
                }
            }
            _ => unreachable!("threading an incoming edge"),
        }
        blocks.push(copy);
    }
    link(&mut blocks);
    split_irreducible(&mut blocks)?;
    Ok(rename(blocks, p.wave64, p.vgprs))
}

/// The program without its early-outs: an `s_cbranch_execz` to a block that
/// only ends the program (`if (!inBounds) return;`, the outermost branch of
/// most compute programs) is left out, so the lanes that would have left
/// walk the body with EXEC clear. The body is then code every lane runs,
/// which a console wave run as two host waves needs for the barriers of its
/// exchanges and LDS accesses.
/// Vector instructions and every effect are masked by EXEC, as on the
/// console. Scalar code is not: the console takes the branch when no lane of
/// the wave is left and then runs none of the body, while here such a wave
/// would walk the body's scalar loads and loops on whatever its registers
/// hold. So the branch instruction stays where it was, as the last of a
/// block that only goes on ([`left`]): the lowering asks there whether the
/// wave has a lane left, and a wave that has none loads and stores nothing
/// behind it and leaves every loop at its next test ([`ways`]). A branch
/// whose region that cannot be done for is not left out ([`unfit`]).
/// A program too long for the branch to reach its end has the other form of the same
/// early-out: `s_cbranch_execnz` over a far jump to that end ([`early_out_continuation`]).
/// That one has no mark: the instruction goes, as it did before the marks.
/// `None` if the program has no such branch.
pub(crate) fn without_early_outs(p: &Program) -> Option<Program> {
    let which = (0..p.blocks.len())
        .filter_map(|b| Some((b, early_out_continuation(p, b)?)))
        .collect();
    strip(p, which)
}

/// `p` with the branches closing the blocks of `which` left out (each with the block it
/// goes on to): an `s_cbranch_execz` keeps its instruction as the mark of where a wave would
/// have left ([`left`]); the other branch (an `s_cbranch_execnz` over a far jump, see
/// [`early_out_continuation`]) has no mark and goes. Branches that turn out [`unfit`] are
/// put back, until none is. `None` if no branch is left out.
fn strip(p: &Program, mut which: Vec<(usize, usize)>) -> Option<Program> {
    let mut blocks: Vec<Block> = Vec::new();
    loop {
        if which.is_empty() {
            return None;
        }
        // Reuse outer and per-block Vec capacities across retries, and never
        // clone `phis` or `preds` since both are cleared before relinking.
        blocks.truncate(p.blocks.len());
        for (dst, src) in blocks.iter_mut().zip(&p.blocks) {
            dst.offset = src.offset;
            dst.insts.clone_from(&src.insts);
            dst.phis.clear();
            dst.preds.clear();
            dst.exit = src.exit;
        }
        for src in p.blocks.iter().skip(blocks.len()) {
            blocks.push(Block {
                offset: src.offset,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: src.insts.clone(),
                exit: src.exit,
            });
        }
        for &(b, next) in &which {
            leave_out(p, &mut blocks, b, next);
        }
        link(&mut blocks);
        split_irreducible(&mut blocks).ok()?;
        let stripped = rename(blocks, p.wave64, p.vgprs);
        if !gone_on() {
            return Some(stripped);
        }
        let bad = unfit(&stripped);
        if bad.is_empty() {
            return Some(stripped);
        }
        let mark = |b: usize| p.blocks[b].insts.last().map(|i| i.machine.offset);
        let before = which.len();
        which.retain(|&(b, _)| mark(b).is_none_or(|m| !bad.contains(&m)));
        if which.len() == before {
            return None;
        }
        blocks = stripped.blocks;
    }
}

/// Leaves out the branch that closes block `b` of `p`: the block goes on to `next`. The
/// instruction goes, unless it is a mark ([`is_mark`]) of a program that keeps them
/// ([`gone_on`]; without the repair it always went). The far jump of an `s_cbranch_execnz`
/// early-out that no one reaches now is emptied, for its values are the program's before.
fn leave_out(p: &Program, blocks: &mut [Block], b: usize, next: usize) {
    blocks[b].exit = Exit::Jump(next);
    if !gone_on() || !is_mark(p, b) {
        blocks[b].insts.pop();
    }
    if let Exit::Branch { taken, not_taken } = p.blocks[b].exit
        && next == taken
        && p.blocks[not_taken].preds == [b]
    {
        blocks[not_taken].insts.clear();
        blocks[not_taken].exit = Exit::End;
    }
}

/// Whether the stripped forms of the program being translated keep the branches they leave
/// out as marks and keep a wave with no lane left there from the region behind them: for the
/// programs `emit::by_hash::STRIPPED_GONE` names ([`with_gone`]). The stripped forms of other
/// programs leave such a wave to walk the region like any other (its scalar loads and loops on
/// whatever its registers hold).
pub(crate) fn gone_on() -> bool {
    GONE.get()
}

thread_local! {
    /// See [`stall_guard_off`].
    static STALL_GUARD_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`note_still_wide`].
    static STILL_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`loops_open`].
    static LOOPS_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`gone_on`].
    static GONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn stall_guard_off() -> bool {
    STALL_GUARD_OFF.get()
}

pub(crate) fn without_stall_guard<R>(f: impl FnOnce() -> R) -> (R, bool) {
    crate::with_translation_setting(&STALL_GUARD_OFF, true, || {
        crate::with_translation_setting(&STILL_WIDE, false, || (f(), STILL_WIDE.get()))
    })
}

pub(crate) fn note_still_wide() {
    STILL_WIDE.set(true);
}

/// Whether [`without_skips`] leaves out the cautious half of its stall guard for the program
/// being translated, when it also keeps its left-out branches as marks ([`gone_on`]): for the
/// programs `emit::by_hash::LOOPS_OPEN` names ([`with_loops_open`]). Others keep it, as the
/// water program it was written for (CS_TransmissionVolumetrics_Tiled) needs.
pub(crate) fn loops_open() -> bool {
    LOOPS_OPEN.get()
}

/// Runs `f` with [`loops_open`] for the program being translated on this thread.
pub(crate) fn with_loops_open<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&LOOPS_OPEN, on, f)
}

/// Runs `f` with [`gone_on`] for the program being translated on this thread.
pub(crate) fn with_gone<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&GONE, on, f)
}

/// The natural loops of a reducible graph: per header, the blocks of its loop (the header,
/// and every block that reaches one of its back edges without passing it).
fn loops(blocks: &[Block]) -> Vec<(usize, Vec<bool>)> {
    let n = blocks.len();
    let order = reverse_postorder(blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let mut out: Vec<(usize, Vec<bool>)> = Vec::new();
    for &q in &order {
        for h in blocks[q].exit.successors() {
            if index[h] > index[q] {
                continue;
            }
            let k = match out.iter().position(|l| l.0 == h) {
                Some(k) => k,
                None => {
                    let mut body = vec![false; n];
                    body[h] = true;
                    out.push((h, body));
                    out.len() - 1
                }
            };
            let body = &mut out[k].1;
            let mut stack = vec![q];
            while let Some(x) = stack.pop() {
                if body[x] || index[x] == usize::MAX {
                    continue;
                }
                body[x] = true;
                stack.extend(blocks[x].preds.iter().copied());
            }
        }
    }
    out
}

/// The way out of a loop for a lane that has no part in it: see [`ways`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Way {
    /// The successor to take.
    pub to: usize,
    /// The header of the innermost loop around the block.
    pub header: usize,
    /// The branch tests a lane mask and this is not the way of a lane outside the mask:
    /// the only way out of the loop lies behind code for lanes in the mask (a loop kept
    /// going while "no lane has found its end", whose exit test comes after the body).
    pub against: bool,
}

/// Per block closed by a conditional branch inside a loop: the successor a lane takes that
/// was out of EXEC at a branch a stripped form left out ([`left`]), whatever the branch
/// tests - so that it leaves every loop of the region at the loop's next test, having run
/// none of its body twice. Distances count blocks along edges that go on (a back edge
/// never leads out):
/// - a test of a lane mask (`execz`, `vccz`, ...): the way of a lane outside the mask, if
///   that leads out of the loop; the other one if only that does ([`Way::against`]);
/// - any other test (a scalar's; SCC of a mask operation): the way from which the loop's
///   end is nearer.
///
/// `None` where neither way leads out without a back edge or both are as long (the lane
/// may take either: it does nothing on the way), or the block is in no loop.
pub(crate) fn ways(p: &Program) -> Vec<Option<Way>> {
    let n = p.blocks.len();
    let all = loops(&p.blocks);
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let sizes: Vec<usize> = all
        .iter()
        .map(|l| l.1.iter().filter(|&&x| x).count())
        .collect();
    // per block: its innermost loop
    let inner: Vec<Option<usize>> = (0..n)
        .map(|b| (0..all.len()).filter(|&l| all[l].1[b]).min_by_key(|&l| sizes[l]))
        .collect();
    const NEVER: usize = usize::MAX;
    let mut out = vec![None; n];
    for (l, (header, body)) in all.iter().enumerate() {
        // blocks to the nearest block outside the loop, along edges that go on
        let mut far = vec![NEVER; n];
        let step = |far: &[usize], from: usize, to: usize| {
            if !body[to] {
                0
            } else if index[to] <= index[from] {
                NEVER
            } else {
                far[to]
            }
        };
        for &b in order.iter().rev().filter(|&&b| body[b]) {
            let nearest = p.blocks[b].exit.successors().into_iter().map(|t| step(&far, b, t)).min();
            far[b] = nearest.map_or(NEVER, |d| d.saturating_add(1));
        }
        for b in (0..n).filter(|&b| inner[b] == Some(l)) {
            let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
                continue;
            };
            let (t, f) = (step(&far, b, taken), step(&far, b, not_taken));
            let way = |to: usize, against: bool| Some(Way { to, header: *header, against });
            // the way of a lane that is in no mask
            let masked = match p.blocks[b].insts.last().map(Inst::name) {
                Some("s_cbranch_execz" | "s_cbranch_vccz") => Some((taken, t, not_taken, f)),
                Some("s_cbranch_execnz" | "s_cbranch_vccnz") => Some((not_taken, f, taken, t)),
                _ => None,
            };
            out[b] = match masked {
                Some((own, d, _, _)) if d != NEVER => way(own, false),
                Some((_, _, other, d)) if d != NEVER => way(other, true),
                Some(_) => None,
                None => match t.cmp(&f) {
                    std::cmp::Ordering::Less => way(taken, false),
                    std::cmp::Ordering::Greater => way(not_taken, false),
                    std::cmp::Ordering::Equal => None,
                },
            };
        }
    }
    out
}

/// The branches a stripped form left out ([`left`], by the offset of the instruction) that
/// must stay branches after all:
/// - one whose region is not all behind it (some block of the region is reached by a way
///   that does not pass the branch: the answer to "has the wave a lane left" taken at the
///   branch would not be known there);
/// - one whose region holds a loop a wave with no lane left could go round ([`ways`] sends
///   it out of the region's loops at conditional branches; a way round a loop that passes
///   none of those would be walked to the iteration limit).
fn unfit(p: &Program) -> Vec<usize> {
    let n = p.blocks.len();
    let sites = left(p);
    if sites.is_empty() {
        return Vec::new();
    }
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = idoms(&p.blocks, &order, &index);
    let ways = ways(p);
    let mut bad = Vec::new();
    for site in &sites {
        let behind = (0..n).filter(|&x| site.region[x]).all(|mut x| {
            loop {
                if x == site.block {
                    return true;
                }
                if idom[x] == x || idom[x] == usize::MAX {
                    return false;
                }
                x = idom[x];
            }
        });
        // the ways a wave with no lane left may go, inside the region: no cycle
        let next = |x: usize| -> Successors {
            let all = match ways[x] {
                Some(w) if site.region[w.header] => Successors::one(w.to),
                _ => p.blocks[x].exit.successors(),
            };
            let mut out = Successors { items: [0, 0], len: 0 };
            for t in all {
                if site.region[t] {
                    out.items[usize::from(out.len)] = t;
                    out.len += 1;
                }
            }
            out
        };
        // (0 new, 1 on the stack, 2 done)
        let mut state = vec![0u8; n];
        let mut round = false;
        for start in (0..n).filter(|&x| site.region[x]) {
            if state[start] != 0 {
                continue;
            }
            let mut stack = vec![(start, 0usize)];
            state[start] = 1;
            while let Some(top) = stack.last_mut() {
                let (x, k) = *top;
                top.1 += 1;
                match next(x).get(k) {
                    Some(&t) if state[t] == 1 => round = true,
                    Some(&t) if state[t] == 0 => {
                        state[t] = 1;
                        stack.push((t, 0));
                    }
                    Some(_) => {}
                    None => {
                        state[x] = 2;
                        stack.pop();
                    }
                }
            }
        }
        if (!behind || round)
            && let Some(mark) = p.blocks[site.block].insts.last()
        {
            bad.push(mark.machine.offset);
        }
    }
    bad
}

/// Whether block `b` ends in an `s_cbranch_execz`, which a stripped form that leaves it out
/// keeps as the mark of where a wave would have left ([`left`]).
fn is_mark(p: &Program, b: usize) -> bool {
    p.blocks[b]
        .insts
        .last()
        .is_some_and(|i| i.name() == "s_cbranch_execz")
}

/// Whether block `b` only ends the program.
fn ends_program(p: &Program, b: usize) -> bool {
    p.blocks[b].exit == Exit::End
        && p.blocks[b]
            .insts
            .iter()
            .all(|i| matches!(i.fields, crate::gfx10::Fields::Sopp { .. }))
}

/// Whether block `b` is the far jump of a console branch whose target is too far for the
/// branch's 16-bit offset (`s_getpc_b64`, an address added to it, `s_setpc_b64`) to a block
/// that only ends the program. Code that does any work on the way stays what it is.
fn far_jump_to_end(p: &Program, b: usize) -> bool {
    let block = &p.blocks[b];
    matches!(block.exit, Exit::Jump(target) if ends_program(p, target))
        && block.insts.iter().all(|i| {
            matches!(
                i.name(),
                "s_getpc_b64" | "s_add_u32" | "s_addc_u32" | "s_setpc_b64"
            )
        })
}

/// Where the lanes that stay go when block `b` ends in an early-out: `s_cbranch_execz` to a
/// block that only ends the program, or `s_cbranch_execnz` whose other way is a far jump to
/// such a block (a program too long for the branch to reach its end). The branch is then
/// left out and the code goes on there. The far jump form is ported from our VIctory commit
/// 077f9da (Bruno Magalhães).
fn early_out_continuation(p: &Program, b: usize) -> Option<usize> {
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
        return None;
    };
    match p.blocks[b].insts.last()?.name() {
        "s_cbranch_execz" if ends_program(p, taken) => Some(not_taken),
        "s_cbranch_execnz" if far_jump_to_end(p, not_taken) => Some(taken),
        _ => None,
    }
}

/// As [`without_early_outs`], and also without the branches that only skip a
/// region when no lane is left for it: an `s_cbranch_execz` whose target is
/// where the skipped code ends up anyway (`if (c) { ... }` with nothing
/// else leaving the region). Every lane then walks the region with EXEC
/// clear for those that would have skipped it, and LDS accesses and
/// exchanges inside it are in code every lane runs.
/// The console takes such a branch only when no lane of the wave is left,
/// and then its scalar code does not run: a branch is kept if the code
/// after it could see that (a scalar register or SCC that the region
/// changes and the join merges with the value from before; EXEC aside,
/// which is empty either way). What the region itself would do on such a
/// wave's registers is kept from happening as for the early-outs: the
/// instruction stays as the mark ([`left`]). `None` if nothing changes.
///
/// `deep` looks closer at what the code after the branch can see. A scalar the region moves
/// away and back (the compiler parks scalars in VGPR lanes around a branch and takes them
/// back before the join, `unspill`) is the value it copies, and so is a scalar phi whose
/// arguments all come to one value (a join of branches that left it alone); a join nothing
/// reads shows no one the difference (a restore of EXEC that the next one overwrites reads
/// nothing); and the join may have other ways in (an inner branch that ends together with an
/// outer one).
/// That leaves out most of the skips of the title's large lighting programs, whose bodies
/// are then code every lane runs.
pub(crate) fn without_skips(p: &Program, deep: bool) -> Option<Program> {
    let n = p.blocks.len();
    let mut num_values = 0usize;
    for &(_, v) in &p.inputs {
        num_values = num_values.max(v.0 as usize + 1);
    }
    for block in &p.blocks {
        for phi in &block.phis {
            num_values = num_values.max(phi.value.0 as usize + 1);
        }
        for inst in &block.insts {
            for &(_, v) in &inst.writes {
                num_values = num_values.max(v.0 as usize + 1);
            }
        }
    }
    // Scalars moved from register to register (a scalar the compiler parked in a VGPR lane
    // comes back by such a move, `unspill`) are the value they copy.
    let mut copy: Vec<Value> = vec![NONE; num_values];
    // Values something reads, directly or through joins. A scalar operation none of whose
    // results is read reads nothing either (the compiler restores EXEC from a saved mask
    // and overwrites it at once where two branches end together).
    let mut live: Vec<bool> = vec![false; num_values];
    let droppable_sop = |inst: &Inst| {
        let name = inst.name();
        matches!(inst.fields, crate::gfx10::Fields::Sop { .. })
            && !(name.starts_with("s_setpc")
                || name.starts_with("s_swappc")
                || name.starts_with("s_call")
                || name.starts_with("s_rfe")
                || name.starts_with("s_movrel")
                || name.starts_with("s_subvector"))
    };
    const PHI_FLAG: u32 = 0x8000_0000;
    let mut def_of: Vec<(u32, u32)> = vec![(u32::MAX, u32::MAX); num_values];
    let mut work_live: Vec<Value> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, phi) in block.phis.iter().enumerate() {
            def_of[phi.value.0 as usize] = (b as u32 | PHI_FLAG, i as u32);
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == inst.writes.len()
                && inst.reads.iter().chain(&inst.writes).all(|r| matches!(r.0, Reg::S(_)))
            {
                for (w, r) in inst.writes.iter().zip(&inst.reads) {
                    copy[w.1.0 as usize] = r.1;
                }
            }
            if droppable_sop(inst) {
                for &(_, w) in &inst.writes {
                    def_of[w.0 as usize] = (b as u32, i as u32);
                }
            } else {
                for &(_, r) in &inst.reads {
                    let ri = r.0 as usize;
                    if ri < num_values && !live[ri] {
                        live[ri] = true;
                        work_live.push(r);
                    }
                }
            }
        }
    }
    while let Some(v) = work_live.pop() {
        let (db, di) = def_of[v.0 as usize];
        if db == u32::MAX {
            continue;
        }
        if db & PHI_FLAG != 0 {
            let phi = &p.blocks[(db & !PHI_FLAG) as usize].phis[di as usize];
            for &a in &phi.args {
                let ai = a.0 as usize;
                if ai < num_values && !live[ai] {
                    live[ai] = true;
                    work_live.push(a);
                }
            }
        } else {
            let inst = &p.blocks[db as usize].insts[di as usize];
            for &(_, r) in &inst.reads {
                let ri = r.0 as usize;
                if ri < num_values && !live[ri] {
                    live[ri] = true;
                    work_live.push(r);
                }
            }
        }
    }
    if deep {
        copy_through_phis(p, &mut copy);
        for i in 0..copy.len() {
            if copy[i] != NONE {
                let r = follow_mut(&mut copy, Value(i as u32));
                copy[i] = r;
            }
        }
    }
    let root = |v: Value| {
        if deep {
            let vi = v.0 as usize;
            if vi < copy.len() && copy[vi] != NONE {
                copy[vi]
            } else {
                v
            }
        } else {
            v
        }
    };
    // Port of Darner water mosaic fix (`water_shading:CS_TransmissionVolumetrics_Tiled`):
    // keep `s_cbranch_execz` skips whose skipped region contains a loop that never ends
    // when EXEC is empty (otherwise the watchdog aborts the tile and leaves dark 8x8
    // mosaic slabs on the water surface, Issue #24).
    let mut stall_ctx = StallCtx::new(num_values);
    let mut stalls = |b: usize, target: usize, first: usize, inside: &[bool]| -> bool {
        stall_ctx.run(p, b, target, first, inside)
    };
    // The region a skip of `b` to `target` leaves out, if it is a pure skip.
    let mut skipped = |b: usize, target: usize, first: usize| -> Option<Vec<bool>> {
        let mut inside = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if x == target || inside[x] {
                continue;
            }
            if x == b {
                return None; // a loop back to the branch
            }
            inside[x] = true;
            match p.blocks[x].exit {
                Exit::End | Exit::Indirect => return None,
                exit => stack.extend(exit.successors()),
            }
        }
        // entered only through the branch
        for x in (0..n).filter(|&x| inside[x]) {
            if p.blocks[x].preds.iter().any(|&q| q != b && !inside[q]) {
                return None;
            }
        }
        // the join sees no scalar the region changed
        let join = &p.blocks[target];
        for phi in &join.phis {
            let scalar = match phi.reg {
                Reg::S(c) => c != 126 && c != 127,
                Reg::Scc => true,
                Reg::V(_) => false,
            };
            // (a join nothing reads shows no one the difference)
            if !scalar || deep && !live[phi.value.0 as usize] {
                continue;
            }
            let before: Vec<Value> =
                join.preds.iter().zip(&phi.args).filter(|(q, _)| **q == b).map(|(_, a)| root(*a)).collect();
            let within = join.preds.iter().zip(&phi.args).filter(|(q, _)| inside[**q]).map(|(_, a)| root(*a));
            if within.into_iter().any(|a| !before.contains(&a)) {
                return None;
            }
        }
        // Other ways into the join than the branch and the region (an inner branch that ends
        // together with an outer one) change nothing in that: the lanes that would have
        // skipped arrive from the region instead, with the same scalars.
        if !deep && join.preds.iter().any(|&q| q != b && !inside[q]) {
            return None;
        }
        if stalls(b, target, first, &inside) {
            return None;
        }
        Some(inside)
    };
    let which = (0..n)
        .filter_map(|b| {
            let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
                return None;
            };
            let next = early_out_continuation(p, b).or_else(|| {
                (is_mark(p, b) && skipped(b, taken, not_taken).is_some()).then_some(not_taken)
            })?;
            Some((b, next))
        })
        .collect();
    strip(p, which)
}

/// An `s_cbranch_execz` that [`without_early_outs`] or [`without_skips`] left out: the
/// instruction is still the last of its block, which now only goes on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Left {
    /// The block the branch closed.
    pub block: usize,
    /// The blocks the console runs only when some lane of the wave is left at the branch:
    /// what is reachable from the block without passing the branch's target.
    pub region: Vec<bool>,
    /// The branch went to the end of the program (an early-out); else to where the region
    /// ends up anyway (a skip).
    pub ends: bool,
    /// The block the branch went to.
    pub to: Option<usize>,
}

/// The branches a stripped form of the program left out ([`Left`]), in block order. A block
/// that ends in `s_cbranch_execz` and only goes on is such a branch: [`build`] gives every
/// conditional branch two ways out.
pub(crate) fn left(p: &Program) -> Vec<Left> {
    let n = p.blocks.len();
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        let (Exit::Jump(first), Some(last)) = (block.exit, block.insts.last()) else {
            continue;
        };
        if last.name() != "s_cbranch_execz" {
            continue;
        }
        let next = last.machine.offset as i64 + 4 * last.machine.words.len() as i64;
        let target = next + 4 * i64::from(last.machine.words[0] as u16 as i16);
        let at_target = |x: usize| p.blocks[x].offset as i64 == target;
        let mut region = vec![false; n];
        let mut stack = vec![first];
        while let Some(x) = stack.pop() {
            if at_target(x) || region[x] {
                continue;
            }
            region[x] = true;
            stack.extend(p.blocks[x].exit.successors());
        }
        let ends = (0..n).any(|x| at_target(x) && p.blocks[x].exit == Exit::End);
        let to = (0..n).find(|&x| at_target(x));
        out.push(Left { block: b, region, ends, to });
    }
    out
}

/// FxHash for small integer keys in [`StallCtx`].
#[derive(Default)]
struct Fx(u64);

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.write_u64(u64::from_le_bytes(c.try_into().expect("8 bytes")));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut last = [0u8; 8];
            last[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(last));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

type FxMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// Interned store of sorted `(empty, scc)` fact slices for [`StallCtx`].
struct FactsPool {
    data: Vec<u32>,
    entries: Vec<(u32, u32, u32)>,
    table: Vec<u32>,
}

impl FactsPool {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            entries: Vec::new(),
            table: vec![u32::MAX; 64],
        }
    }

    fn hash(empty: &[u32], scc: &[u32]) -> u64 {
        use std::hash::Hasher;
        let mut h = Fx::default();
        h.write_u32(empty.len() as u32);
        for &v in empty {
            h.write_u32(v);
        }
        h.write_u32(scc.len() as u32);
        for &v in scc {
            h.write_u32(v);
        }
        h.finish()
    }

    fn slices(&self, id: u32) -> (&[u32], &[u32]) {
        let (start, elen, slen) = self.entries[id as usize];
        let s = start as usize;
        let e = s + elen as usize;
        (&self.data[s..e], &self.data[e..e + slen as usize])
    }

    fn intern(&mut self, empty: &[u32], scc: &[u32]) -> u32 {
        let h = Self::hash(empty, scc);
        let mask = self.table.len() - 1;
        let mut at = h as usize & mask;
        loop {
            let slot = self.table[at];
            if slot == u32::MAX {
                break;
            }
            let (e, s) = self.slices(slot);
            if e == empty && s == scc {
                return slot;
            }
            at = (at + 1) & mask;
        }
        let id = self.entries.len() as u32;
        let start = self.data.len() as u32;
        self.data.extend_from_slice(empty);
        self.data.extend_from_slice(scc);
        self.entries.push((start, empty.len() as u32, scc.len() as u32));
        if 2 * self.entries.len() > self.table.len() {
            let new_len = self.table.len() * 2;
            self.table.clear();
            self.table.resize(new_len, u32::MAX);
            let new_mask = new_len - 1;
            for eid in 0..self.entries.len() as u32 {
                let (e, s) = self.slices(eid);
                let mut pos = Self::hash(e, s) as usize & new_mask;
                while self.table[pos] != u32::MAX {
                    pos = (pos + 1) & new_mask;
                }
                self.table[pos] = eid;
            }
        } else {
            self.table[at] = id;
        }
        id
    }
}

/// Reusable state for `without_skips::stalls`: dense fact arrays, interned fact sets and
/// generation-stamped `u32` state IDs avoid cloning `BTreeSet`/`BTreeMap` or `O(L^2)` scans.
struct StallCtx {
    facts: FactsPool,
    empty_dense: Vec<bool>,
    scc_dense: Vec<u8>,
    empty_keys: Vec<u32>,
    scc_keys: Vec<u32>,
    next_empty: Vec<u32>,
    next_scc: Vec<u32>,
    phi_updates: Vec<(u32, bool, u8)>,
    empty_buf: Vec<bool>,
    state_map: FxMap<(u32, u32, u32), (u32, u32)>,
    state_gen: u32,
    states: Vec<(u32, u32, u32)>,
    seen_gen: Vec<u32>,
    chain_gen: Vec<u32>,
    chain_stamp: u32,
    mark: Vec<u8>,
    work: Vec<u32>,
    dfs_work: Vec<(bool, u32)>,
}

impl StallCtx {
    fn new(num_values: usize) -> Self {
        Self {
            facts: FactsPool::new(),
            empty_dense: vec![false; num_values],
            scc_dense: vec![0u8; num_values],
            empty_keys: Vec::new(),
            scc_keys: Vec::new(),
            next_empty: Vec::new(),
            next_scc: Vec::new(),
            phi_updates: Vec::new(),
            empty_buf: Vec::new(),
            state_map: FxMap::default(),
            state_gen: 0,
            states: Vec::new(),
            seen_gen: Vec::new(),
            chain_gen: Vec::new(),
            chain_stamp: 0,
            mark: Vec::new(),
            work: Vec::new(),
            dfs_work: Vec::new(),
        }
    }

    fn intern_state(&mut self, key: (u32, u32, u32)) -> u32 {
        if let Some(entry) = self.state_map.get_mut(&key) {
            if entry.0 == self.state_gen {
                return entry.1;
            }
            let id = self.states.len() as u32;
            *entry = (self.state_gen, id);
            self.states.push(key);
            self.seen_gen.push(0);
            self.chain_gen.push(0);
            self.mark.push(0);
            return id;
        }
        let id = self.states.len() as u32;
        self.state_map.insert(key, (self.state_gen, id));
        self.states.push(key);
        self.seen_gen.push(0);
        self.chain_gen.push(0);
        self.mark.push(0);
        id
    }

    fn step(
        &mut self,
        p: &Program,
        target: usize,
        inside: &[bool],
        state_id: u32,
    ) -> (bool, [u32; 2], usize) {
        let (x, from, facts_id) = self.states[state_id as usize];
        let x = x as usize;
        let from = from as usize;
        let exec = |r: &(Reg, Value)| matches!(r.0, Reg::S(c) if c == EXEC || c == EXEC + 1);
        let empty_mask = |inst: &Inst, empty_dense: &[bool], low: u8| {
            let mut dwords = inst
                .reads
                .iter()
                .filter(|r| matches!(r.0, Reg::S(c) if c == low || c == low + 1))
                .peekable();
            dwords.peek().is_some() && dwords.all(|r| empty_dense[r.1.0 as usize])
        };

        self.empty_keys.clear();
        self.scc_keys.clear();
        {
            let (empty, scc) = self.facts.slices(facts_id);
            for &v in empty {
                self.empty_dense[v as usize] = true;
                self.empty_keys.push(v);
            }
            for &kv in scc {
                let v = kv >> 1;
                self.scc_dense[v as usize] = 1 + (kv & 1) as u8;
                self.scc_keys.push(v);
            }
        }

        let block = &p.blocks[x];
        let at = block.preds.iter().position(|&q| q == from);
        self.phi_updates.clear();
        for phi in &block.phis {
            let (empty, scc) = match at.and_then(|at| phi.args.get(at)) {
                Some(a) => {
                    let ai = a.0 as usize;
                    (self.empty_dense[ai], self.scc_dense[ai])
                }
                None => (false, 0u8),
            };
            self.phi_updates.push((phi.value.0, empty, scc));
        }
        for &(v, empty, scc) in &self.phi_updates {
            let vi = v as usize;
            if empty {
                if !self.empty_dense[vi] {
                    self.empty_dense[vi] = true;
                    self.empty_keys.push(v);
                }
            } else {
                self.empty_dense[vi] = false;
            }
            if scc != 0 {
                if self.scc_dense[vi] == 0 {
                    self.scc_keys.push(v);
                }
                self.scc_dense[vi] = scc;
            } else {
                self.scc_dense[vi] = 0;
            }
        }
        for inst in &block.insts {
            let name = inst.name();
            let none = empty_mask(inst, &self.empty_dense, EXEC);
            let nw = inst.writes.len();
            let mut inline = [false; 2];
            let empty_slice: &mut [bool] = if nw <= 2 {
                &mut inline[..nw]
            } else {
                self.empty_buf.clear();
                self.empty_buf.resize(nw, false);
                &mut self.empty_buf[..]
            };
            let mut scc = 0u8;
            if matches!(name, "s_mov_b32" | "s_mov_b64")
                && inst.reads.len() == nw
                && inst.reads.iter().chain(&inst.writes).all(|r| matches!(r.0, Reg::S(_)))
            {
                for (e, r) in empty_slice.iter_mut().zip(&inst.reads) {
                    *e = self.empty_dense[r.1.0 as usize];
                }
            } else if none && name.contains("saveexec") {
                let narrows = name.starts_with("s_and_saveexec") || name.starts_with("s_andn1_saveexec");
                for (e, w) in empty_slice.iter_mut().zip(&inst.writes) {
                    *e = match w.0 {
                        Reg::S(_) if exec(w) => narrows,
                        Reg::S(_) => true,
                        _ => false,
                    };
                }
                if narrows {
                    scc = 1; // Some(false)
                }
            } else if none && name.starts_with("v_cmp") {
                empty_slice.fill(true);
            }
            for (&e, w) in empty_slice.iter().zip(&inst.writes) {
                let v = w.1.0;
                let vi = v as usize;
                if e {
                    if !self.empty_dense[vi] {
                        self.empty_dense[vi] = true;
                        self.empty_keys.push(v);
                    }
                } else {
                    self.empty_dense[vi] = false;
                }
                let ws = if w.0 == Reg::Scc { scc } else { 0u8 };
                if ws != 0 {
                    if self.scc_dense[vi] == 0 {
                        self.scc_keys.push(v);
                    }
                    self.scc_dense[vi] = ws;
                } else {
                    self.scc_dense[vi] = 0;
                }
            }
        }

        let (decided, targets, tlen) = match block.exit {
            Exit::Jump(t) => {
                if t != target && inside[t] {
                    (true, [t, 0], 1)
                } else {
                    (true, [0, 0], 0)
                }
            }
            Exit::Branch { taken, not_taken } => {
                let decided = block.insts.last().and_then(|last| match last.name() {
                    "s_cbranch_execz" => empty_mask(last, &self.empty_dense, EXEC).then_some(taken),
                    "s_cbranch_execnz" => empty_mask(last, &self.empty_dense, EXEC).then_some(not_taken),
                    "s_cbranch_vccz" => empty_mask(last, &self.empty_dense, VCC).then_some(taken),
                    "s_cbranch_vccnz" => empty_mask(last, &self.empty_dense, VCC).then_some(not_taken),
                    name @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                        let s = last
                            .read(Reg::Scc)
                            .map_or(0, |v| self.scc_dense[v.0 as usize]);
                        (s != 0).then(|| {
                            if (s == 2) == (name == "s_cbranch_scc1") {
                                taken
                            } else {
                                not_taken
                            }
                        })
                    }
                    _ => None,
                });
                match decided {
                    Some(t) => {
                        if t != target && inside[t] {
                            (true, [t, 0], 1)
                        } else {
                            (true, [0, 0], 0)
                        }
                    }
                    None => {
                        let mut arr = [0usize; 2];
                        let mut len = 0usize;
                        for t in [taken, not_taken] {
                            if t != target && inside[t] {
                                arr[len] = t;
                                len += 1;
                            }
                        }
                        (false, arr, len)
                    }
                }
            }
            Exit::End | Exit::Indirect => (false, [0, 0], 0),
        };

        let mut succs = [0u32; 2];
        if tlen == 0 {
            for &v in &self.empty_keys {
                self.empty_dense[v as usize] = false;
            }
            for &v in &self.scc_keys {
                self.scc_dense[v as usize] = 0;
            }
            return (decided, succs, 0);
        }
        self.next_empty.clear();
        for &v in &self.empty_keys {
            if self.empty_dense[v as usize] {
                self.empty_dense[v as usize] = false;
                self.next_empty.push(v);
            }
        }
        self.next_empty.sort_unstable();
        self.next_scc.clear();
        for &v in &self.scc_keys {
            let s = self.scc_dense[v as usize];
            if s != 0 {
                self.scc_dense[v as usize] = 0;
                self.next_scc.push((v << 1) | u32::from(s - 1));
            }
        }
        self.next_scc.sort_unstable();
        let next_facts = self.facts.intern(&self.next_empty, &self.next_scc);
        for k in 0..tlen {
            succs[k] = self.intern_state((targets[k] as u32, x as u32, next_facts));
        }
        (decided, succs, tlen)
    }

    fn run(&mut self, p: &Program, b: usize, target: usize, first: usize, inside: &[bool]) -> bool {
        let Some(branch) = p.blocks[b].insts.last() else {
            return false;
        };
        self.next_empty.clear();
        self.next_empty.extend(
            branch
                .reads
                .iter()
                .filter(|r| matches!(r.0, Reg::S(c) if c == EXEC || c == EXEC + 1))
                .map(|r| r.1.0),
        );
        if self.next_empty.is_empty() {
            return false;
        }
        self.next_empty.sort_unstable();
        self.next_empty.dedup();
        self.state_gen = self.state_gen.wrapping_add(1);
        if self.state_gen == 0 {
            self.state_map.clear();
            self.state_gen = 1;
        }
        self.states.clear();
        self.seen_gen.clear();
        self.chain_gen.clear();
        self.mark.clear();
        let start_facts = self.facts.intern(&self.next_empty, &[]);
        let start = self.intern_state((first as u32, b as u32, start_facts));

        // decided_cycle
        let mut decided_hit = false;
        self.work.clear();
        self.work.push(start);
        let mut budget = 20_000u32;
        while let Some(s) = self.work.pop() {
            if self.seen_gen[s as usize] == 1 {
                continue;
            }
            self.seen_gen[s as usize] = 1;
            self.chain_stamp = self.chain_stamp.wrapping_add(1);
            if self.chain_stamp == 0 {
                self.chain_gen.fill(0);
                self.chain_stamp = 1;
            }
            self.chain_gen[s as usize] = self.chain_stamp;
            let mut at = s;
            loop {
                budget -= 1;
                if budget == 0 {
                    return false;
                }
                let (decided, succs, len) = self.step(p, target, inside, at);
                if !decided {
                    for &nxt in &succs[..len] {
                        self.work.push(nxt);
                    }
                    break;
                }
                if len == 0 {
                    break;
                }
                let next = succs[0];
                if self.chain_gen[next as usize] == self.chain_stamp {
                    decided_hit = true;
                    break;
                }
                if self.seen_gen[next as usize] == 1 {
                    break;
                }
                self.seen_gen[next as usize] = 1;
                self.chain_gen[next as usize] = self.chain_stamp;
                at = next;
            }
            if decided_hit {
                break;
            }
        }
        if decided_hit {
            return true;
        }
        let reads_lanes = (0..p.blocks.len()).filter(|&x| inside[x]).any(|x| {
            p.blocks[x]
                .insts
                .iter()
                .any(|i| i.name().starts_with("v_readfirstlane") || i.name().starts_with("v_readlane"))
        });
        let cautious = !stall_guard_off() && !(gone_on() && loops_open()) && reads_lanes;
        if !cautious {
            return false;
        }
        // any_cycle
        self.dfs_work.clear();
        self.dfs_work.push((false, start));
        let mut budget = 20_000u32;
        while let Some((leaving, state)) = self.dfs_work.pop() {
            if leaving {
                self.mark[state as usize] = 2;
                continue;
            }
            match self.mark[state as usize] {
                2 => continue,
                1 => return true,
                _ => {}
            }
            if budget == 0 {
                return true;
            }
            self.mark[state as usize] = 1;
            budget -= 1;
            let (_, succs, len) = self.step(p, target, inside, state);
            self.dfs_work.push((true, state));
            for &nxt in &succs[..len] {
                self.dfs_work.push((false, nxt));
            }
        }
        false
    }
}

/// The value `v` is a copy of, followed to the end of `copy`'s chains with path compression.
fn follow_mut(copy: &mut [Value], mut v: Value) -> Value {
    let start = v;
    loop {
        let vi = v.0 as usize;
        if vi >= copy.len() {
            break;
        }
        let c = copy[vi];
        if c == NONE {
            break;
        }
        v = c;
    }
    let root = v;
    let mut cur = start;
    loop {
        let ci = cur.0 as usize;
        if ci >= copy.len() {
            break;
        }
        let c = copy[ci];
        if c == NONE || c == root {
            break;
        }
        copy[ci] = root;
        cur = c;
    }
    root
}

/// The one value every argument of the scalar `phi` comes to (the phi's own value left
/// aside, as a loop's back edge brings it), if there is one.
fn single_source(copy: &mut [Value], phi: &Phi) -> Option<Value> {
    let mut one = None;
    for &a in &phi.args {
        let x = follow_mut(copy, a);
        if x == phi.value {
            continue;
        }
        if *one.get_or_insert(x) != x {
            return None;
        }
    }
    one
}

/// Adds to `copy` the scalar phis that pass one value through (a join of branches none of
/// which changed it, one after the other, as the console's compiler leaves them): such a phi
/// is a copy of that value. A phi that merges a real change is not. Repeats until no phi is
/// added, for a phi may pass through the ones before it. Ported from our VIctory commit 077f9da
/// (Bruno Magalhães).
fn copy_through_phis(p: &Program, copy: &mut [Value]) {
    let mut added = true;
    while added {
        added = false;
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            let vi = phi.value.0 as usize;
            if copy[vi] != NONE || !matches!(phi.reg, Reg::S(_) | Reg::Scc) {
                continue;
            }
            if let Some(one) = single_source(copy, phi) {
                copy[vi] = one;
                added = true;
            }
        }
    }
}

/// Placeholder before renaming.
pub(crate) const NONE: Value = Value(u32::MAX);
/// Scalar codes 0-255 (from [`PARKED`] up: parked scalars), SCC, VGPRs 0-255.
const REGS: usize = 256 + 1 + 256;
type RegSet = [u64; REGS.div_ceil(64)];

fn index(reg: Reg) -> usize {
    match reg {
        Reg::S(c) => usize::from(c),
        Reg::Scc => 256,
        Reg::V(r) => 257 + usize::from(r),
    }
}

fn reg_at(i: usize) -> Reg {
    match i {
        0..256 => Reg::S(i as u8),
        256 => Reg::Scc,
        _ => Reg::V((i - 257) as u8),
    }
}

fn insert(set: &mut RegSet, reg: Reg) {
    let i = index(reg);
    set[i / 64] |= 1 << (i % 64);
}

fn contains(set: &RegSet, reg: Reg) -> bool {
    let i = index(reg);
    set[i / 64] >> (i % 64) & 1 != 0
}

/// In [`Reg`] order, which is also index order.
fn members(set: &RegSet) -> impl Iterator<Item = Reg> + '_ {
    (0..REGS)
        .filter(|&i| set[i / 64] >> (i % 64) & 1 != 0)
        .map(reg_at)
}

/// `outs` is sorted by register, and holds every register live out.
fn lookup(outs: &[(Reg, Value)], reg: Reg) -> Value {
    outs.binary_search_by_key(&reg, |&(r, _)| r)
        .map_or(NONE, |i| outs[i].1)
}

pub(crate) fn reverse_postorder(blocks: &[Block]) -> Vec<usize> {
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    let mut stack = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, i) = *top;
        top.1 += 1;
        match blocks[b].exit.successors().get(i) {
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
    post
}

/// Recomputes every block's predecessors from the exits.
fn link(blocks: &mut [Block]) {
    for block in blocks.iter_mut() {
        block.preds.clear();
    }
    for b in 0..blocks.len() {
        for s in blocks[b].exit.successors() {
            blocks[s].preds.push(b);
        }
    }
}

/// An edge to an earlier block in reverse postorder whose target does not
/// dominate its source, if any: there the control flow is irreducible.
/// `index` is each block's position in `order`.
pub(crate) fn irreducible_edge(
    blocks: &[Block],
    order: &[usize],
    index: &[usize],
) -> Option<(usize, usize)> {
    let &entry = order.first()?;
    let idom = idoms(blocks, order, index);
    for &b in order {
        for s in blocks[b].exit.successors() {
            if index[s] > index[b] {
                continue;
            }
            let mut d = b;
            while d != s && d != entry {
                d = idom[d];
            }
            if d != s {
                return Some((b, s));
            }
        }
    }
    None
}

/// Each block's immediate dominator (the entry's is itself, unreachable
/// blocks' `usize::MAX`); `order` is reverse postorder, `index` each
/// block's position in it.
pub(crate) fn idoms(blocks: &[Block], order: &[usize], index: &[usize]) -> Vec<usize> {
    let mut idom = vec![usize::MAX; blocks.len()];
    let Some(&entry) = order.first() else {
        return idom;
    };
    idom[entry] = entry;
    let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a];
            }
            while index[b] > index[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = usize::MAX;
            for &q in blocks[b].preds.iter().filter(|&&q| idom[q] != usize::MAX) {
                new = if new == usize::MAX {
                    q
                } else {
                    intersect(&idom, q, new)
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Node splitting, before SSA. While a loop is entered at several blocks
/// (a compiler-rotated loop whose peeled first test jumps into its body),
/// the entry first in reverse postorder stays the header, and another
/// entry's outside predecessors move to a copy of everything that entry
/// reaches in the loop before the header. The copies run the same
/// instructions, so behaviour is unchanged.
fn split_irreducible(blocks: &mut Vec<Block>) -> Result<(), ShaderError> {
    let limit = 4 * blocks.len() + 64;
    loop {
        let order = reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let Some((from, _)) = irreducible_edge(blocks, &order, &index) else {
            return Ok(());
        };
        let found = multi_entry_loop(blocks, &vec![true; blocks.len()]);
        let Some((region, mut entries)) = found.filter(|_| blocks.len() < limit) else {
            return Err(ShaderError::Unsupported {
                offset: blocks[from].offset,
                what: "irreducible control flow",
            });
        };
        entries.sort_by_key(|&e| index[e]);
        let (header, entry) = (entries[0], entries[1]);

        // What `entry` reaches in the loop before the header, and its copies.
        let mut copy = vec![usize::MAX; blocks.len()];
        let mut copied = Vec::new();
        let mut stack = vec![entry];
        while let Some(b) = stack.pop() {
            if copy[b] != usize::MAX {
                continue;
            }
            copy[b] = blocks.len() + copied.len();
            copied.push(b);
            for s in blocks[b].exit.successors() {
                if region[s] && s != header {
                    stack.push(s);
                }
            }
        }
        let retarget = |exit: &mut Exit, to: &dyn Fn(usize) -> usize| match exit {
            Exit::Jump(s) => *s = to(*s),
            Exit::Branch { taken, not_taken } => {
                *taken = to(*taken);
                *not_taken = to(*not_taken);
            }
            Exit::End | Exit::Indirect => {}
        };
        for &b in &copied {
            let mut block = blocks[b].clone();
            retarget(&mut block.exit, &|s| {
                if copy[s] == usize::MAX { s } else { copy[s] }
            });
            blocks.push(block);
        }
        let outside: Vec<usize> = blocks[entry]
            .preds
            .iter()
            .copied()
            .filter(|&p| !region[p])
            .collect();
        for p in outside {
            retarget(&mut blocks[p].exit, &|s| {
                if s == entry { copy[entry] } else { s }
            });
        }
        link(blocks);
    }
}

/// A loop among the `inside` blocks entered at more than one block, with
/// its entries. Loops nested in a single-entry loop are searched with its
/// header removed, so one is found whenever the control flow is irreducible.
fn multi_entry_loop(blocks: &[Block], inside: &[bool]) -> Option<(Vec<bool>, Vec<usize>)> {
    let n = blocks.len();
    let mut disc = vec![0u32; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut dfs: Vec<(usize, u8)> = Vec::new();
    let mut timer = 0u32;
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    for root in 0..n {
        if !inside[root] || disc[root] != 0 {
            continue;
        }
        timer += 1;
        disc[root] = timer;
        low[root] = timer;
        tarjan_stack.push(root);
        on_stack[root] = true;
        dfs.push((root, 0));
        while let Some(top) = dfs.last_mut() {
            let (u, k) = (top.0, usize::from(top.1));
            let succs = blocks[u].exit.successors();
            if k < succs.len() {
                top.1 += 1;
                let w = succs[k];
                if !inside[w] {
                    continue;
                }
                if disc[w] == 0 {
                    timer += 1;
                    disc[w] = timer;
                    low[w] = timer;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    dfs.push((w, 0));
                } else if on_stack[w] {
                    low[u] = low[u].min(disc[w]);
                }
            } else {
                dfs.pop();
                if let Some(&(parent, _)) = dfs.last() {
                    low[parent] = low[parent].min(low[u]);
                }
                if low[u] == disc[u] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == u {
                            break;
                        }
                    }
                    if comp.len() > 1 || blocks[u].exit.successors().contains(&u) {
                        sccs.push(comp);
                    }
                }
            }
        }
    }
    for comp in sccs {
        let mut region = vec![false; n];
        for &b in &comp {
            region[b] = true;
        }
        let entries: Vec<usize> = comp
            .into_iter()
            .filter(|&b| blocks[b].preds.iter().any(|&p| !region[p]))
            .collect();
        match entries[..] {
            [] => {}
            [header] => {
                let mut nested = region;
                nested[header] = false;
                if let Some(found) = multi_entry_loop(blocks, &nested) {
                    return Some(found);
                }
            }
            _ => return Some((region, entries)),
        }
    }
    None
}

/// Registers live into and out of each block.
fn liveness(blocks: &[Block], order: &[usize]) -> (Vec<RegSet>, Vec<RegSet>) {
    let empty = [0; REGS.div_ceil(64)];
    let mut uses = vec![empty; blocks.len()];
    let mut defs = vec![empty; blocks.len()];
    for (b, block) in blocks.iter().enumerate() {
        for inst in &block.insts {
            for &(reg, _) in &inst.reads {
                if !contains(&defs[b], reg) {
                    insert(&mut uses[b], reg);
                }
            }
            for &(reg, _) in &inst.writes {
                insert(&mut defs[b], reg);
            }
        }
    }
    let mut live_in = vec![empty; blocks.len()];
    let mut live_out = vec![empty; blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().rev() {
            let mut out = empty;
            for s in blocks[b].exit.successors() {
                for (o, i) in out.iter_mut().zip(&live_in[s]) {
                    *o |= i;
                }
            }
            let mut inn = empty;
            for w in 0..inn.len() {
                inn[w] = uses[b][w] | out[w] & !defs[b][w];
            }
            if inn != live_in[b] || out != live_out[b] {
                (live_in[b], live_out[b]) = (inn, out);
                changed = true;
            }
        }
    }
    (live_in, live_out)
}

/// Phis are placed for every live register at every join; those whose
/// arguments are all one value (or the phi itself) are replaced by it.
fn remove_trivial_phis(blocks: &mut [Block], values: u32) {
    let mut replaced: Vec<Value> = (0..values).map(Value).collect();
    let find = |replaced: &mut [Value], mut v: Value| {
        let mut root = v;
        while replaced[root.0 as usize] != root {
            root = replaced[root.0 as usize];
        }
        while replaced[v.0 as usize] != root {
            let next = replaced[v.0 as usize];
            replaced[v.0 as usize] = root;
            v = next;
        }
        root
    };
    let mut changed = true;
    while changed {
        changed = false;
        for block in blocks.iter_mut() {
            block.phis.retain(|phi| {
                let mut only = None;
                for &a in &phi.args {
                    let a = find(&mut replaced, a);
                    if a == phi.value || Some(a) == only {
                        continue;
                    }
                    if only.is_some() {
                        return true;
                    }
                    only = Some(a);
                }
                let Some(v) = only else { return true };
                replaced[phi.value.0 as usize] = v;
                changed = true;
                false
            });
        }
    }
    for block in blocks {
        for phi in &mut block.phis {
            for a in &mut phi.args {
                *a = find(&mut replaced, *a);
            }
        }
        for inst in &mut block.insts {
            for (_, v) in &mut inst.reads {
                *v = find(&mut replaced, *v);
            }
        }
    }
}

/// Scheduling hints, performance counters and tracing: no effect on results.
const DROPPED: &[&str] = &[
    "s_nop",
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_depctr",
    "s_wait_idle",
    "s_inst_prefetch",
    "s_clause",
    "s_setprio",
    "s_sleep",
    "s_ttracedata",
    "s_ttracedata_imm",
    "s_incperflevel",
    "s_decperflevel",
    "v_nop",
    "v_pipeflush",
    "v_clrexcp",
];

/// Registers read, registers written.
type Effects = (Vec<Reg>, Vec<Reg>);

/// The registers `inst` of `p` reads as operands: its reads without the old
/// value of a VGPR it only writes.
pub(crate) fn operand_reads(p: &Program, inst: &Inst) -> Vec<Reg> {
    let lanes = 1 + u8::from(p.wave64);
    if let Some(s) = crate::emit::sites::Synthetic::of(&inst.machine) {
        return s.operand_reads(lanes);
    }
    effects(&inst.machine, &inst.fields, inst.name(), lanes, p.vgprs)
        .ok()
        .flatten()
        .map_or_else(Vec::new, |e| e.0)
}

/// Registers an instruction reads and writes, one per dword, or `None` if
/// the IR drops it.
fn effects(
    inst: &Instruction,
    fields: &Fields,
    name: &'static str,
    lanes: u8,
    vgprs: u16,
) -> Result<Option<Effects>, ShaderError> {
    if DROPPED.contains(&name) {
        return Ok(None);
    }
    let unsupported = || ShaderError::Unsupported {
        offset: inst.offset,
        what: name,
    };
    let mask = |code: u8| (0..lanes).map(move |i| Reg::S(code + i));
    let (mut r, mut w) = (Vec::new(), Vec::new());
    let regs = |op: &Operand, out: &mut Vec<Reg>| {
        add_regs(op, lanes, out).map_err(|_| ShaderError::Isa {
            offset: inst.offset,
            reason: "register range out of bounds",
        })
    };
    let vector = !matches!(
        fields,
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }
    );
    match fields {
        Fields::Sop { dst, src, .. } => {
            if name.starts_with("s_movrel")
                || name.starts_with("s_subvector_loop")
                || matches!(name, "s_call_b64" | "s_rfe_b64")
            {
                return Err(unsupported());
            }
            for s in src {
                regs(s, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
                // These change (or may keep) the destination's old value.
                if name.starts_with("s_bitset")
                    || name.starts_with("s_cmov")
                    || matches!(name, "s_addk_i32" | "s_mulk_i32")
                {
                    regs(d, &mut r)?;
                }
            }
            if matches!(name, "s_addc_u32" | "s_subb_u32" | "s_cmovk_i32")
                || name.starts_with("s_cselect_")
                || name.starts_with("s_cmov_")
            {
                r.push(Reg::Scc);
            }
            if name.contains("saveexec") || name.contains("wrexec") {
                r.extend(mask(EXEC));
                w.extend(mask(EXEC));
            }
            if writes_scc(inst.encoding, name) {
                w.push(Reg::Scc);
            }
        }
        Fields::Sopp { .. } => match name {
            "s_cbranch_scc0" | "s_cbranch_scc1" => r.push(Reg::Scc),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => r.extend(mask(VCC)),
            "s_cbranch_execz" | "s_cbranch_execnz" => r.extend(mask(EXEC)),
            "s_sendmsg" | "s_sendmsghalt" => r.push(Reg::S(M0)),
            "s_endpgm"
            | "s_endpgm_saved"
            | "s_endpgm_ordered_ps_done"
            | "s_code_end"
            | "s_branch"
            | "s_barrier"
            | "s_icache_inv"
            | "s_wakeup"
            | "s_round_mode"
            | "s_denorm_mode" => {}
            _ => return Err(unsupported()),
        },
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => match name {
            "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup" => {
                regs(data.as_ref().ok_or_else(unsupported)?, &mut w)?;
            }
            "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb" => {}
            _ if name.contains("_load_") || name.contains("_store_") => {
                regs(base, &mut r)?;
                regs(soffset, &mut r)?;
                let data = data.as_ref().ok_or_else(unsupported)?;
                regs(
                    data,
                    if name.contains("_load_") {
                        &mut w
                    } else {
                        &mut r
                    },
                )?;
            }
            _ => return Err(unsupported()),
        },
        Fields::Valu(v) => {
            let (src_indexed, dst_indexed) = match name {
                "v_movrels_b32" => (true, false),
                "v_movreld_b32" => (false, true),
                "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => (true, true),
                _ => (false, false),
            };
            // v[reg + M0] for any M0 that stays inside the program's VGPRs.
            let indexed = |op: &Operand, out: &mut Vec<Reg>| match *op {
                Operand::Vector { reg, .. } if u16::from(reg) < vgprs => {
                    out.extend((u16::from(reg)..vgprs).map(|r| Reg::V(r as u8)));
                    Ok(())
                }
                _ => Err(ShaderError::Isa {
                    offset: inst.offset,
                    reason: "relative VGPR base outside the program's VGPRs",
                }),
            };
            for (i, s) in v.src.iter().enumerate() {
                if i == 0 && src_indexed {
                    indexed(s, &mut r)?;
                } else {
                    regs(s, &mut r)?;
                }
            }
            // GFX10 compares into EXEC write nothing else.
            if name.starts_with("v_cmpx") {
                w.extend(mask(EXEC));
            } else if let Some(d) = &v.dst {
                if dst_indexed {
                    indexed(d, &mut w)?;
                } else {
                    regs(d, &mut w)?;
                }
            }
            if let Some(c) = &v.carry {
                regs(c, &mut w)?;
            }
            match name {
                "v_swap_b32" => {
                    regs(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        regs(d, &mut r)?;
                    }
                }
                "v_swaprel_b32" => {
                    indexed(&v.src[0], &mut w)?;
                    if let Some(d) = &v.dst {
                        indexed(d, &mut r)?;
                    }
                }
                "v_div_fmas_f32" | "v_div_fmas_f64" => r.extend(mask(VCC)),
                _ => {}
            }
            if name.starts_with("v_interp_") || src_indexed || dst_indexed {
                r.push(Reg::S(M0));
            }
        }
        Fields::Vintrp { dst, src, .. } => {
            regs(src, &mut r)?;
            r.push(Reg::S(M0));
            regs(dst, &mut w)?;
        }
        Fields::Ds {
            dst,
            addr,
            data,
            gds,
            ..
        } => {
            for o in addr.iter().chain(data) {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
            }
            if *gds
                || name.starts_with("ds_gws")
                || name.contains("addtid")
                || matches!(name, "ds_ordered_count" | "ds_append" | "ds_consume")
            {
                r.push(Reg::S(M0));
            }
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offen,
            idxen,
            lds,
            cache,
            ..
        } => {
            if *offen || *idxen {
                regs(addr, &mut r)?;
            }
            regs(rsrc, &mut r)?;
            regs(soffset, &mut r)?;
            if *lds {
                r.push(Reg::S(M0));
            }
            if let Some(d) = data {
                if name.contains("_load_") {
                    if !lds {
                        regs(d, &mut w)?;
                    }
                } else if name.contains("_store_") {
                    regs(d, &mut r)?;
                } else if name.contains("_atomic_") {
                    regs(d, &mut r)?;
                    if cache.glc {
                        regs(&atomic_result(d, name), &mut w)?;
                    }
                } else {
                    return Err(unsupported());
                }
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            cache,
            ..
        } => {
            for a in addr.iter().chain([rsrc]).chain(sampler) {
                regs(a, &mut r)?;
            }
            if name.contains("_store") {
                regs(data, &mut r)?;
            } else if name.contains("_atomic_") {
                regs(data, &mut r)?;
                if cache.glc {
                    regs(&atomic_result(data, name), &mut w)?;
                }
            } else {
                regs(data, &mut w)?;
            }
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            for o in [addr, data, saddr].into_iter().flatten() {
                regs(o, &mut r)?;
            }
            if let Some(d) = dst {
                regs(d, &mut w)?;
            }
        }
        Fields::Exp { src, .. } => {
            for s in src.iter().flatten() {
                regs(s, &mut r)?;
            }
        }
    }
    if vector {
        r.extend(mask(EXEC));
    }
    let mut seen: RegSet = [0; REGS.div_ceil(64)];
    r.retain(|reg| {
        let i = index(*reg);
        let bit = 1u64 << (i % 64);
        let slot = &mut seen[i / 64];
        let new = (*slot & bit) == 0;
        *slot |= bit;
        new
    });
    Ok(Some((r, w)))
}

/// Appends VGPRs in `writes` that are not already in `reads` (lanes disabled in EXEC keep
/// the old value), using a stack `[u64; 4]` bitset instead of linear scans.
fn append_written_vgprs(reads: &mut Vec<Reg>, writes: &[Reg]) {
    if !writes.iter().any(|w| matches!(w, Reg::V(_))) {
        return;
    }
    let mut seen = [0u64; 4];
    for r in reads.iter() {
        if let Reg::V(v) = *r {
            let vi = usize::from(v);
            seen[vi / 64] |= 1u64 << (vi % 64);
        }
    }
    for w in writes {
        if let Reg::V(v) = *w {
            let vi = usize::from(v);
            let bit = 1u64 << (vi % 64);
            let slot = &mut seen[vi / 64];
            if (*slot & bit) == 0 {
                *slot |= bit;
                reads.push(*w);
            }
        }
    }
}

/// Scalar ALU opcodes that set SCC (carry, overflow, comparison, or "result
/// is not zero").
fn writes_scc(encoding: gfx10::Encoding, name: &str) -> bool {
    use gfx10::Encoding::*;
    match encoding {
        Sopc => true,
        Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        _ => {
            let stem = name.split('_').nth(1).unwrap_or("");
            name.contains("saveexec")
                || name.contains("wrexec")
                || matches!(
                    stem,
                    "add"
                        | "sub"
                        | "addc"
                        | "subb"
                        | "min"
                        | "max"
                        | "and"
                        | "or"
                        | "xor"
                        | "andn2"
                        | "orn2"
                        | "nand"
                        | "nor"
                        | "xnor"
                        | "lshl"
                        | "lshr"
                        | "ashr"
                        | "bfe"
                        | "absdiff"
                        | "lshl1"
                        | "lshl2"
                        | "lshl3"
                        | "lshl4"
                        | "not"
                        | "wqm"
                        | "bcnt0"
                        | "bcnt1"
                        | "quadmask"
                        | "abs"
                )
        }
    }
}

/// What an atomic with `glc` returns: the old value (for compare-and-swap,
/// half the data operand).
fn atomic_result(data: &Operand, name: &str) -> Operand {
    match *data {
        Operand::Vector { reg, dwords } if name.contains("cmpswap") => Operand::Vector {
            reg,
            dwords: dwords / 2,
        },
        op => op,
    }
}

/// Appends the register dwords an operand names; reading `vccz`, `execz`,
/// `scc` or `lds_direct` reads the register behind it.
fn add_regs(op: &Operand, lanes: u8, out: &mut Vec<Reg>) -> Result<(), ()> {
    match *op {
        Operand::Scalar { code, .. } if code == gfx10::NULL => {}
        Operand::Scalar { code, dwords } => {
            let end = u16::from(code) + u16::from(dwords);
            // A machine operand ends within the machine's codes, a parked
            // scalar (`unspill`) within those past them.
            let limit = if code < PARKED { 128 } else { 256 };
            if end > limit {
                return Err(());
            }
            out.extend((u16::from(code)..end).map(|c| Reg::S(c as u8)));
        }
        Operand::Vector { reg, dwords } => {
            if u16::from(reg) + u16::from(dwords) > 256 {
                return Err(());
            }
            out.extend((0..dwords).map(|i| Reg::V(reg + i)));
        }
        Operand::Const(251) => out.extend((0..lanes).map(|i| Reg::S(VCC + i))),
        Operand::Const(252) => out.extend((0..lanes).map(|i| Reg::S(EXEC + i))),
        Operand::Const(253) => out.push(Reg::Scc),
        Operand::Const(254) => out.push(Reg::S(M0)),
        Operand::Const(_) | Operand::Literal(_) | Operand::Attr { .. } => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests;

// Adapted from hodenbaer's #1505 at bbc4959765855a2c1938f800e5d4c37eae6aa3af.
#[cfg(all(test, panic = "unwind"))]
mod worker_unwind {
    use super::*;
    use std::panic::{catch_unwind, panic_any};

    fn modes() -> [bool; 4] {
        [stall_guard_off(), STILL_WIDE.get(), loops_open(), gone_on()]
    }

    #[test]
    fn failed_retry_restores_all_four_worker_flags() {
        assert_eq!(modes(), [false; 4]);
        let failed = catch_unwind(|| {
            without_stall_guard(|| {
                note_still_wide();
                with_loops_open(true, || with_gone(true, || panic_any(modes())))
            })
        })
        .unwrap_err();
        assert_eq!(failed.downcast_ref(), Some(&[true; 4]));
        assert_eq!(modes(), [false; 4]);
    }

    #[test]
    fn nested_retry_preserves_the_outer_result_and_reports_its_own_width() {
        let result = without_stall_guard(|| {
            note_still_wide();
            with_loops_open(true, || {
                with_gone(true, || {
                    let failed = catch_unwind(|| {
                        without_stall_guard(|| {
                            with_loops_open(false, || with_gone(false, || panic_any(modes())))
                        })
                    })
                    .unwrap_err();
                    assert_eq!(failed.downcast_ref(), Some(&[true, false, false, false]));
                    assert_eq!(modes(), [true; 4]);
                    let retry = without_stall_guard(|| 42);
                    assert_eq!(retry, (42, false));
                    assert_eq!(modes(), [true; 4]);
                    retry.0
                })
            })
        });
        assert_eq!(result, (42, true));
        assert_eq!(modes(), [false; 4]);
    }
}
