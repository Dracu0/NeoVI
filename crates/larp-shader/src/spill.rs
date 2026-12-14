//! The spilled user-data table of a compute program.
//!
//! A compute program has as many user SGPRs as `COMPUTE_PGM_RSRC2` says. A
//! root signature that needs more dwords than that keeps none of its
//! parameters in registers: user-data dwords 0 and 1 then hold the 40-bit
//! address of a table in memory (`s0`, and `s1 & 0xff` as bits 32-39), and
//! the parameter the layout declares at user-data index N (16 or above) is
//! at byte `4 * (N - 16)` of that table. The code reads it with
//! `s_load_dword*` through that pointer. (Every compute program of the
//! console's ray-tracing structure builder, `XboxBvhBuilder.dll`, is of this
//! kind; measured there: 118 of 118 such loads land on a declared parameter.)
//!
//! [`user_data`] rewrites those loads away: each dword they read becomes the
//! entry value of the SGPR its user-data index names, as if the parameter
//! had arrived in a register. Resource tracking and lowering then treat a
//! spilled parameter like any other (the host binds user data by root slot
//! and dword, not by register).

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, StageIo};

/// The user-data index of the table's first dword.
const FIRST: u32 = 16;

/// [`ir::build`] of `native`'s code as the hardware runs it, with the loads
/// of a spilled user-data table rewritten ([`user_data`]).
pub fn build(native: &NativeProgram) -> Result<Program, ShaderError> {
    let _zone = larp_tracy::zone!("shader: build IR");
    let mut p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    user_data(&mut p, native);
    Ok(p)
}

/// Whether `native` is a compute program that keeps its root parameters in
/// a spilled user-data table (see the module): the entries no register
/// holds, as (first user-data index, dwords), if the table starts at index
/// 16 and the program has the two registers of its address.
fn spilled(native: &NativeProgram) -> Option<Vec<(u32, u32)>> {
    let StageIo::Cs(cs) = &native.io else {
        return None;
    };
    if native.stage != HwStage::Cs {
        return None;
    }
    let registers = u32::from(cs.user_sgprs());
    let spilled: Vec<(u32, u32)> = native
        .layout
        .iter()
        .filter(|e| e.sgprs > 0 && u32::from(e.user_data) >= registers)
        .map(|e| (u32::from(e.user_data), e.sgprs))
        .collect();
    // Only the one arrangement seen: the table starts at index 16.
    (spilled.iter().map(|e| e.0).min() == Some(FIRST) && registers >= 2).then_some(spilled)
}

/// Whether `native` reads its root parameters from a spilled user-data
/// table. (In the title exactly the compute programs of the
/// console's ray-tracing structure builder do.)
pub fn is_spilled(native: &NativeProgram) -> bool {
    spilled(native).is_some()
}

/// Rewrites the loads of `native`'s spilled user-data table in `p`; returns
/// how many loads it replaced. Nothing changes unless the program is a
/// compute program whose layout has entries past its user SGPRs, the first
/// at index 16. A load is left alone (and resource tracking then refuses it
/// as before) when its offset is not a constant on a dword, or when a dword
/// it reads and the program uses is in no layout entry.
pub fn user_data(p: &mut Program, native: &NativeProgram) -> usize {
    let Some(spilled) = spilled(native) else {
        return 0;
    };
    let entry = |reg: Reg, p: &Program| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
    let (Some(low), Some(high)) = (entry(Reg::S(0), p), entry(Reg::S(1), p)) else {
        return 0;
    };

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
    let mut next = num_values as u32;

    // The pointer's halves: `s0` and its copies, `s1 & 0xff` and its copies.
    const LOW: u8 = 1;
    const HIGH: u8 = 2;
    const RAW_HIGH: u8 = 4;
    let mut kind = vec![0u8; num_values];
    kind[low.0 as usize] |= LOW;
    kind[high.0 as usize] |= RAW_HIGH;
    let mut has_high = false;
    // Instructions that only form the pointer: dropped when nothing reads
    // them any more.
    let mut forming: Vec<(usize, usize)> = Vec::new();
    let mut mov_users: std::collections::HashMap<Value, Vec<(usize, usize, Value)>> =
        Default::default();
    let mut and_users: std::collections::HashMap<Value, Vec<(usize, usize, Value)>> =
        Default::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let Fields::Sop { dst, src, .. } = &inst.fields else {
                continue;
            };
            let Some(Operand::Scalar { code: d, .. }) = *dst else {
                continue;
            };
            let Some(out) = inst.write(Reg::S(d)) else {
                continue;
            };
            let read = |op: &Operand| match *op {
                Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                _ => None,
            };
            match (inst.name(), &src[..]) {
                ("s_mov_b32", [s]) => {
                    if let Some(v) = read(s) {
                        mov_users.entry(v).or_default().push((b, i, out));
                    }
                }
                ("s_and_b32", [x, y]) => {
                    let src_val = if matches!(*y, Operand::Literal(0xff)) {
                        read(x)
                    } else if matches!(*x, Operand::Literal(0xff)) {
                        read(y)
                    } else {
                        None
                    };
                    if let Some(v) = src_val {
                        and_users.entry(v).or_default().push((b, i, out));
                    }
                }
                _ => {}
            }
        }
    }
    let mut work = vec![low, high];
    while let Some(v) = work.pop() {
        let k = kind[v.0 as usize];
        let mov_bit = if k & LOW != 0 {
            LOW
        } else if k & HIGH != 0 {
            HIGH
        } else if k & RAW_HIGH != 0 {
            RAW_HIGH
        } else {
            0
        };
        if mov_bit != 0
            && let Some(users) = mov_users.get(&v)
        {
            for &(b, i, out) in users {
                if kind[out.0 as usize] & mov_bit == 0 {
                    kind[out.0 as usize] |= mov_bit;
                    if mov_bit == HIGH {
                        has_high = true;
                    }
                    forming.push((b, i));
                    work.push(out);
                }
            }
        }
        if k & RAW_HIGH != 0
            && let Some(users) = and_users.get(&v)
        {
            for &(b, i, out) in users {
                if kind[out.0 as usize] & HIGH == 0 {
                    kind[out.0 as usize] |= HIGH;
                    has_high = true;
                    forming.push((b, i));
                    work.push(out);
                }
            }
        }
    }
    if !has_high {
        return 0;
    }

    // Values some instruction or phi reads.
    let mut read_somewhere = vec![false; num_values];
    for block in &p.blocks {
        for phi in &block.phis {
            for &a in &phi.args {
                read_somewhere[a.0 as usize] = true;
            }
        }
        for inst in &block.insts {
            for &(_, r) in &inst.reads {
                read_somewhere[r.0 as usize] = true;
            }
        }
    }

    // Each load through the pointer: its dwords become entry values.
    let mut replaced: std::collections::HashMap<Value, Value> = Default::default();
    let mut gone: Vec<(usize, usize)> = Vec::new();
    let mut inputs = p.inputs.clone();
    for (b, block) in p.blocks.iter().enumerate() {
        'insts: for (i, inst) in block.insts.iter().enumerate() {
            let Fields::Smem {
                data: Some(Operand::Scalar { code: first, .. }),
                base: Operand::Scalar { code: base, .. },
                offset,
                soffset,
                ..
            } = inst.fields
            else {
                continue;
            };
            if !inst.name().starts_with("s_load_dword")
                || !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128))
                || offset < 0
                || offset % 4 != 0
                || !inst.read(Reg::S(base)).is_some_and(|v| kind[v.0 as usize] & LOW != 0)
                || !inst.read(Reg::S(base + 1)).is_some_and(|v| kind[v.0 as usize] & HIGH != 0)
            {
                continue;
            }
            let mut dwords = Vec::new();
            for &(reg, v) in &inst.writes {
                let Reg::S(code) = reg else {
                    continue 'insts;
                };
                let Some(k) = code.checked_sub(first) else {
                    continue 'insts;
                };
                let index = FIRST + offset as u32 / 4 + u32::from(k);
                let declared = spilled.iter().any(|&(at, n)| index >= at && index < at + n);
                if !declared {
                    if read_somewhere[v.0 as usize] {
                        continue 'insts;
                    }
                    continue;
                }
                // SGPR codes end at 105; no root signature reaches there.
                let Ok(code) = u8::try_from(index) else {
                    continue 'insts;
                };
                if code > 105 {
                    continue 'insts;
                }
                dwords.push((Reg::S(code), v));
            }
            for (reg, v) in dwords {
                let value = match inputs.iter().find(|e| e.0 == reg) {
                    Some(e) => e.1,
                    None => {
                        let value = Value(next);
                        next += 1;
                        inputs.push((reg, value));
                        value
                    }
                };
                replaced.insert(v, value);
            }
            gone.push((b, i));
        }
    }
    if gone.is_empty() {
        return 0;
    }
    p.inputs = inputs;
    let renamed = |v: &mut Value| {
        if let Some(&to) = replaced.get(v) {
            *v = to;
        }
    };
    for block in &mut p.blocks {
        for phi in &mut block.phis {
            phi.args.iter_mut().for_each(renamed);
        }
        for inst in &mut block.insts {
            inst.reads.iter_mut().for_each(|r| renamed(&mut r.1));
        }
    }
    // The loads go, then what only formed the pointer (O(N) use-count worklist).
    let mut uses = vec![0u32; next as usize];
    for block in &p.blocks {
        for phi in &block.phis {
            for &a in &phi.args {
                uses[a.0 as usize] += 1;
            }
        }
        for inst in &block.insts {
            for &(_, r) in &inst.reads {
                uses[r.0 as usize] += 1;
            }
        }
    }
    let mut forming_of = vec![u32::MAX; next as usize];
    for (fi, &(b, i)) in forming.iter().enumerate() {
        for &(_, w) in &p.blocks[b].insts[i].writes {
            forming_of[w.0 as usize] = fi as u32;
        }
    }
    let mut dropped: Vec<Vec<bool>> = p.blocks.iter().map(|b| vec![false; b.insts.len()]).collect();
    let mut work: Vec<(usize, usize)> = Vec::with_capacity(gone.len() + forming.len());
    for &(b, i) in &gone {
        if !dropped[b][i] {
            dropped[b][i] = true;
            work.push((b, i));
        }
    }
    for &(b, i) in &forming {
        if !dropped[b][i] && p.blocks[b].insts[i].writes.iter().all(|w| uses[w.1.0 as usize] == 0) {
            dropped[b][i] = true;
            work.push((b, i));
        }
    }
    while let Some((b, i)) = work.pop() {
        for &(_, r) in &p.blocks[b].insts[i].reads {
            let ri = r.0 as usize;
            uses[ri] -= 1;
            if uses[ri] == 0 {
                let fi = forming_of[ri];
                if fi != u32::MAX {
                    let (fb, fi) = forming[fi as usize];
                    if !dropped[fb][fi]
                        && p.blocks[fb].insts[fi]
                            .writes
                            .iter()
                            .all(|w| uses[w.1.0 as usize] == 0)
                    {
                        dropped[fb][fi] = true;
                        work.push((fb, fi));
                    }
                }
            }
        }
    }
    for (b, block) in p.blocks.iter_mut().enumerate() {
        let mut i = 0;
        let d = &dropped[b];
        block.insts.retain(|_| {
            let keep = !d[i];
            i += 1;
            keep
        });
    }
    // The pointer's registers are no inputs once nothing reads them.
    p.inputs
        .retain(|&(reg, v)| !matches!(reg, Reg::S(0 | 1)) || uses[v.0 as usize] > 0);
    gone.len()
}
