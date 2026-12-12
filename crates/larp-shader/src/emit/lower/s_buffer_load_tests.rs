//! `s_buffer_load_dwordx{2,4,8,16}` lowered as wide `rawBufferLoad`s (skuza-oss/vodka#1088).
//! A test-only module (moved out of `emit/lower.rs`), so editing it leaves every kept
//! translation's key as it was.

use std::collections::HashMap;

use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_xor_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | 0x12 << 23 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn s_buffer_load(op: u8, dst: u8, srsrc: u8, soffset: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | (op as u32) << 18 | (dst as u32) << 6 | (srsrc as u32 >> 1),
        (soffset as u32) << 25 | (offset & 0x1F_FFFF),
    ]
}

const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x001 << 9 | (src0 as u32 & 0x1FF)
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

#[derive(Debug)]
struct RawLoadInfo {
    mask: u8,
    has_umin_clamp: bool,
    has_view_shift_umax: bool,
    const_offset: u32,
}

/// Parse DXIL bitcode written by `emit::bitcode::Module` and extract all
/// `dx.op.rawBufferLoad.f32` calls along with their mask, Blackwell 2 GiB
/// clamp (`UMin`), `view_shift` (`UMax`), and constant byte offset.
fn inspect_raw_f32_loads(dxil: &[u8]) -> Vec<RawLoadInfo> {
    let start = dxil
        .windows(4)
        .position(|w| w == b"BC\xc0\xde")
        .expect("BC magic in DXIL");
    let bc = &dxil[start + 4..];
    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl Bits<'_> {
        fn read(&mut self, n: usize) -> u64 {
            let mut v = 0u64;
            for i in 0..n {
                let byte = self.data[self.pos / 8];
                let bit = (byte >> (self.pos % 8)) & 1;
                v |= u64::from(bit) << i;
                self.pos += 1;
            }
            v
        }
        fn vbr(&mut self, width: usize) -> u64 {
            let mask = (1u64 << (width - 1)) - 1;
            let mut v = 0u64;
            let mut shift = 0;
            loop {
                let chunk = self.read(width);
                v |= (chunk & mask) << shift;
                if chunk >> (width - 1) == 0 {
                    return v;
                }
                shift += width - 1;
            }
        }
        fn align32(&mut self) {
            let rem = self.pos % 32;
            if rem != 0 {
                self.pos += 32 - rem;
            }
        }
    }
    fn unsign(v: u64) -> i64 {
        let mag = (v >> 1) as i64;
        if v & 1 != 0 { -mag } else { mag }
    }

    #[derive(Clone)]
    enum Def {
        Add(u32, u32),
        Call(String, Vec<u32>),
    }

    let mut b = Bits { data: bc, pos: 0 };
    let mut stack: Vec<(u64, usize)> = Vec::new();
    let mut void_ty: Option<u64> = None;
    let mut type_count = 0u64;
    let mut func_ret_ty: HashMap<u64, u64> = HashMap::new();
    let mut val_count = 0u32;
    let mut func_void: HashMap<u32, bool> = HashMap::new();
    let mut const_int: HashMap<u32, i64> = HashMap::new();
    let mut symtab: HashMap<u32, String> = HashMap::new();
    let mut defs: HashMap<u32, Def> = HashMap::new();
    let mut raw_loads: Vec<(u32, u32, u32)> = Vec::new(); // (addr_id, mask_id, align_id)
    let mut inst_id = 0u32;

    while b.pos + 2 <= bc.len() * 8 {
        let width = stack.last().map_or(2, |s| s.1);
        let abbrev = b.read(width);
        match abbrev {
            0 => {
                b.align32();
                if stack.pop().is_none() {
                    break;
                }
            }
            1 => {
                let id = b.vbr(8);
                let w = b.vbr(4) as usize;
                b.align32();
                let _len = b.read(32);
                if id == 12 {
                    inst_id = val_count;
                }
                stack.push((id, w));
            }
            3 => {
                let code = b.vbr(6);
                let n = b.vbr(6) as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(b.vbr(6));
                }
                match stack.last().map(|s| s.0) {
                    Some(17) => match code {
                        2 => {
                            void_ty = Some(type_count);
                            type_count += 1;
                        }
                        21 => {
                            func_ret_ty.insert(type_count, ops[1]);
                            type_count += 1;
                        }
                        3 | 4 | 7 | 8 | 11 | 18 | 20 => {
                            type_count += 1;
                        }
                        _ => {}
                    },
                    Some(8) => match code {
                        7 => val_count += 1,
                        8 => {
                            let is_void = func_ret_ty.get(&ops[0]).copied() == void_ty;
                            func_void.insert(val_count, is_void);
                            val_count += 1;
                        }
                        _ => {}
                    },
                    Some(11) => match code {
                        3 | 6 | 7 => val_count += 1,
                        4 => {
                            const_int.insert(val_count, unsign(ops[0]));
                            val_count += 1;
                        }
                        _ => {}
                    },
                    Some(14) if code == 1 && ops.len() > 1 => {
                        let s: String = ops[1..].iter().map(|&c| c as u8 as char).collect();
                        symtab.insert(ops[0] as u32, s);
                    }
                    Some(12) => match code {
                        1 | 10 | 11 | 44 => {}
                        2 => {
                            let lhs = inst_id - ops[0] as u32;
                            let rhs = inst_id - ops[1] as u32;
                            if ops[2] == 0 {
                                defs.insert(inst_id, Def::Add(lhs, rhs));
                            }
                            inst_id += 1;
                        }
                        34 => {
                            let callee = inst_id - ops[3] as u32;
                            let args: Vec<u32> =
                                ops[4..].iter().map(|&r| inst_id - r as u32).collect();
                            let name = symtab.get(&callee).cloned().unwrap_or_default();
                            if name == "dx.op.rawBufferLoad.f32" {
                                raw_loads.push((args[2], args[4], args[5]));
                            }
                            if !func_void.get(&callee).copied().unwrap_or(false) {
                                defs.insert(inst_id, Def::Call(name, args));
                                inst_id += 1;
                            }
                        }
                        3 | 16 | 20 | 26 | 28 | 29 | 38 | 43 | 46 => {
                            inst_id += 1;
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            _ => break,
        }
    }

    raw_loads
        .into_iter()
        .map(|(addr_id, mask_id, align_id)| {
            let mask = *const_int.get(&mask_id).expect("constant rawBufferLoad mask") as u8;
            // GFX10 scalar loads need only 4-byte alignment, and `view_shift` adds 0, 4, 8 or
            // 12 bytes: a wide load must still claim 4, never 16 (dxil.dll accepts either).
            assert_eq!(const_int.get(&align_id), Some(&4), "rawBufferLoad alignment");
            let mut cur = addr_id;
            let mut has_umin_clamp = false;
            let mut has_view_shift_umax = false;

            // Peel Blackwell 2 GiB clamp: dx.op.binary.i32(40, inner, 0x7fff_ffc0)
            if let Some(Def::Call(name, args)) = defs.get(&cur)
                && name == "dx.op.binary.i32"
                && const_int.get(&args[0]) == Some(&40)
                && const_int.get(&args[2]) == Some(&0x7fff_ffc0)
            {
                has_umin_clamp = true;
                cur = args[1];
            }

            // Peel view_shift wrap guard: dx.op.binary.i32(39, off, off + shift)
            if let Some(Def::Call(name, args)) = defs.get(&cur)
                && name == "dx.op.binary.i32"
                && const_int.get(&args[0]) == Some(&39)
            {
                let (a, b) = (args[1], args[2]);
                let shifted_add = match defs.get(&b) {
                    Some(Def::Add(x, y)) if *x == a || *y == a => Some(a),
                    _ => match defs.get(&a) {
                        Some(Def::Add(x, y)) if *x == b || *y == b => Some(b),
                        _ => None,
                    },
                };
                if let Some(off) = shifted_add {
                    has_view_shift_umax = true;
                    cur = off;
                }
            }

            // Sum any constant addends on the unwrapped byte offset.
            let mut const_offset = 0u32;
            let mut walk = cur;
            for _ in 0..4 {
                if let Some(&k) = const_int.get(&walk) {
                    const_offset = const_offset.wrapping_add(k as u32);
                    break;
                }
                match defs.get(&walk) {
                    Some(Def::Add(x, y)) => {
                        if let Some(&k) = const_int.get(y) {
                            const_offset = const_offset.wrapping_add(k as u32);
                            walk = *x;
                        } else if let Some(&k) = const_int.get(x) {
                            const_offset = const_offset.wrapping_add(k as u32);
                            walk = *y;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }

            RawLoadInfo {
                mask,
                has_umin_clamp,
                has_view_shift_umax,
                const_offset,
            }
        })
        .collect()
}

fn emit_s_buffer_load_cs(
    op: u8,
    count: u8,
    offset: u32,
    resource_heap: bool,
) -> Vec<RawLoadInfo> {
    // s0..s3: root constants (s0 = dynamic soffset)
    // s4: UAV output table -> s[8:11]
    // s6: SRV table or ResourceHeap -> s[16:19]
    // s[32..32+count]: loaded dwords, XOR-folded into s32 and stored to UAV
    let mut words = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(&s_load_dwordx4(16, 6));
    words.extend_from_slice(&s_buffer_load(op, 32, 16, 0, offset));
    for k in 1..count {
        words.push(s_xor_b32(32, 32, 32 + k));
    }
    words.push(v_mov_b32(0, 32));
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);

    let mut used = vec![UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    }];
    if !resource_heap {
        used.push(UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 6,
            slot: 2,
        });
    }

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
            RootParam {
                root: if resource_heap {
                    RootType::ResourceHeap
                } else {
                    RootType::Table
                },
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            },
        ],
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))
        .expect("resource::track");
    let stage_io = io::raise(&p, &native).expect("io::raise");
    let c = crate::dxbc::Container {
        digest: [0; 16],
        version: (0, 0),
        size: 0,
        parts: Vec::new(),
        raw: &[],
    };
    let shader = super::super::emit(&c, &native, &p, &st, &stage_io, &res).expect("emit");
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    inspect_raw_f32_loads(&shader.dxil)
}

#[test]
fn s_buffer_load_dword_stays_scalar_mask1_with_view_shift() {
    let loads = emit_s_buffer_load_cs(0x08, 1, 0, false);
    assert_eq!(loads.len(), 1, "{loads:?}");
    assert_eq!(loads[0].mask, 1);
    assert_eq!(loads[0].const_offset, 0);
    assert!(loads[0].has_view_shift_umax);
    assert!(loads[0].has_umin_clamp);
}

#[test]
fn s_buffer_load_dwordx2_emits_single_mask3_with_view_shift() {
    let loads = emit_s_buffer_load_cs(0x09, 2, 0, false);
    assert_eq!(loads.len(), 1, "{loads:?}");
    assert_eq!(loads[0].mask, 3);
    assert_eq!(loads[0].const_offset, 0);
    assert!(loads[0].has_view_shift_umax);
    assert!(loads[0].has_umin_clamp);
}

#[test]
fn s_buffer_load_dwordx4_emits_single_mask15_with_offset_and_view_shift() {
    let loads = emit_s_buffer_load_cs(0x0a, 4, 16, false);
    assert_eq!(loads.len(), 1, "{loads:?}");
    assert_eq!(loads[0].mask, 15);
    assert_eq!(loads[0].const_offset, 16);
    assert!(loads[0].has_view_shift_umax);
    assert!(loads[0].has_umin_clamp);
}

#[test]
fn s_buffer_load_dwordx8_emits_two_mask15_at_0_and_16() {
    let loads = emit_s_buffer_load_cs(0x0b, 8, 0, false);
    assert_eq!(loads.len(), 2, "{loads:?}");
    assert_eq!(loads.iter().map(|l| l.mask).collect::<Vec<_>>(), vec![15, 15]);
    assert_eq!(
        loads.iter().map(|l| l.const_offset).collect::<Vec<_>>(),
        vec![0, 16]
    );
    assert!(loads.iter().all(|l| l.has_view_shift_umax && l.has_umin_clamp));
}

#[test]
fn s_buffer_load_dwordx16_emits_four_mask15_at_0_16_32_48() {
    let loads = emit_s_buffer_load_cs(0x0c, 16, 0, false);
    assert_eq!(loads.len(), 4, "{loads:?}");
    assert_eq!(
        loads.iter().map(|l| l.mask).collect::<Vec<_>>(),
        vec![15, 15, 15, 15]
    );
    assert_eq!(
        loads.iter().map(|l| l.const_offset).collect::<Vec<_>>(),
        vec![0, 16, 32, 48]
    );
    assert!(loads.iter().all(|l| l.has_view_shift_umax && l.has_umin_clamp));
}

#[test]
fn s_buffer_load_dwordx4_resource_heap_emits_single_mask15() {
    let loads = emit_s_buffer_load_cs(0x0a, 4, 0, true);
    assert_eq!(loads.len(), 1, "{loads:?}");
    assert_eq!(loads[0].mask, 15);
    assert_eq!(loads[0].const_offset, 0);
    assert!(loads[0].has_view_shift_umax);
    assert!(loads[0].has_umin_clamp);
}
