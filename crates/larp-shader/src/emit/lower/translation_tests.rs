//! Instruction lowering checks using the image-load fixture's root constants and UAV sink.

use super::int_image_load_tests::{
    dxil_names, dxil_records, emit_image_load_cs, emit_program, image_program, s_mov_b32, vop1,
    vop2, vop3,
};
use crate::emit::validator::Validator;
use crate::ir;
use crate::native::{HwStage, StageIo};

// Evaluate the short, straight-line expressions emitted by the two helpers
// below. LLVM operand IDs count back from the next value. Keep raw bits so
// sign, NaN payload and the two zeros are observable without a GPU.
fn scalar_bits(build: impl FnOnce(&mut super::Shader, usize) -> super::V) -> u32 {
    let mut shader = super::Shader::new(false);
    let c = shader.entry;
    let result = build(&mut shader, c);
    shader.m.terminate(c, super::Term::Ret);
    let mut values = Vec::<u32>::new();
    let mut constants = 0;
    dxil_records(&shader.m.write(), |block, code, ops| {
        let read = |i: usize| values[values.len() - ops[i] as usize];
        let f = |i| f32::from_bits(read(i));
        let bits = match (block, code) {
            (11, 4) => {
                let n = (ops[0] >> 1) as u32;
                if ops[0] & 1 == 0 { n } else { n.wrapping_neg() }
            }
            (11, 6) => ops[0] as u32,
            (12, 1) => {
                constants = values.len();
                return;
            }
            (12, 2) if ops[2] == super::Bin::Sub as u64 => (f(0) - f(1)).to_bits(),
            (12, 2) if ops[2] == super::Bin::Add as u64 => (f(0) + f(1)).to_bits(),
            (12, 3) if ops[2] == super::Cast::Bitcast as u64 => read(0),
            (12, 28) if ops[2] == u64::from(super::pred::OLE) => u32::from(f(0) <= f(1)),
            (12, 28) if ops[2] == u64::from(super::pred::OGE) => u32::from(f(0) >= f(1)),
            (12, 28) if ops[2] == u64::from(super::pred::IUGE) => u32::from(read(0) >= read(1)),
            (12, 28) if ops[2] == u64::from(super::pred::IULE) => u32::from(read(0) <= read(1)),
            (12, 28) if ops[2] == u64::from(super::pred::EQ) => u32::from(read(0) == read(1)),
            (12, 28) if ops[2] == u64::from(super::pred::NE) => u32::from(read(0) != read(1)),
            (12, 2) if ops[2] == super::Bin::And as u64 => read(0) & read(1),
            (12, 29) => read(usize::from(read(2) == 0)),
            (12, 34) if read(4) == 27 => f(5).floor().to_bits(),
            (12, 10) => return,
            (12, _) => panic!("unexpected scalar instruction {code}: {ops:?}"),
            _ => return,
        };
        values.push(bits);
    });
    match result {
        super::V::Inst(i) => values[constants + i as usize],
        super::V::Const(i) => values[i as usize],
        _ => unreachable!(),
    }
}

#[test]
fn ray_start_clamps_before_validation_and_preserves_nan_bits() {
    for x in [
        f32::NEG_INFINITY,
        -3.0,
        -0.0,
        0.0,
        f32::from_bits(1), // a denormal t min is kept, as ray_valid keeps it
        f32::from_bits(0x8000_0001), // and a negative one is clamped
        0.25,
        f32::INFINITY,
        f32::from_bits(0xff80_0123),
        f32::from_bits(0x7fc0_1234),
    ] {
        let bits = scalar_bits(|s, c| {
            let input = s.m.i32(x.to_bits());
            super::rayquery::clamp_tmin(s, c, input)
        });
        assert_eq!(bits, if x <= 0.0 { 0 } else { x.to_bits() });
        let start = f32::from_bits(bits);
        assert!(start.is_nan() || start > -1.0);
        assert_eq!(start <= 0.0, x <= 0.0);
    }
}

/// A wave64 first-lane read on two 32-lane host waves (larpcity/larp#5912): the lower half's
/// lane unless only the upper half has one in EXEC, and lane 0 (the lower half's value) when
/// neither has: the case NVIDIA's driver 610.88 got wrong with the nested selects.
#[test]
fn first_of_halves_keeps_lane_zero_when_exec_is_empty() {
    const LO: u32 = 0x1111_1111;
    const HI: u32 = 0x2222_2222;
    for (lo_has, hi_has, want, case) in [
        (1, 1, LO, "both halves"),
        (0, 1, HI, "only the upper half"),
        (1, 0, LO, "only the lower half"),
        (0, 0, LO, "neither half"),
        (0x8000_0000, 0x8000_0000, LO, "high bits only, both halves"),
        (0, 0x8000_0000, HI, "high bits only, upper half"),
    ] {
        let bits = scalar_bits(|s, c| {
            let (lo_has, hi_has) = (s.m.i32(lo_has), s.m.i32(hi_has));
            let (lo, hi) = (s.m.i32(LO), s.m.i32(HI));
            super::first_of_halves(s, c, lo_has, hi_has, lo, hi)
        });
        assert_eq!(bits, want, "{case}");
    }
}

/// larpcity/larp#5912 is a change of shape with the same truth table (above): one `and` of the
/// two compares and one select, not two nested selects (the form NVIDIA's driver 610.88
/// mis-compiled). Reverting to the nested form fails here.
#[test]
fn first_of_halves_is_one_select_on_one_condition() {
    let mut shader = super::Shader::new(false);
    let c = shader.entry;
    let ins: Vec<_> = (0..4).map(|k| shader.m.i32(k)).collect();
    let r = super::first_of_halves(&mut shader, c, ins[0], ins[1], ins[2], ins[3]);
    let _ = r;
    shader.m.terminate(c, super::Term::Ret);
    let (mut cmps, mut ands, mut selects, mut other) = (Vec::new(), 0, 0, 0);
    dxil_records(&shader.m.write(), |block, code, ops| match (block, code) {
        (12, 28) => cmps.push(ops[2]),
        (12, 2) if ops[2] == super::Bin::And as u64 => ands += 1,
        (12, 29) => selects += 1,
        (12, 1 | 10) => {}
        (12, _) => other += 1,
        _ => {}
    });
    cmps.sort_unstable();
    assert_eq!(cmps, [u64::from(super::pred::EQ), u64::from(super::pred::NE)]);
    assert_eq!((ands, selects, other), (1, 1, 0));
}

#[test]
fn round_rpi_handles_both_sides_of_ties_and_large_odd_integers() {
    for x in [
        -8_388_609.0f32,
        -1.5,
        -0.5,
        0.5,
        1.5,
        8_388_609.0,
        16_777_215.0,
    ] {
        for a in [x.next_down(), x, x.next_up()] {
            let bits = scalar_bits(|s, c| {
                let input = s.m.f32(a.to_bits());
                super::round_rpi(s, c, input)
            });
            assert_eq!(
                f32::from_bits(bits) as i32,
                (f64::from(a) + 0.5).floor() as i32,
                "{a}"
            );
        }
    }
}

#[test]
fn move_and_select_modifiers_match_integer_masks() {
    // v_mov_b32 v0, -abs(v1) must clear the sign before flipping it.
    let [lo, hi] = vop3(0x181, 0, 257, 0, 0);
    let mov = emit_image_load_cs(&[lo | 1 << 8, hi | 1 << 29]);
    let [a0, a1] = vop3(0x11b, 6, 257, 255, 0);
    let [x0, x1] = vop3(0x11d, 0, 262, 255, 0);
    let masks = emit_image_load_cs(&[a0, a1, 0x7fff_ffff, x0, x1, 0x8000_0000]);
    assert!(mov == masks, "modified move differs from AND then XOR");

    // v_cndmask_b32 v0, -v1, abs(v2), vcc. The mask is a separate operand.
    let cmp = 0x7c00_0000 | 0xc2 << 17 | 3 << 9 | 128;
    let [lo, hi] = vop3(0x101, 0, 257, 258, 106);
    let selected = emit_image_load_cs(&[cmp, lo | 2 << 8, hi | 1 << 29]);
    let [x0, x1] = vop3(0x11d, 6, 257, 255, 0);
    let [a0, a1] = vop3(0x11b, 7, 258, 255, 0);
    let masks = emit_image_load_cs(&[
        cmp,
        x0,
        x1,
        0x8000_0000,
        a0,
        a1,
        0x7fff_ffff,
        vop2(1, 0, 7, 262),
    ]);
    assert!(
        selected == masks,
        "select modified the wrong arm or used float arithmetic"
    );
}

#[test]
fn modifiers_follow_sdwa_and_dpp_and_keep_output_clamp() {
    // v_mov_b32 v0, -v1 with either SDWA (high word) or DPP (quad permutation).
    // The same selection followed by a separate XOR must give the same DXIL.
    for (src, ext) in [
        (0xf9, 5 << 16 | 6 << 8 | 1),
        (0xfa, 0xff00_0000 | 0xb1 << 8 | 1),
    ] {
        let mov = emit_image_load_cs(&[vop1(1, 0, src), ext | 1 << 20]);
        let [x0, x1] = vop3(0x11d, 0, 262, 255, 0);
        let masks = emit_image_load_cs(&[vop1(1, 6, src), ext, x0, x1, 0x8000_0000]);
        assert!(mov == masks, "wrong modifier order on src0 {src:#x}");
    }

    let cmp = 0x7c00_0000 | 0xc2 << 17 | 3 << 9 | 128;
    let [lo, hi] = vop3(0x101, 0, 257, 258, 106);
    let clamped = emit_image_load_cs(&[cmp, lo | 1 << 15, hi | 1 << 29]);
    assert!(dxil_names(&clamped).iter().any(|n| n == "dx.op.unary.f32"));
}

#[test]
fn array_lod_reads_only_spatial_vgprs() {
    use crate::gfx10::{Fields, Operand};

    let mut validator = Validator::default_path().map(|path| Validator::load(Some(&path)).unwrap());
    for (dim, a16, count) in [(4, false, 1), (5, false, 2), (4, true, 1), (5, true, 1)] {
        // End exactly at v255. A phantom array slice would make IR
        // construction reject the query before the emitter can see it.
        let first = (256_u16 - u16::from(count)) as u8;
        let mut body: Vec<_> = (12..16).map(|s| s_mov_b32(s, 128)).collect();
        for i in 0..count {
            body.push(vop1(0x001, first + i, u16::from(i)));
        }
        body.extend([
            0x3c << 26 | 0x60 << 18 | 1 << 8 | dim << 3,
            u32::from(a16) << 30 | 3 << 21 | 4 << 16 | u32::from(first),
        ]);
        let mut native = image_program(&body);
        native.vgprs = 256;
        native.stage = HwStage::Ps;
        native.io = StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: vec![],
        };
        let p = ir::build(&native.code, false, native.vgprs).unwrap();
        let lod = p.blocks[0]
            .insts
            .iter()
            .find(|i| i.name() == "image_get_lod")
            .unwrap();
        let Fields::Image { addr, .. } = &lod.fields else {
            unreachable!()
        };
        assert!(matches!(addr.as_slice(), [Operand::Vector { reg, dwords }]
            if *reg == first && *dwords == count));
        let mut dxil = emit_program(&native, &p);
        assert!(
            dxil_names(&dxil)
                .iter()
                .any(|n| n == "dx.op.calculateLOD.f32")
        );
        if let Some(v) = &mut validator {
            v.validate(&mut dxil).expect("array LOD DXIL");
        }
    }
}

/// An image sample through an immediate sampler is lowered with one division per spatial
/// coordinate (the move toward the texel after an edge, larpcity/larp#4426) only in a program
/// `by_hash::ROUNDED_POINT_SAMPLES` names and only when the sampler rounds its point samples,
/// so on any host, without a GPU. `image_sample_l` with a point mip filter (what the listed
/// program, CS_MinMaxGenerateMipMaps, runs) and `image_sample_lz` with a bias up both take the
/// level the host reads from the sampler's bias and bounds (min/max of f32, then UMin with the
/// view's last level); the DXIL is validated where dxil.dll is installed.
#[test]
fn only_rounding_point_samplers_move_both_coordinates() {
    use crate::emit::by_hash::{Lowering, enter_lowering};

    const SAMPLE_L: u32 = 0x24;
    const SAMPLE_LZ: u32 = 0x27;
    let mut validator = Validator::default_path().map(|path| Validator::load(Some(&path)).unwrap());
    let mut lower = |listed: bool, op: u32, words: [u32; 3]| {
        let lowering = Lowering { rounded_points: listed, ..Lowering::default() };
        let _lowering = enter_lowering(lowering);
        let mut body = Vec::new();
        for (reg, word) in [(24, words[0]), (25, words[1]), (26, words[2]), (27, 0)] {
            body.extend([s_mov_b32(reg, 0xFF), word]);
        }
        // image_sample_l(z) v5, v[1:2] (v3: the level, for _l), s[16:23], s[24:27] dmask:0x1
        body.extend([0x3C << 26 | op << 18 | 1 << 8 | 1 << 3, 6 << 21 | 4 << 16 | 5 << 8 | 1]);
        body.push(vop1(0x001, 0, 256 + 5));
        let native = image_program(&body);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let mut dxil = emit_program(&native, &p);
        let mut count = 0;
        dxil_records(&dxil, |block, code, operands| {
            // LLVM function block, BINOP record, fdiv of a spatial coordinate.
            if block == 12 && code == 2 && operands.get(2) == Some(&(super::Bin::SDiv as u64)) {
                count += 1;
            }
        });
        if listed && let Some(v) = &mut validator {
            v.validate(&mut dxil).expect("rounded point sample DXIL");
        }
        (count, dxil_names(&dxil))
    };
    let divisions = |l: &mut dyn FnMut(bool, u32, [u32; 3]) -> (i32, Vec<String>), listed, w0, w2| {
        l(listed, SAMPLE_LZ, [w0, 0, w2]).0
    };
    let clamp = 2 | 2 << 3 | 2 << 6;
    assert_eq!(divisions(&mut lower, true, clamp, 0), 2);
    assert_eq!(divisions(&mut lower, false, clamp, 0), 0, "program not listed");
    assert_eq!(divisions(&mut lower, true, clamp | 1 << 27, 0), 0, "truncating sampler");
    assert_eq!(divisions(&mut lower, true, clamp, 1 << 20), 0, "linear magnification");
    assert_eq!(divisions(&mut lower, true, clamp, 1 << 22), 0, "linear minification");
    assert_eq!(divisions(&mut lower, true, clamp, 2 << 26), 0, "linear mip filter");

    // Levels 0 to 2 (max_lod 2.0 = 512/256 in word 1 bits 12-23) and a point mip filter.
    let (levels, point_mip) = (512 << 12, 1 << 26);
    let chooses_level = |names: &[String]| {
        ["dx.op.binary.f32", "dx.op.binary.i32"].iter().all(|n| names.iter().any(|m| m == n))
    };
    let (moved, names) = lower(true, SAMPLE_L, [clamp, levels, point_mip]);
    assert_eq!(moved, 2, "image_sample_l with a point mip filter");
    assert!(chooses_level(&names), "image_sample_l: the level from the bias and bounds");
    let (moved, names) = lower(false, SAMPLE_L, [clamp, levels, point_mip]);
    assert_eq!(moved, 0, "image_sample_l, program not listed");
    assert!(!chooses_level(&names), "image_sample_l, program not listed");
    // _lz biased up by one level (word 2 bits 0-13: 256/256).
    let (moved, names) = lower(true, SAMPLE_LZ, [clamp, levels, point_mip | 256]);
    assert_eq!(moved, 2, "image_sample_lz biased up");
    // Its level is all constants but the view's last level: the f32 bounds fold, the UMin stays.
    assert!(names.iter().any(|n| n == "dx.op.binary.i32"), "image_sample_lz biased up: UMin with the view's levels");
    assert_eq!(lower(true, SAMPLE_L, [clamp, levels, 2 << 26]).0, 0, "image_sample_l, linear mip filter");
}
