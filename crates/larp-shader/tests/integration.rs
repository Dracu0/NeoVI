//! Consolidated integration tests for `larp-shader`.
//!
//! `decode_allocations.rs` stays in its own test binary because it installs a
//! `#[global_allocator]`.

/// Issue #271 (larp #2998): CS_GenerateRayCoords (022eb4531da1421b), the
/// atmospheric fog's classifier, must not let a padded lane of a partial 2x2
/// group reserve a tile-list slot. The rule's decoded bounds guard is run on a
/// synthetic fog dispatch.
///
/// Here, not in `src/`: `emit/by_hash.rs` is among `larp_shader::sources`, and
/// a test added to it would change the key of every kept translation.
mod fog_tile_bounds {
    use larp_shader::gfx10::{self, Fields, Operand};

    const GUARD: &[u32] = include!("../src/emit/by_hash/fog_tile_bounds.rs");

    fn bounds_compares() -> [(usize, usize); 2] {
        // Stand in for the append and early-exit paths with distinct s_endpgms.
        let end = 0x7b4 - 0x750;
        let mut code = vec![0xbf81_0000_u32; end / 4 + 1];
        code[..GUARD.len()].copy_from_slice(GUARD);
        let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
        let ins = gfx10::decode(&bytes).unwrap();
        assert_eq!(ins.len(), 5);
        assert_eq!(ins[2].name(), Some("s_cbranch_execz"));
        assert_eq!(ins[3].offset, GUARD.len() * 4);
        assert_eq!(ins[4].offset, end);

        std::array::from_fn(|i| {
            assert_eq!(ins[i].name(), Some("v_cmpx_gt_u32"));
            let Fields::Valu(operands) = ins[i].fields(false) else {
                panic!("expected a vector compare");
            };
            let [Operand::Scalar { code, .. }, Operand::Vector { reg, .. }] = operands.src[..]
            else {
                panic!("expected a scalar dimension and a vector coordinate");
            };
            let dimension = match code {
                12 => 0, // width
                13 => 1, // height
                _ => panic!("unexpected dimension register s{code}"),
            };
            let coordinate = match reg {
                0 => 0, // x
                5 => 1, // y
                _ => panic!("unexpected coordinate register v{reg}"),
            };
            (dimension, coordinate)
        })
    }

    // An empty EXEC branches around the append. Partial groups fall through
    // with the surviving lanes still active.
    fn append_lanes(
        compares: [(usize, usize); 2],
        size: [u32; 2],
        tiles: [[u32; 2]; 4],
    ) -> Option<[bool; 4]> {
        let mut exec = [true; 4];
        for (dimension, coordinate) in compares {
            for (active, tile) in exec.iter_mut().zip(tiles) {
                *active &= size[dimension] > tile[coordinate];
            }
        }
        exec.contains(&true).then_some(exec)
    }

    #[test]
    fn partial_fog_groups_only_reserve_visible_tiles() {
        const SIZES: [u32; 5] = [1, 2, 159, 160, 161];
        let compares = bounds_compares();
        for width in SIZES {
            for height in SIZES {
                let size = [width, height];
                // Move a synthetic straight class boundary past each edge of the grid.
                for axis in 0..2 {
                    let n = size[axis];
                    for split in [0, 1, 2, n.saturating_sub(1), n, n + 1] {
                        let mut lists = [Vec::new(), Vec::new()];
                        // Include one wholly padded group on each axis to hit the early exit.
                        for y in (0..height + 2).step_by(2) {
                            for x in (0..width + 2).step_by(2) {
                                let tiles = [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]];
                                let Some(exec) = append_lanes(compares, size, tiles) else {
                                    continue;
                                };
                                for (active, tile) in exec.into_iter().zip(tiles) {
                                    if active {
                                        let class = usize::from(tile[axis] < split);
                                        lists[class].push(tile);
                                    }
                                }
                            }
                        }
                        assert_eq!(lists[1].len(), (split.min(n) * size[1 - axis]) as usize);
                        let mut seen = vec![false; (width * height) as usize];
                        for [x, y] in lists.into_iter().flatten() {
                            assert!(
                                x < width && y < height,
                                "tile ({x},{y}) outside {width}x{height}"
                            );
                            let slot = &mut seen[(y * width + x) as usize];
                            assert!(!*slot, "duplicate tile ({x},{y}) in {width}x{height}");
                            *slot = true;
                        }
                        assert!(
                            seen.iter().all(|&present| present),
                            "missing tile in {width}x{height}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fog_guard_checks_unsigned_coordinates_before_append() {
        let compares = bounds_compares();
        for axis in 0..2 {
            // -1 and INT_MIN as register bits. A high coordinate on one axis
            // must not alias a visible tile via packing or slot arithmetic.
            let tiles_at = |values: [u32; 4]| {
                values.map(|value| {
                    let mut tile = [0, 0];
                    tile[axis] = value;
                    tile
                })
            };
            assert_eq!(
                append_lanes(
                    compares,
                    [160, 160],
                    tiles_at([159, 160, u32::MAX, 1 << 31])
                ),
                Some([true, false, false, false])
            );

            // Predicate-only limits, independent of supported texture extents.
            // Exercise both sides of the unsigned sign bit and the largest
            // representable bound without allocating a grid or adding one to MAX.
            for (bound, coords, expected) in [
                (0, [0, 1, 1 << 31, u32::MAX], None),
                (
                    1 << 31,
                    [i32::MAX as u32, 1 << 31, u32::MAX - 1, u32::MAX],
                    Some([true, false, false, false]),
                ),
                (
                    u32::MAX,
                    [i32::MAX as u32, 1 << 31, u32::MAX - 1, u32::MAX],
                    Some([true, true, true, false]),
                ),
            ] {
                let mut size = [1, 1];
                size[axis] = bound;
                assert_eq!(append_lanes(compares, size, tiles_at(coords)), expected);
            }
        }
    }

    #[test]
    fn largest_fog_grid_keeps_both_lists_addressable() {
        // D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION, in texels. The reconstruction
        // dispatch processes 8x8 texels per tile.
        const D3D12_TEXTURE_AXIS: u32 = 16_384;
        let axis = D3D12_TEXTURE_AXIS.div_ceil(8);
        let last = axis - 1;
        let tiles = [[last, last], [axis, last], [last, axis], [u32::MAX, last]];
        assert_eq!(
            append_lanes(bounds_compares(), [axis, axis], tiles),
            Some([true, false, false, false])
        );

        // The shader has a signed 32-bit stride and adds the list-local index
        // to either zero or that stride. Check the last possible entry.
        let axis = i32::try_from(axis).unwrap();
        let stride = axis.checked_mul(axis).unwrap();
        assert_eq!(stride, 4_194_304);
        assert_eq!(stride.checked_add(stride - 1), Some(8_388_607));
    }
}

/// The sampler words' LOD bias fields: the bias and the secondary bias add (VODKA `#1099`'s
/// reading of `SQ_IMG_SAMP_WORD2`), within D3D12's limits.
mod sampler_lod_bias {
    use larp_shader::emit::StaticSampler;

    fn bias(word2: u32) -> f32 {
        StaticSampler::from_words([0, 0, word2, 0]).mip_lod_bias
    }

    #[test]
    fn the_primary_bias_alone_reads_as_before() {
        assert_eq!(bias(0), 0.0);
        assert_eq!(bias(0x0100), 1.0);
        assert_eq!(bias(0x3f00), -1.0); // 14-bit two's complement of -256
    }

    #[test]
    fn the_secondary_bias_adds_in_sixteenths() {
        assert_eq!(bias(0x08 << 14), 0.5);
        assert_eq!(bias(0x38 << 14), -0.5); // 6-bit two's complement of -8
        assert_eq!(bias(0x0100 | (0x08 << 14)), 1.5);
    }

    #[test]
    fn the_sum_stays_inside_the_hardware_range() {
        assert_eq!(bias(0x2000), -16.0); // the primary's minimum, -32 clamped to -16
        assert_eq!(bias(0x1fff), 15.99);
    }
}

/// SCC of the signed scalar adds (`s_add_i32`, `s_sub_i32`, `s_addk_i32`):
/// the signed overflow of the operation (GFX10 ISA), which a later
/// instruction may read like any other SCC.
mod scalar_scc {
    use larp_shader::dxbc::Container;
    use larp_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use larp_shader::{emit, io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn sop2(opcode: u32, dst: u32, src0: u32, src1: u32) -> u32 {
        0x8000_0000 | opcode << 23 | dst << 16 | src1 << 8 | src0
    }

    fn sopk(opcode: u32, dst: u32, imm: u16) -> u32 {
        0xB000_0000 | opcode << 23 | dst << 16 | u32::from(imm)
    }

    fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
    }

    fn s_load_dwordx4(dst: u32, base: u32) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125 << 25]
    }

    fn v_mov(dst: u32, src: u32) -> u32 {
        0x7E00_0200 | dst << 17 | src
    }

    /// A compute program that makes SCC with `make`, picks 1 or 0 by it
    /// (`s_cselect_b32`) and stores the pick through a raw buffer view.
    fn assert_translates(what: &str, make: &[u32]) {
        const S_CSELECT_B32: u32 = 0x0a;
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(make);
        // 129: the inline constant 1, 128: 0.
        words.push(sop2(S_CSELECT_B32, 6, 129, 128));
        words.push(v_mov(0, 6));
        // buffer_store_dword v0, off, s[8:11], 0
        words.extend([0x38 << 26 | 0x1C << 18, 0x80 << 24 | (8 >> 2) << 16]);
        words.push(S_ENDPGM);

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
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let c = Container {
            digest: [0; 16],
            version: (0, 0),
            size: 0,
            parts: Vec::new(),
            raw: &[],
        };
        let shader = emit::emit(&c, &native, &p, &st, &io, &res)
            .unwrap_or_else(|e| panic!("{what} followed by a read of its SCC: {e}"));
        if let Ok(mut v) =
            emit::validator::Validator::load(emit::validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy)
                .unwrap_or_else(|e| panic!("{what} DXIL validation failed: {e}"));
        }
    }

    #[test]
    fn signed_scalar_add_sets_scc() {
        const S_ADD_I32: u32 = 0x02;
        assert_translates("s_add_i32", &[sop2(S_ADD_I32, 7, 0, 1)]);
    }

    #[test]
    fn signed_scalar_sub_sets_scc() {
        const S_SUB_I32: u32 = 0x03;
        assert_translates("s_sub_i32", &[sop2(S_SUB_I32, 7, 0, 1)]);
    }

    #[test]
    fn signed_scalar_addk_sets_scc() {
        const S_ADDK_I32: u32 = 0x0f;
        assert_translates("s_addk_i32", &[s_mov_b32(7, 0), sopk(S_ADDK_I32, 7, 0x8000)]);
    }

    /// The emitted test, `((a ^ r) & (b ^ r)) < 0` for an add and
    /// `((a ^ b) & (a ^ r)) < 0` for a subtraction (`r` the wrapped result),
    /// against Rust's own overflow on the values around the edges.
    #[test]
    fn overflow_rule_matches_wrapping_arithmetic() {
        let edges = [
            0,
            1,
            2,
            -1,
            -2,
            i32::MAX,
            i32::MAX - 1,
            i32::MIN,
            i32::MIN + 1,
            0x4000_0000,
            -0x4000_0000,
            -0x8000,
            0x7FFF,
        ];
        for a in edges {
            for b in edges {
                let r = a.wrapping_add(b);
                assert_eq!(
                    (a ^ r) & (b ^ r) < 0,
                    a.checked_add(b).is_none(),
                    "{a} + {b}"
                );
                let r = a.wrapping_sub(b);
                assert_eq!(
                    (a ^ b) & (a ^ r) < 0,
                    a.checked_sub(b).is_none(),
                    "{a} - {b}"
                );
            }
        }
    }
}

/// Issue #2806: the shadow-mask atlas of the constant-cost local shadows is
/// written and read as `round(63 sqrt(v)) << 2 | min(class, 3)` by every
/// program of it, so that the tiled lighting's byte / 255 reads the
/// visibility. The translated writers' rules store the value above the class,
/// and no replacement of the atlas keeps the console's `class << 6 | value`.
///
/// Here, not in `src/`: `emit/by_hash.rs` is among `larp_shader::sources`, and
/// a test added to it would change the key of every kept translation. The rules
/// are read from the text of `emit/by_hash/code.rs`, whose table is the
/// crate's own.
mod shadow_atlas {
    use std::path::Path;

    /// The words of every rule of `code.rs` whose `fnv` is `fnv`, in table order.
    fn rule_words(fnv: &str) -> Vec<u32> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/code.rs");
        let text = std::fs::read_to_string(path).unwrap();
        let mut words = Vec::new();
        for rule in text.split("Code {").skip(1) {
            if !rule.contains(&format!("fnv: {fnv},")) {
                continue;
            }
            let list = rule.split("words: &[").nth(1).unwrap();
            // Up to the list's `]`, past the comments (which name registers as `s[36:37]`).
            for line in list.lines().map(|l| l.split("//").next().unwrap().trim()) {
                let (line, end) = match line.split_once(']') {
                    Some((line, _)) => (line, true),
                    None => (line, false),
                };
                for word in line.split(',').map(str::trim).filter(|w| !w.is_empty()) {
                    let hex = word.trim_start_matches("0x").replace('_', "");
                    words.push(u32::from_str_radix(&hex, 16).unwrap());
                }
                if end {
                    break;
                }
            }
        }
        assert!(!words.is_empty(), "no rule with fnv {fnv}");
        words
    }

    /// `words` in SP3 syntax.
    fn text(words: &[u32]) -> Vec<String> {
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.extend(0xBF81_0000u32.to_le_bytes()); // s_endpgm, so the decoder ends there
        let insts = larp_shader::gfx10::decode(&bytes).unwrap();
        insts[..insts.len() - 1]
            .iter()
            .map(|i| i.text(false))
            .collect()
    }

    #[test]
    fn translated_writers_keep_the_visibility_in_the_high_bits() {
        // e6ac855a4cddb16d (ScreenSpaceOnlyCheckerboard) shifts the value it
        // stores with class 0 and puts the value above the class in the one it
        // encodes.
        assert_eq!(
            text(&rule_words("0x342a_9848_c7dc_1377")),
            [
                "s_and_b32 s39, s80, exec_lo",
                "s_mov_b32 s36, exec_lo",
                "v_fma_f32 v9, lit(0x427c0000), v9, 0.5",
                "v_cvt_u32_f32 v5, v9",
                "v_lshlrev_b32 v5, 2, v5",
                "v_lshl_or_b32 v6, v6, 2, v7",
            ]
        );
        // The Checkerboard rule merges two `s_and_b32`: the title's words it
        // replaces decode as s0 = s80 & exec_lo, s36 = exec_lo, s39 = exec_lo & s0,
        // so s39 (and SCC, s39 != 0) is s80 & exec_lo, what the merged one computes.
        assert_eq!(
            text(&[0x8700_7E50, 0xBEA4_037E, 0x8727_007E]),
            [
                "s_and_b32 s0, s80, exec_lo",
                "s_mov_b32 s36, exec_lo",
                "s_and_b32 s39, exec_lo, s0",
            ]
        );
        // eb9a057a81d18c42 (ScreenSpaceOnlyFullRes) shifts the value it stores
        // with class 0, with the exec save it drops read from the one it keeps.
        assert_eq!(
            text(&rule_words("0x40c3_10aa_bce1_82f4")),
            [
                "s_mov_b64 s[36:37], exec",
                "v_fma_f32 v5, lit(0x427c0000), v5, 0.5",
                "v_cvt_u32_f32 v5, v5",
                "v_lshlrev_b32 v5, 2, v5",
                "s_mov_b64 exec, s[36:37]",
            ]
        );
    }

    #[test]
    fn replacements_keep_the_visibility_in_the_high_bits() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        if !dir.is_dir() {
            // vodka-rdna keeps no replacement shader sources (they come from VODKA's release).
            return;
        }
        for hash in [
            "96ccb14ef981fd85",
            "0e64f14fae060d04",
            "002e93a6cc2aa355",
            "07c93bfb77fecebb",
            "dbdbf36298727135",
            "b1eb5db361c10621",
            "c07823591d4c66c0",
        ] {
            let text = std::fs::read_to_string(dir.join(format!("{hash}.compute.hlsl"))).unwrap();
            let code: Vec<&str> = text
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect();
            let stores = code.iter().filter(|l| l.contains("mad(63.0f")).count();
            let ours = code
                .iter()
                .filter(|l| l.contains("mad(63.0f") && l.contains("<< 2u) |"))
                .count();
            assert!(
                stores > 0 && stores == ours,
                "{hash}: {ours} of {stores} stores ours"
            );
            let class_at_6 = code.iter().any(|l| l.contains(">> 6u) & 3u"));
            assert!(!class_at_6, "{hash} reads the class at bit 6");
        }
    }

    /// DXC can sink a second ballot into each arm of the allocating branch, losing
    /// the leader's bit from the other lanes' prefix counts (larpcity/larp #3958).
    #[test]
    fn local_shadow_allocations_reuse_the_ballot_that_reserved_the_slots() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        if !dir.is_dir() {
            return; // vodka-rdna uses the release pack.
        }
        // (predicate, ballot before the atomic, mask used for the prefix) for
        // the atlas allocation and then for the 12-byte denoiser records.
        for (hash, sites) in [
            ("002e93a6cc2aa355", [(17684, 17685, 17706), (17749, 17750, 17769)]),
            ("0e64f14fae060d04", [(19378, 19379, 19400), (19446, 19447, 19466)]),
            ("96ccb14ef981fd85", [(22448, 22449, 22470), (22516, 22517, 22536)]),
            ("dbdbf36298727135", [(33430, 33431, 33460), (33514, 33515, 33546)]),
        ] {
            let text = std::fs::read_to_string(dir.join(format!("{hash}.compute.hlsl"))).unwrap();
            for (predicate, mask, prefix) in sites {
                let ballot = format!("WaveActiveBallot(_{predicate})");
                assert_eq!(text.matches(&ballot).count(), 1, "{hash}: {ballot}");
                let take = format!("uint4 _{mask} = {ballot};");
                let reuse = format!("uint4 _{prefix} = _{mask};");
                let branch = text
                    .split_once(&take)
                    .and_then(|(_, tail)| tail.split_once(&reuse))
                    .unwrap_or_else(|| panic!("{hash}: expected {take} before {reuse}"))
                    .0;
                assert!(branch.contains(".InterlockedAdd("), "{hash}: {ballot}");
            }
        }
    }

    #[test]
    fn shadow_candidates_keep_shifted_vector_loads_and_validate_rays_before_tracing() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        if !dir.is_dir() {
            return;
        }
        let text = std::fs::read_to_string(dir.join("trace_shadow_rays.hlsli")).unwrap();
        for (load, count) in [
            ("records.Load2(shadow_rays_shift_off(records_shift,", 1),
            ("records.Load4(shadow_rays_shift_off(records_shift,", 1),
            ("palette.Load3(shadow_rays_shift_off(palette_shift,", 2),
            ("buf_11832.Load2(shift_11832)", 1),
            ("buf_11832.Load2(shadow_rays_shift_off(shift_11832,", 1),
            ("buf_11938.Load2(shadow_rays_shift_off(shift_11938,", 6),
        ] {
            assert_eq!(text.matches(load).count(), count, "{load}");
        }
        for slot in ["_11832", "_11938"] {
            assert!(text.contains(&format!("ResourceDescriptorHeap[NonUniformResourceIndex({slot})]")));
        }
        let (before, _) = text.split_once("q.TraceRayInline(").unwrap();
        let (_, guard) = before.split_once("float t0 = max(tmin, 0.0f);").unwrap();
        assert!(guard.contains("!(t0 < tmax) || isnan(tmin) || any(isnan(origin)) || any(isnan(direction))"));
        assert!(guard.contains("return h;"));
        assert!(guard.contains("RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES"));
        assert!(guard.contains("RayDesc ray = { origin, t0, direction, tmax };"));
    }
}

/// `larp_shader::sources` (part of what identifies the translator, and so
/// of every kept translation's key) holds every source of the crate but the
/// data entries of the rules by hash and the files only tests compile, each
/// exactly once.
///
/// Here, not in `src/`: `lib.rs` is among the sources, and a test added to
/// it would change the key of every kept translation.
mod sources {
    use std::collections::HashSet;
    use std::path::{Path, PathBuf};

    /// First line of a data-entries file: its hash keys its own programs, not
    /// the translator's.
    const DATA_ENTRIES: &str = "// The entries of ";

    /// Whether `name` (relative to `src`, `/`-separated) is a module its parent
    /// declares only for tests: `#[cfg(test)]` on the line before `mod <stem>;`.
    /// Such a file is never compiled into the translator, so editing it must not
    /// change every kept translation's key. Nothing else is exempt: a file the
    /// translator compiles, `#[cfg(test)]` blocks inside it included, stays listed.
    fn test_only(src: &Path, name: &str) -> bool {
        let path = Path::new(name);
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return false };
        let dir = path.parent().unwrap_or(Path::new(""));
        // The parent module: `dir/mod.rs`, or `dir.rs` beside the folder, or
        // `lib.rs` for a file at the top.
        let parents = if dir.as_os_str().is_empty() {
            vec![src.join("lib.rs")]
        } else {
            vec![src.join(dir).join("mod.rs"), src.join(dir.with_extension("rs"))]
        };
        let decl = format!("#[cfg(test)]\nmod {stem};");
        parents
            .iter()
            .filter_map(|p| std::fs::read_to_string(p).ok())
            .any(|t| {
                t.replace("\r\n", "\n")
                    .lines()
                    .map(str::trim)
                    .collect::<Vec<_>>()
                    .join("\n")
                    .contains(&decl)
            })
    }

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    #[test]
    fn sources_holds_every_source_but_the_data_entries_once() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        files.sort();

        let sources = larp_shader::sources();
        let listed: HashSet<&str> = sources.iter().copied().collect();
        assert_eq!(listed.len(), sources.len(), "duplicate entry in `larp_shader::sources`");

        let mut missing = Vec::new();
        let mut code = 0usize;
        for path in files {
            let name = path
                .strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(&path).unwrap();
            let in_sources = listed.contains(text.as_str());
            if text.starts_with(DATA_ENTRIES) {
                assert!(
                    !in_sources,
                    "{name}: data entries are not the translator's sources"
                );
            } else if test_only(&src, &name) {
                assert!(
                    !in_sources,
                    "{name}: only tests compile it; it is not the translator's source"
                );
            } else {
                code += 1;
                if !in_sources {
                    missing.push(name);
                }
            }
        }
        assert!(
            missing.is_empty(),
            "add to `larp_shader::sources`: {}",
            missing.join(", ")
        );
        assert_eq!(
            sources.len(),
            code,
            "`larp_shader::sources` holds an entry twice"
        );
    }

    /// Only a module its parent declares with `#[cfg(test)]` is exempt: test-only
    /// submodules are; a module the translator compiles is not, even one that
    /// holds `#[cfg(test)]` blocks of its own (`emit/lower.rs`).
    #[test]
    fn only_modules_declared_for_tests_are_left_out() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        assert!(test_only(&src, "emit/widen_tests.rs"));
        assert!(test_only(&src, "ir/tests.rs"));
        for name in ["emit/lower.rs", "emit/mod.rs", "lib.rs", "emit/bitcode/opt.rs"] {
            assert!(!test_only(&src, name), "{name}");
        }
        let sources = larp_shader::sources();
        for exempt in ["emit/widen_tests.rs", "ir/tests.rs"] {
            let tests = std::fs::read_to_string(src.join(exempt)).unwrap();
            assert!(
                !sources.iter().any(|s| *s == tests),
                "{exempt} must not be in the translator's key"
            );
        }
    }
}

mod sphere_idle_lds {
    const IDLE_LDS_READS: &[u64] = include!("../src/emit/by_hash/idle_lds_reads.rs");

    #[test]
    fn static_sphere_guards_lds_reads_in_inactive_lanes() {
        assert!(IDLE_LDS_READS.contains(&0x06cf47dbd76827cd));
    }
}
