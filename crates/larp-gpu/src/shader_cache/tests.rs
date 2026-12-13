use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "neovi-vsh2-{tag}-{}-{nonce}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn corrupt_xbch_container(unpacked: u64) -> Vec<u8> {
    let write_u32 = |buf: &mut [u8], at: usize, v: u32| {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    };
    const DXIL_PART: usize = 36;
    const PART_DATA: usize = DXIL_PART + 8;
    const XDAT: usize = PART_DATA + 24;
    const NATIVE_BLOB: usize = XDAT + 24;
    let junk_zlib = [0xFFu8; 16];
    let mut c = vec![0u8; NATIVE_BLOB];
    c[..4].copy_from_slice(b"DXBC");
    write_u32(&mut c, 20, 1);
    write_u32(&mut c, 28, 1);
    write_u32(&mut c, 32, DXIL_PART as u32);
    c[DXIL_PART..DXIL_PART + 4].copy_from_slice(b"DXIL");
    write_u32(&mut c, PART_DATA, 0x50066);
    c[PART_DATA + 8..PART_DATA + 12].copy_from_slice(b"DXIL");
    write_u32(&mut c, PART_DATA + 12, 0x106);
    c[XDAT..XDAT + 4].copy_from_slice(b"XDAT");
    write_u32(&mut c, XDAT + 4, 1);
    write_u32(&mut c, XDAT + 8, 0x24);
    write_u32(&mut c, XDAT + 12, 0x0d);
    write_u32(&mut c, XDAT + 16, (NATIVE_BLOB - PART_DATA) as u32);
    write_u32(&mut c, XDAT + 20, (24 + junk_zlib.len()) as u32);
    c.extend_from_slice(b"XBCH");
    c.extend_from_slice(&3_u32.to_le_bytes());
    c.extend_from_slice(&(junk_zlib.len() as u64).to_le_bytes());
    c.extend_from_slice(&unpacked.to_le_bytes());
    c.extend_from_slice(&junk_zlib);
    let size = c.len().next_multiple_of(4);
    c.resize(size, 0);
    write_u32(&mut c, 24, size as u32);
    write_u32(&mut c, DXIL_PART + 4, (size - PART_DATA) as u32);
    write_u32(&mut c, PART_DATA + 4, ((size - PART_DATA) / 4) as u32);
    c
}

fn sample_shader_and_meta() -> (HostShader, NativeMeta) {
    let shader = HostShader {
        stage: HwStage::Ps,
        dxil: vec![1, 2, 3, 4, 5],
        user_data: vec![
            UserData { index: 0, slot: 1, root: RootType::Constants, dword: 2 },
            UserData { index: 3, slot: 2, root: RootType::Other(7), dword: 0 },
        ],
        samplers: vec![[1, 2, 3, 4]],
        static_samplers: vec![StaticSampler::from_words([0x1122_3344, 0x5566_7788, 0, 0])],
        root_cbvs: vec![0, 2],
        root_srvs: vec![1],
        root_uavs: vec![3],
        root_indexed_views: vec![RootIndexedView {
            table_slot: 1,
            constant_slot: 0,
            constant_dword: 4,
            byte_offset: 32,
            shift: 5,
        }],
        half_views: vec![(2, 8)],
        half_accesses: 3,
        lds_meetings: [4, 2],
        constant_reads: vec![(0, 1, 64, 1)],
        slot_views: vec![(1, 0), (2, u32::MAX)],
    };
    let meta = NativeMeta {
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 4,
                lower_bound: 0,
                stride: 16,
                dwords: 8,
                user_data: 2,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Other(9),
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                lower_bound: 3,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 5,
            },
        ],
        stores: true,
        stores_by_address: false,
        stores_images: true,
        threads: Some([8, 8, 1]),
        depth_first: true,
        builder_spilled: true,
        diag: Some((7, [1, 2, 3])),
    };
    (shader, meta)
}

#[test]
fn only_a_stripped_program_gets_a_key_of_its_own() {
    let none = Strips::default();
    assert_eq!(postfx_key([7; 32], none), [7; 32]);
    assert_eq!(postfx_key([0; 32], none), [0; 32]);
    let keys = [
        postfx_key([7; 32], Strips { vignette: true, ..none }),
        postfx_key([7; 32], Strips { gradient: true, ..none }),
        postfx_key([7; 32], Strips { dof: true, ..none }),
        postfx_key([7; 32], Strips { heat_haze: true, ..none }),
        postfx_key([7; 32], Strips { vignette: true, gradient: true, ..none }),
        postfx_key([7; 32], Strips { vignette: true, gradient: true, dof: true, heat_haze: true }),
    ];
    for (n, key) in keys.iter().enumerate() {
        assert_ne!(*key, [7; 32]);
        assert!(keys[n + 1..].iter().all(|other| other != key));
    }
    assert_ne!(postfx_key([8; 32], Strips { vignette: true, ..none }), keys[0]);
}

#[test]
fn each_effect_left_out_is_its_own_strip() {
    let none = Strips::default();
    assert_eq!(strips_of(true, true, true, true), none);
    assert!(!strips_of(true, true, true, true).any());
    assert_eq!(strips_of(false, true, true, true), Strips { dof: true, ..none });
    assert_eq!(strips_of(true, false, true, true), Strips { vignette: true, ..none });
    assert_eq!(strips_of(true, true, false, true), Strips { gradient: true, ..none });
    assert_eq!(strips_of(true, true, true, false), Strips { heat_haze: true, ..none });
    assert_eq!(
        strips_of(false, false, false, false),
        Strips { vignette: true, gradient: true, dof: true, heat_haze: true }
    );
}

#[test]
fn vsh2_encode_decode_round_trips_all_fields() {
    let (shader, meta) = sample_shader_and_meta();
    let code_key = Some((704, 0x38bf_6bf8_a176_2414));
    let code_rules = [0x5Au8; 32];
    let encoded = encode_entry(&shader, &meta, code_key, &code_rules);
    assert_eq!(&encoded[..4], b"VSH2");

    let decoded = decode_entry(&encoded).expect("valid VSH2 must decode");
    assert_eq!(decoded.shader, shader);
    assert_eq!(decoded.meta, meta);
    assert_eq!(decoded.code_key, code_key);
    assert_eq!(decoded.code_rules, code_rules);

    let mut bad_magic = encoded.clone();
    bad_magic[3] = b'1';
    assert!(decode_entry(&bad_magic).is_none());
    assert!(decode_entry(&encoded[..encoded.len() - 1]).is_none());
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(decode_entry(&trailing).is_none());
}

static COUNTS_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn vsh2_warm_hit_skips_decompression_and_isa_decode() {
    let _guard = COUNTS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = ScratchDir::new("warm-hit");
    let cache = Cache::open(&dir.0).unwrap();
    cache.set_durable(true);
    let b = [0x11u8; 32];

    // Corrupt-XBCH container: any inflate or gfx10::decode call on the warm path would fail.
    let corrupt = corrupt_xbch_container(16384);
    let cc = Container::parse(&corrupt).unwrap();
    let ch = emit::container_hash(&cc);
    let ck = Some((2048u32, 0xCAFE_BABEu64));
    let expected_code_rules = emit::code_rules_digest(ck);
    let (sample_shader, sample_meta) = sample_shader_and_meta();
    let vsh2 = encode_entry(&sample_shader, &sample_meta, ck, &expected_code_rules);

    let key = CacheKey::from_parts(
        &KeyConverter { id: "shader.dxil" },
        &[&b, &[1u8], &[0u8], &emit::static_rules_for(&cc, ch), &corrupt],
    );
    let path = cache.path_for(&key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &vsh2).unwrap();

    let before = counts();
    let (warm_shader, warm_meta) = cached_with(
        &cache,
        "shader.dxil",
        &b,
        true,
        false,
        &cc,
        ch,
        Strips::default(),
        &corrupt,
        || panic!("warm VSH2 hit touched XBCH or translate"),
    )
    .unwrap();
    assert_eq!(counts().0, before.0 + 1);
    assert_eq!(warm_shader, sample_shader);
    assert_eq!(warm_meta, sample_meta);

    // Stale code-rule digest invalidates the entry even on the warm path.
    let stale = encode_entry(&sample_shader, &sample_meta, ck, &[0x99u8; 32]);
    std::fs::write(&path, &stale).unwrap();
    let translated = AtomicUsize::new(0);
    let (updated_shader, _) = cached_with(
        &cache,
        "shader.dxil",
        &b,
        true,
        false,
        &cc,
        ch,
        Strips::default(),
        &corrupt,
        || {
            translated.fetch_add(1, Ordering::Relaxed);
            Ok((sample_shader.clone(), sample_meta.clone(), ck, expected_code_rules))
        },
    )
    .unwrap();
    assert_eq!(translated.load(Ordering::Relaxed), 1);
    assert_eq!(updated_shader, sample_shader);
    cache.flush_all();

    // Immediately warm again after background persistence.
    let reopened = Cache::open(&dir.0).unwrap();
    let (reloaded_shader, reloaded_meta) = cached_with(
        &reopened,
        "shader.dxil",
        &b,
        true,
        false,
        &cc,
        ch,
        Strips::default(),
        &corrupt,
        || panic!("reopened cache must hit updated VSH2 entry"),
    )
    .unwrap();
    assert_eq!(reloaded_shader, sample_shader);
    assert_eq!(reloaded_meta, sample_meta);
}
