//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::static_rules_for` + `code_rules_digest`), so a changed
//! translator never serves an old translation, one that did not change keeps
//! its translations through a rebuild, and a rule by hash edited, added or
//! removed translates again only the programs it applies to. The screen effects
//! the screen effect options leave out of a program are part of its key too,
//! and only of the keys of the programs they change ([`postfx_key`]). Entries
//! go through `larp-pipeline`'s content-addressed cache, which persists them
//! atomically on background writer threads; an entry that does not decode or
//! whose code-keyed rules changed is translated again.
//!
//! The entry is our own encoding (`VSH2`) of [`HostShader`] and [`NativeMeta`]:
//! a field added to either must be added to `encode_entry` and `decode_entry`
//! too (entries of older builds are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, CacheKey, Converter};
use larp_shader::emit::{self, CodeKey, HostShader, StaticSampler, Strips, UserData};
use larp_shader::native::StageIo;
use larp_shader::resource::RootIndexedView;
use larp_shader::{Container, FourCC, HwStage, NativeProgram, ResourceType, RootType, UsedResource};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(
            error = %e,
            "shader cache: cannot be opened, every shader is translated afresh"
        ),
    }
}

/// Switches background cache persistence between bounded runtime mode (`false`)
/// and lossless backpressured offline preparation mode (`true`).
pub fn set_durable(durable: bool) {
    if let Some(cache) = CACHE.get() {
        cache.set_durable(durable);
    }
}

/// Best-effort bounded flush of pending async shader cache writes at runtime exit.
pub(crate) fn end() {
    if let Some(cache) = CACHE.get() {
        cache.flush();
    }
}

/// Waits until all pending background shader cache writes are persisted on disk.
/// Used by offline `prepare-shaders`.
pub fn flush_all() {
    if let Some(cache) = CACHE.get() {
        cache.flush_all();
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Probes the host D3D12 device so view-heap limits and host wave width
/// match `larp run` before offline cache warming (`prepare-shaders`).
pub fn prepare_host_for_cache() {
    let _ = crate::host::offline_host();
    crate::descriptor::host::probe_view_limit();
}

/// Offline pipeline compilation must use the same adapter and translation
/// settings as gameplay, including on hybrid laptops. WARP remains an
/// explicit option for offline validation only.
pub fn pipeline_host() -> Result<larp_shader::emit::host::Host, String> {
    if std::env::var_os("LARP_WARP").is_some_and(|v| v == "1") {
        return larp_shader::emit::host::Host::new();
    }
    let host = crate::host::offline_host().ok_or("no compatible D3D12 hardware adapter")?;
    crate::descriptor::host::probe_view_limit();
    // SAFETY: the offline creator synchronously submits the supplied
    // descriptor to its own device, just like the runtime creator.
    Ok(unsafe {
        larp_shader::emit::host::Host::with_creator(
            host.device.clone(),
            crate::pipeline::host::compiler_guard::offline,
        )
    })
}

/// Translates `container` through the disk shader cache using the exact same
/// cache key as `larp run`.
pub fn warm_container(container: &[u8]) -> Result<HostShader, String> {
    host_shader(container, None).map(|(shader, _)| shader)
}

/// [`warm_container`] reusing an already-computed full BLAKE3 hash of `container`.
pub fn warm_container_hashed(container: &[u8], full_hash: &[u8; 32]) -> Result<HostShader, String> {
    host_shader(container, Some(full_hash)).map(|(shader, _)| shader)
}

/// Shaders found in the disk cache and newly translated during this process.
pub fn stats() -> (u64, u64) {
    counts()
}

/// Feeds a Rust source file into `hash` with comments (`//...`, `/*...*/`) and
/// inconsequential whitespace stripped so comment-only edits never invalidate
/// the translated shader cache.
pub(crate) fn hash_source_normalized(hash: &mut blake3::Hasher, source: &str) {
    let bytes = source.as_bytes();
    let mut norm = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut in_str = false;
    let mut in_char = false;
    let mut block_depth = 0usize;
    let mut last_ws = true;
    while i < bytes.len() {
        let b = bytes[i];
        if block_depth > 0 {
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
                if block_depth == 0 && !last_ws {
                    norm.push(b' ');
                    last_ws = true;
                }
            } else {
                i += 1;
            }
            continue;
        }
        if in_str {
            norm.push(b);
            if b == b'\\' && i + 1 < bytes.len() {
                norm.push(bytes[i + 1]);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            last_ws = false;
            i += 1;
            continue;
        }
        if in_char {
            norm.push(b);
            if b == b'\\' && i + 1 < bytes.len() {
                norm.push(bytes[i + 1]);
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_char = false;
            }
            last_ws = false;
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        if b.is_ascii_whitespace() {
            if !last_ws {
                norm.push(b' ');
                last_ws = true;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
        } else if b == b'\'' && i + 2 < bytes.len() && (bytes[i + 1] == b'\\' || bytes[i + 2] == b'\'') {
            in_char = true;
        }
        norm.push(b);
        last_ws = false;
        i += 1;
    }
    while norm.last() == Some(&b' ') {
        norm.pop();
    }
    hash.update(&(norm.len() as u64).to_le_bytes());
    hash.update(&norm);
}

// Shared by the translation cache and the warm pipeline manifest.
// Include the *effective* kill policy, which varies by Radeon generation
// even when the environment is identical (vodka-rdna 48f5910).
pub(crate) fn hash_amd_settings(hash: &mut blake3::Hasher) {
    if larp_shader::emit::host_is_amd() {
        hash.update(b"amd");
        if let Some(value) = larp_shader::emit::kills_go_on_key() {
            hash.update(b"LARP_KILLS_GO_ON=");
            hash.update(value.as_bytes());
            hash.update(&[0]);
        }
    }
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached_with`]), of this file (the entries' encoding),
/// and of the translation settings it runs with.
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        for source in larp_shader::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
            hash_source_normalized(&mut hash, source);
        }
        hash.update(&limit.to_le_bytes());
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        hash_amd_settings(&mut hash);
        hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    })
}

/// Compact native-program metadata stored in `VSH2` alongside [`HostShader`] so
/// warm shader-cache hits perform zero decompression and zero GFX10 ISA decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeMeta {
    pub(crate) used: Vec<UsedResource>,
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) stores_images: bool,
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) depth_first: bool,
    pub(crate) builder_spilled: bool,
    pub(crate) diag: Option<(u32, [u32; 3])>,
}

struct CachedEntry {
    shader: HostShader,
    meta: NativeMeta,
    code_key: Option<CodeKey>,
    code_rules: [u8; 32],
}

type ColdTranslated = (HostShader, NativeMeta, Option<CodeKey>, [u8; 32]);

/// Single-pass inspection of a console program's GFX10 ISA for buffer, raw-address,
/// and image stores/atomics.
pub(crate) fn inspect_stores(program: &NativeProgram) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true, true);
    };
    let (mut stores, mut by_addr, mut images) = (false, false, false);
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    stores = true;
                }
            }
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    stores = true;
                    by_addr = true;
                }
            }
            Encoding::Sop1 => {
                if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    stores = true;
                    by_addr = true;
                }
            }
            Encoding::Mimg => {
                if name.is_none_or(|n| n.contains("store") || n.contains("atomic")) {
                    images = true;
                }
            }
            _ => {}
        }
        if stores && by_addr && images {
            break;
        }
    }
    (stores, by_addr, images)
}

pub(crate) fn depth_first_of(programs: &[NativeProgram]) -> bool {
    programs.iter().any(|p| {
        matches!(
            (p.stage, &p.io),
            (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
                if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0
        )
    })
}

pub(crate) fn native_meta(programs: &[NativeProgram], diag: Option<(u32, [u32; 3])>) -> NativeMeta {
    let (mut stores, mut stores_by_address, mut stores_images) = if programs.is_empty() {
        (true, true, true)
    } else {
        (false, false, false)
    };
    for p in programs {
        if stores && stores_by_address && stores_images {
            break;
        }
        let (s, sa, si) = inspect_stores(p);
        stores |= s;
        stores_by_address |= sa;
        stores_images |= si;
    }
    let threads = programs.iter().find_map(|p| match p.io {
        StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let depth_first = depth_first_of(programs);
    let builder_spilled = programs.iter().any(larp_shader::spill::is_spilled);
    let used = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
        .map(|p| p.used.clone())
        .unwrap_or_default();
    NativeMeta {
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        depth_first,
        builder_spilled,
        diag,
    }
}

/// The translation and native metadata of a console shader container, from the
/// cache when there is one.
pub(crate) fn host_shader(
    container: &[u8],
    full_hash: Option<&[u8; 32]>,
) -> Result<(HostShader, NativeMeta), String> {
    translation(container, full_hash, "shader.dxil", false)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(
    container: &[u8],
    full_hash: Option<&[u8; 32]>,
) -> Result<(HostShader, NativeMeta), String> {
    translation(container, full_hash, "shader-quad-mask.dxil", true)
}

fn translate_cold(
    c: &Container<'_>,
    hash64: u64,
    quad_masked: bool,
    with_diag: bool,
) -> Result<ColdTranslated, String> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or_else(|| larp_shader::ShaderError::Malformed("no DXIL part").to_string())?;
    let programs = larp_shader::native_programs(dxil.data).map_err(|e| e.to_string())?;
    let native = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or_else(|| {
            larp_shader::ShaderError::Unsupported {
                offset: 0,
                what: "a container without a vertex, pixel, compute or mesh program",
            }
            .to_string()
        })?;
    let code_key = u32::try_from(native.code.len())
        .ok()
        .map(|len| (len, emit::code_key(&native.code)));
    let code_rules = emit::code_rules_digest(code_key);
    let (shader, diag) =
        emit::translate_native(c, hash64, native, quad_masked, with_diag).map_err(|e| e.to_string())?;
    let meta = native_meta(&programs, diag);
    Ok((shader, meta, code_key, code_rules))
}

fn translation(
    container: &[u8],
    full_hash: Option<&[u8; 32]>,
    id: &'static str,
    quad_masked: bool,
) -> Result<(HostShader, NativeMeta), String> {
    let strips = postfx_strips(container);
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let hash64 = match full_hash {
        Some(h) if c.raw.len() == container.len() => {
            u64::from_be_bytes(h[..8].try_into().expect("8 bytes"))
        }
        _ => emit::container_hash(&c),
    };
    let with_diag = cfg!(feature = "diagnostics") && !quad_masked;
    let run_cold = || {
        if strips.any() {
            emit::with_postfx_strips(strips, || translate_cold(&c, hash64, quad_masked, with_diag))
        } else {
            translate_cold(&c, hash64, quad_masked, with_diag)
        }
    };
    let out = match CACHE.get() {
        Some(cache) => cached_with(
            cache,
            id,
            build(),
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics_hash(hash64),
            &c,
            hash64,
            strips,
            container,
            run_cold,
        ),
        None => {
            let (shader, meta, _, _) = run_cold()?;
            Ok((shader, meta))
        }
    };
    if strips.any() {
        stripped(container, full_hash, id, strips, &out);
    }
    out
}

/// Whether each screen effect is kept, as the settings asked ([`ask_depth_of_field`],
/// [`ask_vignette`], [`ask_dark_edges`], [`ask_heat_haze`]); kept unless asked otherwise.
static KEEP_DEPTH_OF_FIELD: AtomicBool = AtomicBool::new(true);
static KEEP_VIGNETTE: AtomicBool = AtomicBool::new(true);
static KEEP_DARK_EDGES: AtomicBool = AtomicBool::new(true);
static KEEP_HEAT_HAZE: AtomicBool = AtomicBool::new(true);

/// The screen effects left out, as they were asked at the first translation ([`postfx_asked`]).
static ASKED: OnceLock<Strips> = OnceLock::new();

/// Keeps the title's depth of field (`kept`) or leaves it out of the programs that work out a
/// circle of confusion (the `F10` `depth_of_field` row, `LARP_DEPTH_OF_FIELD`).
pub fn ask_depth_of_field(kept: bool) {
    ask(&KEEP_DEPTH_OF_FIELD, kept, "depth_of_field", |s| s.dof);
}

/// Keeps the vignette of the title's final composite (`kept`) or leaves it out (the `F10`
/// `vignette` row, `LARP_VIGNETTE`); as [`ask_depth_of_field`].
pub fn ask_vignette(kept: bool) {
    ask(&KEEP_VIGNETTE, kept, "vignette", |s| s.vignette);
}

/// Keeps the screen gradient behind the dark screen edges (`kept`) or leaves it out of the
/// composite and of the local-exposure grid together (the `F10` `dark_edges` row,
/// `LARP_DARK_EDGES`); as [`ask_depth_of_field`].
pub fn ask_dark_edges(kept: bool) {
    ask(&KEEP_DARK_EDGES, kept, "dark_edges", |s| s.gradient);
}

/// Keeps the heat-haze shimmer distortion (`kept`) or takes the built-in zero-heat-haze skip
/// path in `PS_EarlyComposite_HeatHaze_*` and `CS_*ApplyDiffusionInScattering_HeatHaze` (the
/// `F10` `heat_haze` row, `LARP_HEAT_HAZE`); as [`ask_depth_of_field`].
pub fn ask_heat_haze(kept: bool) {
    ask(&KEEP_HEAT_HAZE, kept, "heat_haze", |s| s.heat_haze);
}

fn ask(keep: &AtomicBool, kept: bool, row: &str, left_out: fn(Strips) -> bool) {
    keep.store(kept, Ordering::Relaxed);
    if let Some(&asked) = ASKED.get()
        && left_out(asked) == kept
    {
        tracing::warn!(
            row,
            kept,
            "screen effects: asked after the first translation, it takes effect at the next start"
        );
    }
}

/// The strips for the screen effects kept or not.
fn strips_of(depth_of_field: bool, vignette: bool, dark_edges: bool, heat_haze: bool) -> Strips {
    Strips {
        vignette: !vignette,
        gradient: !dark_edges,
        dof: !depth_of_field,
        heat_haze: !heat_haze,
    }
}

/// The screen effects left out, read once at the first translation (the settings ask before
/// the title runs, [`ask_depth_of_field`]) and said then when any is.
pub(crate) fn postfx_asked() -> Strips {
    *ASKED.get_or_init(|| {
        let asked = strips_of(
            KEEP_DEPTH_OF_FIELD.load(Ordering::Relaxed),
            KEEP_VIGNETTE.load(Ordering::Relaxed),
            KEEP_DARK_EDGES.load(Ordering::Relaxed),
            KEEP_HEAT_HAZE.load(Ordering::Relaxed),
        );
        if asked.any() {
            tracing::info!(
                depth_of_field = !asked.dof,
                vignette = !asked.vignette,
                dark_edges = !asked.gradient,
                heat_haze = !asked.heat_haze,
                "screen effects left out (F10 depth_of_field / vignette / dark_edges / heat_haze, \
                 LARP_DEPTH_OF_FIELD / LARP_VIGNETTE / LARP_DARK_EDGES / LARP_HEAT_HAZE = 0): \
                 the programs they change are translated without them"
            );
        }
        asked
    })
}

/// Which of the screen effects asked to be left out ([`postfx_asked`]) change the program of
/// `container` (`larp_shader::emit::postfx_strips_for`); none when none is asked, without
/// inspecting the container.
pub(crate) fn postfx_strips(container: &[u8]) -> Strips {
    let asked = postfx_asked();
    if !asked.any() {
        return Strips::default();
    }
    larp_shader::emit::postfx_strips_for(container, asked)
}

/// The key part of a program's static rules by hash, with the screen effects left out of it:
/// `rules` unchanged when none is, else a digest of its own for each strip set.
fn postfx_key(rules: [u8; 32], strips: Strips) -> [u8; 32] {
    if !strips.any() {
        return rules;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&rules);
    hasher.update(b"postfx strips");
    hasher.update(&[
        u8::from(strips.vignette),
        u8::from(strips.gradient),
        u8::from(strips.dof),
        u8::from(strips.heat_haze),
    ]);
    *hasher.finalize().as_bytes()
}

fn stripped(
    container: &[u8],
    full_hash: Option<&[u8; 32]>,
    id: &'static str,
    strips: Strips,
    out: &Result<(HostShader, NativeMeta), String>,
) {
    let hex = match full_hash {
        Some(h) => blake3::Hash::from_bytes(*h).to_hex(),
        None => blake3::hash(container).to_hex(),
    };
    let hash = &hex[..16];
    match out {
        Err(e) => tracing::warn!(
            hash,
            entry = id,
            ?strips,
            error = %e,
            "screen effects left out: the program does not translate without them"
        ),
        Ok(_) => tracing::debug!(hash, entry = id, ?strips, "screen effects left out of this program"),
    }
}

struct KeyConverter {
    id: &'static str,
}

impl Converter for KeyConverter {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        // Version 2 was VSH1 (HostShader only; required XBCH inflate + ISA decode on hits).
        // Version 3 is VSH2 (HostShader + compact NativeMeta + code-rule verification).
        3
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        unreachable!("shader cache streams inputs via get_or_insert_with")
    }
}

#[allow(clippy::too_many_arguments)]
fn cached_with(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    c: &Container<'_>,
    hash64: u64,
    strips: Strips,
    container: &[u8],
    translate_fn: impl FnOnce() -> Result<ColdTranslated, String>,
) -> Result<(HostShader, NativeMeta), String> {
    let static_rules = postfx_key(emit::static_rules_for(c, hash64), strips);
    let wave_byte = [u8::from(wave32)];
    let diag_byte = [u8::from(diagnostics)];
    let key = CacheKey::from_parts(
        &KeyConverter { id },
        &[build, &wave_byte, &diag_byte, &static_rules, container],
    );
    let path = cache.path_for(&key);
    let ((shader, meta), hit) = cache
        .get_or_insert_with(
            &key,
            |bytes| {
                let entry = decode_entry(bytes)?;
                let expected = emit::code_rules_digest(entry.code_key);
                (entry.code_rules == expected).then_some((entry.shader, entry.meta))
            },
            || {
                let (shader, meta, code_key, code_rules) =
                    translate_fn().map_err(anyhow::Error::msg)?;
                let bytes = {
                    let _zone = larp_tracy::zone!("shader cache: encode");
                    encode_entry(&shader, &meta, code_key, &code_rules)
                };
                Ok(((shader, meta), bytes))
            },
        )
        .map_err(|e| format!("{e:#}"))?;
    let (counter, what) = if hit {
        (&HITS, "from the cache")
    } else {
        (&MISSES, "translated and cached")
    };
    counter.fetch_add(1, Ordering::Relaxed);
    tracing::trace!(path = %path.display(), "shader cache: {what}");
    Ok((shader, meta))
}

const MAGIC: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

fn resource_code(k: ResourceType) -> u32 {
    match k {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(x) => 4 + u32::from(x),
    }
}

fn resource_type(code: u32) -> Option<ResourceType> {
    match code {
        0 => Some(ResourceType::Srv),
        1 => Some(ResourceType::Sampler),
        2 => Some(ResourceType::Cbv),
        3 => Some(ResourceType::Uav),
        x => u8::try_from(x - 4).ok().map(ResourceType::Other),
    }
}

/// Little-endian words and length-prefixed lists (`VSH2`: [`HostShader`] + [`NativeMeta`] + code-rule verification).
fn encode_entry(
    s: &HostShader,
    meta: &NativeMeta,
    code_key: Option<CodeKey>,
    code_rules: &[u8; 32],
) -> Vec<u8> {
    let estimated = 128
        + s.dxil.len()
        + s.user_data.len() * 16
        + s.samplers.len() * 16
        + s.static_samplers.len() * 40
        + meta.used.len() * 24;
    let mut out = Vec::with_capacity(estimated);
    out.extend_from_slice(MAGIC);
    let word = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend_from_slice(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend_from_slice(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }

    let flags = u32::from(meta.stores)
        | (u32::from(meta.stores_by_address) << 1)
        | (u32::from(meta.stores_images) << 2)
        | (u32::from(meta.depth_first) << 3)
        | (u32::from(meta.threads.is_some()) << 4)
        | (u32::from(meta.diag.is_some()) << 5)
        | (u32::from(code_key.is_some()) << 6)
        | (u32::from(meta.builder_spilled) << 7);
    word(&mut out, flags);
    if let Some(threads) = meta.threads {
        for n in threads {
            word(&mut out, n);
        }
    }
    if let Some((kills, lane_reads)) = meta.diag {
        word(&mut out, kills);
        for n in lane_reads {
            word(&mut out, n);
        }
    }
    if let Some((len, fnv)) = code_key {
        word(&mut out, len);
        out.extend_from_slice(&fnv.to_le_bytes());
    }
    out.extend_from_slice(code_rules);
    word(&mut out, meta.used.len() as u32);
    for u in &meta.used {
        word(&mut out, resource_code(u.kind));
        word(&mut out, root_code(u.root));
        word(&mut out, u.table_offset_dwords);
        word(&mut out, u.lower_bound);
        word(&mut out, u.stride);
        let packed =
            u32::from(u.dwords) | (u32::from(u.user_data) << 8) | (u32::from(u.slot) << 16);
        word(&mut out, packed);
    }
    out
}

fn decode_entry(bytes: &[u8]) -> Option<CachedEntry> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn qword(&mut self) -> Option<u64> {
            Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }

    let flags = r.word()?;
    if flags & !0xFF != 0 {
        return None;
    }
    let threads = if flags & (1 << 4) != 0 {
        Some([r.word()?, r.word()?, r.word()?])
    } else {
        None
    };
    let diag = if flags & (1 << 5) != 0 {
        Some((r.word()?, [r.word()?, r.word()?, r.word()?]))
    } else {
        None
    };
    let code_key = if flags & (1 << 6) != 0 {
        Some((r.word()?, r.qword()?))
    } else {
        None
    };
    let code_rules: [u8; 32] = r.take(32)?.try_into().ok()?;
    let n = r.word()? as usize;
    let mut used = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let kind = resource_type(r.word()?)?;
        let root = root_type(r.word()?);
        let table_offset_dwords = r.word()?;
        let lower_bound = r.word()?;
        let stride = r.word()?;
        let packed = r.word()?;
        if packed >> 24 != 0 {
            return None;
        }
        used.push(UsedResource {
            kind,
            root,
            table_offset_dwords,
            lower_bound,
            stride,
            dwords: packed as u8,
            user_data: (packed >> 8) as u8,
            slot: (packed >> 16) as u8,
        });
    }

    r.0.is_empty().then_some(CachedEntry {
        shader: HostShader {
            stage,
            dxil,
            user_data,
            samplers,
            static_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            root_indexed_views,
            half_views,
            half_accesses,
            lds_meetings,
            constant_reads,
            slot_views,
        },
        meta: NativeMeta {
            used,
            stores: flags & 1 != 0,
            stores_by_address: flags & (1 << 1) != 0,
            stores_images: flags & (1 << 2) != 0,
            threads,
            depth_first: flags & (1 << 3) != 0,
            builder_spilled: flags & (1 << 7) != 0,
            diag,
        },
        code_key,
        code_rules,
    })
}

#[cfg(test)]
mod tests;
