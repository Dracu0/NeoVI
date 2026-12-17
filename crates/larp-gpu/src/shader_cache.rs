//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. The screen effects the screen effect
//! options leave out of a program are part of its key too, and only of the
//! keys of the programs they change ([`postfx_key`]). Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically. An unreadable entry is translated again, and a failed
//! write leaves the translation usable by its caller.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::{Path, PathBuf};
use std::sync::{Once, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, CacheKey};
use larp_shader::emit::{HostShader, StaticSampler, Strips, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: ShaderCache = ShaderCache::new();

struct ShaderCache {
    disk: OnceLock<Cache>,
    hits: AtomicU64,
    misses: AtomicU64,
    store_failures: AtomicU64,
    persist_epoch: AtomicU64,
    warn_open: Once,
    warn_write: Once,
}

impl ShaderCache {
    const fn new() -> Self {
        Self {
            disk: OnceLock::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            store_failures: AtomicU64::new(0),
            persist_epoch: AtomicU64::new(0),
            warn_open: Once::new(),
            warn_write: Once::new(),
        }
    }

    fn open(&self, dir: PathBuf) {
        match Cache::open(dir) {
            Ok(cache) => {
                let _ = self.disk.set(cache);
            }
            Err(e) => self.warn_open.call_once(|| {
                self.store_failures.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    error = %e,
                    "shader cache: cannot be opened, every shader is translated afresh"
                );
            }),
        }
    }
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    CACHE.open(dir);
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (
        CACHE.hits.load(Ordering::Relaxed),
        CACHE.misses.load(Ordering::Relaxed),
    )
}

/// Failed shader publications since startup, plus one if a requested cache
/// could not be opened. Running without requesting a cache is not a failure.
pub fn store_failures() -> u64 {
    CACHE.store_failures.load(Ordering::Relaxed)
}

/// Monotonic counter bumped whenever a shader cache entry is successfully
/// written to disk so `pipeline::shed_dxil` retries previously pinned entries.
pub(crate) fn persist_epoch() -> u64 {
    CACHE.persist_epoch.load(Ordering::Acquire)
}

/// Resolve the same adapter, wave width and heap limits as Play before
/// computing any persistent shader keys, including for Fast preparation.
fn cache_hardware() -> Result<&'static crate::host::Host, &'static str> {
    let host = crate::host::offline_host()?;
    crate::descriptor::host::probe_view_limit();
    Ok(host)
}

/// Fast skips pipeline checks but still needs the hardware translation settings.
pub fn prepare_host_for_cache() -> Result<(), &'static str> {
    cache_hardware().map(|_| ())
}

// Offline preparation owns the process. Only a successful software device
// selection isolates later cache lookups. The environment alone is not
// sufficient since Fast and Play always use hardware.
static OFFLINE_WARP: OnceLock<()> = OnceLock::new();

pub(crate) fn offline_warp() -> bool {
    OFFLINE_WARP.get().is_some()
}

/// Offline pipeline compilation must use the same adapter and translation
/// settings as gameplay, including on hybrid laptops. WARP remains an
/// explicit option for offline validation only.
pub fn pipeline_host() -> Result<larp_shader::emit::host::Host, String> {
    if std::env::var_os("LARP_WARP").is_some_and(|v| v == "1") {
        let device = larp_shader::emit::host::Host::new()?;
        let _ = OFFLINE_WARP.set(());
        return Ok(device);
    }
    let host = cache_hardware()?;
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
    warm_container_with_hash(container, blake3::hash(container))
}

/// Like [`warm_container`], reusing a precomputed BLAKE3 `hash` of `container`.
pub fn warm_container_with_hash(
    container: &[u8],
    hash: blake3::Hash,
) -> Result<HostShader, String> {
    let hex = hash.to_hex();
    if replacement_abi(container, &hex[..16], None) {
        host_shader_unpromoted(container)
    } else {
        host_shader(container)
    }
}

/// Replacement code expects the original unpromoted bindings. A stripped
/// program keeps the translated code and its ordinary ABI in both paths.
pub(crate) fn replacement_abi(container: &[u8], hash: &str, stage: Option<&str>) -> bool {
    use_replacement_abi(
        stage,
        |stage| crate::shader_replace::has(hash, stage),
        || {
            let c = larp_shader::Container::parse(container).ok()?;
            let programs = larp_shader::native_programs(c.part(larp_shader::FourCC::DXIL)?.data).ok()?;
            programs.iter().find_map(|p| crate::shader_replace::stage_name(p.stage))
        },
        || postfx_strips(container).any(),
    )
}

fn use_replacement_abi(
    stage: Option<&str>,
    has: impl Fn(&str) -> bool,
    discover: impl FnOnce() -> Option<&'static str>,
    stripped: impl FnOnce() -> bool,
) -> bool {
    // Offline discovery has no stage. Decode native programs only for
    // candidate hashes, then verify the actual stage just as gameplay does.
    let stage = stage.or_else(|| {
        if ["vertex", "pixel", "compute", "mesh"].into_iter().any(&has) {
            discover()
        } else {
            None
        }
    });
    stage.is_some_and(has) && !stripped()
}

/// Shaders found in the disk cache and newly translated during this process.
pub fn stats() -> (u64, u64) {
    counts()
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`translation_key`]), of this file (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
/// Feeds a Rust source file into `hash` with comments (`//...`, `/*...*/`) and
/// inconsequential whitespace stripped so comment-only edits never invalidate
/// the translated shader cache.
fn hash_source_normalized(hash: &mut blake3::Hasher, source: &str) {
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

/// Switches filtered out of the global translation hash because they are
/// either per-program (`LARP_NO_LIVE_QUADS`, keyed by `no_live_quads_takes` in
/// [`translation_key`]) or keyed by their effective host-resolved boolean in
/// [`hash_host_switches`] (`LARP_PS_KEEP_WATERFALL`, `LARP_COMMITTED_GUARD`).
/// Adapted from GimzzyLarp 7090f79610, GPL-3.0-or-later.
pub(crate) fn global_switches() -> impl Iterator<Item = &'static str> {
    larp_shader::SWITCHES.iter().copied().filter(|&name| {
        !matches!(
            name,
            "LARP_NO_LIVE_QUADS" | "LARP_PS_KEEP_WATERFALL" | "LARP_COMMITTED_GUARD"
        )
    })
}

/// Effective host-default switches shared by [`build`] and
/// `pipeline::manifest::translation_settings_for`.
pub(crate) fn hash_host_switches(hash: &mut blake3::Hasher) {
    hash.update(b"ps_keep_waterfall=");
    hash.update(&[u8::from(larp_shader::emit::ps_keep_waterfall_enabled()), 0]);
    hash.update(b"committed_guard=");
    hash.update(&[u8::from(larp_shader::emit::committed_guard()), 0]);
    hash.update(b"native_f16=");
    hash.update(&[u8::from(larp_shader::emit::host_uses_native_f16()), 0]);
}

// Shared by the translation cache and the warm pipeline manifest.
// Include the *effective* kill policy, which varies by Radeon generation
// even when the environment is identical (vodka-rdna 48f5910).
pub(crate) fn hash_amd_settings(hash: &mut blake3::Hasher) {
    if larp_shader::emit::host_is_amd() {
        hash.update(b"amd");
        // RDNA 2 needs per-lane descriptor indices in one additional program,
        // even if a kill-policy override makes both generations look identical.
        hash.update(&[larp_shader::emit::host_is_rdna2() as u8]);
        // The effective LARP_PLAIN_INTS: its default differs under Wine (#2402).
        hash.update(&[larp_shader::emit::plain_ints_enabled() as u8]);
        hash.update(b"amd_split_joins=");
        hash.update(&[1, 0]);
        if let Some(value) = larp_shader::emit::kills_go_on_key() {
            hash.update(b"LARP_KILLS_GO_ON=");
            hash.update(value.as_bytes());
            hash.update(&[0]);
        }
    }
}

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
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then) plus its reported max wave size for wave-bound folds:
        // known once the host is made, as it is now.
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        hash_amd_settings(&mut hash);
        // And whether the host is NVIDIA's, whose graphics stages read user
        // data at rows the driver cannot know (`larp_shader::emit::USER_ZERO`).
        hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
        // So are the global switches a translation reads (excluding per-program
        // `LARP_NO_LIVE_QUADS` and host-resolved switches keyed below).
        hash_host_switches(&mut hash);
        for name in global_switches() {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    })
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, Variant::Base, translate)
}

/// Stock-interface translation (`LARP_PROMOTE_CBVS`, `LARP_PROMOTE_SRVS`, and
/// `LARP_PACKED_SHIFTS` disabled) cached separately for hand-written HLSL
/// replacements and 64-DWORD root-signature fallback pipelines.
pub(crate) fn host_shader_unpromoted(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        larp_shader::emit::with_promote_cbvs_disabled(|| larp_shader::emit::translate(c))
            .map_err(|e| e.to_string())
    };
    translation(container, Variant::BaseUnpromoted, translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, Variant::Quad, translate)
}

/// Retain the per-pixel coverage test even when promotions were the
/// reason the masked graphics pipeline exceeded the device root limit.
/// Never share cache entries with the normal or promoted mask variants.
pub(crate) fn host_shader_quad_unpromoted(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        larp_shader::emit::with_promote_cbvs_disabled(|| larp_shader::emit::translate_quad_masked(c))
            .map_err(|e| e.to_string())
    };
    translation(container, Variant::QuadUnpromoted, translate)
}

#[derive(Clone, Copy)]
enum Variant {
    Base,
    Quad,
    BaseUnpromoted,
    QuadUnpromoted,
}

fn variant_id(variant: Variant) -> &'static str {
    match variant {
        Variant::Base => "shader.dxil",
        Variant::Quad => "shader-quad-mask.dxil",
        Variant::BaseUnpromoted => "shader-replace-base.dxil",
        Variant::QuadUnpromoted => "shader-quad-mask-lean.dxil",
    }
}

fn program_hash_of(container: &[u8]) -> u64 {
    let h = blake3::hash(container);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("BLAKE3 >= 8 bytes"))
}

fn per_program_rules_key(rules: [u8; 32], strips: Strips, no_live_quads: bool) -> [u8; 32] {
    let base = postfx_key(rules, strips);
    if !no_live_quads {
        return base;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&base);
    hasher.update(b"no_live_quads=1");
    *hasher.finalize().as_bytes()
}

fn translation_key(container: &[u8], variant: Variant, strips: Strips) -> CacheKey {
    let no_live_quads = larp_shader::emit::no_live_quads_takes(program_hash_of(container));
    cache_key(
        variant_id(variant),
        build(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &per_program_rules_key(larp_shader::emit::rules_for(container), strips, no_live_quads),
        container,
    )
}

/// Probe persistence before shedding DXIL. A miss must never translate,
/// repair an entry or contribute to gameplay hit/miss counts.
#[allow(dead_code)]
pub(crate) fn cached_dxil(container: &[u8], quad: bool) -> Option<Vec<u8>> {
    cached_dxil_variant(container, quad, false)
}

/// Variant-aware persistence probe (promoted vs unpromoted fallback).
#[allow(dead_code)]
pub(crate) fn cached_dxil_variant(container: &[u8], quad: bool, unpromoted: bool) -> Option<Vec<u8>> {
    let variant = match (quad, unpromoted) {
        (false, false) => Variant::Base,
        (true, false) => Variant::Quad,
        (false, true) => Variant::BaseUnpromoted,
        (true, true) => Variant::QuadUnpromoted,
    };
    CACHE.cached_dxil(|| translation_key(container, variant, postfx_strips(container)))
}

/// Whether a disk shader cache directory is open for reads and verification.
pub(crate) fn disk_open() -> bool {
    CACHE.disk.get().is_some()
}

/// Header-and-stream persistence check used before shedding DXIL: verifies the
/// VSH5 header, exact DXIL bytes, metadata layout, and BLAKE3 entry digest
/// without decoding a `HostShader` or duplicating the DXIL buffer.
pub(crate) fn has_cached_dxil(
    container: &[u8],
    quad: bool,
    unpromoted: bool,
    expected_dxil: &[u8],
) -> bool {
    let variant = match (quad, unpromoted) {
        (false, false) => Variant::Base,
        (true, false) => Variant::Quad,
        (false, true) => Variant::BaseUnpromoted,
        (true, true) => Variant::QuadUnpromoted,
    };
    CACHE.has_cached_dxil(
        || translation_key(container, variant, postfx_strips(container)),
        expected_dxil,
    )
}

fn translation(
    container: &[u8],
    variant: Variant,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    // Use the same strips for the key and for translation on a miss,
    // including an unreadable entry, or when no cache is available.
    let strips = postfx_strips(container);
    let translate = |c: &[u8]| larp_shader::emit::with_postfx_strips(strips, || translate(c));
    let out = CACHE.cached(
        container,
        || translation_key(container, variant, strips),
        translate,
    );
    if strips.any() {
        stripped(container, variant_id(variant), strips, &out);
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
/// circle of confusion (the `F10` `depth_of_field` row, `LARP_DEPTH_OF_FIELD`). Given by
/// `larp_hle::settings` when it loads, before the title runs: read once, at the first
/// translation, so a later ask changes nothing until the next start.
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
/// the title runs, [`ask_depth_of_field`]) and said then when any is. Ported from Darner's
/// `darner-gpu` `shader_cache` (GPL-3.0-or-later, release v2026.12.04.01). The translator reads
/// none of them, so they are not in `larp_shader::SWITCHES`: only the programs they change get
/// keys of their own ([`postfx_key`]).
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
/// `container` (`larp_shader::emit::postfx_strips_for`: only a program of exactly the shape
/// looked for); none when none is asked, without a look at the container.
pub(crate) fn postfx_strips(container: &[u8]) -> Strips {
    let asked = postfx_asked();
    if !asked.any() {
        return Strips::default();
    }
    larp_shader::emit::postfx_strips_for(container, asked)
}

/// Whether depth of field is disabled by settings (`depth_of_field = off` / `LARP_DEPTH_OF_FIELD=0`).
pub(crate) fn depth_of_field_stripped() -> bool {
    postfx_asked().dof
}

/// The key part of a program's rules by hash (`larp_shader::emit::rules_for`), with the screen
/// effects left out of it: `rules` unchanged when none is, so every other program keeps its
/// entry, whatever the options; else a digest of its own for each set of them, so a
/// translation is never served to a run that leaves out other effects.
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

/// Says that a program was given out with screen effects left out: a warning when it does not
/// translate without them.
fn stripped(container: &[u8], id: &'static str, strips: Strips, out: &Result<HostShader, String>) {
    let hash = blake3::hash(container).to_hex();
    let hash = &hash[..16];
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

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cache_key(
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
) -> CacheKey {
    let _zone = larp_tracy::zone!("cache: look up");
    // Hash parts directly without concatenating `container` (Darner 698373f469).
    // Version 2 distinguishes translations made for 32-lane hosts.
    let flags = [u8::from(wave32), u8::from(diagnostics)];
    CacheKey::from_parts(id, 2, &[build, &flags, rules, container])
}

trait Vsh5Cursor {
    fn remaining_u64(&self) -> u64;
    fn word(&mut self) -> Option<u32>;
    fn skip_bytes(&mut self, n: u64) -> Option<()>;
    fn take_list(&mut self) -> Option<Vec<u8>>;
}

struct Vsh5Meta {
    user_data: Vec<UserData>,
    samplers: Vec<[u32; 4]>,
    static_samplers: Vec<StaticSampler>,
    root_cbvs: Vec<u8>,
    root_srvs: Vec<u8>,
    root_uavs: Vec<u8>,
    root_indexed_views: Vec<RootIndexedView>,
    half_views: Vec<(u8, u32)>,
    half_accesses: u32,
    lds_meetings: [u32; 2],
    constant_reads: Vec<(u8, u32, u32, u32)>,
    slot_views: Vec<(u8, u32)>,
    promoted_cbvs: Vec<(u8, u8, u32)>,
    promoted_srvs: Vec<(u8, u8, u32, u32)>,
    promoted_table_srvs: Vec<(u8, u8, u32, u8)>,
    promoted_bundle: u8,
    promoted_samplers: Vec<(u8, u8, u32, u8)>,
    promoted_table_uavs: Vec<(u8, u8, u32, u8)>,
    packed_shifts: bool,
    raw_uav_shift_base: u8,
}

fn read_vsh5_list<const KEEP: bool, C: Vsh5Cursor>(c: &mut C) -> Option<Vec<u8>> {
    if KEEP {
        c.take_list()
    } else {
        let len = u64::from(c.word()?);
        c.skip_bytes(len)?;
        Some(Vec::new())
    }
}

/// Single shared `VSH5` metadata parser/validator used by both `decode()`
/// (`KEEP = true`) and `verify_shader_dxil()` (`KEEP = false`) so schema
/// drift can never silently disable DXIL shedding.
fn parse_vsh5_meta<const KEEP: bool, C: Vsh5Cursor>(c: &mut C) -> Option<Option<Vsh5Meta>> {
    let check_len = |n: u64, stride: u64, rem: u64| -> Option<usize> {
        if n.checked_mul(stride)? > rem {
            return None;
        }
        usize::try_from(n).ok()
    };

    let n = check_len(u64::from(c.word()?), 16, c.remaining_u64())?;
    let mut user_data = if KEEP { Vec::with_capacity(n.min(256)) } else { Vec::new() };
    for _ in 0..n {
        let index = c.word()?;
        let slot = u8::try_from(c.word()?).ok()?;
        let root = c.word()?;
        let dword = c.word()?;
        if KEEP {
            user_data.push(UserData { index, slot, root: root_type(root), dword });
        }
    }

    let n = check_len(u64::from(c.word()?), 16, c.remaining_u64())?;
    let mut samplers = if KEEP { Vec::with_capacity(n.min(256)) } else { Vec::new() };
    if KEEP {
        for _ in 0..n {
            samplers.push([c.word()?, c.word()?, c.word()?, c.word()?]);
        }
    } else {
        c.skip_bytes((n as u64).checked_mul(16)?)?;
    }

    let n = check_len(u64::from(c.word()?), 40, c.remaining_u64())?;
    let mut static_samplers = if KEEP { Vec::with_capacity(n.min(256)) } else { Vec::new() };
    if KEEP {
        for _ in 0..n {
            static_samplers.push(StaticSampler {
                filter: c.word()?,
                address: [c.word()?, c.word()?, c.word()?],
                mip_lod_bias: f32::from_bits(c.word()?),
                max_anisotropy: c.word()?,
                comparison: c.word()?,
                border: c.word()?,
                min_lod: f32::from_bits(c.word()?),
                max_lod: f32::from_bits(c.word()?),
            });
        }
    } else {
        c.skip_bytes((n as u64).checked_mul(40)?)?;
    }

    let root_cbvs = read_vsh5_list::<KEEP, _>(c)?;
    let root_srvs = read_vsh5_list::<KEEP, _>(c)?;
    let root_uavs = read_vsh5_list::<KEEP, _>(c)?;

    let n = check_len(u64::from(c.word()?), 20, c.remaining_u64())?;
    let mut root_indexed_views = if KEEP { Vec::with_capacity(n.min(256)) } else { Vec::new() };
    for _ in 0..n {
        let table_slot = u8::try_from(c.word()?).ok()?;
        let constant_slot = u8::try_from(c.word()?).ok()?;
        let constant_dword = c.word()?;
        let byte_offset = c.word()?;
        let shift = u8::try_from(c.word()?).ok().filter(|&s| s < 32)?;
        if KEEP {
            root_indexed_views.push(RootIndexedView {
                table_slot,
                constant_slot,
                constant_dword,
                byte_offset,
                shift,
            });
        }
    }

    let n = check_len(u64::from(c.word()?), 8, c.remaining_u64())?;
    let mut half_views = if KEEP { Vec::with_capacity(n.min(256)) } else { Vec::new() };
    for _ in 0..n {
        let slot = u8::try_from(c.word()?).ok()?;
        let dword = c.word()?;
        if KEEP {
            half_views.push((slot, dword));
        }
    }

    let half_accesses = c.word()?;
    let lds_meetings = [c.word()?, c.word()?];

    let n = check_len(u64::from(c.word()?), 16, c.remaining_u64())?;
    let mut constant_reads = if KEEP { Vec::with_capacity(n.min(256)) } else { Vec::new() };
    for _ in 0..n {
        let a = u8::try_from(c.word()?).ok()?;
        let (b, d, e) = (c.word()?, c.word()?, c.word()?);
        if KEEP {
            constant_reads.push((a, b, d, e));
        }
    }

    let n = check_len(u64::from(c.word()?), 8, c.remaining_u64())?;
    let mut slot_views = if KEEP { Vec::with_capacity(n.min(256)) } else { Vec::new() };
    for _ in 0..n {
        let a = u8::try_from(c.word()?).ok()?;
        let b = c.word()?;
        if KEEP {
            slot_views.push((a, b));
        }
    }

    let n = check_len(u64::from(c.word()?), 12, c.remaining_u64())?;
    let mut promoted_cbvs = if KEEP { Vec::with_capacity(n.min(64)) } else { Vec::new() };
    for _ in 0..n {
        let a = u8::try_from(c.word()?).ok()?;
        let b = u8::try_from(c.word()?).ok()?;
        let entry = c.word()?;
        if KEEP {
            promoted_cbvs.push((a, b, entry));
        }
    }

    let n = check_len(u64::from(c.word()?), 16, c.remaining_u64())?;
    let mut promoted_srvs = if KEEP { Vec::with_capacity(n.min(64)) } else { Vec::new() };
    for _ in 0..n {
        let a = u8::try_from(c.word()?).ok()?;
        let b = u8::try_from(c.word()?).ok()?;
        let (entry, max) = (c.word()?, c.word()?);
        if KEEP {
            promoted_srvs.push((a, b, entry, max));
        }
    }

    let n = check_len(u64::from(c.word()?), 16, c.remaining_u64())?;
    let mut promoted_table_srvs = if KEEP { Vec::with_capacity(n.min(64)) } else { Vec::new() };
    for _ in 0..n {
        let a = u8::try_from(c.word()?).ok()?;
        let b = u8::try_from(c.word()?).ok()?;
        let entry = c.word()?;
        let d = u8::try_from(c.word()?).ok()?;
        if KEEP {
            promoted_table_srvs.push((a, b, entry, d));
        }
    }

    let promoted_bundle = u8::try_from(c.word()?).ok()?;

    let n = check_len(u64::from(c.word()?), 16, c.remaining_u64())?;
    let mut promoted_samplers = if KEEP { Vec::with_capacity(n.min(64)) } else { Vec::new() };
    for _ in 0..n {
        let a = u8::try_from(c.word()?).ok()?;
        let b = u8::try_from(c.word()?).ok()?;
        let first = c.word()?;
        let d = u8::try_from(c.word()?).ok()?;
        if KEEP {
            promoted_samplers.push((a, b, first, d));
        }
    }

    let n = check_len(u64::from(c.word()?), 16, c.remaining_u64())?;
    let mut promoted_table_uavs = if KEEP { Vec::with_capacity(n.min(64)) } else { Vec::new() };
    for _ in 0..n {
        let a = u8::try_from(c.word()?).ok()?;
        let b = u8::try_from(c.word()?).ok()?;
        let entry = c.word()?;
        let d = u8::try_from(c.word()?).ok()?;
        if KEEP {
            promoted_table_uavs.push((a, b, entry, d));
        }
    }

    let packed_shifts = c.word()? != 0;
    let raw_uav_shift_base = u8::try_from(c.word()?).ok()?;
    if c.remaining_u64() != 0 {
        return None;
    }
    if KEEP {
        Some(Some(Vsh5Meta {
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
            promoted_cbvs,
            promoted_srvs,
            promoted_table_srvs,
            promoted_bundle,
            promoted_samplers,
            promoted_table_uavs,
            packed_shifts,
            raw_uav_shift_base,
        }))
    } else {
        Some(None)
    }
}

fn verify_shader_dxil(path: &Path, key: &CacheKey, expected_dxil: &[u8]) -> bool {
    use std::io::{BufReader, Read};
    let _zone = larp_tracy::zone!("shader cache: probe");
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => return false,
    };
    let Ok(file_len) = file.metadata().map(|m| m.len()) else {
        return false;
    };
    let Some(body_len) = file_len.checked_sub(blake3::OUT_LEN as u64) else {
        return false;
    };
    let min_body = (MAGIC.len() as u64)
        .saturating_add(8)
        .saturating_add(expected_dxil.len() as u64);
    if body_len < min_body {
        return false;
    }
    let mut r = BufReader::with_capacity(8192, file);
    let mut header = [0u8; 12];
    if r.read_exact(&mut header).is_err() || &header[..4] != MAGIC {
        return false;
    }
    let stage = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
    let dxil_len = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    if stage >= STAGES.len() || dxil_len != expected_dxil.len() {
        return false;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(key.as_bytes());
    hasher.update(&header);
    let mut remaining = body_len - header.len() as u64;
    let mut buf = [0u8; 8192];
    let mut pos = 0usize;
    while pos < dxil_len {
        let take = (dxil_len - pos).min(buf.len());
        if r.read_exact(&mut buf[..take]).is_err() || buf[..take] != expected_dxil[pos..pos + take] {
            return false;
        }
        hasher.update(&buf[..take]);
        pos += take;
        remaining -= take as u64;
    }
    struct Hashed<'a, R> {
        r: &'a mut R,
        hasher: &'a mut blake3::Hasher,
        remaining: u64,
        buf: &'a mut [u8; 8192],
    }
    impl<R: Read> Vsh5Cursor for Hashed<'_, R> {
        fn remaining_u64(&self) -> u64 {
            self.remaining
        }
        fn word(&mut self) -> Option<u32> {
            if self.remaining < 4 {
                return None;
            }
            let mut b = [0u8; 4];
            self.r.read_exact(&mut b).ok()?;
            self.hasher.update(&b);
            self.remaining -= 4;
            Some(u32::from_le_bytes(b))
        }
        fn skip_bytes(&mut self, mut n: u64) -> Option<()> {
            if n > self.remaining {
                return None;
            }
            self.remaining -= n;
            while n > 0 {
                let take = (n as usize).min(self.buf.len());
                self.r.read_exact(&mut self.buf[..take]).ok()?;
                self.hasher.update(&self.buf[..take]);
                n -= take as u64;
            }
            Some(())
        }
        fn take_list(&mut self) -> Option<Vec<u8>> {
            unreachable!("verify_shader_dxil uses KEEP = false")
        }
    }
    let mut h = Hashed { r: &mut r, hasher: &mut hasher, remaining, buf: &mut buf };
    if parse_vsh5_meta::<false, _>(&mut h).is_none() {
        return false;
    }
    let mut digest = [0u8; blake3::OUT_LEN];
    if r.read_exact(&mut digest).is_err() {
        return false;
    }
    let mut extra = [0u8; 1];
    loop {
        match r.read(&mut extra) {
            Ok(0) => break,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            _ => return false,
        }
    }
    hasher.finalize().as_bytes() == &digest
}

fn read_shader(path: &Path, key: &CacheKey) -> Option<HostShader> {
    let _zone = larp_tracy::zone!("shader cache: read");
    let bytes = std::fs::read(path).ok()?;
    let shader = decode(key, &bytes);
    if shader.is_none() {
        // Never unlink by name. A concurrent writer may already have
        // replaced the corrupt entry with a complete one.
        tracing::debug!(path = %path.display(), "shader cache: invalid entry");
    }
    shader
}

impl ShaderCache {
    #[cfg_attr(not(test), allow(dead_code))]
    fn cached_dxil(&self, key: impl FnOnce() -> CacheKey) -> Option<Vec<u8>> {
        let cache = self.disk.get()?;
        let key = key();
        read_shader(&cache.path_for(&key), &key).map(|shader| shader.dxil)
    }

    fn has_cached_dxil(&self, key: impl FnOnce() -> CacheKey, expected_dxil: &[u8]) -> bool {
        let Some(cache) = self.disk.get() else {
            return false;
        };
        let key = key();
        verify_shader_dxil(&cache.path_for(&key), &key, expected_dxil)
    }

    fn cached(
        &self,
        container: &[u8],
        key: impl FnOnce() -> CacheKey,
        translate: impl FnOnce(&[u8]) -> Result<HostShader, String>,
    ) -> Result<HostShader, String> {
        let Some(cache) = self.disk.get() else {
            return translate(container);
        };
        let key = key();
        let path = cache.path_for(&key);
        if let Some(shader) = read_shader(&path, &key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: from the cache");
            return Ok(shader);
        }
        // Adapted from Whiskey v0.1.1 by @frizzynero (nerofrizzy), GPL-3.0-or-later.
        // A write error must never make the runtime's OnceLock retain a failed
        // translation, or keep offline preparation from checking the pipeline.
        let shader = translate(container)?;
        self.misses.fetch_add(1, Ordering::Relaxed);
        let bytes = {
            let _zone = larp_tracy::zone!("shader cache: encode");
            encode(&key, &shader)
        };
        if let Err(error) = cache.store(&key, &bytes) {
            self.store_failures.fetch_add(1, Ordering::Relaxed);
            self.warn_write.call_once(|| {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "shader cache: write failed, using the translation in memory"
                );
            });
        } else {
            self.persist_epoch.fetch_add(1, Ordering::Release);
            tracing::trace!(path = %path.display(), "shader cache: translated and cached");
        }
        Ok(shader)
    }
}

/// The cache file format's name. `VSH5`: adds promoted root/table bindings,
/// `raw_uav_shift_base`, and `packed_shifts` (with VODKA's BLAKE3 entry digest);
/// older formats are ignored and translated again.
const MAGIC: &[u8; 4] = b"VSH5";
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

/// Bind the complete entry, including its magic, to the requested conversion.
/// A valid shader copied from another variant must also fail verification.
fn entry_digest(key: &CacheKey, body: &[u8]) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    hash.update(key.as_bytes());
    hash.update(body);
    hash.finalize()
}

/// Little-endian words and length-prefixed lists followed by the digest.
fn encode(key: &CacheKey, s: &HostShader) -> Vec<u8> {
    let cap = MAGIC.len()
        + 4 // stage
        + 4 + s.dxil.len()
        + 4 + s.user_data.len() * 16
        + 4 + s.samplers.len() * 16
        + 4 + s.static_samplers.len() * 40
        + 4 + s.root_cbvs.len()
        + 4 + s.root_srvs.len()
        + 4 + s.root_uavs.len()
        + 4 + s.root_indexed_views.len() * 20
        + 4 + s.half_views.len() * 8
        + 4 // half_accesses
        + 8 // lds_meetings
        + 4 + s.constant_reads.len() * 16
        + 4 + s.slot_views.len() * 8
        + 4 + s.promoted_cbvs.len() * 12
        + 4 + s.promoted_srvs.len() * 16
        + 4 + s.promoted_table_srvs.len() * 16
        + 4 // promoted_bundle
        + 4 + s.promoted_samplers.len() * 16
        + 4 + s.promoted_table_uavs.len() * 16
        + 4 // packed_shifts
        + 4 // raw_uav_shift_base
        + blake3::OUT_LEN;
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(MAGIC);
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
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
        out.extend(slots);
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
    word(&mut out, s.promoted_cbvs.len() as u32);
    for &(b_reg, slot, entry) in &s.promoted_cbvs {
        word(&mut out, u32::from(b_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, s.promoted_srvs.len() as u32);
    for &(t_reg, slot, entry, max_bytes) in &s.promoted_srvs {
        word(&mut out, u32::from(t_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
        word(&mut out, max_bytes);
    }
    word(&mut out, s.promoted_table_srvs.len() as u32);
    for &(t_reg, slot, entry, shape) in &s.promoted_table_srvs {
        word(&mut out, u32::from(t_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
        word(&mut out, u32::from(shape));
    }
    word(&mut out, u32::from(s.promoted_bundle));
    word(&mut out, s.promoted_samplers.len() as u32);
    for &(s_reg, slot, first, count) in &s.promoted_samplers {
        word(&mut out, u32::from(s_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, first);
        word(&mut out, u32::from(count));
    }
    word(&mut out, s.promoted_table_uavs.len() as u32);
    for &(u_reg, slot, entry, shape) in &s.promoted_table_uavs {
        word(&mut out, u32::from(u_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
        word(&mut out, u32::from(shape));
    }
    word(&mut out, u32::from(s.packed_shifts));
    word(&mut out, u32::from(s.raw_uav_shift_base));
    let digest = entry_digest(key, &out);
    out.extend_from_slice(digest.as_bytes());
    debug_assert_eq!(out.len(), cap);
    out
}

fn decode(key: &CacheKey, bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
    }
    impl Vsh5Cursor for Reader<'_> {
        fn remaining_u64(&self) -> u64 {
            self.0.len() as u64
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn skip_bytes(&mut self, n: u64) -> Option<()> {
            self.take(usize::try_from(n).ok()?)?;
            Some(())
        }
        fn take_list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let (body, digest) = bytes.split_last_chunk::<{ blake3::OUT_LEN }>()?;
    let payload = body.strip_prefix(MAGIC)?;
    if entry_digest(key, body).as_bytes() != digest {
        return None;
    }
    let mut r = Reader(payload);
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.take_list()?;
    let meta = parse_vsh5_meta::<true, _>(&mut r)??;
    Some(HostShader {
        stage,
        dxil,
        user_data: meta.user_data,
        samplers: meta.samplers,
        static_samplers: meta.static_samplers,
        root_cbvs: meta.root_cbvs,
        root_srvs: meta.root_srvs,
        root_uavs: meta.root_uavs,
        root_indexed_views: meta.root_indexed_views,
        half_views: meta.half_views,
        half_accesses: meta.half_accesses,
        lds_meetings: meta.lds_meetings,
        constant_reads: meta.constant_reads,
        slot_views: meta.slot_views,
        promoted_cbvs: meta.promoted_cbvs,
        promoted_srvs: meta.promoted_srvs,
        promoted_table_srvs: meta.promoted_table_srvs,
        promoted_bundle: meta.promoted_bundle,
        promoted_samplers: meta.promoted_samplers,
        promoted_table_uavs: meta.promoted_table_uavs,
        raw_uav_shift_base: meta.raw_uav_shift_base,
        packed_shifts: meta.packed_shifts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_and_live_translation_choose_the_same_binding_abi() {
        for actual in ["vertex", "pixel", "compute", "mesh"] {
            for replacement in [None, Some(actual), Some("compute")] {
                for stripped in [false, true] {
                    let has = |stage: &str| replacement == Some(stage);
                    let live = use_replacement_abi(Some(actual), has, || unreachable!(), || stripped);
                    let offline = use_replacement_abi(None, has, || Some(actual), || stripped);
                    assert_eq!(live, replacement == Some(actual) && !stripped);
                    assert_eq!(offline, live);
                }
            }
        }
        assert!(!use_replacement_abi(None, |_| false, || unreachable!(), || unreachable!()));
    }

    struct Fixture {
        root: PathBuf,
        cache: ShaderCache,
        path: PathBuf,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir()
                .join(format!("larp-shader-cache-{name}-{}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            let cache = ShaderCache::new();
            cache.open(root.clone());
            // Compute the original converter's key independently of cache_key().
            let mut input = vec![3; 32];
            input.extend([1, 0]);
            input.extend([7; 32]);
            input.extend(b"container");
            let key = CacheKey::for_version("shader.dxil", 2, &input);
            let path = cache.disk.get().unwrap().path_for(&key);
            Self { root, cache, path }
        }

        fn key() -> CacheKey {
            cache_key(variant_id(Variant::Base), &[3; 32], true, false, &[7; 32], b"container")
        }

        fn failures(&self) -> u64 {
            self.cache.store_failures.load(Ordering::Relaxed)
        }

        fn load(
            &self,
            translate: impl FnOnce() -> Result<HostShader, String>,
        ) -> Result<HostShader, String> {
            self.cache.cached(b"container", Self::key, |bytes| {
                assert_eq!(bytes, b"container");
                translate()
            })
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: vec![1, 2, 3, 4],
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: vec![2],
            root_srvs: vec![3],
            root_uavs: vec![4],
            root_indexed_views: Vec::new(),
            half_views: vec![(1, 2)],
            half_accesses: 1,
            lds_meetings: [3, 1],
            constant_reads: vec![(1, 2, 3, 4)],
            slot_views: vec![(2, 1)],
            promoted_cbvs: Vec::new(),
            promoted_srvs: Vec::new(),
            promoted_table_srvs: Vec::new(),
            promoted_bundle: 0,
            promoted_samplers: Vec::new(),
            promoted_table_uavs: Vec::new(),
            raw_uav_shift_base: 0,
            packed_shifts: false,
        }
    }

    #[test]
    fn unopened_cache_skips_probes_and_counts_only_requested_open_failure_once() {
        let fixture = Fixture::new("unavailable");
        let blocked = fixture.root.join("blocked");
        std::fs::write(&blocked, b"file").unwrap();
        let cache = ShaderCache::new();
        let no_key = || -> CacheKey { panic!("unexpected cache key computation") };
        assert_eq!(cache.cached_dxil(no_key), None);
        assert_eq!(cache.store_failures.load(Ordering::Relaxed), 0);
        cache.open(blocked.clone());
        cache.open(blocked);
        let result = cache.cached(b"container", no_key, |_| Ok(shader()));
        assert_eq!(result.unwrap(), shader());
        assert_eq!(cache.cached_dxil(no_key), None);
        assert_eq!(cache.store_failures.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn disk_probe_reads_only_the_persisted_variant_without_changing_stats() {
        let fixture = Fixture::new("probe");
        let cache = &fixture.cache;
        assert_eq!(cache.cached_dxil(Fixture::key), None);
        assert!(!fixture.path.exists());
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        assert_eq!(cache.cached_dxil(Fixture::key), Some(shader().dxil));
        let normal = variant_id(Variant::Base);
        let quad = variant_id(Variant::Quad);
        let stripped = postfx_key([7; 32], Strips { dof: true, ..Strips::default() });
        for (id, wave, diagnostics, rules) in [
            (quad, true, false, [7; 32]),
            (normal, false, false, [7; 32]),
            (normal, true, true, [7; 32]),
            (normal, true, false, [8; 32]),
            (normal, true, false, stripped),
        ] {
            let key = || cache_key(id, &[3; 32], wave, diagnostics, &rules, b"container");
            assert_eq!(cache.cached_dxil(key), None);
        }
        let quad_key = || cache_key(quad, &[3; 32], true, false, &[7; 32], b"container");
        let mut masked = shader();
        masked.dxil = vec![8, 9];
        let disk = cache.disk.get().unwrap();
        let key = quad_key();
        disk.store(&key, &encode(&key, &masked)).unwrap();
        assert_eq!(cache.cached_dxil(quad_key), Some(masked.dxil));
        assert_eq!(cache.cached_dxil(Fixture::key), Some(shader().dxil));
        // A valid DXIL prefix with truncated metadata is not a usable entry.
        let mut corrupt = encode(&Fixture::key(), &shader());
        corrupt.truncate(corrupt.len() - blake3::OUT_LEN - 1);
        let digest = entry_digest(&Fixture::key(), &corrupt);
        corrupt.extend_from_slice(digest.as_bytes());
        std::fs::write(&fixture.path, &corrupt).unwrap();
        assert_eq!(cache.cached_dxil(Fixture::key), None);
        assert_eq!(std::fs::read(&fixture.path).unwrap(), corrupt);
        assert_eq!(cache.hits.load(Ordering::Relaxed), 0);
        assert_eq!(cache.misses.load(Ordering::Relaxed), 1);
        assert_eq!(fixture.failures(), 0);
        // The gameplay path can still translate again and repair the entry.
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        assert_eq!(cache.cached_dxil(Fixture::key), Some(shader().dxil));
        assert_eq!(cache.misses.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn refused_lane_pairs_cannot_reuse_an_older_or_wave64_translation() {
        let fixture = Fixture::new("lane-pairs");
        let cache = &fixture.cache;
        // A loop barrier can require pairing even when no rule by hash applies.
        let key = |build, wave32| {
            cache_key(variant_id(Variant::Base), &[build; 32], wave32, false, &[0; 32], b"container")
        };
        let previous = || key(1, true);
        let wave64 = || key(2, false);
        let wave32 = || key(2, true);
        for existing in [previous(), wave64()] {
            cache.cached(b"container", || existing, |_| Ok(shader())).unwrap();
        }
        assert_eq!(cache.cached_dxil(wave32), None);
        let refused = cache.cached(b"container", wave32, |_| Err("lane pairs refused".into()));
        assert_eq!(refused.unwrap_err(), "lane pairs refused");
        assert_eq!(cache.cached_dxil(wave32), None);
        assert_eq!(cache.cached_dxil(wave64), Some(shader().dxil));
        assert_eq!(cache.cached_dxil(previous), Some(shader().dxil));
    }

    #[test]
    fn damaged_entries_miss_both_reads_and_rebuild_once() {
        let fixture = Fixture::new("integrity");
        let cache = &fixture.cache;
        let key = Fixture::key();
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        let clean = std::fs::read(&fixture.path).unwrap();
        let (body, digest) = clean.split_last_chunk::<{ blake3::OUT_LEN }>().unwrap();
        assert!(body.starts_with(b"VSH5"));
        let expected = blake3::hash(&[&key.as_bytes()[..], body].concat());
        assert_eq!(digest, expected.as_bytes());

        // All three changes preserve the stage, lengths and list structure.
        let dxil_start = MAGIC.len() + 8; // stage and DXIL length
        assert_eq!(&body[dxil_start..dxil_start + 4], &shader().dxil[..]);
        let last_slot_entry = body.len() - 4;
        for offset in [dxil_start, last_slot_entry, body.len()] {
            let mut damaged = clean.clone();
            damaged[offset] ^= 1;
            std::fs::write(&fixture.path, &damaged).unwrap();
            assert_eq!(cache.cached_dxil(Fixture::key), None);
            assert_eq!(std::fs::read(&fixture.path).unwrap(), damaged);
            assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
            assert_eq!(std::fs::read(&fixture.path).unwrap(), clean);
            assert_eq!(cache.cached_dxil(Fixture::key), Some(shader().dxil));
            assert_eq!(fixture.load(|| panic!("expected warm hit")).unwrap(), shader());
        }
        assert_eq!(cache.misses.load(Ordering::Relaxed), 4);
        assert_eq!(cache.hits.load(Ordering::Relaxed), 3);
        assert_eq!(fixture.failures(), 0);
    }

    #[test]
    fn valid_base_and_quad_entries_cannot_be_swapped() {
        let fixture = Fixture::new("swapped");
        let cache = &fixture.cache;
        let disk = cache.disk.get().unwrap();
        let quad = || cache_key(variant_id(Variant::Quad), &[3; 32], true, false, &[7; 32], b"container");
        let mut masked = shader();
        masked.dxil[0] ^= 1;
        let base_bytes = encode(&Fixture::key(), &shader());
        let quad_bytes = encode(&quad(), &masked);
        assert_eq!(decode(&Fixture::key(), &base_bytes), Some(shader()));
        assert_eq!(decode(&quad(), &quad_bytes), Some(masked.clone()));
        disk.store(&Fixture::key(), &quad_bytes).unwrap();
        disk.store(&quad(), &base_bytes).unwrap();
        assert_eq!(cache.cached_dxil(Fixture::key), None);
        assert_eq!(cache.cached_dxil(quad), None);
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        let rebuilt = cache.cached(b"container", quad, |_| Ok(masked.clone())).unwrap();
        assert_eq!(rebuilt, masked);
        assert_eq!(cache.cached_dxil(Fixture::key), Some(shader().dxil));
        assert_eq!(cache.cached_dxil(quad), Some(masked.dxil));
        assert_eq!(cache.misses.load(Ordering::Relaxed), 2);
        assert_eq!(cache.hits.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn truncated_and_legacy_entries_are_rejected() {
        let key = Fixture::key();
        let mut bytes = encode(&key, &shader());
        for end in 0..bytes.len() {
            assert!(decode(&key, &bytes[..end]).is_none(), "length {end}");
        }
        bytes.truncate(bytes.len() - blake3::OUT_LEN);
        bytes[..4].copy_from_slice(b"VSH1");
        assert!(decode(&key, &bytes).is_none());
        // Even a matching digest cannot make an unsupported format valid.
        let digest = entry_digest(&key, &bytes);
        bytes.extend_from_slice(digest.as_bytes());
        assert!(decode(&key, &bytes).is_none());
    }

    #[test]
    fn failed_publication_keeps_the_shader_and_retries_after_recovery() {
        let fixture = Fixture::new("blocked");
        // A regular file blocks creation of the shard even as administrator.
        let shard = fixture.path.parent().unwrap();
        std::fs::write(shard, b"blocked").unwrap();
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        assert_eq!(fixture.failures(), 1);
        assert_eq!(fixture.cache.cached_dxil(Fixture::key), None);
        assert_eq!(
            fixture.load(|| Err("validation failed".into())).unwrap_err(),
            "validation failed"
        );
        assert_eq!(std::fs::read(shard).unwrap(), b"blocked");
        assert_eq!(fixture.failures(), 1);
        std::fs::remove_file(shard).unwrap();
        // The temporary file can now be written, but rename cannot replace a directory.
        std::fs::create_dir_all(&fixture.path).unwrap();
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        assert_eq!(fixture.failures(), 2);
        assert_eq!(fixture.cache.cached_dxil(Fixture::key), None);
        std::fs::remove_dir(&fixture.path).unwrap();
        assert_eq!(std::fs::read_dir(shard).unwrap().count(), 0);
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        assert_eq!(
            std::fs::read(&fixture.path).unwrap(),
            encode(&Fixture::key(), &shader())
        );
        assert_eq!(fixture.load(|| panic!("expected a hit")).unwrap(), shader());
        assert_eq!(fixture.cache.cached_dxil(Fixture::key), Some(shader().dxil));
        assert_eq!(fixture.failures(), 2);
    }

    #[test]
    fn invalid_entries_are_replaced_only_after_translation_succeeds() {
        let fixture = Fixture::new("corrupt");
        let mut corrupt = encode(&Fixture::key(), &shader());
        corrupt.pop();
        std::fs::create_dir_all(fixture.path.parent().unwrap()).unwrap();
        std::fs::write(&fixture.path, &corrupt).unwrap();
        assert_eq!(
            fixture.load(|| Err("bad shader".into())).unwrap_err(),
            "bad shader"
        );
        assert_eq!(std::fs::read(&fixture.path).unwrap(), corrupt);
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        assert_eq!(fixture.load(|| panic!("expected repair")).unwrap(), shader());
    }

    #[test]
    fn concurrent_misses_return_whole_shaders_and_leave_one_readable_entry() {
        let fixture = Fixture::new("writers");
        // Both callers must have missed before either can publish.
        let translated = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    let result = fixture.load(|| {
                        translated.wait();
                        Ok(shader())
                    });
                    assert_eq!(result.unwrap(), shader());
                });
            }
        });
        assert_eq!(fixture.load(|| panic!("expected a hit")).unwrap(), shader());
        let shard = fixture.path.parent().unwrap();
        assert_eq!(std::fs::read_dir(shard).unwrap().count(), 1);
    }

    #[test]
    fn only_a_stripped_program_gets_a_key_of_its_own() {
        let none = Strips::default();
        // Nothing left out: the key part is the rules' own, as before the strips existed.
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
        // And of the rules too.
        assert_ne!(postfx_key([8; 32], Strips { vignette: true, ..none }), keys[0]);
    }

    #[test]
    fn each_effect_left_out_is_its_own_strip() {
        let none = Strips::default();
        // Every effect kept, as by default: nothing is left out.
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
    fn a_shader_with_promoted_bindings_round_trips() {
        let mut s = shader();
        s.promoted_cbvs = vec![(128, 0, 2), (129, 1, 5)];
        s.promoted_srvs = vec![(160, 0, 3, 256)];
        s.promoted_table_srvs = vec![(0, 0, 1, 2), (1, 0, 2, 11), (2, 1, 0, 2), (3, 1, 1, 7), (5, 1, 4, 2)];
        s.promoted_bundle = 3;
        s.promoted_samplers = vec![(0, 2, 1, 4), (4, 2, 8, 2)];
        s.promoted_table_uavs = vec![(0, 1, 10, 11), (1, 1, 11, 2)];
        s.raw_uav_shift_base = 1;
        s.packed_shifts = true;

        let key = Fixture::key();
        let bytes = encode(&key, &s);
        assert_eq!(&bytes[..4], b"VSH5");
        assert_eq!(decode(&key, &bytes).as_ref(), Some(&s));
        assert_eq!(s.table_srv_split().0.len(), 2);
        assert_eq!(s.bundle_range(), Some((2, 4)));
        assert_eq!(larp_shader::emit::promoted_tables_of(5, 3, 2, 2), 6);

        let plain = HostShader {
            promoted_cbvs: Vec::new(),
            promoted_srvs: Vec::new(),
            promoted_table_srvs: Vec::new(),
            promoted_bundle: 0,
            promoted_samplers: Vec::new(),
            promoted_table_uavs: Vec::new(),
            raw_uav_shift_base: 0,
            packed_shifts: false,
            ..s
        };
        assert_eq!(decode(&key, &encode(&key, &plain)).as_ref(), Some(&plain));
        assert!(!plain.has_promotions());
    }

    #[test]
    fn header_probe_matches_exact_dxil_and_rejects_corrupt_entries_without_stats() {
        let fixture = Fixture::new("header-probe");
        let cache = &fixture.cache;
        assert!(!cache.has_cached_dxil(Fixture::key, &shader().dxil));
        assert_eq!(fixture.load(|| Ok(shader())).unwrap(), shader());
        assert!(cache.has_cached_dxil(Fixture::key, &shader().dxil));
        assert!(!cache.has_cached_dxil(Fixture::key, &[1, 2, 3, 5]));
        assert!(!cache.has_cached_dxil(Fixture::key, &[1, 2, 3]));
        let other_key = || cache_key(variant_id(Variant::Quad), &[3; 32], true, false, &[7; 32], b"container");
        assert!(!cache.has_cached_dxil(other_key, &shader().dxil));

        let mut corrupt = encode(&Fixture::key(), &shader());
        corrupt.truncate(corrupt.len() - blake3::OUT_LEN - 1);
        let digest = entry_digest(&Fixture::key(), &corrupt);
        corrupt.extend_from_slice(digest.as_bytes());
        std::fs::write(&fixture.path, &corrupt).unwrap();
        assert!(!cache.has_cached_dxil(Fixture::key, &shader().dxil));

        let mut trailing = encode(&Fixture::key(), &shader());
        trailing.push(0);
        std::fs::write(&fixture.path, &trailing).unwrap();
        assert!(!cache.has_cached_dxil(Fixture::key, &shader().dxil));
        assert_eq!(cache.hits.load(Ordering::Relaxed), 0);
        assert_eq!(cache.misses.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn cache_key_scratch_matches_concat_for_small_and_large_containers() {
        for len in [0usize, 9, 300 * 1024, 17] {
            let container = vec![0x5au8; len];
            let mut input = vec![3; 32];
            input.extend([1, 0]);
            input.extend([7; 32]);
            input.extend_from_slice(&container);
            let expected = CacheKey::for_version("shader.dxil", 2, &input);
            let actual = cache_key("shader.dxil", &[3; 32], true, false, &[7; 32], &container);
            assert_eq!(actual, expected, "container len {len}");
        }
    }

    #[test]
    fn per_program_no_live_quads_and_global_switch_filtering() {
        let switches = larp_shader::SWITCHES;
        for filtered in ["LARP_NO_LIVE_QUADS", "LARP_PS_KEEP_WATERFALL", "LARP_COMMITTED_GUARD"] {
            assert!(switches.contains(&filtered), "{filtered}");
            assert!(!global_switches().any(|name| name == filtered), "{filtered}");
        }
        assert_eq!(global_switches().count() + 3, switches.len());
        let none = Strips::default();
        assert_eq!(per_program_rules_key([7; 32], none, false), [7; 32]);
        assert_ne!(per_program_rules_key([7; 32], none, true), [7; 32]);
    }
}
