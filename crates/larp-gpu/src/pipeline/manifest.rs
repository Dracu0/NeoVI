//! The warm manifest: for each title pipeline made in an earlier run of the
//! same build, the name of its blob on disk (`super::blobs::name`), so that a
//! start after the first passes over a pipeline made only for its blob
//! (`super::make`, `Pending::make`) without translating its shaders or
//! describing its host pipeline (`HostPipeline::new`) to learn that name.
//!
//! Ported from LarpCity (`gamingwithhomie69/larpcity` `pipeline/manifest.rs`,
//! GPL-3.0-or-later) and adapted to VODKA's shader-cache identity and runtime
//! switches.
//!
//! A blob's name is a hash of the host description, which follows from the
//! title pipeline's key only for one build of everything between them: the
//! translator and pipeline sources ([`PIPELINE_SOURCES`]), the build
//! configuration (`LARP_BUILD_CONFIG`), the translation's settings
//! ([`translation_settings`]), the screen effects left out
//! (`crate::shader_cache::postfx_asked`), the shader replacements, the host
//! GPU capabilities, the static samplers' places (`super::samplers`), the
//! host's D3D12 runtime and the environment's switches. The file holds a hash
//! of all of them ([`Parts`]); a file of another identity is not read, and the
//! next save writes it anew. A name with this run's own sampler places is never
//! kept ([`note`]). A pipeline passed over by the manifest still has its blob
//! checked on disk (`super::blobs::on_disk`), so a missing or deleted blob is
//! made as before.
//!
//! The file, `warm-manifest-v1.bin` beside the blobs: [`MAGIC`], the
//! identity (32 bytes), then records of 32 bytes: the title pipeline's key
//! and its blob's name, 16 bytes each (both are 32 hex digits). A torn last
//! record is ignored; of two records of one key the later wins. It is written
//! whole, to a temporary name renamed over it, by whoever saves the list of
//! creations (`super::blobs::save_created`), when something changed.
//!
//! `LARP_WARM_MANIFEST` (read as `larp_core::switch::word_in` reads a word):
//! unset, empty, `1`, `on`, `true` or `yes` on; `0`, `off`, `false` or `no`
//! off; `verify` makes each pipeline the manifest would pass over anyway and
//! warns of an entry whose name differs. Any other value warns and is on.

use std::collections::{BTreeMap, HashMap};
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_shader::emit::Strips;

const FILE: &str = "warm-manifest-v1.bin";
const MAGIC: &[u8; 8] = b"VICMAN01";
/// The first of the identity's parts: a change of the format or of what a
/// name follows from changes it.
const VERSION: &[u8] = b"warm-manifest-v1";
const IDENTITY: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY;
const RECORD: usize = 32;

/// Variables of these names change nothing a blob's name follows from:
/// runtime knobs, logging, UI/presentation toggles, stall and crash
/// diagnostics, and this switch itself.
const RUNTIME_ONLY: &[&str] = &[
    // Profile storage is independent of pipeline descriptions. The actual
    // post-processing settings are hashed separately in identity_now.
    "LARP_DATA_DIR",
    "LARP_UPLOAD_ARENA_SHARED",
    "LARP_UPLOAD_ARENA_AHEAD",
    "LARP_HEAP_GROW_ONE",
    "LARP_UPLOAD_HEAP_RETAIN",
    "LARP_HOST_RAM_FLOOR_MB",
    "LARP_ASYNC_RESIDENT",
    "LARP_MIPS_READ_POOL",
    "LARP_TEXTURE_ALLOC_INFO_CACHE",
    "LARP_TEXHEAP_FAST_SEARCH",
    "LARP_THIN_PRIORITY",
    "LARP_THIN_CORES",
    "LARP_THIN_THREADS",
    "LARP_THIN_EARLY_PRIORITY",
    "LARP_THIN_LARGEST_FIRST",
    "LARP_THIN_TRACE_MS",
    "LARP_PSO_BIND_TRACE_US",
    "LARP_PSO_PREBIND",
    "LARP_BG_ECORES",
    "LARP_PIPELINE_BANNER",
    "LARP_IN_WORLD_PIPELINE_WORKERS",
    "LARP_STARTUP_HOLD",
    "LARP_HITCH_MS",
    "LARP_RR_PREWARM_SR",
    "LARP_RR_FRESH_FRAMES",
    "LARP_PRELOAD",
    "LARP_KEEP_GRAPHICS_PIPELINES",
    "LARP_DRIVER_CACHE_TRIM", "LARP_KEEP_MIN_FREE_MB",
    "LARP_TILES_AFTER_COPIES", "LARP_COMPILER_GUARD",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_WORLD_LOAD",
    "LARP_KEPT_MIPS_MB",
    "LARP_QUAD_PREWARM",
    "LARP_QUAD_VARIANT_WAIT",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_PIPELINE_BLOBS_MEMORY_MB",
    "LARP_CATALOG_MMAP",
    "LARP_WORKER_STACK_MB",
    "LARP_LOG",
    "LARP_CARD_TIMES",
    "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT",
    "LARP_WARM_MANIFEST",
    "LARP_HEAP_PASS_ON_SUBMIT",
    "LARP_STALL_S",
    "LARP_STACKS",
    "LARP_STACKS_AT_KILL",
    "LARP_TITLE_WATCHDOG",
    "LARP_SUBMIT_AHEAD",
    "LARP_HIDE_PIPELINE_BANNER",
    "LARP_GAME_LANGUAGE",
    "LARP_WEATHER_FIX",
    "LARP_VSYNC",
    "LARP_NO_TEARING",
    "LARP_PERF_OVERLAY",
    "LARP_PANEL_SCALE",
    "LARP_OVERLAY_THEME",
    "LARP_DLSS_PRESET",
    "LARP_XESS_FG",
    // Input and prompts. Keep these exact so an unrelated new switch
    // still participates in the identity by default.
    "LARP_MOUSE_RAW_THREAD",
    "LARP_INPUT_SCRIPT",
    "LARP_PROMPTS",
    "LARP_MNK_BINDINGS",
    "LARP_DS_TRIGGERS",
    "LARP_DS_TRIGGER_STRENGTH",
    "LARP_DS_TRIGGER_RUMBLE",
    "LARP_DS_HAPTICS",
    "LARP_DS_LIGHTBAR",
    "LARP_DS_TOUCHPAD",
    "LARP_DS_SDL",
    // Store entitlements, the DirectStorage cap and queue/thread layout.
    "LARP_OWNED",
    "LARP_DSTORAGE_CACHE_GB",
    "LARP_DSTORAGE_WORKERS",
    "LARP_DSTORAGE_MERGE",
    "LARP_INFLATE_CACHE_MB",
    "LARP_INFLATE_STATS",
    "LARP_ARENA_KEEP",
    "LARP_SUBRENDER_WORKERS",
    "LARP_ASYNC_COMPUTE",
    "LARP_HEAP_DIRECT",
    "LARP_OBJECT_DIRECT",
    "LARP_BARRIER_MERGE",
    "LARP_SHED_DXIL",
    "LARP_COMPACT_TEXTURES",
    "LARP_GPU_DETILE",
    "LARP_DLSS_KEEP_SR",
    "LARP_MMCSS_RELAY",
    "LARP_ALIAS_TILED",
    "LARP_LATEWARP_PATH",
    "LARP_CCD_PIN",
    "LARP_XMEM_EAGER_COMMIT",
    "LARP_OPT_RELEASE_HELD",
    "LARP_OPT_VIEW_MIRROR",
    "LARP_RECORD_PRIORITY",
    "LARP_DRAWN_CAP",
    "LARP_BLOB_FLUSH_S",
    "LARP_NEO_BLOB_FLUSH_S",
    "LARP_MIMALLOC_PURGE_DELAY",
    "LARP_RT_COMPACT",
    "LARP_RT_FAST_TRACE",
    "LARP_COMMITTED_RT_PLACED_TEST",
    "LARP_ALIAS_SHARE",
    "LARP_ALIAS_REUSE",
    "LARP_CARD_RESERVE",
    "LARP_RESIDENCY_PRIORITY",
    "LARP_RESIDENCY_BY_CARD",
    "LARP_RESIDENCY_ALIAS_POOL",
    "LARP_FED_MAPPED",
    "LARP_BUFOBJ_MAPPED",
    "LARP_PACK_COPIES",
    "LARP_DYNAMIC_CHUNK",
    "LARP_LATE_MOST",
    "LARP_EVEN_PACING",
];
/// Nor do those with these prefixes.
const RUNTIME_ONLY_PREFIXES: [&str; 3] = ["LARP_PRELOAD_", "LARP_LOG_", "LARP_FRAME_WARP"];

/// `LARP_WARM_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

/// The words `LARP_WARM_MANIFEST` takes.
const WORDS: [&str; 9] = ["0", "off", "false", "no", "1", "on", "true", "yes", "verify"];

/// `LARP_WARM_MANIFEST`'s mode: on unless an off word or `verify`; a value
/// that is none of [`WORDS`] warns and is on.
fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(raw) = value else { return Mode::On };
    let lossy = raw.to_string_lossy();
    let said = lossy.trim();
    if said.is_empty() {
        return Mode::On;
    }
    match WORDS.iter().copied().find(|w| w.eq_ignore_ascii_case(said)) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("verify") => Mode::Verify,
        Some(_) => Mode::On,
        None => {
            tracing::warn!(
                "LARP_WARM_MANIFEST: {raw:?} is none of {}; ignored",
                WORDS.join(", ")
            );
            Mode::On
        }
    }
}

/// What `Pending::make` does with a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    /// Describes and makes it as without a manifest (`blobs::unless_on_disk`).
    Normal,
    /// Passes it over: its blob is on disk under the name the manifest has.
    Skip,
    /// Describes it as without a manifest and checks the name against it.
    Verify,
}

/// What `Pending::make` does with a pipeline made only for its blob
/// (`warming`), given whether the manifest has a name for it (`listed`) and
/// whether a blob of that name is on disk.
pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

/// Pipelines passed over by the manifest, and entries `verify` found wrong.
pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

type Entries = HashMap<[u8; 16], [u8; 16]>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    /// The file on disk is another identity's (or unreadable): offline
    /// preparation leaves it to the run that wrote it ([`flush_unless_foreign`]).
    foreign: bool,
    state: Mutex<State>,
}

struct State {
    entries: Entries,
    /// Changed since the file was read or written.
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
/// One save at a time, in the order their contents were taken.
static FLUSHING: Mutex<()> = Mutex::new(());

fn state(loaded: &Loaded) -> std::sync::MutexGuard<'_, State> {
    loaded.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads the manifest of this build beside the blobs, when on (`make::listed`,
/// before the listed pipelines are queued; `LARP_WARM_MANIFEST`).
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let Some(identity) = identity_now(dir) else { return };
    let path = dir.join(FILE);
    let (entries, found) = match std::fs::read(&path) {
        Ok(bytes) => match decode(&bytes, &identity) {
            Some(entries) => (entries, "this build's"),
            None => (Entries::new(), "another build's, replaced at the next save"),
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => (Entries::new(), "none"),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "pipeline warm manifest: not read, written anew");
            (Entries::new(), "unreadable")
        }
    };
    let count = entries.len();
    let foreign = matches!(found, "another build's, replaced at the next save" | "unreadable");
    let loaded = Loaded { mode, path, identity, foreign, state: Mutex::new(State { entries, dirty: false }) };
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(
            entries = count,
            ?mode,
            ms,
            "pipeline warm manifest: loaded, pipelines with a blob on disk are passed over undescribed"
        );
    } else {
        tracing::debug!(file = found, ?mode, ms, "pipeline warm manifest: no entries");
    }
}

/// The mode of a loaded manifest; [`Mode::Off`] without one.
pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

/// The blob's name the manifest has for the title pipeline with `key`.
pub(crate) fn expected(key: &str) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let name = *state(loaded).entries.get(&key)?;
    Some(to_hex(&name))
}

/// The title pipeline with `key` was made, loaded or passed over under the
/// blob's name `name` (`blobs::take_last_name`). A key or name that is not
/// 32 lower-case hex digits is not kept. A name that holds this run's own
/// static sampler places (`run_own`, `super::samplers::take_run_own`) is not
/// kept either, and drops the key's entry: a later run never reads that blob,
/// and would pass the pipeline over for an older one of another name.
pub(crate) fn note(key: &str, name: Option<String>, run_own: bool) {
    let Some(loaded) = MANIFEST.get() else { return };
    let mut state = state(loaded);
    if described_into(&mut state.entries, key, name.as_deref(), run_own) {
        state.dirty = true;
    }
}

/// [`note`] in `entries`; whether that changed them.
fn described_into(entries: &mut Entries, key: &str, name: Option<&str>, run_own: bool) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, name))
}

/// Puts `key`'s `name` in `entries`; whether that changed them.
fn note_into(entries: &mut Entries, key: &str, name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, name) != Some(name)
}

/// Drops the entry of the title pipeline with `key`.
pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    let mut state = state(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

/// `verify`: whether the name the pipeline with `key` was described under
/// (`actual`) is the one the manifest has; a mismatch is counted and said.
pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>) -> bool {
    if actual == Some(expected) {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: an entry names another blob than the pipeline's (LARP_WARM_MANIFEST=verify), it is replaced"
        );
    }
    false
}

/// Writes the manifest if it changed (`blobs::save_created`): the number of
/// entries written, `None` without a manifest or a change. A failed write
/// is tried again at the next save.
pub(crate) fn flush() -> Option<io::Result<usize>> {
    let loaded = MANIFEST.get()?;
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<([u8; 16], [u8; 16])> = {
        let mut state = state(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        state.entries.iter().map(|(k, v)| (*k, *v)).collect()
    };
    let count = entries.len();
    let bytes = encode(&loaded.identity, entries);
    match write_whole(&loaded.path, &bytes) {
        Ok(()) => {
            tracing::debug!(
                entries = count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

/// [`flush`], unless the file on disk is another identity's: offline
/// preparation (`super::make::prepare_listed`) runs with less of the
/// launcher's environment than the title, and must not replace the
/// manifest the title's runs keep. `None` too when nothing was written.
pub(crate) fn flush_unless_foreign() -> Option<io::Result<usize>> {
    if MANIFEST.get()?.foreign {
        tracing::info!(
            "pipeline warm manifest: the one on disk is another identity's (the title's environment), left as it is"
        );
        return None;
    }
    flush()
}

/// The file's entries, if it is a manifest of `identity`.
fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Entries> {
    if bytes.len() < HEADER || &bytes[..MAGIC.len()] != MAGIC || bytes[MAGIC.len()..HEADER] != identity[..] {
        return None;
    }
    let mut entries = Entries::new();
    // `chunks_exact` leaves a torn last record out.
    for record in bytes[HEADER..].chunks_exact(RECORD) {
        let (key, name) = record.split_at(16);
        if let (Ok(key), Ok(name)) = (key.try_into(), name.try_into()) {
            entries.insert(key, name);
        }
    }
    Some(entries)
}

/// The file of `entries` (in sorted order, so that one content is one file).
fn encode(identity: &[u8; IDENTITY], mut entries: Vec<([u8; 16], [u8; 16])>) -> Vec<u8> {
    entries.sort_unstable();
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(identity);
    for (key, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&name);
    }
    bytes
}

/// Writes `bytes` to a temporary name beside `path`, renamed over it when
/// whole: the file under `path` is always a whole one.
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!("warm-manifest-v1.{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// 32 lower-case hex digits as 16 bytes; `None` for anything else.
fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

/// The `larp-gpu` source files that determine pipeline descriptions, root
/// signatures, descriptor/sampler heap limits, shader replacement/caching, and
/// blob names. Tested in `tests/pipeline_sources.rs` against `pipeline/` and
/// `descriptor/` files and transitive `crate::` / `super::` imports.
pub(crate) const PIPELINE_SOURCES: &[(&str, &str)] = &[
    ("bvh.rs", include_str!("../bvh.rs")),
    ("byteviews.rs", include_str!("../byteviews.rs")),
    ("descriptor.rs", include_str!("../descriptor.rs")),
    ("descriptor/host.rs", include_str!("../descriptor/host.rs")),
    ("descriptor/setnames.rs", include_str!("../descriptor/setnames.rs")),
    ("descriptor/stage.rs", include_str!("../descriptor/stage.rs")),
    ("draw.rs", include_str!("../draw.rs")),
    ("formatviews.rs", include_str!("../formatviews.rs")),
    ("halves.rs", include_str!("../halves.rs")),
    ("indirect.rs", include_str!("../indirect.rs")),
    ("nullviews.rs", include_str!("../nullviews.rs")),
    ("pipeline.rs", include_str!("../pipeline.rs")),
    ("pipeline/blobs.rs", include_str!("blobs.rs")),
    ("pipeline/catalog.rs", include_str!("catalog.rs")),
    ("pipeline/compiler_guard.rs", include_str!("compiler_guard.rs")),
    ("pipeline/created.rs", include_str!("created.rs")),
    ("pipeline/host.rs", include_str!("host.rs")),
    ("pipeline/make.rs", include_str!("make.rs")),
    ("pipeline/make/offline.rs", include_str!("make/offline.rs")),
    ("pipeline/make/prebind.rs", include_str!("make/prebind.rs")),
    ("pipeline/manifest.rs", include_str!("manifest.rs")),
    ("pipeline/samplers.rs", include_str!("samplers.rs")),
    ("primitive.rs", include_str!("../primitive.rs")),
    ("resource.rs", include_str!("../resource.rs")),
    ("retired_shaders.rs", include_str!("../retired_shaders.rs")),
    ("root.rs", include_str!("../root.rs")),
    ("rootsize.rs", include_str!("../rootsize.rs")),
    ("rt.rs", include_str!("../rt.rs")),
    ("sampler.rs", include_str!("../sampler.rs")),
    ("shader_cache.rs", include_str!("../shader_cache.rs")),
    ("shader_replace.rs", include_str!("../shader_replace.rs")),
    ("signature.rs", include_str!("../signature.rs")),
];

/// Per-hash rule tables and ray-tracing site tables in `larp-shader` omitted
/// from `larp_shader::sources()` (since `shader_cache` keys them per program),
/// included here so any rule edit invalidates warm pipeline manifests too.
const SHADER_DATA_SOURCES: &[&str] = &[
    include_str!("../../../larp-shader/src/emit/by_hash/alike.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/batched_lane_reads.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/bounded_scalar_reads.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/chosen_samplers.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/code.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/counted_views.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/defrag_scan.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/exchanged_adds.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/fog_tile_bounds.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/half_wave_lds.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/idle_lds_reads.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/lds_bytes.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/ordered_views.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/own_barriers.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/rounded_point_samples.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/rules.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/stripped_gone.rs"),
    include_str!("../../../larp-shader/src/emit/by_hash/whole.rs"),
    include_str!("../../../larp-shader/src/emit/sites/table.rs"),
];

/// What a blob's name follows from, beyond the title pipeline's key.
#[derive(Clone)]
struct Parts {
    /// The blobs' folder (adapter, driver and PIX mode, or vkd3d-proton's host).
    dir: Vec<u8>,
    /// Digest of `larp-shader` translator/data sources, `PIPELINE_SOURCES`,
    /// dependency records in `Cargo.lock`, and the `rustc` version.
    sources: [u8; 32],
    /// The build's configuration (`LARP_BUILD_CONFIG`, from `build.rs`): the
    /// active features, target and target features, profile, opt-level and a
    /// digest of the `rustc` flags. The same sources built another way can
    /// lay pipelines out otherwise.
    build_config: &'static str,
    /// The translation's settings ([`translation_settings`]); its sources
    /// are in [`Parts::sources`].
    translation: [u8; 32],
    /// The screen effects left out (`crate::shader_cache::postfx_asked`):
    /// given by the settings file, not the environment, they change the
    /// translation of the programs they strip and drop their replacements.
    postfx: Strips,
    diagnostics: bool,
    sites_counted: bool,
    /// The shader replacements (`crate::shader_replace::identity`).
    replacements: [u8; 32],
    /// Host GPU capabilities read by pipeline creation (`pipeline/host.rs`,
    /// `pipeline/make.rs`) that alter PSO descriptions or pipeline selection.
    mesh_shaders: bool,
    depth_bounds: bool,
    is_amd: bool,
    /// What the static samplers' places in a name are this run
    /// (`super::samplers::identity`): the list's, none, or this run's own.
    samplers: &'static [u8],
    /// The loaded D3D12 runtime's modules: path and bytes.
    modules: [Vec<u8>; 2],
    /// The `LARP_` and `VKD3D_` variables outside [`translation_settings`] that
    /// may change a description.
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(&self.sources);
        part(self.build_config.as_bytes());
        part(&self.translation);
        let postfx = self.postfx;
        part(&[postfx.vignette, postfx.gradient, postfx.dof, postfx.heat_haze].map(u8::from));
        part(&[u8::from(self.diagnostics)]);
        part(&[u8::from(self.sites_counted)]);
        part(&self.replacements);
        part(&[u8::from(self.mesh_shaders)]);
        part(&[u8::from(self.depth_bounds)]);
        part(&[u8::from(self.is_amd)]);
        part(self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// This run's identity, `None` (no manifest) when no host adapter is selected.
fn identity_now(dir: &Path) -> Option<[u8; IDENTITY]> {
    // Key the same active shadow variant and host capabilities as the pipeline
    // workers. Without a selected adapter there is no reliable replacement
    // identity to reuse.
    let host = crate::host::host()?;
    let parts = Parts {
        dir: dir.as_os_str().as_encoded_bytes().to_vec(),
        sources: *source_digest(),
        build_config: env!("LARP_BUILD_CONFIG"),
        translation: translation_settings(),
        // The settings file is read before the title runs (`larp_hle::settings::load`),
        // so before its first pipeline loads the manifest (`make::listed`).
        postfx: crate::shader_cache::postfx_asked(),
        diagnostics: cfg!(feature = "diagnostics"),
        sites_counted: larp_shader::emit::sites::counted(),
        replacements: crate::shader_replace::identity(),
        mesh_shaders: host.mesh_shaders(),
        depth_bounds: host.depth_bounds(),
        is_amd: host.is_amd(),
        // After the host is made: its device primes the samplers.
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        env: blob_env(std::env::vars_os()),
    };
    Some(parts.identity())
}

/// The settings a translation runs with, matching `crate::shader_cache::build`
/// with canonicalized translator switches.
fn translation_settings() -> [u8; 32] {
    translation_settings_for(larp_shader::emit::host_float_bits())
}

fn translation_settings_for(float_bits: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    feed_bytes(&mut hash, b"larp-manifest-translation-v2");
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
    // Effective host-resolved and canonicalized translation settings.
    hash.update(&[
        u8::from(larp_shader::emit::bvh_fences_enabled()),
        u8::from(larp_shader::emit::heap_first_lane_enabled()),
        u8::from(larp_shader::emit::coherent_views_enabled()),
        u8::from(larp_shader::emit::no_live_quads()),
        u8::from(larp_shader::emit::host_is_rdna2()),
    ]);
    hash.update(&float_bits.to_le_bytes());
    crate::shader_cache::hash_amd_settings(&mut hash);
    hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    if larp_shader::emit::loop_report() {
        feed_tagged(&mut hash, b"opt", b"loop_report", &[1]);
    }
    let extra_switches =
        collect_extra_switches(larp_shader::SWITCHES, |name| std::env::var_os(name));
    for (&name, value) in &extra_switches {
        feed_tagged(&mut hash, b"switch", name.as_bytes(), value.as_slice());
    }
    *hash.finalize().as_bytes()
}

/// Canonicalizes `larp_shader::SWITCHES` from `lookup`:
/// - Switches already hashed via their typed effective getters
///   (`LARP_SHADER_LOOP_LIMIT`, `LARP_SHADER_OPT`, `LARP_LOOP_REPORT`,
///   `LARP_BVH_FENCES`, `LARP_HEAP_FIRST_LANE`, `LARP_COHERENT_VIEWS`,
///   `LARP_NO_LIVE_QUADS`) are excluded here so equivalent spellings or
///   ignored defaults do not perturb the digest.
/// - Any other switch is omitted when unset (`None`), and otherwise included
///   by name and raw bytes (including present-empty `Some("")`).
fn collect_extra_switches<'a>(
    names: &[&'a str],
    mut lookup: impl FnMut(&str) -> Option<OsString>,
) -> BTreeMap<&'a str, Vec<u8>> {
    let mut extra = BTreeMap::<&'a str, Vec<u8>>::new();
    for &name in names {
        match name {
            "LARP_SHADER_LOOP_LIMIT"
            | "LARP_SHADER_OPT"
            | "LARP_LOOP_REPORT"
            | "LARP_BVH_FENCES"
            | "LARP_HEAP_FIRST_LANE"
            | "LARP_COHERENT_VIEWS"
            | "LARP_NO_LIVE_QUADS" => {}
            _ => match lookup(name) {
                Some(value) => {
                    extra.insert(name, value.as_encoded_bytes().to_vec());
                }
                None => {
                    extra.remove(name);
                }
            },
        }
    }
    extra
}

fn feed_bytes(hash: &mut blake3::Hasher, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn feed_tagged(hash: &mut blake3::Hasher, domain: &[u8], key: &[u8], value: &[u8]) {
    feed_bytes(hash, domain);
    feed_bytes(hash, key);
    feed_bytes(hash, value);
}

fn feed_normalized_lf(hash: &mut blake3::Hasher, bytes: &[u8]) {
    let crlf = bytes.windows(2).filter(|w| w == b"\r\n").count();
    hash.update(&((bytes.len() - crlf) as u64).to_le_bytes());
    let mut i = 0;
    let mut seg_start = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\r' && bytes[i + 1] == b'\n' {
            if i > seg_start {
                hash.update(&bytes[seg_start..i]);
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    if seg_start < bytes.len() {
        hash.update(&bytes[seg_start..]);
    }
}

/// Hash Cargo's generated records, ignoring only the release version of our
/// unsourced workspace packages. Keep dependency edges, registry versions,
/// checksums and source fields, including those of a registry package named larp.
fn feed_lock(hash: &mut blake3::Hasher, cargo_lock: &str) {
    let normalized = cargo_lock.replace("\r\n", "\n");
    let mut records = normalized.split("\n[[package]]\n");
    feed_bytes(hash, records.next().unwrap_or_default().as_bytes());
    for record in records {
        let local = record.split_once('\n').and_then(|(name, rest)| {
            let package = name.strip_prefix("name = \"")?.strip_suffix('"')?;
            let (version, fields) = rest.split_once('\n').unwrap_or((rest, ""));
            let workspace = package == "larp" || package.starts_with("larp-");
            let sourced = fields.lines().any(|line| {
                line.split_once('=')
                    .is_some_and(|(key, _)| key.trim() == "source")
            });
            (workspace && !sourced && version.starts_with("version = \"") && version.ends_with('"'))
                .then_some((name, fields))
        });
        if let Some((name, fields)) = local {
            hash.update(&[1]);
            feed_bytes(hash, name.as_bytes());
            feed_bytes(hash, fields.as_bytes());
        } else {
            hash.update(&[0]);
            feed_bytes(hash, record.as_bytes());
        }
    }
}

fn source_digest_from(
    rustc_version: &str,
    cargo_lock: &str,
    shader_sources: &[&str],
    pipeline_sources: &[(&str, &str)],
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    feed_bytes(&mut hash, b"larp-warm-manifest-sources-v2");
    feed_bytes(&mut hash, rustc_version.as_bytes());
    feed_lock(&mut hash, cargo_lock);
    hash.update(&(shader_sources.len() as u64).to_le_bytes());
    for src in shader_sources {
        feed_normalized_lf(&mut hash, src.as_bytes());
    }
    hash.update(&(pipeline_sources.len() as u64).to_le_bytes());
    for (path, text) in pipeline_sources {
        feed_bytes(&mut hash, path.as_bytes());
        feed_normalized_lf(&mut hash, text.as_bytes());
    }
    *hash.finalize().as_bytes()
}

fn shader_sources_for_manifest() -> Vec<&'static str> {
    larp_shader::sources()
        .iter()
        .chain(SHADER_DATA_SOURCES)
        .copied()
        .collect()
}

fn source_digest() -> &'static [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let shader_sources = shader_sources_for_manifest();
        source_digest_from(
            env!("LARP_RUSTC_VERSION"),
            include_str!("../../../../Cargo.lock"),
            &shader_sources,
            PIPELINE_SOURCES,
        )
    })
}

/// The loaded module `name`: its path and the bytes of its file, or that it
/// is not loaded.
fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated name; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    out.extend_from_slice(b": ");
    out.extend_from_slice(path.as_os_str().as_encoded_bytes());
    match module_bytes(&path) {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

/// The bytes of the file at `path`, hashed: a replaced module changes this
/// even when its size and modification time are put back.
fn module_bytes(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

/// Whether the variable `key` may change what a pipeline is described as.
fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    (key.starts_with("LARP_") || key.starts_with("VKD3D_"))
        && !RUNTIME_ONLY.contains(&key.as_str())
        && !RUNTIME_ONLY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

/// Blob-affecting variables outside the translation settings digest, sorted
/// by name and value. The translation settings digest already owns the shader
/// switches (`larp_shader::SWITCHES`).
fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| {
            affects_blobs(key)
                && !larp_shader::SWITCHES
                    .iter()
                    .any(|&name| key.eq_ignore_ascii_case(name))
        })
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> Parts {
        Parts {
            dir: b"F:/cache/pipelines/blobs".to_vec(),
            sources: [1; 32],
            build_config: "features=;target=x86_64-pc-windows-msvc;profile=release",
            translation: [2; 32],
            postfx: Strips::default(),
            diagnostics: false,
            sites_counted: false,
            replacements: [3; 32],
            mesh_shaders: false,
            depth_bounds: false,
            is_amd: false,
            samplers: b"title places",
            modules: [b"d3d12.dll: C:/w/d3d12.dll".to_vec(), b"D3D12Core.dll: not loaded".to_vec()],
            env: vec![(b"LARP_X".to_vec(), b"1".to_vec())],
        }
    }

    #[test]
    fn a_host_float_mode_changes_the_translation_identity() {
        assert_ne!(translation_settings_for(0), translation_settings_for(1));
        assert_ne!(translation_settings_for(1), translation_settings_for(0b111));
        assert_eq!(translation_settings_for(0b101), translation_settings_for(0b101));
    }

    #[test]
    fn every_part_changes_the_identity() {
        type Flip = fn(&mut Parts);
        let flips: [(&str, Flip); 21] = [
            ("dir", |p| p.dir.push(b'2')),
            ("sources", |p| p.sources[31] ^= 1),
            ("build config", |p| p.build_config = "features=diagnostics;profile=release"),
            ("translation settings", |p| p.translation[0] ^= 1),
            ("depth of field left out", |p| p.postfx.dof = true),
            ("vignette left out", |p| p.postfx.vignette = true),
            ("dark edges left out", |p| p.postfx.gradient = true),
            ("heat haze left out", |p| p.postfx.heat_haze = true),
            ("diagnostics", |p| p.diagnostics = true),
            ("sites counted", |p| p.sites_counted = true),
            ("replacements", |p| p.replacements[5] ^= 1),
            ("mesh shaders", |p| p.mesh_shaders = true),
            ("depth bounds", |p| p.depth_bounds = true),
            ("is amd", |p| p.is_amd = true),
            ("samplers refused", |p| p.samplers = b"this run's places"),
            ("samplers unordered", |p| p.samplers = b"unordered"),
            ("d3d12", |p| p.modules[0].push(b'!')),
            ("d3d12core", |p| p.modules[1] = b"D3D12Core.dll: C:/w/D3D12Core.dll".to_vec()),
            ("env value", |p| p.env[0].1 = b"2".to_vec()),
            ("env added", |p| p.env.push((b"VKD3D_CONFIG".to_vec(), b"fault".to_vec()))),
            ("env split", |p| p.env[0] = (b"LARP_X1".to_vec(), Vec::new())),
        ];
        let base = parts().identity();
        assert_eq!(base, parts().identity(), "deterministic");
        let mut seen = std::collections::HashSet::from([base]);
        for (name, flip) in flips {
            let mut p = parts();
            flip(&mut p);
            assert!(seen.insert(p.identity()), "{name} did not change the identity");
        }
    }

    #[test]
    fn the_environment_leaves_out_runtime_knobs() {
        let vars = [
            "LARP_UPLOAD_ARENA_SHARED", "LARP_UPLOAD_ARENA_AHEAD", "LARP_HEAP_GROW_ONE", "LARP_UPLOAD_HEAP_RETAIN",
            "LARP_ASYNC_RESIDENT", "LARP_MIPS_READ_POOL", "LARP_TEXTURE_ALLOC_INFO_CACHE", "LARP_TEXHEAP_FAST_SEARCH",
            "LARP_PRELOAD", "LARP_PRELOAD_FLUSH_S", "LARP_KEEP_GRAPHICS_PIPELINES", "LARP_KEEP_DRAWN_PIPELINES",
            "LARP_KEEP_WORLD_LOAD", "LARP_QUAD_PREWARM", "LARP_QUAD_VARIANT_WAIT", "LARP_PIPELINE_BLOBS_MEMORY_MB",
            "LARP_PIPELINE_WAIT_MS", "LARP_PIPELINE_HOLD_PRIORITY", "LARP_WORKER_STACK_MB", "LARP_LOG",
            "LARP_LOG_FILE", "LARP_CARD_TIMES", "LARP_WARM_MANIFEST", "LARP_HEAP_PASS_ON_SUBMIT",
            "LARP_HIDE_PIPELINE_BANNER", "LARP_GAME_LANGUAGE", "LARP_WEATHER_FIX", "LARP_VSYNC", "LARP_NO_TEARING",
            "larp_log", "PATH", "LARPX",
            "LARP_SHADER_REPLACE", "VKD3D_CONFIG", "LARP_PRELOADX", "Larp_Pipeline_Blobs",
        ];
        let env = blob_env(vars.iter().rev().map(|k| (OsString::from(k), OsString::from("v"))));
        let names: Vec<&[u8]> = env.iter().map(|(k, _)| k.as_slice()).collect();
        assert_eq!(names, [&b"LARP_PRELOADX"[..], b"LARP_SHADER_REPLACE", b"Larp_Pipeline_Blobs", b"VKD3D_CONFIG"]);
    }

    #[test]
    fn runtime_changes_reuse_entries_but_description_inputs_do_not() {
        let base = parts();
        let bytes = encode(&base.identity(), vec![(name(1), name(2))]);
        let with = |key: &str| {
            let mut changed = base.clone();
            changed.env.extend(blob_env([(OsString::from(key), OsString::from("1"))].into_iter()));
            decode(&bytes, &changed.identity())
        };
        for key in [
            "LARP_NO_TEARING", "LARP_PERF_OVERLAY", "LARP_PANEL_SCALE", "LARP_OVERLAY_THEME", "LARP_DLSS_PRESET",
            "LARP_XESS_FG", "Larp_Input_Script", "LARP_PROMPTS", "LARP_MNK_BINDINGS", "LARP_DS_TRIGGERS",
            "LARP_DS_TRIGGER_STRENGTH", "LARP_DS_TRIGGER_RUMBLE", "LARP_DS_HAPTICS", "LARP_DS_LIGHTBAR",
            "LARP_DS_TOUCHPAD", "LARP_DS_SDL", "LARP_OWNED", "LARP_DSTORAGE_CACHE_GB", "LARP_SUBRENDER_WORKERS",
            "LARP_DSTORAGE_WORKERS", "LARP_DSTORAGE_MERGE",
            "LARP_ASYNC_COMPUTE", "LARP_HOST_RAM_FLOOR_MB",
            "LARP_DATA_DIR", "LARP_TILES_AFTER_COPIES", "LARP_COMPILER_GUARD",
            "LARP_THIN_THREADS", "LARP_THIN_EARLY_PRIORITY", "LARP_THIN_LARGEST_FIRST", "LARP_THIN_TRACE_MS",
            "LARP_DRIVER_CACHE_TRIM", "LARP_KEEP_MIN_FREE_MB", "LARP_INFLATE_CACHE_MB", "LARP_INFLATE_STATS", "LARP_ARENA_KEEP",
            "LARP_RR_FRESH_FRAMES", "LARP_PSO_BIND_TRACE_US", "LARP_PSO_PREBIND", "LARP_CATALOG_MMAP",
        ] {
            let entries = with(key).unwrap_or_else(|| panic!("{key} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&name(2)));
        }
        for key in [
            "LARP_INPUT_SCRIPT_2", "LARP_DS_UNKNOWN", "LARP_MIP_BIAS", "LARP_SHADER_REPLACE", "LARP_DLSS_INT8",
            "LARP_MFG_UNLOCKER", "LARP_RT", "LARP_AMD_GLASS_PREPASS", "VKD3D_CONFIG",
        ] {
            assert!(with(key).is_none(), "{key} must stay in the identity");
        }
    }

    #[test]
    fn runtime_knobs_never_name_a_description_input() {
        let inputs = larp_shader::SWITCHES.iter().copied().chain(["LARP_SHADER_REPLACE", "LARP_PIPELINE_BLOBS"]);
        for input in inputs {
            assert!(affects_blobs(OsStr::new(input)), "{input} is left out of the identity");
            assert!(!RUNTIME_ONLY.contains(&input), "{input} is listed as runtime-only");
        }
        for knob in RUNTIME_ONLY {
            assert!(!affects_blobs(OsStr::new(knob)), "{knob}");
        }
    }

    fn name(n: u8) -> [u8; 16] {
        [n; 16]
    }

    #[test]
    fn the_file_round_trips_and_reads_safely() {
        let identity = [7u8; IDENTITY];
        let entries = vec![(name(1), name(2)), (name(3), name(4)), (name(5), name(6))];
        let bytes = encode(&identity, entries.clone());
        assert_eq!(bytes.len(), HEADER + 3 * RECORD);
        let expected: Entries = entries.iter().copied().collect();
        assert_eq!(decode(&bytes, &identity), Some(expected.clone()));
        assert_eq!(bytes, encode(&identity, entries.iter().rev().copied().collect()));

        let mut torn = bytes.clone();
        torn.extend_from_slice(&[9; RECORD - 1]);
        assert_eq!(decode(&torn, &identity), Some(expected.clone()));

        assert_eq!(decode(&bytes, &[8u8; IDENTITY]), None);
        let mut magic = bytes.clone();
        magic[0] ^= 1;
        assert_eq!(decode(&magic, &identity), None);
        assert_eq!(decode(&bytes[..HEADER - 1], &identity), None);
        assert_eq!(decode(&bytes[..HEADER], &identity), Some(Entries::new()));

        let mut twice = bytes.clone();
        twice.extend_from_slice(&name(3));
        twice.extend_from_slice(&name(9));
        assert_eq!(decode(&twice, &identity).unwrap().get(&name(3)), Some(&name(9)));

        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-manifest-test-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(FILE);
        write_whole(&path, &bytes).unwrap();
        write_whole(&path, &twice).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), twice);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_32_hex_digit_keys_and_names_are_kept() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        assert_eq!(hex16(key).map(|b| to_hex(&b)).as_deref(), Some(key));
        let mut entries = Entries::new();
        assert!(note_into(&mut entries, key, name));
        assert!(!note_into(&mut entries, key, name), "the same entry is no change");
        for bad in [
            "",
            "abc",
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            "0123456789ABCDEF0123456789abcdef",
            "0123456789abcdef0123456789abcdeg",
        ] {
            assert_eq!(hex16(bad), None, "{bad:?}");
            assert!(!note_into(&mut entries, bad, name));
            assert!(!note_into(&mut entries, key, bad));
        }
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn a_name_of_this_runs_own_is_never_kept_and_drops_the_entry() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        let later = "00112233445566778899aabbccddeeff";
        let mut entries = Entries::new();
        assert!(!described_into(&mut entries, key, Some(name), true));
        assert!(described_into(&mut entries, key, Some(name), false));
        assert!(!described_into(&mut entries, key, None, false));
        assert!(described_into(&mut entries, key, Some(later), true));
        assert!(entries.is_empty());
    }

    #[test]
    fn the_decision_passes_over_only_a_listed_blob_only_pipeline_on_disk() {
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            for warming in [false, true] {
                for listed in [false, true] {
                    for on_disk in [false, true] {
                        let expected = match (mode, warming && listed && on_disk) {
                            (Mode::On, true) => Warm::Skip,
                            (Mode::Verify, true) => Warm::Verify,
                            _ => Warm::Normal,
                        };
                        assert_eq!(warm_decision(mode, warming, listed, on_disk), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn the_switch_reads_off_verify_and_on() {
        let mode = |value: Option<&str>| parse_mode(value.map(OsStr::new));
        for off in ["0", "off", "OFF", " false ", "no", "No", "0\r"] {
            assert_eq!(mode(Some(off)), Mode::Off, "{off:?}");
        }
        assert_eq!(mode(Some("verify")), Mode::Verify);
        assert_eq!(mode(Some(" Verify")), Mode::Verify);
        for on in [None, Some("1"), Some(""), Some(" "), Some("on"), Some("TRUE"), Some("yes")] {
            assert_eq!(mode(on), Mode::On, "{on:?}");
        }
        for bogus in ["2", "disabled", "verify-all", "\"0\""] {
            assert_eq!(mode(Some(bogus)), Mode::On, "{bogus:?}");
        }
    }

    #[test]
    fn source_digest_is_deterministic_and_non_zero() {
        let a = *source_digest();
        let b = *source_digest();
        assert_eq!(a, b);
        assert_ne!(a, [0; 32]);
    }

    #[test]
    fn source_digest_normalizes_crlf_to_lf() {
        let mut h_lf = blake3::Hasher::new();
        let mut h_crlf = blake3::Hasher::new();
        feed_normalized_lf(&mut h_lf, b"fn f() {\n    let x = 1;\n}\n");
        feed_normalized_lf(&mut h_crlf, b"fn f() {\r\n    let x = 1;\r\n}\r\n");
        assert_eq!(h_lf.finalize().as_bytes(), h_crlf.finalize().as_bytes());
    }

    #[test]
    fn build_config_changes_the_identity() {
        let configs = [
            "features=;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=;rustflags=0",
            "features=diagnostics;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=;rustflags=0",
            "features=;target=x86_64-unknown-linux-gnu;profile=release;opt-level=3;target-features=;rustflags=0",
            "features=;target=x86_64-pc-windows-msvc;profile=debug;opt-level=0;target-features=;rustflags=0",
            "features=;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=avx2;rustflags=0",
            "features=;target=x86_64-pc-windows-msvc;profile=release;opt-level=3;target-features=;rustflags=1",
        ];
        let mut seen = std::collections::HashSet::new();
        for config in configs {
            let mut p = parts();
            p.build_config = config;
            assert!(seen.insert(p.identity()), "{config} shares an identity");
        }
        let own = env!("LARP_BUILD_CONFIG");
        for key in [
            "features=",
            ";target=",
            ";profile=",
            ";opt-level=",
            ";target-features=",
            ";rustflags=",
        ] {
            assert!(own.contains(key), "`LARP_BUILD_CONFIG` lacks {key}: {own}");
        }
        assert!(!own.contains(";target=;"), "`LARP_BUILD_CONFIG` has no target: {own}");
        let features_seg = own
            .strip_prefix("features=")
            .and_then(|s| s.split(';').next())
            .unwrap_or("");
        assert_eq!(
            features_seg.split(',').any(|f| f == "diagnostics"),
            cfg!(feature = "diagnostics"),
            "`LARP_BUILD_CONFIG` features follow the build's: {own}"
        );
    }

    #[test]
    fn rustc_version_is_captured() {
        let ver = env!("LARP_RUSTC_VERSION");
        assert!(!ver.is_empty());
        assert_ne!(ver, "unknown");
    }

    #[test]
    fn translation_keys_do_not_repeat_raw_shader_switches() {
        for &name in larp_shader::SWITCHES {
            for key in [name.to_owned(), name.to_ascii_lowercase()] {
                assert!(blob_env([(key.into(), "1".into())].into_iter()).is_empty(), "{name}");
            }
            let unrelated = format!("{name}_OTHER");
            assert_eq!(blob_env([(unrelated.into(), "1".into())].into_iter()).len(), 1);
        }
    }

    #[test]
    fn extra_switches_canonicalize_and_omit_unset_values() {
        let names = [
            "LARP_SHADER_OPT",
            "LARP_SHADER_LOOP_LIMIT",
            "LARP_LOOP_REPORT",
            "LARP_BVH_FENCES",
            "LARP_HEAP_FIRST_LANE",
            "LARP_COHERENT_VIEWS",
            "LARP_NO_LIVE_QUADS",
            "LARP_MESH_EDGE_FLAGS",
            "LARP_PLAIN_INTS",
            "LARP_F16_NATIVE",
        ];
        let extra = collect_extra_switches(&names, |name| match name {
            "LARP_SHADER_OPT" | "LARP_BVH_FENCES" => Some(OsString::from("1")),
            "LARP_MESH_EDGE_FLAGS" => Some(OsString::from("1")),
            "LARP_PLAIN_INTS" => Some(OsString::from("")),
            _ => None,
        });
        assert_eq!(extra.len(), 2);
        assert_eq!(extra.get("LARP_MESH_EDGE_FLAGS").map(Vec::as_slice), Some(&b"1"[..]));
        assert_eq!(extra.get("LARP_PLAIN_INTS").map(Vec::as_slice), Some(&b""[..]));
        assert!(!extra.contains_key("LARP_SHADER_OPT"));
        assert!(!extra.contains_key("LARP_BVH_FENCES"));
        assert!(!extra.contains_key("LARP_F16_NATIVE"));
    }

    #[test]
    fn translation_keys_keep_the_manifest_after_a_workspace_version_bump() {
        let old_lock = "version = 4\n\n[[package]]\nname = \"larp-gpu\"\nversion = \"0.1.0\"\n";
        let new_lock = old_lock.replace("0.1.0", "0.1.1");
        let make_parts = |lock: &str| {
            let mut identity = parts();
            identity.sources = source_digest_from("rustc", lock, &[], &[]);
            identity
        };
        let old = make_parts(old_lock);
        let new = make_parts(&new_lock);
        let stored = encode(&old.identity(), vec![(name(1), name(2))]);
        assert_eq!(
            decode(&stored, &new.identity()).and_then(|entries| entries.get(&name(1)).copied()),
            Some(name(2))
        );
        assert_eq!(make_parts(&new_lock.replace('\n', "\r\n")).identity(), old.identity());

        let registry = format!("{old_lock}source = \"registry+https://example.invalid\"\n");
        let registry_upgrade = registry.replace("0.1.0", "0.1.1");
        assert_ne!(make_parts(&registry).identity(), make_parts(&registry_upgrade).identity());
    }

    #[test]
    fn source_digest_boundary_preserves_unrelated_rebuilds_and_invalidates_included_inputs() {
        // (a) `source_digest()` hashes the exact live build inputs through `source_digest_from`.
        let live_shader_sources = shader_sources_for_manifest();
        let live_digest = source_digest_from(
            env!("LARP_RUSTC_VERSION"),
            include_str!("../../../../Cargo.lock"),
            &live_shader_sources,
            PIPELINE_SOURCES,
        );
        assert_eq!(live_digest, *source_digest());

        // `PIPELINE_SOURCES` only tracks `larp-gpu` modules, never `larp-hle` or other crates.
        for &(path, _) in PIPELINE_SOURCES {
            assert!(!path.contains("larp-hle"), "unexpected non-gpu path: {path}");
            assert!(!path.starts_with("../"), "unexpected out-of-crate path: {path}");
            assert!(path.ends_with(".rs"), "expected rust source path: {path}");
        }

        // (b) An unrelated rebuild (e.g. an HLE/audio/input-only change) leaves all
        // included digest inputs untouched, keeping `Parts::identity()` and the manifest.
        let rustc_version = "rustc 1.88.0 (000000000 2025-01-01)";
        let cargo_lock = "version = 4\n[[package]]\nname = \"larp-gpu\"\nversion = \"0.1.0\"\n";
        let shader_sources = ["fn emit_a() {}\n", "fn emit_b() {}\n"];
        let pipeline_sources = [
            ("pipeline/host.rs", "fn host() {}\n"),
            ("pipeline/catalog.rs", "fn catalog() {}\n"),
        ];

        let base_digest = source_digest_from(
            rustc_version,
            cargo_lock,
            &shader_sources,
            &pipeline_sources,
        );
        let mut base = parts();
        base.sources = base_digest;
        let bytes = encode(&base.identity(), vec![(name(1), name(2)), (name(3), name(4))]);

        let rebuilt_digest = source_digest_from(
            rustc_version,
            cargo_lock,
            &shader_sources,
            &pipeline_sources,
        );
        assert_eq!(rebuilt_digest, base_digest);
        let mut rebuilt = base.clone();
        rebuilt.sources = rebuilt_digest;
        assert_eq!(rebuilt.identity(), base.identity());
        let decoded = decode(&bytes, &rebuilt.identity())
            .expect("unrelated rebuild invalidated the warm manifest");
        assert_eq!(decoded.get(&name(1)), Some(&name(2)));
        assert_eq!(decoded.get(&name(3)), Some(&name(4)));

        // (c) Mutating any included input changes both the digest and `Parts::identity()`
        // and invalidates the encoded warm manifest.
        let cases: [(&str, [u8; 32]); 9] = [
            (
                "rustc_version",
                source_digest_from(
                    "rustc 1.89.0 (111111111 2025-02-01)",
                    cargo_lock,
                    &shader_sources,
                    &pipeline_sources,
                ),
            ),
            (
                "cargo_lock",
                source_digest_from(
                    rustc_version,
                    "version = 4\n[[package]]\nname = \"larp-gpu\"\nversion = \"0.1.0\"\ndependencies = [\n \"blake3\",\n]\n",
                    &shader_sources,
                    &pipeline_sources,
                ),
            ),
            (
                "shader_sources content",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &["fn emit_a() { let _ = 1; }\n", "fn emit_b() {}\n"],
                    &pipeline_sources,
                ),
            ),
            (
                "shader_sources added",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &["fn emit_a() {}\n", "fn emit_b() {}\n", "fn emit_c() {}\n"],
                    &pipeline_sources,
                ),
            ),
            (
                "shader_sources removed",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &["fn emit_a() {}\n"],
                    &pipeline_sources,
                ),
            ),
            (
                "pipeline_sources path",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[
                        ("pipeline/host_alt.rs", "fn host() {}\n"),
                        ("pipeline/catalog.rs", "fn catalog() {}\n"),
                    ],
                ),
            ),
            (
                "pipeline_sources content",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[
                        ("pipeline/host.rs", "fn host() {}\n"),
                        ("pipeline/catalog.rs", "fn catalog() { let _ = 1; }\n"),
                    ],
                ),
            ),
            (
                "pipeline_sources added",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[
                        ("pipeline/host.rs", "fn host() {}\n"),
                        ("pipeline/catalog.rs", "fn catalog() {}\n"),
                        ("pipeline/extra.rs", "fn extra() {}\n"),
                    ],
                ),
            ),
            (
                "pipeline_sources removed",
                source_digest_from(
                    rustc_version,
                    cargo_lock,
                    &shader_sources,
                    &[("pipeline/host.rs", "fn host() {}\n")],
                ),
            ),
        ];

        let mut seen_digests = std::collections::HashSet::from([base_digest]);
        let mut seen_identities = std::collections::HashSet::from([base.identity()]);
        for (label, changed_digest) in cases {
            assert_ne!(changed_digest, base_digest, "{label} did not change source_digest_from");
            assert!(seen_digests.insert(changed_digest), "{label} collided on source_digest_from");
            let mut changed = base.clone();
            changed.sources = changed_digest;
            let changed_identity = changed.identity();
            assert_ne!(changed_identity, base.identity(), "{label} did not change identity");
            assert!(seen_identities.insert(changed_identity), "{label} collided on identity");
            assert!(
                decode(&bytes, &changed_identity).is_none(),
                "{label} failed to invalidate the warm manifest"
            );
        }
    }
}
