//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

#[cfg(test)]
mod cache_hardware;

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Builds or consumes data in the title's culling chain.
    cull: bool,
    /// Byte length of the console container (kept even after shedding).
    container_len: usize,
    /// Console shader container; shed after translation once persisted in
    /// `created-shaders.bin` ([`shed_dxil`]) and reloaded on demand via
    /// [`Self::container_bytes`]. `Arc<Vec<u8>>` keeps zero-copy handoff from replay.
    container: Mutex<Option<Arc<Vec<u8>>>>,
    /// Cached [`Shader::is_builder_spilled`] result (#1700).
    builder_spilled: OnceLock<bool>,
    /// First use by the pipeline workers, one bit each for the regular
    /// program and the pixel program with a quad mask. Updated under QUEUE.
    compile_started: std::sync::atomic::AtomicU8,
    translated: OnceLock<Option<Translated>>,
    /// Pure translation without `shader_replace`, made only if D3D12 refuses a
    /// pipeline that used a shader replacement.
    unreplaced: OnceLock<Option<Translated>>,
    /// Quad-mask variant of [`Self::unreplaced`], made only if D3D12 refuses a
    /// quad-mask pipeline whose pixel stage was replaced (`larpcity/larp d490b4bc53`).
    unreplaced_quad: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

type UnpromotedSlot = OnceLock<Option<Translated>>;
type UnpromotedMap = HashMap<(&'static str, bool), HashMap<Box<str>, Box<UnpromotedSlot>>>;
/// Side table for unpromoted (`lean`) translations, keyed by `(stage, quad)` and
/// shader hash prefix (`Box<str>` so lookups borrow `&str` without cloning `hash`).
/// Entries are never removed, and `Box` keeps each `OnceLock` address stable across
/// `HashMap` growth/rehashing.
static UNPROMOTED: Mutex<Option<UnpromotedMap>> = Mutex::new(None);

fn unpromoted_slot(hash: &str, stage: &'static str, quad: bool) -> &'static UnpromotedSlot {
    let mut guard = UNPROMOTED.lock().unwrap_or_else(|e| e.into_inner());
    let inner = guard
        .get_or_insert_with(HashMap::new)
        .entry((stage, quad))
        .or_default();
    let slot_ptr: *const UnpromotedSlot = if let Some(slot) = inner.get(hash) {
        std::ptr::from_ref(&**slot)
    } else {
        let slot = inner
            .entry(Box::<str>::from(hash))
            .or_insert_with(|| Box::new(OnceLock::new()));
        std::ptr::from_ref(&**slot)
    };
    // SAFETY: `UNPROMOTED` is an append-only `static` map whose entries are never
    // removed or overwritten, and each `OnceLock` lives in an owned heap `Box`
    // whose pointee address stays fixed across `HashMap` rehashes.
    unsafe { &*slot_ptr }
}

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
// Translated DXIL and persisted console containers may be shed after warmup (shed_dxil).

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// Whether translated DXIL blobs are shed once warmup finishes (default on;
/// `LARP_SHED_DXIL=0` disables). Ported from DarlingLucia `03ad2d8`.
fn shed_dxil_enabled_from(val: Option<&str>) -> bool {
    !val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}
fn shed_dxil_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| shed_dxil_enabled_from(std::env::var("LARP_SHED_DXIL").ok().as_deref()))
}
/// Late pipelines can translate again if the entry disappeared after shedding.
fn reload_dxil(container: &[u8], quad: bool) -> Option<Arc<[u8]>> {
    let reloaded = if quad {
        crate::shader_cache::host_shader_quad_masked(container)
    } else {
        crate::shader_cache::host_shader(container)
    };
    match reloaded {
        Ok(host) => Some(Arc::from(host.dxil)),
        Err(e) => {
            tracing::warn!(error = %e, quad, "shader: shed DXIL could not be reloaded from shader cache");
            None
        }
    }
}
fn reload_dxil_unpromoted(container: &[u8], quad: bool) -> Option<Arc<[u8]>> {
    let reloaded = if quad {
        crate::shader_cache::host_shader_quad_unpromoted(container)
    } else {
        crate::shader_cache::host_shader_unpromoted(container)
    };
    match reloaded {
        Ok(host) => Some(Arc::from(host.dxil)),
        Err(e) => {
            tracing::warn!(error = %e, quad, "shader: shed unpromoted DXIL could not be reloaded from shader cache");
            None
        }
    }
}
static UNSHED_PENDING: AtomicBool = AtomicBool::new(false);
static LAST_PERSIST_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Default)]
struct UnshedQueue {
    /// Lookup from `(stage, hash prefix)` to live `Shader` for O(1) dirty enqueue.
    by_prefix: HashMap<(&'static str, Box<str>), std::sync::Weak<Shader>>,
    /// Shaders needing DXIL or container shedding on the next drain.
    shaders: Vec<Arc<Shader>>,
    /// Newly populated unpromoted translation slots needing shedding.
    unpromoted: Vec<(&'static str, Box<str>, bool, &'static UnpromotedSlot)>,
    /// Entries whose `shed_misses` hit `MAX_SHED_MISSES`; retried once when
    /// `shader_cache::persist_epoch()` advances after a cache write succeeds.
    pinned_shaders: Vec<Arc<Shader>>,
    pinned_unpromoted: Vec<(&'static str, Box<str>, bool, &'static UnpromotedSlot)>,
    last_persist_epoch: u64,
}

static UNSHED: Mutex<Option<UnshedQueue>> = Mutex::new(None);

fn register_unshed_shader(shader: &Arc<Shader>) {
    let mut guard = UNSHED.lock().unwrap_or_else(|e| e.into_inner());
    let q = guard.get_or_insert_with(UnshedQueue::default);
    q.by_prefix.insert((shader.stage, Box::<str>::from(shader.hash.as_str())), Arc::downgrade(shader));
    q.shaders.push(Arc::clone(shader));
    UNSHED_PENDING.store(true, Ordering::Release);
}

fn queue_unshed_shader(stage: &'static str, hash: &str) {
    let mut guard = UNSHED.lock().unwrap_or_else(|e| e.into_inner());
    let q = guard.get_or_insert_with(UnshedQueue::default);
    if let Some(shader) = q.by_prefix.get(&(stage, Box::<str>::from(hash))).and_then(std::sync::Weak::upgrade) {
        q.shaders.push(shader);
        UNSHED_PENDING.store(true, Ordering::Release);
    }
}

fn queue_unshed_unpromoted(stage: &'static str, hash: &str, quad: bool, slot: &'static UnpromotedSlot) {
    let mut guard = UNSHED.lock().unwrap_or_else(|e| e.into_inner());
    let q = guard.get_or_insert_with(UnshedQueue::default);
    q.unpromoted.push((stage, Box::<str>::from(hash), quad, slot));
    UNSHED_PENDING.store(true, Ordering::Release);
}

pub(super) fn has_unshed() -> bool {
    if !shed_dxil_enabled() {
        return false;
    }
    UNSHED_PENDING.load(Ordering::Acquire)
        || crate::shader_cache::persist_epoch() != LAST_PERSIST_EPOCH.load(Ordering::Acquire)
}

/// Drops translated DXIL bytecodes (including replaced and unpromoted slots)
/// and persisted console containers once a batch drains, keeping binding
/// metadata resident. Walks only dirty entries queued in [`UNSHED`] instead of
/// scanning all of `SHADERS`/`UNPROMOTED`.
pub(crate) fn shed_dxil() {
    if !shed_dxil_enabled()
        || (KEPT[2].load(Ordering::Relaxed) == 0 && KEPT[0].load(Ordering::Relaxed) == 0)
    {
        return;
    }
    let cur_epoch = crate::shader_cache::persist_epoch();
    let (snapshot, unpromoted_raw, resolved_unpromoted) = {
        let mut guard = UNSHED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(q) = guard.as_mut() else {
            return;
        };
        if cur_epoch != q.last_persist_epoch {
            q.last_persist_epoch = cur_epoch;
            LAST_PERSIST_EPOCH.store(cur_epoch, Ordering::Release);
            for s in q.pinned_shaders.drain(..) {
                s.reset_shed_misses();
                q.shaders.push(s);
            }
            for item in q.pinned_unpromoted.drain(..) {
                if let Some(t) = item.3.get().and_then(Option::as_ref) {
                    t.shed_misses.store(0, Ordering::Relaxed);
                }
                q.unpromoted.push(item);
            }
        }
        let shaders = std::mem::take(&mut q.shaders);
        let unpromoted = std::mem::take(&mut q.unpromoted);
        let resolved: Vec<Option<Arc<Shader>>> = unpromoted
            .iter()
            .map(|(stage, hash, _, _)| q.by_prefix.get(&(*stage, hash.clone())).and_then(std::sync::Weak::upgrade))
            .collect();
        UNSHED_PENDING.store(false, Ordering::Release);
        (shaders, unpromoted, resolved)
    };
    if snapshot.is_empty() && unpromoted_raw.is_empty() {
        return;
    }
    let cache_open = crate::shader_cache::disk_open();
    let mut retry_shaders: Vec<Arc<Shader>> = Vec::new();
    let mut pinned_shaders: Vec<Arc<Shader>> = Vec::new();
    let mut retry_unpromoted = Vec::new();
    let mut pinned_unpromoted = Vec::new();
    let mut count = 0u64;
    let mut freed = 0u64;
    for s in &snapshot {
        let mut container_for_shader: Option<Arc<Vec<u8>>> = None;
        let mut fetched = false;
        let mut get_container = || -> Option<Arc<Vec<u8>>> {
            if !fetched {
                fetched = true;
                container_for_shader = s.container_bytes();
            }
            container_for_shader.clone()
        };
        for quad in [false, true] {
            if let Some(bytes) = s.shed_dxil_if_safe_lazy(quad, cache_open, &mut get_container) {
                count += 1;
                freed += bytes;
            }
        }
        if let Some(bytes) = s.shed_unreplaced_if_safe_lazy(cache_open, &mut get_container) {
            count += 1;
            freed += bytes;
        }
    }
    for ((stage, hash, quad, slot), shader_opt) in unpromoted_raw.into_iter().zip(resolved_unpromoted) {
        if !cache_open {
            retry_unpromoted.push((stage, hash, quad, slot));
            continue;
        }
        let Some(t) = slot.get().and_then(Option::as_ref) else {
            continue;
        };
        if !t.has_dxil() {
            continue;
        }
        if !t.needs_shed_probe(true) {
            pinned_unpromoted.push((stage, hash, quad, slot));
            continue;
        }
        let Some(s) = shader_opt else {
            continue;
        };
        let Some(container) = s.container_bytes() else {
            retry_unpromoted.push((stage, hash, quad, slot));
            continue;
        };
        if let Some(bytes) = shed_slot(
            slot,
            &hash,
            stage,
            quad,
            &mut |q, expected| crate::shader_cache::has_cached_dxil(&container, q, true, expected),
            &|_, _| None,
        ) {
            count += 1;
            freed += bytes;
        } else if t.has_dxil() {
            if t.shed_misses.load(Ordering::Relaxed) >= MAX_SHED_MISSES {
                pinned_unpromoted.push((stage, hash, quad, slot));
            } else {
                retry_unpromoted.push((stage, hash, quad, slot));
            }
        }
    }
    let mut shed_containers = 0u64;
    let mut freed_containers = 0u64;
    if KEPT[0].load(Ordering::Relaxed) > 0 {
        created::with_persisted_shaders(|persisted| {
            for s in &snapshot {
                if let Some(bytes) = s.shed_container_if_safe_with(true, persisted) {
                    shed_containers += 1;
                    freed_containers += bytes;
                }
            }
        });
    }
    for s in snapshot {
        if s.has_retryable_dxil(cache_open) {
            retry_shaders.push(s);
        } else if s.has_pinned_dxil(cache_open) {
            pinned_shaders.push(s);
        }
    }
    if !retry_shaders.is_empty()
        || !retry_unpromoted.is_empty()
        || !pinned_shaders.is_empty()
        || !pinned_unpromoted.is_empty()
    {
        let mut guard = UNSHED.lock().unwrap_or_else(|e| e.into_inner());
        let q = guard.get_or_insert_with(UnshedQueue::default);
        let has_retry = !retry_shaders.is_empty() || !retry_unpromoted.is_empty();
        q.shaders.extend(retry_shaders);
        q.unpromoted.extend(retry_unpromoted);
        q.pinned_shaders.extend(pinned_shaders);
        q.pinned_unpromoted.extend(pinned_unpromoted);
        if has_retry {
            UNSHED_PENDING.store(true, Ordering::Release);
        }
    }
    if count > 0 {
        tracing::info!(
            count,
            freed_mb = format_args!("{:.1}", freed as f64 / (1024.0 * 1024.0)),
            "shader translations: shed DXIL blobs after warmup (reloaded from shader cache on demand)"
        );
    }
    if shed_containers > 0 {
        tracing::info!(
            count = shed_containers,
            freed_mb = format_args!("{:.1}", freed_containers as f64 / (1024.0 * 1024.0)),
            "shader containers: shed persisted console containers after warmup (reloaded from created-shaders.bin on demand)"
        );
    }
}
/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shared_shader(stage, blake3::hash(bytes), Cow::Borrowed(bytes))
}

/// Replay has already hashed the full container when indexing the file.
fn shared_shader(stage: &'static str, full: blake3::Hash, bytes: Cow<'_, [u8]>) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    match shaders.get_or_insert_with(HashMap::new).entry(*full.as_bytes()) {
        // On a hit the guard drops before the unused replay bytes are freed.
        Entry::Occupied(entry) => Arc::clone(entry.get()),
        Entry::Vacant(entry) => {
            let len = bytes.len();
            if len > 0 {
                KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                KEPT[1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let shader = Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                cull: crate::cullfirst::on() && crate::cullfirst::of_container(stage, &bytes),
                container_len: len,
                container: Mutex::new((len > 0).then(|| Arc::new(bytes.into_owned()))),
                builder_spilled: OnceLock::new(),
                translated: OnceLock::new(),
                compile_started: Default::default(),
                unreplaced: OnceLock::new(),
                unreplaced_quad: OnceLock::new(),
                quad: OnceLock::new(),
            });
            entry.insert(Arc::clone(&shader));
            drop(shaders);
            if len > 0 {
                register_unshed_shader(&shader);
            }
            shader
        }
    }
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// Consecutive failed persistence checks for [`shed_dxil`]; sits in the
    /// existing padding after `replaced` (0 extra bytes).
    shed_misses: std::sync::atomic::AtomicU8,
    /// Host DXIL bytecode; shed after warmup ([`shed_dxil`]) and reloaded from the on-disk shader cache on demand.
    dxil: Mutex<Option<Arc<[u8]>>>,
    plan: OnceLock<Arc<host::Plan>>,
}

/// Cap consecutive failed shedding probes so a missing or mismatched disk
/// entry stops re-reading `created-shaders.bin` and the shader cache on every
/// gameplay drain, while still retrying once after a transient I/O failure.
const MAX_SHED_MISSES: u8 = 2;

impl Translated {
    /// Moves `host.dxil` into the sheddable slot and records its bytes in `KEPT`.
    fn store_dxil(&mut self) {
        let bytes: Arc<[u8]> = Arc::from(std::mem::take(&mut self.host.dxil));
        let len = bytes.len() as u64;
        *self.dxil.lock().unwrap_or_else(|e| e.into_inner()) = Some(bytes);
        KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        KEPT[3].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
    }
    fn has_dxil(&self) -> bool {
        self.dxil.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }
    fn needs_shed_probe(&self, cache_open: bool) -> bool {
        (self.replaced || cache_open)
            && self.shed_misses.load(Ordering::Relaxed) < MAX_SHED_MISSES
            && self.has_dxil()
    }
    /// Returns the shared binding plan computed once for this translation.
    pub(crate) fn plan(&self) -> Arc<host::Plan> {
        Arc::clone(self.plan.get_or_init(|| Arc::new(host::Plan::of(self))))
    }
}

impl Shader {
    fn reset_shed_misses(&self) {
        for slot in [&self.translated, &self.unreplaced, &self.quad] {
            if let Some(t) = slot.get().and_then(Option::as_ref) {
                t.shed_misses.store(0, Ordering::Relaxed);
            }
        }
    }
    fn has_retryable_dxil(&self, cache_open: bool) -> bool {
        self.container_len > 0
            && [&self.translated, &self.unreplaced, &self.quad]
                .into_iter()
                .any(|slot| slot.get().and_then(Option::as_ref).is_some_and(|t| t.needs_shed_probe(cache_open)))
    }
    fn has_pinned_dxil(&self, cache_open: bool) -> bool {
        self.container_len > 0
            && [&self.translated, &self.unreplaced, &self.quad]
                .into_iter()
                .any(|slot| {
                    slot.get().and_then(Option::as_ref).is_some_and(|t| {
                        (t.replaced || cache_open)
                            && t.has_dxil()
                            && t.shed_misses.load(Ordering::Relaxed) >= MAX_SHED_MISSES
                    })
                })
    }
    /// In-memory snapshot of the console container, without touching disk.
    pub(super) fn held_container(&self) -> Option<Arc<Vec<u8>>> {
        self.container.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Console container bytes: held buffer, or reloaded from `created-shaders.bin`
    /// once shed (without re-pinning).
    pub(super) fn container_bytes(&self) -> Option<Arc<Vec<u8>>> {
        self.container_bytes_with(&created::read_shader_container)
    }

    fn container_bytes_with(&self, reload: &dyn Fn(&str) -> Option<Vec<u8>>) -> Option<Arc<Vec<u8>>> {
        if self.container_len == 0 {
            return None;
        }
        if let Some(bytes) = self.held_container() {
            return Some(bytes);
        }
        reload(&self.hash).map(Arc::new)
    }

    fn shed_container_if_safe_with(
        &self,
        enabled: bool,
        persisted: &dyn Fn(&str) -> bool,
    ) -> Option<u64> {
        if !enabled || self.container_len == 0 || self.translated.get().is_none() {
            return None;
        }
        if self.container.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            return None;
        }
        if !persisted(&self.hash) {
            return None;
        }
        let taken = self.container.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        let len = taken.len() as u64;
        drop(taken);
        KEPT[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        KEPT[1].fetch_sub(len, std::sync::atomic::Ordering::Relaxed);
        Some(len)
    }

    /// Returns whether this compute shader has a spilled user-data table
    /// (console ray-tracing structure builder), caching the result (#1700).
    pub(crate) fn is_builder_spilled(&self) -> bool {
        *self.builder_spilled.get_or_init(|| {
            use larp_shader::{Container, FourCC};
            if self.stage != "compute" {
                return false;
            }
            let Some(bytes) = self.container_bytes() else {
                return false;
            };
            let Ok(c) = Container::parse(&bytes) else {
                return false;
            };
            c.part(FourCC::DXIL)
                .and_then(|part| larp_shader::native_programs(part.data).ok())
                .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
        })
    }

    /// Host DXIL for pipeline creation: held buffer, or reloaded from the shader cache once shed (without re-pinning). `fallback` mirrors `host::translation`'s unreplaced fallback selection.
    pub(crate) fn dxil_bytes(&self, quad: bool, fallback: bool) -> Option<Arc<[u8]>> {
        self.dxil_bytes_with_replace(quad, fallback, &reload_dxil, &crate::shader_replace::bytes)
    }
    /// Like [`Self::dxil_bytes`], also selecting the unpromoted (`lean`) translation when
    /// requested by the 64-DWORD root-signature budget guard.
    pub(crate) fn dxil_bytes_for(&self, quad: bool, fallback: bool, lean: bool) -> Option<Arc<[u8]>> {
        if lean {
            let t = self.unpromoted_translated(quad)?;
            if let Some(bytes) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                return Some(Arc::clone(bytes));
            }
            let container = self.container_bytes()?;
            return reload_dxil_unpromoted(&container, quad);
        }
        self.dxil_bytes(quad, fallback)
    }
    #[cfg(test)]
    fn dxil_bytes_with(&self, quad: bool, fallback: bool, reload: &dyn Fn(&[u8], bool) -> Option<Arc<[u8]>>) -> Option<Arc<[u8]>> {
        self.dxil_bytes_with_replace(quad, fallback, reload, &|_, _| None)
    }
    fn dxil_bytes_with_replace(
        &self,
        quad: bool,
        fallback: bool,
        reload: &dyn Fn(&[u8], bool) -> Option<Arc<[u8]>>,
        reload_replace: &dyn Fn(&str, &str) -> Option<Arc<[u8]>>,
    ) -> Option<Arc<[u8]>> {
        let t = if fallback && self.translated().is_some_and(|t| t.replaced) {
            self.translate_unreplaced(quad)?
        } else if quad {
            self.quad_translated()?
        } else {
            self.translated()?
        };
        if let Some(bytes) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return Some(Arc::clone(bytes));
        }
        if t.replaced {
            return reload_replace(&self.hash, self.stage);
        }
        let container = self.container_bytes()?;
        reload(&container, quad)
    }
    /// Sheds held DXIL when safely reloadable; returns bytes freed.
    #[cfg(test)]
    pub(crate) fn shed_dxil_if_safe(&self, quad: bool) -> Option<u64> {
        let mut container = self.held_container();
        let mut fetched = container.is_some();
        self.shed_dxil_if_safe_lazy(quad, crate::shader_cache::disk_open(), &mut || {
            if !fetched {
                fetched = true;
                container = self.container_bytes();
            }
            container.clone()
        })
    }
    fn shed_dxil_if_safe_lazy(
        &self,
        quad: bool,
        cache_open: bool,
        get_container: &mut dyn FnMut() -> Option<Arc<Vec<u8>>>,
    ) -> Option<u64> {
        if !shed_dxil_enabled() || self.container_len == 0 {
            return None;
        }
        let slot = if quad { &self.quad } else { &self.translated };
        if !slot
            .get()
            .and_then(Option::as_ref)
            .is_some_and(|t| t.needs_shed_probe(cache_open))
        {
            return None;
        }
        shed_slot(
            slot,
            &self.hash,
            self.stage,
            quad,
            &mut |q, expected| {
                get_container()
                    .is_some_and(|c| crate::shader_cache::has_cached_dxil(&c, q, false, expected))
            },
            &crate::shader_replace::bytes,
        )
    }
    #[cfg(test)]
    fn shed_dxil_if_safe_with(
        &self,
        quad: bool,
        enabled: bool,
        probe: &dyn Fn(&[u8], bool) -> Option<Vec<u8>>,
    ) -> Option<u64> {
        self.shed_dxil_if_safe_with_replace(quad, enabled, probe, &|_, _| None)
    }
    #[cfg(test)]
    fn shed_dxil_if_safe_with_replace(
        &self,
        quad: bool,
        enabled: bool,
        probe: &dyn Fn(&[u8], bool) -> Option<Vec<u8>>,
        replace_probe: &dyn Fn(&str, &str) -> Option<Arc<[u8]>>,
    ) -> Option<u64> {
        self.shed_dxil_if_safe_with_replace_probe(
            quad,
            enabled,
            &|container, q, expected| probe(container, q).as_deref() == Some(expected),
            replace_probe,
        )
    }
    #[cfg(test)]
    fn shed_dxil_if_safe_with_replace_probe(
        &self,
        quad: bool,
        enabled: bool,
        probe: &dyn Fn(&[u8], bool, &[u8]) -> bool,
        replace_probe: &dyn Fn(&str, &str) -> Option<Arc<[u8]>>,
    ) -> Option<u64> {
        if !enabled || self.container_len == 0 {
            return None;
        }
        let slot = if quad { &self.quad } else { &self.translated };
        if !slot.get().and_then(Option::as_ref).is_some_and(Translated::has_dxil) {
            return None;
        }
        shed_slot(
            slot,
            &self.hash,
            self.stage,
            quad,
            &mut |q, expected| self.container_bytes().is_some_and(|c| probe(&c, q, expected)),
            replace_probe,
        )
    }
    fn shed_unreplaced_if_safe_lazy(
        &self,
        cache_open: bool,
        get_container: &mut dyn FnMut() -> Option<Arc<Vec<u8>>>,
    ) -> Option<u64> {
        if !shed_dxil_enabled() || !cache_open || self.container_len == 0 {
            return None;
        }
        if !self
            .unreplaced
            .get()
            .and_then(Option::as_ref)
            .is_some_and(|t| t.needs_shed_probe(true))
        {
            return None;
        }
        shed_slot(
            &self.unreplaced,
            &self.hash,
            self.stage,
            false,
            &mut |q, expected| {
                get_container()
                    .is_some_and(|c| crate::shader_cache::has_cached_dxil(&c, q, false, expected))
            },
            &|_, _| None,
        )
    }
    #[cfg(test)]
    fn shed_unreplaced_if_safe_with(
        &self,
        enabled: bool,
        probe: &dyn Fn(&[u8], bool) -> Option<Vec<u8>>,
    ) -> Option<u64> {
        self.shed_unreplaced_if_safe_with_probe(
            enabled,
            &|container, q, expected| probe(container, q).as_deref() == Some(expected),
        )
    }
    #[cfg(test)]
    fn shed_unreplaced_if_safe_with_probe(
        &self,
        enabled: bool,
        probe: &dyn Fn(&[u8], bool, &[u8]) -> bool,
    ) -> Option<u64> {
        if !enabled || self.container_len == 0 {
            return None;
        }
        shed_slot(
            &self.unreplaced,
            &self.hash,
            self.stage,
            false,
            &mut |q, expected| self.container_bytes().is_some_and(|c| probe(&c, q, expected)),
            &|_, _| None,
        )
    }
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    #[inline(always)]
    pub(crate) fn translated(&self) -> Option<&Translated> {
        if let Some(t) = self.translated.get() {
            return t.as_ref();
        }
        self.translated_slow()
    }

    #[cold]
    #[inline(never)]
    fn translated_slow(&self) -> Option<&Translated> {
        timed(
            &self.translated,
            || {
                let Some(container) = self.container_bytes() else {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        "shader: console container unavailable for translation"
                    );
                    return None;
                };
                let spill_cell = (self.stage == "compute").then_some(&self.builder_spilled);
                let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                let unpromoted = crate::shader_cache::replacement_abi(&container, &self.hash, Some(self.stage));
                let mut done = translate(&container, false, unpromoted, spill_cell);
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(&container, &self.hash, Some(self.stage), spill_cell)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("LARP_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &*container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        match replace(&container, &self.hash, self.stage, &mut t.host, without) {
                            Ok(replaced) => t.replaced = replaced,
                            Err(e) => done = Err(e),
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &mut done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    t.store_dxil();
                    queue_unshed_shader(self.stage, &self.hash);
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = larp_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = larp_shader::emit::live_quad_kills(&container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in larp_shader::emit::lane_reads(&container).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok()
            },
        )
    }

    /// Pure translation of the console container without `shader_replace`,
    /// used only as a fallback if D3D12 refuses a pipeline built with a
    /// replaced shader (e.g. an incompatible third-party shader pack).
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn unreplaced_translated(&self) -> Option<&Translated> {
        self.translate_unreplaced(false)
    }

    /// Pure translation without `shader_replace` for either the regular or
    /// quad-mask variant, cached lazily per shader (`larpcity/larp d490b4bc53`).
    #[inline(always)]
    pub(crate) fn translate_unreplaced(&self, quad: bool) -> Option<&Translated> {
        let cell = if quad { &self.unreplaced_quad } else { &self.unreplaced };
        if let Some(t) = cell.get() {
            return t.as_ref();
        }
        self.translate_unreplaced_slow(cell, quad)
    }

    #[cold]
    #[inline(never)]
    fn translate_unreplaced_slow<'a>(
        &self,
        cell: &'a OnceLock<Option<Translated>>,
        quad: bool,
    ) -> Option<&'a Translated> {
        timed(cell, || {
            let container = self.container_bytes()?;
            let spill_cell = (self.stage == "compute").then_some(&self.builder_spilled);
            let zone = larp_tracy::zone!(
                "shader translation (unreplaced fallback)",
                "{} {} quad={quad}",
                self.stage,
                self.hash
            );
            let done = translate(&container, quad, false, spill_cell);
            drop(zone);
            match done {
                Ok(mut t) => {
                    t.store_dxil();
                    queue_unshed_shader(self.stage, &self.hash);
                    Some(t)
                },
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        quad,
                        error = %e,
                        "shader: unreplaced fallback does not translate"
                    );
                    None
                }
            }
        })
    }

    /// The translation with no binding promoted out of its tables
    /// (`larp_shader::emit::with_promote_cbvs_disabled`) and no replacement:
    /// the stage's smallest set of root parameters. Stored in a side table so
    /// `struct Shader`'s layout stays unchanged across parallel workers.
    #[inline(always)]
    pub(crate) fn unpromoted_translated(&self, quad: bool) -> Option<&Translated> {
        if self.container_len == 0 {
            return self.translated();
        }
        let slot = unpromoted_slot(&self.hash, self.stage, quad);
        if let Some(t) = slot.get() {
            return t.as_ref();
        }
        self.unpromoted_translated_slow(slot, quad)
    }

    #[cold]
    #[inline(never)]
    fn unpromoted_translated_slow(
        &self,
        slot: &'static UnpromotedSlot,
        quad: bool,
    ) -> Option<&'static Translated> {
        timed(slot, || {
            let container = self.container_bytes()?;
            let spill_cell = (self.stage == "compute").then_some(&self.builder_spilled);
            let zone = larp_tracy::zone!(
                "shader translation (unpromoted fallback)",
                "{} {}",
                self.stage,
                self.hash
            );
            let done = translate(&container, quad, true, spill_cell);
            drop(zone);
            match done {
                Ok(mut t) => {
                    t.store_dxil();
                    queue_unshed_unpromoted(self.stage, &self.hash, quad, slot);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: unpromoted fallback does not translate"
                    );
                    None
                }
            }
        })
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    #[inline(always)]
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        if let Some(t) = self.quad.get() {
            return t.as_ref();
        }
        self.quad_translated_slow()
    }

    #[cold]
    #[inline(never)]
    fn quad_translated_slow(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.translated()?.replaced {
                    if self.stage == "pixel" {
                        tracing::warn!(
                            hash = %self.hash,
                            "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                             mask are drawn whole"
                        );
                    }
                    return None;
                }
                let container = self.container_bytes()?;
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&container, true, false, None);
                drop(zone);
                match done {
                    Ok(mut t) => {
                        t.store_dxil();
                        queue_unshed_shader(self.stage, &self.hash);
                        let first = depth_first(&container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }
}

/// Only a matching persisted variant (disk shader cache, or `shader_replace`
/// for replaced shaders) can justify dropping the held bytes.
fn shed_slot(
    slot: &OnceLock<Option<Translated>>,
    hash: &str,
    stage: &'static str,
    quad: bool,
    probe: &mut dyn FnMut(bool, &[u8]) -> bool,
    replace_probe: &dyn Fn(&str, &str) -> Option<Arc<[u8]>>,
) -> Option<u64> {
    let t = slot.get()?.as_ref()?;
    let held = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    let persisted = if t.replaced {
        replace_probe(hash, stage).is_some_and(|b| b.as_ref() == held.as_ref())
    } else {
        probe(quad, &held)
    };
    if !persisted {
        let _ = t.shed_misses.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |n| n.checked_add(1),
        );
        return None;
    }
    let mut guard = t.dxil.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.as_ref().is_some_and(|current| Arc::ptr_eq(current, &held)) {
        return None;
    }
    let taken = guard.take()?;
    drop(guard);
    t.shed_misses.store(0, Ordering::Relaxed);
    let len = taken.len() as u64;
    KEPT[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    KEPT[3].fetch_sub(len, std::sync::atomic::Ordering::Relaxed);
    Some(len)
}
/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing. When `fallback` is set, builds
/// its input signature from `first`'s unreplaced translation.
pub(crate) fn quad_mask_stage(first: &Shader, fallback: bool) -> Option<Arc<Shader>> {
    let first_dxil = first.dxil_bytes(false, fallback)?;
    let mut host = match larp_shader::emit::quad_mask_ps(&first_dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let dxil = Arc::from(std::mem::take(&mut host.dxil));
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        shed_misses: std::sync::atomic::AtomicU8::new(0),
        dxil: Mutex::new(Some(dxil)),
        plan: OnceLock::new(),
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask{}", first.hash, if fallback { "-fallback" } else { "" }),
        cull: false,
        container_len: 0,
        container: Mutex::new(None),
        builder_spilled: OnceLock::new(),
        translated,
        compile_started: Default::default(),
        unreplaced: OnceLock::new(),
        unreplaced_quad: OnceLock::new(),
        quad: OnceLock::new(),
    }))
}

/// Select the same DXIL for offline pipeline checks and gameplay. A translation
/// that omits a screen effect must stay in use. For example, restoring the
/// gradient in the composite alone produces blocks the size of the exposure
/// grid. An interface-only replacement has no translation to strip or fall
/// back to, so it must actually supply code.
fn replace(
    container: &[u8],
    hash: &str,
    stage: &str,
    host: &mut larp_shader::emit::HostShader,
    without: bool,
) -> Result<bool, String> {
    let stripped = !without && crate::shader_cache::postfx_strips(container).any();
    if stripped && crate::shader_replace::has(hash, stage) {
        tracing::info!(
            stage,
            hash,
            "shader replacement not used: screen effects are left out of this program, \
             its replacement has them; the translation without them is used"
        );
    }
    select_replacement(without, stripped, || crate::shader_replace::apply(hash, stage, host).is_some())
}

fn select_replacement(
    without: bool,
    stripped: bool,
    apply: impl FnOnce() -> bool,
) -> Result<bool, String> {
    if !without && stripped {
        return Ok(false);
    }
    let replaced = apply();
    if without && !replaced {
        return Err("it does not translate, and its replacement was refused".to_owned());
    }
    Ok(replaced)
}

#[test]
fn offline_and_gameplay_share_replacement_and_fallback_rules() {
    assert!(!select_replacement(false, true, || panic!("stripped")).unwrap());
    assert!(select_replacement(false, false, || true).unwrap());
    assert!(!select_replacement(false, false, || false).unwrap());
    assert!(select_replacement(true, true, || true).unwrap());
    assert!(select_replacement(true, false, || false).is_err());
    let err = shader_for_preparation(b"not a container", "0000000000000000", Err("raw".into()));
    assert!(matches!(err, Err(e) if e == "raw"));
}

/// Use the discovered container hash and the owned result from
/// [`crate::shader_cache::warm_container`]. The raw disk entry stays reusable
/// when a replacement is updated, removed or rejected.
pub fn shader_for_preparation(
    container: &[u8],
    hash: &str,
    translated: Result<larp_shader::emit::HostShader, String>,
) -> Result<larp_shader::emit::HostShader, String> {
    let (mut host, without) = match translated {
        Ok(host) => (host, false),
        Err(e) => (untranslated(container, hash, None, None).ok_or(e)?.host, true),
    };
    if let Some(stage) = crate::shader_replace::stage_name(host.stage) {
        replace(container, hash, stage, &mut host, without)?;
    }
    Ok(host)
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(
    container: &[u8],
    hash: &str,
    stage: Option<&str>,
    builder_spilled: Option<&OnceLock<bool>>,
) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    if let Some(cell) = builder_spilled {
        let _ = cell.set(programs.iter().any(larp_shader::spill::is_spilled));
    }
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let stage = stage.or_else(|| crate::shader_replace::stage_name(native.stage))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
fn translate(
    container: &[u8],
    quad_masked: bool,
    unpromoted: bool,
    builder_spilled: Option<&OnceLock<bool>>,
) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    if let Some(cell) = builder_spilled {
        let _ = cell.set(programs.iter().any(larp_shader::spill::is_spilled));
    }
    let host = if quad_masked && unpromoted {
        crate::shader_cache::host_shader_quad_unpromoted(container)?
    } else if quad_masked {
        crate::shader_cache::host_shader_quad_masked(container)?
    } else if unpromoted {
        crate::shader_cache::host_shader_unpromoted(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    Ok(native_half(host, programs))
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(host: larp_shader::emit::HostShader, programs: Vec<larp_shader::NativeProgram>) -> Translated {
    use larp_shader::HwStage;
    let (mut stores, mut stores_by_address, mut stores_images) = if programs.is_empty() {
        (true, true, true)
    } else {
        (false, false, false)
    };
    for program in &programs {
        if stores && stores_by_address && stores_images {
            break;
        }
        let (s, a, i) = store_flags(program);
        stores |= s;
        stores_by_address |= a;
        stores_images |= i;
    }
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated { host, used, stores, stores_by_address, stores_images, threads, replaced: false, shed_misses: std::sync::atomic::AtomicU8::new(0), dxil: Mutex::new(None), plan: OnceLock::new() }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    let [shader] = shaders else { return false };
    shader.is_builder_spilled()
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Classifies a console program's store capabilities in a single GFX10 decode pass (#1700):
/// `(stores, stores_by_address, stores_images)`. Unknown/undecodable programs or indirect
/// jumps fail closed (`true`). Scratch stores never count as buffer or address stores.
fn store_flags(program: &larp_shader::NativeProgram) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true, true);
    };
    let (mut stores, mut by_address, mut images) = (false, false, false);
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => {
                if name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")) {
                    stores = true;
                }
            }
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                if name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")) {
                    stores = true;
                    by_address = true;
                }
            }
            Encoding::Mimg => {
                if name.is_none_or(|n| n.contains("store") || n.contains("atomic")) {
                    images = true;
                }
            }
            Encoding::Sop1 => {
                if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    stores = true;
                    by_address = true;
                }
            }
            _ => {}
        }
        if stores && by_address && images {
            break;
        }
    }
    (stores, by_address, images)
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
    /// Pure DoF composite overlay (`456f02b52910aabc` `PS_CompositeIndirectDrawBlend`)
    /// when `depth_of_field = off`: skipped completely without compiling or drawing.
    dof_noop: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    use std::sync::atomic::Ordering::Relaxed;

    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    // Shared by recording workers. Only first use needs an exclusive cache
    // line. A racing first bind must still elect exactly one logger.
    if p.bound.load(Relaxed) || p.bound.swap(true, Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container_len, hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Non-blocking peek of a title pipeline's host pipeline for read-only draw
/// probes so they never queue or trigger a pipeline wait before `prepare`.
pub(crate) fn peek_host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::peek(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() || shaders.iter().any(|shader| shader.cull) {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

/// Pixel shader hash for `PS_CompositeIndirectDrawBlend` (DoF bicubic B-spline composite).
const DOF_COMPOSITE_PS: &str = "456f02b52910aabc";
/// Vertex shader hash for `VS_TileGridDefaultPass` (8x8 pixel tile grid, DoF composite).
const DOF_TILE_GRID_VS: &str = "e732a8b4bea4c0dd";

fn shader_has_stores(shader: &Shader) -> bool {
    if matches!(shader.hash.as_str(), DOF_TILE_GRID_VS | DOF_COMPOSITE_PS) {
        return false;
    }
    if let Some(Some(t)) = shader.translated.get() {
        return t.stores || t.stores_by_address || t.stores_images;
    }
    let Some(bytes) = shader.container_bytes() else {
        return true;
    };
    let Ok(c) = larp_shader::Container::parse(&bytes) else {
        return true;
    };
    let Some(dxil) = c.part(larp_shader::FourCC::DXIL) else {
        return true;
    };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else {
        return true;
    };
    programs.iter().any(|p| {
        let (s, a, i) = store_flags(p);
        s || a || i
    })
}

pub(crate) fn is_dof_noop_shaders_with(
    shaders: &[Arc<Shader>],
    graphics: Option<&host::GraphicsState>,
    dof_stripped: bool,
) -> bool {
    if !dof_stripped {
        return false;
    }
    let [a, b] = shaders else {
        return false;
    };
    let (vs, ps) = match (a.stage, b.stage) {
        ("vertex", "pixel") => (a, b),
        ("pixel", "vertex") => (b, a),
        _ => return false,
    };
    if ps.hash != DOF_COMPOSITE_PS {
        return false;
    }
    graphics.is_some_and(host::GraphicsState::is_alpha_noop_overlay) && !shader_has_stores(vs)
}

/// Whether `shaders` + `graphics` form a pure DoF composite overlay that is a
/// strict no-op when `depth_of_field = off`.
pub(crate) fn is_dof_noop_shaders(
    shaders: &[Arc<Shader>],
    graphics: Option<&host::GraphicsState>,
) -> bool {
    is_dof_noop_shaders_with(shaders, graphics, crate::shader_cache::depth_of_field_stripped())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// Whether `this` is a DoF composite overlay made a strict no-op by `depth_of_field = off`.
pub(crate) fn is_dof_noop(this: This) -> bool {
    let skip = !this.is_null() && pipeline(this).dof_noop;
    if skip {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                ps = DOF_COMPOSITE_PS,
                "depth_of_field = off: skipping PS_CompositeIndirectDrawBlend DoF composite pass"
            );
        });
    }
    skip
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let builder = of_builder(&shaders);
    let dof_noop = is_dof_noop_shaders(&shaders, graphics.as_deref());
    let host = make::Pending::new(shaders.clone(), graphics);
    // The structure builder's and DoF-disabled no-op composite pipelines are
    // never made; every other is queued for the workers now, and listed for
    // the next start.
    let host = if builder || dof_noop || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        dof_noop,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8 (may be unaligned; larp #5473).
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        // SAFETY: a whole subobject of this kind, `size` bytes, lies at `at`.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), size);
            }
        }
        at += size;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
mod created;
pub(crate) mod host;
pub(crate) mod samplers;
pub(crate) mod make;
mod manifest;
mod pso_pack;

pub use blobs::making_on_this_thread;
pub use host::compiler_guard::with_offline_shader;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`larp_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

// Set once, before title code starts, only for builds with a verified loading
// barrier. An unknown build or a failed hook retains the original menu hold.
static PHASE_WAIT_INSTALLED: AtomicBool = AtomicBool::new(false);

pub fn render_phase_wait_installed() {
    PHASE_WAIT_INSTALLED.store(true, Ordering::Release);
}

fn gate_menu_input(startup: bool, phase_wait_installed: bool) -> bool {
    startup && !phase_wait_installed
}

/// All keyboard, controller and mouse paths consult the same gate. Background
/// compilation still uses its full startup worker pool until the queue drains.
pub fn holding_input() -> bool {
    gate_menu_input(make::startup_active(), PHASE_WAIT_INSTALLED.load(Ordering::Acquire))
}

pub(crate) fn startup_active() -> bool {
    make::startup_active()
}

pub(crate) use make::{
    avail_memory_headroom, drawn_preload_floor, evict_cold_psos, recovering_preloads,
    resample_drawn_preloads,
};
pub use make::with_render_phase_preloads;

#[test]
fn only_a_working_render_phase_barrier_allows_input_during_startup() {
    assert!(gate_menu_input(true, false));
    assert!(!gate_menu_input(true, true));
    for installed in [false, true] {
        assert!(!gate_menu_input(false, installed));
    }
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// How many of `max` threads compiling host pipelines may compile at once
/// with the available commit and physical memory (`make::effective_compile_slots`):
/// for an offline warm of the cache, by the same line a run's bulk
/// compile is throttled at.
pub fn compile_slots(max: usize) -> usize {
    compile_budget(max).0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryLimit {
    Commit,
    Ram,
}

impl MemoryLimit {
    fn tighter((commit, ram): (u64, u64)) -> Self {
        if commit < ram { Self::Commit } else { Self::Ram }
    }
}

/// Report the constraint from the same Windows sample used for admission.
pub fn compile_budget(max: usize) -> (usize, Option<MemoryLimit>) {
    budget_for(max, make::avail_memory_headroom())
}

fn budget_for(max: usize, sample: Option<(u64, u64)>) -> (usize, Option<MemoryLimit>) {
    let slots = make::effective_compile_slots(max, sample.map(|(c, p)| c.min(p)));
    (slots, sample.filter(|_| slots < max).map(MemoryLimit::tighter))
}

#[test]
fn offline_limit_only_reports_reduced_parallelism() {
    let low = Some((1917 << 20, 6527 << 20));
    assert_eq!(budget_for(8, low), (2, Some(MemoryLimit::Commit)));
    assert_eq!(budget_for(8, Some((8192 << 20, 800 << 20))), (1, Some(MemoryLimit::Ram)));
    assert_eq!(budget_for(2, low), (2, None));
    assert_eq!(budget_for(8, None), (8, None));
}

/// Graphics shader hashes worth a host pipeline check in balanced offline
/// preparation. No history is normal on the first run. Shader translation
/// and the actual in-game pipeline cache are independent of this hint.
pub fn drawn_shaders_to_prepare() -> std::collections::HashSet<String> {
    let drawn = created::drawn();
    if drawn.is_empty() {
        return Default::default();
    }
    // Hardware driver blobs cannot cover WARP validation. Retain the
    // draw list without probing a hardware adapter for a manifest.
    let hardware = !crate::shader_cache::offline_warp();
    if hardware {
        manifest::load();
    }
    // Take the union of shaders from *uncovered* draws. A shared shader is
    // still useful if even one of its previously used pipelines is missing.
    let mut needed = std::collections::HashSet::new();
    for item in created::list() {
        let key = item.key();
        if !created::hex16(&key).is_some_and(|k| drawn.contains(&k)) {
            continue;
        }
        if hardware && manifest::mode() == manifest::Mode::On
            && let Some(name) = manifest::expected(&key)
            && blobs::valid_payload(&name)
        {
            continue;
        }
        needed.extend(item.shaders.into_iter().map(|(_, hash)| hash));
    }
    needed
}

pub(crate) use make::set_glass_safe_device;

/// Whether to omit the glass prepass for this program hash (16 hex digits)
/// under the same AMD driver policy used during live pipeline creation.
pub fn left_out_on_amd(hash: &str) -> bool {
    make::left_out_on_amd(hash)
}

/// Shader translation and pipeline creation can share a deferred list
/// worker's stack (#481). Reserve 8 MiB by default, or 64 MiB on Wine
/// for vkd3d's DXIL-to-SPIR-V compiler (PR #204). An explicit zero in
/// LARP_WORKER_STACK_MB leaves the stack size to Rust.
pub fn worker_builder() -> std::thread::Builder {
    let builder = std::thread::Builder::new();
    let mb = worker_stack_mb(crate::host::on_wine(), std::env::var("LARP_WORKER_STACK_MB").ok().as_deref());
    if mb == 0 { builder } else { builder.stack_size(mb << 20) }
}

fn worker_stack_mb(wine: bool, asked: Option<&str>) -> usize {
    asked.and_then(|s| s.trim().parse().ok()).unwrap_or(if wine { 64 } else { 8 }).min(1024)
}

#[test]
fn worker_stack_defaults_for_native_and_wine() {
    for asked in [None, Some(""), Some("invalid"), Some("-1")] {
        assert_eq!(worker_stack_mb(false, asked), 8);
        assert_eq!(worker_stack_mb(true, asked), 64);
    }
}

#[test]
fn worker_stack_override_preserves_zero_and_caps_large_requests() {
    for wine in [false, true] {
        assert_eq!(worker_stack_mb(wine, Some("0")), 0);
        assert_eq!(worker_stack_mb(wine, Some("1")), 1);
        assert_eq!(worker_stack_mb(wine, Some(" 32 ")), 32);
        assert_eq!(worker_stack_mb(wine, Some("4096")), 1024);
    }
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`larp_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`larp_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`larp_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}
#[cfg(test)]
mod shed_tests {
    use super::*;
    // Each fixture changes the same process-wide retained blob and byte counts.
    // Keep the store/shed/cleanup sequences from overlapping the counter assertions.
    static DXIL_FIXTURES: Mutex<()> = Mutex::new(());

    // Ported from DarlingLucia 03ad2d8 (LARP_SHED_DXIL).
    fn host_shader(dxil: Vec<u8>) -> larp_shader::emit::HostShader {
        larp_shader::emit::HostShader {
            stage: larp_shader::HwStage::Ps,
            dxil,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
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
    fn translated(dxil: Vec<u8>, replaced: bool) -> Translated {
        let mut t = Translated { host: host_shader(dxil), used: Vec::new(), stores: false, stores_by_address: false, stores_images: false, threads: None, replaced, shed_misses: std::sync::atomic::AtomicU8::new(0), dxil: Mutex::new(None), plan: OnceLock::new() };
        t.store_dxil();
        t
    }
    fn shader(stage: &'static str, container: &[u8], normal: Option<Translated>, quad: Option<Translated>) -> Shader {
        let translated = OnceLock::new();
        let _ = translated.set(normal);
        let quad_lock = OnceLock::new();
        let _ = quad_lock.set(quad);
        Shader { stage, hash: "0123456789abcdef".to_owned(), cull: false, container_len: container.len(), container: Mutex::new((!container.is_empty()).then(|| Arc::new(container.to_vec()))), builder_spilled: OnceLock::new(), translated, compile_started: Default::default(), unreplaced: OnceLock::new(), unreplaced_quad: OnceLock::new(), quad: quad_lock }
    }
    fn rebalance(t: &Translated) {
        if let Some(bytes) = t.dxil.lock().unwrap().take() {
            KEPT[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[3].fetch_sub(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[test]
    fn shed_dxil_flag_parser_defaults_on_and_accepts_off_values() {
        assert!(shed_dxil_enabled_from(None));
        assert!(shed_dxil_enabled_from(Some("1")));
        assert!(shed_dxil_enabled_from(Some("true")));
        assert!(!shed_dxil_enabled_from(Some("0")));
        assert!(!shed_dxil_enabled_from(Some("off")));
        assert!(!shed_dxil_enabled_from(Some(" FALSE ")));
    }
    #[test]
    fn store_dxil_moves_host_dxil_into_sheddable_slot() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let mut t = Translated { host: host_shader(vec![1, 2, 3, 4]), used: Vec::new(), stores: false, stores_by_address: false, stores_images: false, threads: None, replaced: false, shed_misses: std::sync::atomic::AtomicU8::new(0), dxil: Mutex::new(None), plan: OnceLock::new() };
        let before = kept();
        t.store_dxil();
        assert!(t.host.dxil.is_empty());
        assert_eq!(t.dxil.lock().unwrap().as_deref(), Some(&[1u8, 2, 3, 4][..]));
        let after = kept();
        assert!(after[2] > before[2]);
        assert!(after[3] >= before[3] + 4);
        rebalance(&t);
    }
    #[test]
    fn shed_and_reload_round_trip_normal_and_quad_masked() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let s = shader("pixel", b"fake-container-normal", Some(translated(vec![1, 2, 3, 4], false)), None);
        let reload = |_: &[u8], quad: bool| {
            assert!(!quad);
            Some(Arc::from(&[1u8, 2, 3, 4][..]))
        };
        let probe = |_: &[u8], quad: bool| {
            assert!(!quad);
            Some(vec![1, 2, 3, 4])
        };
        assert_eq!(s.shed_dxil_if_safe_with(false, true, &probe), Some(4));
        assert_eq!(s.held_container().unwrap().as_slice(), b"fake-container-normal", "shed_dxil must not shed container");
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_none());
        assert_eq!(s.dxil_bytes_with(false, false, &reload).as_deref(), Some(&[1u8, 2, 3, 4][..]));
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_none(), "reload must not re-pin");
        let q = shader("pixel", b"fake-container-quad", None, Some(translated(vec![5, 6, 7], false)));
        let reload_q = |_: &[u8], quad: bool| {
            assert!(quad);
            Some(Arc::from(&[5u8, 6, 7][..]))
        };
        let probe_q = |_: &[u8], quad: bool| {
            assert!(quad);
            Some(vec![5, 6, 7])
        };
        assert_eq!(q.shed_dxil_if_safe_with(true, true, &probe_q), Some(3));
        assert_eq!(q.held_container().unwrap().as_slice(), b"fake-container-quad", "shed_dxil must not shed container");
        assert_eq!(q.dxil_bytes_with(true, false, &reload_q).as_deref(), Some(&[5u8, 6, 7][..]));
        assert!(q.quad_translated().unwrap().dxil.lock().unwrap().is_none(), "reload must not re-pin");
    }
    #[test]
    fn shed_dxil_opt_out_replaced_and_unpersisted_are_not_shed() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let probe = |_: &[u8], _: bool| Some(vec![1u8, 2]);
        let s = shader("pixel", b"fake-container-optout", Some(translated(vec![1, 2], false)), None);
        assert_eq!(s.shed_dxil_if_safe_with(false, false, &probe), None);
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_some());
        rebalance(s.translated().unwrap());
        let r = shader("pixel", b"fake-container-replaced", Some(translated(vec![1, 2], true)), None);
        assert_eq!(r.shed_dxil_if_safe_with(false, true, &probe), None);
        assert!(r.translated().unwrap().dxil.lock().unwrap().is_some());
        rebalance(r.translated().unwrap());
        let u = shader("pixel", b"fake-container-unpersisted", Some(translated(vec![9, 9], false)), None);
        assert_eq!(u.shed_dxil_if_safe_with(false, true, &probe), None);
        assert!(u.translated().unwrap().dxil.lock().unwrap().is_some());
        rebalance(u.translated().unwrap());
    }

    #[test]
    fn missing_disk_entries_keep_normal_quad_and_unreplaced_dxil() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let s = shader(
            "pixel",
            b"missing",
            Some(translated(vec![1], false)),
            Some(translated(vec![2], false)),
        );
        let missing = |_: &[u8], _: bool| None;
        let unexpected = |_: &[u8], _: bool| -> Option<Arc<[u8]>> {
            panic!("resident bytes should avoid gameplay reload")
        };
        for (quad, expected) in [(false, 1u8), (true, 2)] {
            assert_eq!(s.shed_dxil_if_safe_with(quad, true, &missing), None);
            assert_eq!(s.dxil_bytes_with(quad, false, &unexpected).unwrap().as_ref(), &[expected]);
        }
        rebalance(s.translated().unwrap());
        rebalance(s.quad_translated().unwrap());

        let r = shader("pixel", b"fallback", Some(translated(vec![3], true)), None);
        assert!(r.unreplaced.set(Some(translated(vec![4], false))).is_ok());
        assert_eq!(r.shed_unreplaced_if_safe_with(true, &missing), None);
        assert_eq!(r.dxil_bytes_with(false, true, &unexpected).unwrap().as_ref(), &[4]);
        let persisted = |container: &[u8], quad: bool| {
            assert_eq!(container, b"fallback");
            assert!(!quad);
            Some(vec![4])
        };
        assert_eq!(r.shed_unreplaced_if_safe_with(true, &persisted), Some(1));
        rebalance(r.translated().unwrap());
    }

    #[test]
    fn replaced_dxil_sheds_and_reloads_only_when_replacement_matches() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let s = shader("pixel", b"fake-container-replaced-match", Some(translated(vec![3, 4, 5], true)), None);
        let probe = |_: &[u8], _: bool| -> Option<Vec<u8>> { panic!("replaced shader must not probe disk cache") };
        let reload = |_: &[u8], _: bool| -> Option<Arc<[u8]>> { panic!("replaced shader must not reload disk cache") };
        let wrong_replace = |_: &str, _: &str| Some(Arc::from(&[9u8, 9, 9][..]));
        assert_eq!(s.shed_dxil_if_safe_with_replace(false, true, &probe, &wrong_replace), None);
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_some());
        let ok_replace = |hash: &str, stage: &str| {
            assert_eq!(hash, "0123456789abcdef");
            assert_eq!(stage, "pixel");
            Some(Arc::from(&[3u8, 4, 5][..]))
        };
        assert_eq!(s.shed_dxil_if_safe_with_replace(false, true, &probe, &ok_replace), Some(3));
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_none());
        assert_eq!(
            s.dxil_bytes_with_replace(false, false, &reload, &ok_replace).as_deref(),
            Some(&[3u8, 4, 5][..])
        );
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_none(), "reload must not re-pin");
    }

    #[test]
    fn shed_container_round_trip_and_guards() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let body = b"persisted-console-container".to_vec();
        let len = body.len() as u64;

        // Untranslated shader must keep its container even if persisted.
        let untrans = Shader {
            stage: "pixel",
            hash: "0123456789abcdef".to_owned(),
            cull: false,
            container_len: body.len(),
            container: Mutex::new(Some(Arc::new(body.clone()))),
            builder_spilled: OnceLock::new(),
            translated: OnceLock::new(),
            compile_started: Default::default(),
            unreplaced: OnceLock::new(),
            unreplaced_quad: OnceLock::new(),
            quad: OnceLock::new(),
        };
        assert_eq!(untrans.shed_container_if_safe_with(true, &|_| true), None);
        assert!(untrans.held_container().is_some());

        // Translated shader respects enabled flag and persistence check.
        let s = shader("pixel", &body, Some(translated(vec![1, 2], false)), None);
        KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        KEPT[1].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
        let before = kept();
        assert_eq!(s.shed_container_if_safe_with(false, &|_| true), None);
        assert_eq!(s.shed_container_if_safe_with(true, &|_| false), None);
        assert!(s.held_container().is_some());

        // Once translated and persisted, shedding drops the buffer and updates KEPT.
        assert_eq!(s.shed_container_if_safe_with(true, &|h| h == "0123456789abcdef"), Some(len));
        let after = kept();
        assert_eq!(after[0], before[0] - 1);
        assert_eq!(after[1], before[1] - len);
        assert!(s.held_container().is_none());
        assert_eq!(s.shed_container_if_safe_with(true, &|_| true), None);

        // Reload returns the persisted bytes without re-pinning.
        let reloaded = s.container_bytes_with(&|h| {
            assert_eq!(h, "0123456789abcdef");
            Some(body.clone())
        });
        assert_eq!(reloaded.as_deref().map(Vec::as_slice), Some(body.as_slice()));
        assert!(s.held_container().is_none(), "container reload must not re-pin");

        rebalance(s.translated().unwrap());
    }

    #[test]
    fn dof_composite_noop_skips_only_when_dof_off_and_blend_overlay_safe() {
        let make_shader = |stage: &'static str, hash: &str, stores: Option<bool>| {
            let translated_slot = OnceLock::new();
            if let Some(s) = stores {
                let mut t = translated(vec![1], false);
                t.stores = s;
                let _ = translated_slot.set(Some(t));
            }
            Arc::new(Shader {
                stage,
                hash: hash.to_owned(),
                cull: false,
                container_len: 0,
                container: Mutex::new(None),
                builder_spilled: OnceLock::new(),
                translated: translated_slot,
                compile_started: Default::default(),
                unreplaced: OnceLock::new(),
                unreplaced_quad: OnceLock::new(),
                quad: OnceLock::new(),
            })
        };

        let vs_tile = make_shader("vertex", DOF_TILE_GRID_VS, None);
        let ps_dof = make_shader("pixel", DOF_COMPOSITE_PS, None);
        let ps_other = make_shader("pixel", "7c649c422f6208e4", None);
        let g_blend = host::GraphicsState::test_alpha_overlay(true);
        let g_opaque = host::GraphicsState::test_alpha_overlay(false);

        let pair = [Arc::clone(&vs_tile), Arc::clone(&ps_dof)];
        // depth_of_field = on -> must never skip.
        assert!(!is_dof_noop_shaders_with(&pair, Some(&g_blend), false));
        // depth_of_field = off + VS_TileGridDefaultPass + PS_CompositeIndirectDrawBlend + blend overlay -> skip.
        assert!(is_dof_noop_shaders_with(&pair, Some(&g_blend), true));
        // Order-independent (pixel before vertex).
        let reversed = [Arc::clone(&ps_dof), Arc::clone(&vs_tile)];
        assert!(is_dof_noop_shaders_with(&reversed, Some(&g_blend), true));

        // Disqualified when graphics state is absent or non-blended, or pixel shader differs.
        assert!(!is_dof_noop_shaders_with(&pair, None, true));
        assert!(!is_dof_noop_shaders_with(&pair, Some(&g_opaque), true));
        assert!(!is_dof_noop_shaders_with(&[Arc::clone(&vs_tile), ps_other], Some(&g_blend), true));

        // Non-tile-grid VS must fail closed if untranslated/unknown, pass if known store-free, and reject if storing.
        let vs_unknown = make_shader("vertex", "0123456789abcdef", None);
        let vs_clean = make_shader("vertex", "0123456789abcdef", Some(false));
        let vs_stores = make_shader("vertex", "0123456789abcdef", Some(true));
        assert!(!is_dof_noop_shaders_with(&[vs_unknown, Arc::clone(&ps_dof)], Some(&g_blend), true));
        assert!(is_dof_noop_shaders_with(&[vs_clean, Arc::clone(&ps_dof)], Some(&g_blend), true));
        assert!(!is_dof_noop_shaders_with(&[vs_stores, ps_dof], Some(&g_blend), true));
    }
}
