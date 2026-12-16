//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once. Startup workers continue
//! until the queue drains ([`startup_active`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! A graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

mod prebind;

/// Startup preload priority tiers for graphics pipelines kept resident in RAM.
const TIER_NONE: u8 = 0;
/// Previously drawn in an earlier session (`drawn-pipelines.txt`), bake, or cull.
const TIER_DRAWN: u8 = 1;
/// Depth-only shadow casters (`graphics_no_depth` with `NumRenderTargets == 0`).
const TIER_NO_DEPTH_SHADOW: u8 = 2;
/// Remaining non-depth-tested graphics pipelines (lighting, post-FX, UI, decals).
const TIER_NO_DEPTH_OTHER: u8 = 3;
/// Optional predictions are never counted as prior draws.
const TIER_PREDICTED: u8 = 4;

/// `LARP_PRELOAD_NO_DEPTH` policy for keeping non-async graphics pipelines
/// resident in RAM during startup to eliminate mid-gameplay draw stalls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreloadNoDepthMode {
    /// Default on native Windows: preload previously drawn/bake/cull pipelines
    /// plus all `rts == 0` depth-only shadow-caster `graphics_no_depth` PSOs
    /// (~18k PSOs, ~15 s startup, ~600 MB RAM), stopping unseen preloads if
    /// RAM/commit headroom drops below the safety floor.
    Auto,
    /// Preload `drawn` + all `graphics_no_depth` (~73k PSOs, ~2 min startup)
    /// guarded by the 4 GiB RAM floor (`force` lowers floor to 1.5 GiB).
    All,
    /// Preload `drawn` + all `graphics_no_depth` down to an emergency 1.5 GiB floor.
    Force,
    /// Preload only previously drawn, bake, and cull pipelines (default on Wine).
    Drawn,
    /// Legacy behavior: only compute pipelines stay resident at startup.
    Off,
}

#[cfg(test)]
fn parse_preload_no_depth_mode(val: Option<&str>, on_wine: bool) -> PreloadNoDepthMode {
    parse_preload_no_depth_mode_for(val, on_wine, None)
}

fn parse_preload_no_depth_mode_for(
    val: Option<&str>,
    on_wine: bool,
    ram_gib: Option<u64>,
) -> PreloadNoDepthMode {
    let default = if on_wine || ram_gib.is_some_and(|gb| gb <= 16) {
        PreloadNoDepthMode::Drawn
    } else {
        PreloadNoDepthMode::Auto
    };
    let Some(raw) = val else {
        return default;
    };
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return default;
    }
    match s.as_str() {
        "auto" | "1" | "on" | "true" | "yes" | "shadows" | "shadow" | "rts0" => {
            PreloadNoDepthMode::Auto
        }
        "all" => PreloadNoDepthMode::All,
        "force" => PreloadNoDepthMode::Force,
        "drawn" | "used" => PreloadNoDepthMode::Drawn,
        "0" | "off" | "false" | "no" => PreloadNoDepthMode::Off,
        _ => {
            tracing::warn!(
                value = raw,
                "LARP_PRELOAD_NO_DEPTH: unrecognized value (expected auto, shadows, all, force, drawn, or off); using default"
            );
            default
        }
    }
}

fn preload_no_depth_mode() -> PreloadNoDepthMode {
    static MODE: OnceLock<PreloadNoDepthMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("LARP_PRELOAD_NO_DEPTH").ok();
        let ram_gib = total_ram_gib();
        let mode = parse_preload_no_depth_mode_for(env.as_deref(), crate::host::on_wine(), ram_gib);
        tracing::info!(?mode, ?ram_gib, "pipelines: graphics_no_depth startup preload mode");
        mode
    })
}

/// Minimum free physical RAM and Windows commit headroom required to keep
/// unseen `graphics_no_depth` PSOs resident (4 GiB in `Auto`/`All`).
/// Drawn/bake/cull use 2 GiB. Only `Force` uses 1.5 GiB for all groups.
const PRELOAD_UNSEEN_FLOOR_BYTES: u64 = 4 << 30;
const PRELOAD_DRAWN_FLOOR_BYTES: u64 = 2 << 30;
const EVICT_DRAWN_FLOOR_BYTES: u64 = 768 << 20;
const PRELOAD_ALL_FLOOR_BYTES: u64 = 1536 << 20;
const PRELOAD_RECOVERY_MARGIN: u64 = 512 << 20;
const MAX_EVICT_DRAWN_PER_SWEEP: usize = 64;
const EVICT_DRAWN_COOLDOWN: Duration = Duration::from_secs(5);

fn preload_floor_for(mode: PreloadNoDepthMode, tier: u8) -> Option<u64> {
    match (mode, tier) {
        (PreloadNoDepthMode::Off, _) | (_, TIER_NONE) => None,
        (PreloadNoDepthMode::Drawn, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::Drawn, _) => None,
        (PreloadNoDepthMode::Auto, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::Auto, TIER_NO_DEPTH_SHADOW | TIER_PREDICTED) => Some(PRELOAD_UNSEEN_FLOOR_BYTES),
        (PreloadNoDepthMode::Auto, _) => None,
        (PreloadNoDepthMode::All, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::All, TIER_NO_DEPTH_SHADOW | TIER_NO_DEPTH_OTHER) => {
            Some(PRELOAD_UNSEEN_FLOOR_BYTES)
        }
        (PreloadNoDepthMode::Force, TIER_DRAWN | TIER_NO_DEPTH_SHADOW | TIER_NO_DEPTH_OTHER) => {
            Some(PRELOAD_ALL_FLOOR_BYTES)
        }
        _ => None,
    }
}

fn headroom_allows_preload(headroom: Option<(u64, u64)>, floor: u64) -> bool {
    match headroom {
        Some((commit, phys)) => commit >= floor && phys >= floor,
        None => true,
    }
}

// Tequila's optional broader retention, with the same physical and commit
// safeguards as normal preloading. Quad variants are substantially more
// expensive, so only the explicit "all" mode includes them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Retention { Default, Base, All }

fn retention(raw: &str) -> Retention {
    match raw.trim().to_ascii_lowercase().as_str() {
        "base" => Retention::Base,
        "all" | "1" | "on" => Retention::All,
        _ => Retention::Default,
    }
}

// Tequila v0.2.0's recovery band applies only to opt-in extra PSOs. Keep
// the preview's 4 GiB default and never go below the drawn-pipeline floor.
fn retention_floor(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .filter(|&bytes| bytes >= PRELOAD_DRAWN_FLOOR_BYTES)
        .unwrap_or(PRELOAD_UNSEEN_FLOOR_BYTES)
}

#[derive(Default)]
struct RetentionChecks {
    paused: bool,
    remaining: u8,
}

impl RetentionChecks {
    fn allows(&mut self, floor: u64, sample: impl FnOnce() -> Option<(u64, u64)>) -> bool {
        if self.remaining != 0 {
            self.remaining -= 1;
            return !self.paused;
        }
        let resume = floor.saturating_add(PRELOAD_RECOVERY_MARGIN);
        let needed = if self.paused { resume } else { floor };
        let free = sample().map(|(commit, physical)| commit.min(physical));
        let paused = free.is_none_or(|bytes| bytes < needed);
        if self.paused != paused {
            tracing::info!(
                paused, floor_mb = floor >> 20, free_mb = ?free.map(|n| n >> 20),
                "pipelines: extra graphics retention changed"
            );
            self.paused = paused;
        }
        // When close to the floor, check every admission. A paused group
        // only polls for recovery and cannot admit on a missed sample.
        self.remaining = if paused {
            63
        } else if free.is_some_and(|n| n >= resume) {
            31
        } else {
            0
        };
        !paused
    }
}

fn extra_retention(variant: bool) -> bool {
    static MODE: OnceLock<Retention> = OnceLock::new();
    let mode = *MODE.get_or_init(|| retention(&std::env::var("LARP_KEEP_GRAPHICS_PIPELINES").unwrap_or_default()));
    if mode == Retention::Default || (variant && mode != Retention::All) {
        return false;
    }
    static FLOOR: OnceLock<u64> = OnceLock::new();
    let floor = *FLOOR.get_or_init(|| retention_floor(std::env::var("LARP_KEEP_MIN_FREE_MB").ok().as_deref()));
    // Serialize the sample with the admission count so a slow worker cannot
    // overwrite a newer low-memory decision. PSO creation stays outside.
    static CHECKS: Mutex<RetentionChecks> = Mutex::new(RetentionChecks { paused: false, remaining: 0 });
    CHECKS.lock().unwrap_or_else(|e| e.into_inner()).allows(floor, avail_memory_headroom)
}

// Drawn and unseen pipelines can have different memory floors. Give
// each group its own sampling interval so neither can use the other's
// check. Count attempts across intervals so a delayed sample cannot
// authorize a later interval.
struct PreloadChecks {
    drawn: AtomicU64,
    unseen: AtomicU64,
}

impl PreloadChecks {
    const SAMPLE_STRIDE: u64 = 32;
    const NEAR_FLOOR_STRIDE: u64 = 4;
    const PAUSED: u64 = 1 << 63;
    const NEAR_FLOOR: u64 = 1 << 62;
    const FLAGS: u64 = Self::PAUSED | Self::NEAR_FLOOR;

    const fn new() -> Self {
        Self { drawn: AtomicU64::new(0), unseen: AtomicU64::new(0) }
    }

    // Invalidate any in-flight observation, even on a stride boundary. Keep
    // the paused bit: the next admission must still satisfy the resume margin.
    fn resample_drawn(&self) {
        let _ = self.drawn.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |state| {
            let count = state & !Self::FLAGS;
            let next = count.wrapping_add(Self::SAMPLE_STRIDE) & !(Self::SAMPLE_STRIDE - 1);
            Some((state & Self::FLAGS) | (next & !Self::FLAGS))
        });
    }

    fn allows(&self, tier: u8, floor: u64, sample: impl Fn() -> Option<(u64, u64)>) -> bool {
        // The low bits count *attempts*, including skips. Retain that
        // generation across both transitions so a delayed healthy sample
        // cannot undo another worker's newer low-memory decision.
        let group = if tier == TIER_DRAWN { &self.drawn } else { &self.unseen };
        let mut state = group.load(Ordering::Relaxed);
        loop {
            let paused = state & Self::PAUSED != 0;
            let near = state & Self::NEAR_FLOOR != 0;
            let count = state & !Self::FLAGS;
            let stride = if !paused && near { Self::NEAR_FLOOR_STRIDE } else { Self::SAMPLE_STRIDE };
            let mut next_flags = state & Self::FLAGS;
            let next_count = count.wrapping_add(1) & !Self::FLAGS;
            let mut headroom = None;
            if count.is_multiple_of(stride) {
                headroom = sample();
                let resume = floor.saturating_add(PRELOAD_RECOVERY_MARGIN);
                if paused {
                    if headroom.is_some_and(|(commit, ram)| commit.min(ram) >= resume) {
                        next_flags &= !Self::FLAGS;
                    } else {
                        next_flags &= !Self::NEAR_FLOOR;
                    }
                } else if !headroom_allows_preload(headroom, floor) {
                    next_flags = (next_flags | Self::PAUSED) & !Self::NEAR_FLOOR;
                } else if headroom.is_some_and(|(commit, ram)| commit.min(ram) < resume) {
                    next_flags |= Self::NEAR_FLOOR;
                } else {
                    next_flags &= !Self::NEAR_FLOOR;
                }
            }
            let next = next_flags | next_count;
            match group.compare_exchange(state, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    let now_paused = next & Self::PAUSED != 0;
                    if paused != now_paused {
                        tracing::info!(
                            tier, paused = now_paused, floor_mb = floor >> 20,
                            headroom_mb = ?headroom.map(|(c, p)| (c >> 20, p >> 20)),
                            "pipelines: graphics preload admission changed"
                        );
                    }
                    return !now_paused;
                }
                Err(current) => state = current,
            }
        }
    }
}

static PRELOAD_RAM_SKIPPED: AtomicU64 = AtomicU64::new(0);
static PRELOAD_CHECKS: PreloadChecks = PreloadChecks::new();

pub(crate) fn resample_drawn_preloads() {
    PRELOAD_CHECKS.resample_drawn();
}

pub(crate) fn drawn_preload_floor() -> Option<u64> {
    preload_floor_for(preload_no_depth_mode(), TIER_DRAWN)
}

fn preload_allowed_for(tier: u8) -> bool {
    let Some(floor) = preload_floor_for(preload_no_depth_mode(), tier) else {
        return false;
    };
    let allowed = PRELOAD_CHECKS.allows(tier, floor, avail_memory_headroom);
    if !allowed {
        PRELOAD_RAM_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
    allowed
}

/// Evidence for the two drop messages only. A preload tier is eligibility,
/// not the worker's decision, and neither proves a driver cache hit.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct DropEvidence {
    requested_at: OnceLock<Instant>,
    // Completed budget charges across threads, distinct from wall time.
    budget_wait_us: AtomicU64,
    make_kind: AtomicU8,
}

#[cfg(feature = "diagnostics")]
impl DropEvidence {
    const UNDECIDED: u8 = 0;
    const COMPUTE: u8 = 1;
    const PRELOAD: u8 = 2;
    const WARMING: u8 = 3;
    const REQUESTED: u8 = 4;

    fn record_make(&self, compute: bool, keep_preload: bool, warming: bool, asked: bool) {
        let kind = if compute {
            Self::COMPUTE
        } else if warming {
            Self::WARMING
        } else if keep_preload && !asked {
            Self::PRELOAD
        } else {
            Self::REQUESTED
        };
        self.make_kind.store(kind, Ordering::Relaxed);
    }

    fn make_kind(&self) -> &'static str {
        match self.make_kind.load(Ordering::Relaxed) {
            Self::COMPUTE => "compute",
            Self::PRELOAD => "preload",
            Self::WARMING => "warming",
            Self::REQUESTED => "requested",
            _ => "unknown",
        }
    }

    fn request_age_ms(&self) -> Option<u64> {
        self.requested_at.get().map(|at| at.elapsed().as_millis() as u64)
    }
}

const MADE_EMPTY: u8 = 0;
const MADE_FAILED: u8 = 1;
const MADE_READY: u8 = 2;
const MADE_EVICTED: u8 = 3;

enum Made {
    Empty,
    Failed,
    Ready(Arc<HostPipeline>),
    Evicted,
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    /// Startup preload tier ([`TIER_NONE`]..=[`TIER_PREDICTED`]).
    preload_tier: AtomicU8,
    /// Evictable PSO slot (boxed inside `Arc<HostPipeline>` so unasked `Pending`
    /// entries do not embed `HostPipeline` inline). Cold never-borrowed preloaded
    /// graphics PSOs can be evicted back to disk blobs under memory pressure.
    made: Mutex<Made>,
    /// Fast-path immutable pointer populated once a draw/peek borrows `Ready(arc)`.
    /// Once non-null, `evict_cold_psos` never drops that `Arc`, keeping `&'a HostPipeline`
    /// valid for `Pending`'s lifetime with zero lock overhead on steady-state draws.
    made_pinned: AtomicPtr<HostPipeline>,
    /// Mirrors [`Made`] (`MADE_EMPTY`..=`MADE_EVICTED`) for lock-free checks.
    made_state: AtomicU8,
    /// Whether this entry is currently counted in `KEPT_PRELOADED`.
    preloaded_kept: AtomicBool,
    /// True once `peek()` returned a live `&HostPipeline` or `ready()` actively
    /// asked for/waited on this pipeline; permanently disables eviction so no
    /// caller can ever observe a dropped `&HostPipeline`.
    ever_borrowed: AtomicBool,
    /// Cached 16-byte disk blob name (from `blobs::take_last_name()`) so eviction
    /// can confirm disk backing even when `LARP_WARM_MANIFEST=0`.
    blob_name: OnceLock<[u8; 16]>,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    #[cfg(feature = "diagnostics")]
    evidence: DropEvidence,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let described = graphics.as_deref().map(GraphicsState::describe);
        let key = key_of_described(
            shaders.iter().map(|s| (s.stage, s.hash.as_str())),
            described.as_deref().unwrap_or(""),
        );
        Self::with_key(shaders, graphics, key)
    }

    /// [`Pending::new`] reusing a cached [`Described`] BLAKE3 subtree cache
    /// (`larpcity/larp 04098d2b23`).
    pub(crate) fn new_described(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Arc<GraphicsState>>,
        described: Option<&Described>,
    ) -> Pending {
        let named = shaders.iter().map(|s| (s.stage, s.hash.as_str()));
        let key = match described {
            Some(described) => described.key(named),
            None => key_of_described(named, ""),
        };
        Self::with_key(shaders, graphics, key)
    }

    fn with_key(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>, key: String) -> Pending {
        let is_compute = matches!(shaders.as_slice(), [only] if only.stage == "compute");
        let tier = if is_compute {
            TIER_NONE
        } else if shaders
            .iter()
            .any(|s| s.cull || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
        {
            TIER_DRAWN
        } else if graphics
            .as_deref()
            .is_some_and(GraphicsState::is_depth_tested_geometry)
        {
            TIER_NONE
        } else if graphics
            .as_deref()
            .is_some_and(|g| g.targets.NumRenderTargets == 0)
        {
            TIER_NO_DEPTH_SHADOW
        } else {
            TIER_NO_DEPTH_OTHER
        };
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            preload_tier: AtomicU8::new(tier),
            made: Mutex::new(Made::Empty),
            made_pinned: AtomicPtr::new(std::ptr::null_mut()),
            made_state: AtomicU8::new(MADE_EMPTY),
            preloaded_kept: AtomicBool::new(false),
            ever_borrowed: AtomicBool::new(false),
            blob_name: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            #[cfg(feature = "diagnostics")]
            evidence: DropEvidence::default(),
            base: None,
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            preload_tier: AtomicU8::new(TIER_NONE),
            made: Mutex::new(Made::Empty),
            made_pinned: AtomicPtr::new(std::ptr::null_mut()),
            made_state: AtomicU8::new(MADE_EMPTY),
            preloaded_kept: AtomicBool::new(false),
            ever_borrowed: AtomicBool::new(false),
            blob_name: OnceLock::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            #[cfg(feature = "diagnostics")]
            evidence: DropEvidence::default(),
            base: Some(base.clone()),
        }
    }

    fn is_settled(&self) -> bool {
        matches!(self.made_state.load(Ordering::Acquire), MADE_FAILED | MADE_READY)
    }

    #[cfg(any(feature = "diagnostics", feature = "replay"))]
    fn is_ready(&self) -> bool {
        self.made_state.load(Ordering::Acquire) == MADE_READY
    }

    #[cfg(test)]
    fn is_failed(&self) -> bool {
        self.made_state.load(Ordering::Acquire) == MADE_FAILED
    }

    fn pin_ready(&self) -> Option<&HostPipeline> {
        let slot = self.made.lock().unwrap_or_else(|e| e.into_inner());
        let Made::Ready(ref arc) = *slot else {
            return None;
        };
        let ptr = Arc::as_ptr(arc);
        // Set under `self.made` lock so `evict_if_unborrowed` can never drop `arc`
        // once a `&HostPipeline` reference has been handed out.
        self.ever_borrowed.store(true, Ordering::Release);
        self.made_pinned.store(ptr.cast_mut(), Ordering::Release);
        // SAFETY: `self.made` retains `arc` for `self`'s lifetime once `ever_borrowed` is set.
        Some(unsafe { &*ptr })
    }

    fn set_made(&self, made: Option<HostPipeline>, is_preloaded: bool) -> Option<bool> {
        let mut slot = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(*slot, Made::Empty | Made::Evicted) {
            return None;
        }
        match made {
            Some(p) => {
                let arc = Arc::new(p);
                if self.ever_borrowed.load(Ordering::Acquire) {
                    self.made_pinned.store(Arc::as_ptr(&arc).cast_mut(), Ordering::Release);
                } else if is_preloaded {
                    self.preloaded_kept.store(true, Ordering::Relaxed);
                }
                *slot = Made::Ready(arc);
                self.made_state.store(MADE_READY, Ordering::Release);
                Some(true)
            }
            None => {
                *slot = Made::Failed;
                self.made_state.store(MADE_FAILED, Ordering::Release);
                Some(false)
            }
        }
    }

    fn set_failed(&self) -> bool {
        let mut slot = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(*slot, Made::Empty | Made::Evicted) {
            return false;
        }
        *slot = Made::Failed;
        self.made_state.store(MADE_FAILED, Ordering::Release);
        true
    }

    /// Evicts a cold never-borrowed preloaded graphics PSO back to its disk blob.
    /// Strict lock order is `self.made` -> `QUEUE` (no caller locks `self.made` while
    /// holding `QUEUE`), ensuring a racing `ready()` either prevents eviction or sees
    /// `MADE_EVICTED` paired with `NOT_QUEUED` and cleanly reloads.
    fn evict_if_unborrowed(&self) -> Option<Arc<HostPipeline>> {
        let mut slot = self.made.try_lock().ok()?;
        if self.computes()
            || self.ever_borrowed.load(Ordering::Relaxed)
            || self.asked.load(Ordering::Relaxed) != u64::MAX
            || !self.made_pinned.load(Ordering::Relaxed).is_null()
            || !matches!(*slot, Made::Ready(_))
        {
            return None;
        }
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if self.ever_borrowed.load(Ordering::Relaxed)
            || self.asked.load(Ordering::Relaxed) != u64::MAX
            || !self.made_pinned.load(Ordering::Relaxed).is_null()
            || self.queue_state.load(Ordering::Relaxed) != MAKING
        {
            return None;
        }
        let Made::Ready(arc) = std::mem::replace(&mut *slot, Made::Evicted) else {
            unreachable!("checked Ready above");
        };
        self.warmed.store(true, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        self.made_state.store(MADE_EVICTED, Ordering::Release);
        if self.preloaded_kept.swap(false, Ordering::Relaxed) {
            KEPT_PRELOADED.fetch_sub(1, Ordering::Relaxed);
        }
        EVICTED_PSOS.fetch_add(1, Ordering::Relaxed);
        Some(arc)
    }

    fn preload_tier(&self) -> u8 {
        self.preload_tier.load(Ordering::Relaxed)
    }

    fn mark_preload_drawn(&self) {
        if !self.computes() {
            self.preload_tier.store(TIER_DRAWN, Ordering::Relaxed);
        }
    }

    fn should_preload_keep(&self) -> bool {
        if self.computes() {
            return false;
        }
        let tier = self.preload_tier();
        if tier == TIER_PREDICTED {
            // Recheck at execution: live creation and replay can run far
            // ahead of the workers. Never spend the streaming reserve.
            return prediction_room(avail_memory_headroom(), crate::cardmem::fresh_figures())
                && preload_allowed_for(tier);
        }
        (tier != TIER_NONE && preload_allowed_for(tier))
            || (self.asked.load(Ordering::Relaxed) == u64::MAX && extra_retention(self.base.is_some()))
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    // A retained pipeline stays in MAKING after publication. A failed
    // compile also published a terminal result (hodenbaer #1201).
    fn pending_state(&self) -> Option<&'static str> {
        match self.queue_state.load(Ordering::Relaxed) {
            QUEUED => Some("queued"),
            REQUESTED => Some("requested"),
            MAKING if !self.is_settled() => Some("making"),
            _ => None,
        }
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self, prebind_on_worker: bool) {
        if self.is_settled() {
            return;
        }
        let host = || match &self.base {
            _ if self.shaders.iter().any(|shader| left_out_on_amd(&shader.hash)) => {
                if let Some(s) = self.shaders.iter().find(|shader| left_out_on_amd(&shader.hash)) {
                    let why = amd_leave_out_why(&s.hash.to_ascii_lowercase());
                    tracing::info!(pipeline = %self.key, shader = %s.hash, "{why}");
                }
                None
            }
            None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
            Some(base) => {
                let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk` or `super::manifest`): at a
        // start after the first, the listed ones with a blob on disk are passed
        // over undescribed (no shader translation, no root signature).
        // Non-async (`graphics_no_depth`, bake, cull) and previously drawn
        // pipelines bypass warming (`keep_preload`) so their host PSOs are
        // loaded from disk blobs into RAM at startup, eliminating multi-second
        // mid-gameplay draw-thread stalls.
        let keep_preload = self.should_preload_keep();
        // Lazy mode has no obligation to populate a blob for a prediction
        // refused under pressure. A concurrent draw still wins under QUEUE.
        if !keep_preload && self.preload_tier() == TIER_PREDICTED && lazy_pipelines()
            && self.release_unasked(false)
        {
            PREDICTIONS_SKIPPED.fetch_add(1, Ordering::Relaxed);
            notify_done();
            return;
        }
        let is_compute = self.computes();
        let warming = !is_compute && !keep_preload && self.asked.load(Ordering::Relaxed) == u64::MAX;
        #[cfg(feature = "diagnostics")]
        self.evidence.record_make(is_compute, keep_preload, warming, self.first_request_frame().is_some());
        let expected = if warming { super::manifest::expected(&self.key) } else { None };
        let decision = super::manifest::warm_decision(
            super::manifest::mode(),
            warming,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::on_disk),
        );
        let skip = decision == super::manifest::Warm::Skip;
        let recorded_blob = std::cell::Cell::new(None::<[u8; 16]>);
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::unless_on_disk(warming, host);
                let name = super::blobs::take_last_name();
                if made.is_some() {
                    recorded_blob.set(name.as_deref().and_then(super::created::hex16));
                }
                let checked = match (decision, expected.as_deref()) {
                    (super::manifest::Warm::Verify, Some(expected)) => {
                        super::manifest::verified(&self.key, expected, name.as_deref())
                    }
                    _ => true,
                };
                // Only graphics and mesh pipelines can ever use a manifest entry.
                if !is_compute && (made.is_some() || passed) {
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                } else if !checked {
                    super::manifest::forget(&self.key);
                }
                (made, passed)
            },
            || self.release_if_unasked(),
            || {
                forget_described();
                let made = host();
                if made.is_some() {
                    let name = super::blobs::take_last_name();
                    recorded_blob.set(name.as_deref().and_then(super::created::hex16));
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
                made
            },
        );
        let recorded_blob = recorded_blob.into_inner();
        let (passed_over, skipped) = passed_over_counted(skip, warmed.is_none());
        if passed_over {
            super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
        }
        if skipped {
            super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        let Some(mut made) = warmed else {
            notify_done();
            return;
        };
        let compute = made.is_some() && is_compute;
        let keep = made.is_none() || compute || keep_preload || {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
            if !asked {
                #[cfg(feature = "diagnostics")]
                self.evidence.make_kind.store(DropEvidence::UNDECIDED, Ordering::Relaxed);
                self.warmed.store(true, Ordering::Relaxed);
                self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
            }
            asked
        };
        if keep {
            // No queue lock here. Only startup workers may exercise a retained
            // PSO while it is private, before publishing it to draw/dispatch.
            if prebind_on_worker && (compute || keep_preload) && let Some(p) = made.as_mut() {
                prebind::record(self, p);
            }
            if made.is_some() && let Some(hex) = recorded_blob {
                let _ = self.blob_name.set(hex);
            }
            let is_preloaded = !compute && keep_preload && self.asked.load(Ordering::Relaxed) == u64::MAX;
            if let Some(true) = self.set_made(made, is_preloaded) {
                let kept = if compute {
                    &KEPT_COMPUTE
                } else if self.preloaded_kept.load(Ordering::Relaxed) {
                    &KEPT_PRELOADED
                } else {
                    &KEPT_FOR_DRAWS
                };
                kept.fetch_add(1, Ordering::Relaxed);
            }
            // Full fence before reading `DONE_WAITERS` in `notify_done` so a waiter
            // that increments `DONE_WAITERS` before re-checking `self.is_settled()`
            // can never miss a wakeup.
            std::sync::atomic::fence(Ordering::SeqCst);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        notify_done();
        // After release, a fresh request can already be recording drops
        // for the next make. Only publication completes those draws.
        #[cfg(feature = "diagnostics")]
        if keep {
            self.report_drops();
        }
    }

    #[cfg(feature = "diagnostics")]
    fn report_drops(&self) {
        let drops = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some((count, first, last)) = drops {
            tracing::debug!(
                count,
                first,
                last,
                key = %self.key(),
                quad = self.base.is_some(),
                first_request_frame = ?self.first_request_frame(),
                warmed = self.warmed.load(Ordering::Relaxed),
                tier = self.preload_tier(),
                make_kind = self.evidence.make_kind(),
                request_age_ms = ?self.evidence.request_age_ms(),
                budget_wait_us = self.evidence.budget_wait_us.load(Ordering::Relaxed),
                succeeded = self.is_ready(),
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    // A translator panic must finish the request just like a driver refusal.
    // The worker and synchronous paths can then retire their normal counters.
    fn make_caught(&self) {
        self.make_with(|p| p.make(false));
    }

    fn make_with(&self, make: impl FnOnce(&Self)) {
        // OnceLock leaves an interrupted translation uninitialized. Publish
        // a terminal result for this PSO only. Preserve any existing answer.
        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(self))) {
            let _ = self.set_failed();
            std::sync::atomic::fence(Ordering::SeqCst);
            notify_done();
            #[cfg(feature = "diagnostics")]
            self.report_drops();

            // Clear any interrupted warm-only pass, blob name and sampler notes
            // before this same thread takes the next job.
            let _ = super::blobs::unless_on_disk(false, || ());
            forget_described();
            let message = panic.downcast_ref::<String>().map(String::as_str)
                .or_else(|| panic.downcast_ref::<&'static str>().copied())
                .unwrap_or("non-string panic");
            tracing::error!(
                key = %self.key,
                shaders = ?self.shaders,
                panic = message,
                "host pipeline: compilation panicked, marking this pipeline failed"
            );
        }
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// Releases a passed-over warming pipeline if no draw asked for it
    /// meanwhile; returns `true` when released.
    fn release_if_unasked(&self) -> bool {
        self.release_unasked(true)
    }

    fn release_unasked(&self, warmed: bool) -> bool {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
        if !asked {
            #[cfg(feature = "diagnostics")]
            self.evidence.make_kind.store(DropEvidence::UNDECIDED, Ordering::Relaxed);
            self.warmed.store(warmed, Ordering::Relaxed);
            self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        }
        !asked
    }

    /// What the host driver compiles for it, one key per shader ([`Queue::pop`]):
    /// the shared container (never freed), and the low bit for a quad mask
    /// variant's pixel stage, which is a program of its own.
    fn stage_keys(&self) -> impl Iterator<Item = (usize, &AtomicU8)> + '_ {
        let quad = self.base.is_some();
        self.shaders.iter().map(move |s| {
            let key = Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel");
            (key, &s.compile_started)
        })
    }

    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Graphics state of this pipeline, following `base` for quad-mask
    /// variants whose state lives on the base pipeline.
    fn graphics_state(&self) -> Option<&GraphicsState> {
        self.graphics
            .as_deref()
            .or_else(|| self.base.as_deref().and_then(|b| b.graphics.as_deref()))
    }

    /// Whether this pipeline is a non-lasting depth-tested world geometry,
    /// depth-only/shadow, or quad-mask geometry pipeline that can compile
    /// asynchronously without stalling the frame.
    fn is_async_geometry(&self) -> bool {
        !self.lasting()
            && self
                .graphics_state()
                .is_some_and(GraphicsState::is_depth_tested_geometry)
    }

    #[cfg(feature = "diagnostics")]
    fn first_request_frame(&self) -> Option<u64> {
        let frame = self.asked.load(Ordering::Relaxed);
        (frame != u64::MAX).then_some(frame)
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| {
                let bytes = s.container_bytes();
                let name = bytes.as_deref().and_then(|b| entry_name(b)).unwrap_or("?");
                format!("{} {} {}", s.stage, s.hash, name)
            })
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let described = graphics.map(GraphicsState::describe);
    key_of_described(shaders, described.as_deref().unwrap_or(""))
}

/// [`key_of`] with an already formatted `GraphicsState::describe()` text.
pub(crate) fn key_of_described<'a>(
    shaders: impl Iterator<Item = (&'a str, &'a str)>,
    described: &str,
) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(described.as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Minimal pure-Rust BLAKE3 chunk/parent compression so [`Described`] caches
/// right-subtree chaining values without needing the `blake3/hazmat` feature.
/// Verified bit-identical to `blake3::hash` in `a_cached_description_keys_as_the_plain_hash_does`.
mod blake3_tree {
    pub(super) type Cv = [u32; 8];
    const IV: Cv = [
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
        0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
    ];
    const CHUNK_START: u32 = 1 << 0;
    const CHUNK_END: u32 = 1 << 1;
    const PARENT: u32 = 1 << 2;
    const ROOT: u32 = 1 << 3;

    #[inline]
    fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
        state[d] = (state[d] ^ state[a]).rotate_right(16);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(12);
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
        state[d] = (state[d] ^ state[a]).rotate_right(8);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(7);
    }

    #[inline]
    fn round(state: &mut [u32; 16], m: &[u32; 16]) {
        g(state, 0, 4, 8, 12, m[0], m[1]);
        g(state, 1, 5, 9, 13, m[2], m[3]);
        g(state, 2, 6, 10, 14, m[4], m[5]);
        g(state, 3, 7, 11, 15, m[6], m[7]);
        g(state, 0, 5, 10, 15, m[8], m[9]);
        g(state, 1, 6, 11, 12, m[10], m[11]);
        g(state, 2, 7, 8, 13, m[12], m[13]);
        g(state, 3, 4, 9, 14, m[14], m[15]);
    }

    #[inline]
    fn permute(m: &mut [u32; 16]) {
        *m = [
            m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
            m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8],
        ];
    }

    fn compress(cv: &Cv, block_words: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
        let mut state = [
            cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
            IV[0], IV[1], IV[2], IV[3],
            counter as u32, (counter >> 32) as u32, block_len, flags,
        ];
        let mut m = *block_words;
        round(&mut state, &m);
        for _ in 0..6 {
            permute(&mut m);
            round(&mut state, &m);
        }
        for i in 0..8 {
            state[i] ^= state[i + 8];
            state[i + 8] ^= cv[i];
        }
        state
    }

    fn words_from_block(block: &[u8]) -> [u32; 16] {
        let mut buf = [0u8; 64];
        buf[..block.len()].copy_from_slice(block);
        let mut words = [0u32; 16];
        for (w, c) in words.iter_mut().zip(buf.chunks_exact(4)) {
            *w = u32::from_le_bytes(c.try_into().unwrap());
        }
        words
    }

    pub(super) fn chunk_cv(bytes: &[u8], chunk_counter: u64) -> Cv {
        debug_assert!(!bytes.is_empty() && bytes.len() <= blake3::CHUNK_LEN);
        let mut cv = IV;
        let blocks: Vec<&[u8]> = bytes.chunks(64).collect();
        for (i, block) in blocks.iter().enumerate() {
            let mut flags = 0;
            if i == 0 {
                flags |= CHUNK_START;
            }
            if i + 1 == blocks.len() {
                flags |= CHUNK_END;
            }
            let out = compress(&cv, &words_from_block(block), chunk_counter, block.len() as u32, flags);
            cv.copy_from_slice(&out[..8]);
        }
        cv
    }

    pub(super) fn left_subtree_len(len: usize) -> usize {
        debug_assert!(len > blake3::CHUNK_LEN);
        let full_chunks = (len - 1) / blake3::CHUNK_LEN;
        let left_chunks = 1usize << (usize::BITS - 1 - full_chunks.leading_zeros());
        left_chunks * blake3::CHUNK_LEN
    }

    pub(super) fn parent_cv(left: &Cv, right: &Cv, root: bool) -> Cv {
        let mut block = [0u32; 16];
        block[..8].copy_from_slice(left);
        block[8..].copy_from_slice(right);
        let flags = PARENT | if root { ROOT } else { 0 };
        let out = compress(&IV, &block, 0, 64, flags);
        out[..8].try_into().unwrap()
    }

    pub(super) fn subtree_cv(bytes: &[u8], chunk_counter_base: u64) -> Cv {
        if bytes.len() <= blake3::CHUNK_LEN {
            return chunk_cv(bytes, chunk_counter_base);
        }
        let left = left_subtree_len(bytes.len());
        let l = subtree_cv(&bytes[..left], chunk_counter_base);
        let r = subtree_cv(&bytes[left..], chunk_counter_base + (left / blake3::CHUNK_LEN) as u64);
        parent_cv(&l, &r, false)
    }

    pub(super) fn cv_hex16(cv: &Cv) -> String {
        let mut bytes = [0u8; 32];
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(cv) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        blake3::Hash::from_bytes(bytes).to_hex()[..32].to_owned()
    }
}

/// A `GraphicsState::describe()` text many pipelines share, with cached BLAKE3
/// right-subtree chaining values for recurring inputs longer than one chunk
/// (`larpcity/larp 04098d2b23`, GPL-3.0-or-later). Keys are byte-identical to
/// [`key_of_described`].
pub(crate) struct Described {
    text: String,
    tails: RefCell<Vec<(usize, Vec<blake3_tree::Cv>)>>,
}

impl Described {
    pub(crate) fn new(text: String) -> Described {
        Described { text, tails: RefCell::new(Vec::new()) }
    }

    /// [`key_of_described`] of `shaders` and this text.
    pub(crate) fn key<'a>(&self, shaders: impl Iterator<Item = (&'a str, &'a str)> + Clone) -> String {
        let text = self.text.as_bytes();
        let names: usize = shaders.clone().map(|(stage, hash)| stage.len() + hash.len()).sum();
        if names >= blake3::CHUNK_LEN || names + text.len() <= blake3::CHUNK_LEN {
            return key_of_described(shaders, &self.text);
        }
        let mut tails = self.tails.borrow_mut();
        let at = tails.iter().position(|(n, _)| *n == names).unwrap_or_else(|| {
            tails.push((names, right_subtrees(names, text)));
            tails.len() - 1
        });
        let mut first = [0u8; blake3::CHUNK_LEN];
        let mut pos = 0usize;
        for (stage, hash) in shaders {
            let s = stage.as_bytes();
            first[pos..pos + s.len()].copy_from_slice(s);
            pos += s.len();
            let h = hash.as_bytes();
            first[pos..pos + h.len()].copy_from_slice(h);
            pos += h.len();
        }
        first[pos..].copy_from_slice(&text[..blake3::CHUNK_LEN - names]);
        let mut left = blake3_tree::chunk_cv(&first, 0);
        let (root, below) = tails[at].1.split_first().expect("more than one chunk");
        for right in below.iter().rev() {
            left = blake3_tree::parent_cv(&left, right, false);
        }
        let final_cv = blake3_tree::parent_cv(&left, root, true);
        blake3_tree::cv_hex16(&final_cv)
    }
}

fn right_subtrees(names: usize, text: &[u8]) -> Vec<blake3_tree::Cv> {
    let mut rights = Vec::new();
    let mut len = names + text.len();
    while len > blake3::CHUNK_LEN {
        let left = blake3_tree::left_subtree_len(len);
        let cv = blake3_tree::subtree_cv(&text[left - names..len - names], (left / blake3::CHUNK_LEN) as u64);
        rights.push(cv);
        len = left;
    }
    rights
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None`
/// if it was passed over for its blob and released ([`Pending::release_if_unasked`]).
fn warm_or_make<P>(
    skip: bool,
    describe: impl FnOnce() -> (Option<P>, bool),
    release: impl FnOnce() -> bool,
    make: impl FnOnce() -> Option<P>,
) -> Option<Option<P>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if passed {
        if release() {
            return None;
        }
        return Some(make());
    }
    Some(made)
}

/// Which counters a pipeline [`warm_or_make`] passed over adds to:
/// `super::blobs::PASSED_OVER`, and `super::manifest::SKIPPED` when the warm
/// manifest passed it over (`skip`). Neither unless it was `released`.
fn passed_over_counted(skip: bool, released: bool) -> (bool, bool) {
    (released, released && skip)
}

/// Forgets what this thread's last description left for the warm manifest
/// before [`Pending::make`] describes a pipeline.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        key = %p.key(),
        quad = p.base.is_some(),
        first_request_frame = ?p.first_request_frame(),
        warmed = p.warmed.load(Ordering::Relaxed),
        tier = p.preload_tier(),
        state = ?p.pending_state(),
        make_kind = p.evidence.make_kind(),
        request_age_ms = ?p.evidence.request_age_ms(),
        budget_wait_us = p.evidence.budget_wait_us.load(Ordering::Relaxed),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
    // Publication may have drained an empty slot between missing() and
    // taking the drops lock. Either side can finish this batch exactly once.
    if p.is_settled() {
        p.report_drops();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made_state.load(Ordering::Acquire) {
        MADE_READY => None,
        MADE_EMPTY | MADE_EVICTED => Some("being made".into()),
        _ => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Graphics pipelines kept for the draws that asked for them, graphics
/// pipelines preloaded into RAM at startup (`graphics_no_depth` + previously
/// drawn), compute pipelines (all kept), and the graphics pipelines released
/// as soon as made because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_PRELOADED: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static EVICTED_PSOS: AtomicU64 = AtomicU64::new(0);

const MAX_EVICT_PER_SWEEP: usize = 512;

fn evict_cold_psos_with(evict_drawn: bool, limit: usize) -> u64 {
    if limit == 0 {
        return 0;
    }
    let mut non_drawn = Vec::new();
    let mut drawn = Vec::new();
    let mut all_checked = true;
    {
        let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = shared.as_ref() else {
            return 0;
        };
        let cap = limit.saturating_mul(2);
        for p in map.values() {
            if p.computes()
                || p.ever_borrowed.load(Ordering::Relaxed)
                || p.asked.load(Ordering::Relaxed) != u64::MAX
                || !p.made_pinned.load(Ordering::Relaxed).is_null()
                || p.made_state.load(Ordering::Relaxed) != MADE_READY
            {
                continue;
            }
            let Some(blob) = p.blob_name.get() else {
                continue;
            };
            let tier = p.preload_tier();
            let target_cap = if all_checked { limit } else { cap };
            if tier == TIER_DRAWN {
                if !evict_drawn || (all_checked && non_drawn.len() >= limit) || drawn.len() >= target_cap {
                    continue;
                }
            } else if non_drawn.len() >= target_cap {
                continue;
            }
            match super::blobs::indexed_on_disk_hex16_if_ready(blob) {
                Some(true) => {}
                Some(false) => continue,
                None => all_checked = false,
            }
            if tier == TIER_DRAWN {
                drawn.push(Arc::clone(p));
            } else {
                non_drawn.push(Arc::clone(p));
                if all_checked && non_drawn.len() >= limit {
                    drawn.clear();
                    break;
                }
            }
        }
    }
    if non_drawn.is_empty() && drawn.is_empty() {
        return 0;
    }
    let mut evicted = 0u64;
    for p in non_drawn.into_iter().chain(drawn) {
        if evicted as usize >= limit {
            break;
        }
        if !all_checked {
            let Some(blob) = p.blob_name.get() else {
                continue;
            };
            if !super::blobs::indexed_on_disk_hex16(blob) {
                continue;
            }
        }
        if let Some(arc) = p.evict_if_unborrowed() {
            evicted += 1;
            crate::host::retire(arc);
        }
    }
    evicted
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EvictPlan {
    evict_drawn: bool,
    limit: usize,
}

fn plan_cold_pso_eviction(
    kept_preloaded: u64,
    mode: PreloadNoDepthMode,
    memory_free: Option<u64>,
    vram_pressure: bool,
    vram_critical: bool,
    drawn_cooldown_active: bool,
) -> Option<EvictPlan> {
    if kept_preloaded == 0 {
        return None;
    }
    let unseen_pressure =
        vram_pressure || memory_free.is_some_and(|free| free < PRELOAD_UNSEEN_FLOOR_BYTES);
    let evict_drawn =
        vram_critical || memory_free.is_some_and(|free| free < EVICT_DRAWN_FLOOR_BYTES);
    if !unseen_pressure && !evict_drawn {
        return None;
    }
    if mode == PreloadNoDepthMode::Drawn && !evict_drawn {
        return None;
    }
    if evict_drawn {
        if drawn_cooldown_active {
            return None;
        }
        return Some(EvictPlan {
            evict_drawn: true,
            limit: MAX_EVICT_DRAWN_PER_SWEEP,
        });
    }
    Some(EvictPlan {
        evict_drawn: false,
        limit: MAX_EVICT_PER_SWEEP,
    })
}

/// Evicts cold never-borrowed preloaded graphics PSOs whose blobs exist on disk
/// when RAM, Windows commit, or VRAM headroom falls below the safety floors.
/// Compute PSOs and any PSO ever borrowed by a draw/peek are never evicted.
/// Intended to be called from `host::sweep()`.
pub(crate) fn evict_cold_psos() -> u64 {
    if prebind::enabled() && startup_active() {
        return 0;
    }
    let kept = KEPT_PRELOADED.load(Ordering::Relaxed);
    if kept == 0 {
        return 0;
    }
    let memory = avail_memory_headroom().map(|(commit, phys)| commit.min(phys));
    let figures = crate::cardmem::fresh_figures();
    let vram_pressure = figures.is_some_and(|f| f.target().saturating_sub(f.used) < f.reserve());
    let vram_critical = figures.is_some_and(|f| f.used > f.budget.saturating_add(128 << 20));
    static LAST_DRAWN_EVICT: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let drawn_cooldown_active = LAST_DRAWN_EVICT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some_and(|last| now.duration_since(last) < EVICT_DRAWN_COOLDOWN);
    let Some(plan) = plan_cold_pso_eviction(
        kept,
        preload_no_depth_mode(),
        memory,
        vram_pressure,
        vram_critical,
        drawn_cooldown_active,
    ) else {
        return 0;
    };
    let evicted = evict_cold_psos_with(plan.evict_drawn, plan.limit);
    if evicted > 0 {
        if plan.evict_drawn {
            *LAST_DRAWN_EVICT.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
        }
        tracing::info!(
            evicted,
            evict_drawn = plan.evict_drawn,
            vram_pressure,
            vram_critical,
            free_mb = ?memory.map(|b| b >> 20),
            remaining_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
            total_evicted = EVICTED_PSOS.load(Ordering::Relaxed),
            "pipelines: evicted cold never-borrowed graphics PSOs under memory pressure"
        );
    }
    evicted
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
/// Active waiters sleeping on [`DONE`], updated with `SeqCst` so
/// [`notify_done`] skips locking [`DONE`] when 0 without losing a wakeup (`#4037`).
static DONE_WAITERS: AtomicUsize = AtomicUsize::new(0);

struct DoneWaiter;
impl DoneWaiter {
    fn enter() -> Self {
        DONE_WAITERS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}
impl Drop for DoneWaiter {
    fn drop(&mut self) {
        DONE_WAITERS.fetch_sub(1, Ordering::SeqCst);
    }
}

fn notify_done() {
    if DONE_WAITERS.load(Ordering::SeqCst) != 0 {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

fn note_first_ask(p: &Pending) -> bool {
    if p.asked.load(Ordering::Relaxed) == u64::MAX {
        let frame = crate::frame::current();
        if p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            if !p.computes() {
                super::created::note_drawn(&p.key);
            }
            if let Some(base) = &p.base {
                // The next start makes the variant with its pipeline ([`listed`]).
                super::created::note_quad(&base.key);
            }
            return true;
        }
    }
    false
}

/// Non-blocking peek: returns the host pipeline only if already compiled,
/// without queuing, waiting, or advancing drop/quad tracking.
pub(crate) fn peek(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let ptr = p.made_pinned.load(Ordering::Acquire);
    if !ptr.is_null() {
        // SAFETY: once `made_pinned` is non-null, `ever_borrowed` is set and
        // `p.made` permanently retains the `Arc<HostPipeline>`.
        return Some(unsafe { &*ptr });
    }
    if p.made_state.load(Ordering::Acquire) != MADE_READY {
        return None;
    }
    p.pin_ready()
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    let ptr = p.made_pinned.load(Ordering::Acquire);
    if !ptr.is_null() {
        note_first_ask(p);
        // SAFETY: see `peek`.
        return Some(unsafe { &*ptr });
    }
    match p.made_state.load(Ordering::Acquire) {
        MADE_READY => {
            if let Some(host) = p.pin_ready() {
                note_first_ask(p);
                return Some(host);
            }
        }
        MADE_FAILED => {
            note_first_ask(p);
            return None;
        }
        _ => {}
    }
    let frame = crate::frame::current();
    if note_first_ask(p) {
        #[cfg(feature = "diagnostics")]
        let _ = p.evidence.requested_at.set(Instant::now());
    }
    // Pin against eviction before queueing or waiting on behalf of a draw.
    p.ever_borrowed.store(true, Ordering::Release);
    start(p, REQUESTED);
    if p.shaders.iter().any(|shader| shader.cull) {
        wait_for(p, frame);
    } else if waits_for_all() {
        // Non-lasting quad mask variants seamlessly fall back to their base
        // pipeline (`draw::State::quad_pipeline`) while workers finish building
        // them (#1640), eliminating multi-second title-thread stalls.
        let skip_quad = p.base.is_some() && !p.lasting() && !quad_variant_waits();
        if !skip_quad && (!p.is_async_geometry() || wait_all_graphics()) {
            wait_for(p, frame);
        }
    } else {
        wait(p, frame);
        if !p.is_settled() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
            wait_lasting(p, frame);
        }
    }
    let settled = p.is_settled();
    #[cfg(feature = "replay")]
    if !settled && crate::capture::folder().is_some() {
        // A queue snapshot cannot distinguish a missing base draw from a
        // quad variant using its base fallback. Bound the visual trace.
        static MISSES: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
        let mut seen = MISSES.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 128 && !seen.contains(p.key()) {
            seen.insert(p.key().to_owned());
            drop(seen);
            tracing::info!(
                frame, key = %p.key(), geometry = p.is_async_geometry(), tier = p.preload_tier(),
                warmed = p.warmed.load(Ordering::Relaxed), state = ?p.pending_state(), quad = p.base.is_some(),
                "capture: requested pipeline still unavailable"
            );
        }
    }
    if !settled {
        return None;
    }
    p.pin_ready()
}

/// `LARP_WAIT_PIPELINES=1` forces synchronous waits even on depth-tested world
/// geometry and shadow PSOs (useful for deterministic benchmarks or debugging).
fn wait_all_graphics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_WAIT_PIPELINES").is_some_and(|v| v == "1"))
}

/// `LARP_QUAD_VARIANT_WAIT=1` restores synchronous waiting on non-lasting quad
/// mask PSO variants (#1640). Off by default so draws fall back to the base PSO
/// while background workers compile unseen variants.
fn quad_variant_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_QUAD_VARIANT_WAIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("pipelines: draws wait for their quad mask variant being made (LARP_QUAD_VARIANT_WAIT)");
        }
        on
    })
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; `crate::host`). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_D3D12_DEBUG").is_some()
            && std::env::var_os("LARP_D3D12_GBV").is_some()
    })
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    feeder();
    if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    let made_here_flag = claim(p);
    if made_here_flag {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        make_here(p);
    } else if !p.is_settled() {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        let _waiter = DoneWaiter::enter();
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Duration::from_secs(60);
        while !p.is_settled() {
            held = done.wait_timeout(held, Duration::from_secs(1)).unwrap_or_else(|e| e.into_inner()).0;
            if started.elapsed() >= said {
                said *= 2;
                tracing::warn!(
                    s = started.elapsed().as_secs(),
                    being_made = waiting(),
                    shaders = ?p.shaders,
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }
        }
    }
    let waited = started.elapsed();
    crate::host::note_hitch_us(crate::host::HITCH_PSO_WAIT, waited.as_micros() as u64);
    if waited >= Duration::from_millis(50) {
        let kind = if p.computes() {
            "compute"
        } else if p.lasting() {
            "bake"
        } else if p
            .graphics_state()
            .is_some_and(GraphicsState::is_depth_tested_geometry)
        {
            "graphics_depth"
        } else {
            "graphics_no_depth"
        };
        let rts = p
            .graphics_state()
            .map_or(0, |g| g.targets.NumRenderTargets);
        tracing::info!(
            ms = waited.as_millis() as u64,
            kind,
            rts,
            made_here = made_here_flag,
            frame,
            being_made = waiting(),
            shaders = ?p.shaders,
            key = %p.key(),
            prior_draw = super::created::hex16(p.key()).is_some_and(|k| prior_draws().contains(&k)),
            tier = p.preload_tier(),
            warmed = p.warmed.load(Ordering::Relaxed),
            "pipeline: stall on draw/dispatch"
        );
    }
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (2.3 s with
/// every pipeline loaded from its blob in one run; with the blobs refused
/// and compiled anew, 88 s in another, and three more were ended by
/// the watchdog 30 s into it with no wait of ours under way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        // The entry further back is passed over once a worker has taken it.
        queue.requested.push_front(p.clone());
    }
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones. In one run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
fn claim(p: &Pending) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (in one run
/// title threads made the last ones of world entry, and the "all
/// made" line after it never came).
fn make_here(p: &Pending) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    p.make_caught();
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    finished();
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: AtomicU64 = AtomicU64::new(0);
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// Whether any pipeline compiler worker or title thread is currently compiling
/// (safety gate for `drivercache` `VirtualUnlock`).
pub(crate) fn busy() -> bool {
    making_now() > 0
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        bump(p);
        until_made(p, left);
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    #[cfg(feature = "diagnostics")]
    p.evidence.budget_wait_us.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    let kept = p.is_settled();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    if p.is_settled() {
        return;
    }
    let started = Instant::now();
    let _waiter = DoneWaiter::enter();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !p.is_settled() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let map = shared.get_or_insert_with(HashMap::new);
    if let Some(existing) = map.get(&p.key) {
        return Arc::clone(existing);
    }
    let key = p.key.clone();
    let arc = Arc::new(p);
    map.insert(key, Arc::clone(&arc));
    arc
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES` or `depth_of_field = off` DoF composite).
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none()
        && !p.shaders.is_empty()
        && !super::is_dof_noop_shaders(&p.shaders, p.graphics.as_deref())
    {
        start(p, QUEUED);
    }
}

/// Lazy mode skips replay of the full creation list. Still prepare the
/// pipelines a cutscene cannot afford to wait on during its first shots.
fn lazy_pipelines() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_LAZY_PIPELINES")
            .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
    })
}

/// Share one snapshot with the list reader. A title creation can win the
/// race with listed() and put a pipeline on the workers' queue first.
/// Mark it *before* either path can warm and discard a previously used PSO.
fn prior_draws() -> &'static super::created::KeySet {
    static DRAWN: OnceLock<Arc<super::created::KeySet>> = OnceLock::new();
    DRAWN.get_or_init(super::created::drawn).as_ref()
}

fn prior_quads() -> &'static super::created::KeySet {
    static QUADS: OnceLock<Arc<super::created::KeySet>> = OnceLock::new();
    QUADS.get_or_init(super::created::quads).as_ref()
}

// Whiskey v0.1.1 (@frizzynero) identified these exact stage pairs and
// the 8755... mesh. The other mesh blocked a local first draw at zero RTs.
// A material using the same mesh is a different candidate.
fn cut_pair(a: (&str, &str), b: (&str, &str)) -> bool {
    let (first, pixel) = match (a, b) {
        (stage, ("pixel", ps)) | (("pixel", ps), stage) => (stage, ps),
        _ => return false,
    };
    matches!((first, pixel),
        // Three open-world first-use stalls (625-1286 ms). Ten recorded
        // state combinations. Use the exact pair, never all materials of a mesh.
        (("mesh", "d04087a4bd8de86b"), "31d101adb46262b6") |
        (("mesh", "70c4f59493d78540"), "3212e1d185104746") |
        (("mesh", "d04087a4bd8de86b"), "d5ac07c00db5790d") |
        // First visits to the full-coverage UHD shop and following scene.
        (("mesh", "674e860f9713b8ce"), "fb93cb23cbe58dc0") |
        (("mesh", "c0b56ee903fc6dfb"), "87649fe3f22a8ade") |
        (("mesh", "235e56869c1ea883"), "62f761fb777fc811") |
        (("mesh", "437f1c94d0cac7d3"), "fc1cab9b70dd327a") |
        (("mesh", "5fa075058694eb75"), "de9dbcece5957319") |
        (("mesh", "190b97af9168d89f"), "498ee7c94137af1e") |
        (("vertex", "0260409b066ffdbe"), "cf9264a021fd83a4") |
        (("vertex", "0260409b066ffdbe"), "4144eaa5e864f64c") |
        (("mesh", "49c2ee5f1a758bf0"), "726bf0324e615ffd") |
        (("vertex", "dfafaf385b2f94e8"), "3fcf2e878b000017") |
        (("mesh", "f967ec7ce0b9a469"), "7e32d16aaae63999") |
        (("mesh", "afa8b72f7a6e0236"), "5a85914b4dbf77fa") |
        (("vertex", "6afab03d484fdba3"), "397891dd39597b0b") |
        (("mesh", "51143b3b48a006c2"), "5a85914b4dbf77fa") |
        (("vertex", "f9d0d11bffca1372"), "84115dd138edbac6")
    )
}

/// Leave room for the observed mesh even when many material states are
/// listed first. Apply the same limits before resolving and at admission.
fn cut_limit<'a>(
    mut stages: impl Iterator<Item = (&'a str, &'a str)>,
    zero_targets: impl Fn() -> bool,
) -> usize {
    match (stages.next(), stages.next(), stages.next()) {
        (Some(("mesh", "308fb94acd6bff45")), None, None) if zero_targets() => CUT_LIMIT,
        (Some(("mesh", "87558b78c7580ac2")), None, None) if zero_targets() => CUT_LIMIT - 8,
        (Some(a), Some(b), None) if cut_pair(a, b) => CUT_LIMIT - 8,
        _ => 0,
    }
}

// Keep the two experiments independent and opt-in. The old drawn-only,
// off and explicit broad modes retain their existing semantics.
#[derive(Clone, Copy, Default)]
struct Predictions {
    cuts: bool,
    siblings: bool,
}

fn predictions() -> Predictions {
    static PLAN: OnceLock<Predictions> = OnceLock::new();
    *PLAN.get_or_init(|| {
        let enabled = |name| std::env::var_os(name).is_some_and(|v| v == "1");
        let cuts = enabled("LARP_CUT_PSO_PRELOAD");
        let siblings = enabled("LARP_WARM_SIBLINGS");
        if (cuts || siblings) && preload_no_depth_mode() == PreloadNoDepthMode::Auto {
            Predictions { cuts, siblings }
        } else {
            Predictions::default()
        }
    })
}

// Per process, base PSOs only. Avoid the much broader 1,536-sibling
// working set and never manufacture quad history from a prediction.
const CUT_LIMIT: usize = 64;
const SIBLING_LIMIT: usize = 128;
static CUTS: AtomicUsize = AtomicUsize::new(0);
static PREDICTIONS_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn prediction_room(memory: Option<(u64, u64)>, card: Option<crate::cardmem::Figures>) -> bool {
    memory.is_some_and(|(commit, ram)| commit.min(ram) >= PRELOAD_UNSEEN_FLOOR_BYTES)
        && card.is_some_and(|f| f.target().saturating_sub(f.used) >= f.reserve())
}

fn mark_prediction(p: &Pending, lazy: bool, cuts: bool, sibling: bool, count: &AtomicUsize) {
    if p.computes() || p.base.is_some() {
        return;
    }
    let tier = p.preload_tier();
    if tier == TIER_DRAWN || tier == TIER_PREDICTED || (!lazy && tier == TIER_NO_DEPTH_SHADOW) {
        return;
    }
    let limit = if cuts {
        cut_limit(
            p.shaders.iter().map(|s| (s.stage, s.hash.as_str())),
            || p.graphics.as_ref().is_none_or(|g| g.targets.NumRenderTargets == 0),
        )
    } else {
        0
    };
    if limit != 0 {
        // The list reader and the title may race to admit the same key.
        if count.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < limit).then_some(n + 1)).is_err() {
            return;
        }
    } else if !sibling || !matches!(tier, TIER_NONE | TIER_NO_DEPTH_OTHER) {
        return;
    }
    if p.preload_tier.compare_exchange(tier, TIER_PREDICTED, Ordering::Relaxed, Ordering::Relaxed).is_err()
        && limit != 0
    {
        count.fetch_sub(1, Ordering::Relaxed);
    }
}

fn preload_on_creation(lazy: bool, compute: bool, tier: u8) -> bool {
    !lazy || compute || matches!(tier, TIER_DRAWN | TIER_PREDICTED)
}

/// Compute dispatches are synchronous. Deferring them to their first
/// dispatch can cost seconds of the opening sequence while its clock runs.
/// In lazy mode use the title's own two creation batches, with the usual
/// startup workers and render-phase fence, without replaying every permutation.
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static START: std::sync::Once = std::sync::Once::new();
    let lazy = lazy_pipelines();
    let plan = predictions();
    START.call_once(|| {
        let replay_drawn = lazy
            && std::env::var_os("LARP_LAZY_DRAWN_REPLAY").is_some_and(|v| v == "1")
            && preload_floor_for(preload_no_depth_mode(), TIER_DRAWN).is_some()
            && (!prior_draws().is_empty() || !prior_quads().is_empty());
        let predict_list = plan.cuts || (plan.siblings && !prior_draws().is_empty());
        if lazy && !replay_drawn && !predict_list {
            set_worker_phase(&HOLD, true);
            tracing::info!(drawn = prior_draws().len(), "pipelines: selective startup for lazy compilation");
            progress();
        } else {
            listed(lazy, replay_drawn, plan);
        }
    });
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    if !p.computes() && super::created::hex16(p.key()).is_some_and(|k| prior_draws().contains(&k)) {
        p.mark_preload_drawn();
    } else if plan.cuts {
        mark_prediction(&p, lazy, true, false, &CUTS);
    }
    if preload_on_creation(lazy, p.computes(), p.preload_tier()) {
        queue(&p);
    }
    if lazy && !p.computes() && super::created::hex16(p.key()).is_some_and(|k| prior_quads().contains(&k)) {
        let q = shared(Pending::quad_of(&p));
        q.mark_preload_drawn();
        queue(&q);
    }
    p
}

/// Quad history names the recorded stages. A shared shader keeps the stage
/// it was first resolved under, which can differ from this record's stage.
/// Reuse the completed key only for identical inputs (mlmarcus, LarpCity #2905).
fn listed_quad_key<'a>(recorded: &[(&str, String)], p: &'a Pending) -> Cow<'a, str> {
    let names = recorded.iter().map(|(stage, hash)| (*stage, hash.as_str()));
    if names.clone().eq(p.shaders.iter().map(|s| (s.stage, s.hash.as_str()))) {
        Cow::Borrowed(p.key())
    } else {
        Cow::Owned(key_of(names, p.graphics.as_deref()))
    }
}

/// A quad draw also uses the base pipeline. Older histories may contain
/// just the base in quad-pipelines.txt or just the variant's drawn key.
fn drawn_history(
    key: &str,
    drawn: &super::created::KeySet,
    quads: &super::created::KeySet,
) -> (bool, bool) {
    let base = super::created::hex16(key);
    let in_quads = base.is_some_and(|k| quads.contains(&k));
    let variant = in_quads
        || super::created::hex16(&quad_key(key)).is_some_and(|k| drawn.contains(&k));
    (variant || base.is_some_and(|k| drawn.contains(&k)), variant)
}

/// Select by recorded stage names and original state before resolving any
/// containers. Exact history never consumes the optional prediction budget.
fn select_lazy(
    list: &mut Vec<super::created::Listed>,
    history: Option<(&super::created::KeySet, &super::created::KeySet)>,
    siblings: &super::created::KeySet,
    predict_cuts: bool,
) {
    let mut cuts = 0;
    list.retain(|record| {
        if record.shaders.is_empty() || matches!(record.shaders.as_slice(), [only] if only.0 == "compute") {
            return false;
        }
        if history.is_some() || !siblings.is_empty() {
            let key = record.key();
            if super::created::hex16(&key).is_some_and(|k| siblings.contains(&k))
                || history.is_some_and(|(drawn, quads)| drawn_history(&key, drawn, quads).0)
            {
                return true;
            }
        }
        if predict_cuts && cuts < cut_limit(
            record.shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())),
            || record.graphics().is_none_or(|g| g.targets.NumRenderTargets == 0),
        ) {
            cuts += 1;
            return true;
        }
        false
    });
}

/// Queues the pipelines the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// With each listed pipeline the quad mask variant ([`Pending::quad_of`])
/// if it draws to a target set a variant was drawn with. The title sets a
/// quad sample mask for the fading draws of its G-buffer draw lists, LOD
/// cross-fades and entity alpha, and one title pipeline serves its masked
/// and unmasked draws:
/// which pipelines fade is said only at the draw, but a creation
/// says what it draws to. In one run 382 of the 451 pipelines with a
/// variant drew to the two six-target sets, which 6,924 of the listed
/// creations do. Lazy replay uses exact mask history. Optional predictions
/// add only bounded base keys before loading any shader containers.
fn listed(lazy: bool, replay_drawn: bool, plan: Predictions) {
    let listing = Listing::begin(&LISTING);
    set_worker_phase(&HOLD, true);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(move || {
        // Keep listing below normal priority so it does not compete with title threads
        // (larpcity-neo 110b2b1a87, GPL-3.0-or-later).
        #[cfg(windows)]
        // SAFETY: current thread pseudo-handle is always valid.
        unsafe {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            };
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
        let _listing = listing;
        let began = Instant::now();
        // Before any listed pipeline is queued: those it names with a blob on
        // disk are passed over undescribed (`Pending::make`).
        if !lazy {
            super::manifest::load();
        }
        let predict = (plan.cuts || plan.siblings)
            && prediction_room(avail_memory_headroom(), crate::cardmem::fresh_figures());
        if lazy && !replay_drawn && !predict {
            tracing::info!("pipelines: skipped prediction replay for lack of memory headroom");
            return;
        }
        let mut list = super::created::list();
        let with_variant = prior_quads();
        let drawn_keys = prior_draws();
        let count = list.len();
        let siblings = if predict && plan.siblings {
            super::created::sibling_keys(&list, drawn_keys, SIBLING_LIMIT)
        } else {
            super::created::KeySet::new()
        };
        // Some world geometry is created for the first time mid-drive.
        // Lazy creation alone cannot prepare it before the immediate draw.
        // Filter before resolving shaders so unused permutations retain
        // neither a container nor a shared Pending for the entire session.
        let mut containers = if lazy {
            let history = replay_drawn.then_some((drawn_keys, with_variant));
            select_lazy(&mut list, history, &siblings, predict && plan.cuts);
            let hashes = list.iter().flat_map(|record| record.shaders.iter().map(|(_, h)| h.as_str())).collect();
            super::created::selected_containers(&hashes)
        } else {
            super::created::containers()
        };
        let selected = list.len();
        let stored_shaders = containers.len();
        let mut target_sets = HashSet::new();
        let [mut queued, mut variants, mut without_shader, mut drawn_marked] = [0u64; 4];
        let resolved = list.into_iter().filter_map(|listed| {
            let shaders: Option<Vec<Arc<Shader>>> = listed
                .shaders
                .iter()
                .map(|(stage, hash)| containers.get_mut(hash).map(|stored| stored.resolve(stage)))
                .collect();
            let Some(shaders) = shaders else {
                // Even an unavailable shader can identify targets for other records.
                if !lazy && !with_variant.is_empty()
                    && super::created::hex16(&listed.key()).is_some_and(|k| with_variant.contains(&k))
                    && let Some(g) = listed.graphics()
                {
                    target_sets.insert(g.target_set());
                }
                without_shader += 1;
                return None;
            };
            let (graphics, described) = listed.graphics_described();
            let p = Pending::new_described(shaders, graphics, described.as_deref());
            if lazy && listed_quad_key(&listed.shaders, &p).as_ref() != p.key() {
                // A shared container resolved with a different stage.
                // Let live creation supply this record instead.
                without_shader += 1;
                return None;
            }
            if !lazy && !with_variant.is_empty()
                && let Some(g) = &p.graphics
                && super::created::hex16(listed_quad_key(&listed.shaders, &p).as_ref())
                    .is_some_and(|k| with_variant.contains(&k))
            {
                target_sets.insert(g.target_set());
            }
            Some(shared(p))
        });
        let mut related_preloads = 0;
        let mut enqueue = |p: Arc<Pending>, variant: bool| {
            let key16 = super::created::hex16(p.key());
            if (lazy && variant) || key16.is_some_and(|k| drawn_keys.contains(&k)) {
                p.mark_preload_drawn();
                drawn_marked += 1;
            } else if predict {
                let sibling = key16.is_some_and(|k| siblings.contains(&k));
                mark_prediction(&p, lazy, plan.cuts, sibling, &CUTS);
                if sibling && p.preload_tier() == TIER_PREDICTED {
                    related_preloads += 1;
                }
            }
            if !preload_on_creation(lazy, p.computes(), p.preload_tier()) {
                return;
            }
            queue(&p);
            queued += 1;
            if variant {
                let q = shared(Pending::quad_of(&p));
                if lazy || super::created::hex16(q.key()).is_some_and(|k| drawn_keys.contains(&k)) {
                    q.mark_preload_drawn();
                    drawn_marked += 1;
                }
                queue(&q);
                variants += 1;
            }
        };
        if lazy {
            for p in resolved {
                let (_, variant) = drawn_history(p.key(), drawn_keys, with_variant);
                enqueue(p, variant);
            }
        } else if with_variant.is_empty() {
            resolved.for_each(|p| enqueue(p, false));
        } else {
            // A late record can select an earlier pipeline. Consume the list
            // into shared handles, releasing its shader names as we go, then
            // queue bases and variants in the original order.
            let pending: Vec<_> = resolved.collect();
            for p in pending {
                let variant = !target_sets.is_empty()
                    && p.graphics.as_ref().is_some_and(|g| target_sets.contains(&g.target_set()));
                enqueue(p, variant);
            }
        }
        tracing::info!(
            listed = count,
            drawn_only = lazy && replay_drawn && !predict,
            related_preloads,
            selected,
            stored_shaders,
            queued,
            quad_mask_variants = variants,
            drawn_preloads = drawn_marked,
            their_target_sets = target_sets.len(),
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
    }
    progress();
}

/// The once-only reader can still be resolving its first job when the
/// live creation queue empties. Register before spawning. Dropping the
/// closure on spawn failure or unwinding the reader also clears the gate.
static LISTING: AtomicBool = AtomicBool::new(false);

struct Listing<'a>(&'a AtomicBool);

impl<'a> Listing<'a> {
    fn begin(active: &'a AtomicBool) -> Self {
        active.store(true, Ordering::Release);
        Self(active)
    }
}

impl Drop for Listing<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn phases_pending(listing: &AtomicBool, waiting: &AtomicU64) -> bool {
    // Observe the reader's final submissions before sampling the counter.
    listing.load(Ordering::Acquire) || waiting.load(Ordering::Relaxed) != 0
}

/// Initial compilation stays in burst mode through the first uninterrupted
/// empty interval, including when the player has already pressed Start.
static HOLD: AtomicBool = AtomicBool::new(false);

pub(super) fn startup_active() -> bool {
    HOLD.load(Ordering::Relaxed)
}

fn end_startup() {
    set_worker_phase(&HOLD, false);
    prebind::finish();
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);
const HOLD_STUCK: Duration = Duration::from_secs(180);
static STUCK: AtomicBool = AtomicBool::new(false);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

// A worker may pick up a previously drawn pipeline during the constructor,
// before AT_PHASES is set. The scope only enables memory recovery. Keep the
// worker caps, menu gate, priorities and watchdog tied to their own phases.
#[derive(Default)]
struct PhasePreloads(AtomicUsize);

impl PhasePreloads {
    fn during<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Active<'a>(&'a AtomicUsize);
        impl Drop for Active<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        self.0.fetch_add(1, Ordering::Relaxed);
        let _active = Active(&self.0);
        f()
    }

    fn enabled(&self, bulk: bool) -> bool {
        bulk || self.0.load(Ordering::Relaxed) != 0
    }
}

static PHASE_PRELOADS: PhasePreloads = PhasePreloads(AtomicUsize::new(0));

/// Include both the title's creation calls and the subsequent host wait in
/// the first cache check, even if the initial menu queue drained earlier.
pub fn with_render_phase_preloads<R>(create_and_wait: impl FnOnce() -> R) -> R {
    PHASE_PRELOADS.during(create_and_wait)
}

pub(crate) fn recovering_preloads() -> bool {
    PHASE_PRELOADS.enabled(bulk_building())
}

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    feeder();
    set_worker_phase(&AT_PHASES, true);
    sync_driver_compiler_priority(true);
    while phases_pending(&LISTING, &WAITING) && !STUCK.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(50));
    }
    set_worker_phase(&AT_PHASES, false);
    sync_driver_compiler_priority(false);
    super::shed_dxil();
    let held_ms = began.elapsed().as_millis() as u64;
    super::blobs::report_cache_reuse("render phases");
    tracing::info!(
        queued_at_its_start = waiting,
        ms = held_ms,
        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
        manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
        kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
        preload_ram_skipped = PRELOAD_RAM_SKIPPED.load(Ordering::Relaxed),
        kept_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
        cut_preloads = CUTS.load(Ordering::Relaxed),
        predictions_skipped = PREDICTIONS_SKIPPED.load(Ordering::Relaxed),
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
    #[cfg(feature = "replay")]
    if let Some(dir) = crate::capture::folder() {
        capture_ready_graphics(dir);
    }
}

/// A clean queue alone cannot prove a particular missing draw was fixed.
/// Record successful graphics PSOs at the phase fence for visual runs.
#[cfg(feature = "replay")]
fn capture_ready_graphics(dir: &std::path::Path) {
    use std::io::Write;
    let mut keys: Vec<_> = SHARED.lock().unwrap_or_else(|e| e.into_inner())
        .iter().flat_map(|map| map.values())
        .filter(|p| !p.computes() && p.is_ready())
        .map(|p| p.key().to_owned()).collect();
    keys.sort_unstable();
    let path = dir.join("phase-ready-graphics.txt");
    if let Err(error) = std::fs::File::create_new(&path)
        .and_then(|mut f| f.write_all(keys.join("\n").as_bytes()))
    {
        tracing::warn!(%error, "capture: could not record ready graphics pipelines");
    }
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// One left the queue made.
fn finished() {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
}

/// `LARP_HIDE_PIPELINE_BANNER`: hides the top-of-screen "Compiling pipelines"
/// progress banner while keeping startup holding and background compilation intact.
fn hide_pipeline_banner() -> bool {
    static HIDE: OnceLock<bool> = OnceLock::new();
    *HIDE.get_or_init(|| {
        std::env::var("LARP_HIDE_PIPELINE_BANNER").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

// Adapted from hodenbaer #1201. New submissions can replace completed
// jobs between samples, leaving the queue length unchanged.
#[derive(Default)]
struct StallWatch {
    last: (u64, u64),
    since: Option<Instant>,
}

impl StallWatch {
    fn check(&mut self, waiting: u64, finished: u64, now: Instant, report: impl FnOnce() -> bool) {
        if (waiting, finished) != self.last {
            self.last = (waiting, finished);
            self.since = (waiting != 0).then_some(now);
        } else if let Some(since) = self.since
            && now.duration_since(since) >= Duration::from_secs(30)
            && report()
        {
            self.since = None;
        }
    }
}

const STALLED_TAIL: usize = 4;

fn stalled_jobs(
    map: &HashMap<String, Arc<Pending>>,
    startup: bool,
) -> Option<Vec<(&'static str, Arc<Pending>)>> {
    // A single job can stall a full startup listing (#1142) before it
    // enters the driver. Once per stall, look through the whole startup
    // map. Keep the smaller bound during gameplay to limit lock time.
    if !startup && map.capacity() > 4096 {
        return None;
    }
    Some(
        map.values()
            .filter_map(|p| Some((p.pending_state()?, p.clone())))
            .take(STALLED_TAIL)
            .collect(),
    )
}

fn report_stall(waiting: u64, finished: u64) -> bool {
    if waiting > STALLED_TAIL as u64 {
        // A large backlog (#1142) says little about which jobs are active.
        // Avoid both the shared map scan and the driver registry lock.
        tracing::warn!(
            waiting, finished,
            workers = WORKERS.load(Ordering::Relaxed),
            workers_making = BUSY.load(Ordering::Relaxed),
            title_threads_making = HERE_NOW.load(Ordering::Relaxed),
            listing = LISTING.load(Ordering::Relaxed),
            hold = HOLD.load(Ordering::Relaxed),
            at_phases = AT_PHASES.load(Ordering::Relaxed),
            "pipelines: no progress for 30 seconds"
        );
        return true;
    }
    let Ok(shared) = SHARED.try_lock() else { return false };
    let pending = shared.as_ref().and_then(|map| stalled_jobs(map, recovering_preloads()));
    drop(shared);
    tracing::warn!(
        waiting, finished, pending_keys_available = pending.is_some(),
        sampled_pending = pending.as_ref().map_or(0, Vec::len),
        driver = %super::blobs::stall_note(),
        "pipelines: no progress for 30 seconds"
    );
    for (state, p) in pending.into_iter().flatten() {
        tracing::warn!(state, key = %p.key, shaders = ?p.shaders, "pipelines: still pending");
    }
    true
}

fn pipeline_banner_visible(
    banner: &str,
    hidden: bool,
    hold: bool,
    at_phases: bool,
    waiting: u64,
    of: u64,
) -> bool {
    // The menu hold can end before the title waits for its second batch.
    // Only the default mode uses a batch threshold to avoid flashes in play.
    const SHOWN_FROM: u64 = 10;
    if hidden || matches!(banner, "off" | "0") {
        return false;
    }
    let eligible = if banner == "startup" { at_phases } else { of >= SHOWN_FROM };
    hold || (waiting != 0 && eligible)
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty, and that ends the hold.
fn progress() {
    let banner = std::env::var("LARP_PIPELINE_BANNER").unwrap_or_default().trim().to_ascii_lowercase();
    let hide_banner = hide_pipeline_banner();
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(move || {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut empty_since: Option<Instant> = None;
        let mut shown = None;
        let mut stall = StallWatch::default();
        let mut still = (FINISHED.load(Ordering::Relaxed), Instant::now());
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let waiting = WAITING.load(Ordering::Relaxed);
            let finished = FINISHED.load(Ordering::Relaxed);
            let made = finished.saturating_sub(batch_from);
            let of = made + waiting;
            let hold = HOLD.load(Ordering::Relaxed);
            // Report once per stall, even with the banner hidden.
            stall.check(waiting, finished, Instant::now(), || report_stall(waiting, finished));
            if finished != still.0 || waiting == 0 {
                still = (finished, Instant::now());
                STUCK.store(false, Ordering::Relaxed);
            } else if !STUCK.load(Ordering::Relaxed) && still.1.elapsed() >= HOLD_STUCK {
                tracing::warn!(
                    waiting,
                    s = HOLD_STUCK.as_secs(),
                    workers_busy = BUSY.load(Ordering::Relaxed),
                    title_threads_making = HERE_NOW.load(Ordering::Relaxed),
                    "pipelines: none was made for this long with these still waiting; the title is held for them no more"
                );
                STUCK.store(true, Ordering::Relaxed);
                if hold {
                    end_startup();
                }
            }
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && !phases_pending(&LISTING, &WAITING) && since.elapsed() >= HOLD_EMPTY {
                    end_startup();
                    sync_driver_compiler_priority(false);
                    super::blobs::startup_drained();
                    tracing::info!(
                        made,
                        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
                        kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
                        kept_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
                        preload_ram_skipped = PRELOAD_RAM_SKIPPED.load(Ordering::Relaxed),
                        "pipelines: startup queue drained, switching to steady workers"
                    );
                    super::shed_dxil();
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = FINISHED.load(Ordering::Relaxed);
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    continue;
                }
            } else {
                empty_since = None;
            }
            let at_phases = AT_PHASES.load(Ordering::Relaxed);
            let visible = pipeline_banner_visible(&banner, hide_banner, hold, at_phases, waiting, of);
            // Read the actual admission decision, including its recovery
            // thresholds. Never poll Windows or hold QUEUE during rendering.
            let pressure = if visible && waiting != 0 && bulk_building() {
                QUEUE.lock().unwrap_or_else(|e| e.into_inner())
                    .pressure(WORKERS.load(Ordering::Relaxed) as usize)
            } else {
                None
            };
            if visible && shown != Some((made, of, pressure)) {
                shown = Some((made, of, pressure));
                crate::overlay::show_at_top(progress_panel(made, of, pressure));
            } else if !visible && shown.take().is_some() {
                crate::overlay::hide_top();
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        end_startup();
    }
}

/// The progress panel: the count, and a bar under it.
fn progress_panel(made: u64, of: u64, pressure: Option<Pressure>) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let count = format!("{made} / {of}");
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    let mut panel = Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: "Compiling pipelines".into(), tone: Tone::Text },
                    Span { column: COLUMNS - count.len() as u16, text: count, tone: Tone::Value },
                ],
            },
            Row {
                band: Band::Meter { parts: vec![(filled, crate::overlay::accent_rgb())], mark: None, thick: 4 },
                spans: Vec::new(),
            },
        ],
    };
    if let Some(Pressure { resource, slots }) = pressure {
        let resource = match resource {
            super::MemoryLimit::Commit => "Windows commit",
            super::MemoryLimit::Ram => "available RAM",
        };
        let workers = if slots == 1 { "worker" } else { "workers" };
        panel.rows.push(Row {
            band: Band::Plain,
            spans: vec![Span {
                column: 0,
                text: format!("Low {resource} - up to {slots} {workers}"),
                tone: Tone::Value,
            }],
        });
    }
    panel
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
fn wait(p: &Pending, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = WAIT_BUDGET.saturating_sub(spent.1);
        spent.1 += left;
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    // (A graphics pipeline takes a driver well under the budget mostly;
    // one made here can take longer, and the frame's budget is spent then.)
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        until_made(p, left);
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
    #[cfg(feature = "diagnostics")]
    p.evidence.budget_wait_us.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How far into the graphics lane [`Queue::pop`] looks for a pipeline
/// whose new shaders no other worker is compiling: a material's variants
/// run to more than 64 in the world's load.
const GRAPHICS_SCAN: usize = 256;

struct Queue {
    /// Compute pipelines, made ahead of the graphics variants: the slowest
    /// to make start with every worker free, not as the last few.
    compute_queued: VecDeque<Arc<Pending>>,
    /// Previously drawn, bake, and cull graphics pipelines (highest graphics
    /// preload priority).
    preload_drawn: VecDeque<Arc<Pending>>,
    /// Depth-only shadow casters (`graphics_no_depth`, `rts == 0`).
    preload_shadows: VecDeque<Arc<Pending>>,
    /// Remaining non-depth-tested graphics pipelines (`graphics_no_depth`).
    preload_other: VecDeque<Arc<Pending>>,
    queued: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Shaders whose first pipeline is still being made, and by which
    /// worker, until that worker pops again ([`Queue::done`]).
    compiling: Vec<(usize, usize)>,
    bulk_limit: BulkLimit,
    // Only opt-in reserves can grow the fitted pool. The first phase to
    // finish closes admission permanently, even during worker creation.
    recovery: Option<StartupRecovery>,
    reserves_retired: bool,
    // Tighter resource at the last worker admission check (#1195).
    tighter: super::MemoryLimit,
    // One shared grace interval for previously drawn graphics. An expired
    // deadline stays expired even if more jobs or workers arrive.
    preload_deadline: Option<Instant>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            compute_queued: VecDeque::new(),
            preload_drawn: VecDeque::new(),
            preload_shadows: VecDeque::new(),
            preload_other: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            compiling: Vec::new(),
            bulk_limit: BulkLimit::Full,
            recovery: None,
            reserves_retired: false,
            tighter: super::MemoryLimit::Ram,
            preload_deadline: None,
        }
    }

    /// Worker `worker` made what it popped last.
    fn done(&mut self, worker: usize) {
        self.compiling.retain(|&(w, _)| w != worker);
    }

    fn has_jobs(&self) -> bool {
        !(self.requested.is_empty() && self.compute_queued.is_empty()
            && self.preload_drawn.is_empty() && self.preload_shadows.is_empty()
            && self.preload_other.is_empty() && self.queued.is_empty())
    }

    fn finish_spawning(&mut self, initial: usize, started: usize) {
        if started > initial && !self.reserves_retired {
            self.recovery = Some(StartupRecovery::new(initial, started));
            tracing::info!(initial, ceiling = started, "host pipeline workers: startup recovery enabled");
        }
    }

    fn end_phase(&mut self, still_bulk: bool) {
        // Gameplay jobs can keep HOLD alive indefinitely after the fence.
        // Preserve the fitted burst and its memory limits until HOLD ends.
        self.reserves_retired = true;
        self.recovery = None;
        if !still_bulk {
            self.bulk_limit = BulkLimit::Full;
        }
    }

    fn retire_worker(&mut self, worker: usize, plan: &WorkerPlan, holding: bool) -> bool {
        if leaves(worker, plan.steady, holding) || (self.reserves_retired && worker >= plan.initial) {
            self.done(worker);
            return true;
        }
        false
    }

    fn pressure(&self, workers: usize) -> Option<Pressure> {
        // Parked reserves aren't evidence of low RAM or commit.
        let workers = self.recovery.as_ref().map_or(workers, |r| workers.min(r.slots));
        let slots = self.bulk_limit.slots(workers);
        (slots < workers && self.has_jobs()).then_some(Pressure {
            resource: self.tighter,
            slots,
        })
    }

    // Called under QUEUE immediately before claiming work, including
    // after a wakeup. No sleeping or driver work while holding this lock.
    fn pause_for_memory(&mut self, worker: usize, sample: impl FnOnce() -> Option<(u64, u64)>) -> bool {
        if worker == 0 || !self.has_jobs() {
            return false;
        }
        let available = sample();
        if let Some(sample) = available {
            self.tighter = super::MemoryLimit::tighter(sample);
        }
        let headroom = available.map(|(commit, phys)| commit.min(phys));
        let next = self.bulk_limit.update(headroom);
        if next != self.bulk_limit {
            self.bulk_limit = next;
            if let Some((commit, phys)) = available
                && next != BulkLimit::Full
            {
                static WARNED: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
                if !WARNED[usize::from(next == BulkLimit::Critical)].swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        avail_commit_mb = commit >> 20,
                        avail_phys_mb = phys >> 20,
                        workers = next.slots(usize::MAX),
                        "host pipeline workers: low Windows memory headroom, throttling bulk compile"
                    );
                }
            }
        }
        let slots = if let Some(recovery) = &mut self.recovery {
            recovery.observe(headroom, Instant::now());
            recovery.slots
        } else {
            usize::MAX
        };
        worker >= next.slots(slots)
    }

    // A transient DXCache mapping can consume the entire preload lane in
    // skipped blob hits before a trim frees RAM. Leave unrequested
    // work in QUEUED so it can still be promoted. Never delay a draw or a
    // compute job, or wait for commit pressure to be relieved by a trim.
    fn preload_delay(
        &mut self,
        floor: u64,
        now: Instant,
        sample: impl FnOnce() -> Option<(u64, u64)>,
    ) -> Option<Duration> {
        // Match pop's treatment of promoted and title-claimed entries.
        // Stale priority entries cannot bypass the grace or trigger it
        // when the last drawn pipeline was already claimed.
        while self.preload_drawn.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            self.preload_drawn.pop_front();
        }
        if self.preload_drawn.is_empty() {
            return None;
        }
        while self.requested.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != REQUESTED) {
            self.requested.pop_front();
        }
        while self.compute_queued.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            self.compute_queued.pop_front();
        }
        if !self.requested.is_empty() || !self.compute_queued.is_empty() {
            return None;
        }
        if self.preload_deadline.is_some_and(|end| now >= end) {
            return None;
        }
        let (commit, ram) = sample()?;
        let needed = if self.preload_deadline.is_some() { floor + PRELOAD_RECOVERY_MARGIN } else { floor };
        if commit < floor || ram >= needed {
            return None;
        }
        // Two 1 s samples on the cache worker plus a short allowance for
        // the first mapped pages. Polling is bounded even on a busy host.
        let end = *self.preload_deadline.get_or_insert_with(|| {
            tracing::info!(physical_mb = ram >> 20, "pipelines: briefly deferring drawn preloads under RAM pressure");
            now + Duration::from_millis(2500)
        });
        Some((end - now).min(Duration::from_millis(100)))
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        // A worker can release the PSO between queue()'s fast check and this lock.
        if prev >= priority || (priority == QUEUED && p.warmed.load(Ordering::Relaxed)) {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if p.computes() {
            self.compute_queued.push_back(p.clone());
        } else {
            match p.preload_tier() {
                TIER_DRAWN => self.preload_drawn.push_back(p.clone()),
                TIER_NO_DEPTH_SHADOW => self.preload_shadows.push_back(p.clone()),
                TIER_NO_DEPTH_OTHER | TIER_PREDICTED => self.preload_other.push_back(p.clone()),
                _ => self.queued.push_back(p.clone()),
            }
        }
        Some(prev == NOT_QUEUED)
    }

    fn begin(&mut self, worker: usize, p: &Pending) {
        for (key, started) in p.stage_keys() {
            // The queue lock serializes first use. Only a quad pixel
            // program has the low bit set in its stage key.
            let mask = 1 << (key & 1);
            let seen = started.load(Ordering::Relaxed);
            if seen & mask == 0 {
                started.store(seen | mask, Ordering::Relaxed);
                self.compiling.push((worker, key));
            }
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
    }

    fn pop_requested(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.done(worker);
        let p = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED)?;
        self.begin(worker, &p);
        Some(p)
    }

    #[cfg(test)]
    fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.pop_with(worker, true)
    }

    fn pop_with(&mut self, worker: usize, allow_unasked_warming: bool) -> Option<Arc<Pending>> {
        self.done(worker);
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let requested = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        // Compute pipelines ahead of graphics preloads (drawn -> rts=0 shadows
        // -> other graphics_no_depth -> async depth-tested geometry), using
        // lookahead to avoid compiling the same brand-new shader on two workers.
        let p = requested
            .or_else(|| {
                std::iter::from_fn(|| self.compute_queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
            })
            .or_else(|| Self::pop_from_graphics(&mut self.preload_drawn, &self.compiling))
            .or_else(|| Self::pop_from_graphics(&mut self.preload_shadows, &self.compiling))
            .or_else(|| Self::pop_from_graphics(&mut self.preload_other, &self.compiling))
            .or_else(|| {
                allow_unasked_warming
                    .then(|| Self::pop_from_graphics(&mut self.queued, &self.compiling))
                    .flatten()
            })?;
        self.begin(worker, &p);
        Some(p)
    }

    /// The first queued graphics pipeline in `lane` none of whose shaders
    /// another worker is compiling for the first time, within [`GRAPHICS_SCAN`]
    /// of the front; else the front one (larpcity/larp#4434: -14% cold CPU).
    fn pop_from_graphics(
        lane: &mut VecDeque<Arc<Pending>>,
        compiling: &[(usize, usize)],
    ) -> Option<Arc<Pending>> {
        while lane.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            lane.pop_front();
        }
        let at = if compiling.is_empty() {
            0
        } else {
            lane.iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p.stage_keys().any(|(k, _)| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(0)
        };
        lane.remove(at)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());

// A shared notify_one can wake a worker that cannot take the only queued PSO.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Work {
    Any,
    Requested,
    Parked,
}

impl Work {
    fn for_worker(worker: usize, cap: usize, requested_cap: usize, bulk: bool) -> Self {
        if bulk || worker < cap {
            Self::Any
        } else if worker < requested_cap {
            Self::Requested
        } else {
            Self::Parked
        }
    }

    fn wake_targets(priority: u8) -> &'static [Self] {
        if priority == REQUESTED {
            &[Self::Any, Self::Requested]
        } else {
            &[Self::Any]
        }
    }

    fn signal(self) -> &'static Condvar {
        static AVAILABLE: [Condvar; 3] = [const { Condvar::new() }; 3];
        &AVAILABLE[self as usize]
    }
}

fn logical_cpu_count() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
}

fn allow_in_world_unasked_warming(bulk: bool, logical_cpus: usize) -> bool {
    bulk || logical_cpus > 12
}

fn maybe_disable_background_processing() {
    if logical_cpu_count() > 12 {
        return;
    }
    static DISABLED: OnceLock<()> = OnceLock::new();
    DISABLED.get_or_init(|| {
        crate::host::disable_background_processing();
    });
}

fn set_worker_phase(flag: &AtomicBool, active: bool) {
    // Reclassify sleepers under the same lock as the eligibility check and wait.
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    flag.store(active, Ordering::Relaxed);
    let bulk = bulk_building();
    if !active {
        queue.end_phase(bulk);
    }
    for work in [Work::Any, Work::Requested, Work::Parked] {
        work.signal().notify_all();
    }
    drop(queue);
    if !active && !bulk {
        maybe_disable_background_processing();
    }
}

/// When all spawns failed, a draw must still serialize with a warm-up's
/// decision to release. Either the producer sees the request and keeps its
/// result, or the draw claims the released pipeline here. Drop the guard
/// before making it, since the release path also locks QUEUE.
fn claim_without_workers(p: &Pending, priority: u8) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
        || (priority == QUEUED && p.warmed.load(Ordering::Relaxed))
    {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if claim_without_workers(p, priority) {
            p.make_caught();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        for work in Work::wake_targets(priority) {
            work.signal().notify_one();
        }
    }
}

fn in_world_worker_cap_for(logical: usize) -> usize {
    if logical <= 12 {
        1
    } else {
        (logical / 6).clamp(1, 3)
    }
}

fn in_world_requested_cap_for(logical: usize, worker_cap: usize) -> usize {
    let cap = if logical <= 12 {
        2
    } else {
        (logical / 3).clamp(2, 3)
    };
    cap.max(worker_cap)
}

/// How many pipeline workers may run concurrently during active gameplay
/// (`!bulk_building()`): `1` on <= 12 logical CPUs and `(logical / 6).clamp(1, 3)`
/// on larger CPUs, overrideable via `LARP_IN_WORLD_PIPELINE_WORKERS`.
fn in_world_worker_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let default = in_world_worker_cap_for(logical);
        let cap = std::env::var("LARP_IN_WORLD_PIPELINE_WORKERS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.max(1))
            .unwrap_or(default);
        tracing::info!(in_world_cap = cap, logical, "host pipeline workers: in-world concurrency cap");
        cap
    })
}

fn in_world_requested_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        in_world_requested_cap_for(logical, in_world_worker_cap())
    })
}

/// Whether burst worker `index` leaves once startup compilation ends
/// (`index >= steady && !holding`).
fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

fn next(worker: usize, plan: &WorkerPlan) -> Option<Arc<Pending>> {
    let drawn_floor = drawn_preload_floor();
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let cap = in_world_worker_cap();
    let req_cap = in_world_requested_cap();
    loop {
        if queue.retire_worker(worker, plan, startup_active()) {
            return None;
        }
        let bulk = bulk_building();
        let mut headroom = None;
        let mut sample = || *headroom.get_or_insert_with(avail_memory_headroom);
        if bulk && queue.pause_for_memory(worker, &mut sample) {
            queue.done(worker);
            // Hand the wake to another eligible worker before parking. Worker
            // zero always drains, even if this was the only job enqueued.
            Work::Any.signal().notify_one();
            queue = Work::Parked.signal().wait_timeout(queue, Duration::from_millis(100))
                .unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        let work = Work::for_worker(worker, cap, req_cap, bulk);
        // At phase creation HOLD may have cleared. Only workers eligible
        // to pop a preload can wait here or consume a compute notification.
        if matches!(work, Work::Any) && crate::drivercache::pressure_check_pending()
            && PHASE_PRELOADS.enabled(bulk)
            && let Some(floor) = drawn_floor
            && let Some(delay) = queue.preload_delay(floor, Instant::now(), sample)
        {
            queue.done(worker);
            queue = work.signal().wait_timeout(queue, delay)
                .unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        let popped = match work {
            Work::Any => {
                queue.pop_with(worker, allow_in_world_unasked_warming(bulk, logical_cpu_count()))
            }
            Work::Requested => queue.pop_requested(worker),
            Work::Parked => {
                queue.done(worker);
                None
            }
        };
        if let Some(p) = popped {
            return Some(p);
        }
        queue = work.signal().wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

fn memory_status() -> Option<MemoryStatusEx> {
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut mem = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: valid initialized MEMORYSTATUSEX with dw_length == 64.
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem)
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
pub(crate) fn total_ram_gib() -> Option<u64> {
    memory_status().filter(|m| m.ull_total_phys > 0).map(|m| m.ull_total_phys >> 30)
}

// VGLALALA #1161, vodka-rdna #27 and v1.3.0 (#41, #47). The breakable-glass
// prepass can hang or crash amdxc64 on RDNA 2 and 4. Offline preparation
// and live creation must skip the same shader even with a cached blob.
static GLASS: GlassPolicy = GlassPolicy { device: AtomicU32::new(0), asked: OnceLock::new() };

#[derive(Default)]
struct GlassPolicy {
    device: AtomicU32,
    asked: OnceLock<Option<bool>>,
}

/// Called for the selected AMD adapter before starting pipeline workers.
pub(crate) fn set_glass_safe_device(device: u32) {
    GLASS.device.store(device, Ordering::Relaxed);
}

fn glass_safe_device(device: u32) -> bool {
    // Radeon RX display IDs from pciutils/pciids (vendor 1002). Use explicit
    // IDs because the RX 7600M XT (0x73F0) falls among the older Navi IDs.
    matches!(
        device,
        0x744C // Navi 31
        | 0x747E // Navi 32
        | 0x73F0 | 0x7480 | 0x7483 | 0x7499 | 0x749F // Navi 33
    )
}

fn glass_override(value: Result<String, std::env::VarError>) -> (Option<bool>, &'static str) {
    match value.as_deref().map(str::trim) {
        Ok("1") => (Some(true), "1"),
        Ok("0") => (Some(false), "0"),
        Err(std::env::VarError::NotPresent) => (None, "absent"),
        _ => (None, "invalid"),
    }
}

impl GlassPolicy {
    fn skip(
        &self,
        hash: &str,
        amd: bool,
        read: impl FnOnce() -> Result<String, std::env::VarError>,
    ) -> bool {
        if !amd || !hash.eq_ignore_ascii_case("cad3ecfdcdcf2a7d") {
            return false;
        }
        let device = self.device.load(Ordering::Relaxed);
        let safe = glass_safe_device(device);
        // Report what this process actually received on the first glass decision (#1142).
        let asked = self.asked.get_or_init(|| {
            let (asked, setting) = glass_override(read());
            let action = |compile| if compile { "compile" } else { "skip" };
            tracing::info!(
                device = format_args!("{device:#06x}"),
                default = action(safe),
                LARP_AMD_GLASS_PREPASS = setting,
                effective = action(asked.unwrap_or(safe)),
                "pipelines: AMD glass prepass policy"
            );
            asked
        });
        !asked.unwrap_or(safe)
    }
}

/// Mesh program at whose `DispatchMesh` AMD's RX 9000 driver loses the device
/// (page fault, 0x887A0006): skipped by default on RDNA 4 (`0x1002`, `device_id & 0xff00 == 0x7500`).
/// Ported from larp-amd `a8ec6b5a46` / `5414ec2a3b`, GPL-3.0-or-later.
const AMD_MESH_RX9000: &str = "06a8af4c912176a2";

/// Opt-in mesh program from a second RX 9070 XT crash record (`larp-amd #68`).
/// Skipped only when explicitly listed in `LARP_AMD_LEAVE_OUT`.
const AMD_MESH_ASKED: &str = "4cc64e0e379e2541";

/// Optional fallback hashes kept in `KEEP_INT_CALLS` (`by_hash.rs`): never
/// skipped by default; skip only if explicitly passed in `LARP_AMD_LEAVE_OUT`.
#[allow(dead_code)]
const AMD_OPTIONAL_KEEP_INT_FALLBACKS: [&str; 2] = ["a567b9ef845fb680", "878933b499cfa14d"];

fn amd_rx9000(device_id: u32) -> bool {
    device_id & 0xff00 == 0x7500
}

/// Programs left out on AMD by `LARP_AMD_LEAVE_OUT`:
/// - unset / empty / `default`: `06a8af4c912176a2` on RDNA 4 (`device_id & 0xff00 == 0x7500`)
/// - `off` / `0` / `none`: none
/// - comma-separated list of `default`, `on`/`1` (adds `06a8af4c912176a2` on any AMD card),
///   and 16-hex hashes (e.g. `default,4cc64e0e379e2541`, or optional fallback hashes
///   `a567b9ef845fb680`, `878933b499cfa14d` only when explicitly requested).
fn amd_leave_out_list(value: Option<&str>, rx9000: bool) -> Vec<String> {
    let value = value.map(str::trim).filter(|v| !v.is_empty()).unwrap_or("default");
    if matches!(value.to_ascii_lowercase().as_str(), "off" | "0" | "none") {
        return Vec::new();
    }
    let mut list = Vec::new();
    for token in value.split(',').map(|t| t.trim().to_ascii_lowercase()) {
        let add = match token.as_str() {
            "default" if rx9000 => AMD_MESH_RX9000.to_owned(),
            "default" => continue,
            "on" | "1" => AMD_MESH_RX9000.to_owned(),
            h if h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()) => token,
            _ => continue,
        };
        if !list.contains(&add) {
            list.push(add);
        }
    }
    list
}

fn amd_leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let ids = crate::host::host()
            .and_then(|h| h.nr_adapter())
            .map(|d| (d.VendorId, d.DeviceId));
        match ids {
            Some((0x1002, device)) => {
                amd_leave_out_list(std::env::var("LARP_AMD_LEAVE_OUT").ok().as_deref(), amd_rx9000(device))
            }
            _ => Vec::new(),
        }
    })
}

fn amd_leave_out_why(hash: &str) -> &'static str {
    match hash {
        AMD_MESH_RX9000 => {
            "AMD RX 9000: driver loses device at this mesh program dispatch (LARP_AMD_LEAVE_OUT=off draws it)"
        }
        AMD_MESH_ASKED => "AMD: named in LARP_AMD_LEAVE_OUT (mesh program of a second crash record)",
        "cad3ecfdcdcf2a7d" => "AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)",
        _ => "AMD: named in LARP_AMD_LEAVE_OUT",
    }
}

pub(crate) fn left_out_on_amd(hash: &str) -> bool {
    if larp_shader::emit::host_is_amd()
        && amd_leave_out().iter().any(|h| hash.eq_ignore_ascii_case(h))
    {
        return true;
    }
    GLASS.skip(hash, larp_shader::emit::host_is_amd(), || std::env::var("LARP_AMD_GLASS_PREPASS"))
}

/// The most pipeline workers a PC's physical memory lets compile concurrently
/// (~400–600 MB driver working set each; 32 GiB capped at 8 so PCs with
/// background apps open do not exhaust physical RAM and thrash the pagefile, #239).
fn memory_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 3,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 8,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// Steady worker count: three quarters of logical processors, capped by RAM.
fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    (logical * 3 / 4).clamp(2, 24).min(memory_cap(ram_gib)).max(2)
}

/// Startup menu-hold burst worker count: up to 100% of logical processors
/// (capped at 24 and by RAM) while the title waits at its menu; extra workers
/// past `steady` exit once the hold ends (`larpcity/larp`).
fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 24).min(memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

// AMD's driver compiler can crash with more than eight jobs in flight
// (larp #208). Keep explicit overrides and the lower memory caps.
fn worker_limits(logical: usize, ram_gib: Option<u64>, asked: Option<usize>, amd: bool) -> (usize, usize) {
    if let Some(n) = asked {
        return (n, n);
    }
    let cap = if amd { 8 } else { usize::MAX };
    (default_workers_for(logical, ram_gib).min(cap), hold_workers_for(logical, ram_gib).min(cap))
}

/// Free physical RAM each pipeline worker is sized for at the start
/// ([`fit_to_free_ram`]): a translation and the driver's compile, with the
/// title loading alongside (#244: 8 workers on a 32 GiB PC still ran it
/// out of physical RAM).
const PHYS_PER_WORKER: u64 = 3 << 29;

/// `(steady, while_held)` worker counts fitted to `avail_phys` bytes of free
/// physical RAM at the start: one per [`PHYS_PER_WORKER`] at most, never
/// under [`THROTTLED_WORKERS`] (nor over the counts given); as given when
/// it is not known.
fn fit_to_free_ram(counts: (usize, usize), avail_phys: Option<u64>) -> (usize, usize) {
    let (steady, while_held) = counts;
    let Some(avail) = avail_phys else {
        return counts;
    };
    let cap = usize::try_from(avail / PHYS_PER_WORKER).unwrap_or(usize::MAX).max(THROTTLED_WORKERS);
    (steady.min(cap), while_held.min(cap))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkerPlan {
    steady: usize,
    initial: usize,
    spawn: usize,
}

fn worker_plan(
    logical: usize,
    ram_gib: Option<u64>,
    asked: Option<usize>,
    amd: bool,
    avail_phys: Option<u64>,
    in_world: Option<usize>,
    recover: bool,
) -> WorkerPlan {
    let limits = worker_limits(logical, ram_gib, asked, amd);
    let (steady, initial) = if asked.is_some() { limits } else { fit_to_free_ram(limits, avail_phys) };
    WorkerPlan {
        // Never let reserve threads raise the retirement threshold.
        steady: in_world.map_or(steady, |n| n.clamp(1, initial.max(1))),
        initial,
        spawn: if recover && asked.is_none() { limits.1 } else { initial },
    }
}

/// `LARP_PIPELINE_WORKERS` (or `LARP_PRELOAD_THREADS` / `LARP_PRELOAD_CPU`:
/// `low`, `medium`, `high`, `max`, or a number) overrides both counts.
fn worker_count() -> WorkerPlan {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let ram_gib = total_ram_gib();
    let env_val = std::env::var("LARP_PIPELINE_WORKERS")
        .or_else(|_| std::env::var("LARP_PRELOAD_THREADS"))
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let asked = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 32)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 32)),
        None => None,
    };
    let avail_phys = memory_status().map(|m| m.ull_avail_phys);
    let in_world = std::env::var("LARP_IN_WORLD_PIPELINE_WORKERS")
        .ok().and_then(|n| n.trim().parse::<usize>().ok());
    let recover = startup_active()
        && crate::enabled_by_default("LARP_PIPELINE_RECOVERY")
        && !QUEUE.lock().unwrap_or_else(|e| e.into_inner()).reserves_retired;
    let plan = worker_plan(logical, ram_gib, asked, larp_shader::emit::host_is_amd(), avail_phys, in_world, recover);
    tracing::info!(
        workers = plan.steady, while_held = plan.initial, logical,
        ram_gib = ?ram_gib, avail_phys_mb = ?avail_phys.map(|b| b >> 20),
        "host pipeline workers: started"
    );
    plan
}

/// Tightest of Windows virtual commit headroom (`ullAvailPageFile`) and
/// physical free RAM (`ullAvailPhys`): monitoring both prevents high-core
/// compile bursts from exhausting physical RAM and disk-thrashing a System
/// Managed pagefile while virtual commit still looks healthy (#239).
pub(crate) fn avail_memory_headroom() -> Option<(u64, u64)> {
    memory_status().map(|m| (m.ull_avail_page_file, m.ull_avail_phys))
}

const CRITICAL_BYTES: u64 = 1 << 30;
const COMMIT_LOW_BYTES: u64 = 2 << 30;
const RESUME_BYTES: u64 = 3 << 30;
const THROTTLED_WORKERS: usize = 2;

struct StartupRecovery {
    initial: usize,
    slots: usize,
    ceiling: usize,
    // First and most recent qualifying samples for the next slot.
    healthy: Option<(Instant, Instant)>,
}

impl StartupRecovery {
    const INTERVAL: Duration = Duration::from_secs(2);
    // Reserves recheck every 100 ms. Don't count a queue lull or a long
    // stall between two good samples as sustained headroom.
    const MAX_GAP: Duration = Duration::from_millis(500);

    fn new(initial: usize, ceiling: usize) -> Self {
        Self { initial, slots: initial, ceiling, healthy: None }
    }

    fn observe(&mut self, headroom: Option<u64>, now: Instant) {
        let Some(bytes) = headroom else {
            self.healthy = None;
            return;
        };
        // Drop speculative additions in the pressure band. BulkLimit
        // still cuts the fitted pool to two or one immediately.
        if bytes < RESUME_BYTES {
            self.slots = self.initial;
            self.healthy = None;
            return;
        }
        if self.slots >= self.ceiling || bytes < (self.slots + 1) as u64 * PHYS_PER_WORKER {
            self.healthy = None;
            return;
        }
        let since = match self.healthy {
            Some((since, last)) if now.duration_since(last) <= Self::MAX_GAP => since,
            _ => now,
        };
        self.healthy = Some((since, now));
        if now.duration_since(since) >= Self::INTERVAL {
            self.slots += 1;
            self.healthy = None;
            tracing::info!(
                workers = self.slots, ceiling = self.ceiling, headroom_mb = bytes >> 20,
                "host pipeline workers: recovered one startup slot"
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pressure {
    resource: super::MemoryLimit,
    slots: usize,
}

// #244: two workers still exhausted physical memory. Limit new starts
// without suspending a job after it has already left the queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BulkLimit {
    Full,
    Low,
    Critical,
}

impl BulkLimit {
    fn update(self, headroom: Option<u64>) -> Self {
        match headroom {
            Some(n) if n < CRITICAL_BYTES || (self == Self::Critical && n < COMMIT_LOW_BYTES) => Self::Critical,
            Some(n) if n < COMMIT_LOW_BYTES || (self != Self::Full && n < RESUME_BYTES) => Self::Low,
            _ => Self::Full,
        }
    }

    fn slots(self, max_threads: usize) -> usize {
        let max = max_threads.max(1);
        match self {
            Self::Full => max,
            Self::Low => max.min(THROTTLED_WORKERS),
            Self::Critical => 1,
        }
    }
}

/// The offline pool polls before each admission. Use the same entry thresholds
/// as the live queue, without carrying hysteresis between independent runs.
pub(crate) fn effective_compile_slots(max_threads: usize, headroom: Option<u64>) -> usize {
    BulkLimit::Full.update(headroom).slots(max_threads)
}

/// Whether bulk startup/loading pipeline compilation is active (menu hold or
/// render-phase wait, before gameplay). During bulk builds workers run at
/// normal priority so Alt-Tabbing to another app (like a browser) does not
/// starve or EcoQoS-throttle compilation; during gameplay they drop back to
/// below-normal so stray compiles never preempt title render/audio threads.
/// The blob writers follow it too (`super::blobs`).
pub(super) fn bulk_building() -> bool {
    HOLD.load(Ordering::Relaxed) || AT_PHASES.load(Ordering::Relaxed)
}

/// Keeps a pipeline worker (or a blob writer, `super::blobs`) at
/// `THREAD_PRIORITY_NORMAL` during bulk startup /
/// loading builds (`bulk == true`) and `THREAD_PRIORITY_BELOW_NORMAL` during
/// gameplay (`bulk == false`), avoiding redundant syscalls in steady state.
pub(super) fn sync_worker_priority(bulk: bool, current_bulk: &mut Option<bool>) {
    if *current_bulk == Some(bulk) {
        return;
    }
    *current_bulk = Some(bulk);
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            THREAD_PRIORITY_NORMAL,
        };
        let prio = if bulk { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
        let _ = SetThreadPriority(GetCurrentThread(), prio);
    }
    crate::host::background_thread(!bulk);
}

/// Opt-in driver shader compiler thread throttling (`LARP_THROTTLE_NV_COMPILER=1`).
/// Disabled by default: lowering `"D3D Background Thread 0..N"` below `NORMAL`
/// causes multi-second priority-inversion stalls whenever `larp-list-*` waits
/// synchronously inside `CreateGraphicsPipelineState`.
fn sync_driver_compiler_priority(bulk: bool) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        std::env::var("LARP_THROTTLE_NV_COMPILER")
            .is_ok_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("on"))
    }) {
        return;
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        use std::collections::HashMap;
        use std::ffi::c_void;
        use std::sync::atomic::AtomicU64;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First,
            Thread32Next,
        };
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleA;
        use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentProcessId, OpenThread, SetThreadPriority,
            THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
            THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
        };

        #[link(name = "ntdll", kind = "raw-dylib")]
        unsafe extern "system" {
            fn NtQueryInformationThread(
                thread: *mut c_void,
                class: u32,
                info: *mut c_void,
                len: u32,
                ret_len: *mut u32,
            ) -> i32;
        }

        #[link(name = "kernelbase", kind = "raw-dylib")]
        unsafe extern "system" {
            fn GetThreadDescription(thread: *mut c_void, description: *mut *mut u16) -> i32;
        }

        // Throttle periodic sweeps to at most once every 5s when the state didn't change.
        static LAST_STATE: AtomicU8 = AtomicU8::new(u8::MAX);
        static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);
        static LAST_CHANGED: AtomicUsize = AtomicUsize::new(0);
        static START: OnceLock<Instant> = OnceLock::new();
        let now_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
        let want_state = u8::from(bulk);
        let prev_state = LAST_STATE.load(Ordering::Relaxed);
        let prev_ms = LAST_SWEEP_MS.load(Ordering::Relaxed);
        if prev_state == want_state && now_ms.saturating_sub(prev_ms) < 5_000 {
            return;
        }
        LAST_SWEEP_MS.store(now_ms, Ordering::Relaxed);
        LAST_STATE.store(want_state, Ordering::Relaxed);

        let module_range = |name: &std::ffi::CStr| -> Option<(usize, usize)> {
            // SAFETY: querying module bounds in our own process.
            unsafe {
                let h = GetModuleHandleA(name.as_ptr().cast());
                if h.is_null() {
                    return None;
                }
                let mut mi: MODULEINFO = std::mem::zeroed();
                if K32GetModuleInformation(
                    GetCurrentProcess(),
                    h,
                    &mut mi,
                    size_of::<MODULEINFO>() as u32,
                ) == 0
                {
                    return None;
                }
                let base = mi.lpBaseOfDll as usize;
                Some((base, base.saturating_add(mi.SizeOfImage as usize)))
            }
        };

        let nvcomp = module_range(c"nvgpucomp64.dll");
        let nvwgf = module_range(c"nvwgf2umx.dll");

        // Enumerate all threads belonging to our own process via ToolHelp32.
        let me = unsafe { GetCurrentProcessId() };
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return;
        }
        let mut tids: Vec<u32> = Vec::with_capacity(128);
        let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
        entry.dwSize = size_of::<THREADENTRY32>() as u32;
        if unsafe { Thread32First(snap, &mut entry) } != 0 {
            loop {
                if entry.th32OwnerProcessID == me && entry.th32ThreadID != 0 {
                    tids.push(entry.th32ThreadID);
                }
                entry.dwSize = size_of::<THREADENTRY32>() as u32;
                if unsafe { Thread32Next(snap, &mut entry) } == 0 {
                    break;
                }
            }
        }
        unsafe { CloseHandle(snap) };

        // UTF-16 prefix for "D3D Background Thread" (D3D12Core.dll background shader compiler pool).
        const D3D_BG_PREFIX: &[u16] = &[
            b'D' as u16, b'3' as u16, b'D' as u16, b' ' as u16,
            b'B' as u16, b'a' as u16, b'c' as u16, b'k' as u16,
            b'g' as u16, b'r' as u16, b'o' as u16, b'u' as u16,
            b'n' as u16, b'd' as u16, b' ' as u16, b'T' as u16,
            b'h' as u16, b'r' as u16, b'e' as u16, b'a' as u16,
            b'd' as u16,
        ];

        // Inspect thread descriptions ("D3D Background Thread *") and Win32 start addresses.
        const THREAD_QUERY_SET_WIN32_START_ADDRESS: u32 = 9;
        let mut direct_targets: Vec<u32> = Vec::new();
        let mut d3d_bg_count = 0usize;
        let mut nvwgf_by_start: HashMap<usize, Vec<u32>> = HashMap::new();
        for tid in tids {
            // SAFETY: querying description and start address of a thread in our own process.
            let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
            if h.is_null() {
                continue;
            }
            let mut desc_ptr: *mut u16 = std::ptr::null_mut();
            let mut matched_desc = false;
            if unsafe { GetThreadDescription(h, &mut desc_ptr) } >= 0 && !desc_ptr.is_null() {
                // SAFETY: GetThreadDescription returns a NUL-terminated UTF-16 string.
                unsafe {
                    let mut len = 0usize;
                    while len < D3D_BG_PREFIX.len() && *desc_ptr.add(len) != 0 {
                        len += 1;
                    }
                    if len == D3D_BG_PREFIX.len()
                        && std::slice::from_raw_parts(desc_ptr, len) == D3D_BG_PREFIX
                    {
                        matched_desc = true;
                    }
                    LocalFree(desc_ptr.cast());
                }
            }
            if matched_desc {
                unsafe { CloseHandle(h) };
                direct_targets.push(tid);
                d3d_bg_count += 1;
                continue;
            }
            let mut start_addr = 0usize;
            let st = unsafe {
                NtQueryInformationThread(
                    h,
                    THREAD_QUERY_SET_WIN32_START_ADDRESS,
                    (&raw mut start_addr).cast(),
                    size_of::<usize>() as u32,
                    std::ptr::null_mut(),
                )
            };
            unsafe { CloseHandle(h) };
            if st < 0 || start_addr == 0 {
                continue;
            }
            if nvcomp.is_some_and(|(lo, hi)| start_addr >= lo && start_addr < hi) {
                direct_targets.push(tid);
            } else if nvwgf.is_some_and(|(lo, hi)| start_addr >= lo && start_addr < hi) {
                nvwgf_by_start.entry(start_addr).or_default().push(tid);
            }
        }
        for (_addr, group) in nvwgf_by_start {
            if group.len() >= 3 {
                direct_targets.extend(group);
            }
        }
        if direct_targets.is_empty() {
            return;
        }
        static IN_WORLD_PRIO: OnceLock<i32> = OnceLock::new();
        let in_world_prio = *IN_WORLD_PRIO.get_or_init(|| {
            std::env::var("LARP_NV_COMPILER_PRIO")
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .map(|p| p.clamp(-15, 0))
                .unwrap_or(THREAD_PRIORITY_BELOW_NORMAL)
        });
        let target_prio = if bulk { THREAD_PRIORITY_NORMAL } else { in_world_prio };
        let mut changed = 0usize;
        for tid in direct_targets {
            let h = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, tid) };
            if !h.is_null() {
                if unsafe { SetThreadPriority(h, target_prio) } != 0 {
                    changed += 1;
                }
                unsafe { CloseHandle(h) };
            }
        }
        let prev_changed = LAST_CHANGED.swap(changed, Ordering::Relaxed);
        if changed > 0 && (prev_state != want_state || prev_changed != changed) {
            tracing::info!(
                threads = changed,
                d3d_bg = d3d_bg_count,
                bulk,
                priority = target_prio,
                "D3D12/NVIDIA driver shader compiler pool priority adjusted"
            );
        }
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut started = 0;
        // A cold, lazy run can queue its first pipeline before translation
        // or manifest loading has probed the adapter.
        let _ = crate::host::host();
        crate::drivercache::start();
        let plan = worker_count();
        let prebind_on_worker = prebind::enabled();
        let cpus = crate::affinity::plan(plan.initial);
        for _ in 0..plan.spawn {
            // Failed spawns must not leave a hole at worker zero, the only
            // worker guaranteed to drain under critical memory pressure.
            let i = started;
            let cpu = cpus.get(i).copied();
            WORKERS.fetch_add(1, Ordering::Relaxed);
            let spawned = super::worker_builder()
                .name(format!("larp-pipelines-{i}"))
                .spawn(move || {
                    crate::host::disable_thread_power_throttling();
                    // Its blobs wait for room in the writers' queue; a
                    // title thread's do not (`super::blobs::queue`).
                    super::blobs::waits_for_room();
                    let cpu = cpu.filter(|_| crate::affinity::unrestricted_thread());
                    let mut current_bulk = None;
                    sync_worker_priority(bulk_building(), &mut current_bulk);
                    loop {
                        if leaves(i, plan.steady, startup_active()) {
                            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(i);
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        }
                        let bulk = bulk_building();
                        sync_worker_priority(bulk, &mut current_bulk);
                        if !bulk {
                            sync_driver_compiler_priority(false);
                            maybe_disable_background_processing();
                        }
                        let asked = Instant::now();
                        let Some(p) = next(i, &plan) else {
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        };
                        worker_makes(&p, asked, |p| {
                            let _pin = cpu.and_then(|cpu| {
                                crate::affinity::pin(cpu, startup_active(), p.asked.load(Ordering::Relaxed))
                            });
                            p.make(prebind_on_worker);
                        });
                    }
                });
            if let Err(e) = spawned {
                WORKERS.fetch_sub(1, Ordering::Relaxed);
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                started += 1;
            }
        }
        // start() cannot enqueue until this OnceLock returns. Use the
        // actual contiguous pool size in case some spawns failed.
        if plan.spawn > plan.initial {
            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).finish_spawning(plan.initial, started);
        }
        started != 0
    })
}

/// A worker makes `p`, which it asked for at `asked` ([`next`]), and counts
/// it: also when `make` ([`Pending::make`]; a parameter for the tests)
/// panics, so that the worker goes on to the next one with nothing left
/// counted as busy or waiting ([`Pending::make_with`]).
fn worker_makes(p: &Pending, asked: Instant, make: impl FnOnce(&Pending)) {
    let began = Instant::now();
    BUSY.fetch_add(1, Ordering::Relaxed);
    p.make_with(make);
    BUSY.fetch_sub(1, Ordering::Relaxed);
    let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
    WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
    WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
    finished();
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: shed persisted DXIL on warmup batches
/// (`peak >= 10`) or after a cooldown for trickle compiles, and log
/// "host pipelines: all made" after a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    const SHED_COOLDOWN: Duration = Duration::from_secs(5);
    static LAST_SHED: Mutex<Option<Instant>> = Mutex::new(None);
    let peak = PEAK.swap(0, Ordering::Relaxed);
    if peak >= 1 && super::has_unshed() {
        let should_shed = if peak >= 10 {
            *LAST_SHED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
            true
        } else {
            let mut last = LAST_SHED.lock().unwrap_or_else(|e| e.into_inner());
            let due = last.is_none_or(|t| t.elapsed() >= SHED_COOLDOWN);
            if due {
                *last = Some(Instant::now());
            }
            due
        };
        if should_shed {
            super::shed_dxil();
        }
    }
    if peak >= 10 {
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
            preload_ram_skipped = PRELOAD_RAM_SKIPPED.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "diagnostics")]
    #[test]
    fn drop_evidence_distinguishes_preload_admission_from_tier_and_prior_warming() {
        let p = Pending::new(Vec::new(), None);
        p.mark_preload_drawn();
        assert_eq!(p.first_request_frame(), None);
        assert_eq!(p.evidence.request_age_ms(), None);
        assert_eq!(p.evidence.make_kind(), "unknown");
        p.evidence.record_make(false, false, true, false);
        assert_eq!(p.evidence.make_kind(), "warming");
        p.evidence.record_make(false, true, false, false);
        assert_eq!(p.evidence.make_kind(), "preload");
        p.warmed.store(true, Ordering::Relaxed);
        p.asked.store(0, Ordering::Relaxed);
        assert_eq!(p.first_request_frame(), Some(0));
        p.evidence.record_make(false, false, false, true);
        assert_eq!(p.evidence.make_kind(), "requested");
        p.evidence.record_make(false, true, false, true);
        assert_eq!(p.evidence.make_kind(), "requested");
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn late_drop_and_panicked_make_do_not_strand_diagnostic_records() {
        let late = Pending::new(Vec::new(), None);
        assert!(late.set_failed());
        late.report_drops();
        note_dropped(&late);
        assert!(late.dropped.lock().unwrap().is_none());

        let pending = Pending::new(Vec::new(), None);
        note_dropped(&pending);
        assert!(pending.dropped.lock().unwrap().is_some());
        pending.make_with(|_| panic!("test interrupted publication"));
        assert!(pending.dropped.lock().unwrap().is_none());
    }

    #[test]
    fn amd_pipeline_exceptions_are_narrow_and_overridable() {
        assert_eq!(worker_limits(32, Some(128), None, true), (8, 8));
        assert_eq!(worker_limits(32, Some(128), None, false), (24, 24));
        assert_eq!(worker_limits(32, Some(16), None, true), (3, 3));
        assert_eq!(worker_limits(32, Some(128), Some(12), true), (12, 12));
    }

    #[test]
    fn glass_prepass_defaults_to_known_rdna3_devices() {
        for id in [0x744C, 0x747E, 0x73F0, 0x7480, 0x7483, 0x7499, 0x749F] {
            assert!(glass_safe_device(id), "{id:#06x}");
        }
        // Navi 21–24 were previously enabled. The compiler can hang during preparation.
        for id in [0x73A5, 0x73AF, 0x73BF, 0x73DF, 0x73EF, 0x73FF, 0x7424, 0x743F] {
            let policy = GlassPolicy::default();
            policy.device.store(id, Ordering::Relaxed);
            assert!(
                policy.skip("cad3ecfdcdcf2a7d", true, || Err(std::env::VarError::NotPresent)),
                "{id:#06x}"
            );
        }
        // Unset, APU, RDNA 1, USB, Instinct, unknown, RX 9070 and RX 9060.
        for id in [0, 0x164E, 0x731F, 0x73A4, 0x7408, 0x74A1, 0x74FF, 0x7550, 0x7590] {
            assert!(!glass_safe_device(id), "{id:#06x}");
        }
    }

    #[test]
    fn glass_prepass_overrides_only_affect_the_amd_glass_shader() {
        let glass = "CAD3ECFDCDCF2A7D";
        for (device, default_skip) in [(0x73df, true), (0x73f0, false), (0x7550, true)] {
            for (value, label, skip) in [
                (Err(std::env::VarError::NotPresent), "absent", default_skip),
                (Err(std::env::VarError::NotUnicode("bad".into())), "invalid", default_skip),
                (Ok("".into()), "invalid", default_skip),
                (Ok("true".into()), "invalid", default_skip),
                (Ok(" 0 ".into()), "0", true),
                (Ok(" 1 ".into()), "1", false),
            ] {
                assert_eq!(glass_override(value.clone()).1, label);
                let policy = GlassPolicy::default();
                policy.device.store(device, Ordering::Relaxed);
                assert!(!policy.skip(glass, false, || panic!("non-AMD")));
                assert!(!policy.skip("cad3ecfdcdcf2a7e", true, || panic!("unrelated shader")));
                assert_eq!(policy.skip(glass, true, || value), skip);
                assert_eq!(policy.skip("cad3ecfdcdcf2a7d", true, || panic!("read twice")), skip);
            }
        }
    }

    const GIB: u64 = 1 << 30;

    #[cfg(panic = "unwind")]
    #[test]
    fn a_make_that_panics_wakes_waiters_and_the_same_worker_runs_the_next_job() {
        let first = Arc::new(Pending::new(Vec::new(), None));
        let second = Pending::new(Vec::new(), None);
        first.queue_state.store(MAKING, Ordering::Relaxed);
        second.queue_state.store(MAKING, Ordering::Relaxed);
        let before = FINISHED.load(Ordering::Relaxed);
        WAITING.fetch_add(2, Ordering::Relaxed);
        let waiting = first.clone();
        let (ready, registered) = std::sync::mpsc::sync_channel(0);
        let waiter = std::thread::spawn(move || {
            let _waiter = DoneWaiter::enter();
            let mut guard = DONE.0.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(5);
            ready.send(()).unwrap();
            loop {
                let remaining = deadline.checked_duration_since(Instant::now()).expect("waiter deadline");
                let (next, timeout) = DONE.1.wait_timeout(guard, remaining).unwrap_or_else(|e| e.into_inner());
                // A late predicate check alone would pass if nobody notified us.
                assert!(!timeout.timed_out(), "pipeline completion did not wake its waiter");
                guard = next;
                if waiting.is_settled() {
                    break;
                }
            }
            assert!(waiting.is_failed());
        });
        registered.recv_timeout(Duration::from_secs(5)).unwrap();
        // Ensure the waiter actually released the lock to sleep.
        drop(DONE.0.lock().unwrap_or_else(|e| e.into_inner()));
        worker_makes(&first, Instant::now(), |_| {
            super::super::blobs::unless_on_disk(true, || panic!("index out of bounds in translation"));
        });
        waiter.join().unwrap();
        assert_eq!(WAITING.load(Ordering::Relaxed), 1);
        assert_eq!(BUSY.load(Ordering::Relaxed), 0);
        assert_eq!(first.queue_state.load(Ordering::Relaxed), MAKING);
        assert!(peek(&first).is_none());
        worker_makes(&second, Instant::now(), |p| {
            let _ = p.set_failed();
        });
        assert!(second.is_failed());
        assert_eq!(WAITING.load(Ordering::Relaxed), 0);
        assert_eq!(BUSY.load(Ordering::Relaxed), 0);
        assert_eq!(FINISHED.load(Ordering::Relaxed), before + 2);
    }

    #[test]
    fn pipeline_banner_startup_follows_the_render_wait_after_hold() {
        let startup = |hold, at_phases, waiting, of| {
            pipeline_banner_visible("startup", false, hold, at_phases, waiting, of)
        };
        assert!(startup(true, false, 0, 8)); // HOLD's idle interval.
        assert!(!startup(false, false, 20, 20)); // Constructors alone do not count.
        assert!(startup(false, true, 20, 20));
        assert!(startup(false, true, 1, 20));
        assert!(!startup(false, true, 0, 20)); // Drained before the fence clears.
        assert!(!startup(false, false, 10, 10)); // Gameplay.
        assert!(startup(false, true, 1, 2)); // Even a small second batch can block.
    }

    #[test]
    fn pipeline_banner_respects_hide_and_default_batch_threshold() {
        assert!(!pipeline_banner_visible("startup", true, true, false, 1, 1));
        assert!(!pipeline_banner_visible("startup", true, false, true, 10, 10));
        for mode in ["off", "0"] {
            assert!(!pipeline_banner_visible(mode, false, true, false, 10, 10));
            assert!(!pipeline_banner_visible(mode, false, false, true, 10, 10));
        }
        assert!(pipeline_banner_visible("", false, true, false, 1, 1));
        for at_phases in [false, true] {
            assert!(!pipeline_banner_visible("", false, false, at_phases, 1, 9));
            assert!(pipeline_banner_visible("", false, false, at_phases, 1, 10));
            assert!(!pipeline_banner_visible("", false, false, at_phases, 0, 10));
        }
    }

    #[test]
    fn stalled_queue_tracks_completions_and_reports_once_per_stall() {
        let start = Instant::now();
        let mut watch = StallWatch::default();
        let mut reports = Vec::new();
        for (seconds, waiting, finished) in [
            (0, 5022, 10),
            (29, 5022, 10),
            (30, 5022, 11), // A new submission replaced a completed job.
            (59, 5022, 11),
            (60, 5022, 11),
            (91, 5022, 11),
            (92, 5023, 11), // A submission also resets the timer.
            (121, 5023, 11),
            (122, 5023, 11),
            (123, 3, 5031),
            (153, 3, 5031),
            (154, 0, 5034),
            (200, 0, 5034),
        ] {
            watch.check(waiting, finished, start + Duration::from_secs(seconds), || {
                reports.push(seconds);
                true
            });
        }
        assert_eq!(reports, [60, 122, 153]);
    }

    #[test]
    fn stalled_tail_finds_a_single_startup_job_in_a_large_map() {
        let mut map = HashMap::with_capacity(100_000);
        let done = Arc::new(Pending::new(Vec::new(), None));
        for i in 0..8192 {
            map.insert(i.to_string(), done.clone());
        }
        assert!(stalled_jobs(&map, false).is_none());
        assert!(stalled_jobs(&map, true).unwrap().is_empty());
        let last = Arc::new(Pending::new(Vec::new(), None));
        last.queue_state.store(MAKING, Ordering::Relaxed);
        *map.values_mut().last().unwrap() = last.clone();
        let jobs = stalled_jobs(&map, true).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].0, "making");
        assert!(Arc::ptr_eq(&jobs[0].1, &last));
        done.queue_state.store(QUEUED, Ordering::Relaxed);
        assert_eq!(stalled_jobs(&map, true).unwrap().len(), STALLED_TAIL);
    }

    #[test]
    fn stalled_tail_retries_a_busy_snapshot_until_reported() {
        let start = Instant::now();
        let mut watch = StallWatch::default();
        let mut attempts = Vec::new();
        for seconds in [0, 30, 31, 61] {
            watch.check(4, 10, start + Duration::from_secs(seconds), || {
                attempts.push(seconds);
                attempts.len() == 2
            });
        }
        assert_eq!(attempts, [30, 31]);
    }

    #[test]
    fn stalled_tail_ignores_unqueued_released_and_failed_pipelines() {
        let p = Pending::new(Vec::new(), None);
        assert_eq!(p.pending_state(), None);
        for (state, name) in [(QUEUED, "queued"), (REQUESTED, "requested"), (MAKING, "making")] {
            p.queue_state.store(state, Ordering::Relaxed);
            assert_eq!(p.pending_state(), Some(name));
        }
        assert!(p.release_if_unasked());
        assert_eq!(p.pending_state(), None);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let _ = p.set_failed();
        assert_eq!(p.pending_state(), None);
    }

    #[test]
    fn fallback_claim_preserves_draws_on_either_side_of_warm_release() {
        // The producer released first. A late preload must not resurrect
        // the work, but a draw must still be able to take it exactly once.
        let released = Pending::new(Vec::new(), None);
        assert!(claim_without_workers(&released, QUEUED));
        assert!(released.release_if_unasked());
        assert!(!claim_without_workers(&released, QUEUED));
        assert_eq!(released.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        released.asked.store(0, Ordering::Relaxed);
        assert!(claim_without_workers(&released, REQUESTED));
        assert!(!claim_without_workers(&released, REQUESTED));

        // The draw arrived first. The producer retains the answer, so no
        // other caller takes or releases this pipeline.
        let asked = Pending::new(Vec::new(), None);
        assert!(claim_without_workers(&asked, QUEUED));
        asked.asked.store(0, Ordering::Relaxed);
        assert!(!claim_without_workers(&asked, REQUESTED));
        assert!(!asked.release_if_unasked());
        assert_eq!(asked.queue_state.load(Ordering::Relaxed), MAKING);
        assert!(!asked.warmed.load(Ordering::Relaxed));
    }

    #[test]
    fn replay_and_title_creation_share_one_queue_entry_until_a_draw() {
        let mut queue = Queue::new();
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.mark_preload_drawn();
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        assert_eq!(queue.push(&p, QUEUED), None);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        assert!(p.release_if_unasked());
        assert_eq!(queue.push(&p, QUEUED), None);
        assert_eq!(queue.push(&p, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        assert!(queue.pop(0).is_none());
    }

    #[test]
    fn wake_targets_match_worker_eligibility() {
        for bulk in [false, true] {
            for worker in 0..8 {
                let waiting = Work::for_worker(worker, 2, 3, bulk).signal();
                let notified = |priority| {
                    Work::wake_targets(priority)
                        .iter()
                        .any(|work| std::ptr::eq(work.signal(), waiting))
                };
                assert_eq!(notified(QUEUED), bulk || worker < 2);
                assert_eq!(notified(REQUESTED), bulk || worker < 3);
            }
        }
    }

    #[test]
    fn selective_startup_keeps_blocking_dispatches_and_draw_history() {
        assert!(preload_on_creation(true, true, TIER_NONE));
        assert!(preload_on_creation(true, false, TIER_DRAWN));
        for tier in [TIER_NONE, TIER_NO_DEPTH_SHADOW, TIER_NO_DEPTH_OTHER] {
            assert!(!preload_on_creation(true, false, tier));
            assert!(preload_on_creation(false, false, tier));
        }
    }

    #[test]
    fn broad_graphics_retention_requires_an_explicit_request() {
        for raw in ["", "auto", "off", "0", "unknown"] {
            assert!(retention(raw) == Retention::Default);
        }
        assert!(retention(" BASE ") == Retention::Base);
        assert!(retention("all") == Retention::All);
    }

    #[test]
    fn extra_retention_floor_rejects_unsafe_or_overflowing_values() {
        for raw in [None, Some("off"), Some("0"), Some("2047"), Some("18446744073709551615")] {
            assert_eq!(retention_floor(raw), 4 * GIB);
        }
        assert_eq!(retention_floor(Some(" 2560 ")), 2560 << 20);
        assert_eq!(retention_floor(Some("8192")), 8 * GIB);
    }

    #[test]
    fn extra_retention_recovers_only_after_both_memory_limits_clear_the_band() {
        let floor = 4 * GIB;
        let resume = floor + (512 << 20);
        let mut checks = RetentionChecks::default();
        for low in [None, Some((floor - 1, resume)), Some((resume, floor - 1))] {
            assert!(checks.allows(floor, || Some((floor, floor))));
            assert!(!checks.allows(floor, || low));
            for sample in [(resume - 1, resume), (resume, resume - 1), (resume, resume)] {
                for _ in 1..64 {
                    assert!(!checks.allows(floor, || panic!("early recovery check")));
                }
                assert_eq!(checks.allows(floor, || Some(sample)), sample == (resume, resume));
            }
            for _ in 1..32 {
                assert!(checks.allows(floor, || panic!("early headroom check")));
            }
        }
    }

    #[test]
    fn offline_compile_slots_follow_the_bulk_throttle() {
        // Not known, or at the throttle's line and over: every thread.
        assert_eq!(effective_compile_slots(24, None), 24);
        assert_eq!(effective_compile_slots(24, Some(64 * GIB)), 24);
        assert_eq!(effective_compile_slots(24, Some(COMMIT_LOW_BYTES)), 24);
        // Under it: as many as a throttled run keeps compiling.
        assert_eq!(effective_compile_slots(24, Some(COMMIT_LOW_BYTES - 1)), THROTTLED_WORKERS);
        assert_eq!(effective_compile_slots(24, Some(CRITICAL_BYTES)), THROTTLED_WORKERS);
        assert_eq!(effective_compile_slots(24, Some(CRITICAL_BYTES - 1)), 1);
        assert_eq!(effective_compile_slots(24, Some(0)), 1);
        // Never more than asked, never none.
        assert_eq!(effective_compile_slots(1, Some(0)), 1);
        assert_eq!(effective_compile_slots(0, None), 1);
        assert_eq!(effective_compile_slots(0, Some(0)), 1);
    }

    fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            cull: false,
            container_len: 0,
            container: Mutex::new(None),
            builder_spilled: OnceLock::new(),
            compile_started: Default::default(),
            translated: OnceLock::new(),
            unreplaced: OnceLock::new(),
            unreplaced_quad: OnceLock::new(),
            quad: OnceLock::new(),
        })
    }

    #[test]
    fn lazy_replay_can_select_the_recorded_transition_before_its_first_draw() {
        use super::super::created::{Record, replay_record};
        let mesh = test_shader("mesh", "308fb94acd6bff45");
        let mut base = Record::new(true);
        base.shader(&mesh);
        let mut material = Record::new(true);
        material.shader(&mesh);
        material.shader(&test_shader("pixel", "84115dd138edbac6"));
        let records = || vec![replay_record(&material), replay_record(&base)];
        let empty = super::super::created::KeySet::new();
        let mut list = records();
        select_lazy(&mut list, None, &empty, false);
        assert!(list.is_empty());
        let mut list = records();
        select_lazy(&mut list, None, &empty, true);
        assert_eq!(list.len(), 1);
        let live = Pending::new(vec![mesh.clone()], Some(Arc::new(GraphicsState::default())));
        assert_eq!(list[0].key(), live.key());
        let mut list = records();
        let drawn = super::super::created::KeySet::from([super::super::created::hex16(&list[0].key()).unwrap()]);
        select_lazy(&mut list, Some((&drawn, &empty)), &empty, true);
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn transition_stages_require_the_exact_material_or_zero_target_mesh() {
        let mesh = ("mesh", "308fb94acd6bff45");
        let other = ("mesh", "87558b78c7580ac2");
        let vertex = ("vertex", "0260409b066ffdbe");
        let pixel = ("pixel", "cf9264a021fd83a4");
        let matches = |stages: &[(&str, &str)]| cut_limit(stages.iter().copied(), || true) > 0;
        assert!(matches(&[mesh]) && matches(&[other]));
        assert_eq!(cut_limit([mesh].into_iter(), || false), 0);
        assert!(!matches(&[("vertex", mesh.1)]));
        assert!(!matches(&[mesh, pixel]));
        assert!(matches(&[vertex, pixel]) && matches(&[pixel, vertex]));
        assert!(!matches(&[("mesh", vertex.1), pixel]));
        assert!(!matches(&[vertex, ("pixel", "84115dd138edbac6")]));
        assert!(!matches(&[vertex, pixel, mesh]));
    }

    #[test]
    fn lazy_transition_uses_one_base_slot_and_preserves_draw_history() {
        let mesh = || Arc::new(Pending::new(
            vec![test_shader("mesh", "308fb94acd6bff45")],
            Some(Arc::new(GraphicsState::default())),
        ));
        let count = AtomicUsize::new(CUT_LIMIT - 1);
        let p = mesh();
        assert_eq!(p.preload_tier(), TIER_NO_DEPTH_SHADOW);
        assert!(!preload_on_creation(true, false, p.preload_tier()));
        mark_prediction(&p, true, false, false, &count);
        mark_prediction(&p, false, true, false, &count);
        assert_eq!(p.preload_tier(), TIER_NO_DEPTH_SHADOW);
        let other = Pending::new(vec![test_shader("mesh", "87558b78c7580ac2")], None);
        mark_prediction(&other, true, true, false, &count);
        assert_ne!(other.preload_tier(), TIER_PREDICTED);
        mark_prediction(&p, true, true, false, &count);
        mark_prediction(&p, true, true, false, &count);
        assert_eq!(count.load(Ordering::Relaxed), CUT_LIMIT);
        assert_eq!(p.preload_tier(), TIER_PREDICTED);
        assert!(preload_on_creation(true, false, p.preload_tier()));
        let excess = mesh();
        mark_prediction(&excess, true, true, false, &count);
        assert_ne!(excess.preload_tier(), TIER_PREDICTED);
        let quad = Pending::quad_of(&p);
        mark_prediction(&quad, true, true, true, &AtomicUsize::new(0));
        assert_eq!(quad.preload_tier(), TIER_NONE);
        p.mark_preload_drawn();
        mark_prediction(&p, true, true, true, &AtomicUsize::new(0));
        assert_eq!(p.preload_tier(), TIER_DRAWN);
    }

    #[test]
    fn predictions_need_both_ram_limits_and_the_cards_streaming_reserve() {
        let floor = PRELOAD_UNSEEN_FLOOR_BYTES;
        let ram = Some((floor, floor));
        let mut card = crate::cardmem::Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
        card.used = card.target() - card.reserve();
        assert!(prediction_room(ram, Some(card)));
        assert!(!prediction_room(None, Some(card)));
        assert!(!prediction_room(ram, None));
        assert!(!prediction_room(Some((floor - 1, floor)), Some(card)));
        assert!(!prediction_room(Some((floor, floor - 1)), Some(card)));
        card.used += 1;
        assert!(!prediction_room(ram, Some(card)));
        use PreloadNoDepthMode::*;
        assert_eq!(preload_floor_for(Auto, TIER_PREDICTED), Some(floor));
        for mode in [Off, Drawn, All, Force] {
            assert_eq!(preload_floor_for(mode, TIER_PREDICTED), None);
        }
    }

    #[test]
    fn refused_sibling_remains_requestable_without_claiming_a_warm_blob() {
        let p = Arc::new(Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None));
        mark_prediction(&p, true, false, true, &AtomicUsize::new(0));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        assert_eq!(queue.preload_other.len(), 1);
        assert!(queue.preload_drawn.is_empty());
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        assert!(p.release_unasked(false));
        assert!(!p.warmed.load(Ordering::Relaxed));
        p.asked.store(1951, Ordering::Relaxed);
        assert_eq!(queue.push(&p, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        assert!(!p.release_unasked(false));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), MAKING);
    }

    #[test]
    fn listed_quad_key_reuses_only_the_exact_recorded_names() {
        let vertex = "0123456789abcdef";
        let pixel = "fedcba9876543210";
        let graphics = Arc::new(GraphicsState::default());
        let p = Pending::new(
            vec![test_shader("vertex", vertex), test_shader("pixel", pixel)],
            Some(graphics.clone()),
        );
        let recorded = [("vertex", vertex.to_owned()), ("pixel", pixel.to_owned())];
        let key = listed_quad_key(&recorded, &p);
        assert!(matches!(key, Cow::Borrowed(_)));
        let bytes = format!("vertex{vertex}pixel{pixel}{}", graphics.describe());
        assert_eq!(key.as_ref(), &blake3::hash(bytes.as_bytes()).to_hex()[..32]);

        for changed in [
            vec![("mesh", vertex.to_owned()), recorded[1].clone()],
            vec![("vertex", pixel.to_owned()), recorded[1].clone()],
            vec![recorded[1].clone(), recorded[0].clone()],
            vec![recorded[0].clone()],
        ] {
            let key = listed_quad_key(&changed, &p);
            let names = changed.iter().map(|(stage, hash)| (*stage, hash.as_str()));
            assert_eq!(key, key_of(names, Some(&graphics)));
            assert_ne!(key, p.key());
        }
        assert_eq!(listed_quad_key(&recorded, &p), p.key());
    }

    #[test]
    fn phase_wait_includes_listing_and_its_final_submission() {
        let active = AtomicBool::new(false);
        let waiting = AtomicU64::new(0);
        assert!(!phases_pending(&active, &waiting));
        let reader = Listing::begin(&active);
        assert!(phases_pending(&active, &waiting));
        waiting.store(1, Ordering::Relaxed);
        drop(reader);
        assert!(phases_pending(&active, &waiting));
        waiting.store(0, Ordering::Relaxed);
        assert!(!phases_pending(&active, &waiting));
        let reader = Listing::begin(&active);
        let unstarted = move || drop(reader);
        drop(unstarted);
        assert!(!phases_pending(&active, &waiting));
    }

    #[test]
    fn independently_reconstructed_graphics_share_base_and_quad() {
        let build = || shared(Pending::new(
            vec![test_shader("vertex", "39091efc022798de")],
            Some(Arc::new(GraphicsState::default())),
        ));
        let prior = build();
        prior.mark_preload_drawn();
        let live = build();
        assert!(Arc::ptr_eq(&prior, &live));
        assert_eq!(live.preload_tier(), TIER_DRAWN);
        let variant = shared(Pending::quad_of(&prior));
        assert!(Arc::ptr_eq(&variant, &shared(Pending::quad_of(&live))));
    }

    #[test]
    fn selective_history_replays_only_exact_prior_bases_and_masks() {
        let base = format!("{:032x}", 1);
        let masked = format!("{:032x}", 2);
        let legacy = format!("{:032x}", 3);
        let other = format!("{:032x}", 4);
        let h = |s: &str| super::super::created::hex16(s).unwrap();
        let drawn = super::super::created::KeySet::from([h(&base), h(&quad_key(&masked))]);
        let quads = super::super::created::KeySet::from([h(&legacy)]);
        assert_eq!(drawn_history(&base, &drawn, &quads), (true, false));
        assert_eq!(drawn_history(&masked, &drawn, &quads), (true, true));
        assert_eq!(drawn_history(&legacy, &drawn, &quads), (true, true));
        assert_eq!(drawn_history(&other, &drawn, &quads), (false, false));
    }

    #[test]
    fn listed_quad_key_follows_graphics_state_changes() {
        let recorded = [("vertex", "0123456789abcdef".to_owned())];
        let shaders = vec![test_shader("vertex", &recorded[0].1)];
        let mut state = Arc::new(GraphicsState::default());
        let original = Pending::new(shaders.clone(), Some(state.clone()));
        let before = listed_quad_key(&recorded, &original).into_owned();
        drop(original);

        let mask = [9u32, 0x0f0f_00ff];
        // SAFETY: a complete sample-mask subobject (type and u32 payload).
        assert!(unsafe { Arc::get_mut(&mut state).unwrap().read(9, mask.as_ptr().cast()) });
        let updated = Pending::new(shaders, Some(state.clone()));
        let after = listed_quad_key(&recorded, &updated);
        assert_ne!(after, before);
        let bytes = format!("vertex0123456789abcdef{}", state.describe());
        assert_eq!(after.as_ref(), &blake3::hash(bytes.as_bytes()).to_hex()[..32]);
    }

    #[test]
    fn queue_tracks_each_shared_shader_once_and_quad_pixels_separately() {
        let shader = |stage| test_shader(stage, stage);
        let vertex = shader("vertex");
        let pixel = shader("pixel");
        let base = Arc::new(Pending::new(vec![vertex, pixel.clone()], None));
        let shared = Arc::new(Pending::new(base.shaders.clone(), None));
        let other = Arc::new(Pending::new(vec![shader("vertex")], None));
        let quad = Arc::new(Pending::quad_of(&base));
        let mut queue = Queue::new();
        for p in [&base, &shared, &other] {
            queue.push(p, QUEUED);
        }
        queue.push(&base, REQUESTED);
        assert!(Arc::ptr_eq(&queue.pop_requested(0).unwrap(), &base));
        assert_eq!(queue.compiling.len(), 2);
        // Skip the shared stages while worker 0 compiles them.
        assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &other));
        queue.done(1);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &shared));
        assert!(queue.compiling.is_empty());

        queue.push(&quad, QUEUED);
        assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &quad));
        assert_eq!(queue.compiling, [(1, Arc::as_ptr(&pixel) as usize | 1)]);
        let again = Arc::new(Pending::quad_of(&base));
        queue.push(&again, REQUESTED);
        assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &again));
        assert!(queue.compiling.is_empty());
        let normal = Arc::new(Pending::new(base.shaders.clone(), None));
        queue.push(&normal, QUEUED);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &normal));
        assert!(queue.compiling.is_empty());
    }


    #[test]
    fn worker_counts_fit_the_free_ram_at_the_start() {
        // Plenty free (or not known): as by CPU and installed RAM.
        assert_eq!(fit_to_free_ram((8, 8), None), (8, 8));
        assert_eq!(fit_to_free_ram((8, 8), Some(20 * GIB)), (8, 8));
        assert_eq!(fit_to_free_ram((12, 16), Some(48 * GIB)), (12, 16));
        assert_eq!(fit_to_free_ram((8, 8), Some(12 * GIB)), (8, 8));
        // Less: one worker per 1.5 GiB free.
        assert_eq!(fit_to_free_ram((8, 8), Some(9 * GIB)), (6, 6));
        assert_eq!(fit_to_free_ram((12, 16), Some(16 * GIB)), (10, 10));
        assert_eq!(fit_to_free_ram((8, 8), Some(6 * GIB - 1)), (3, 3));
        // Never under two, nor over what was given.
        assert_eq!(fit_to_free_ram((8, 8), Some(GIB)), (2, 2));
        assert_eq!(fit_to_free_ram((8, 8), Some(0)), (2, 2));
        assert_eq!(fit_to_free_ram((2, 4), Some(0)), (2, 2));
        assert_eq!(fit_to_free_ram((1, 1), Some(0)), (1, 1));
        // The burst count is never under the steady one.
        for avail in [0, GIB, 4 * GIB, 9 * GIB, 64 * GIB] {
            let (steady, held) = fit_to_free_ram((12, 16), Some(avail));
            assert!(held >= steady, "{avail}");
        }
    }

    #[test]
    fn startup_recovery_respects_overrides_and_fitted_retirement() {
        let plan = |asked, in_world, recover| {
            worker_plan(12, Some(31), asked, false, Some(5 * GIB), in_world, recover)
        };
        assert_eq!(plan(None, None, false), WorkerPlan { steady: 3, initial: 3, spawn: 3 });
        assert_eq!(plan(None, None, true), WorkerPlan { steady: 3, initial: 3, spawn: 8 });
        for n in [1, 4, 12] {
            assert_eq!(plan(Some(n), None, true), WorkerPlan { steady: n, initial: n, spawn: n });
        }
        assert_eq!(plan(None, Some(12), true).steady, 3);
        let limited = plan(None, Some(2), true);
        for i in 0..limited.spawn {
            assert!(!leaves(i, limited.steady, true));
            assert_eq!(leaves(i, limited.steady, false), i >= 2);
        }
        let amd = worker_plan(32, Some(128), None, true, Some(6 * GIB), None, true);
        assert_eq!(amd, WorkerPlan { steady: 4, initial: 4, spawn: 8 });
    }

    #[test]
    fn startup_recovery_requires_a_full_interval_for_each_slot() {
        let mut recovery = StartupRecovery::new(3, 5);
        let start = Instant::now();
        let tick = Duration::from_millis(250);
        for i in 0..=8 {
            recovery.observe(Some(4 * PHYS_PER_WORKER), start + tick * i);
            assert_eq!(recovery.slots, if i < 8 { 3 } else { 4 });
        }
        // Concurrent admissions at the same instant cannot spend that
        // interval twice. A partial pool must stop at its actual size.
        for i in 8..=24 {
            recovery.observe(Some(14 * GIB), start + tick * i);
            assert_eq!(recovery.slots, if i < 16 { 4 } else { 5 });
        }
        recovery.observe(Some(RESUME_BYTES - 1), start + tick * 25);
        assert_eq!(recovery.slots, 3);
    }

    #[test]
    fn startup_recovery_restarts_after_shortfall_missing_sample_or_gap() {
        let start = Instant::now();
        let tick = Duration::from_millis(250);
        let needed = 5 * PHYS_PER_WORKER;
        for interruption in [Some(needed - 1), None, Some(CRITICAL_BYTES - 1)] {
            let mut recovery = StartupRecovery::new(4, 8);
            for i in 0..8 {
                recovery.observe(Some(needed), start + tick * i);
            }
            recovery.observe(interruption, start + tick * 8);
            for i in 9..17 {
                recovery.observe(Some(needed), start + tick * i);
                assert_eq!(recovery.slots, 4);
            }
            recovery.observe(Some(needed), start + tick * 20);
            assert_eq!(recovery.slots, 4);
        }
    }

    #[test]
    fn startup_recovery_fence_retires_only_reserves_while_hold_continues() {
        let plan = WorkerPlan { steady: 2, initial: 3, spawn: 8 };
        let mut queue = Queue::new();
        queue.finish_spawning(plan.initial, 5);
        let recovery = queue.recovery.as_mut().unwrap();
        assert_eq!(recovery.ceiling, 5);
        recovery.slots = 4; // One recovered worker and one parked reserve.
        assert!(!queue.retire_worker(3, &plan, true));
        queue.compiling.extend([(2, 10), (3, 11)]);
        queue.bulk_limit = BulkLimit::Critical;

        // AT_PHASES clears before the three-second HOLD idle interval.
        queue.end_phase(true);
        assert!(queue.recovery.is_none());
        assert_eq!(queue.bulk_limit, BulkLimit::Critical);
        let requested = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        // Even full headroom can now admit only the fitted burst.
        assert!(!queue.pause_for_memory(2, || Some((16 * GIB, 16 * GIB))));
        assert_eq!(queue.bulk_limit, BulkLimit::Full);
        assert!(queue.recovery.is_none());
        for worker in 0..5 {
            assert_eq!(queue.retire_worker(worker, &plan, true), worker >= plan.initial);
        }
        assert_eq!(queue.compiling, [(2, 10)]);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &requested));

        // HOLD ends later. Its normal burst worker now leaves as well.
        queue.end_phase(false);
        assert_eq!(queue.bulk_limit, BulkLimit::Full);
        assert!(queue.retire_worker(2, &plan, false));
        assert!(!queue.retire_worker(1, &plan, false));
        assert!(queue.compiling.is_empty());
    }

    #[test]
    fn startup_recovery_partial_spawn_cannot_reopen_a_finished_fence() {
        let plan = WorkerPlan { steady: 2, initial: 3, spawn: 8 };
        for started in 0..=plan.initial {
            let mut queue = Queue::new();
            queue.finish_spawning(plan.initial, started);
            assert!(queue.recovery.is_none());
            for worker in 0..started {
                assert!(!queue.retire_worker(worker, &plan, true));
            }
        }

        // The fence can run between planning the pool and publishing the
        // successful spawn count. A late worker must exit on its first poll.
        let mut queue = Queue::new();
        queue.end_phase(true);
        queue.finish_spawning(plan.initial, 5);
        assert!(queue.recovery.is_none());
        assert!(queue.retire_worker(3, &plan, true));
        assert!(!queue.retire_worker(2, &plan, true));
    }

    #[test]
    fn startup_recovery_shares_bulk_checks_and_ends_even_during_phase_wait() {
        let mut queue = Queue::new();
        let queued = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(queue.push(&queued, QUEUED), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        queue.finish_spawning(3, 8);
        let needed = 4 * PHYS_PER_WORKER;
        for sample in [(needed - 1, needed), (needed, needed - 1)] {
            assert!(queue.pause_for_memory(3, || Some(sample)));
            assert!(queue.recovery.as_ref().unwrap().healthy.is_none());
        }
        assert!(!queue.pause_for_memory(2, || Some((needed, needed))));
        assert!(queue.recovery.as_ref().unwrap().healthy.is_some());
        assert_eq!(queue.pressure(8), None);
        assert!(queue.pause_for_memory(2, || Some((GIB, needed))));
        assert_eq!(queue.pressure(8).unwrap().slots, 2);
        assert!(queue.pause_for_memory(1, || Some((needed, GIB - 1))));
        assert_eq!(queue.pressure(8).unwrap().slots, 1);
        assert!(!queue.pause_for_memory(0, || panic!("worker zero must drain requests")));
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &requested));
        queue.end_phase(true); // HOLD ends first, still at the render-phase fence.
        assert!(queue.recovery.is_none());
        assert_eq!(queue.bulk_limit, BulkLimit::Critical);
        queue.end_phase(false);
        assert_eq!(queue.bulk_limit, BulkLimit::Full);
    }

    #[test]
    fn bulk_limits_recover_in_stages_without_parking_the_last_worker() {
        let mut limit = BulkLimit::Full;
        for (bytes, count) in [
            (COMMIT_LOW_BYTES, 8),
            (COMMIT_LOW_BYTES - 1, 2),
            (CRITICAL_BYTES - 1, 1),
            (COMMIT_LOW_BYTES - 1, 1),
            (COMMIT_LOW_BYTES, 2),
            (RESUME_BYTES - 1, 2),
            (RESUME_BYTES, 8),
        ] {
            limit = limit.update(Some(bytes));
            assert_eq!(limit.slots(8), count);
        }
        assert_eq!(BulkLimit::Critical.update(None), BulkLimit::Full);
    }

    #[test]
    fn progress_tracks_memory_pressure_even_when_counts_are_unchanged() {
        let mut queue = Queue::new();
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        for (commit, phys, message) in [
            (1917, 6527, "Low Windows commit - up to 2 workers"),
            (6527, 1917, "Low available RAM - up to 2 workers"),
            (6527, 900, "Low available RAM - up to 1 worker"),
            (6527, 2500, "Low available RAM - up to 2 workers"),
        ] {
            assert!(queue.pause_for_memory(2, || Some((commit << 20, phys << 20))));
            let panel = progress_panel(17, 42, queue.pressure(8));
            assert_eq!(panel.rows[2].spans[0].text, message);
            assert!(message.len() <= usize::from(panel.columns));
            assert_eq!(queue.pressure(1), None);
        }
        assert_eq!(queue.pressure(2), None);
        assert!(!queue.pause_for_memory(2, || Some((3 * GIB, 3 * GIB))));
        assert_eq!(progress_panel(17, 42, queue.pressure(8)).rows.len(), 2);
        assert!(queue.pause_for_memory(2, || Some((GIB, GIB))));
        assert!(queue.pop(0).is_some());
        assert_eq!(queue.pressure(8), None);
    }

    #[test]
    fn bulk_workers_recheck_headroom_before_claiming_the_only_job() {
        for (commit, phys) in [(8 * GIB, 842 << 20), (296 << 20, 8 * GIB)] {
            let mut queue = Queue::new();
            let p = Arc::new(Pending::new(Vec::new(), None));
            assert!(!queue.pause_for_memory(2, || panic!("empty queue")));
            assert_eq!(queue.push(&p, QUEUED), Some(true));
            assert!(queue.pause_for_memory(1, || Some((commit, phys))));
            assert_eq!(p.queue_state.load(Ordering::Relaxed), QUEUED);
            assert!(queue.pause_for_memory(2, || Some((8 * GIB, COMMIT_LOW_BYTES))));
            assert!(!queue.pause_for_memory(0, || panic!("last worker cannot pause")));
            assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        }
    }

    #[test]
    fn worker_counts_scale_with_cpu_and_ram() {
        // 16 GB PCs cap at 3 workers even on high-core CPUs.
        assert_eq!(default_workers_for(16, Some(15)), 3);
        assert_eq!(hold_workers_for(16, Some(15)), 3);
        // 32 GB, 12-thread PC: capped at 8 workers (both steady and hold) to avoid RAM exhaustion (#239).
        assert_eq!(default_workers_for(12, Some(31)), 8);
        assert_eq!(hold_workers_for(12, Some(31)), 8);
        // 64 GB, 16-thread PC: 12 steady, 16 during startup menu hold.
        assert_eq!(default_workers_for(16, Some(63)), 12);
        assert_eq!(hold_workers_for(16, Some(63)), 16);
        // 128 GB, 32-thread PC: 24 steady and 24 hold.
        assert_eq!(default_workers_for(32, Some(127)), 24);
        assert_eq!(hold_workers_for(32, Some(127)), 24);
        // Burst workers only exit once menu hold ends.
        assert!(!leaves(15, 12, true));
        assert!(leaves(15, 12, false));
        assert!(!leaves(11, 12, false));
    }

    #[test]
    fn drawn_samples_do_not_allow_unseen_preloads_below_their_floor() {
        for headroom in [(3 * GIB, 8 * GIB), (8 * GIB, 3 * GIB)] {
            let checks = PreloadChecks::new();
            let allow = |tier| {
                let floor = preload_floor_for(PreloadNoDepthMode::Auto, tier).unwrap();
                checks.allows(tier, floor, || Some(headroom))
            };
            // With one shared counter only the drawn requests would sample.
            for _ in 0..2 {
                assert!(allow(TIER_DRAWN));
                for _ in 0..31 {
                    assert!(!allow(TIER_NO_DEPTH_SHADOW));
                }
            }
        }
    }

    #[test]
    fn preload_samples_are_shared_by_unseen_tiers_and_expire_after_32_admissions() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_UNSEEN_FLOOR_BYTES;
        let resume = floor + PRELOAD_RECOVERY_MARGIN;
        assert!(checks.allows(TIER_NO_DEPTH_SHADOW, floor, || Some((resume, resume))));
        for _ in 1..32 {
            assert!(checks.allows(TIER_NO_DEPTH_OTHER, floor, || panic!("sampled too early")));
        }
        assert!(!checks.allows(TIER_NO_DEPTH_OTHER, floor, || Some((floor, floor - 1))));
        assert!(!checks.allows(TIER_NO_DEPTH_SHADOW, floor, || panic!("group already stopped")));
        assert!(checks.allows(TIER_DRAWN, PRELOAD_DRAWN_FLOOR_BYTES, || None));
    }

    #[test]
    fn preload_sampling_tightens_to_stride_4_near_the_memory_floor() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_UNSEEN_FLOOR_BYTES;
        let near = floor + PRELOAD_RECOVERY_MARGIN - 1;
        assert!(checks.allows(TIER_NO_DEPTH_SHADOW, floor, || Some((near, near))));
        for _ in 1..4 {
            assert!(checks.allows(TIER_NO_DEPTH_OTHER, floor, || panic!("sampled before stride 4")));
        }
        assert!(!checks.allows(TIER_NO_DEPTH_OTHER, floor, || Some((floor - 1, near))));
    }

    #[test]
    fn eviction_never_drops_failed_empty_asked_or_borrowed_pending() {
        let failed = Pending::new(Vec::new(), None);
        failed.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(failed.set_failed());
        assert!(failed.evict_if_unborrowed().is_none());
        assert!(failed.is_failed());

        let empty = Pending::new(Vec::new(), None);
        empty.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(empty.evict_if_unborrowed().is_none());
        assert_eq!(empty.made_state.load(Ordering::Acquire), MADE_EMPTY);
    }

    #[test]
    fn pressure_trim_resamples_drawn_without_reopening_an_unsafe_interval() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        assert!(checks.allows(TIER_NO_DEPTH_OTHER, PRELOAD_UNSEEN_FLOOR_BYTES, || None));
        assert!(!checks.allows(TIER_DRAWN, floor, || Some((8 * GIB, 1646 << 20))));
        checks.resample_drawn();
        assert!(!checks.allows(TIER_DRAWN, floor, || Some((8 * GIB, floor))));
        checks.resample_drawn();
        assert!(!checks.allows(TIER_DRAWN, floor, || Some((floor - 1, 8 * GIB))));
        checks.resample_drawn();
        assert!(checks.allows(TIER_DRAWN, floor, || Some((8 * GIB, floor + PRELOAD_RECOVERY_MARGIN))));
        assert!(checks.allows(TIER_NO_DEPTH_OTHER, PRELOAD_UNSEEN_FLOOR_BYTES, || panic!("unrelated tier")));
    }

    #[test]
    fn pressure_trim_invalidates_a_sample_taken_before_it_started() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let sampled = std::cell::Cell::new(false);
        assert!(checks.allows(TIER_DRAWN, floor, || {
            if !sampled.replace(true) {
                checks.resample_drawn();
                Some((8 * GIB, GIB))
            } else {
                Some((8 * GIB, 8 * GIB))
            }
        }));
        assert!(sampled.get());
    }

    #[test]
    fn late_preload_sample_cannot_restart_a_paused_group() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        // A second worker finishes its check while the first is still sampling.
        assert!(!checks.allows(TIER_DRAWN, floor, || {
            assert!(!checks.allows(TIER_DRAWN, floor, || Some((0, 0))));
            Some((8 * GIB, 8 * GIB))
        }));
        assert!(!checks.allows(TIER_DRAWN, floor, || panic!("group already stopped")));
    }

    #[test]
    fn render_phase_batch_can_use_unspent_trim_grace_after_the_menu_drains() {
        let scope = PhasePreloads::default();
        let mut queue = Queue::new();
        let drawn = Arc::new(Pending::new(Vec::new(), None));
        drawn.mark_preload_drawn();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let start = Instant::now();
        assert!(scope.enabled(true));
        assert_eq!(queue.preload_delay(floor, start, || panic!("empty menu queue")), None);
        assert!(!scope.enabled(false));
        scope.during(|| {
            // The title is constructing the batch. Both HOLD and AT_PHASES
            // are clear as the worker tries to claim its first drawn job.
            assert_eq!(queue.push(&drawn, QUEUED), Some(true));
            assert!(scope.enabled(false));
            let later = start + Duration::from_secs(17);
            let low = || Some((37565 << 20, 1670 << 20));
            assert_eq!(queue.preload_delay(floor, later, low), Some(Duration::from_millis(100)));
            assert_eq!(drawn.queue_state.load(Ordering::Relaxed), QUEUED);
            // The host wait starts after construction. No new deadline.
            assert!(scope.enabled(true));
            assert_eq!(queue.preload_delay(floor, later + Duration::from_secs(2), || Some((8 * GIB, 3 * GIB))), None);
            assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &drawn));
        });
        assert!(!scope.enabled(false));
    }

    #[test]
    fn phase_preloads_do_not_leak_out_of_nested_construction() {
        let scope = PhasePreloads::default();
        let result = scope.during(|| {
            scope.during(|| assert!(scope.enabled(false)));
            assert!(scope.enabled(false));
            42
        });
        assert_eq!(result, 42);
        assert!(!scope.enabled(false));
    }

    #[test]
    fn drawn_preloads_wait_once_and_promote_on_request() {
        let mut queue = Queue::new();
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.mark_preload_drawn();
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        let start = Instant::now();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let low = || Some((8 * GIB, 854 << 20));
        assert_eq!(queue.preload_delay(floor, start, || Some((GIB, 8 * GIB))), None);
        assert_eq!(queue.preload_delay(floor, start, || None), None);
        assert_eq!(queue.preload_deadline, None);
        assert_eq!(queue.preload_delay(floor, start, low), Some(Duration::from_millis(100)));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), QUEUED);
        let later = start + Duration::from_millis(2450);
        assert_eq!(queue.preload_delay(floor, later, low), Some(Duration::from_millis(50)));
        assert_eq!(queue.push(&p, REQUESTED), Some(false));
        assert_eq!(queue.preload_delay(floor, later, || panic!("requested")), None);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        assert_eq!(queue.preload_delay(floor, start + Duration::from_secs(3), low), None);
    }

    #[test]
    fn preload_grace_does_not_hold_compute_or_renew_on_another_dip() {
        let mut queue = Queue::new();
        let start = Instant::now();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.queue_state.store(QUEUED, Ordering::Relaxed);
        queue.preload_drawn.push_back(p.clone());
        queue.compute_queued.push_back(p);
        assert_eq!(queue.preload_delay(floor, start, || panic!("compute first")), None);
        queue.compute_queued.clear();
        let low = || Some((8 * GIB, GIB));
        assert!(queue.preload_delay(floor, start, low).is_some());
        let after = start + Duration::from_secs(1);
        assert!(queue.preload_delay(floor, after, || Some((8 * GIB, 2294 << 20))).is_some());
        assert_eq!(queue.preload_delay(floor, after, || Some((8 * GIB, 3 * GIB))), None);
        assert_eq!(queue.preload_delay(floor, start + Duration::from_secs(3), low), None);
    }

    #[test]
    fn stale_priority_entries_do_not_force_a_drawn_preload_through_the_floor() {
        let mut queue = Queue::new();
        let old = Arc::new(Pending::new(Vec::new(), None));
        old.queue_state.store(MAKING, Ordering::Relaxed);
        queue.requested.push_back(old.clone());
        queue.compute_queued.push_back(old.clone());
        queue.preload_drawn.push_back(old);
        let drawn = Arc::new(Pending::new(Vec::new(), None));
        drawn.mark_preload_drawn();
        assert_eq!(queue.push(&drawn, QUEUED), Some(true));
        let now = Instant::now();
        let delay = queue.preload_delay(PRELOAD_DRAWN_FLOOR_BYTES, now, || Some((8 * GIB, GIB)));
        assert!(delay.is_some());
        assert!(queue.requested.is_empty() && queue.compute_queued.is_empty());
        assert_eq!(queue.preload_drawn.len(), 1);
        assert_eq!(drawn.queue_state.load(Ordering::Relaxed), QUEUED);
    }

    #[test]
    fn paused_preloads_require_fresh_physical_and_commit_margin_to_resume() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let resume = floor + PRELOAD_RECOVERY_MARGIN;
        for headroom in [Some((8 * GIB, GIB)), None, Some((resume - 1, 8 * GIB)), Some((8 * GIB, resume - 1))] {
            assert!(!checks.allows(TIER_DRAWN, floor, || headroom));
            for _ in 1..32 {
                assert!(!checks.allows(TIER_DRAWN, floor, || panic!("early resample")));
            }
        }
        assert!(checks.allows(TIER_DRAWN, floor, || Some((resume, resume))));
        assert!(checks.allows(TIER_DRAWN, floor, || panic!("recovered")));
    }

    #[test]
    fn delayed_sample_is_retried_after_another_full_interval() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let first = std::cell::Cell::new(true);
        assert!(!checks.allows(TIER_DRAWN, floor, || {
            if first.replace(false) {
                // Other workers fill one interval before this sample returns.
                for _ in 0..32 {
                    assert!(checks.allows(TIER_DRAWN, floor, || Some((floor, floor))));
                }
                Some((floor, floor))
            } else {
                Some((floor - 1, floor))
            }
        }));
    }

    #[test]
    fn preload_no_depth_mode_parsing_and_ram_floors() {
        assert_eq!(parse_preload_no_depth_mode(None, false), PreloadNoDepthMode::Auto);
        assert_eq!(parse_preload_no_depth_mode(None, true), PreloadNoDepthMode::Drawn);
        assert_eq!(parse_preload_no_depth_mode_for(None, false, Some(15)), PreloadNoDepthMode::Drawn);
        assert_eq!(parse_preload_no_depth_mode_for(None, false, Some(16)), PreloadNoDepthMode::Drawn);
        assert_eq!(parse_preload_no_depth_mode_for(None, false, Some(32)), PreloadNoDepthMode::Auto);
        assert_eq!(parse_preload_no_depth_mode_for(Some("shadows"), false, Some(16)), PreloadNoDepthMode::Auto);
        assert_eq!(parse_preload_no_depth_mode(Some("all"), true), PreloadNoDepthMode::All);
        assert_eq!(parse_preload_no_depth_mode(Some("force"), false), PreloadNoDepthMode::Force);
        assert_eq!(parse_preload_no_depth_mode(Some("shadows"), false), PreloadNoDepthMode::Auto);
        assert_eq!(parse_preload_no_depth_mode(Some("drawn"), false), PreloadNoDepthMode::Drawn);
        assert_eq!(parse_preload_no_depth_mode(Some("0"), false), PreloadNoDepthMode::Off);
        assert_eq!(parse_preload_no_depth_mode(Some("off"), false), PreloadNoDepthMode::Off);

        // Auto preloads drawn and rts=0 shadow casters, skipping unseen non-shadow and graphics_depth.
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Auto, TIER_NONE), None);
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::Auto, TIER_DRAWN),
            Some(PRELOAD_DRAWN_FLOOR_BYTES)
        );
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::Auto, TIER_NO_DEPTH_SHADOW),
            Some(PRELOAD_UNSEEN_FLOOR_BYTES)
        );
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Auto, TIER_NO_DEPTH_OTHER), None);

        // All includes TIER_NO_DEPTH_OTHER at 4 GiB floor; Force lowers floor to 1.5 GiB.
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::All, TIER_NO_DEPTH_OTHER),
            Some(PRELOAD_UNSEEN_FLOOR_BYTES)
        );
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::Force, TIER_NO_DEPTH_OTHER),
            Some(PRELOAD_ALL_FLOOR_BYTES)
        );

        // Drawn skips both unseen tiers; Off skips all.
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Drawn, TIER_NO_DEPTH_SHADOW), None);
        assert!(preload_floor_for(PreloadNoDepthMode::Drawn, TIER_DRAWN).is_some());
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Off, TIER_DRAWN), None);

        // RAM headroom check enforces both commit and physical free RAM floors.
        assert!(headroom_allows_preload(Some((8 * GIB, 8 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
        assert!(!headroom_allows_preload(Some((3 * GIB, 8 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
        assert!(!headroom_allows_preload(Some((8 * GIB, 3 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
        assert!(headroom_allows_preload(None, PRELOAD_UNSEEN_FLOOR_BYTES));
    }

    #[test]
    fn a_cached_description_keys_as_the_plain_hash_does() {
        let hash = "0123456789abcdef";
        let long = "s".repeat(1100);
        let name_sets: [&[(&str, &str)]; 6] = [
            &[],
            &[("compute", hash)],
            &[("vertex", hash), ("pixel", hash)],
            &[("mesh", hash), ("amplification", hash), ("pixel", hash)],
            &[(&long[..1008], hash)],
            &[(&long, hash)],
        ];
        let lengths = [
            0, 1, 950, 981, 982, 1001, 1023, 1024, 1025, 2000, 2047, 2048, 2049,
            3071, 3072, 4095, 4096, 4097, 5000, 8192, 9001,
        ];
        for len in lengths {
            let text: String = (0..len).map(|i| char::from(b'!' + (i * 7 % 90) as u8)).collect();
            let described = Described::new(text.clone());
            for names in name_sets.iter().chain(&name_sets) {
                let plain = key_of_described(names.iter().copied(), &text);
                assert_eq!(described.key(names.iter().copied()), plain, "text of {len} bytes after {names:?}");
            }
        }
    }

    #[test]
    fn different_hashes_of_the_same_length_share_only_the_right_subtrees() {
        let text = "s".repeat(4097);
        let described = Described::new(text.clone());
        let first = [("compute", "0123456789abcdef")];
        let second = [("compute", "fedcba9876543210")];
        let first_plain = key_of_described(first.iter().copied(), &text);
        let second_plain = key_of_described(second.iter().copied(), &text);
        assert_ne!(first_plain, second_plain);
        assert_eq!(described.key(first.iter().copied()), first_plain);
        assert_eq!(described.key(second.iter().copied()), second_plain);
        assert_eq!(described.key(first.iter().copied()), first_plain);
    }

    #[test]
    fn rx9000_and_amd_leave_out_policy() {
        assert!(amd_rx9000(0x7550));
        assert!(amd_rx9000(0x7590));
        assert!(!amd_rx9000(0x744c));
        assert!(!amd_rx9000(0x747e));
        assert_eq!(amd_leave_out_list(None, true), vec![AMD_MESH_RX9000]);
        assert!(amd_leave_out_list(None, false).is_empty());
        assert!(amd_leave_out_list(Some("off"), true).is_empty());
        assert!(amd_leave_out_list(Some("0"), true).is_empty());
        assert!(amd_leave_out_list(Some("None"), true).is_empty());
        assert_eq!(amd_leave_out_list(Some("on"), false), vec![AMD_MESH_RX9000]);
        assert_eq!(amd_leave_out_list(Some("1"), false), vec![AMD_MESH_RX9000]);
        assert_eq!(
            amd_leave_out_list(Some("default,4cc64e0e379e2541"), true),
            vec![AMD_MESH_RX9000, AMD_MESH_ASKED]
        );
        assert_eq!(
            amd_leave_out_list(Some("default,4CC64E0E379E2541"), false),
            vec![AMD_MESH_ASKED]
        );
        assert_eq!(
            amd_leave_out_list(Some("a567b9ef845fb680,878933b499cfa14d"), true),
            vec!["a567b9ef845fb680", "878933b499cfa14d"]
        );
        assert_eq!(
            amd_leave_out_list(Some("default,on,06a8af4c912176a2,xyz,1234"), true),
            vec![AMD_MESH_RX9000]
        );
    }

    #[test]
    fn in_world_caps_limit_small_cpus() {
        for logical in [4, 6, 8, 12] {
            let cap = in_world_worker_cap_for(logical);
            assert_eq!(cap, 1);
            assert_eq!(in_world_requested_cap_for(logical, cap), 2);
            assert!(allow_in_world_unasked_warming(true, logical));
            assert!(!allow_in_world_unasked_warming(false, logical));
        }
        assert_eq!(in_world_worker_cap_for(16), 2);
        assert_eq!(in_world_requested_cap_for(16, 2), 3);
        assert!(allow_in_world_unasked_warming(false, 16));
        assert_eq!(in_world_worker_cap_for(24), 3);
        assert_eq!(in_world_requested_cap_for(24, 3), 3);
    }

    #[test]
    fn cold_pso_eviction_hysteresis_protects_drawn_psos_and_rate_limits_oom() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // Zero preloaded PSOs always early-returns.
        assert_eq!(
            plan_cold_pso_eviction(0, PreloadNoDepthMode::Auto, Some(512 * MIB), true, true, false),
            None
        );
        // 16 GB laptop hovering at 1.8 GiB free in Drawn mode never evicts TIER_DRAWN
        // and never scans SHARED for unseen PSOs.
        assert_eq!(
            plan_cold_pso_eviction(500, PreloadNoDepthMode::Drawn, Some(1800 * MIB), false, false, false),
            None
        );
        // Auto mode at 1.8 GiB free evicts unseen PSOs (not drawn) up to MAX_EVICT_PER_SWEEP.
        assert_eq!(
            plan_cold_pso_eviction(500, PreloadNoDepthMode::Auto, Some(1800 * MIB), false, false, false),
            Some(EvictPlan {
                evict_drawn: false,
                limit: MAX_EVICT_PER_SWEEP,
            })
        );
        // True OOM (< 768 MiB) or vram_critical caps drawn eviction to 64 and obeys cooldown.
        assert_eq!(
            plan_cold_pso_eviction(500, PreloadNoDepthMode::Drawn, Some(700 * MIB), false, false, false),
            Some(EvictPlan {
                evict_drawn: true,
                limit: MAX_EVICT_DRAWN_PER_SWEEP,
            })
        );
        assert_eq!(
            plan_cold_pso_eviction(500, PreloadNoDepthMode::Drawn, Some(700 * MIB), false, false, true),
            None
        );
        assert_eq!(
            plan_cold_pso_eviction(500, PreloadNoDepthMode::Drawn, Some(6 * GIB), false, true, false),
            Some(EvictPlan {
                evict_drawn: true,
                limit: MAX_EVICT_DRAWN_PER_SWEEP,
            })
        );
    }

    #[test]
    fn pop_with_skips_unasked_warming_only_when_disabled() {
        let mut queue = Queue::new();
        let warming = Arc::new(Pending::new(Vec::new(), None));
        let drawn = Arc::new(Pending::new(Vec::new(), None));
        drawn.mark_preload_drawn();
        warming.queue_state.store(QUEUED, Ordering::Relaxed);
        queue.queued.push_back(Arc::clone(&warming));
        assert!(queue.pop_with(0, false).is_none());
        drawn.queue_state.store(QUEUED, Ordering::Relaxed);
        queue.preload_drawn.push_back(Arc::clone(&drawn));
        assert!(Arc::ptr_eq(&queue.pop_with(0, false).unwrap(), &drawn));
        assert!(queue.pop_with(0, false).is_none());
        assert!(Arc::ptr_eq(&queue.pop_with(0, true).unwrap(), &warming));
    }
}
