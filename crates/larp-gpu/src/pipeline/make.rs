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

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use blake3::hazmat::{
    ChainingValue, HasherExt, Mode, left_subtree_len, merge_subtrees_non_root, merge_subtrees_root,
};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

mod offline;
mod prebind;
pub use offline::{PrepareScope, Prepared, prepare_listed};

/// Startup preload priority tiers for graphics pipelines kept resident in RAM.
const TIER_NONE: u8 = 0;
/// Previously drawn in an earlier session (`drawn-pipelines.txt`), bake, or cull.
const TIER_DRAWN: u8 = 1;
/// Depth-only shadow casters (`graphics_no_depth` with `NumRenderTargets == 0`).
const TIER_NO_DEPTH_SHADOW: u8 = 2;
/// Remaining non-depth-tested graphics pipelines (lighting, post-FX, UI, decals).
const TIER_NO_DEPTH_OTHER: u8 = 3;

/// Physical RAM threshold (GiB, rounded down from `GlobalMemoryStatusEx`) at
/// or below which native Windows defaults `LARP_PRELOAD_NO_DEPTH` to
/// [`PreloadNoDepthMode::Drawn`] and caps `drawn-pipelines.txt` preloads.
/// Windows reports ~15.2–16.0 GiB on 16 GB PCs and ~23–24+ GiB on 24 GB+ PCs,
/// so `<= 20` cleanly selects 16 GB class systems while keeping `>= 24 GiB` PCs
/// in [`PreloadNoDepthMode::Auto`].
pub(super) const LOW_RAM_PRELOAD_GIB: u64 = 20;

/// `LARP_PRELOAD_NO_DEPTH` policy for keeping non-async graphics pipelines
/// resident in RAM during startup to eliminate mid-gameplay draw stalls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreloadNoDepthMode {
    /// Default on native Windows with `>= 24 GiB` RAM: preload previously
    /// drawn/bake/cull pipelines plus all `rts == 0` depth-only shadow-caster
    /// `graphics_no_depth` PSOs (~18k PSOs, ~15 s startup, ~600 MB RAM),
    /// stopping unseen preloads if RAM/commit headroom drops below the safety
    /// floor.
    Auto,
    /// Preload `drawn` + all `graphics_no_depth` (~73k PSOs, ~2 min startup)
    /// guarded by the 4 GiB RAM floor (`force` lowers floor to 1.5 GiB).
    All,
    /// Preload `drawn` + all `graphics_no_depth` down to an emergency 1.5 GiB floor.
    Force,
    /// Preload only previously drawn, bake, and cull pipelines (default on
    /// Wine and on `<= 20 GiB` / 16 GB class native Windows PCs).
    Drawn,
    /// Legacy behavior: only compute pipelines stay resident at startup.
    Off,
}

fn parse_preload_no_depth_mode(
    val: Option<&str>,
    on_wine: bool,
    ram_gib: Option<u64>,
) -> PreloadNoDepthMode {
    let default = if on_wine || ram_gib.is_some_and(|gb| gb <= LOW_RAM_PRELOAD_GIB) {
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
        let mode = parse_preload_no_depth_mode(env.as_deref(), crate::host::on_wine(), ram_gib);
        tracing::info!(?mode, ram_gib = ?ram_gib, "pipelines: graphics_no_depth startup preload mode");
        mode
    })
}

/// Minimum free physical RAM and Windows commit headroom required to keep
/// unseen `graphics_no_depth` PSOs resident (4 GiB in `Auto`/`All`).
/// Drawn/bake/cull use 2 GiB. Only `Force` uses 1.5 GiB for all groups.
const PRELOAD_UNSEEN_FLOOR_BYTES: u64 = 4 << 30;
const PRELOAD_DRAWN_FLOOR_BYTES: u64 = 2 << 30;
const PRELOAD_ALL_FLOOR_BYTES: u64 = 1536 << 20;

fn preload_floor_for(mode: PreloadNoDepthMode, tier: u8) -> Option<u64> {
    match (mode, tier) {
        (PreloadNoDepthMode::Off, _) | (_, TIER_NONE) => None,
        (PreloadNoDepthMode::Drawn, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::Drawn, _) => None,
        (PreloadNoDepthMode::Auto, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::Auto, TIER_NO_DEPTH_SHADOW) => Some(PRELOAD_UNSEEN_FLOOR_BYTES),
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
        let resume = floor.saturating_add(512 << 20);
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
// check. Count admissions across intervals so a delayed sample cannot
// authorize a later interval.
struct PreloadChecks {
    drawn: AtomicU64,
    unseen: AtomicU64,
}

impl PreloadChecks {
    const fn new() -> Self {
        Self { drawn: AtomicU64::new(0), unseen: AtomicU64::new(0) }
    }

    fn allows(&self, tier: u8, floor: u64, sample: impl Fn() -> Option<(u64, u64)>) -> bool {
        const SAMPLE_STRIDE: u64 = 32;
        const STOPPED: u64 = u64::MAX;
        let group = if tier == TIER_DRAWN { &self.drawn } else { &self.unseen };
        let mut admitted = group.load(Ordering::Relaxed);
        while admitted != STOPPED {
            if admitted.is_multiple_of(SAMPLE_STRIDE) {
                let headroom = sample();
                if !headroom_allows_preload(headroom, floor) {
                    if group.swap(STOPPED, Ordering::Relaxed) != STOPPED {
                        let (commit_mb, phys_mb) = headroom.map_or((0, 0), |(c, p)| (c >> 20, p >> 20));
                        tracing::info!(
                            tier,
                            floor_mb = floor >> 20,
                            avail_commit_mb = commit_mb,
                            avail_phys_mb = phys_mb,
                            "pipelines: memory floor reached for this preload group, remaining pipelines will load on demand"
                        );
                    }
                    return false;
                }
            }
            // Workers can sample concurrently, but only one starts the
            // interval. A late sample cannot reopen a stopped group.
            match group.compare_exchange(admitted, admitted + 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(current) => admitted = current,
            }
        }
        false
    }
}

static PRELOAD_RAM_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn preload_allowed_for(tier: u8) -> bool {
    static CHECKS: PreloadChecks = PreloadChecks::new();
    let Some(floor) = preload_floor_for(preload_no_depth_mode(), tier) else {
        return false;
    };
    let allowed = CHECKS.allows(tier, floor, avail_memory_headroom);
    if !allowed {
        PRELOAD_RAM_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
    allowed
}

/// What the title is held for where it builds its render phases
/// ([`wait_until_all_made`]), `LARP_STARTUP_HOLD`.
///
/// The list of earlier runs names every pipeline the title has created,
/// some 89,000 and their quad mask variants, and a session draws with a few
/// thousand of them: in one catalog 4,114 of the 88,885 listed had been
/// drawn in any run, with 698 quad mask variants and the 2,682 compute
/// pipelines. With every blob refused or new (a driver update, a change of
/// translation) making all of them held the title 875 s on its loading
/// screen, in one cold run of 43,194 compiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartupHold {
    /// Every queued pipeline, those listed included.
    All,
    /// Those it needs at once ([`needed_at_start`]): compute, those drawn in
    /// earlier runs (with bake and cull, and their quad mask variants), and
    /// those the startup preload keeps. The others are made by the in-world
    /// workers after it ([`in_world_worker_cap`]); a draw that asks for one
    /// not made yet goes ahead of them and waits, as in a warm run.
    Needed,
}

/// The fewest pipelines drawn in earlier runs for [`StartupHold::Needed`] to
/// be the default: below it the list says too little of what a session
/// draws (a first run has none), and the title is held for all.
const NEEDED_HOLD_MIN_DRAWN: usize = 500;

fn parse_startup_hold(val: Option<&str>, drawn: usize) -> StartupHold {
    let default = if drawn >= NEEDED_HOLD_MIN_DRAWN { StartupHold::Needed } else { StartupHold::All };
    let Some(raw) = val else { return default };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "all" | "0" | "off" | "false" | "no" => StartupHold::All,
        "needed" | "drawn" | "1" | "on" | "true" | "yes" => StartupHold::Needed,
        _ => {
            tracing::warn!(value = raw, "LARP_STARTUP_HOLD: unrecognized value (expected all or needed); using default");
            default
        }
    }
}

fn startup_hold() -> StartupHold {
    static HOLD_FOR: OnceLock<StartupHold> = OnceLock::new();
    *HOLD_FOR.get_or_init(|| {
        let drawn = prior_draws().len();
        let hold = parse_startup_hold(std::env::var("LARP_STARTUP_HOLD").ok().as_deref(), drawn);
        tracing::info!(?hold, drawn_in_earlier_runs = drawn, "pipelines: what the title is held for at its render phases");
        hold
    })
}

/// Counts `p`, newly queued, in `needed` if the title is held for it
/// ([`needed_at_start`]).
fn count_needed(p: &Pending, mode: PreloadNoDepthMode, needed: &AtomicU64) {
    if needed_at_start(p.computes(), p.preload_tier(), mode) && !p.needed.swap(true, Ordering::Relaxed) {
        needed.fetch_add(1, Ordering::Relaxed);
    }
}

/// Takes `p`, finished, out of `needed` if it was counted there.
fn uncount_needed(p: &Pending, needed: &AtomicU64) {
    if p.needed.swap(false, Ordering::Relaxed) {
        needed.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Whether the title is held for this pipeline under [`StartupHold::Needed`]:
/// compute, a preload tier the startup preload keeps ([`preload_floor_for`]),
/// or drawn in an earlier run (bake and cull included).
fn needed_at_start(compute: bool, tier: u8, mode: PreloadNoDepthMode) -> bool {
    compute || tier == TIER_DRAWN || preload_floor_for(mode, tier).is_some()
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    /// The worker making it now, as its index plus one; 0 while no worker
    /// is ([`Queue::begin`] sets it, [`Making`] clears it when done): whose
    /// priority a thread that waits for it raises ([`boost_maker`]).
    maker: AtomicU32,
    /// Startup preload tier ([`TIER_NONE`]..=[`TIER_NO_DEPTH_OTHER`]).
    preload_tier: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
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
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
    /// Counted in [`NEEDED_WAITING`] since it was queued ([`start`]), until
    /// it is finished ([`finished`]).
    needed: AtomicBool,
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

    /// [`Pending::new`] with the state's description already formatted
    /// (`None` without a state): the same key, hashed through `described`'s
    /// cache ([`Described::key`]).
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
            maker: AtomicU32::new(0),
            preload_tier: AtomicU8::new(tier),
            made: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            base: None,
            needed: AtomicBool::new(false),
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
            maker: AtomicU32::new(0),
            preload_tier: AtomicU8::new(TIER_NONE),
            made: OnceLock::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            base: Some(base.clone()),
            needed: AtomicBool::new(false),
        }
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
        (tier != TIER_NONE && preload_allowed_for(tier))
            || (self.asked.load(Ordering::Relaxed) == u64::MAX && extra_retention(self.base.is_some()))
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self, prebind_on_worker: bool) {
        if self.made.get().is_some() {
            return;
        }
        let host = || self.host_pipeline();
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
        let is_compute = self.computes();
        let warming = !is_compute && !keep_preload && self.asked.load(Ordering::Relaxed) == u64::MAX;
        let expected = if warming { super::manifest::expected(&self.key) } else { None };
        let decision = super::manifest::warm_decision(
            super::manifest::mode(),
            warming,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::on_disk),
        );
        let skip = decision == super::manifest::Warm::Skip;
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::unless_on_disk(warming, host);
                let name = super::blobs::take_last_name();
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
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
                made
            },
        );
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
            let kept = if compute {
                &KEPT_COMPUTE
            } else if keep_preload && self.asked.load(Ordering::Relaxed) == u64::MAX {
                &KEPT_PRELOADED
            } else {
                &KEPT_FOR_DRAWS
            };
            kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            let _ = self.made.set(made);
            // Full fence before reading `DONE_WAITERS` in `notify_done` so a waiter
            // that increments `DONE_WAITERS` before re-checking `self.made.get()`
            // can never miss a wakeup.
            std::sync::atomic::fence(Ordering::SeqCst);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        notify_done();
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// Its host pipeline, made or created from its blob ([`HostPipeline::new`]):
    /// a quad mask variant's with its base's graphics state.
    fn host_pipeline(&self) -> Option<HostPipeline> {
        match &self.base {
            _ if self.shaders.iter().any(|shader| left_out_on_amd(&shader.hash)) => {
                tracing::info!(pipeline = %self.key, "skipping AMD glass prepass (LARP_AMD_GLASS_PREPASS=1 forces compilation)");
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
            let _ = self.made.set(None);
            std::sync::atomic::fence(Ordering::SeqCst);
            notify_done();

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
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
        if !asked {
            self.warmed.store(true, Ordering::Relaxed);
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

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics, and the slowest made: [`note_making`]).
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| format!("{} {} {}", s.stage, s.hash, entry_name(&s.container).unwrap_or("?")))
            .collect();
        named.join(", ")
    }
}

/// [`key_of`] with the graphics state's description already formatted
/// (empty without a state).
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

/// A `GraphicsState::describe()` text many pipelines share, with what of
/// [`key_of_described`]'s hash the text alone decides.
///
/// The key hashes the shaders' names and then the text. BLAKE3 hashes its
/// input as a tree of 1024-byte chunks, so every chunk but the first holds
/// text only, and what it and the subtrees above it hash to depends on the
/// text and on how many bytes of names precede it, not on the names. Those
/// subtree values are kept per length of names; a key then hashes its first
/// chunk and joins it with them. The keys are the ones `key_of_described`
/// gives, byte for byte.
pub(crate) struct Described {
    text: String,
    /// By length of the names before the text: the chaining values of the
    /// right subtrees on the way from the root to the first chunk, root first.
    tails: RefCell<Vec<(usize, Vec<ChainingValue>)>>,
}

impl Described {
    pub(crate) fn new(text: String) -> Described {
        Described { text, tails: RefCell::new(Vec::new()) }
    }

    /// [`key_of_described`] of `shaders` and this text.
    pub(crate) fn key<'a>(&self, shaders: impl Iterator<Item = (&'a str, &'a str)> + Clone) -> String {
        let text = self.text.as_bytes();
        let names: usize = shaders.clone().map(|(stage, hash)| stage.len() + hash.len()).sum();
        // One chunk in all, or names that fill the first: nothing to share.
        if names >= blake3::CHUNK_LEN || names + text.len() <= blake3::CHUNK_LEN {
            return key_of_described(shaders, &self.text);
        }
        let mut tails = self.tails.borrow_mut();
        let at = tails.iter().position(|(n, _)| *n == names).unwrap_or_else(|| {
            tails.push((names, right_subtrees(names, text)));
            tails.len() - 1
        });
        let mut first = blake3::Hasher::new();
        for (stage, hash) in shaders {
            first.update(stage.as_bytes());
            first.update(hash.as_bytes());
        }
        first.update(&text[..blake3::CHUNK_LEN - names]);
        let mut left = first.finalize_non_root();
        let (root, below) = tails[at].1.split_first().expect("more than one chunk");
        for right in below.iter().rev() {
            left = merge_subtrees_non_root(&left, right, Mode::Hash);
        }
        merge_subtrees_root(&left, root, Mode::Hash).to_hex()[..32].to_owned()
    }
}

/// For an input of `names` bytes and then `text`, longer than one chunk: the
/// chaining value of each right subtree met going from the root down to the
/// first chunk, root first. None of them holds a byte of the names.
fn right_subtrees(names: usize, text: &[u8]) -> Vec<ChainingValue> {
    let mut rights = Vec::new();
    let mut len = names + text.len();
    while len > blake3::CHUNK_LEN {
        let left = left_subtree_len(len as u64) as usize;
        let mut right = blake3::Hasher::new();
        right.set_input_offset(left as u64);
        right.update(&text[left - names..len - names]);
        rights.push(right.finalize_non_root());
        len = left;
    }
    rights
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let described = graphics.map(GraphicsState::describe);
    key_of_described(shaders, described.as_deref().unwrap_or(""))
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
/// container holds it (diagnostics, and the slowest made).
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
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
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

/// Of [`WAITING`], those the title is held for under
/// [`StartupHold::Needed`] ([`needed_at_start`]).
static NEEDED_WAITING: AtomicU64 = AtomicU64::new(0);

/// The title's hold ended with pipelines still queued, which the in-world
/// workers make after it ([`StartupHold::Needed`]), and since when.
static RELEASED_EARLY: OnceLock<Instant> = OnceLock::new();

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Non-blocking peek: returns the host pipeline only if already compiled,
/// without queuing, waiting, or advancing drop/quad tracking.
pub(crate) fn peek(p: &Arc<Pending>) -> Option<&HostPipeline> {
    p.made.get().and_then(Option::as_ref)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if let Some(made) = p.made.get() {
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
            }
        }
        return made.as_ref();
    }
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        if !p.computes() {
            super::created::note_drawn(&p.key);
        }
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
    }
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
        if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
            wait_lasting(p, frame);
        }
    }
    p.made.get()?.as_ref()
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
    } else if p.made.get().is_none() {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        // A worker took it (`claim` saw it taken, and `Queue::begin` set its
        // maker under the same lock): it may run below normal, this thread
        // does not, so raise it for as long as it makes `p`.
        boost_maker(p);
        let _waiter = DoneWaiter::enter();
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Duration::from_secs(60);
        while p.made.get().is_none() {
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
    let began = Instant::now();
    p.make_caught();
    note_making(p, u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX));
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    finished(p);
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
    let kept = p.made.get().is_some();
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

/// Waits until `p` is made or `left` has passed. At each wake the worker
/// making it, once one has taken it, is raised to normal priority
/// ([`boost_maker`]), outside `DONE`'s lock; `made` is looked at under the
/// lock before each wait, and set before the lock is taken to notify, so no
/// notification is missed. A pipeline still queued when the wait begins has
/// no maker to raise, and the next wake may be its own completion: the
/// worker that takes it raises itself then, the ask being made before
/// ([`boost_on_pop`]).
fn until_made(p: &Pending, left: Duration) {
    if p.made.get().is_some() {
        return;
    }
    let started = Instant::now();
    let _waiter = DoneWaiter::enter();
    let (lock, done) = &DONE;
    loop {
        boost_maker(p);
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        let _ = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner());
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
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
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
fn prior_draws() -> &'static HashSet<String> {
    static DRAWN: OnceLock<HashSet<String>> = OnceLock::new();
    DRAWN.get_or_init(super::created::drawn)
}

fn preload_on_creation(lazy: bool, compute: bool, tier: u8) -> bool {
    !lazy || compute || tier == TIER_DRAWN
}

/// Compute dispatches are synchronous. Deferring them to their first
/// dispatch can cost seconds of the opening sequence while its clock runs.
/// In lazy mode use the title's own two creation batches, with the usual
/// startup workers and render-phase fence, without replaying every permutation.
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static START: std::sync::Once = std::sync::Once::new();
    let lazy = lazy_pipelines();
    START.call_once(|| {
        if lazy {
            set_worker_phase(&HOLD, true);
            LISTED_QUEUED.store(true, Ordering::Relaxed);
            tracing::info!(drawn = prior_draws().len(), "pipelines: selective startup for lazy compilation");
            progress();
        } else {
            listed();
        }
    });
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    if !p.computes() && prior_draws().contains(p.key()) {
        p.mark_preload_drawn();
    }
    if preload_on_creation(lazy, p.computes(), p.preload_tier()) {
        queue(&p);
    }
    if lazy && !p.computes() {
        static QUADS: OnceLock<HashSet<String>> = OnceLock::new();
        if QUADS.get_or_init(super::created::quads).contains(p.key()) {
            let q = shared(Pending::quad_of(&p));
            q.mark_preload_drawn();
            queue(&q);
        }
    }
    p
}

/// The process's peak committed private memory and peak working set, for
/// the startup phase line: two counters, no walk of the working set. `None`
/// where the system does not report them.
fn peak_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
    filled.then_some((c.PeakPagefileUsage as u64, c.PeakWorkingSetSize as u64))
}

/// Queues every pipeline the list of earlier runs names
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
/// creations do.
fn listed() {
    set_worker_phase(&HOLD, true);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        let began = Instant::now();
        // Before any listed pipeline is queued: those it names with a blob on
        // disk are passed over undescribed (`Pending::make`).
        super::manifest::load();
        let with_variant = super::created::quads();
        let drawn_keys = prior_draws();
        let [mut queued, mut variants, mut drawn_marked] = [0u64; 3];
        let mut variant_candidates: Vec<Arc<Pending>> = Vec::new();
        // What is read here is also what the first save of the list needs
        // of the files (`super::created::seed`), so that the blobs' writer
        // does not read and key them again; only when both read whole.
        let read = super::blobs::dir().map(|dir| {
            super::created::read_listed_with(dir, &with_variant, |pending| {
                let p = shared(pending);
                if drawn_keys.contains(p.key()) {
                    p.mark_preload_drawn();
                    drawn_marked += 1;
                }
                queue(&p);
                queued += 1;
                if !with_variant.is_empty() && p.graphics.is_some() {
                    variant_candidates.push(Arc::clone(&p));
                }
                p
            })
        });
        let (without_shader, target_sets_len, catalog_bytes, catalog_mapped) = match read {
            Some(Ok(mut read)) => {
                let target_sets = std::mem::take(&mut read.target_sets);
                let target_sets_len = target_sets.len();
                let n = read.without_shader;
                let bytes = read.catalog_bytes;
                let mapped = read.catalog_mapped;
                super::created::seed(read);
                if !target_sets.is_empty() {
                    let mut matched_states: HashMap<usize, bool> = HashMap::new();
                    for p in &variant_candidates {
                        let Some(g) = p.graphics.as_deref() else { continue };
                        let ptr = std::ptr::from_ref(g) as usize;
                        let matched = *matched_states
                            .entry(ptr)
                            .or_insert_with(|| target_sets.contains(&g.target_set()));
                        if matched {
                            let q = shared(Pending::quad_of(p));
                            if drawn_keys.contains(q.key()) {
                                q.mark_preload_drawn();
                                drawn_marked += 1;
                            }
                            queue(&q);
                            variants += 1;
                        }
                    }
                }
                (n, target_sets_len, bytes, mapped)
            }
            Some(Err(e)) => {
                tracing::warn!(error = %e, "pipelines: the listed creations could not be read");
                (0, 0, 0, false)
            }
            None => (0, 0, 0, false),
        };
        drop(variant_candidates);
        let (peak_private, peak_working) = peak_memory().unwrap_or((0, 0));
        tracing::info!(
            catalog_bytes,
            catalog_mmap = catalog_mapped,
            listed = queued + without_shader,
            queued,
            quad_mask_variants = variants,
            drawn_preloads = drawn_marked,
            their_target_sets = target_sets_len,
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            peak_private_mib = peak_private >> 20,
            peak_working_mib = peak_working >> 20,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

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

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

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
///
/// Under [`StartupHold::Needed`] it returns once those the title needs at
/// once are made ([`NEEDED_WAITING`]), and the rest are left to the in-world
/// workers ([`release_early`]).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    let needed = NEEDED_WAITING.load(Ordering::Relaxed);
    let hold = startup_hold();
    feeder();
    set_worker_phase(&AT_PHASES, true);
    sync_driver_compiler_priority(true);
    while held_at_phases(
        hold,
        LISTED_QUEUED.load(Ordering::Relaxed),
        WAITING.load(Ordering::Relaxed),
        NEEDED_WAITING.load(Ordering::Relaxed),
    ) {
        std::thread::sleep(Duration::from_millis(50));
    }
    set_worker_phase(&AT_PHASES, false);
    sync_driver_compiler_priority(false);
    let left = WAITING.load(Ordering::Relaxed);
    if hold == StartupHold::Needed && left > 0 && startup_active() {
        release_early(left);
    }
    // Not with the in-world workers' backlog still queued: each of its makes
    // would read its DXIL back from disk. The last of them sheds it
    // ([`say_drained`]). Off the title's thread: the shed flushes the
    // shader cache's writes first (up to 2 s).
    if RELEASED_EARLY.get().is_none() {
        let spawned = std::thread::Builder::new().name("larp-shed-dxil".into()).spawn(super::shed_dxil);
        if spawned.is_err() {
            super::shed_dxil();
        }
    }
    let [graphics_ns, compute_ns] = [0, 1].map(|i| MAKING_NS_BY_KIND[i].load(Ordering::Relaxed));
    tracing::info!(
        ?hold,
        queued_at_its_start = waiting,
        needed_at_its_start = needed,
        left_to_in_world_workers = left,
        ms = began.elapsed().as_millis() as u64,
        compute_making_s = compute_ns / 1_000_000_000,
        graphics_making_s = graphics_ns / 1_000_000_000,
        "pipelines: the title's render phases are built, it was held until the pipelines it waits for were made"
    );
    let slowest = SLOWEST.lock().unwrap_or_else(|e| e.into_inner());
    if !slowest.is_empty() {
        let named: Vec<String> = slowest.iter().map(|(ms, shaders)| format!("{ms} ms [{shaders}]")).collect();
        tracing::info!(slowest = %named.join("; "), "pipelines: the slowest made so far");
    }
}

/// Whether the title still waits at its render phases: under
/// [`StartupHold::All`] while anything is queued, under
/// [`StartupHold::Needed`] while the list is still being queued or a
/// pipeline it needs is ([`needed_at_start`]).
fn held_at_phases(hold: StartupHold, listed_queued: bool, waiting: u64, needed: u64) -> bool {
    match hold {
        StartupHold::All => waiting > 0,
        StartupHold::Needed => waiting > 0 && (!listed_queued || needed > 0),
    }
}

/// Ends the startup hold with `left` pipelines queued: the workers past the
/// in-world cap stop taking them ([`next`]), the driver's compiler and the
/// workers go back below normal priority, and the progress shows no more.
fn release_early(left: u64) {
    let _ = RELEASED_EARLY.set(Instant::now());
    end_startup();
    sync_driver_compiler_priority(false);
    tracing::info!(
        left,
        made = FINISHED.load(Ordering::Relaxed),
        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
        kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
        kept_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
        in_world_workers = in_world_worker_cap(),
        "pipelines: what the title needs at once is made; the rest are made by the in-world workers (LARP_STARTUP_HOLD=all holds it for all)"
    );
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// Time spent making pipelines, by workers and title threads: graphics,
/// compute.
static MAKING_NS_BY_KIND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The slowest pipelines made so far, slowest first, in ms with their
/// shaders: where a cold start's time goes ([`wait_until_all_made`]).
static SLOWEST: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
const SLOWEST_KEPT: usize = 24;
/// Faster than this is never among the slowest worth naming.
const SLOW_MS: u64 = 500;

/// Times a make of `p` that took `ns`, by kind ([`MAKING_NS_BY_KIND`]) and
/// among the slowest ([`SLOWEST`]).
fn note_making(p: &Pending, ns: u64) {
    MAKING_NS_BY_KIND[usize::from(p.computes())].fetch_add(ns, Ordering::Relaxed);
    let ms = ns / 1_000_000;
    if ms < SLOW_MS {
        return;
    }
    let mut slowest = SLOWEST.lock().unwrap_or_else(|e| e.into_inner());
    if slowest.len() < SLOWEST_KEPT || slowest.last().is_some_and(|&(least, _)| ms > least) {
        let at = slowest.partition_point(|&(other, _)| other >= ms);
        slowest.insert(at, (ms, p.named()));
        slowest.truncate(SLOWEST_KEPT);
    }
}

/// One left the queue made.
fn finished(p: &Pending) {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    uncount_needed(p, &NEEDED_WAITING);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
        if let Some(released) = RELEASED_EARLY.get() {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    made = FINISHED.load(Ordering::Relaxed),
                    skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                    s_after_release = released.elapsed().as_secs(),
                    made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
                    "pipelines: those left to the in-world workers are made"
                );
            }
        }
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

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar.
    const SHOWN_FROM: u64 = 10;
    let banner = std::env::var("LARP_PIPELINE_BANNER").unwrap_or_default().trim().to_ascii_lowercase();
    let hide_banner = hide_pipeline_banner() || matches!(banner.as_str(), "off" | "0");
    let startup_only = banner == "startup";
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(move || {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64)> = None;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let waiting = WAITING.load(Ordering::Relaxed);
            let made = FINISHED.load(Ordering::Relaxed).saturating_sub(batch_from);
            let of = made + waiting;
            let hold = HOLD.load(Ordering::Relaxed);
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    end_startup();
                    sync_driver_compiler_priority(false);
                    tracing::info!(
                        made,
                        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
                        kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
                        kept_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
                        preload_ram_skipped = PRELOAD_RAM_SKIPPED.load(Ordering::Relaxed),
                        worker_priority_boosts = BOOSTS.load(Ordering::Relaxed),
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
            // The backlog left to the in-world workers is made in play
            // ([`release_early`]): no bar over the picture for it.
            let in_play = startup_only || RELEASED_EARLY.get().is_some();
            let visible = !hide_banner && (hold || (!in_play && of >= SHOWN_FROM));
            if visible && shown != Some((made, of)) {
                shown = Some((made, of));
                crate::overlay::show_at_top(progress_panel(made, of));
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
fn progress_panel(made: u64, of: u64) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let count = format!("{made} / {of}");
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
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
    }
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
        }
    }

    /// Worker `worker` made what it popped last.
    fn done(&mut self, worker: usize) {
        self.compiling.retain(|&(w, _)| w != worker);
    }

    // Called under QUEUE immediately before claiming work, including
    // after a wakeup. No sleeping or driver work while holding this lock.
    fn pause_for_memory(&mut self, worker: usize, sample: impl FnOnce() -> Option<(u64, u64)>) -> bool {
        if worker == 0 || (self.requested.is_empty() && self.compute_queued.is_empty()
            && self.preload_drawn.is_empty() && self.preload_shadows.is_empty()
            && self.preload_other.is_empty() && self.queued.is_empty())
        {
            return false;
        }
        let available = sample();
        let next = self.bulk_limit.update(available.map(|(commit, phys)| commit.min(phys)));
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
        worker >= next.slots(usize::MAX)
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
                TIER_NO_DEPTH_OTHER => self.preload_other.push_back(p.clone()),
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
        p.maker.store(worker_id(worker), Ordering::Release);
    }

    fn pop_requested(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.done(worker);
        let p = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED)?;
        self.begin(worker, &p);
        Some(p)
    }

    fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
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
            .or_else(|| Self::pop_from_graphics(&mut self.queued, &self.compiling))?;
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

fn set_worker_phase(flag: &AtomicBool, active: bool) {
    // Reclassify sleepers under the same lock as the eligibility check and wait.
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    flag.store(active, Ordering::Relaxed);
    if !bulk_building() {
        queue.bulk_limit = BulkLimit::Full;
    }
    for work in [Work::Any, Work::Requested, Work::Parked] {
        work.signal().notify_all();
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
            // Counted under the queue's lock, before a worker can finish it.
            count_needed(p, preload_no_depth_mode(), &NEEDED_WAITING);
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        for work in Work::wake_targets(priority) {
            work.signal().notify_one();
        }
    }
}

/// How many pipeline workers may run concurrently during active gameplay
/// (`!bulk_building()`): `(logical / 6).clamp(1, 3)` (MiniXS #501 — 2 on 6C/12T),
/// overrideable via `LARP_IN_WORLD_PIPELINE_WORKERS`.
fn in_world_worker_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let default = (logical / 6).clamp(1, 3);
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
        (logical / 3).clamp(2, 3).max(in_world_worker_cap())
    })
}

/// Whether burst worker `index` leaves once startup compilation ends
/// (`index >= steady && !holding`).
fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

fn next(worker: usize, steady: usize) -> Option<Arc<Pending>> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let cap = in_world_worker_cap();
    let req_cap = in_world_requested_cap();
    loop {
        if leaves(worker, steady, startup_active()) {
            queue.done(worker);
            return None;
        }
        let bulk = bulk_building();
        if bulk && queue.pause_for_memory(worker, avail_memory_headroom) {
            queue.done(worker);
            // Hand the wake to another eligible worker before parking. Worker
            // zero always drains, even if this was the only job enqueued.
            Work::Any.signal().notify_one();
            queue = Work::Parked.signal().wait_timeout(queue, Duration::from_millis(100))
                .unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        let work = Work::for_worker(worker, cap, req_cap, bulk);
        let popped = match work {
            Work::Any => queue.pop(worker),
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
pub(super) fn total_ram_gib() -> Option<u64> {
    memory_status().filter(|m| m.ull_total_phys > 0).map(|m| m.ull_total_phys >> 30)
}

// vodka-rdna 830c64b / 66a9a94 and VGLALALA/vodka-rdna #27. The breakable-glass
// prepass crashes amdxc64 on RX 9000, but omitting it can cause black or
// flickering car glass on RX 6000/7000. Offline and live PSOs share this gate.
static GLASS_SAFE: AtomicBool = AtomicBool::new(false);

/// Called for the selected AMD adapter before starting pipeline workers.
pub(crate) fn set_glass_safe_device(device: u32) {
    GLASS_SAFE.store(glass_safe_device(device), Ordering::Relaxed);
}

fn glass_safe_device(device: u32) -> bool {
    // Radeon RX display IDs from pciutils/pciids (vendor 1002). The surrounding
    // range also contains USB controllers and Instinct accelerators.
    matches!(
        device,
        0x73A5 | 0x73AF | 0x73BF // Navi 21
        | 0x73DF // Navi 22
        | 0x73EF | 0x73FF // Navi 23
        | 0x7424 | 0x743F // Navi 24
        | 0x744C // Navi 31
        | 0x747E // Navi 32
        | 0x73F0 | 0x7480 | 0x7483 | 0x7499 | 0x749F // Navi 33
    )
}

fn glass_override(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

pub(crate) fn left_out_on_amd(hash: &str) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    skip_glass(
        hash,
        larp_shader::emit::host_is_amd(),
        GLASS_SAFE.load(Ordering::Relaxed),
        *ASKED.get_or_init(|| glass_override(std::env::var("LARP_AMD_GLASS_PREPASS").ok().as_deref())),
    )
}

fn skip_glass(hash: &str, amd: bool, safe: bool, asked: Option<bool>) -> bool {
    amd && !asked.unwrap_or(safe) && hash.eq_ignore_ascii_case("cad3ecfdcdcf2a7d")
}

/// The most pipeline workers a PC's physical memory lets compile concurrently
/// (~400–600 MB driver working set each; 32 GiB capped at 8 so PCs with
/// background apps open do not exhaust physical RAM and thrash the pagefile, #239;
/// 48 GiB+ allows up to 24 workers while `fit_to_free_ram` and live headroom
/// throttling keep free RAM bounded).
fn memory_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 8,
        Some(gb) if gb < 48 => 16,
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

/// How many workers make pipelines: returns `(steady, while_held)`.
/// `LARP_PIPELINE_WORKERS` (or `LARP_PRELOAD_THREADS` / `LARP_PRELOAD_CPU`:
/// `low`, `medium`, `high`, `max`, or a number) overrides both counts.
fn worker_count() -> (usize, usize) {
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
    let limits = worker_limits(logical, ram_gib, asked, larp_shader::emit::host_is_amd());
    let avail_phys = memory_status().map(|m| m.ull_avail_phys);
    let (steady, while_held) = if asked.is_some() { limits } else { fit_to_free_ram(limits, avail_phys) };
    let workers = std::env::var("LARP_IN_WORLD_PIPELINE_WORKERS")
        .ok().and_then(|n| n.trim().parse::<usize>().ok())
        .map_or(steady, |n| n.clamp(1, while_held.max(1)));
    tracing::info!(
        workers, while_held, logical, ram_gib = ?ram_gib, avail_phys_mb = ?avail_phys.map(|b| b >> 20),
        "host pipeline workers: started"
    );
    (workers, while_held)
}

/// Tightest of Windows virtual commit headroom (`ullAvailPageFile`) and
/// physical free RAM (`ullAvailPhys`): monitoring both prevents high-core
/// compile bursts from exhausting physical RAM and disk-thrashing a System
/// Managed pagefile while virtual commit still looks healthy (#239).
pub(super) fn avail_memory_headroom() -> Option<(u64, u64)> {
    memory_status().map(|m| (m.ull_avail_page_file, m.ull_avail_phys))
}

const CRITICAL_BYTES: u64 = 1 << 30;
const COMMIT_LOW_BYTES: u64 = 2 << 30;
const RESUME_BYTES: u64 = 3 << 30;
const THROTTLED_WORKERS: usize = 2;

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

/// Workers a waiting thread can raise ([`boost_maker`]); any past these
/// keep their own priority throughout.
const BOOSTABLE: usize = 64;

/// Each worker's thread, duplicated with only the rights to set and read
/// its priority ([`register_worker`]); 0 before it starts or if that
/// failed. Never closed: a waiter may hold one it just read, and a closed
/// handle's value can be reused for another object; a thread that left
/// keeps a valid handle its priority calls fail on.
static WORKER_HANDLES: [AtomicUsize; BOOSTABLE] = [const { AtomicUsize::new(0) }; BOOSTABLE];

/// Boost state per worker in [`BOOSTED`]: unboosted, provisionally
/// checking ownership under [`PRIORITY_LOCKS`], or raised to normal priority.
/// Separating `BOOST_CHECKING` from `BOOST_RAISED` keeps `after_made`
/// lock-free when unboosted without letting a stale waiter's provisional
/// check make a live waiter (or `boost_on_pop`) skip raising on its
/// lock-free fast path.
const BOOST_NONE: u8 = 0;
const BOOST_CHECKING: u8 = 1;
const BOOST_RAISED: u8 = 2;

/// Workers raised to normal priority by a thread waiting for the pipeline
/// they make ([`boost_maker`]), until they set themselves back
/// ([`after_made`]). Set and cleared only under the worker's lock
/// ([`PRIORITY_LOCKS`]); read without it only to skip taking it.
static BOOSTED: [AtomicU8; BOOSTABLE] = [const { AtomicU8::new(BOOST_NONE) }; BOOSTABLE];

/// Taken around each change of worker `i`'s priority and of its mark in
/// [`BOOSTED`], by the worker and by the threads that raise it: every
/// priority call on one worker is ordered by it, so a worker never sets
/// itself back over a raise it has not seen, and a raise never lands after
/// the worker is done with the pipeline it was for. Not taken by a worker
/// whose priority stays as it knows it, nor by a waiter that finds it marked.
static PRIORITY_LOCKS: [Mutex<()>; BOOSTABLE] = [const { Mutex::new(()) }; BOOSTABLE];

/// Worker `i`'s id in [`Pending::maker`]: its index plus one.
fn worker_id(i: usize) -> u32 {
    u32::try_from(i + 1).unwrap_or(u32::MAX)
}

/// Sets the calling worker's own priority and background-core binding: normal
/// (and unbound from E-cores), or below normal (and bound to E-cores).
/// Returns whether `SetThreadPriority` succeeded.
fn set_own_thread_priority(normal: bool) -> bool {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let priority = if normal { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
    // SAFETY: a plain call on our own thread's pseudo handle.
    let ok = unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 };
    crate::host::background_thread(!normal);
    ok
}

/// Keeps worker `i`'s thread handle for [`boost_maker`] (on the worker's own thread).
fn register_worker(i: usize) {
    use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    let Some(slot) = WORKER_HANDLES.get(i) else { return };
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: duplicates this thread's pseudo handle into a real one, for
    // this process, with no options.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
            0,
            0,
        )
    } != 0;
    if duplicated {
        slot.store(handle as usize, Ordering::Release);
    } else {
        tracing::debug!(worker = i, "host pipeline workers: no handle to raise one by, waits on it are not boosted");
    }
}

/// The worker a thread waiting for a pipeline raises: the one making it
/// (`maker`, its index plus one, [`Pending::maker`]), unless it is made or
/// past [`BOOSTABLE`].
fn boost_target(maker: u32, made: bool) -> Option<usize> {
    let i = usize::try_from(maker).ok()?.checked_sub(1)?;
    (!made && i < BOOSTABLE).then_some(i)
}

/// Raises a worker (`raise`) and marks it raised (`mark`), under its lock
/// (`lock`), if it is not marked yet and still makes the pipeline the raise
/// is for (`still_making`): whether it raised it. A `raise` that fails
/// (false) leaves it unmarked. Once at most, never retried: the worker
/// clears the mark and sets itself back only under the same lock
/// ([`after_made`], [`set_own_priority`]), so no raise lands unmarked after
/// it set itself back, and none outlasts the pipeline it was for.
///
/// `BOOST_CHECKING` is stored before `still_making` looks, as the worker
/// gives the pipeline up ([`Making`]) before it looks at the mark
/// ([`after_made`]), all sequentially consistent: either the worker sees
/// `!= BOOST_NONE` and waits for the lock to clear it, or `still_making`
/// sees the pipeline given up and the mark returns to `BOOST_NONE` with no
/// raise. Because the lock-free fast path only skips on `BOOST_RAISED`, a
/// stale waiter checking an already-finished pipeline never causes a
/// concurrent live waiter or `boost_on_pop` to skip raising.
fn raise_marked(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    still_making: impl FnOnce() -> bool,
    raise: impl FnOnce() -> bool,
) -> bool {
    if mark.load(Ordering::Acquire) == BOOST_RAISED {
        return false;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return false;
    }
    mark.store(BOOST_CHECKING, Ordering::SeqCst);
    if still_making() && raise() {
        mark.store(BOOST_RAISED, Ordering::SeqCst);
        return true;
    }
    mark.store(BOOST_NONE, Ordering::SeqCst);
    false
}

/// A worker's priority as it knows it (`raised`) after a pipeline: forgotten
/// if a waiter raised it meanwhile (`mark`), so the worker sets it again
/// before its next pipeline. Waiters only raise; only the worker lowers
/// itself. Its lock (`lock`) is taken only when `mark != BOOST_NONE`.
fn after_made(lock: &Mutex<()>, mark: &AtomicU8, raised: Option<bool>) -> Option<bool> {
    if mark.load(Ordering::SeqCst) == BOOST_NONE {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.swap(BOOST_NONE, Ordering::SeqCst) == BOOST_RAISED { None } else { raised }
}

/// Sets a worker's own priority (`set`, normal if true) to `want` for its
/// next pipeline, unless it has it already as it knows it (`raised`), or a
/// waiter raised it (`mark`): raised, it stays so until [`after_made`].
/// The priority it knows then. Under its lock (`lock`) only to change it,
/// so no waiter's raise falls between the look at the mark and the change.
fn set_own_priority(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    raised: Option<bool>,
    want: bool,
    set: impl FnOnce(bool),
) -> Option<bool> {
    if raised == Some(want) {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return raised;
    }
    set(want);
    Some(want)
}

/// Raises a worker that just took `p` ([`Queue::pop`]) itself (`raise`), if
/// a draw asked for `p` before ([`ready`] marks the ask before it queues it):
/// whether it did ([`raise_marked`]). A thread that waits for `p` and looks
/// at its maker later ([`boost_maker`]) finds it marked and leaves it.
fn boost_on_pop(lock: &Mutex<()>, mark: &AtomicU8, p: &Pending, raise: impl FnOnce() -> bool) -> bool {
    p.asked.load(Ordering::Relaxed) != u64::MAX && raise_marked(lock, mark, || true, raise)
}

/// Raises the worker making `p` (`raise`, given its index), through its
/// lock and mark in `locks` and `marks` ([`raise_marked`]): whether it did.
/// Its maker is looked at again under the lock, so a worker that finished
/// `p` or gave it up to another meanwhile is left as it is.
fn boost_maker_in(p: &Pending, locks: &[Mutex<()>], marks: &[AtomicU8], raise: impl FnOnce(usize) -> bool) -> bool {
    let target = || boost_target(p.maker.load(Ordering::SeqCst), p.made.get().is_some());
    let Some(i) = target() else { return false };
    let (Some(lock), Some(mark)) = (locks.get(i), marks.get(i)) else { return false };
    raise_marked(lock, mark, || target() == Some(i), || raise(i))
}

/// Raises the worker making `p` to normal priority, for a thread that waits
/// for it: a below-normal worker is otherwise preempted by the title's own
/// threads while the title's render thread waits on it (priority
/// inversion). Once per worker until it sets itself back ([`after_made`]);
/// never one that is done with `p` ([`boost_maker_in`]).
fn boost_maker(p: &Pending) {
    let raised = boost_maker_in(p, &PRIORITY_LOCKS, &BOOSTED, |i| {
        let handle = WORKER_HANDLES[i].load(Ordering::Acquire);
        // SAFETY: a handle of ours with the right to set the priority, never closed.
        handle != 0
            && unsafe {
                use windows_sys::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_NORMAL};
                SetThreadPriority(handle as windows_sys::Win32::Foundation::HANDLE, THREAD_PRIORITY_NORMAL) != 0
            }
    });
    if raised {
        BOOSTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Workers raised by a waiting thread ([`boost_maker`]) or at pop
/// ([`boost_on_pop`]), since the start.
static BOOSTS: AtomicU64 = AtomicU64::new(0);

/// Gives up a pipeline's maker (`slot`, [`Pending::maker`]) when the worker
/// whose id it holds (`id`, [`worker_id`]) is done with it, however
/// [`Pending::make`] ends. Left to another worker that took it since: one
/// released unasked ([`Pending::release_if_unasked`]) can be asked for,
/// queued and taken again before the worker that released it gets here.
struct Making<'a> {
    slot: &'a AtomicU32,
    id: u32,
}

impl<'a> Making<'a> {
    fn new(slot: &'a AtomicU32, id: u32) -> Self {
        Self { slot, id }
    }
}

impl Drop for Making<'_> {
    fn drop(&mut self) {
        // Sequentially consistent, before the worker looks at its mark
        // ([`raise_marked`]).
        let _ = self.slot.compare_exchange(self.id, 0, Ordering::SeqCst, Ordering::SeqCst);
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
        let (steady, while_held) = worker_count();
        let prebind_on_worker = prebind::enabled();
        for _ in 0..while_held {
            // Failed spawns must not leave a hole at worker zero, the only
            // worker guaranteed to drain under critical memory pressure.
            let i = started;
            WORKERS.fetch_add(1, Ordering::Relaxed);
            let spawned = super::worker_builder()
                .name(format!("larp-pipelines-{i}"))
                .spawn(move || {
                    crate::host::disable_thread_power_throttling();
                    register_worker(i);
                    // Its lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]); a
                    // worker past them has its own, which no waiter raises by.
                    let spare = (Mutex::new(()), AtomicU8::new(BOOST_NONE));
                    let (lock, mark) = match (PRIORITY_LOCKS.get(i), BOOSTED.get(i)) {
                        (Some(lock), Some(mark)) => (lock, mark),
                        _ => (&spare.0, &spare.1),
                    };
                    // Its blobs wait for room in the writers' queue; a
                    // title thread's do not (`super::blobs::queue`).
                    super::blobs::waits_for_room();
                    let mut current_bulk = set_own_priority(lock, mark, None, bulk_building(), |normal| {
                        set_own_thread_priority(normal);
                    });
                    loop {
                        if leaves(i, steady, startup_active()) {
                            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(i);
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        }
                        if !bulk_building() {
                            sync_driver_compiler_priority(false);
                        }
                        let asked = Instant::now();
                        let Some(p) = next(i, steady) else {
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        };
                        // A draw asked for it before this worker took it: a
                        // title thread may be waiting for it since it was
                        // queued, and found no maker to raise then. Raised
                        // from the start, and set back after it ([`after_made`]).
                        if boost_on_pop(lock, mark, &p, || set_own_thread_priority(true)) {
                            BOOSTS.fetch_add(1, Ordering::Relaxed);
                        }
                        let want = bulk_building();
                        current_bulk = set_own_priority(lock, mark, current_bulk, want, |normal| {
                            set_own_thread_priority(normal);
                        });
                        worker_makes_with_maker(Some(worker_id(i)), &p, asked, |p| p.make(prebind_on_worker));
                        // Raised by a waiter: only the worker sets itself
                        // back, at its next pipeline ([`after_made`]).
                        current_bulk = after_made(lock, mark, current_bulk);
                    }
                });
            if let Err(e) = spawned {
                WORKERS.fetch_sub(1, Ordering::Relaxed);
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                started += 1;
            }
        }
        started != 0
    })
}

/// A worker makes `p`, which it asked for at `asked` ([`next`]), and counts
/// it: also when `make` ([`Pending::make`]; a parameter for the tests)
/// panics, so that the worker goes on to the next one with nothing left
/// counted as busy or waiting ([`Pending::make_with`]).
#[cfg(test)]
fn worker_makes(p: &Pending, asked: Instant, make: impl FnOnce(&Pending)) {
    worker_makes_with_maker(None, p, asked, make);
}

fn worker_makes_with_maker(maker: Option<u32>, p: &Pending, asked: Instant, make: impl FnOnce(&Pending)) {
    let began = Instant::now();
    BUSY.fetch_add(1, Ordering::Relaxed);
    {
        // Cleared however `make` ends: no stale maker for a waiter to raise.
        let _making = maker.map(|id| Making::new(&p.maker, id));
        p.make_with(make);
    }
    BUSY.fetch_sub(1, Ordering::Relaxed);
    let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
    WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
    WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
    note_making(p, ns(began.elapsed()));
    finished(p);
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    let peak = PEAK.swap(0, Ordering::Relaxed);
    if peak >= 10 {
        super::shed_dxil();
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
            worker_priority_boosts = BOOSTS.load(Ordering::Relaxed),
            "host pipelines: all made"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts what the listed creations of a real catalog would compile
    /// under each way of cutting them. Reads only a copy of the folder named
    /// by `LARP_ANALYSE_CATALOG` (`created-*.bin`, `drawn-`/`quad-pipelines.txt`).
    #[test]
    #[ignore = "reads a real pipeline catalog named by LARP_ANALYSE_CATALOG"]
    fn analyse_real_catalog() {
        use std::collections::BTreeMap;
        let Ok(dir) = std::env::var("LARP_ANALYSE_CATALOG") else { return };
        let dir = std::path::PathBuf::from(dir);
        let lines = |name: &str| -> HashSet<String> {
            std::fs::read_to_string(dir.join(name))
                .unwrap_or_default()
                .lines()
                .map(|l| l.trim().to_owned())
                .filter(|l| !l.is_empty())
                .collect()
        };
        let drawn = lines("drawn-pipelines.txt");
        let quads = lines("quad-pipelines.txt");
        let mut all: Vec<Arc<Pending>> = Vec::new();
        let read = super::super::created::read_listed(&dir, |p| {
            let p = Arc::new(p);
            all.push(Arc::clone(&p));
            p
        })
        .expect("catalog reads");
        println!("listed={} without_shader={}", all.len(), read.without_shader);
        println!("drawn keys={} quad keys={}", drawn.len(), quads.len());

        let kind_of = |p: &Pending| -> String {
            let mut stages: Vec<&str> = p.shaders.iter().map(|s| s.stage).collect();
            stages.sort_unstable();
            stages.join("+")
        };
        let tuple_of = |p: &Pending| -> String {
            p.shaders.iter().map(|s| format!("{}:{}", s.stage, s.hash)).collect::<Vec<_>>().join(",")
        };
        let mut by_kind: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut tiers = [0usize; 4];
        let mut drawn_listed = 0usize;
        let mut quad_listed = 0usize;
        let mut no_dsv_test = 0usize;
        for p in &all {
            let e = by_kind.entry(kind_of(p)).or_default();
            e.0 += 1;
            if drawn.contains(p.key()) {
                e.1 += 1;
                drawn_listed += 1;
            }
            if quads.contains(p.key()) {
                quad_listed += 1;
            }
            tiers[p.preload_tier() as usize] += 1;
            if p.graphics.as_deref().is_some_and(GraphicsState::tests_without_depth_buffer) {
                no_dsv_test += 1;
            }
        }
        println!("by kind (all, drawn): {by_kind:?}");
        println!(
            "tiers none/drawn/no_depth_shadow/no_depth_other = {tiers:?}; listed in drawn={drawn_listed} in quads={quad_listed}; depth or stencil test without a depth buffer={no_dsv_test}"
        );

        // Unique counts over a subset, keyed by shader tuple and state parts.
        let unique = |subset: &dyn Fn(&Pending) -> bool, canonical: bool, wipe: &[&str]| -> usize {
            let mut seen = HashSet::new();
            for p in all.iter().filter(|p| subset(p)) {
                let state = p.graphics.as_deref().map_or(String::new(), |g| {
                    g.analysis_parts(canonical)
                        .into_iter()
                        .filter(|(name, _)| !wipe.contains(name))
                        .map(|(_, v)| v)
                        .collect::<Vec<_>>()
                        .join("|")
                });
                seen.insert(format!("{}#{state}", tuple_of(p)));
            }
            seen.len()
        };
        let tuples = |subset: &dyn Fn(&Pending) -> bool| -> usize {
            all.iter().filter(|p| subset(p)).map(|p| tuple_of(p)).collect::<HashSet<_>>().len()
        };
        let containers = |subset: &dyn Fn(&Pending) -> bool| -> usize {
            all.iter()
                .filter(|p| subset(p))
                .flat_map(|p| p.shaders.iter().map(|s| format!("{}:{}", s.stage, s.hash)))
                .collect::<HashSet<_>>()
                .len()
        };
        let every = |_: &Pending| true;
        let graphics = |p: &Pending| !p.computes();
        let in_drawn = |p: &Pending| drawn.contains(p.key());
        for (label, subset) in [
            ("all", &every as &dyn Fn(&Pending) -> bool),
            ("graphics", &graphics),
            ("drawn", &in_drawn),
        ] {
            println!(
                "[{label}] records={} raw_unique={} canonical_unique={} shader_tuples={} containers={}",
                all.iter().filter(|p| subset(p)).count(),
                unique(subset, false, &[]),
                unique(subset, true, &[]),
                tuples(subset),
                containers(subset),
            );
        }
        let base = unique(&graphics, true, &[]);
        for field in [
            "blend", "sample_mask", "cull", "fill_winding", "depth_bias", "depth_clip", "raster_other",
            "depth_test", "stencil", "inputs", "strip_cut", "topology", "targets", "depth_format", "samples",
        ] {
            let without = unique(&graphics, true, &[field]);
            println!("graphics canonical unique without {field:<13}: {without} (-{})", base - without);
        }
        let dynamic = unique(&graphics, true, &["depth_bias", "strip_cut"]);
        println!("graphics canonical unique with depth bias + strip cut dynamic: {dynamic} (-{})", base - dynamic);

        // The shader tuples with the most permutations.
        let mut groups: HashMap<String, usize> = HashMap::new();
        for p in all.iter().filter(|p| graphics(p)) {
            *groups.entry(tuple_of(p)).or_default() += 1;
        }
        let mut sizes: Vec<usize> = groups.values().copied().collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let singles = sizes.iter().filter(|&&n| n == 1).count();
        println!(
            "graphics tuples={} singletons={singles} largest={:?}",
            sizes.len(),
            &sizes[..sizes.len().min(15)]
        );
    }

    #[test]
    fn amd_pipeline_exceptions_are_narrow_and_overridable() {
        assert_eq!(worker_limits(32, Some(128), None, true), (8, 8));
        assert_eq!(worker_limits(32, Some(128), None, false), (24, 24));
        assert_eq!(worker_limits(32, Some(16), None, true), (4, 4));
        assert_eq!(worker_limits(32, Some(128), Some(12), true), (12, 12));
    }

    #[test]
    fn glass_prepass_defaults_to_known_radeon_rx_devices() {
        for id in [0x73BF, 0x73DF, 0x73EF, 0x743F, 0x744C, 0x747E, 0x7480, 0x73F0] {
            assert!(glass_safe_device(id), "{id:#06x}");
        }
        // Unset, APU, RDNA 1, USB, Instinct, unknown, RX 9070 and RX 9060.
        for id in [0, 0x164E, 0x731F, 0x73A4, 0x7408, 0x74A1, 0x74FF, 0x7550, 0x7590] {
            assert!(!glass_safe_device(id), "{id:#06x}");
        }
    }

    #[test]
    fn glass_prepass_overrides_only_affect_the_amd_glass_shader() {
        let glass = "CAD3ECFDCDCF2A7D";
        for value in [None, Some(""), Some("invalid")] {
            let asked = glass_override(value);
            assert!(skip_glass(glass, true, false, asked));
            assert!(!skip_glass(glass, true, true, asked));
        }
        for safe in [false, true] {
            let force_off = glass_override(Some(" 0 "));
            assert!(skip_glass(glass, true, safe, force_off));
            assert!(!skip_glass(glass, true, safe, glass_override(Some(" 1 "))));
            assert!(!skip_glass(glass, false, safe, force_off));
            assert!(!skip_glass("cad3ecfdcdcf2a7e", true, safe, force_off));
        }
    }

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_title_is_held_for_what_it_needs_only_with_a_list_of_draws() {
        use StartupHold::*;
        // A first run, or a list too short to go by: held for all.
        assert_eq!(parse_startup_hold(None, 0), All);
        assert_eq!(parse_startup_hold(None, NEEDED_HOLD_MIN_DRAWN - 1), All);
        assert_eq!(parse_startup_hold(None, NEEDED_HOLD_MIN_DRAWN), Needed);
        assert_eq!(parse_startup_hold(Some("  "), 4725), Needed);
        // The switch wins either way.
        assert_eq!(parse_startup_hold(Some("all"), 4725), All);
        assert_eq!(parse_startup_hold(Some(" ALL "), 4725), All);
        assert_eq!(parse_startup_hold(Some("0"), 4725), All);
        assert_eq!(parse_startup_hold(Some("needed"), 0), Needed);
        assert_eq!(parse_startup_hold(Some("drawn"), 0), Needed);
        assert_eq!(parse_startup_hold(Some("bogus"), 4725), Needed);
        assert_eq!(parse_startup_hold(Some("bogus"), 0), All);
    }

    #[test]
    fn the_title_needs_compute_drawn_and_what_the_preload_keeps() {
        use PreloadNoDepthMode::*;
        for mode in [Auto, All, Force, Drawn, Off] {
            assert!(needed_at_start(true, TIER_NONE, mode), "compute, {mode:?}");
            assert!(needed_at_start(false, TIER_DRAWN, mode), "drawn, {mode:?}");
            // Depth-tested world geometry is made after the hold.
            assert!(!needed_at_start(false, TIER_NONE, mode), "geometry, {mode:?}");
        }
        assert!(needed_at_start(false, TIER_NO_DEPTH_SHADOW, Auto));
        assert!(!needed_at_start(false, TIER_NO_DEPTH_OTHER, Auto));
        assert!(needed_at_start(false, TIER_NO_DEPTH_OTHER, All));
        assert!(needed_at_start(false, TIER_NO_DEPTH_OTHER, Force));
        assert!(!needed_at_start(false, TIER_NO_DEPTH_SHADOW, Drawn));
        assert!(!needed_at_start(false, TIER_NO_DEPTH_SHADOW, Off));
    }

    #[test]
    fn held_at_phases_waits_for_the_list_and_what_is_needed() {
        use StartupHold::*;
        // All: while anything is queued.
        assert!(held_at_phases(All, true, 1, 0));
        assert!(!held_at_phases(All, true, 0, 0));
        // Needed: while the list is still being queued, or a needed one is.
        assert!(held_at_phases(Needed, false, 40_000, 0));
        assert!(held_at_phases(Needed, true, 40_000, 1));
        assert!(!held_at_phases(Needed, true, 40_000, 0));
        // Nothing queued: never held (a warm run).
        assert!(!held_at_phases(Needed, false, 0, 0));
    }

    #[test]
    fn the_slowest_are_kept_slowest_first_and_bounded() {
        let p = Pending::new(Vec::new(), None);
        let ms = |n: u64| n * 1_000_000;
        // Fast makes are only counted by kind.
        note_making(&p, ms(SLOW_MS - 1));
        let len = |s: &Mutex<Vec<(u64, String)>>| s.lock().unwrap().len();
        let before = len(&SLOWEST);
        // A make far slower than any real one stands first; the list stays bounded.
        for n in 0..(SLOWEST_KEPT as u64 + 5) {
            note_making(&p, ms(10_000_000 + n));
        }
        let slowest = SLOWEST.lock().unwrap();
        assert!(before <= SLOWEST_KEPT);
        assert_eq!(slowest.len(), SLOWEST_KEPT);
        assert_eq!(slowest[0].0, 10_000_000 + SLOWEST_KEPT as u64 + 4);
        assert!(slowest.windows(2).all(|w| w[0].0 >= w[1].0));
    }

    #[test]
    fn a_needed_pipeline_is_counted_once_from_its_queueing_to_its_finish() {
        let needed = AtomicU64::new(0);
        let drawn = Pending::new(Vec::new(), None);
        drawn.preload_tier.store(TIER_DRAWN, Ordering::Relaxed);
        let geometry = Pending::new(Vec::new(), None);
        geometry.preload_tier.store(TIER_NONE, Ordering::Relaxed);
        count_needed(&drawn, PreloadNoDepthMode::Auto, &needed);
        count_needed(&geometry, PreloadNoDepthMode::Auto, &needed);
        assert_eq!(needed.load(Ordering::Relaxed), 1);
        // Queued again before it was finished: not counted twice.
        count_needed(&drawn, PreloadNoDepthMode::Auto, &needed);
        assert_eq!(needed.load(Ordering::Relaxed), 1);
        uncount_needed(&geometry, &needed);
        assert_eq!(needed.load(Ordering::Relaxed), 1);
        uncount_needed(&drawn, &needed);
        assert_eq!(needed.load(Ordering::Relaxed), 0);
        // Finished twice (made again after a release): no underflow.
        uncount_needed(&drawn, &needed);
        assert_eq!(needed.load(Ordering::Relaxed), 0);
    }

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
                if waiting.made.get().is_some() {
                    break;
                }
            }
            assert!(matches!(waiting.made.get(), Some(None)));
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
            let _ = p.made.set(None);
        });
        assert!(matches!(second.made.get(), Some(None)));
        assert_eq!(WAITING.load(Ordering::Relaxed), 0);
        assert_eq!(BUSY.load(Ordering::Relaxed), 0);
        assert_eq!(FINISHED.load(Ordering::Relaxed), before + 2);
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

    #[test]
    fn queue_tracks_each_shared_shader_once_and_quad_pixels_separately() {
        let shader = |stage: &'static str| {
            Arc::new(Shader {
                stage,
                hash: stage.to_owned(),
                blake3: [0; 32],
                cull: false,
                container: Vec::new(),
                builder_spilled: OnceLock::new(),
                compile_started: Default::default(),
                translated: OnceLock::new(),
                unreplaced: OnceLock::new(),
                quad: OnceLock::new(),
            })
        };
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
        // 16 GB PCs cap at 4 workers even on high-core CPUs.
        assert_eq!(default_workers_for(16, Some(15)), 4);
        assert_eq!(hold_workers_for(16, Some(15)), 4);
        // 32 GB, 12-thread PC: capped at 8 workers (both steady and hold) to avoid RAM exhaustion (#239).
        assert_eq!(default_workers_for(12, Some(31)), 8);
        assert_eq!(hold_workers_for(12, Some(31)), 8);
        // Between 32 GB and 48 GB stays at 16; 48 GB+ raises the non-AMD cap to 24.
        assert_eq!(memory_cap(Some(32)), 8);
        assert_eq!(memory_cap(Some(40)), 16);
        assert_eq!(memory_cap(Some(48)), 24);
        assert_eq!(memory_cap(Some(63)), 24);
        assert_eq!(memory_cap(Some(64)), 24);
        // 64 GB, 16-thread PC: 12 steady, 16 during startup menu hold.
        assert_eq!(default_workers_for(16, Some(63)), 12);
        assert_eq!(hold_workers_for(16, Some(63)), 16);
        // 64 GB, 32-thread PC: 24 steady and 24 hold on non-AMD; AMD keeps its 8-worker cap.
        assert_eq!(default_workers_for(32, Some(63)), 24);
        assert_eq!(hold_workers_for(32, Some(63)), 24);
        assert_eq!(worker_limits(32, Some(63), None, false), (24, 24));
        assert_eq!(worker_limits(32, Some(63), None, true), (8, 8));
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
        assert!(checks.allows(TIER_NO_DEPTH_SHADOW, floor, || Some((floor, floor))));
        for _ in 1..32 {
            assert!(checks.allows(TIER_NO_DEPTH_OTHER, floor, || panic!("sampled too early")));
        }
        assert!(!checks.allows(TIER_NO_DEPTH_OTHER, floor, || Some((floor, floor - 1))));
        assert!(!checks.allows(TIER_NO_DEPTH_SHADOW, floor, || panic!("group already stopped")));
        assert!(checks.allows(TIER_DRAWN, PRELOAD_DRAWN_FLOOR_BYTES, || None));
    }

    #[test]
    fn late_preload_sample_cannot_restart_a_stopped_group() {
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
        // RAM-scaled defaults on native Windows: <= 20 GiB (16 GB PCs reporting ~15-16 GiB)
        // selects `Drawn`; >= 24 GiB (reporting ~23-24+ GiB) and unknown keep `Auto`.
        for ram_16gb in [Some(8), Some(15), Some(16), Some(20)] {
            assert_eq!(parse_preload_no_depth_mode(None, false, ram_16gb), PreloadNoDepthMode::Drawn);
            assert_eq!(parse_preload_no_depth_mode(Some(""), false, ram_16gb), PreloadNoDepthMode::Drawn);
            assert_eq!(parse_preload_no_depth_mode(Some("bogus"), false, ram_16gb), PreloadNoDepthMode::Drawn);
            assert_eq!(parse_preload_no_depth_mode(None, true, ram_16gb), PreloadNoDepthMode::Drawn);
        }
        for ram_high in [Some(23), Some(24), Some(31), Some(32), Some(63), Some(64), None] {
            assert_eq!(parse_preload_no_depth_mode(None, false, ram_high), PreloadNoDepthMode::Auto);
            assert_eq!(parse_preload_no_depth_mode(Some(""), false, ram_high), PreloadNoDepthMode::Auto);
            assert_eq!(parse_preload_no_depth_mode(None, true, ram_high), PreloadNoDepthMode::Drawn);
        }
        // Explicit `LARP_PRELOAD_NO_DEPTH` overrides the RAM-based and Wine defaults.
        for ram in [Some(15), Some(16), Some(23), Some(24), Some(32), Some(64), None] {
            assert_eq!(parse_preload_no_depth_mode(Some("auto"), false, ram), PreloadNoDepthMode::Auto);
            assert_eq!(parse_preload_no_depth_mode(Some("auto"), true, ram), PreloadNoDepthMode::Auto);
            assert_eq!(parse_preload_no_depth_mode(Some("shadows"), false, ram), PreloadNoDepthMode::Auto);
            assert_eq!(parse_preload_no_depth_mode(Some("all"), true, ram), PreloadNoDepthMode::All);
            assert_eq!(parse_preload_no_depth_mode(Some("force"), false, ram), PreloadNoDepthMode::Force);
            assert_eq!(parse_preload_no_depth_mode(Some("drawn"), false, ram), PreloadNoDepthMode::Drawn);
            assert_eq!(parse_preload_no_depth_mode(Some("0"), false, ram), PreloadNoDepthMode::Off);
            assert_eq!(parse_preload_no_depth_mode(Some("off"), false, ram), PreloadNoDepthMode::Off);
        }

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

    /// A cached description gives `key_of_described`'s key at every length
    /// of names and text around the chunk and subtree boundaries, and again
    /// when its kept subtree values are reused.
    #[test]
    fn a_cached_description_keys_as_the_plain_hash_does() {
        let hash = "0123456789abcdef";
        let long = "s".repeat(1100);
        let name_sets: [&[(&str, &str)]; 6] = [
            &[],
            &[("compute", hash)],
            &[("vertex", hash), ("pixel", hash)],
            &[("mesh", hash), ("amplification", hash), ("pixel", hash)],
            // Names that end exactly at, and past, the first chunk.
            &[(&long[..1008], hash)],
            &[(&long, hash)],
        ];
        let lengths = [
            0, 1, 950, 981, 982, 1001, 1023, 1024, 1025, 2000, 2047, 2048, 2049, 3071, 3072, 4095, 4096, 4097, 5000,
            8192, 9001,
        ];
        for len in lengths {
            let text: String = (0..len).map(|i| char::from(b'!' + (i * 7 % 90) as u8)).collect();
            let described = Described::new(text.clone());
            // Twice over the sets: the second pass reads the kept values.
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

    fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
        Arc::new(Pending::new(vec![super::super::shader(stage, name.as_bytes())], None))
    }

    #[test]
    fn boost_targets_only_a_worker_making_a_pipeline_not_yet_made() {
        // No worker (queued, or a title thread makes it).
        assert_eq!(boost_target(0, false), None);
        assert_eq!(boost_target(1, false), Some(0));
        assert_eq!(boost_target(BOOSTABLE as u32, false), Some(BOOSTABLE - 1));
        // Made already: nothing to wait for.
        assert_eq!(boost_target(3, true), None);
        // Past the handles kept: left at its own priority.
        assert_eq!(boost_target(BOOSTABLE as u32 + 1, false), None);
        assert_eq!(boost_target(u32::MAX, false), None);
    }

    /// One worker's lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]).
    fn priority_slot() -> (Mutex<()>, AtomicU8) {
        (Mutex::new(()), AtomicU8::new(BOOST_NONE))
    }

    /// Runs `f` on another thread while `lock` is held here: what it
    /// returned, or `None` if it waited for the lock (5 s).
    fn without_lock<T: Send>(lock: &Mutex<()>, f: impl FnOnce() -> T + Send) -> Option<T> {
        let held = lock.lock().unwrap();
        std::thread::scope(|s| {
            let (sent, got) = std::sync::mpsc::channel();
            s.spawn(move || {
                let _ = sent.send(f());
            });
            let got = got.recv_timeout(Duration::from_secs(5)).ok();
            drop(held);
            got
        })
    }

    #[test]
    fn boost_is_raised_once_and_only_the_worker_sets_itself_back() {
        let (lock, mark) = priority_slot();
        // Not raised, and at the priority it knows: the worker keeps it,
        // without taking its lock.
        assert_eq!(without_lock(&lock, || after_made(&lock, &mark, Some(false))), Some(Some(false)));
        let kept = without_lock(&lock, || set_own_priority(&lock, &mark, Some(false), false, |_| panic!("kept")));
        assert_eq!(kept, Some(Some(false)));
        // The first waiter raises it; later ones find it marked, and leave
        // it without taking the lock.
        let mut raises = 0;
        assert!(raise_marked(&lock, &mark, || true, || {
            raises += 1;
            true
        }));
        assert_eq!(raises, 1);
        let later = without_lock(&lock, || raise_marked(&lock, &mark, || true, || panic!("raised already")));
        assert_eq!(later, Some(false));
        // Raised: the worker does not set itself back over it...
        assert_eq!(set_own_priority(&lock, &mark, None, false, |_| panic!("raised by a waiter")), None);
        // ...until done with the pipeline: forgotten, so set again before
        // the next, and only once.
        assert_eq!(after_made(&lock, &mark, Some(false)), None);
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
        assert_eq!(after_made(&lock, &mark, Some(false)), Some(false));
        let mut set = Vec::new();
        assert_eq!(set_own_priority(&lock, &mark, None, false, |normal| set.push(normal)), Some(false));
        assert_eq!(set, [false]);
        // A raise that fails (the thread is gone) leaves it unmarked.
        assert!(!raise_marked(&lock, &mark, || true, || false));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
    }

    /// Each place the worker's finishing can fall around a waiter's raise:
    /// the raise is made at most once (`raise` is `FnOnce`), never retried,
    /// and never left on a worker that no longer knows it is raised.
    #[test]
    fn a_raise_never_retries_or_outlasts_the_pipeline_it_was_for() {
        let id = worker_id(0);
        let still = |maker: &AtomicU32| boost_target(maker.load(Ordering::SeqCst), false) == Some(0);

        // Finished before the waiter took the lock: no raise, no mark.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        drop(Making::new(&maker, id));
        assert!(!raise_marked(&lock, &mark, || still(&maker), || panic!("no raise for a pipeline given up")));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished between the waiter's mark and its look: the worker sees
        // the mark and waits for the lock; the look sees the pipeline given
        // up, so no raise, and the mark is taken back before the worker
        // gets the lock. The worker keeps the priority it knows.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(
                &lock,
                &mark,
                || {
                    assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING, "checking before the look");
                    assert!(lock.try_lock().is_err(), "looked at under the lock");
                    drop(Making::new(&maker, id));
                    worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                    still(&maker)
                },
                || panic!("no raise for a pipeline given up"),
            );
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after), (false, Some(false)));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished during the raise: the worker waits for the lock, then
        // clears the mark and forgets its priority, so it sets itself back
        // before its next pipeline. Raised once.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let mut raises = 0;
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(&lock, &mark, || still(&maker), || {
                raises += 1;
                drop(Making::new(&maker, id));
                worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                true
            });
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after, raises), (true, None, 1));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // The worker setting itself below normal for a pipeline while a
        // waiter raises it for that pipeline: whichever takes the lock
        // first, it ends raised and marked.
        for worker_first in [true, false] {
            let (lock, mark) = priority_slot();
            let normal = AtomicBool::new(true);
            let set = |n: bool| normal.store(n, Ordering::SeqCst);
            let raise = || {
                normal.store(true, Ordering::SeqCst);
                true
            };
            let raised = if worker_first {
                let raised = set_own_priority(&lock, &mark, None, false, set);
                assert!(raise_marked(&lock, &mark, || true, raise));
                raised
            } else {
                assert!(raise_marked(&lock, &mark, || true, raise));
                set_own_priority(&lock, &mark, None, false, set)
            };
            assert!(
                normal.load(Ordering::SeqCst) && mark.load(Ordering::SeqCst) == BOOST_RAISED,
                "worker_first={worker_first}"
            );
            // Set back after that pipeline.
            assert_eq!(after_made(&lock, &mark, raised), None);
            assert_eq!(set_own_priority(&lock, &mark, None, false, set), Some(false));
            assert!(!normal.load(Ordering::SeqCst));
        }
    }

    /// A stale waiter provisionally checking a finished pipeline must not make
    /// a concurrent live waiter (or `boost_on_pop`) skip raising the worker for
    /// its new pipeline on the lock-free fast path.
    #[test]
    fn a_stale_waiter_checking_does_not_skip_a_live_waiter() {
        let (lock, mark) = priority_slot();
        let raises = AtomicU64::new(0);
        let (in_check_tx, in_check_rx) = std::sync::mpsc::channel();
        let (live_entered_tx, live_entered_rx) = std::sync::mpsc::channel();
        let (live_done_tx, live_done_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (stale_did, live_did) = std::thread::scope(|s| {
            let (lock, mark, raises) = (&lock, &mark, &raises);
            let stale = s.spawn(move || {
                raise_marked(
                    lock,
                    mark,
                    || {
                        in_check_tx.send(()).unwrap();
                        let _ = release_rx.recv_timeout(Duration::from_secs(5));
                        false
                    },
                    || panic!("stale waiter must not raise"),
                )
            });
            in_check_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING);
            let live = s.spawn(move || {
                live_entered_tx.send(()).unwrap();
                let did = raise_marked(
                    lock,
                    mark,
                    || true,
                    || {
                        raises.fetch_add(1, Ordering::SeqCst);
                        true
                    },
                );
                let _ = live_done_tx.send(did);
                did
            });
            live_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // While `stale` holds `lock` with `mark == BOOST_CHECKING`, `live` must wait on
            // `lock` rather than returning `false` on the lock-free fast path.
            assert_eq!(
                live_done_rx.recv_timeout(Duration::from_millis(30)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout),
                "live waiter returned early while stale waiter held BOOST_CHECKING"
            );
            release_tx.send(()).unwrap();
            let live_did = live_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(live.join().unwrap(), live_did);
            (stale.join().unwrap(), live_did)
        });
        assert!(!stale_did);
        assert!(live_did, "live waiter must raise once stale waiter rolls back");
        assert_eq!(raises.load(Ordering::SeqCst), 1);
    }

    /// A worker making pipelines one after another against a waiter that
    /// raises it all the time: while it makes one, it is marked or at the
    /// priority it knows (a raise it does not know of would be kept for
    /// good); and once nothing raises it, it is back below normal.
    #[test]
    fn raises_and_set_backs_on_one_worker_never_leave_it_raised() {
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(0);
        let normal = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        let raises = AtomicU64::new(0);
        let started = std::sync::Barrier::new(2);
        let id = worker_id(0);
        let raised = std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                started.wait();
                while !stop.load(Ordering::SeqCst) {
                    let target = || boost_target(maker.load(Ordering::SeqCst), false);
                    if target() == Some(0)
                        && raise_marked(&lock, &mark, || target() == Some(0), || {
                            normal.store(true, Ordering::SeqCst);
                            true
                        })
                    {
                        raises.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
            started.wait();
            let mut raised = None;
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut iter = 0u32;
            while iter < 20_000 || (raises.load(Ordering::Relaxed) == 0 && Instant::now() < deadline) {
                maker.store(id, Ordering::Release);
                raised = set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
                {
                    let _making = Making::new(&maker, id);
                    if iter >= 20_000 && raises.load(Ordering::Relaxed) == 0 {
                        std::thread::yield_now();
                    }
                    let _held = lock.lock().unwrap();
                    assert!(
                        mark.load(Ordering::SeqCst) == BOOST_RAISED || raised == Some(normal.load(Ordering::SeqCst)),
                        "raised without the worker knowing it"
                    );
                }
                raised = after_made(&lock, &mark, raised);
                iter += 1;
            }
            stop.store(true, Ordering::SeqCst);
            waiter.join().unwrap();
            assert!(raises.load(Ordering::Relaxed) > 0, "the waiter raised it at least once");
            raised
        });
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE, "no mark outlasts the last pipeline");
        set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
        assert!(!normal.load(Ordering::SeqCst), "back below normal");
    }

    /// A waiter that looked at the maker of the pipeline it waits for, but
    /// takes the worker's lock only after that worker finished it or gave
    /// it up to another: it leaves the worker as it is.
    #[test]
    fn a_waiter_leaves_a_worker_that_finished_or_gave_up_its_pipeline() {
        let locks = [const { Mutex::new(()) }; 4];
        let marks = [const { AtomicU8::new(BOOST_NONE) }; 4];
        for switched in [false, true] {
            let p = pending("pixel", "awaited");
            p.maker.store(worker_id(2), Ordering::Release);
            let raised = Mutex::new(Vec::new());
            let did = std::thread::scope(|s| {
                let held = locks[2].lock().unwrap();
                let waiter = s.spawn(|| {
                    boost_maker_in(&p, &locks, &marks, |i| {
                        raised.lock().unwrap().push(i);
                        true
                    })
                });
                // Time for the waiter to look and wait for the lock; one that
                // looks later finds the same and leaves worker 2 as well.
                std::thread::sleep(Duration::from_millis(20));
                if switched {
                    // Released unasked, asked for and taken by worker 3
                    // before worker 2's guard drops.
                    let _making = Making::new(&p.maker, worker_id(2));
                    p.maker.store(worker_id(3), Ordering::Release);
                } else {
                    let _ = p.made.set(None);
                    drop(Making::new(&p.maker, worker_id(2)));
                }
                drop(held);
                waiter.join().unwrap()
            });
            let raised = raised.into_inner().unwrap();
            assert_eq!(marks[2].load(Ordering::SeqCst), BOOST_NONE, "switched={switched}: worker 2 not raised");
            // A waiter that looked after the switch raises worker 3, which makes `p` now.
            assert!(raised.iter().all(|&i| switched && i == 3), "switched={switched}: {raised:?}");
            assert_eq!(did, !raised.is_empty());
            assert_eq!(p.maker.load(Ordering::Acquire), if switched { worker_id(3) } else { 0 });
            marks.iter().for_each(|m| m.store(BOOST_NONE, Ordering::SeqCst));
        }
        // Made before the first look: nothing to raise.
        let p = pending("pixel", "made");
        p.maker.store(worker_id(1), Ordering::Release);
        let _ = p.made.set(None);
        assert!(!boost_maker_in(&p, &locks, &marks, |_| panic!("made already")));
        // Past the slots: never raised.
        let past = pending("pixel", "past the slots");
        past.maker.store(worker_id(9), Ordering::Release);
        assert!(!boost_maker_in(&past, &locks, &marks, |_| panic!("no slot, no raise")));
    }

    /// A pipeline a draw asked for while it was still queued: a thread that
    /// waited for it from then (`until_made`) found no maker to raise, and
    /// might not wake again before it is made. The worker that takes it
    /// raises itself, once; the waiter then leaves it.
    #[test]
    fn a_worker_raises_itself_for_a_pipeline_asked_for_before_it_took_it() {
        let locks = [const { Mutex::new(()) }; 4];
        let boosted = [const { AtomicU8::new(BOOST_NONE) }; 4];
        let mut queue = Queue::new();
        let [asked, unasked] = [pending("pixel", "asked"), pending("vertex", "unasked")];
        // As `ready` does: the ask is marked, then the pipeline queued.
        asked.asked.store(7, Ordering::Relaxed);
        assert_eq!(queue.push(&unasked, QUEUED), Some(true));
        assert_eq!(queue.push(&asked, REQUESTED), Some(true));
        // A waiter now finds no maker.
        assert_eq!(boost_target(asked.maker.load(Ordering::Acquire), false), None);

        let first = queue.pop(2).unwrap();
        assert!(Arc::ptr_eq(&first, &asked));
        let mut raises = 0;
        assert!(
            boost_on_pop(&locks[2], &boosted[2], &first, || {
                raises += 1;
                true
            }),
            "raised at the pop"
        );
        assert_eq!(raises, 1);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_RAISED);
        // The waiter's next look finds it raised already, and leaves it.
        assert_eq!(boost_target(first.maker.load(Ordering::Acquire), false), Some(2));
        assert!(!boost_maker_in(&first, &locks, &boosted, |_| panic!("raised already")));
        // Set back after it, as after a waiter's raise.
        assert_eq!(after_made(&locks[2], &boosted[2], Some(false)), None);
        assert_eq!(boosted[2].load(Ordering::SeqCst), BOOST_NONE);

        // One nothing asked for keeps the worker where it is.
        let second = queue.pop(1).unwrap();
        assert!(Arc::ptr_eq(&second, &unasked));
        assert!(!boost_on_pop(&locks[1], &boosted[1], &second, || panic!("not asked for")));
        assert_eq!(boosted[1].load(Ordering::SeqCst), BOOST_NONE);
    }

    #[test]
    fn a_popped_pipeline_names_its_worker_until_it_is_done() {
        let mut queue = Queue::new();
        let [v, c] = [pending("vertex", "v"), pending("compute", "c")];
        for p in [&v, &c] {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
        let first = queue.pop(3).unwrap();
        assert!(Arc::ptr_eq(&first, &c));
        assert_eq!(c.maker.load(Ordering::Acquire), 4);
        assert_eq!(boost_target(c.maker.load(Ordering::Acquire), false), Some(3));
        {
            let _making = Making::new(&c.maker, worker_id(3));
        }
        assert_eq!(c.maker.load(Ordering::Acquire), 0);
        // Cleared on a panic out of `make` too.
        let second = queue.pop(0).unwrap();
        assert_eq!(second.maker.load(Ordering::Acquire), worker_id(0));
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _making = Making::new(&second.maker, worker_id(0));
            panic!("make failed");
        }));
        assert!(unwound.is_err());
        assert_eq!(v.maker.load(Ordering::Acquire), 0);
    }

    /// A worker that released its pipeline unasked ([`Pending::release_if_unasked`])
    /// can see it asked for, queued and taken by another worker before its
    /// own guard drops: the guard leaves the new worker's id, so a thread
    /// waiting for the pipeline raises the worker that makes it.
    #[test]
    fn a_departing_worker_clears_only_its_own_maker() {
        let mut queue = Queue::new();
        let p = pending("pixel", "released and taken again");
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        let taken = queue.pop(2).unwrap();
        {
            let _making = Making::new(&taken.maker, worker_id(2));
            assert!(taken.release_if_unasked());
            taken.asked.store(5, Ordering::Relaxed);
            assert_eq!(queue.push(&taken, REQUESTED), Some(true));
            let again = queue.pop(5).unwrap();
            assert!(Arc::ptr_eq(&again, &taken));
        }
        assert_eq!(taken.maker.load(Ordering::Acquire), worker_id(5), "the successor's id is kept");
        assert_eq!(boost_target(taken.maker.load(Ordering::Acquire), false), Some(5));
        // The successor's own guard clears it.
        drop(Making::new(&taken.maker, worker_id(5)));
        assert_eq!(taken.maker.load(Ordering::Acquire), 0);
    }
}
