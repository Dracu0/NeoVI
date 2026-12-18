//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), and the
//!   streaming pressure ([`Pressure`]) thins far textures first while the
//!   pool refuses or the card is past its target, which the title then
//!   streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::ffi::OsStr;
use std::sync::{LazyLock, Mutex, OnceLock};
use std::sync::atomic::{
    AtomicU8, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_ARCHITECTURE1, D3D12_FEATURE_DATA_ARCHITECTURE1, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
};

use crate::hostmem::Pool;

mod advisor;
pub(crate) mod placeline;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::RayReconstruction
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a thirty-second
    /// of it, at least [`MARGIN_LEAST`].
    /// (LarpCity PR #5691.)
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 32).max(MARGIN_LEAST))
    }

    /// Respect a lower launch budget. A zero DXGI budget gives no usable limit.
    pub(crate) fn over_budget(&self) -> bool {
        self.budget != 0 && self.used > self.budget
    }

    /// Adapted from Testgithub-cpu's VODKA #1377. Keep the nearest band
    /// whole within the margin on `>= 8 GB` cards. On `<= 6656 MiB` adapters
    /// (`small_vram`), proactively thin far/mid mip bands below `target`
    /// (`budget - 640 MiB` -> 2, `budget - 480 MiB` -> 3, keeping near band 3
    /// untouched) and step to `MOST_PRESSURE` (4) past `target`. Past the
    /// budget, allow both near-band drops as in VGLALALA's vodka-rdna 9cd83d07,
    /// even without refusals.
    fn pressure_floor_for(&self, small_vram: bool) -> u32 {
        if self.over_budget() {
            MOST_PRESSURE
        } else if self.budget == 0 {
            0
        } else if small_vram {
            if self.used > self.target() {
                MOST_PRESSURE
            } else if self.used > self.budget.saturating_sub(480 << 20) {
                3
            } else if self.used > self.budget.saturating_sub(640 << 20) {
                CARD_OVER_MOST
            } else {
                0
            }
        } else if self.used > self.target() {
            CARD_OVER_MOST
        } else {
            0
        }
    }

    fn pressure_floor(&self) -> u32 {
        self.pressure_floor_for(self.budget != 0 && self.budget <= (6 << 30))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] (or [`RESERVE_LEAST_SMALL`]
    /// when `budget < 6 GiB`) and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        let least = if self.budget != 0 && self.budget < (6 << 30) {
            RESERVE_LEAST_SMALL
        } else {
            RESERVE_LEAST
        };
        (self.budget / 16).clamp(least, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target. (A sixteenth of the
/// budget, at least 256 MB, held a 6 GB card at 4.7-4.8 GB of a budget of
/// 5226 MB that never moved, with streamed textures thinned for want of
/// room.)
/// (LarpCity PR #5691.)
const MARGIN_LEAST: u64 = 160 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_LEAST_SMALL: u64 = 128 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, the bytes of the streamed textures' heaps then, the current
/// spend-tracker look generation, and any units carried from the prior look.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    placed_look: u64,
    carried_units: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
    placed_look: 0,
    carried_units: 0,
});

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none.
fn look() -> (Option<Figures>, u64) {
    let (figures, heaps, _) = look_state();
    (figures, heaps)
}

fn look_state() -> (Option<Figures>, u64, u64) {
    let ((fresh, entered_over), seen) = {
        let mut l = LOOK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let refreshed = refresh_look(&mut l);
        (refreshed, (l.figures, l.heaps, l.placed_look))
    };
    advise(fresh, entered_over);
    seen
}

fn card_pool_trim_keep(over_budget: bool, small_vram: bool) -> usize {
    if over_budget {
        0
    } else if small_vram {
        1
    } else {
        2
    }
}

/// A line for the player when the system's budget falls
/// (`LARP_BUDGET_ADVISOR`), from figures [`refresh_look`] just took, plus an
/// immediate empty-block trim on the transition over target. Called after
/// [`LOOK`] is let go: neither log I/O nor `ID3D12Heap::Release` holds `LOOK`.
fn advise(fresh: Option<Figures>, entered_over: bool) {
    let small_vram = is_small_vram();
    if entered_over {
        crate::texheap::trim_empty();
        let keep = card_pool_trim_keep(fresh.is_some_and(|f| f.over_budget()), small_vram);
        crate::card_pool::trim(keep);
    }
    if let Some(f) = fresh {
        if small_vram && over_placement_cap(f) {
            static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);
            let now = crate::host::now_ms();
            let last = LAST_TRIM_MS.load(Relaxed);
            if now.saturating_sub(last) >= 1_000
                && LAST_TRIM_MS.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
            {
                crate::card_pool::trim(0);
            }
        }
        advisor::looked(f.system, f.used);
        reserve_video_memory_with_figures(f.system, f.target());
    }
}

/// Takes the figures again where this frame's are missing or old. Returns
/// them when they were taken now, along with whether VRAM just crossed over
/// target, for [`advise`].
fn refresh_look(l: &mut Look) -> (Option<Figures>, bool) {
    let frame = crate::frame::current();
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (None, false);
    }
    let prev_used = l.figures.map(|f| f.used);
    let prev_heaps = l.heaps;
    let prev_carried_units = l.carried_units;

    let next_figures = fresh_figures();
    let next_heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    let texheap_delta = next_heaps.saturating_sub(prev_heaps);

    let (next_look, next_carried_units) = reset_placed_word_with_carry(&PLACED_SINCE, |cur_units| {
        carry_units_for_refresh(
            prev_used,
            next_figures.map(|f| f.used),
            prev_carried_units,
            cur_units,
            texheap_delta,
        )
    });

    l.figures = next_figures;
    if let Some(f) = l.figures
        && f.budget != 0
    {
        let prev = TIGHT_BUDGET.load(Relaxed) == TIGHT_YES;
        let next = next_tight_budget(prev, f.budget);
        TIGHT_BUDGET.store(if next { TIGHT_YES } else { TIGHT_NORMAL }, Relaxed);
    }
    let over = l.figures.is_some_and(texheap_over_budget);
    let entered_over = crate::texheap::set_over_budget(over);
    l.heaps = next_heaps;
    l.placed_look = next_look;
    l.carried_units = next_carried_units;
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    (l.figures, entered_over)
}

/// Whether D3D12MA should immediately destroy empty texture-pool blocks.
/// Gated strictly on `used > target` (not `placement_cap`) so 6–8 GB GPUs do
/// not thrash-destroy and re-allocate empty pool blocks while still below target.
fn texheap_over_budget(f: Figures) -> bool {
    f.budget != 0 && f.used > f.target()
}

/// Sample after a large allocation without resetting this frame's placement accounting.
pub(crate) fn fresh_figures() -> Option<Figures> {
    let asked = ASKED.load(Relaxed);
    crate::host::host().and_then(|h| h.video_memory()).map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    })
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

fn snapshot_with_texheap() -> (Option<Figures>, u64, u64) {
    let (figures, at_look_heaps, expected_look) = look_state();
    let grown = figures.map_or(0, |_| {
        crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look_heaps))
    });
    (figures, grown, expected_look)
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The levels below the title's choice for a texture the title put in
/// `band` (0 the coarsest, 3 the finest and nearest): the player's texture
/// detail, or the streaming pressure's where that asks for more
/// ([`Pressure`]). Called at every band the title chooses; the pressure is
/// stepped by the frame ([`pressure_tick`]), not here: the title chooses
/// bands only when it looks at a texture again, which may be seldom.
/// (LarpCity PR #5691.)
pub fn band_drop(band: u32) -> u32 {
    BAND_CALLS.fetch_add(1, Relaxed);
    texture_drop().max(adaptive_drop(PRESSURE_LEVEL.load(Relaxed) as u32, band))
}

/// Bands chosen since the start, for the pressure's periodic line.
static BAND_CALLS: AtomicU64 = AtomicU64::new(0);

/// The levels the streaming pressure `level` takes off a texture in `band`:
/// the farthest bands first, the nearest last, so what is in front of the
/// camera keeps its detail longest.
///
/// | level | bands 0-1 (far) | band 2 | band 3 (near) |
/// |-------|-----------------|--------|---------------|
/// | 0     | 0               | 0      | 0             |
/// | 1     | 1               | 0      | 0             |
/// | 2     | 1               | 1      | 0             |
/// | 3     | 2               | 1      | 0             |
/// | 4     | 2               | 2      | 1             |
/// (LarpCity PR #5691; tuned so near-band foreground textures never drop two
/// mip levels while far/mid bands still shed up to 15/16 of their VRAM.)
pub(crate) fn adaptive_drop(level: u32, band: u32) -> u32 {
    let far = band <= 1;
    match level {
        0 => 0,
        1 => u32::from(far),
        2 => u32::from(band <= 2),
        3 => {
            if far {
                2
            } else {
                u32::from(band == 2)
            }
        }
        _ => {
            if band <= 2 {
                MOST_TEXTURE_DROP
            } else {
                1
            }
        }
    }
}

/// The streaming pressure: how far the streamed textures are thinned below
/// the title's choice, by distance ([`adaptive_drop`]), so the title's
/// streamed pool and the card hold what is near and needed now.
///
/// The title's streaming is sized for a console's memory. On a small card
/// its pool fills, and the title then retries the loads refused at the
/// pool's budget without end: tens of millions of refusals a minute, each
/// under its pager's lock, the CPU spent on them and the refused models
/// (roads, faces) and their lighting left out (#3080). Thinning far textures
/// gives that room back to what is near, which the title then streams by its
/// own jobs; its own priorities and prefetch by motion stay its own.
///
/// Stepped once a frame: up one level after [`RAISE_FRAMES`] frames in a row
/// with refusals the elastic budget cannot absorb or below the card's
/// [pressure floor](Figures::pressure_floor). Down one after a calm of
/// [`LOWER_FRAMES`] frames (no refusals, pressure above the card's floor), the
/// calm asked for doubling each time a lowering is undone soon after
/// ([`BOUNCE_FRAMES`]), up to [`MOST_BOUNCES`] doublings. A card with room
/// stays at level 0: nothing changes there.
/// (LarpCity PR #5691; UP-043 removes the `pool_milli >= 900` hold so adaptive
/// thinning recovers once refusals stop and card usage is under target.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pressure {
    pub(crate) level: u32,
    /// Frames in a row under pressure, and calm.
    hot: u32,
    calm: u32,
    /// Lowerings undone soon after, which lengthen the calm asked for.
    bounces: u32,
    /// Frames since the last lowering (saturating).
    since_lower: u32,
}

/// One frame's figures for [`Pressure::step`].
/// (LarpCity PR #5691.)
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    /// Refusals remaining after accounting for an increase in the pool budget.
    pub(crate) refused: u64,
    /// The pool's use in thousandths of its budget.
    #[allow(dead_code)] // Retained after UP-043 removed the pool_milli >= 900 hold.
    pub(crate) pool_milli: u64,
    /// The level the card alone asks for, or zero without a usable budget.
    pub(crate) card_floor: u32,
}

pub(crate) const MOST_PRESSURE: u32 = 4;
/// The most the card past its target but within budget asks for (far and middle
/// bands thinned, the nearest whole).
const CARD_OVER_MOST: u32 = 2;
// Balanced hysteresis so brief streaming spikes do not immediately blur textures,
// recovery is 3x faster once calm, and backoff is capped at 600 frames (~10s at
// 60 fps / ~20s at 30 fps) instead of 3,600 frames per level.
const RAISE_FRAMES: u32 = 24;
const LOWER_FRAMES: u32 = 150;
const BOUNCE_FRAMES: u32 = 180;
const MOST_BOUNCES: u32 = 2;

impl Default for Pressure {
    fn default() -> Self {
        Self::NEW
    }
}

impl Pressure {
    /// At level 0, with no lowering behind it.
    const NEW: Pressure = Pressure { level: 0, hot: 0, calm: 0, bounces: 0, since_lower: u32::MAX };

    /// Steps by one frame's figures; the new level if it changed.
    pub(crate) fn step(&mut self, s: Sample) -> Option<u32> {
        self.since_lower = self.since_lower.saturating_add(1);
        // Use the same floor for raising and recovery. A return to the
        // margin allows levels 4 and 3 to unwind while still holding 2.
        let floor = if s.refused > 0 { MOST_PRESSURE } else { s.card_floor };
        if self.level < floor {
            self.calm = 0;
            self.hot += 1;
            if self.hot >= RAISE_FRAMES {
                self.hot = 0;
                if self.since_lower <= BOUNCE_FRAMES {
                    self.bounces = (self.bounces + 1).min(MOST_BOUNCES);
                }
                self.level += 1;
                return Some(self.level);
            }
            return None;
        }
        self.hot = 0;
        if self.level == floor {
            self.calm = 0;
            return None;
        }
        self.calm += 1;
        if self.level > 0 && self.calm >= LOWER_FRAMES << self.bounces {
            self.calm = 0;
            self.level -= 1;
            self.since_lower = 0;
            if self.level == 0 {
                self.bounces = self.bounces.saturating_sub(1);
            }
            return Some(self.level);
        }
        None
    }
}

/// [`Pressure::level`], read at every band.
static PRESSURE_LEVEL: AtomicU64 = AtomicU64::new(0);
/// The frame the pressure was last stepped in.
static PRESSURE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// The pressure, cumulative refusal counts and observations since the last summary.
static PRESSURE: Mutex<(Pressure, Refusals, BudgetWindow)> =
    Mutex::new((Pressure::NEW, Refusals { budget: 0, space: 0 }, BudgetWindow::EMPTY));

/// A brief spike or budget cut can be gone by the next summary (#1236, #1239).
/// Adapted from hodenbaer's VODKA #1201 (1d8e69f1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BudgetWindow {
    samples: u64,
    over_target: u64,
    at_budget: u64,
    min_headroom_mb: Option<i64>,
    refused: u64,
}

impl BudgetWindow {
    const EMPTY: Self = Self { samples: 0, over_target: 0, at_budget: 0, min_headroom_mb: None, refused: 0 };

    fn observe(&mut self, frame: u64, card: Option<Figures>, refused: u64) -> Option<(Figures, Self)> {
        // Count all pool refusals, including ones the elastic budget can absorb.
        // Keep the interval if DXGI has no usable budget on the summary frame.
        self.refused = self.refused.saturating_add(refused);
        let f = card.filter(|f| f.budget != 0)?;
        self.samples += 1;
        self.over_target += u64::from(f.used > f.target());
        self.at_budget += u64::from(f.used >= f.budget);
        // Pair usage with this sample's effective budget. Subtract before
        // rounding down to MiB so even a one-byte overrun stays negative.
        let room = ((i128::from(f.budget) - i128::from(f.used)) >> 20) as i64;
        self.min_headroom_mb = Some(self.min_headroom_mb.map_or(room, |min| min.min(room)));
        frame.is_multiple_of(SUMMARY_FRAMES).then(|| (f, std::mem::replace(self, Self::EMPTY)))
    }
}

#[derive(Default)]
struct Refusals {
    budget: u64,
    space: u64,
}

impl Refusals {
    // The same budget delta drives the elastic step and its pressure decision.
    fn sample(&mut self, budget: u64, space: u64) -> Self {
        let delta = Self { budget: budget.saturating_sub(self.budget), space: space.saturating_sub(self.space) };
        *self = Self { budget, space };
        delta
    }
}

/// A budget refusal while the pool is growing can be retried with more room.
/// An allocation that did not fit the arena still needs relief. Use the actual
/// increase, including the last step to the ceiling (adapted from Ki4o112's
/// VODKA #1174 and #1199 for #962).
fn shortage(refused: u64, space: u64, budget: u64, next_budget: Option<u64>) -> u64 {
    if next_budget.is_some_and(|next| next > budget) { space } else { refused }
}

/// Steps the pressure once for the title's frame `frame`; called as the
/// frame begins (`crate::frame`). A second call for the same frame does
/// nothing.
/// (LarpCity PR #5691: compaction cadence hook.)
pub(crate) fn pressure_tick(frame: u64) {
    let last = PRESSURE_FRAME.load(Relaxed);
    if last == frame || PRESSURE_FRAME.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let card = figures();
    // Only this function accesses PRESSURE, always by try_lock. Serialize
    // the sample and elastic step so two ticks cannot consume the same event.
    let Ok(mut g) = PRESSURE.try_lock() else { return };
    let Some((budget_total, space_total, used, budget)) = crate::pager::pressure_sample() else { return };
    let (p, seen, window) = &mut *g;
    let delta = seen.sample(budget_total, space_total);
    let refused = delta.budget.saturating_add(delta.space);
    let next_budget = card.and_then(|f| crate::pager::elastic_tick(f.used, texture_heap_room(), f.target(), delta.budget));
    let card_floor = card.as_ref().map_or(0, Figures::pressure_floor);
    let pool_milli = if budget == 0 { 0 } else { (u128::from(used) * 1000 / u128::from(budget)) as u64 };
    let shortage = shortage(refused, delta.space, budget, next_budget);
    if let Some(level) = p.step(Sample { refused: shortage, pool_milli, card_floor }) {
        PRESSURE_LEVEL.store(u64::from(level), Relaxed);
        tracing::info!(
            level,
            pool_mb = used >> 20,
            budget_mb = budget >> 20,
            refused,
            shortage,
            card_over = card_floor != 0,
            card_over_budget = card_floor == MOST_PRESSURE,
            "streaming pressure: far streamed textures thinned to level {level} of {MOST_PRESSURE} (0: as the title \
             chooses); the nearest keep their detail longest"
        );
    }
    if let Some((f, interval)) = window.observe(frame, card, refused) {
        let level = p.level;
        drop(g);
        summary(level, used, budget, refused, f, interval);
    }
}

/// Free space in the texture heaps the pool's next textures are placed in,
/// less the empty blocks D3D12MA's six size pools can retain (matching
/// `d3d12ma/shim.cpp` `block_for_pool`): room under the card's target for the
/// elastic budget (`crate::pager`).
/// (LarpCity PR #5691.)
fn retained_empty_blocks(block: u64) -> u64 {
    let tiny_block = if block >= (16 << 20) { block / 4 } else { block };
    let rt_small_block = if block >= (32 << 20) {
        block / 4
    } else if block >= (16 << 20) {
        block / 2
    } else {
        block
    };
    let med_block = if block >= (16 << 20) { block / 2 } else { block };
    let xlarge_cap = if block > (32 << 20) { 32 << 20 } else { 64 << 20 };
    let xlarge_block = block.min(xlarge_cap);
    med_block
        .saturating_add(rt_small_block)
        .saturating_add(tiny_block)
        .saturating_add(med_block)
        .saturating_add(xlarge_block)
        .saturating_add(block)
}

fn texture_heap_room_for(heaps: u64, taken: u64, block: u64) -> u64 {
    heaps.saturating_sub(taken).saturating_sub(retained_empty_blocks(block))
}

#[cfg(windows)]
unsafe extern "C" {
    fn larp_d3d12ma_sample_empty_bytes();
    fn larp_d3d12ma_last_empty_bytes(valid: *mut u8) -> u64;
}

fn texture_heap_room() -> u64 {
    #[cfg(windows)]
    // SAFETY: requests extra statistics on this thread's next allocator snapshot.
    unsafe { larp_d3d12ma_sample_empty_bytes() };
    crate::texheap::bytes().map_or(0, |[heaps, taken]| {
        #[cfg(windows)]
        {
            let mut valid = 0u8;
            // SAFETY: called immediately after `crate::texheap::bytes()` on the
            // same thread, which populates the thread-local exact empty-block count.
            let empty = unsafe { larp_d3d12ma_last_empty_bytes(&mut valid) };
            if valid != 0 {
                return heaps.saturating_sub(taken).saturating_sub(empty);
            }
        }
        texture_heap_room_for(heaps, taken, crate::texheap::block())
    })
}

/// Frames between two [`summary`] lines (about half a minute at 30).
const SUMMARY_FRAMES: u64 = 900;

/// Process and host RAM figures (in MiB) sampled only for [`summary`]
/// (`vodka 30e05efba7`).
#[cfg(windows)]
fn process_and_host_ram_mb() -> (u64, u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process handle and sized counters struct.
    let (ram_mb, committed_mb) = if unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb)
    } != 0
    {
        ((counters.WorkingSetSize as u64) >> 20, (counters.PagefileUsage as u64) >> 20)
    } else {
        (0, 0)
    };
    // SAFETY: plain data filled in by `GlobalMemoryStatusEx`.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: sized `MEMORYSTATUSEX` output pointer.
    let (pc_ram_free_mb, pc_commit_free_mb) = if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        (status.ullAvailPhys >> 20, status.ullAvailPageFile >> 20)
    } else {
        (0, 0)
    };
    (ram_mb, committed_mb, pc_ram_free_mb, pc_commit_free_mb)
}

#[cfg(not(windows))]
fn process_and_host_ram_mb() -> (u64, u64, u64, u64) {
    (0, 0, 0, 0)
}

/// The card's memory in one line, in every build: the use against the
/// budget and target, the streamed textures' heaps and what they hold, the
/// compaction (`crate::mips` `compact`), the pool and the pressure. The
/// figures a run on a small card is judged by.
/// (LarpCity PR #5691.)
fn summary(level: u32, pool: u64, pool_budget: u64, refused: u64, f: Figures, interval: BudgetWindow) {
    let mb = |b: u64| b >> 20;
    let (ram_mb, committed_mb, pc_ram_free_mb, pc_commit_free_mb) = process_and_host_ram_mb();
    let (heaps, taken) = crate::texheap::block_usage()
        .map_or((0, 0), |[_, pooled, all, taken]| (pooled, taken.saturating_sub(all.saturating_sub(pooled))));
    let [moved, moved_bytes, dropped, no_room] = crate::mips::compacted();
    let a = crate::hostmem::now();
    let pools = a
        .largest(crate::hostmem::Place::Card)
        .iter()
        .map(|(pool, bytes)| format!("{pool:?} {}", mb(*bytes)))
        .collect::<Vec<_>>()
        .join(", ");
    let free = mb(a.free[crate::hostmem::Place::Card as usize]);
    tracing::info!(
        pools = %pools,
        free_in_layer_heaps_mb = free,
        card_mb = mb(f.used),
        budget_mb = mb(f.budget),
        target_mb = mb(f.target()),
        ram_mb,
        committed_mb,
        pc_ram_free_mb,
        pc_commit_free_mb,
        budget_samples = interval.samples,
        over_target_samples = interval.over_target,
        at_budget_samples = interval.at_budget,
        min_headroom_mb = interval.min_headroom_mb,
        window_refused = interval.refused,
        heaps_mb = mb(heaps),
        taken_mb = mb(taken),
        kept_mb = mb(crate::mips::kept_bytes()),
        moved,
        moved_mb = mb(moved_bytes),
        dropped,
        no_room,
        pool_mb = mb(pool),
        pool_budget_mb = mb(pool_budget),
        refused,
        level,
        // (Each host pipeline's code lies in the card's memory in no pool:
        // what the driver holds grows with them.)
        pipelines = { let [made, loaded, ..] = crate::pipeline::host_counts(); made + loaded },
        "card memory summary"
    );
    #[cfg(feature = "diagnostics")]
    placeline::pressure_log::summary();
}

/// The streaming pressure's level now, for the menu and the panel.
/// (LarpCity PR #5691.)
/// Whether the card is under streaming pressure now (Whiskey's under_pressure, taken from NeoVI's level).
pub(crate) fn under_pressure() -> bool {
    pressure_level() > 0
}

pub fn pressure_level() -> u32 {
    PRESSURE_LEVEL.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        "not in effect: the title's band choice is not the layer's on this build".to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by and what `reserve_place`/`reserve_grow` reserved
/// since the frame's look, stays at or under the target. With no figures, they
/// may.
#[allow(dead_code)]
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), grown, expected_look) = snapshot_with_texheap() else { return true };
    let placed = placed_bytes_for_look(&PLACED_SINCE, expected_look);
    let grow_reserved = GROW_RESERVED.load(Acquire).saturating_mul(PLACED_UNIT);
    f.used
        .saturating_add(grown)
        .saturating_add(placed)
        .saturating_add(grow_reserved)
        .saturating_add(bytes)
        <= f.target()
}

/// Reserves `bytes` for a texture-pool heap growth against the card's target,
/// tracked in [`GROW_RESERVED`] separately from [`PLACED_SINCE`] so an
/// in-flight grow whose heap already landed in `texheap_delta` cannot be
/// double-counted by `carry_units_for_refresh`. Release the returned token with
/// [`release_place`] after `AllocateMemory` finishes.
pub(crate) fn reserve_grow(bytes: u64) -> Option<PlaceReservation> {
    reserve_grow_with(&PLACED_SINCE, &GROW_RESERVED, snapshot_with_texheap, |f| f.target(), bytes)
}

/// Reserves `bytes` against the card-memory placement budget (accounting for
/// both [`PLACED_SINCE`] reservations and `texheap` growth since the look) and
/// returns a token to release with [`release_place`] if placing on card memory
/// fails.
///
/// With no figures, returns a zero-unit reservation so placement may proceed.
pub(crate) fn reserve_place(bytes: u64) -> Option<PlaceReservation> {
    let upscaler = upscaler_on();
    let small_vram = is_small_vram();
    reserve_against_cap_with(
        &PLACED_SINCE,
        snapshot_with_texheap,
        |f| placement_cap_for(f.budget, upscaler, small_vram),
        bytes,
    )
}

/// Releases an unused placement or grow reservation back to its tracker.
pub(crate) fn release_place(res: PlaceReservation) {
    if res.grow {
        release_grow_word(&GROW_RESERVED, res);
    } else {
        release_place_word(&PLACED_SINCE, res);
    }
}

fn placed_bytes_for_look(placed: &impl PlacedWord, expected_look: u64) -> u64 {
    let expected_look = expected_look & PLACED_LOOK_MASK;
    let word = placed.load_acquire();
    let live_look = (word >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
    if live_look == expected_look {
        (word & PLACED_UNITS_MASK).saturating_mul(PLACED_UNIT)
    } else {
        0
    }
}

enum ReserveAttempt {
    Reserved(PlaceReservation),
    OverBudget,
    StaleLook,
}

fn try_reserve_for_look(
    placed: &impl PlacedWord,
    expected_look: u64,
    figures: Option<Figures>,
    grown: u64,
    cap: u64,
    bytes: u64,
) -> ReserveAttempt {
    let expected_look = expected_look & PLACED_LOOK_MASK;
    let Some(f) = figures else {
        let live_look = (placed.load_acquire() >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
        return if live_look == expected_look {
            ReserveAttempt::Reserved(PlaceReservation { look: expected_look, units: 0, grow: false })
        } else {
            ReserveAttempt::StaleLook
        };
    };
    let units = bytes.div_ceil(PLACED_UNIT);
    if units > PLACED_UNITS_MASK {
        return ReserveAttempt::OverBudget;
    }
    let _reservation = RESERVATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let grow_reserved = GROW_RESERVED.load(Acquire).saturating_mul(PLACED_UNIT);
    let base_used = f.used.saturating_add(grown).saturating_add(grow_reserved);
    let mut saw_stale = false;
    let updated = placed.update(|cur| {
        let look = (cur >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
        if look != expected_look {
            saw_stale = true;
            return None;
        }
        saw_stale = false;
        let cur_units = cur & PLACED_UNITS_MASK;
        let Some(new_units) = cur_units.checked_add(units).filter(|&u| u <= PLACED_UNITS_MASK) else {
            return None;
        };
        let total = base_used.saturating_add(new_units.saturating_mul(PLACED_UNIT));
        (total <= cap).then_some((look << PLACED_UNITS_BITS) | new_units)
    });
    match updated {
        Ok(_) => ReserveAttempt::Reserved(PlaceReservation { look: expected_look, units, grow: false }),
        Err(_) if saw_stale => ReserveAttempt::StaleLook,
        Err(_) => ReserveAttempt::OverBudget,
    }
}

fn reserve_grow_with<W: PlacedWord>(
    placed: &W,
    grow_word: &AtomicU64,
    mut snapshot: impl FnMut() -> (Option<Figures>, u64, u64),
    cap_for: impl Fn(Figures) -> u64,
    bytes: u64,
) -> Option<PlaceReservation> {
    let units = bytes.div_ceil(PLACED_UNIT);
    if units > PLACED_UNITS_MASK {
        return None;
    }
    for _ in 0..8 {
        let (figures, grown, expected_look) = snapshot();
        let Some(f) = figures else {
            return Some(PlaceReservation { look: expected_look & PLACED_LOOK_MASK, units: 0, grow: true });
        };
        let cap = cap_for(f);
        let _reservation = RESERVATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let placed_bytes = placed_bytes_for_look(placed, expected_look);
        let base_used = f.used.saturating_add(grown).saturating_add(placed_bytes);
        let updated = grow_word.fetch_update(AcqRel, Acquire, |cur| {
            let new_units = cur.checked_add(units).filter(|&u| u <= PLACED_UNITS_MASK)?;
            let total = base_used.saturating_add(new_units.saturating_mul(PLACED_UNIT));
            (total <= cap).then_some(new_units)
        });
        if updated.is_err() {
            return None;
        }
        let live_look = (placed.load_acquire() >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
        if live_look == (expected_look & PLACED_LOOK_MASK) {
            return Some(PlaceReservation { look: expected_look & PLACED_LOOK_MASK, units, grow: true });
        }
        let _ = grow_word.fetch_update(std::sync::atomic::Ordering::Release, Relaxed, |cur| Some(cur.saturating_sub(units)));
    }
    None
}

fn release_grow_word(grow_word: &AtomicU64, res: PlaceReservation) {
    if res.units == 0 {
        return;
    }
    let _ = grow_word.fetch_update(std::sync::atomic::Ordering::Release, Relaxed, |cur| Some(cur.saturating_sub(res.units)));
}

fn reserve_against_cap_with<W: PlacedWord>(
    placed: &W,
    mut snapshot: impl FnMut() -> (Option<Figures>, u64, u64),
    cap_for: impl Fn(Figures) -> u64,
    bytes: u64,
) -> Option<PlaceReservation> {
    for _ in 0..8 {
        let (figures, grown, expected_look) = snapshot();
        let cap = figures.map_or(0, &cap_for);
        match try_reserve_for_look(placed, expected_look, figures, grown, cap, bytes) {
            ReserveAttempt::Reserved(res) => return Some(res),
            ReserveAttempt::OverBudget => return None,
            ReserveAttempt::StaleLook => {}
        }
    }
    None
}

#[cfg(test)]
fn reserve_place_with<W: PlacedWord>(
    placed: &W,
    mut snapshot: impl FnMut() -> (Option<Figures>, u64),
    upscaler: bool,
    bytes: u64,
) -> Option<PlaceReservation> {
    reserve_against_cap_with(
        placed,
        || {
            let (figures, expected_look) = snapshot();
            (figures, 0, expected_look)
        },
        |f| placement_cap(f.budget, upscaler),
        bytes,
    )
}

fn release_place_word(placed: &impl PlacedWord, res: PlaceReservation) {
    if res.units == 0 {
        return;
    }
    let _ = placed.update(|cur| {
        let look = (cur >> PLACED_UNITS_BITS) & PLACED_LOOK_MASK;
        if look != res.look {
            return None;
        }
        let cur_units = cur & PLACED_UNITS_MASK;
        let new_units = cur_units.saturating_sub(res.units);
        Some((look << PLACED_UNITS_BITS) | new_units)
    });
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget ([`placement_cap`]). Copies are made as
/// the world loads, before its textures and targets are on the card: the
/// fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    reserve_place(bytes).is_some()
}

#[cfg(test)]
fn placement_room_since(f: Figures, placed: u64, upscaler: bool) -> u64 {
    placement_cap(f.budget, upscaler).saturating_sub(f.used.saturating_add(placed))
}

/// What the copies leave on a card under [`SHARE_UNDER`] for Ray
/// Reconstruction or frame generation, past the fifth: their own targets
/// and input copies, and what NGX and Streamline make for themselves, which
/// no pool names. An estimate, not a measurement: at a 1440p render the
/// guides are about 100 MB and frame generation's input copies 30 to 45 MB
/// a frame held, and the runtimes' own share is not reported.
const UPSCALER_ROOM: u64 = 512 << 20;

/// Adapter dedicated-VRAM threshold (`6656 MiB` / ~6.5 GiB) below which
/// 6 GB-class VRAM optimizations activate while leaving `>= 8 GB` cards untouched.
pub(crate) const SMALL_VRAM_THRESHOLD: u64 = 6656 << 20;

/// Whether the active adapter has `<= 6656 MiB` of dedicated VRAM
/// (`0` / unknown returns `false`).
pub(crate) fn is_small_vram() -> bool {
    crate::host::host()
        .map(|h| h.adapter_memory())
        .is_some_and(|dedicated| dedicated != 0 && dedicated <= SMALL_VRAM_THRESHOLD)
}

/// The use the copies placed on the card may bring the card's to: four
/// fifths of the budget (65% on `<= 6656 MiB` adapters), less
/// [`UPSCALER_ROOM`] on a card under [`SHARE_UNDER`] with Ray Reconstruction
/// or frame generation on. A copy past it is placed in the PC's memory,
/// which costs reads over the bus; past the budget the system pages and the
/// device is removed.
fn placement_cap_for(budget: u64, upscaler: bool, small_vram: bool) -> u64 {
    let cap = if small_vram { budget / 100 * 65 } else { budget / 10 * 8 };
    if upscaler && budget < SHARE_UNDER { cap.saturating_sub(UPSCALER_ROOM) } else { cap }
}

#[cfg(test)]
fn placement_cap(budget: u64, upscaler: bool) -> u64 {
    placement_cap_for(budget, upscaler, false)
}

/// Whether Ray Reconstruction or frame generation (DLSS FG, FSR FG, or XeSS FG)
/// is active and takes card memory of its own ([`placement_cap`]).
fn upscaler_on() -> bool {
    upscaler_active(
        crate::rr::ready(),
        crate::dlssfg::generated_each() > 0 || crate::dlssfg::running().is_some(),
        crate::xefg::presents(),
    )
}

#[inline]
const fn upscaler_active(rr_ready: bool, dlss_or_fsr_fg: bool, xefg_presents: bool) -> bool {
    rr_ready || dlss_or_fsr_fg || xefg_presents
}

/// Current copy placement cap (`placement_cap_for`) for `f` given active upscaler/FG state.
pub(crate) fn placement_cap_now(f: Figures) -> u64 {
    placement_cap_for(f.budget, upscaler_on(), is_small_vram())
}

/// Whether card usage is past [`placement_cap_now`] (where shadow windows and
/// staging buffers begin spilling into shared system RAM).
pub(crate) fn over_placement_cap(f: Figures) -> bool {
    f.budget != 0 && f.used > placement_cap_now(f)
}

/// Start checking for stranded texture memory once sampled use passes the
/// copy placement cap, or sooner if the card is within 256 MiB of its target.
/// A copy can still spill earlier because [`may_place`] also counts the
/// request and placements since the sample. Adapted from Arkenoz's VODKA #1008.
pub(crate) fn compaction_threshold(f: Figures) -> u64 {
    compaction_threshold_for_vram(f, upscaler_on(), is_small_vram())
}

#[cfg(test)]
pub(crate) fn compaction_threshold_for(f: Figures, upscaler: bool) -> u64 {
    compaction_threshold_for_vram(f, upscaler, false)
}

fn compaction_threshold_for_vram(f: Figures, upscaler: bool, small_vram: bool) -> u64 {
    f.target().saturating_sub(256 << 20).min(placement_cap_for(f.budget, upscaler, small_vram))
}

fn placement_room() -> u64 {
    let (figures, grown, expected_look) = snapshot_with_texheap();
    let Some(f) = figures else {
        return 0;
    };
    let placed = placed_bytes_for_look(&PLACED_SINCE, expected_look);
    placement_cap_now(f).saturating_sub(f.used.saturating_add(grown.saturating_add(placed)))
}

/// Cached DXGI / D3D12 architecture facts for the active GPU adapter.
struct AdapterInfo {
    adapter: Option<IDXGIAdapter3>,
    discrete_nvidia: bool,
    discrete_any: bool,
    uma: bool,
}

// SAFETY: DXGI adapters are free-threaded.
unsafe impl Send for AdapterInfo {}
// SAFETY: DXGI adapters are free-threaded.
unsafe impl Sync for AdapterInfo {}

#[inline]
const fn is_discrete_desc(dedicated_vram: u64, uma: bool) -> bool {
    dedicated_vram > 0 && !uma
}

#[inline]
const fn is_discrete_nvidia_desc(vendor_id: u32, dedicated_vram: u64, uma: bool) -> bool {
    vendor_id == 0x10de && is_discrete_desc(dedicated_vram, uma)
}

fn query_adapter_info(device: &ID3D12Device) -> AdapterInfo {
    let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
    // SAFETY: plain feature query on a live `ID3D12Device`.
    let uma = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE1,
            (&raw mut arch).cast(),
            size_of_val(&arch) as u32,
        )
    }
    .is_ok()
        && arch.UMA.as_bool();

    // SAFETY: `GetAdapterLuid`, `CreateDXGIFactory2`, `EnumAdapterByLuid`, and `GetDesc1`
    // are plain queries on live COM objects.
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok()
    };
    let desc = adapter
        .as_ref()
        // SAFETY: plain descriptor query on a live `IDXGIAdapter3`.
        .and_then(|a| unsafe { a.GetDesc1() }.ok());
    let discrete_nvidia = desc
        .as_ref()
        .is_some_and(|d| is_discrete_nvidia_desc(d.VendorId, d.DedicatedVideoMemory as u64, uma));
    let discrete_any = desc
        .as_ref()
        .is_some_and(|d| is_discrete_desc(d.DedicatedVideoMemory as u64, uma));

    AdapterInfo { adapter, discrete_nvidia, discrete_any, uma }
}

fn adapter_info(device: &ID3D12Device) -> &'static AdapterInfo {
    static ADAPTER: OnceLock<AdapterInfo> = OnceLock::new();
    ADAPTER.get_or_init(|| query_adapter_info(device))
}

/// Whether the active host adapter uses unified memory (`D3D12_FEATURE_ARCHITECTURE1.UMA`),
/// reusing the cached [`adapter_info`] query.
pub(crate) fn is_uma() -> bool {
    crate::host::host().is_some_and(|h| adapter_info(&h.device).uma)
}

/// `LARP_ALIAS_SHARE` policy: defaults to `Need` (with hardened `#6271`
/// discard-zeroing in `barriers.rs`, `#6272` / `#6849` auto-shares on discrete NVIDIA
/// `< 16 GiB` when unshared pool exceeds 20% of budget — saving ~2.5 GB VRAM
/// at 4K on RTX 3080 12 GB). `need_all` opts native Windows AMD and Intel
/// 10–15.9 GiB discrete GPUs into placed `may_share_by_need()`; `0`/`off`
/// disables; `all`/`1`/`on` forces on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AliasShareMode {
    Off,
    Need,
    NeedAll,
    All,
}

fn parse_alias_share(value: Option<&OsStr>) -> AliasShareMode {
    let Some(raw) = value.filter(|v| !v.to_string_lossy().trim().is_empty()) else {
        return AliasShareMode::Need;
    };
    match larp_core::switch::word_in(
        "LARP_ALIAS_SHARE",
        Some(raw),
        &["need", "need_all", "all", "1", "true", "on", "yes", "0", "false", "off", "no"],
    ) {
        Some("0" | "false" | "off" | "no") => AliasShareMode::Off,
        Some("need_all") => AliasShareMode::NeedAll,
        Some("all" | "1" | "true" | "on" | "yes") => AliasShareMode::All,
        _ => AliasShareMode::Need,
    }
}

fn share_mode() -> (AliasShareMode, bool) {
    static ASKED: LazyLock<(AliasShareMode, bool)> = LazyLock::new(|| {
        let raw = std::env::var_os("LARP_ALIAS_SHARE");
        let explicit = raw.as_deref().is_some_and(|v| !v.to_string_lossy().trim().is_empty());
        (parse_alias_share(raw.as_deref()), explicit)
    });
    *ASKED
}

/// What decided [`share_pool`], for the log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShareSource {
    /// Unset/default opt-in off.
    OptInOff,
    /// `LARP_ALIAS_SHARE`.
    Override,
    /// The host is UMA.
    Uma,
    /// The card's budget against the threshold, both in bytes.
    Budget { budget: u64, threshold: u64 },
}

impl ShareSource {
    fn why(self) -> &'static str {
        match self {
            ShareSource::OptInOff | ShareSource::Override => "LARP_ALIAS_SHARE",
            ShareSource::Uma => "the card's memory is the system's",
            ShareSource::Budget { threshold: SHARE_UNDER_WINE, .. } => "the card's budget is under 16 GB",
            ShareSource::Budget { .. } => "the card's budget is under 10 GB",
        }
    }
}

/// [`share_pool`]'s answer and what decided it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShareDecision {
    share: bool,
    source: ShareSource,
}

fn share_decision(
    mode: AliasShareMode,
    explicit: bool,
    uma: bool,
    budget: Option<u64>,
    wine: bool,
) -> Option<ShareDecision> {
    match mode {
        AliasShareMode::Off => Some(ShareDecision {
            share: false,
            source: if explicit { ShareSource::Override } else { ShareSource::OptInOff },
        }),
        AliasShareMode::All => Some(ShareDecision { share: true, source: ShareSource::Override }),
        AliasShareMode::Need | AliasShareMode::NeedAll => {
            if uma {
                return Some(ShareDecision { share: true, source: ShareSource::Uma });
            }
            let budget = budget?;
            let threshold = share_under(wine);
            Some(ShareDecision {
                share: budget < threshold,
                source: ShareSource::Budget { budget, threshold },
            })
        }
    }
}

/// Set by the first placement of the pool that shares by its need ([`share_pool_of`]).
static BY_NEED: OnceLock<&'static str> = OnceLock::new();

fn shares_by_need(by_need: bool, budget: u64, own: u64) -> Option<&'static str> {
    (by_need && budget < SHARE_BY_NEED_UNDER && u128::from(own) * 100 > u128::from(budget) * u128::from(SHARE_OVER))
        .then_some("memory of their own each would take too much of the card's budget")
}

/// Why the pool shares by the card policy (`LARP_ALIAS_SHARE`), if it does.
fn by_card() -> Option<&'static str> {
    static DECIDED: OnceLock<Option<&'static str>> = OnceLock::new();
    if let Some(&why) = DECIDED.get() {
        return why;
    }
    let (mode, explicit) = share_mode();
    let need_mode = matches!(mode, AliasShareMode::Need | AliasShareMode::NeedAll);
    let host = if need_mode {
        // Under `need`/`need_all`, wait until `Host` exists before checking
        // UMA/budget so pre-host callers do not permanently cache `None` or
        // re-enter `HOST`.
        Some(crate::host::host()?)
    } else {
        None
    };
    let uma = need_mode && host.is_some_and(|h| adapter_info(&h.device).uma);
    let budget = if need_mode && !uma {
        figures().map(|f| f.budget)
    } else {
        None
    };
    let decision = share_decision(mode, explicit, uma, budget, crate::host::on_wine())?;
    let mode_label = if mode == AliasShareMode::NeedAll { "need_all" } else { "need" };
    *DECIDED.get_or_init(|| {
        match decision.source {
            ShareSource::OptInOff => tracing::info!(
                "alias pool: host memory sharing off by default (opt-in via LARP_ALIAS_SHARE=need, need_all or 1)"
            ),
            ShareSource::Override => tracing::info!(
                "alias pool: host memory sharing {} (LARP_ALIAS_SHARE set)",
                if decision.share { "on" } else { "off" }
            ),
            ShareSource::Uma => tracing::info!(
                "alias pool: host memory sharing on (UMA host, LARP_ALIAS_SHARE={mode_label}); LARP_ALIAS_SHARE=0 turns it off"
            ),
            ShareSource::Budget { budget, threshold } => tracing::info!(
                "alias pool: host memory sharing {} (LARP_ALIAS_SHARE={mode_label}, card budget {} MB, threshold {} MB, wine {}){}",
                if decision.share { "on" } else { "off" },
                budget >> 20,
                threshold >> 20,
                crate::host::on_wine(),
                if !decision.share && shares_by_need(may_share_by_need(), budget, u64::MAX).is_some() {
                    format!("; a pool whose members would take over {SHARE_OVER}% of that budget still shares")
                } else {
                    String::new()
                }
            ),
        }
        decision.share.then(|| decision.source.why())
    })
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): off by default until
/// opted in via `LARP_ALIAS_SHARE=need|all|1|on`.
pub(crate) fn share_pool() -> bool {
    share_pool_why().is_some()
}

/// As [`share_pool`], with the reason.
pub(crate) fn share_pool_why() -> Option<&'static str> {
    by_card().or_else(|| BY_NEED.get().copied())
}

#[inline]
const fn may_share_by_need_for(
    mode: AliasShareMode,
    has_figures: bool,
    on_wine: bool,
    discrete_nvidia: bool,
    discrete_any: bool,
) -> bool {
    if !has_figures || on_wine {
        return false;
    }
    match mode {
        AliasShareMode::Need => discrete_nvidia,
        AliasShareMode::NeedAll => discrete_any,
        AliasShareMode::Off | AliasShareMode::All => false,
    }
}

/// Whether [`share_pool`] may still become true by what a placement of the
/// pool needs ([`share_pool_of`]): under `LARP_ALIAS_SHARE=need` on a discrete
/// NVIDIA adapter on Windows, or under opt-in `LARP_ALIAS_SHARE=need_all` on
/// any discrete adapter (NVIDIA, AMD, Intel) on Windows once budget figures exist.
pub(crate) fn may_share_by_need() -> bool {
    let mode = share_mode().0;
    if !matches!(mode, AliasShareMode::Need | AliasShareMode::NeedAll) || crate::host::on_wine() {
        return false;
    }
    let Some(host) = crate::host::host() else { return false };
    let info = adapter_info(&host.device);
    may_share_by_need_for(mode, figures().is_some(), false, info.discrete_nvidia, info.discrete_any)
}

/// Whether the members of a placement of the pool share memory, whose host
/// copies come to `own` bytes with memory of their own each: the reason, if
/// they do. Once one shares, every later one does.
pub(crate) fn share_pool_of(own: u64, budget: Option<u64>) -> Option<&'static str> {
    share_pool_why().or_else(|| {
        let why = shares_by_need(may_share_by_need(), budget?, own)?;
        Some(*BY_NEED.get_or_init(|| why))
    })
}

/// Hysteresis exit threshold above [`SHARE_UNDER`] (10.5 GiB) so budgets
/// oscillating near 10 GiB do not flap between tight and normal policies.
const TIGHT_EXIT: u64 = SHARE_UNDER + (512 << 20);
const TIGHT_UNKNOWN: u8 = 0;
const TIGHT_NORMAL: u8 = 1;
const TIGHT_YES: u8 = 2;
/// Lock-free dynamic tight-budget state, updated whenever [`refresh_look`]
/// samples a usable budget.
static TIGHT_BUDGET: AtomicU8 = AtomicU8::new(TIGHT_UNKNOWN);

#[inline]
const fn next_tight_budget(current: bool, budget: u64) -> bool {
    if budget == 0 {
        current
    } else if current {
        budget < TIGHT_EXIT
    } else {
        budget < SHARE_UNDER
    }
}

/// Whether the card's budget is currently tight with hysteresis (enter below
/// [`SHARE_UNDER`], exit at or above [`TIGHT_EXIT`]), independent of
/// `LARP_ALIAS_SHARE`: used to pick smaller slack and pool limits to curb VRAM
/// pressure and WDDM paging. Lock-free on the hot path after the first look.
pub(crate) fn tight_budget() -> bool {
    let state = TIGHT_BUDGET.load(Relaxed);
    if state != TIGHT_UNKNOWN {
        return state == TIGHT_YES;
    }
    let _ = figures();
    TIGHT_BUDGET.load(Relaxed) == TIGHT_YES
}

/// The budget under which the alias pool's host copies share memory under
/// `LARP_ALIAS_SHARE=need` on native Windows: as a Series S, with a host copy
/// each, the layer held 9.4 to 9.7 GB on the card.
const SHARE_UNDER: u64 = 10 << 30;
/// Budget threshold under Wine for `LARP_ALIAS_SHARE=need`.
const SHARE_UNDER_WINE: u64 = 16 << 30;
/// Percentage of budget past which a placement shares under `LARP_ALIAS_SHARE=need`
/// (`larpcity/larp 790e494a3c` `#6849`).
const SHARE_OVER: u64 = 20;
/// Above this budget, `shares_by_need` stops triggering (`20-24 GiB` cards).
const SHARE_BY_NEED_UNDER: u64 = 16 << 30;

const fn share_under(wine: bool) -> u64 {
    if wine { SHARE_UNDER_WINE } else { SHARE_UNDER }
}

// ============================================================================
// Video-memory reservation with DXGI (`LARP_CARD_RESERVE`, from larpcity-neo 0002)
// ============================================================================

/// What `LARP_CARD_RESERVE` asks for (`0`/unset = `Off`, `1`/`on` = `Target`,
/// `<N>` / `<N>mb` (`N > 1`) = `Bytes(N << 20)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reserve {
    Off,
    Target,
    Bytes(u64),
}

fn parse_reserve(value: Option<&OsStr>) -> Reserve {
    let Some(raw) = value else {
        return Reserve::Off;
    };
    let lossy = raw.to_string_lossy();
    let trimmed = lossy.trim();
    if trimmed.is_empty()
        || matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    {
        return Reserve::Off;
    }
    if matches!(trimmed.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes") {
        return Reserve::Target;
    }
    let lower = trimmed.to_ascii_lowercase();
    let digits = lower
        .strip_suffix("mib")
        .or_else(|| lower.strip_suffix("mb"))
        .or_else(|| lower.strip_suffix('m'))
        .unwrap_or(&lower)
        .trim();
    if let Ok(mb) = digits.parse::<u64>() {
        if mb > 1 {
            return Reserve::Bytes(mb.checked_shl(20).unwrap_or(u64::MAX));
        }
        return Reserve::Off;
    }
    tracing::warn!("LARP_CARD_RESERVE: {raw:?} is invalid; expected 1, 0, or a number of MiB > 1");
    Reserve::Off
}

fn reserve_mode() -> Reserve {
    static ASKED: OnceLock<Reserve> = OnceLock::new();
    *ASKED.get_or_init(|| {
        let asked = parse_reserve(std::env::var_os("LARP_CARD_RESERVE").as_deref());
        tracing::info!(
            on = asked != Reserve::Off,
            ?asked,
            "card memory: OS video-memory reservation policy (LARP_CARD_RESERVE)"
        );
        asked
    })
}

#[inline]
fn reserve_bytes(asked: Reserve, target: u64, available: u64) -> u64 {
    match asked {
        Reserve::Off => 0,
        Reserve::Target => target.min(available),
        Reserve::Bytes(b) => b.min(available),
    }
}

#[inline]
const fn sets_again(budget_at_last: u64, budget: u64) -> bool {
    budget_at_last == 0 || budget_at_last.abs_diff(budget) >= (256 << 20)
}

/// System budget when the DXGI video-memory reservation was last applied; `0` = never.
static RESERVED_AT: AtomicU64 = AtomicU64::new(0);

fn apply_reservation(
    adapter: &IDXGIAdapter3,
    mode: Reserve,
    system_budget: u64,
    target: u64,
    before: &DXGI_QUERY_VIDEO_MEMORY_INFO,
) {
    RESERVED_AT.store(system_budget.max(1), Relaxed);
    let available = before.AvailableForReservation.max(before.CurrentReservation);
    let bytes = reserve_bytes(mode, target, available);
    // SAFETY: plain DXGI call on a live `IDXGIAdapter3` for local segment group 0.
    let res = unsafe { adapter.SetVideoMemoryReservation(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, bytes) };
    let mut after = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: plain DXGI query on a live adapter.
    let _ = unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut after) };
    match res {
        Ok(()) => tracing::info!(
            asked_mb = bytes >> 20,
            reserved_mb = after.CurrentReservation >> 20,
            budget_mb = system_budget >> 20,
            "card memory: SetVideoMemoryReservation applied"
        ),
        Err(error) => tracing::warn!(
            %error,
            asked_mb = bytes >> 20,
            budget_mb = system_budget >> 20,
            "card memory: SetVideoMemoryReservation failed"
        ),
    }
}

/// Sets `IDXGIAdapter3::SetVideoMemoryReservation` for `device` when
/// `LARP_CARD_RESERVE` is enabled (`1`/MiB), safe to call right after adapter
/// and device creation.
#[allow(dead_code)]
pub(crate) fn reserve_video_memory(device: &ID3D12Device) {
    let mode = reserve_mode();
    if mode == Reserve::Off {
        return;
    }
    let Some(adapter) = adapter_info(device).adapter.as_ref() else {
        return;
    };
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: plain DXGI query on a live adapter.
    if unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.is_err() {
        return;
    }
    if !sets_again(RESERVED_AT.load(Relaxed), info.Budget) {
        return;
    }
    let target = Figures { budget: info.Budget, system: info.Budget, used: info.CurrentUsage }.target();
    apply_reservation(adapter, mode, info.Budget, target, &info);
}

fn reserve_video_memory_with_figures(system_budget: u64, target: u64) {
    let mode = reserve_mode();
    if mode == Reserve::Off || !sets_again(RESERVED_AT.load(Relaxed), system_budget) {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(adapter) = adapter_info(&host.device).adapter.as_ref() else {
        return;
    };
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: plain DXGI query on a live adapter.
    if unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.is_err() {
        return;
    }
    apply_reservation(adapter, mode, system_budget, target, &info);
}

const PLACED_UNIT: u64 = 4096;
const PLACED_UNITS_BITS: u32 = 40;
const PLACED_UNITS_MASK: u64 = (1 << PLACED_UNITS_BITS) - 1;
const PLACED_LOOK_BITS: u32 = 64 - PLACED_UNITS_BITS;
const PLACED_LOOK_MASK: u64 = (1 << PLACED_LOOK_BITS) - 1;

trait PlacedWord {
    fn load_acquire(&self) -> u64;
    fn update(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64>;
}

impl PlacedWord for AtomicU64 {
    fn load_acquire(&self) -> u64 {
        self.load(Acquire)
    }

    fn update(&self, f: impl FnMut(u64) -> Option<u64>) -> Result<u64, u64> {
        self.fetch_update(AcqRel, Acquire, f)
    }
}

/// An active budget reservation from [`reserve_place`], tied to the look
/// active when it was issued so stale releases after a fresh look are no-ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaceReservation {
    look: u64,
    units: u64,
    grow: bool,
}

/// The current look generation (upper 24 bits) and [`PLACED_UNIT`]s reserved
/// since the last look at the system (lower 40 bits).
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

/// Active in-flight texture-pool grow reservations in [`PLACED_UNIT`]s, kept
/// separate from [`PLACED_SINCE`] so `carry_units_for_refresh` never
/// double-counts them alongside `texheap_delta`.
static GROW_RESERVED: AtomicU64 = AtomicU64::new(0);

// Serialize admission across the two counters so concurrent growth and
// placement cannot both claim the same headroom. Sample LOOK and D3D12MA
// before taking this lock. Releases only reduce the total.
static RESERVATION_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Computes how many units of new within-look spend (reservations added during
/// the closing look beyond `prev_carried_units`, plus `texheap_delta`) DXGI has
/// not yet reflected in `next_used - prev_used`. Previous carry is excluded so
/// freed allocations can never ratchet carry upward across multiple looks.
fn carry_units_for_refresh(
    prev_used: Option<u64>,
    next_used: Option<u64>,
    prev_carried_units: u64,
    cur_units: u64,
    texheap_delta: u64,
) -> u64 {
    let (Some(prev), Some(next)) = (prev_used, next_used) else {
        return 0;
    };
    let dxgi_delta = next.saturating_sub(prev);
    let new_placed_bytes = cur_units
        .saturating_sub(prev_carried_units)
        .saturating_mul(PLACED_UNIT);
    let unreflected = new_placed_bytes
        .saturating_add(texheap_delta)
        .saturating_sub(dxgi_delta);
    unreflected.div_ceil(PLACED_UNIT).min(PLACED_UNITS_MASK)
}

fn reset_placed_word_with_carry(
    placed: &impl PlacedWord,
    mut carry_units: impl FnMut(u64) -> u64,
) -> (u64, u64) {
    let mut next_look = 0;
    let mut next_carry = 0;
    let _ = placed.update(|cur| {
        let cur_units = cur & PLACED_UNITS_MASK;
        next_look = ((cur >> PLACED_UNITS_BITS).wrapping_add(1)) & PLACED_LOOK_MASK;
        next_carry = carry_units(cur_units).min(PLACED_UNITS_MASK);
        Some((next_look << PLACED_UNITS_BITS) | next_carry)
    });
    (next_look, next_carry)
}

#[cfg(test)]
fn reset_placed_word(placed: &impl PlacedWord) -> u64 {
    reset_placed_word_with_carry(placed, |_| 0).0
}

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
/// Kept textures dropped by the LRU ceiling (not target pressure), and their bytes
/// (`larpcity/larp 3bd1b4b398` `#6865`).
pub(crate) const KEPT_DROPPED_CEILING: usize = 9;
pub(crate) const KEPT_DROPPED_CEILING_BYTES: usize = 10;
const COUNTS: usize = 11;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

fn format_staging_placements([card_mapped, upload_fallback, upload_over_budget]: [u64; 3]) -> String {
    format!(
        "; staging placed: {card_mapped} card-mapped, {upload_fallback} upload fallback, {upload_over_budget} upload \
         over-budget"
    )
}

fn format_no_figures_line(staging: [u64; 3]) -> String {
    format!(
        "; the card's budget: the system reports no figures, so nothing is bounded{}",
        format_staging_placements(staging)
    )
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let staging = crate::staging::take_placement_counts();
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return format_no_figures_line(staging);
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::block_usage().map_or(String::new(), |[blocks, pooled, all, taken]| {
        let taken = taken.saturating_sub(all.saturating_sub(pooled));
        let [moved, moved_bytes, dropped, no_room] = crate::mips::compacted();
        format!(
            "; the streamed textures' heaps: {blocks} blocks ({} MB pooled, {} MB of them taken), {} MB in heaps of one \
             texture; compacted since the start: {moved} textures moved ({} MB), {dropped} kept ones dropped from \
             sparse heaps, {no_room} moves with no room",
            mb(pooled),
            mb(taken),
            mb(all.saturating_sub(pooled)),
            mb(moved_bytes)
        )
    });
    let staging_text = format_staging_placements(staging);
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB; {} for the LRU ceiling, {} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB{staging_text}",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[KEPT_DROPPED_CEILING],
        mb(c[KEPT_DROPPED_CEILING_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    /// A Series S-like budget: what the system gives an 8 GB card.
    const EIGHT_GB_BUDGET: u64 = 71 * GIB / 10;

    #[test]
    fn budget_window_pairs_each_use_with_its_effective_budget_and_resets_after_reporting() {
        let mut window = BudgetWindow::EMPTY;
        let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB - (16 << 20) };
        assert!(window.observe(1, Some(f), 2).is_none());
        assert_eq!(window.min_headroom_mb, Some(16));
        let capped = Figures { budget: 5 * GIB, used: 5 * GIB, ..f };
        assert!(window.observe(2, Some(capped), 0).is_none());
        assert_eq!(window.min_headroom_mb, Some(0));
        assert!(window.observe(3, Some(Figures { used: capped.used + 1, ..capped }), 4).is_none());
        let recovered = Figures { used: f.target(), ..f };
        let (last, report) = window.observe(SUMMARY_FRAMES, Some(recovered), 1).unwrap();
        assert_eq!(last.used, f.target());
        assert_eq!(report.min_headroom_mb, Some(-1));
        assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (4, 3, 2, 7));
        assert_eq!(window, BudgetWindow::EMPTY);
        let (_, next) = window.observe(2 * SUMMARY_FRAMES, Some(f), 0).unwrap();
        assert_eq!((next.samples, next.min_headroom_mb, next.refused), (1, Some(16), 0));
    }

    #[test]
    fn budget_window_retains_refusals_and_prior_samples_until_a_valid_summary() {
        let mut window = BudgetWindow::EMPTY;
        let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB + 1 };
        assert!(window.observe(1, Some(f), 0).is_none());
        assert!(window.observe(SUMMARY_FRAMES, None, 12).is_none());
        assert!(window.observe(2 * SUMMARY_FRAMES, Some(Figures { budget: 0, ..f }), 3).is_none());
        let (_, report) = window.observe(3 * SUMMARY_FRAMES, Some(Figures { used: 0, ..f }), 0).unwrap();
        assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (2, 1, 1, 15));
        assert_eq!(report.min_headroom_mb, Some(-1));
    }

    #[test]
    fn an_eight_gb_card_keeps_room_for_the_upscaler_and_frame_generation() {
        let plain = placement_cap(EIGHT_GB_BUDGET, false);
        let upscaled = placement_cap(EIGHT_GB_BUDGET, true);
        assert_eq!(plain, EIGHT_GB_BUDGET / 10 * 8, "with neither on, as before");
        assert_eq!(plain - upscaled, UPSCALER_ROOM);
        let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 4 * GIB };
        assert_eq!(placement_room_since(f, 0, true), upscaled - 4 * GIB);
        assert_eq!(placement_room_since(f, 0, false), plain - 4 * GIB);
        // A placement that fits under four fifths but eats the upscaler's room is refused.
        let f = Figures { used: upscaled, ..f };
        assert_eq!(placement_room_since(f, 0, true), 0);
        assert!(placement_room_since(f, 0, false) >= UPSCALER_ROOM);
    }

    #[test]
    fn cards_with_room_place_as_before_with_the_upscaler_on() {
        for budget in [SHARE_UNDER, 15 * GIB, 16 * GIB, 22 * GIB, 24 * GIB] {
            assert_eq!(placement_cap(budget, true), budget / 10 * 8, "budget {} MB", budget >> 20);
            assert_eq!(placement_cap(budget, false), budget / 10 * 8);
        }
    }

    #[test]
    fn the_target_is_unchanged_by_the_upscaler_room() {
        // (LarpCity PR #5691: the margin is a thirty-second now.)
        let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
        assert_eq!(f.target(), EIGHT_GB_BUDGET - EIGHT_GB_BUDGET / 32);
    }

    #[test]
    fn compaction_threshold_aligns_with_placement_cap() {
        let card = |budget| Figures { budget, system: budget, used: 0 };
        let f = card(EIGHT_GB_BUDGET);
        let plain = compaction_threshold_for(f, false);
        assert_eq!(plain, placement_cap(f.budget, false));
        assert!(plain < f.target() - (256 << 20));
        assert_eq!(compaction_threshold_for(f, true), plain - UPSCALER_ROOM);
        for budget in [SHARE_UNDER, 16 * GIB] {
            assert_eq!(compaction_threshold_for(card(budget), true), placement_cap(budget, false));
        }
        // On a small budget the existing target margin can be tighter.
        let tiny = card(2 * GIB);
        assert_eq!(compaction_threshold_for(tiny, false), tiny.target() - (256 << 20));
        assert_eq!(compaction_threshold_for(card(256 << 20), false), 0);
    }

    // LarpCity PR #5691: the streaming pressure.
    const PRESSED: Sample = Sample { refused: 1000, pool_milli: 1000, card_floor: 0 };
    const CALM: Sample = Sample { refused: 0, pool_milli: 700, card_floor: 0 };
    const OVER_TARGET: Sample = Sample { card_floor: CARD_OVER_MOST, ..CALM };

    fn run(p: &mut Pressure, s: Sample, frames: u32) -> Vec<u32> {
        (0..frames).filter_map(|_| p.step(s)).collect()
    }

    #[test]
    fn far_bands_are_thinned_first_and_the_nearest_last() {
        for level in 0..=MOST_PRESSURE {
            for band in 0..3 {
                assert!(adaptive_drop(level, band) >= adaptive_drop(level, band + 1), "level {level} band {band}");
            }
            if level < MOST_PRESSURE {
                for band in 0..=3 {
                    assert!(adaptive_drop(level, band) <= adaptive_drop(level + 1, band));
                }
            }
        }
        assert_eq!((0..=3).map(|b| adaptive_drop(0, b)).collect::<Vec<_>>(), [0, 0, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(1, b)).collect::<Vec<_>>(), [1, 1, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(2, b)).collect::<Vec<_>>(), [1, 1, 1, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(3, b)).collect::<Vec<_>>(), [2, 2, 1, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(MOST_PRESSURE, b)).collect::<Vec<_>>(), [2, 2, 2, 1]);
    }

    #[test]
    fn a_card_with_room_is_never_thinned() {
        let mut p = Pressure::default();
        assert!(run(&mut p, CALM, 10_000).is_empty());
        assert!(run(&mut p, Sample { pool_milli: 950, ..CALM }, 10_000).is_empty());
        assert_eq!(p.level, 0);
    }

    #[test]
    fn budget_growth_prevents_thinning_until_the_pool_stops_growing() {
        let mut p = Pressure::default();
        let mut budget = 3977 << 20;
        for _ in 0..RAISE_FRAMES * MOST_PRESSURE {
            let next = budget + (32 << 20);
            let refused = shortage(102, 0, budget, Some(next));
            assert_eq!(p.step(Sample { refused, ..PRESSED }), None);
            budget = next;
        }
        assert_eq!(p.level, 0);
        let refused = shortage(102, 0, budget, None);
        assert_eq!(run(&mut p, Sample { refused, ..PRESSED }, RAISE_FRAMES), [1]);
        assert_eq!(shortage(102, 0, budget, Some(budget)), 102);
        assert_eq!(shortage(102, 0, budget, Some(budget - 1)), 102);
    }

    #[test]
    fn a_space_refusal_is_counted_once_across_growing_and_steady_frames() {
        for grows_first in [true, false] {
            let mut seen = Refusals::default();
            for delayed in [false, true] {
                let mut charges = 0;
                for i in 0..2 {
                    let grows = grows_first == (i == 0);
                    let budget = seen.budget + u64::from(grows);
                    let space = seen.space + u64::from(delayed == (i == 1));
                    let d = seen.sample(budget, space);
                    let next = (d.budget > 0).then_some(2);
                    charges += shortage(d.budget + d.space, d.space, 1, next);
                }
                assert_eq!(charges, 1);
            }
        }
    }

    #[test]
    fn pool_growth_does_not_hide_arena_or_card_pressure() {
        let mut p = Pressure::default();
        let mixed = shortage(102, 2, 4 * GIB, Some(4 * GIB + (32 << 20)));
        assert_eq!(mixed, 2);
        assert_eq!(run(&mut p, Sample { refused: mixed, ..PRESSED }, RAISE_FRAMES), [1]);
        let covered = shortage(102, 0, 4 * GIB, Some(4 * GIB + (32 << 20)));
        let over = Sample { refused: covered, card_floor: CARD_OVER_MOST, ..PRESSED };
        assert_eq!(run(&mut p, over, RAISE_FRAMES * MOST_PRESSURE), [CARD_OVER_MOST]);
    }

    #[test]
    fn refusals_raise_fast_and_calm_lowers_slowly() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        // Held at the most.
        assert!(run(&mut p, PRESSED, 1000).is_empty());
        // Once refusals stop and card usage is under target, even a full pool
        // recovers instead of holding adaptive thinning forever (UP-043).
        assert_eq!(run(&mut p, Sample { pool_milli: 990, ..CALM }, LOWER_FRAMES - 1), Vec::<u32>::new());
        assert_eq!(run(&mut p, Sample { pool_milli: 990, ..CALM }, 1), [3]);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES - 1), Vec::<u32>::new());
        assert_eq!(run(&mut p, CALM, 1), [2]);
        // The card past its target presses as refusals do.
        let mut q = Pressure::default();
        assert_eq!(run(&mut q, OVER_TARGET, RAISE_FRAMES), [1]);
    }

    #[test]
    fn a_small_cards_target_leaves_a_thirty_second_of_its_budget() {
        let f = |budget: u64| Figures { budget, system: budget, used: 0 };
        // A 6 GB laptop's budget: 5226 MB, the target 163 MB under it.
        assert_eq!(f(5226 << 20).target() >> 20, 5226 - 5226 / 32 - 1);
        // A small budget keeps the least margin.
        assert_eq!(f(4096 << 20).target(), (4096 - 160) << 20);
        // A large one a thirty-second.
        assert_eq!(f(16 << 30).target(), (16 << 30) - (512 << 20));
    }

    #[test]
    fn the_card_past_its_target_thins_far_bands_only_and_holds() {
        let mut p = Pressure::default();
        // Raised to the card's most and held there, however long.
        assert_eq!(run(&mut p, OVER_TARGET, 100_000), (1..=CARD_OVER_MOST).collect::<Vec<_>>());
        // Refusals raise past it; the card past its target alone then
        // lowers back to its most, not below.
        let hot = Sample { refused: 5, pool_milli: 1000, ..OVER_TARGET };
        assert_eq!(run(&mut p, hot, RAISE_FRAMES * 2), [3, 4]);
        let levels = run(&mut p, OVER_TARGET, 1_000_000);
        assert_eq!(levels.last(), Some(&CARD_OVER_MOST));
        assert!(levels.iter().all(|&l| l >= CARD_OVER_MOST));
    }

    #[test]
    fn only_usage_past_a_valid_budget_can_thin_near_bands_without_refusals() {
        for budget in [EIGHT_GB_BUDGET, 16 * GIB] {
            let f = Figures { budget, system: budget, used: 0 };
            for (used, floor) in [
                (0, 0),
                (f.target(), 0),
                (f.target() + 1, 2),
                (budget, 2),
                (budget + 1, 4),
            ] {
                assert_eq!(Figures { used, ..f }.pressure_floor_for(false), floor);
            }
        }
        assert_eq!(Figures { budget: 0, system: 0, used: GIB }.pressure_floor_for(false), 0);
        assert_eq!(Figures { budget: 0, system: 0, used: GIB }.pressure_floor_for(true), 0);

        // On <= 6656 MiB adapters, proactively thin far/mid bands below target
        // (keeping near band 3 untouched until target is exceeded).
        let budget = 5226 << 20;
        let f = Figures { budget, system: budget, used: 0 };
        let tier2 = budget - (640 << 20);
        let tier3 = budget - (480 << 20);
        for (used, floor) in [
            (0, 0),
            (tier2, 0),
            (tier2 + 1, 2),
            (tier3, 2),
            (tier3 + 1, 3),
            (f.target(), 3),
            (f.target() + 1, 4),
            (budget + 1, 4),
        ] {
            assert_eq!(Figures { used, ..f }.pressure_floor_for(true), floor, "used={} MiB", used >> 20);
        }
    }

    #[test]
    fn sustained_card_overruns_raise_to_four_then_recover_through_the_margin() {
        // #1905: both the moving DXGI budget and a lower launch cap.
        for (budget, used) in [(6629_u64, 6813_u64), (5800, 6377)] {
            let f = Figures { budget: budget << 20, system: 6629 << 20, used: used << 20 };
            let over = Sample { card_floor: f.pressure_floor_for(false), ..CALM };
            let mut p = Pressure::default();
            for level in 1..=4 {
                assert!(run(&mut p, over, RAISE_FRAMES - 1).is_empty());
                assert_eq!(p.step(over), Some(level));
            }
            assert!(run(&mut p, over, 10_000).is_empty());
            let margin = Sample { card_floor: Figures { used: f.budget, ..f }.pressure_floor_for(false), ..CALM };
            assert_eq!(run(&mut p, margin, LOWER_FRAMES * 3), [3, 2]);
            assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 2), [1, 0]);
        }
    }

    #[test]
    fn brief_budget_crossings_reset_the_raise_and_recovery_timers() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, OVER_TARGET, RAISE_FRAMES * 2), [1, 2]);
        let over = Sample { card_floor: MOST_PRESSURE, ..CALM };
        for _ in 0..10 {
            assert!(run(&mut p, over, RAISE_FRAMES - 1).is_empty());
            assert_eq!(p.step(OVER_TARGET), None);
        }
        assert_eq!(run(&mut p, over, RAISE_FRAMES * 2), [3, 4]);
        assert!(run(&mut p, OVER_TARGET, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(over), None);
        assert!(run(&mut p, OVER_TARGET, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(OVER_TARGET), Some(3));
        assert_eq!(run(&mut p, over, RAISE_FRAMES), [4]);
        assert!(run(&mut p, OVER_TARGET, LOWER_FRAMES * 2 - 1).is_empty());
        assert_eq!(p.step(OVER_TARGET), Some(3));
    }

    #[test]
    fn a_lowering_undone_soon_after_asks_for_a_longer_calm() {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * 2);
        assert_eq!(p.level, 2);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
        // Pressed again at once: a bounce.
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [2]);
        assert_eq!(p.bounces, 1);
        assert!(run(&mut p, CALM, LOWER_FRAMES * 2 - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [1]);
        // Bounces are bounded.
        for _ in 0..10 {
            run(&mut p, PRESSED, RAISE_FRAMES);
            run(&mut p, CALM, LOWER_FRAMES << MOST_BOUNCES);
        }
        assert!(p.bounces <= MOST_BOUNCES);
        assert_eq!(LOWER_FRAMES << MOST_BOUNCES, 600);
        assert!(RAISE_FRAMES >= 16);
    }

    #[test]
    fn upscaler_active_covers_rr_dlss_fsr_fg_and_xefg() {
        assert!(!upscaler_active(false, false, false));
        assert!(upscaler_active(true, false, false));
        assert!(upscaler_active(false, true, false));
        assert!(upscaler_active(false, false, true));

        let budget_8g = 8 << 30;
        assert_eq!(placement_cap(budget_8g, true), (budget_8g / 10 * 8) - UPSCALER_ROOM);
        assert_eq!(placement_cap(budget_8g, false), budget_8g / 10 * 8);

        let budget_6g = 5226 << 20;
        assert_eq!(placement_cap_for(budget_6g, false, true), budget_6g / 100 * 65);
        assert_eq!(placement_cap_for(budget_6g, true, true), (budget_6g / 100 * 65) - UPSCALER_ROOM);
        assert_eq!(placement_cap_for(budget_6g, false, false), budget_6g / 10 * 8);

        assert_eq!(Figures { budget: 1 << 30, system: 6 << 30, used: 0 }.reserve(), 128 << 20);
        assert_eq!(Figures { budget: 3 << 30, system: 6 << 30, used: 0 }.reserve(), 192 << 20);
        assert_eq!(Figures { budget: 6 << 30, system: 8 << 30, used: 0 }.reserve(), 384 << 20);
        assert_eq!(Figures { budget: 0, system: 0, used: 0 }.reserve(), 256 << 20);

        assert_eq!(card_pool_trim_keep(true, false), 0);
        assert_eq!(card_pool_trim_keep(true, true), 0);
        assert_eq!(card_pool_trim_keep(false, true), 1);
        assert_eq!(card_pool_trim_keep(false, false), 2);
    }

    #[test]
    fn alias_share_is_need_by_default_and_parses_off_need_and_all() {
        assert_eq!(parse_alias_share(None), AliasShareMode::Need);
        assert_eq!(parse_alias_share(Some(OsStr::new(""))), AliasShareMode::Need);
        assert_eq!(parse_alias_share(Some(OsStr::new("   "))), AliasShareMode::Need);
        assert_eq!(parse_alias_share(Some(OsStr::new("invalid"))), AliasShareMode::Need);
        for off in ["0", "off", "OFF", "false", "no"] {
            assert_eq!(parse_alias_share(Some(OsStr::new(off))), AliasShareMode::Off, "{off:?}");
        }
        for need in ["need", "NEED", " need "] {
            assert_eq!(parse_alias_share(Some(OsStr::new(need))), AliasShareMode::Need, "{need:?}");
        }
        for need_all in ["need_all", "NEED_ALL", " need_all "] {
            assert_eq!(parse_alias_share(Some(OsStr::new(need_all))), AliasShareMode::NeedAll, "{need_all:?}");
        }
        for all in ["all", "ALL", "1", "on", "ON", "true", "Yes", " 1 "] {
            assert_eq!(parse_alias_share(Some(OsStr::new(all))), AliasShareMode::All, "{all:?}");
        }
    }

    #[test]
    fn alias_share_decisions_obey_opt_in_and_need_rules() {
        const GIB: u64 = 1 << 30;
        // Opt-in default (Off) never shares even on UMA / <10 GiB / Wine.
        assert!(!share_decision(AliasShareMode::Off, false, true, Some(6 * GIB), false).unwrap().share);
        assert!(!share_decision(AliasShareMode::Off, true, true, Some(6 * GIB), true).unwrap().share);

        // Forced All shares regardless of card budget.
        assert!(share_decision(AliasShareMode::All, true, false, Some(24 * GIB), false).unwrap().share);

        // `need` and `need_all` share on UMA and under budget thresholds.
        for mode in [AliasShareMode::Need, AliasShareMode::NeedAll] {
            let uma = share_decision(mode, true, true, None, false).unwrap();
            assert!(uma.share);
            assert_eq!(uma.source, ShareSource::Uma);
            assert!(share_decision(mode, true, false, Some(9 * GIB), false).unwrap().share);
            assert!(!share_decision(mode, true, false, Some(11 * GIB), false).unwrap().share);
            assert!(share_decision(mode, true, false, Some(14 * GIB), true).unwrap().share);
            assert!(!share_decision(mode, true, false, Some(16 * GIB), true).unwrap().share);
        }

        // `may_share_by_need_for`: `need` is NVIDIA-only; `need_all` opts in AMD & Intel discrete GPUs.
        assert!(may_share_by_need_for(AliasShareMode::Need, true, false, true, true));
        assert!(!may_share_by_need_for(AliasShareMode::Need, true, false, false, true));
        assert!(may_share_by_need_for(AliasShareMode::NeedAll, true, false, false, true));
        assert!(!may_share_by_need_for(AliasShareMode::NeedAll, true, false, false, false));
        assert!(!may_share_by_need_for(AliasShareMode::NeedAll, true, true, false, true));
        assert!(!may_share_by_need_for(AliasShareMode::NeedAll, false, false, true, true));
        assert!(!may_share_by_need_for(AliasShareMode::Off, true, false, true, true));
        assert!(!may_share_by_need_for(AliasShareMode::All, true, false, true, true));

        // `need`/`need_all` size threshold (`shares_by_need`): < 16 GiB & > 20% of budget.
        let b11 = 11 * GIB;
        assert!(shares_by_need(true, b11, b11 / 5 + (1 << 20)).is_some());
        assert!(shares_by_need(true, b11, b11 / 5).is_none());
        assert!(shares_by_need(false, b11, b11).is_none());
        assert!(shares_by_need(true, 20 * GIB, 8 * GIB).is_none());
    }

    #[test]
    fn discrete_nvidia_guard_rejects_non_nvidia_zero_vram_and_uma() {
        assert!(is_discrete_nvidia_desc(0x10de, 8 << 30, false));
        assert!(!is_discrete_nvidia_desc(0x10de, 8 << 30, true));
        assert!(!is_discrete_nvidia_desc(0x10de, 0, false));
        assert!(!is_discrete_nvidia_desc(0x1002, 8 << 30, false));
        assert!(!is_discrete_nvidia_desc(0x8086, 8 << 30, false));
        assert!(is_discrete_desc(8 << 30, false));
        assert!(!is_discrete_desc(8 << 30, true));
        assert!(!is_discrete_desc(0, false));
    }

    #[test]
    fn card_reserve_parses_modes_bounds_and_256mb_reapply_step() {
        assert_eq!(parse_reserve(None), Reserve::Off);
        assert_eq!(parse_reserve(Some(OsStr::new(""))), Reserve::Off);
        assert_eq!(parse_reserve(Some(OsStr::new("0"))), Reserve::Off);
        assert_eq!(parse_reserve(Some(OsStr::new("off"))), Reserve::Off);
        assert_eq!(parse_reserve(Some(OsStr::new("1mb"))), Reserve::Off);
        assert_eq!(parse_reserve(Some(OsStr::new("1"))), Reserve::Target);
        assert_eq!(parse_reserve(Some(OsStr::new("on"))), Reserve::Target);
        assert_eq!(parse_reserve(Some(OsStr::new("8192"))), Reserve::Bytes(8192 << 20));
        assert_eq!(parse_reserve(Some(OsStr::new("4096 MB"))), Reserve::Bytes(4096 << 20));
        assert_eq!(parse_reserve(Some(OsStr::new("2048mib"))), Reserve::Bytes(2048 << 20));

        assert_eq!(reserve_bytes(Reserve::Off, 6 << 30, 8 << 30), 0);
        assert_eq!(reserve_bytes(Reserve::Target, 6 << 30, 5 << 30), 5 << 30);
        assert_eq!(reserve_bytes(Reserve::Bytes(4 << 30), 6 << 30, 8 << 30), 4 << 30);
        assert_eq!(reserve_bytes(Reserve::Bytes(9 << 30), 6 << 30, 8 << 30), 8 << 30);

        assert!(sets_again(0, 8 << 30));
        assert!(!sets_again(8 << 30, (8 << 30) - (128 << 20)));
        assert!(sets_again(8 << 30, (8 << 30) - (256 << 20)));
        assert!(sets_again(8 << 30, (8 << 30) + (256 << 20)));
    }

    #[test]
    fn failed_place_reservation_refunds_budget_within_same_look() {
        let placed = AtomicU64::new(0);
        let budget = 8u64 << 30;
        let cap = budget / 10 * 8;
        let figures = Some(Figures { system: budget, budget, used: cap - (40 << 20) });

        let res_32 = reserve_place_with(&placed, || (figures, 0), false, 32 << 20)
            .expect("32 MiB fits under 40 MiB headroom");
        assert!(
            reserve_place_with(&placed, || (figures, 0), false, 16 << 20).is_none(),
            "held 32 MiB reservation must block another 16 MiB within 40 MiB headroom"
        );

        release_place_word(&placed, res_32);

        let res_16a = reserve_place_with(&placed, || (figures, 0), false, 16 << 20)
            .expect("releasing failed 32 MiB reservation must unblock 16 MiB");
        let res_16b = reserve_place_with(&placed, || (figures, 0), false, 16 << 20)
            .expect("second 16 MiB fits under 40 MiB headroom");
        assert!(reserve_place_with(&placed, || (figures, 0), false, 16 << 20).is_none());
        release_place_word(&placed, res_16a);
        release_place_word(&placed, res_16b);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
    }

    #[test]
    fn stale_place_reservation_after_reset_does_not_refund_new_look() {
        let placed = AtomicU64::new(0);
        let budget = 8u64 << 30;
        let cap = budget / 10 * 8;
        let figures = Some(Figures { system: budget, budget, used: cap - (40 << 20) });

        let stale = reserve_place_with(&placed, || (figures, 0), false, 32 << 20).expect("32 MiB fits in look 0");
        let look1 = reset_placed_word(&placed);
        assert_eq!(look1, 1);

        let current = reserve_place_with(&placed, || (figures, look1), false, 16 << 20)
            .expect("16 MiB fits in look 1");
        release_place_word(&placed, stale);

        assert_eq!(
            placed.load(Relaxed) & PLACED_UNITS_MASK,
            (16 << 20) / PLACED_UNIT,
            "stale release from look 0 must not refund or underflow look 1"
        );
        assert!(
            reserve_place_with(&placed, || (figures, look1), false, 32 << 20).is_none(),
            "look 1 must retain its 16 MiB reservation after stale release"
        );

        release_place_word(&placed, current);
        assert_eq!(placed.load(Relaxed) & PLACED_UNITS_MASK, 0);
    }

    #[test]
    fn reserve_place_without_figures_allows_placement_and_ignores_release() {
        let placed = AtomicU64::new(0);
        let res = reserve_place_with(&placed, || (None, 0), false, 32 << 20).expect("no-figures path permits placement");
        assert_eq!(res, PlaceReservation { look: 0, units: 0, grow: false });
        assert_eq!(placed.load(Relaxed), 0);
        release_place_word(&placed, res);
        assert_eq!(placed.load(Relaxed), 0);
    }

    #[test]
    fn no_figures_line_reports_staging_placements() {
        let line = format_no_figures_line([3, 1, 2]);
        assert!(
            line.contains("; staging placed: 3 card-mapped, 1 upload fallback, 2 upload over-budget"),
            "{line}"
        );
    }

    #[test]
    fn texture_heap_room_subtracts_six_pool_empty_retention() {
        let block64 = 64 << 20;
        let retained64 = retained_empty_blocks(block64); // 32+16+16+32+32+64 = 192 MiB
        assert_eq!(retained64, 192 << 20);
        assert_eq!(texture_heap_room_for(512 << 20, 200 << 20, block64), (312 << 20) - retained64);
        assert_eq!(texture_heap_room_for(250 << 20, 100 << 20, block64), 0);
        assert_eq!(texture_heap_room_for(100 << 20, 200 << 20, block64), 0);
        let block32 = 32 << 20;
        let retained32 = retained_empty_blocks(block32); // 16+8+8+16+32+32 = 112 MiB
        assert_eq!(retained32, 112 << 20);
        assert_eq!(texture_heap_room_for(200 << 20, 0, block32), (200 << 20) - retained32);
        let block128 = 128 << 20;
        assert_eq!(retained_empty_blocks(block128), 352 << 20); // 64+32+32+64+32+128
    }

    #[test]
    fn tight_budget_uses_hysteresis_and_ignores_zero_budget() {
        assert!(!next_tight_budget(false, 0));
        assert!(next_tight_budget(true, 0));
        assert!(next_tight_budget(false, SHARE_UNDER - 1));
        assert!(!next_tight_budget(false, SHARE_UNDER));
        assert!(next_tight_budget(true, SHARE_UNDER));
        assert!(next_tight_budget(true, TIGHT_EXIT - 1));
        assert!(!next_tight_budget(true, TIGHT_EXIT));
        assert!(!next_tight_budget(false, TIGHT_EXIT - 1));
    }

    #[test]
    fn stale_figures_cannot_reserve_against_tighter_new_look() {
        use std::sync::{Arc, Barrier, Mutex};
        let budget = 8u64 << 30;
        let cap = budget / 10 * 8;
        let loose = Figures { system: budget, budget, used: cap - (40 << 20) };
        let tight = Figures { system: budget, budget, used: cap - (8 << 20) };
        for _ in 0..64 {
            let placed = Arc::new(AtomicU64::new(0));
            let state = Arc::new(Mutex::new((Some(loose), 0u64)));
            let gate = Arc::new(Barrier::new(2));
            let (p1, s1, g1) = (Arc::clone(&placed), Arc::clone(&state), Arc::clone(&gate));
            let refresher = std::thread::spawn(move || {
                g1.wait();
                let mut guard = s1.lock().unwrap();
                let new_look = reset_placed_word(&*p1);
                *guard = (Some(tight), new_look);
            });
            gate.wait();
            let got = reserve_place_with(&*placed, || *state.lock().unwrap(), false, 32 << 20);
            refresher.join().expect("refresher");
            if let Some(res) = got {
                assert_eq!(
                    res.look, 0,
                    "stale 40 MiB snapshot must never reserve 32 MiB against tighter look 1"
                );
            }
        }
    }

    #[test]
    fn unified_spend_tracker_prevents_double_spending_between_grow_and_place() {
        let placed = AtomicU64::new(0);
        let budget = 8u64 << 30;
        let cap = placement_cap(budget, false);
        let figures = Some(Figures { system: budget, budget, used: cap - (64 << 20) });

        // texheap growth consumes 40 MiB -> only 24 MiB left for reserve_place.
        assert!(
            reserve_against_cap_with(&placed, || (figures, 40 << 20, 0), |f| placement_cap(f.budget, false), 32 << 20)
                .is_none(),
            "reserve_place must account for texheap growth since look"
        );
        let place_res =
            reserve_against_cap_with(&placed, || (figures, 40 << 20, 0), |f| placement_cap(f.budget, false), 24 << 20)
                .expect("24 MiB fits after 40 MiB texheap growth");

        // Now reserve_grow shares the same PLACED_SINCE word and texheap delta.
        let f = figures.unwrap();
        let tight_figures = Some(Figures { used: f.target() - (48 << 20), ..f });
        assert!(
            reserve_against_cap_with(&placed, || (tight_figures, 16 << 20, 0), |f| f.target(), 16 << 20).is_none(),
            "reserve_grow must account for 24 MiB reserve_place + 16 MiB texheap growth"
        );
        assert!(
            reserve_against_cap_with(&placed, || (tight_figures, 16 << 20, 0), |f| f.target(), 8 << 20).is_some(),
            "8 MiB fits within remaining target headroom"
        );
        release_place_word(&placed, place_res);
    }

    #[test]
    fn grow_reservation_does_not_double_count_in_look_refresh_carry() {
        let placed = AtomicU64::new(0);
        let grow = AtomicU64::new(0);
        let budget = 8u64 << 30;
        let f0 = Some(Figures { system: budget, budget, used: 5 * GIB });
        let grow_res = reserve_grow_with(&placed, &grow, || (f0, 0, 0), |f| f.target(), 32 << 20)
            .expect("32 MiB grow fits");
        assert_eq!(grow.load(Relaxed).saturating_mul(PLACED_UNIT), 32 << 20);
        // Simulate heap landing in texheap_delta before release_grow runs.
        let (_, carry) = reset_placed_word_with_carry(&placed, |cur_units| {
            carry_units_for_refresh(Some(5 * GIB), Some(5 * GIB), 0, cur_units, 32 << 20)
        });
        assert_eq!(carry.saturating_mul(PLACED_UNIT), 32 << 20, "must carry texheap_delta once, not 64 MiB");
        release_grow_word(&grow, grow_res);
        assert_eq!(grow.load(Relaxed), 0, "grow release succeeds across look rollover");
    }

    #[test]
    fn look_refresh_carries_unreflected_spend_once_without_ratcheting() {
        let placed = AtomicU64::new(0);
        let budget = 8u64 << 30;
        let f0 = Some(Figures { system: budget, budget, used: 5 * GIB });
        let _ = reserve_against_cap_with(&placed, || (f0, 0, 0), |f| placement_cap(f.budget, false), 36 << 20)
            .expect("36 MiB fits in look 0");

        // Look 1: DXGI lagged (still 5 GiB) and texheap also grew 64 MiB -> carry 100 MiB.
        let (look1, carry1) = reset_placed_word_with_carry(&placed, |cur_units| {
            carry_units_for_refresh(Some(5 * GIB), Some(5 * GIB), 0, cur_units, 64 << 20)
        });
        assert_eq!(look1, 1);
        assert_eq!(carry1.saturating_mul(PLACED_UNIT), 100 << 20);
        assert_eq!(placed_bytes_for_look(&placed, look1), 100 << 20);

        // Look 1 adds 20 MiB more, then Look 2 sees DXGI rise by 100 MiB -> carry only 20 MiB.
        let _ = reserve_against_cap_with(&placed, || (f0, 0, look1), |f| placement_cap(f.budget, false), 20 << 20)
            .expect("20 MiB fits in look 1");
        let (look2, carry2) = reset_placed_word_with_carry(&placed, |cur_units| {
            carry_units_for_refresh(Some(5 * GIB), Some((5 * GIB) + (100 << 20)), carry1, cur_units, 0)
        });
        assert_eq!(look2, 2);
        assert_eq!(carry2, 0, "DXGI caught up to all 20 MiB of new spend; prior carry1 does not ratchet");

        // Without new spend or texheap growth, carry stays 0 even when DXGI drops.
        let (_, carry3) = reset_placed_word_with_carry(&placed, |cur_units| {
            carry_units_for_refresh(Some(5 * GIB), Some(4 * GIB), carry1, cur_units, 0)
        });
        assert_eq!(carry3, 0);
        // No baseline -> never carry.
        assert_eq!(carry_units_for_refresh(None, Some(5 * GIB), 0, 1024, 64 << 20), 0);
        assert_eq!(carry_units_for_refresh(Some(5 * GIB), None, 0, 1024, 64 << 20), 0);
    }

    #[test]
    fn texheap_over_budget_waits_until_used_exceeds_target() {
        let budget = 7 * GIB;
        let cap = placement_cap(budget, true);
        let f_zero = Figures { system: 0, budget: 0, used: 1 };
        assert!(!texheap_over_budget(f_zero));

        // Past placement_cap (with FG/upscaler headroom) but still below target:
        // must NOT trigger D3D12MA immediate empty-block destruction.
        let f_between = Figures { system: budget, budget, used: cap + (256 << 20) };
        assert!(f_between.used > cap && f_between.used < f_between.target());
        assert!(!texheap_over_budget(f_between));

        let f_at = Figures { system: budget, budget, used: f_between.target() };
        assert!(!texheap_over_budget(f_at));

        let f_over = Figures { system: budget, budget, used: f_between.target() + 1 };
        assert!(texheap_over_budget(f_over));
    }
}
