//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, through NVIDIA Streamline
//! ([`crate::streamline`]), or AMD's FSR frame generation
//! ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one, two or three: 2x to 4x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to five, FSR one); off until
//! asked. Unless one is named, DLSS generates where Streamline is loaded
//! and offers it, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! The two differ in who shows the frames. With DLSS, Streamline does: the
//! swap chain is its proxy, a frame's camera and inputs are given to it
//! ([`streamline_frame`]) and the title's present, made as it always is,
//! becomes the generated frames and the title's own, each shown at its time
//! by Streamline's pacing. With FSR the layer does: the context is made and
//! driven through AMD's runtime ([`crate::ffx`]), it writes into pictures of
//! ours, and a thread of ours shows them (below). Both need the same three
//! things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! With FSR, at a present the frames between the last picture and this one
//! are generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - FSR on: the presenting side ([`Presenting`]) is made there and the
//!   pacer started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the context is
//!   made at the first frame with inputs;
//! - FSR off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the context, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - DLSS on, off, or from one count to another: Streamline is given the
//!   new options ([`crate::streamline::dlssg`]); it keeps its resources
//!   while off;
//! - from one generator to the other: the one before goes off first, then
//!   the other comes on as above; the generation starts anew.
//!
//! FSR given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why. A context AMD's runtime refuses to make is not
//! asked of it again for the same picture, render size and flags; FSR
//! steps aside meanwhile, and DLSS does not take over.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use crate::host::{Host, HostList, transition};
use crate::object::This;

/// The most frames generated to one of the title's (a 4x rate).
pub(crate) const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through Streamline ([`crate::streamline`]), which also
    /// shows the frames.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
}

impl Generator {
    const BOTH: [Generator; 2] = [Generator::Dlss, Generator::Fsr];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 XeSS,
/// 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the most frames it generates to one
/// of the title's, or why it is not there.
static OFFERED: [OnceLock<Result<u32, String>>; 2] = [OnceLock::new(), OnceLock::new()];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 2] = [OnceLock::new(), OnceLock::new()];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    OFFERED[generator.index()]
        .get()
        .cloned()
        .unwrap_or_else(|| Err(NO_UPSCALER.to_owned()))
        .map(|most| most_now(generator, most))
}

/// The most frames DLSS generates to one of the title's, the highest
/// Streamline has said with its frame generation on (0: not said yet).
/// [`prepare`] asks before the swap chain is made, when Streamline may not
/// know. Only ever raised ([`raise_most`]), while an explicit driver step-down
/// cap (`streamline::stepped_down_max`) acts as a hard ceiling.
static DLSS_MOST: AtomicU32 = AtomicU32::new(0);

/// Takes `most`, a count Streamline just said, into `known` only where it
/// is more: a transient 1 (or 0) on resume or on a first poll never lowers
/// a 4x it said before.
fn raise_most(known: &AtomicU32, most: u32) {
    known.fetch_max(most, Relaxed);
}

/// `offered`, what [`prepare`] found for `generator`, or for DLSS what
/// Streamline has said since (capped only if Streamline explicitly stepped down).
fn most_now(generator: Generator, offered: u32) -> u32 {
    let base = most_for(generator, offered, DLSS_MOST.load(Relaxed));
    match (generator, crate::streamline::stepped_down_max()) {
        (Generator::Dlss, Some(cap)) => base.min(cap),
        _ => base,
    }
}

/// For DLSS the more of `offered` and `said` (what Streamline has said,
/// 0 not yet), held to [`MOST_GENERATED`]: a later lower report never takes
/// back an offered multiplier. For FSR `offered`.
fn most_for(generator: Generator, offered: u32, said: u32) -> u32 {
    match generator {
        Generator::Dlss => offered.max(said).min(MOST_GENERATED),
        Generator::Fsr => offered,
    }
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, no Streamline, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 XeSS; `None`: the default, DLSS
/// where it can generate, else FSR), from any thread at any time; taken at the
/// title's next present (XeSS is picked up at startup by [`crate::xefg`]).
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=3)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// Multiplier (`2..=4`) requested via `settings.ini` when `frame_generator = xess`
/// (`3`) and `frame_generation` is non-zero (`1..=3` generated frames), else `0`.
pub(crate) fn asked_xess_multiplier() -> u32 {
    if ASKED_GENERATOR.load(Relaxed) != 3 {
        return 0;
    }
    let generated = ASKED.load(Relaxed);
    if generated == 0 { 0 } else { generated.min(3) + 1 }
}

fn unavailable_status(why: &str) -> String {
    if let Some(reason) = why
        .strip_prefix("DLSS: ")
        .and_then(|s| s.strip_prefix(crate::streamline::SUPPORT_RESULT))
    {
        return format!("DLSS error {reason}.");
    }
    format!("Not there: {why}.")
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    if crate::xefg::presents() {
        let cap_note = match crate::xefg::capped() {
            Some((req, cap)) => format!(" ({req}x requested; Intel caps XeSS FG at {cap}x on non-Intel GPUs — 3x/4x require Intel Arc)"),
            None => String::new(),
        };
        return match crate::xefg::status() {
            Some((version, shown)) => {
                format!("Intel XeSS {version} {shown}x generates (chosen at startup){cap_note}; these entries count in a run without it.")
            }
            None => format!("Intel XeSS frame generation is on (chosen at startup){cap_note}, waiting for the upscaler's frames; these entries count in a run without it."),
        };
    }
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if ASKED_GENERATOR.load(Relaxed) == 3 {
        return "XeSS frame generation is unavailable. Enable it at startup with libxess_fg.dll and libxell.dll installed.".to_owned();
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return unavailable_status(&why),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return "Needs the layer's upscaler (DLSS or FSR) on.".to_owned();
    }
    let count = asked.min(most);
    let active = (running(), generated_each()) == (Some(generator), count);
    if generator == Generator::Dlss {
        return dlss_status(asked, most, active.then(|| SL_PRESENTS.load(Relaxed)));
    }
    let mut said = if active {
        format!("FSR generates {count} to each frame ({}x), by {}.", count + 1, fsr_version())
    } else {
        format!("{}: taken at the title's next present.", generator.name())
    };
    if asked > most {
        said.push_str(&format!(" Its most is {}x.", most + 1));
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
/// For XeSS, 0 (FSR's, which turns the layer's generation off): that is
/// Intel's swap chain (`crate::xefg`), taken at startup, and the layer's
/// own generators never stand in for it.
fn wanted() -> (Generator, u32) {
    if ASKED_GENERATOR.load(Relaxed) == 3 {
        return (Generator::Fsr, 0);
    }
    let generator = chosen();
    match OFFERED[generator.index()].get() {
        Some(Ok(most)) if can(generator) => (generator, asked().min(most_now(generator, *most))),
        _ => (generator, 0),
    }
}

/// Whether DLSS Frame Generation through Streamline is currently requested.
pub(crate) fn dlss_wanted() -> bool {
    asked() != 0 && !crate::xefg::on() && {
        let (generator, count) = wanted();
        generator == Generator::Dlss && count != 0
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`], under the lock of [`PRESENTING`], which holds a presenting
/// side exactly while they are not 0.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::BOTH.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

/// Whether AMD FSR frame generation is currently generating frames (used by `frame::even_pacing`).
pub(crate) fn fsr_generating() -> bool {
    running() == Some(Generator::Fsr) && generated_each() != 0
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: Streamline, set up when the host device was made, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::BOTH {
        let found = OFFERED[generator.index()]
            .get_or_init(|| match generator {
                Generator::Dlss => available_dlss(),
                Generator::Fsr => available_fsr(),
            })
            .clone();
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames DLSS generates to one of the title's, or why it is not
/// there: Streamline with its frame generation, which it loads only on a
/// card and driver that support it.
fn available_dlss() -> Result<u32, String> {
    if !crate::streamline::active() {
        return Err(crate::streamline::status().unwrap_or_else(|| "Streamline is not set up".to_owned()));
    }
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    // The MFG Unlocker generates up to 4x whatever Streamline reports (#198).
    if crate::streamline::mfg_unlocker_loaded() {
        return Ok(3);
    }
    // One until Streamline says more ([`DLSS_MOST`]).
    Ok(crate::streamline::dlssg_state().map_or(1, |(_, _, most)| most.clamp(1, MOST_GENERATED)))
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
fn available_fsr() -> Result<u32, String> {
    crate::ffx::prepare().map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> = crate::ffx::versions(crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    made_for: [D3D12_RESOURCE_DESC; 2],
    last_used: AtomicU64,
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
    consumed: crate::framewarp::ConsumedInput,
    // An NR activation and its dispatch. Zero means NR was inactive.
    serial: u64,
    nr_epoch: u64,
}

/// A slot with no references outside the pool is safe to write again.
/// Sized with headroom for record-ahead lists, submitted inputs, and pacer/SL holds.
const COPY_SLOTS: usize = 12;
/// Presents an unused input-copy pair may sit idle before eviction.
const COPY_IDLE_FRAMES: u64 = 120;
/// Maximum finished command allocators retained in [`Presenting::lists`].
const MAX_IDLE_LISTS: usize = 6;
/// Consecutive frames before retiring idle Streamline side targets (`SL_STRETCHED`, `SL_SIDE.pictures`).
const SL_IDLE_EVICT_FRAMES: u32 = 120;
static PRESENT_TICK: AtomicU64 = AtomicU64::new(0);
static COPIES: Mutex<Vec<Arc<InputCopies>>> = Mutex::new(Vec::new());
static COPIES_ANY: AtomicBool = AtomicBool::new(false);

pub(crate) enum OverlayQueue {
    Host,
    Fsr(u64),
    Sl(u64),
}

static FSR_OVERLAY_SENT: AtomicU64 = AtomicU64::new(0);
static FSR_OVERLAY_DONE: AtomicU64 = AtomicU64::new(0);
static SL_OVERLAY_SENT: AtomicU64 = AtomicU64::new(0);
static SL_OVERLAY_DONE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static OVERLAY_QUEUE: std::cell::Cell<Option<(bool, u64)>> = const { std::cell::Cell::new(None) };
}

struct OverlayQueueScope(Option<(bool, u64)>);

impl OverlayQueueScope {
    fn enter(is_sl: bool, next_mark: u64) -> Self {
        Self(OVERLAY_QUEUE.with(|q| q.replace(Some((is_sl, next_mark)))))
    }
}

impl Drop for OverlayQueueScope {
    fn drop(&mut self) {
        OVERLAY_QUEUE.with(|q| q.set(self.0));
    }
}

pub(crate) fn overlay_queue_mark() -> OverlayQueue {
    match OVERLAY_QUEUE.with(std::cell::Cell::get) {
        Some((false, next)) => OverlayQueue::Fsr(next),
        Some((true, next)) => OverlayQueue::Sl(next),
        None => OverlayQueue::Host,
    }
}

pub(crate) fn overlay_done_marks() -> (u64, u64) {
    (
        FSR_OVERLAY_DONE.load(std::sync::atomic::Ordering::Acquire),
        SL_OVERLAY_DONE.load(std::sync::atomic::Ordering::Acquire),
    )
}

fn should_keep_copy(refs: usize, last_used: u64, now: u64, max_idle: u64) -> bool {
    refs > 1 || now.saturating_sub(last_used) < max_idle
}

fn trim_idle_copies(now: u64, max_idle: u64) {
    if !COPIES_ANY.load(Relaxed) {
        return;
    }
    let mut pool = held(&COPIES);
    pool.retain(|copies| should_keep_copy(Arc::strong_count(copies), copies.last_used.load(Relaxed), now, max_idle));
    if pool.len() * 2 < pool.capacity() {
        pool.shrink_to_fit();
    }
    COPIES_ANY.store(!pool.is_empty(), Relaxed);
}

fn trim_idle_lists<T>(lists: &mut Vec<T>, finished: u64, sent_of: impl Fn(&T) -> u64, max_lists: usize) {
    if finished == u64::MAX || lists.len() <= max_lists {
        return;
    }
    let mut drop_budget = lists.len() - max_lists;
    let mut i = lists.len();
    while i > 0 && drop_budget > 0 {
        i -= 1;
        if sent_of(&lists[i]) <= finished {
            lists.swap_remove(i);
            drop_budget -= 1;
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CopySlot {
    Reuse(usize),
    Replace(usize),
    New,
}

fn copy_slot<T>(pool: &[Arc<T>], fits: impl Fn(&T) -> bool) -> Option<CopySlot> {
    let mut idle = None;
    for (index, copies) in pool.iter().enumerate() {
        if Arc::strong_count(copies) == 1 {
            if fits(copies) {
                return Some(CopySlot::Reuse(index));
            }
            idle = Some(index);
        }
    }
    idle.map(CopySlot::Replace).or_else(|| (pool.len() < COPY_SLOTS).then_some(CopySlot::New))
}

/// Inputs by title list until submission, or `None` if the upscale or
/// the input copy failed.
static PENDING: Mutex<Vec<(usize, Option<Inputs>)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

// The presenter selects exactly one dispatch. NR can peek at that slot
// and FG or warp can consume it without taking the next frame's guides.
static SUBMITTED: Mutex<Option<Option<Inputs>>> = Mutex::new(None);
static QUEUED: Mutex<VecDeque<Option<Inputs>>> = Mutex::new(VecDeque::new());

fn queue_guides<T>(queue: &mut VecDeque<Option<T>>, input: Option<T>, reset: impl Fn(&mut T) -> &mut bool) {
    // Limit pinned depth/vector copies when presentation stalls. A skipped
    // frame invalidates temporal history even if it wasn't a camera cut.
    if queue.len() == 3 {
        queue.pop_front();
        if let Some(Some(next)) = queue.front_mut() {
            *reset(next) = true;
        }
    }
    queue.push_back(input);
}

pub(crate) fn begin_present() {
    let next = held(&QUEUED).pop_front();
    if crate::framewarp::active() {
        if let Some(Some(i)) = &next {
            let view = i.camera.as_ref().filter(|_| !i.reset).and_then(|c| View::of(c, i));
            crate::framewarp::publish_view(view, i.consumed);
        } else {
            crate::framewarp::missed_present();
        }
    }
    *held(&SUBMITTED) = next;
}

fn take_submitted() -> Option<Inputs> {
    let submitted = held(&SUBMITTED).take();
    if matches!(submitted, Some(None)) && crate::framewarp::active() {
        crate::framewarp::missed_present();
    }
    submitted.flatten()
}

/// `None` means no earlier dispatch. A failed copy, like an explicit cut,
/// breaks continuity even if a later dispatch supplies usable resources.
fn carry_reset<T>(
    previous: Option<&mut Option<T>>,
    next: &mut Option<T>,
    reset: impl Fn(&mut T) -> &mut bool,
) {
    if let (Some(prior), Some(input)) = (previous, next) {
        *reset(input) |= prior.as_mut().is_none_or(|earlier| *reset(earlier));
    }
}

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: AtomicU64 = AtomicU64::new(0);
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t)),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Reuses idle copies of the same shape, or makes a pair in a free slot.
/// If all [`COPY_SLOTS`] are held by lists or presents, this frame skips generation.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made_for = [like(depth_desc), like(vectors_desc)];
    let now = PRESENT_TICK.load(Relaxed);
    let mut pool = held(&COPIES);
    let replace = match copy_slot(&pool, |copies| copies.made_for == made_for)? {
        CopySlot::Reuse(index) => {
            pool[index].last_used.store(now, Relaxed);
            return Some(pool[index].clone());
        }
        CopySlot::Replace(index) => Some(index),
        CopySlot::New => None,
    };
    let made = Arc::new(InputCopies {
        depth: texture(&made_for[0], INPUT_REST)?,
        vectors: texture(&made_for[1], INPUT_REST)?,
        made_for,
        last_used: AtomicU64::new(now),
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    if let Some(index) = replace {
        pool[index] = made.clone();
    } else {
        pool.push(made.clone());
    }
    COPIES_ANY.store(true, Relaxed);
    Some(made)
}

fn wants_inputs() -> bool {
    generated_each() != 0 || crate::xefg::presents() || crate::framewarp::wants_inputs() || crate::dlss::nr::epoch() != 0
}

// CopyResource reads every mip, slice and plane. The submitted layout alone
// can be stale at this dispatch, even when it covers the whole texture.
fn guide_transitions(
    [mips, slices, planes]: [u32; 3],
    mut layout_now: impl FnMut(u32) -> Option<u32>,
    mut transition: impl FnMut([u32; 6], u32),
) -> Option<()> {
    for index in 0..mips.checked_mul(slices)?.checked_mul(planes)? {
        let layout = layout_now(index)?;
        if !crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_SOURCE) {
            transition([index, 0, 0, 0, 0, 0], layout);
        }
    }
    Some(())
}

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    if !wants_inputs() {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_copy(d.depth), crate::resource::host_copy(d.vectors)) else {
        missed_upscale(Some(title_list));
        return;
    };
    let Some(copies) = input_copies(&depth.texture, &vectors.texture) else {
        missed_upscale(Some(title_list));
        return;
    };
    use crate::barriers::{ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE, around, holds, record_textures};
    let (mut read, mut restore) = (
        smallvec::SmallVec::<[crate::barriers::Texture; 4]>::new(),
        smallvec::SmallVec::<[crate::barriers::Texture; 4]>::new(),
    );
    let distinct_vectors = (depth.texture != vectors.texture).then_some(&vectors);
    for source in std::iter::once(&depth).chain(distinct_vectors) {
        // HostList::uses manages legacy states for layer-owned resources.
        if source.rest().is_some() {
            continue;
        }
        let result = guide_transitions(source.shape(), |i| list.layout_of_now(source, i), |sub, layout| {
            let [mut to, mut back] = around(&source.texture, sub, layout, ACCESS_COPY_SOURCE);
            if holds(layout, ACCESS_SHADER_RESOURCE) {
                to.access[0] = ACCESS_SHADER_RESOURCE;
                back.access[1] = ACCESS_SHADER_RESOURCE;
            }
            read.push(to);
            restore.push(back);
        });
        if result.is_none() {
            missed_upscale(Some(title_list));
            return;
        }
    }
    list.uses(d.depth, &depth, ACCESS_COPY_SOURCE);
    list.uses(d.vectors, &vectors, ACCESS_COPY_SOURCE);
    list.flush_pending_barriers();
    record_textures(&list.list, &read);
    // SAFETY: both guides are copy-readable here. Every list returns our
    // destinations to their resting state and restores the guides below.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, &depth.texture);
        list.list.CopyResource(&copies.vectors, &vectors.texture);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    record_textures(&list.list, &restore);
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    // COPIED resets at each diagnostics report and cannot identify a frame.
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let nr_epoch = crate::dlss::nr::epoch();
    let serial = if nr_epoch == 0 { 0 } else { SERIAL.fetch_add(1, Relaxed) + 1 };
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
        consumed: crate::framewarp::snapshot_consumed(),
        serial,
        nr_epoch,
    };
    // Publish Frame Warp views on GPU submission (`submitted()`) rather than
    // recording time so record-ahead and abandoned lists never pollute poses.
    let _ = pending_input(title_list, Some(inputs));
}

/// Replace inputs from an earlier dispatch on this list. Clear the
/// submitted slot only if the list itself actually reaches submission.
pub(crate) fn missed_upscale(title_list: Option<This>) {
    if let Some(title_list) = title_list && wants_inputs() {
        pending_input(title_list, None);
    } else if title_list.is_none() && crate::framewarp::active() {
        crate::framewarp::publish_view(None, crate::framewarp::snapshot_consumed());
    }
}

fn pending_input(title_list: This, mut inputs: Option<Inputs>) -> bool {
    // (The list the submission will name: with calls written down, not the
    // title's, `crate::list::thin`.)
    let key = crate::list::submitted_as(title_list) as usize;
    if key == 0 {
        return true;
    }
    let mut pending = held(&PENDING);
    let prior = pending.iter_mut().find(|(k, _)| *k == key).map(|(_, item)| item);
    carry_reset(prior, &mut inputs, |i| &mut i.reset);
    let cut = inputs.as_ref().is_none_or(|i| i.reset);
    record_pending(&mut pending, key, inputs);
    PENDING_ANY.store(true, Relaxed);
    cut
}

fn discard_pending<T>(pending: &mut Vec<(usize, Option<T>)>, key: usize) {
    pending.retain(|(k, _)| *k != key);
}

/// A discarded recording never reaches submitted(). Its pointer can be
/// reused for a list with no upscale at all, including a recycled back list.
pub(crate) fn discard_recording(list: This) {
    if PENDING_ANY.load(Relaxed) {
        let mut pending = held(&PENDING);
        let before = pending.len();
        discard_pending(&mut pending, list as usize);
        if pending.len() < before {
            UNSUBMITTED.fetch_add(1, Relaxed);
        }
        PENDING_ANY.store(!pending.is_empty(), Relaxed);
    }
}

fn record_pending<T>(pending: &mut Vec<(usize, Option<T>)>, key: usize, inputs: Option<T>) {
    // One entry per live recording, removed at submit, list reset or drop.
    // The copy pool limits the GPU resources. Misses still need their list
    // identity, since other recordings can be submitted first or abandoned.
    discard_pending(pending, key);
    pending.push((key, inputs));
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let mut queue = held(&QUEUED);
    submit_pending(&mut pending, lists, |input| {
        queue_guides(&mut queue, input, |i| &mut i.reset);
    });
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

fn submit_pending<T>(pending: &mut Vec<(usize, Option<T>)>, lists: &[This], mut submit: impl FnMut(Option<T>)) {
    for &list in lists {
        if let Some(i) = pending.iter().position(|(k, _)| *k == list as usize) {
            submit(pending.remove(i).1);
        }
    }
}

/// What XeSS frame generation ([`crate::xefg`]) takes of the frame the title presents next.
pub(crate) struct XefgInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) render: [u32; 2],
    pub(crate) vectors: ID3D12Resource,
    pub(crate) vectors_size: [u32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) reset: bool,
    pub(crate) depth_inverted: bool,
    pub(crate) vectors_jittered: bool,
    pub(crate) camera: Option<([[f32; 4]; 4], [[f32; 4]; 4])>,
    /// Keeps the `COPIES` pool slot alive until the command list completes.
    pub(crate) hold: Box<dyn std::any::Any + Send>,
}

/// What neural rendering ([`crate::dlss::nr`]) reads of the frame the title
/// presents next.
pub(crate) struct NrInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) vectors: ID3D12Resource,
    /// The part of the depth texture the frame uses.
    pub(crate) render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    pub(crate) vectors_size: [u32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) reset: bool,
    pub(crate) depth_inverted: bool,
    /// Which dispatch they are of ([`Inputs::serial`]).
    pub(crate) serial: u64,
    /// The share of the copies: kept until the list that names them has
    /// run, or the pool writes them again.
    pub(crate) hold: Box<dyn std::any::Any + Send>,
}

/// The inputs of the last frame submitted, for neural rendering, which
/// runs at the present before any generator or Frame Warp: left where they
/// are, for the generator or warp that takes them at the same present, and
/// taken where none will (so a reset no present took is not counted
/// twice). Our copies rest in [`INPUT_REST`] between lists.
pub(crate) fn peek_for_nr(epoch: u64) -> Option<NrInputs> {
    let taken_later = crate::xefg::presents()
        || wanted().1 != 0
        || generated_each() != 0
        || crate::framewarp::active();
    read_nr(&mut held(&SUBMITTED), taken_later, |i| {
        if i.nr_epoch != epoch {
            return None;
        }
        Some(NrInputs {
            depth: i.copies.depth.clone(),
            vectors: i.copies.vectors.clone(),
            render: i.render,
            vectors_size: i.vectors_size,
            vectors_scale: i.vectors_scale,
            reset: i.reset,
            depth_inverted: i.depth_inverted,
            serial: i.serial,
            hold: Box::new(i.copies.clone()),
        })
    })
}

// Preserve both the input and an explicit miss for a later consumer.
// In particular take_submitted must still notify Frame Warp on a miss.
fn read_nr<T, R>(submitted: &mut Option<Option<T>>, shared: bool, read: impl FnOnce(&T) -> Option<R>) -> Option<R> {
    let result = submitted.as_ref().and_then(Option::as_ref).and_then(read);
    if !shared {
        *submitted = None;
    }
    result
}

pub(crate) fn release_nr_inputs() {
    if !wants_inputs() && wanted().1 == 0 {
        forget_inputs();
        // Other references on recorded or submitted lists still own their
        // resources until the corresponding fences pass.
        let mut pool = held(&COPIES);
        pool.clear();
        pool.shrink_to_fit();
        COPIES_ANY.store(false, Relaxed);
    }
}

/// The inputs of the last frame submitted, taken. Our copies rest in [`INPUT_REST`] between lists.
pub(crate) fn take_for_xefg() -> Option<XefgInputs> {
    let i = take_submitted()?;
    let camera = i
        .camera
        .as_ref()
        .and_then(|c| View::of(c, &i))
        .map(|v| (single(&v.from_world), single(&v.to_clip)));
    Some(XefgInputs {
        depth: i.copies.depth.clone(),
        render: i.render,
        vectors: i.copies.vectors.clone(),
        vectors_size: i.vectors_size,
        vectors_scale: i.vectors_scale,
        jitter: i.jitter,
        reset: i.reset,
        depth_inverted: i.depth_inverted,
        vectors_jittered: i.vectors_jittered,
        camera,
        hold: Box::new(i.copies),
    })
}

/// Takes the submitted upscaler depth + camera inputs for Reflex 2 Frame Warp
/// when frame generation is not consuming them.
pub(crate) fn take_for_framewarp() -> Option<crate::framewarp::WarpFrameInputs> {
    let i = take_submitted()?;
    let view = i.camera.as_ref().and_then(|c| View::of(c, &i))?;
    Some(crate::framewarp::WarpFrameInputs {
        depth: i.copies.depth.clone(),
        depth_size: i.render,
        depth_inverted: i.depth_inverted,
        reset: i.reset,
        view,
        consumed: i.consumed,
        hold: Box::new(i.copies),
    })
}

/// Warped HUDless texture produced inside `streamline_frame` when Frame Warp is
/// active alongside DLSS FG / MFG-Unlocker, consumed immediately by `host::present`
/// so Streamline's `HUDLessColor` tag and the swapchain backbuffer stay identical.
static SL_WARPED: Mutex<Option<ID3D12Resource>> = Mutex::new(None);

pub(crate) fn take_streamline_warped() -> Option<ID3D12Resource> {
    held(&SL_WARPED).take()
}

/// Unified UI surface (title `over` planes + NeoVI `overlay` panels) composed
/// inside `streamline_frame` and tagged to Streamline DLSS-G, consumed by
/// `host::present` so the swapchain backbuffer blends the exact same UI once.
static SL_UI: Mutex<Option<Arc<crate::ui_surface::Surface>>> = Mutex::new(None);

pub(crate) fn take_streamline_ui() -> Option<Arc<crate::ui_surface::Surface>> {
    held(&SL_UI).take()
}

/// The state our input copies rest in between lists.
pub(crate) const XEFG_INPUT_STATE: D3D12_RESOURCE_STATES = INPUT_REST;

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
pub(crate) struct View {
    /// Camera space to the world, and back.
    pub(crate) to_world: M4,
    pub(crate) from_world: M4,
    /// Camera space to clip space without jitter, and back.
    pub(crate) to_clip: M4,
    pub(crate) from_clip: M4,
    pub(crate) near: f32,
    pub(crate) far: f32,
    /// Radians.
    pub(crate) fov: f32,
    pub(crate) aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        // Check raw values first: min/max hide NaN, and relative tolerance accepts inf <= inf (larpcity-neo 183675df).
        if !(inputs.planes[0].is_finite() && inputs.planes[1].is_finite() && inputs.fov.is_finite()) {
            return None;
        }
        let (least, most) = (f64::from(inputs.planes[0].min(inputs.planes[1])), f64::from(inputs.planes[0].max(inputs.planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(inputs.fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if inputs.depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    pub(crate) fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    // On a reset both transforms must use the current camera, even if a
    // previous present left a view behind (vaststudios #672, e52c97c1).
    fn set_history(&self, constants: &mut crate::streamline::Constants, earlier: Option<&View>, reset: bool) -> bool {
        let previous = earlier.filter(|_| !reset);
        let before = previous.unwrap_or(self);
        constants.clip_to_prev_clip = single(&self.clip_to_clip_of(before));
        constants.prev_clip_to_clip = single(&before.clip_to_clip_of(self));
        constants.reset = u8::from(previous.is_none());
        previous.is_none()
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, and our fence's value behind its
/// last run.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// What FSR's context is made for: one is made again when any of it
/// changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]).
    flags: u32,
}

/// FSR's context, AMD's runtime's, and what it was made for.
struct Feature {
    context: crate::fsrfg::Context,
    made_for: Made,
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    overlay_base: u64,
    is_sl: bool,
    lists: Vec<OwnList>,
    pictures: Option<Arc<Pictures>>,
    /// Batched UI surface for the latest FSR frame when multiple title planes
    /// are composed into one surface under HDR10.
    over_ui: Option<Arc<crate::ui_surface::Surface>>,
    /// Consecutive FSR frames without batched multi-plane HDR10 UI.
    over_ui_idle: u32,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    warp_field: Option<crate::framewarp::field::Field>,
    field_refused: bool,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// The pictures still to show of the title's last frame, with their times.
    waiting: VecDeque<(Instant, Shown)>,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    interval: Duration,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents.
    step: Duration,
    failures: u32,
    /// The first generated picture of the title's last frame until the GPU has
    /// made it (`fence` value, title present time). Waiting pictures shift by
    /// the generation time (capped by [`anchor_wait_cap`]) so frames stay evenly
    /// spaced instead of alternating short/long gaps (ba5dd55c + 01a17c45).
    anchor: Option<(u64, Instant)>,
    /// Next measured step snaps `interval` directly instead of smoothing from an
    /// earlier display's refresh cadence.
    reseed_interval: bool,
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Serializes DXGI back-buffer acquisition through `Present()` across the
/// presenting thread and [`pacer`] without holding [`PRESENTING`] across a
/// blocking VSync `Present(1, 0)`. Always acquired strictly BEFORE [`PRESENTING`].
static SWAP_PRESENT: Mutex<()> = Mutex::new(());

/// Told when [`Presenting::waiting`] gains a picture.
static WAITING: Condvar = Condvar::new();

/// Owned auto-reset Win32 event for event-driven GPU fence waits in [`pacer`].
struct WinEvent(windows::Win32::Foundation::HANDLE);

// SAFETY: Win32 event handles are thread-safe kernel objects.
unsafe impl Send for WinEvent {}
unsafe impl Sync for WinEvent {}

impl WinEvent {
    fn new() -> Option<Self> {
        // SAFETY: plain unnamed auto-reset event creation.
        unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }
            .ok()
            .map(Self)
    }

    fn set(&self) {
        // SAFETY: live event handle owned by `self`.
        let _ = unsafe { windows::Win32::System::Threading::SetEvent(self.0) };
    }

    fn reset(&self) {
        // SAFETY: live event handle owned by `self`.
        let _ = unsafe { windows::Win32::System::Threading::ResetEvent(self.0) };
    }

    fn handle(&self) -> windows::Win32::Foundation::HANDLE {
        self.0
    }
}

impl Drop for WinEvent {
    fn drop(&mut self) {
        // SAFETY: handle owned exclusively by `self`.
        let _ = unsafe { windows::Win32::Foundation::CloseHandle(self.0) };
    }
}

static PACE_WAKE: OnceLock<Option<WinEvent>> = OnceLock::new();

fn pace_wake_event() -> Option<&'static WinEvent> {
    PACE_WAKE.get_or_init(WinEvent::new).as_ref()
}

fn wake_pacer() {
    WAITING.notify_one();
    if let Some(ev) = pace_wake_event() {
        ev.set();
    }
}

impl Presenting {
    fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT), is_sl: bool) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        let overlay_base = if is_sl {
            SL_OVERLAY_SENT.load(Relaxed)
        } else {
            FSR_OVERLAY_SENT.load(Relaxed)
        };
        Some(Presenting {
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            overlay_base,
            is_sl,
            lists: Vec::new(),
            pictures: None,
            over_ui: None,
            over_ui_idle: 0,
            feature: None,
            refused: None,
            warp_field: None,
            field_refused: false,
            retiring: Vec::new(),
            waiting: VecDeque::new(),
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            anchor: None,
            reseed_interval: false,
        })
    }

    fn reap(&mut self) -> u64 {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        // On DXGI_ERROR_DEVICE_REMOVED D3D12 returns u64::MAX; never treat
        // in-flight resources as completed or recycle active allocators.
        if finished == u64::MAX {
            return u64::MAX;
        }
        self.retiring.retain(|(value, _)| *value > finished);
        let done_atomic = if self.is_sl { &SL_OVERLAY_DONE } else { &FSR_OVERLAY_DONE };
        done_atomic.fetch_max(self.overlay_base.saturating_add(finished), std::sync::atomic::Ordering::Release);
        trim_idle_lists(&mut self.lists, finished, |l| l.sent, MAX_IDLE_LISTS);
        finished
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run.
    fn run(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        let finished = self.reap();
        if finished == u64::MAX {
            return false;
        }
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList { allocator, list, sent: 0 })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        let next_mark = self.overlay_base.saturating_add(self.sent.saturating_add(1));
        let _overlay_scope = OverlayQueueScope::enter(self.is_sl, next_mark);
        // SAFETY: the list's last run has finished and `record` records into an open list.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()
            })()
        };
        drop(_overlay_scope);
        if let Err(error) = recorded {
            crate::framewarp::clear_pending_matrix();
            tracing::warn!(%error, "frame generation: a list of ours did not record");
            return false;
        }
        // Late-latch Reflex 2 `Latewarp.MatrixBuffer` right before submission.
        crate::framewarp::refresh_pending_matrix();
        // The queue may have accepted the list before signaling failed.
        // Its resources cannot be reclaimed without a completion fence.
        if let Err(error) = host.run_own_over_picture(&own.list, &self.fence, self.sent + 1) {
            crate::host::fail(format_args!("frame generation: a submitted list could not be tracked ({error})"));
        }
        self.sent += 1;
        own.sent = self.sent;
        let sent_atomic = if self.is_sl { &SL_OVERLAY_SENT } else { &FSR_OVERLAY_SENT };
        sent_atomic.fetch_max(self.overlay_base.saturating_add(self.sent), Relaxed);
        true
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// Records and submits one of our pictures into the swap chain's current
    /// buffer (with title UI planes and NeoVI overlay composited on top),
    /// returning a cloned swap-chain handle so the caller can invoke `Present`
    /// after releasing [`PRESENTING`].
    fn prepare_show(&mut self, host: &Host, shown: Shown) -> Option<IDXGISwapChain3> {
        let pictures = self.pictures.clone()?;
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return None };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size;
        let over_ui = self.over_ui.clone();
        let single_ui: Option<(&ID3D12Resource, DXGI_FORMAT)> = if let Some(ref ui) = over_ui {
            Some((&ui.color_alpha, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB))
        } else if pictures.over.len() == 1 {
            Some((&pictures.over[0].0, pictures.over[0].1))
        } else {
            None
        };
        let can_skip_copy = whole
            && crate::planes::uses_hdr_backdrop(format, true)
            && single_ui.is_some()
            && over_ui.as_ref().is_none_or(|ui| ui.size == size);
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let mut plane_leases = Vec::new();
        let ran = self.run(host, |list| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest (`source` rests in
            // PICTURE_REST = COPY_SOURCE | PIXEL_SHADER_RESOURCE).
            unsafe {
                if whole && !can_skip_copy {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || single_ui.is_some() || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        if let Some(lease) = crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false) {
                            plane_leases.push(lease);
                        }
                    }
                    if can_skip_copy && let Some((plane, viewed)) = single_ui {
                        if let Some(lease) = crate::planes::record_with_backdrop(
                            host,
                            list,
                            &back,
                            size,
                            format,
                            plane,
                            viewed,
                            true,
                            Some((source, format)),
                        ) {
                            plane_leases.push(lease);
                        } else {
                            // Never leave `back` unwritten if the HDR draw declined.
                            to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                            list.CopyResource(&back, source);
                        }
                    } else if let Some(ref ui) = over_ui {
                        if let Some(lease) = crate::planes::record(
                            host,
                            list,
                            &back,
                            size,
                            format,
                            &ui.color_alpha,
                            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                            true,
                        ) {
                            plane_leases.push(lease);
                        }
                    } else {
                        for (plane, viewed) in &pictures.over {
                            if let Some(lease) = crate::planes::record(host, list, &back, size, format, plane, *viewed, true) {
                                plane_leases.push(lease);
                            }
                        }
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        });
        if let Some(ui) = over_ui {
            self.retire(Box::new(ui));
        }
        if !plane_leases.is_empty() {
            self.retire(Box::new(plane_leases));
        }
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        ran.then(|| self.swap_chain.clone())
    }

    /// Drains queued waiting frames: drops generated frames and returns
    /// whether the kept title frame still needs to be shown.
    fn take_catch_up(&mut self) -> bool {
        self.anchor = None;
        let waiting = std::mem::take(&mut self.waiting);
        let mut show_kept = false;
        for (_, shown) in waiting {
            match shown {
                Shown::Generated(_) => {
                    DROPPED.fetch_add(1, Relaxed);
                }
                Shown::Kept => {
                    LATE.fetch_add(1, Relaxed);
                    show_kept = true;
                }
            }
        }
        show_kept
    }

    /// Waits until every list of ours has run (bounded: a removed device
    /// never signals).
    fn wait(&self) {
        // SAFETY: our fence; fast-path return when already completed or removed.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX || done >= self.sent {
            return;
        }
        if let Some(ev) = WinEvent::new() {
            // SAFETY: our fence and an owned auto-reset Win32 event handle.
            if unsafe { self.fence.SetEventOnCompletion(self.sent, ev.handle()) }.is_ok() {
                // SAFETY: bounded 2 s wait on `ev`, which outlives the call.
                let _ = unsafe {
                    windows::Win32::System::Threading::WaitForSingleObject(ev.handle(), 2_000)
                };
                return;
            }
        }
        let until = Instant::now() + Duration::from_secs(2);
        while Instant::now() < until {
            // SAFETY: our fence.
            let done = unsafe { self.fence.GetCompletedValue() };
            if done == u64::MAX || done >= self.sent {
                break;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, and our copies for the planes `over` it.
    fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT, count: usize, over: &[Over]) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        if let Some(p) = self.pictures.as_ref().filter(|p| {
            p.made_for == key && p.generated.len() == count && over_matches(p, over)
        }) {
            return Some(p.clone());
        }
        let (over, over_for) = if over.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            make_over_copies(over)?
        };
        let (kept, generated) = match self.pictures.as_ref().filter(|p| p.made_for == key && p.generated.len() == count) {
            Some(p) => (p.kept.clone(), p.generated.clone()),
            None => {
                let desc = picture_desc(size, format);
                let kept = texture(&desc, PICTURE_REST)?;
                let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
                (kept, generated)
            }
        };
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

fn over_matches(pictures: &Pictures, over: &[Over]) -> bool {
    pictures.over_for.len() == over.len()
        && pictures.over_for.iter().zip(over).all(|(known, plane)| *known == describe(&plane.0.texture).1)
}

fn make_over_copies(over: &[Over]) -> Option<(Vec<(ID3D12Resource, DXGI_FORMAT)>, Vec<(u64, u32, i32)>)> {
    let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
    // As the title's, less what only its own use needs: a copy is
    // written by copies and read by the draw.
    let copies = over_descs
        .into_iter()
        .zip(over)
        .map(|(mut desc, plane)| {
            desc.Alignment = 0;
            desc.Flags = D3D12_RESOURCE_FLAG_NONE;
            Some((texture(&desc, OVER_REST)?, plane.1))
        })
        .collect::<Option<Vec<_>>>()?;
    Some((copies, over_for))
}

/// Makes FSR's context for `made`.
fn make_feature(made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the context takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let context = crate::fsrfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render, made.flags);
    memory("right after the frame generation feature is made");
    let context = match context {
        Ok(context) => context,
        Err(why) => {
            tracing::error!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                "FSR frame generation: {why}; the title's frames are presented as they are"
            );
            return None;
        }
    };
    FEATURES.fetch_add(1, Relaxed);
    *held(&FSR_RUNS) = Some(context.provider.clone());
    tracing::info!(
        picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
        render = format_args!("{}x{}", render[0], render[1]),
        flags = format_args!("{:#x}", made.flags),
        version = %context.provider,
        card_memory_mb = context.memory / (1 << 20),
        "FSR frame generation: context made"
    );
    Some(Feature { context, made_for: made })
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
fn give_up(generator: Generator, why: std::fmt::Arguments) {
    if GAVE_UP[generator.index()].set(why.to_string()).is_ok() {
        let after = if ASKED_GENERATOR.load(Relaxed) == 0 {
            "the other generator takes over where it can"
        } else {
            "the title's frames are presented as they are"
        };
        tracing::error!("{} frame generation is off for the rest of the run: {why}; {after}", generator.name());
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    // Changing generators must not discard queued NR, XeSS FG, or shared warp guides.
    if crate::dlss::nr::epoch() != 0 || crate::framewarp::wants_inputs() || crate::xefg::presents() {
        return;
    }
    {
        let mut pending = held(&PENDING);
        pending.clear();
        PENDING_ANY.store(false, Relaxed);
        held(&QUEUED).clear();
        *held(&SUBMITTED) = None;
    }
    let mut pool = held(&COPIES);
    pool.retain(|copies| Arc::strong_count(copies) > 1);
    if pool.is_empty() {
        pool.shrink_to_fit();
    }
    COPIES_ANY.store(!pool.is_empty(), Relaxed);
}

/// Releases stopped FSR state only after its last submitted list finishes.
/// Returns `true` when stopped state was released.
fn drop_finished(presenting: &mut Option<Presenting>) -> bool {
    let done = presenting.as_mut().is_some_and(|p| {
        let finished = p.reap();
        finished != u64::MAX && finished >= p.sent
    });
    if done {
        *presenting = None;
    }
    done
}

/// Reclaims idle input copies once both presenting sides are gone and no
/// consumer (`dlssfg`, `xefg`, `framewarp`, or `dlss::nr`) wants inputs.
/// Must be called with neither [`PRESENTING`] nor [`SL_SIDE`] held.
fn forget_inputs_if_idle() {
    if wants_inputs() || wanted().1 != 0 {
        return;
    }
    if !COPIES_ANY.load(Relaxed) && !PENDING_ANY.load(Relaxed) {
        return;
    }
    if held(&PRESENTING).is_some() || held(&SL_SIDE).is_some() {
        return;
    }
    if !wants_inputs() && wanted().1 == 0 {
        forget_inputs();
    }
}

fn present_swap_chain(swap_chain: &IDXGISwapChain3) {
    let _zone = larp_tracy::zone!("frame generation: swap chain Present");
    let (sync_interval, flags) = crate::host::present_params();
    // SAFETY: our swap chain, whose current buffer a list on the queue writes.
    crate::host::presented(unsafe { swap_chain.Present(sync_interval, flags) });
    PRESENTED.fetch_add(1, Relaxed);
}

/// Shows one of our pictures without holding [`PRESENTING`] across `Present()`.
/// Must be called with neither [`SWAP_PRESENT`] nor [`PRESENTING`] held.
fn show_unlocked(host: &Host, shown: Shown) {
    show_with_markers(host, shown, None);
}

fn show_with_markers(host: &Host, shown: Shown, reflex: Option<&mut crate::reflex::SubmissionEnd>) {
    let _present_guard = held(&SWAP_PRESENT);
    let swap_chain = {
        let mut presenting = held(&PRESENTING);
        presenting.as_mut().and_then(|p| p.prepare_show(host, shown))
    };
    if let Some(sc) = swap_chain {
        if let Some(reflex) = reflex {
            reflex.mark_submitted();
            reflex.present(|| present_swap_chain(&sc));
        } else {
            present_swap_chain(&sc);
        }
    }
}

/// Catches up any pending FSR kept frame without holding [`PRESENTING`] across `Present()`.
fn catch_up_unlocked(host: &Host) {
    let show_kept = {
        let mut presenting = held(&PRESENTING);
        presenting.as_mut().is_some_and(Presenting::take_catch_up)
    };
    if show_kept {
        show_unlocked(host, Shown::Kept);
    }
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
///
/// Caller must call [`catch_up_unlocked`] before acquiring `presenting` if
/// turning FSR off.
fn switch(
    presenting: &mut Option<Presenting>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> u32 {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return current;
    }
    if wanted == 0 {
        if drop_finished(presenting) {
            crate::ui_surface::clear_idle();
        }
        forget_inputs();
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        wake_pacer();
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return 0;
    }
    match presenting {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            let Some(made) = Presenting::new(host, swap_chain, window, false) else {
                give_up(generator, format_args!("no fence"));
                return 0;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    wanted
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
    reflex: &mut crate::reflex::SubmissionEnd,
) -> bool {
    if crate::xefg::presents() {
        // Intel's swap chain generates (`crate::xefg`): one generator at a time.
        return false;
    }
    let tick = PRESENT_TICK.fetch_add(1, Relaxed) + 1;
    let target = wanted();
    // DLSS: Streamline generates, presents and paces.
    if target.0 == Generator::Dlss {
        if running() == Some(Generator::Fsr) {
            catch_up_unlocked(host);
            let mut presenting = held(&PRESENTING);
            switch(&mut presenting, host, swap_chain, (window, format), (Generator::Fsr, 0));
        } else {
            let dropped = {
                let mut presenting = held(&PRESENTING);
                drop_finished(&mut presenting)
            };
            if dropped {
                crate::ui_surface::clear_idle();
            }
        }
        return streamline_frame(host, swap_chain, shown, over, size, window, format, plain, target.1);
    }
    // FSR, shown by the layer; Streamline's goes off first.
    if SL_EACH.load(Relaxed) != 0 {
        streamline_off();
    } else if crate::streamline::active() {
        let dropped = drop_finished(&mut held(&SL_SIDE));
        if dropped {
            crate::ui_surface::clear_idle();
        }
    }
    if target.1 == 0 && generated_each() == 0 {
        let dropped = {
            let mut presenting = held(&PRESENTING);
            drop_finished(&mut presenting)
        };
        if dropped {
            crate::ui_surface::clear_idle();
        }
        trim_idle_copies(tick, COPY_IDLE_FRAMES);
        forget_inputs_if_idle();
        return false;
    }
    // Drain any waiting kept frame before taking `PRESENTING` so `Present()`
    // never runs while `PRESENTING` is locked.
    catch_up_unlocked(host);
    let mut presenting = held(&PRESENTING);
    let _zone = larp_tracy::zone!("frame generation: present");
    let each = switch(&mut presenting, host, swap_chain, (window, format), target);
    if each == 0 {
        return false;
    }
    let generator = target.0;
    let Some(p) = presenting.as_mut() else { return false };
    if p.swap_chain != *swap_chain {
        p.swap_chain = swap_chain.clone();
    }
    // Even a present with no captured inputs must free finished slots.
    p.reap();
    trim_idle_copies(tick, COPY_IDLE_FRAMES);
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let inputs = take_submitted();
    static FSR_DISPLAY_EPOCH: AtomicU64 = AtomicU64::new(0);
    let sync_epoch = DISPLAY_SYNC_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    if FSR_DISPLAY_EPOCH.swap(sync_epoch, Relaxed) != sync_epoch {
        p.anew = true;
        p.earlier = None;
        p.last = None;
        p.anchor = None;
        p.reseed_interval = true;
        if let Some(display_interval) = display_frame_interval(DISPLAY_REFRESH_HZ.load(Relaxed)) {
            p.interval = clamp_step(display_interval);
        }
    }
    if crate::host::display_transitioning() {
        let _ = p.take_catch_up();
        p.last = None;
        p.reseed_interval = true;
        p.anew = true;
        p.earlier = None;
        STEPPED_ASIDE.fetch_add(1, Relaxed);
        return false;
    }
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        let (next_interval, reset_anew) =
            update_frame_interval(p.interval, p.step, &mut p.reseed_interval);
        p.interval = next_interval;
        if reset_anew {
            p.anew = true;
        }
    }
    // Why this frame is presented as it is, if it is.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        counter.fetch_add(1, Relaxed);
        p.anew = true;
        p.earlier = None;
        false
    };
    if plain {
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else { return aside(p, &NO_INPUTS) };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        picture,
        render: inputs.render,
        flags: crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format),
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    let batch_over = crate::planes::uses_hdr_backdrop(format, true) && over.len() > 1;
    if batch_over {
        p.over_ui_idle = 0;
    } else {
        p.over_ui_idle = p.over_ui_idle.saturating_add(1);
        if p.over_ui_idle == SL_IDLE_EVICT_FRAMES {
            crate::ui_surface::clear_idle();
        }
    }
    let reuse_fallback_over = batch_over
        && p.over_ui.is_none()
        && p.pictures.as_ref().is_some_and(|pics| over_matches(pics, over));
    let initial_over: &[Over] = if batch_over && !reuse_fallback_over { &[] } else { over };
    let Some(pictures) = p.pictures_for(size, format, each as usize, initial_over) else {
        give_up(generator, format_args!("no textures for the generated frames"));
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let mut feature = p.feature.clone().filter(|f| f.made_for == wanted);
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = clamp_step(p.step).as_secs_f32() * 1000.0;
    let mut composed_over: Option<crate::ui_surface::Composed> = None;
    let mut fallback_pictures: Option<Arc<Pictures>> = None;
    let ran = p.run(host, |list| {
        if feature.is_none() {
            made = Some(make_feature(wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        // SAFETY: an open list of ours; the title's textures, read where
        // the layouts they have hold a copy's read or bracketed to where
        // one does (`crate::barriers::bracket`); our pictures and copies in
        // their states of rest, which they are left in.
        unsafe {
            let (shown_read, shown_unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            crate::barriers::record_textures(list, &shown_read);
            list.ResourceBarrier(&[transition(&pictures.kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(&pictures.kept, &shown.texture);
            crate::barriers::record_textures(list, &shown_unread);
            let over_access = if batch_over {
                crate::barriers::ACCESS_SHADER_RESOURCE
            } else {
                crate::barriers::ACCESS_COPY_SOURCE
            };
            let mut over_read = Vec::new();
            let mut over_unread = Vec::new();
            for plane in over {
                let (there, from) = crate::barriers::bracket(plane.0, over_access);
                over_read.extend(there);
                over_unread.extend(from);
            }
            crate::barriers::record_textures(list, &over_read);
            if batch_over {
                composed_over = crate::ui_surface::compose(host, list, window, over, false, false);
                crate::barriers::record_textures(list, &over_unread);
                if composed_over.is_none() {
                    let fallback_targets = if over_matches(&pictures, over) {
                        Some(&pictures.over)
                    } else if let Some((copies, over_for)) = make_over_copies(over) {
                        let fb = Arc::new(Pictures {
                            kept: pictures.kept.clone(),
                            generated: pictures.generated.clone(),
                            over: copies,
                            made_for: pictures.made_for,
                            over_for,
                        });
                        fallback_pictures = Some(fb);
                        fallback_pictures.as_ref().map(|fb| &fb.over)
                    } else {
                        None
                    };
                    if let Some(targets) = fallback_targets {
                        let mut copy_read = Vec::new();
                        let mut copy_unread = Vec::new();
                        for plane in over {
                            let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                            copy_read.extend(there);
                            copy_unread.extend(from);
                        }
                        crate::barriers::record_textures(list, &copy_read);
                        for ((ours, _), plane) in targets.iter().zip(over) {
                            list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                            list.CopyResource(ours, &plane.0.texture);
                            list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
                        }
                        crate::barriers::record_textures(list, &copy_unread);
                    }
                }
            } else {
                for ((ours, _), plane) in pictures.over.iter().zip(over) {
                    list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    list.CopyResource(ours, &plane.0.texture);
                    list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
                }
                crate::barriers::record_textures(list, &over_unread);
            }
            list.ResourceBarrier(&[transition(
                &pictures.kept,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            if let Some(feature) = &feature {
                let to_write: smallvec::SmallVec<[_; FSR_MOST as usize]> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                    .collect();
                list.ResourceBarrier(&to_write);
                let [right, up, forward, position] = view.axes();
                let frame = crate::fsrfg::Frame {
                    swap_chain,
                    depth: &inputs.copies.depth,
                    vectors: &inputs.copies.vectors,
                    picture: &pictures.kept,
                    output: &pictures.generated[0],
                    size,
                    format,
                    render: inputs.render,
                    jitter: inputs.jitter,
                    vectors_scale: inputs.vectors_scale,
                    planes: inputs.planes,
                    fov: inputs.fov,
                    frame_ms,
                    reset,
                    position,
                    up,
                    right,
                    forward,
                };
                failure = feature.context.generate(list, &frame).err();
                let to_show: smallvec::SmallVec<[_; FSR_MOST as usize]> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST))
                    .collect();
                list.ResourceBarrier(&to_show);
            }
            list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, PICTURE_REST)]);
        }
    });
    // What the list names, until it has run (including title textures and UI
    // planes, since `Presenting::fence` is independent of `host::retire`).
    let next_over_ui = composed_over.as_ref().map(|c| c.surface.clone());
    p.retire(Box::new((
        pictures.clone(),
        fallback_pictures.clone(),
        inputs.copies.clone(),
        feature.clone(),
        composed_over.map(|c| c.hold),
    )));
    p.retire(Box::new(shown.texture.clone()));
    for plane in over {
        p.retire(Box::new(plane.0.texture.clone()));
    }
    match made {
        Some(Some(new)) => {
            if let Some(old) = p.feature.replace(new) {
                p.retire(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(generator, format_args!("a list of ours did not run"));
        return aside(p, failed);
    }
    if let Some(fb) = fallback_pictures
        && let Some(old) = p.pictures.replace(fb)
    {
        p.retire(Box::new(old));
    }
    if let Some(old) = p.over_ui.take() {
        p.retire(Box::new(old));
    }
    p.over_ui = next_over_ui;
    if feature.is_none() || failure.is_some() {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if p.failures >= FAILURES_TO_GIVE_UP {
                give_up(generator, format_args!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}"));
            }
        }
        // The title's picture is in ours: shown from there, once.
        p.anew = true;
        p.earlier = None;
        drop(presenting);
        show_with_markers(host, Shown::Kept, Some(reflex));
        return true;
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    // The first generated frame now (without holding PRESENTING across Present);
    // the others and the title's own at even steps of its frame time.
    let interval = p.interval;
    let sent_at = Instant::now();
    drop(presenting);
    show_with_markers(host, Shown::Generated(0), Some(reflex));
    {
        let mut presenting = held(&PRESENTING);
        if let Some(p) = presenting.as_mut() {
            p.anchor = pace_from_made().then_some((p.sent, sent_at));
            let step = interval / (each + 1);
            for k in 1..each {
                p.waiting.push_back((sent_at + step * k, Shown::Generated(k as usize)));
            }
            p.waiting.push_back((sent_at + step * each, Shown::Kept));
            wake_pacer();
        }
    }
    true
}

/// DLSS, through Streamline: the frames generated to each of the title's
/// as last given to it (0: off); the camera of the last frame given to
/// DLSS-G; our lists (and the HUD-less picture) for the tags, which are not
/// shown by us and start no pacer.
static SL_EACH: AtomicU32 = AtomicU32::new(0);
static SL_EARLIER: Mutex<Option<View>> = Mutex::new(None);
static SL_SIDE: Mutex<Option<Presenting>> = Mutex::new(None);
static DISPLAY_SYNC_EPOCH: AtomicU64 = AtomicU64::new(0);
static DISPLAY_REFRESH_HZ: AtomicU32 = AtomicU32::new(0);
static DISPLAY_CHANGE_RELEASED: AtomicBool = AtomicBool::new(false);

/// Records a settled monitor, bounds, or refresh-rate change so both
/// Streamline DLSS-G and the layer's FSR frame pacer re-sync on the next
/// present. `dlssg_released` is `true` when the caller already released
/// Streamline DLSS-G on this frame before calling `SetColorSpace1`.
pub(crate) fn notify_display_changed(refresh_hz: u32, dlssg_released: bool) {
    DISPLAY_REFRESH_HZ.store(refresh_hz, Relaxed);
    if dlssg_released {
        DISPLAY_CHANGE_RELEASED.store(true, std::sync::atomic::Ordering::Release);
    }
    DISPLAY_SYNC_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Publishes the current display refresh rate when steady.
pub(crate) fn set_display_refresh_hz(refresh_hz: u32) {
    DISPLAY_REFRESH_HZ.store(refresh_hz, Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamlineDisplayAction {
    /// Window placement is transitioning or invalid: release active DLSS-G
    /// resources once and skip Streamline per-frame calls until settled.
    PauseTransition,
    /// Display settled on a new monitor, bounds, or refresh rate: release
    /// retained DLSS-G resources before re-enabling on the new display.
    ResyncOnSettle,
    /// Display is stable and synchronized.
    Proceed,
}

fn streamline_display_action(
    transitioning: bool,
    sync_epoch: u64,
    last_sync_epoch: &mut u64,
) -> StreamlineDisplayAction {
    if transitioning {
        return StreamlineDisplayAction::PauseTransition;
    }
    if *last_sync_epoch != sync_epoch {
        *last_sync_epoch = sync_epoch;
        return StreamlineDisplayAction::ResyncOnSettle;
    }
    StreamlineDisplayAction::Proceed
}

fn display_frame_interval(refresh_hz: u32) -> Option<Duration> {
    (refresh_hz > 0).then(|| Duration::from_secs_f64(1.0 / f64::from(refresh_hz)))
}

fn update_frame_interval(
    current: Duration,
    step: Duration,
    reseed: &mut bool,
) -> (Duration, bool) {
    if step > Duration::from_millis(160) {
        (Duration::from_millis(160), true)
    } else if *reseed {
        *reseed = false;
        (clamp_step(step), false)
    } else {
        // Half the last step and half the one before: one long frame does
        // not double the next frame's steps.
        ((current + clamp_step(step)) / 2, false)
    }
}

// The presentation thread keeps the last eight valid Streamline counts, one
// per byte. F10 can read a single snapshot without another SDK call or lock.
static SL_PRESENTS: AtomicU64 = AtomicU64::new(0);

// Streamline reports the preceding present. Clear the old history on a
// reset and discard the reset present itself when its count arrives.
fn continuous_interval(skip_previous: &AtomicBool, reset: bool) -> bool {
    !skip_previous.swap(reset, Relaxed) && !reset
}

fn recent_presents(previous: u64, continuous: bool, state: Option<(u32, u32, u32)>) -> u64 {
    match state {
        Some((0, n @ 1..=255, _)) if continuous => (previous << 8) | u64::from(n),
        _ => 0,
    }
}

/// Counts are generated frames. Streamline's observations include the real
/// frame too. None means the requested mode hasn't taken effect yet.
fn dlss_status(asked: u32, most: u32, recent: Option<u64>) -> String {
    let configured = asked.min(most) + 1;
    let mut said = match recent {
        None => "DLSS: taken at the title's next present.".to_owned(),
        Some(0) => format!("DLSS {configured}x configured, waiting for samples."),
        Some(history) => {
            let counts = history.to_ne_bytes();
            let samples = counts.iter().filter(|&&n| n != 0).count();
            let shown: u32 = counts.into_iter().map(u32::from).sum();
            let average = f64::from(shown) / samples as f64;
            format!("DLSS {configured}x configured, recent average {average:.1}x.")
        }
    };
    if asked > most {
        said.push_str(&format!(" {}x requested, cap {}x.", asked + 1, most + 1));
    }
    said
}

/// Streamline's frame generation off; releases our side textures, lists, and
/// idle UI surfaces, and clears `RETAIN_RESOURCES_WHEN_OFF` so Streamline
/// releases its own DLSS-G resources as well.
fn streamline_off() {
    crate::streamline::dlssg(false, 1, false, false);
    SL_PRESENTS.store(0, Relaxed);
    SL_EACH.store(0, Relaxed);
    GENERATED_EACH.store(0, Relaxed);
    RUNNING.store(0, Relaxed);
    SL_NON_STRETCH_FRAMES.store(0, Relaxed);
    SL_DIRECT_SHOWN_FRAMES.store(0, Relaxed);
    SL_PAUSE_FRAMES.store(0, Relaxed);
    *held(&SL_WARPED) = None;
    *held(&SL_UI) = None;
    *held(&SL_EARLIER) = None;
    {
        let mut side = held(&SL_SIDE);
        if let Some(p) = side.as_mut() {
            retire_sl_stretched(p);
            if let Some(old_pics) = p.pictures.take() {
                p.retire(Box::new(old_pics));
            }
            if let Some(old_field) = p.warp_field.take() {
                p.retire(Box::new(old_field));
            }
            p.field_refused = false;
            p.reap();
        }
        drop_finished(&mut side);
    }
    crate::ui_surface::clear_idle();
    forget_inputs();
    tracing::info!("DLSS frame generation: off; the title's frames are presented as they are");
}

static SL_STRETCHED: Mutex<Option<(ID3D12Resource, [u32; 2], i32)>> = Mutex::new(None);
static SL_STRETCHED_LIVE: AtomicBool = AtomicBool::new(false);
static SL_NON_STRETCH_FRAMES: AtomicU32 = AtomicU32::new(0);
static SL_DIRECT_SHOWN_FRAMES: AtomicU32 = AtomicU32::new(0);
static SL_PAUSE_FRAMES: AtomicU32 = AtomicU32::new(0);

fn retire_sl_stretched(side: &mut Presenting) {
    if !SL_STRETCHED_LIVE.load(Relaxed) {
        return;
    }
    if let Some((old, _, _)) = held(&SL_STRETCHED).take() {
        SL_STRETCHED_LIVE.store(false, Relaxed);
        side.retire(Box::new(old));
    }
}

fn picture_desc(size: [u32; 2], format: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn stretched_desc(window: [u32; 2], format: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..picture_desc(window, format)
    }
}

/// The HUD-less picture for Streamline where the title's picture is
/// stretched to the window: a render target of the window's size and
/// format, in [`PICTURE_REST`] between uses, made again when either changes.
fn sl_stretched(side: &mut Presenting, window: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let mut made = held(&SL_STRETCHED);
    if let Some((t, w, f)) = made.as_ref()
        && *w == window
        && *f == format.0
    {
        return Some(t.clone());
    }
    let desc = stretched_desc(window, format);
    let t = texture(&desc, PICTURE_REST)?;
    // The one made before may still be read by lists in flight.
    SL_STRETCHED_LIVE.store(true, Relaxed);
    if let Some((old, _, _)) = made.replace((t.clone(), window, format.0)) {
        side.retire(Box::new(old));
    }
    Some(t)
}

// A field describes this frame's warp only. An unsuccessful warp can still
// have recorded GPU work, but its output must never reach either picture.
fn use_warped_picture(path: Option<crate::framewarp::WarpPath>, warped: bool, recorded: bool) -> bool {
    use crate::framewarp::WarpPath;
    warped && match path {
        Some(WarpPath::FrameGeneration) => true,
        Some(WarpPath::RotationField) => recorded,
        _ => false,
    }
}

/// The title presents a frame with DLSS chosen, `count` frames to be
/// generated to each (0: off): its camera and inputs are given to Streamline
/// for the present the caller then makes as it always does (false: the
/// caller presents), which Streamline turns into the generated frames and
/// this one, each shown at its time. A frame without inputs (a menu, the
/// loading screen, one read back at once) has DLSS-G off for its present.
#[allow(clippy::too_many_arguments)]
fn streamline_frame(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
    count: u32,
) -> bool {
    let _zone = larp_tracy::zone!("frame generation: Streamline's inputs");
    static SL_DISPLAY_EPOCH: AtomicU64 = AtomicU64::new(0);
    let sync_epoch = DISPLAY_SYNC_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let changed = count != SL_EACH.load(Relaxed);
    if changed {
        if count == 0 {
            DISPLAY_CHANGE_RELEASED.store(false, Relaxed);
            if SL_DISPLAY_EPOCH.swap(sync_epoch, Relaxed) != sync_epoch {
                let _ = crate::streamline::dlssg_release_for_display_change();
            }
            streamline_off();
            return false;
        }
        SL_PRESENTS.store(0, Relaxed);
        SL_EACH.store(count, Relaxed);
        GENERATED_EACH.store(count, Relaxed);
        RUNNING.store(Generator::Dlss.index() as u32 + 1, Relaxed);
        tracing::info!(
            generated_each = count,
            "DLSS frame generation: on, {count} generated to each frame of the title ({}x); Streamline presents \
             and paces",
            count + 1
        );
    }
    if count == 0 {
        DISPLAY_CHANGE_RELEASED.store(false, Relaxed);
        if SL_DISPLAY_EPOCH.swap(sync_epoch, Relaxed) != sync_epoch {
            let _ = crate::streamline::dlssg_release_for_display_change();
        }
        let dropped = drop_finished(&mut held(&SL_SIDE));
        if dropped {
            crate::ui_surface::clear_idle();
        }
        trim_idle_copies(PRESENT_TICK.load(Relaxed), COPY_IDLE_FRAMES);
        forget_inputs_if_idle();
        return false;
    }
    TITLE_FRAMES.fetch_add(1, Relaxed);
    *held(&SL_WARPED) = None;
    *held(&SL_UI) = None;
    if crate::descriptor::host::device_removed().is_some() {
        return false;
    }
    // Track focus before early returns so Alt-Tabbing during menus/loading
    // still triggers `focus_regained` when gameplay resumes.
    let focused = unsafe {
        swap_chain.GetHwnd().ok().is_none_or(|hwnd| {
            let fg = windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow();
            fg.0.is_null() || fg == hwnd
        })
    };
    static WAS_FOCUSED: AtomicBool = AtomicBool::new(true);
    let focus_regained = focused && !WAS_FOCUSED.swap(true, Relaxed);
    if !focused {
        WAS_FOCUSED.store(false, Relaxed);
    }
    let inputs = take_submitted();
    let frame = crate::reflex::presenting_frame();
    let mut earlier = held(&SL_EARLIER);
    let mut side = held(&SL_SIDE);
    if let Some(p) = side.as_mut() {
        p.reap();
    }
    static SL_WAS_ON: AtomicBool = AtomicBool::new(false);
    static REARM_GRACE: AtomicU32 = AtomicU32::new(0);
    const POST_REARM_GRACE: u32 = 5;
    static SKIP_PREVIOUS: AtomicBool = AtomicBool::new(false);
    static STUCK: AtomicU32 = AtomicU32::new(0);
    static TRIES: AtomicU32 = AtomicU32::new(0);
    static LAST_RETRY: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last_sync_epoch = SL_DISPLAY_EPOCH.load(Relaxed);
    let display_action = streamline_display_action(
        crate::host::display_transitioning(),
        sync_epoch,
        &mut last_sync_epoch,
    );
    SL_DISPLAY_EPOCH.store(last_sync_epoch, Relaxed);
    match display_action {
        StreamlineDisplayAction::PauseTransition => {
            STEPPED_ASIDE.fetch_add(1, Relaxed);
            SL_PRESENTS.store(0, Relaxed);
            *earlier = None;
            REARM_GRACE.store(0, Relaxed);
            SKIP_PREVIOUS.store(true, Relaxed);
            STUCK.store(0, Relaxed);
            TRIES.store(0, Relaxed);
            *held(&LAST_RETRY) = None;
            DISPLAY_CHANGE_RELEASED.store(false, Relaxed);
            SL_PAUSE_FRAMES.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1))).ok();
            if SL_WAS_ON.swap(false, Relaxed) {
                tracing::info!("DLSS frame generation: paused during display/window transition");
            }
            let _ = crate::streamline::dlssg_release_for_display_change();
            return false;
        }
        StreamlineDisplayAction::ResyncOnSettle => {
            SL_PRESENTS.store(0, Relaxed);
            *earlier = None;
            REARM_GRACE.store(0, Relaxed);
            SKIP_PREVIOUS.store(true, Relaxed);
            STUCK.store(0, Relaxed);
            TRIES.store(0, Relaxed);
            *held(&LAST_RETRY) = None;
            let released_earlier = DISPLAY_CHANGE_RELEASED.swap(false, std::sync::atomic::Ordering::AcqRel);
            if released_earlier || crate::streamline::dlssg_release_for_display_change() {
                SL_WAS_ON.store(false, Relaxed);
                tracing::info!(
                    refresh_hz = DISPLAY_REFRESH_HZ.load(Relaxed),
                    "DLSS frame generation: display changed; DLSS-G re-sync scheduled"
                );
                return false;
            }
        }
        StreamlineDisplayAction::Proceed => {}
    }
    let off = |earlier: &mut Option<View>, side: Option<&mut Presenting>, counter: &AtomicU64, reason: &'static str| {
        counter.fetch_add(1, Relaxed);
        SL_PRESENTS.store(0, Relaxed);
        *earlier = None;
        let paused = SL_PAUSE_FRAMES
            .fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1)))
            .unwrap_or(0)
            .saturating_add(1);
        if paused >= SL_IDLE_EVICT_FRAMES {
            if let Some(p) = side {
                retire_sl_stretched(p);
                if let Some(old_pics) = p.pictures.take() {
                    p.retire(Box::new(old_pics));
                }
                if let Some(old_field) = p.warp_field.take() {
                    p.retire(Box::new(old_field));
                }
                let finished = p.reap();
                trim_idle_lists(&mut p.lists, finished, |l| l.sent, 0);
            }
            if paused == SL_IDLE_EVICT_FRAMES {
                crate::ui_surface::clear_idle();
            }
            trim_idle_copies(PRESENT_TICK.load(Relaxed), COPY_IDLE_FRAMES);
        }
        if SL_WAS_ON.swap(false, Relaxed) {
            tracing::info!(reason, "DLSS frame generation: paused for frame");
        }
        crate::streamline::dlssg(false, count, false, true);
        false
    };
    if plain {
        return off(&mut earlier, side.as_mut(), &STEPPED_ASIDE, "plain");
    }
    let Some(inputs) = inputs else { return off(&mut earlier, side.as_mut(), &NO_INPUTS, "no_inputs") };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        return off(&mut earlier, side.as_mut(), &NO_CAMERA, "no_camera");
    };
    if frame == 0 {
        // No Reflex marker carries this present: its constants would
        // match none.
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!("DLSS frame generation: a present without a Reflex frame; such frames are not generated to (said once)");
        }
        return off(&mut earlier, side.as_mut(), &FAILED[Generator::Dlss.index()], "no_reflex");
    }
    static SL_LAST_FRAME: AtomicU64 = AtomicU64::new(0);
    if frame <= SL_LAST_FRAME.load(Relaxed) {
        static REJECTED_ORDER: AtomicU64 = AtomicU64::new(0);
        let n = REJECTED_ORDER.fetch_add(1, Relaxed) + 1;
        if n % 1000 == 1 {
            tracing::warn!(frame, last = SL_LAST_FRAME.load(Relaxed), count = n, "DLSS frame generation: Reflex frame is not above the last one's; presenting without generation");
        }
        return off(&mut earlier, side.as_mut(), &FAILED[Generator::Dlss.index()], "reflex_order");
    }
    // Validate input extents and finite scalars before calling Streamline (LarpCity #6111).
    let bad_size = window.contains(&0)
        || [inputs.render, inputs.vectors_size]
            .into_iter()
            .zip(&inputs.copies.made_for)
            .any(|(sz, desc)| sz.contains(&0) || u64::from(sz[0]) > desc.Width || sz[1] > desc.Height);
    let bad_float = !inputs.jitter.iter().chain(&inputs.vectors_scale).all(|v| v.is_finite());
    if bad_size || bad_float {
        static REJECTED_INPUT: AtomicU64 = AtomicU64::new(0);
        let n = REJECTED_INPUT.fetch_add(1, Relaxed) + 1;
        if n % 1000 == 1 {
            tracing::warn!(
                count = n,
                window = ?window,
                render = ?inputs.render,
                motion_vectors = ?inputs.vectors_size,
                jitter = ?inputs.jitter,
                vectors_scale = ?inputs.vectors_scale,
                bad_size,
                bad_float,
                "DLSS frame generation: frame rejected before Streamline (invalid extent or non-finite scalar)"
            );
        }
        return off(&mut earlier, side.as_mut(), &FAILED[Generator::Dlss.index()], if bad_size { "bad_extent" } else { "bad_scalar" });
    }
    let rearm = |requested, grace| {
        SL_PRESENTS.store(0, Relaxed);
        SKIP_PREVIOUS.store(true, Relaxed);
        let result = crate::streamline::dlssg_rearm(requested);
        // Only allow estimated presentations after a successful off call.
        REARM_GRACE.store(if result.is_some() { grace } else { 0 }, Relaxed);
        result
    };
    if focus_regained {
        *earlier = None;
        STUCK.store(0, Relaxed);
        TRIES.store(0, Relaxed);
        *held(&LAST_RETRY) = None;
        let Some(rearmed) = rearm(count, POST_REARM_GRACE) else {
            // Focus recovery already cleared the previous view and tried Off.
            // Do not send a second slDLSSGSetOptions on this frame (#227).
            FAILED[Generator::Dlss.index()].fetch_add(1, Relaxed);
            SL_WAS_ON.store(false, Relaxed);
            tracing::warn!(
                requested = count,
                "DLSS frame generation: window focus regained; re-arm failed, will retry on the next eligible present"
            );
            return false;
        };
        if rearmed != count {
            SL_EACH.store(rearmed, Relaxed);
            GENERATED_EACH.store(rearmed, Relaxed);
        }
        SL_WAS_ON.store(false, Relaxed);
        tracing::info!(
            generated_each = rearmed,
            "DLSS frame generation: window focus regained; DLSS-G re-enable scheduled"
        );
        return false;
    }
    SL_PAUSE_FRAMES.store(0, Relaxed);
    trim_idle_copies(PRESENT_TICK.load(Relaxed), COPY_IDLE_FRAMES);
    SL_LAST_FRAME.store(frame, Relaxed);
    let [right, up, forward, position] = view.axes();
    let scale = |v: f32| if !v.is_finite() || v == 0.0 { 1.0 } else { v };
    let mut constants = crate::streamline::Constants::default();
    constants.view_to_clip = single(&view.to_clip);
    constants.clip_to_view = single(&view.from_clip);
    let reset = view.set_history(&mut constants, earlier.as_ref(), inputs.reset);
    constants.jitter = inputs.jitter;
    // Streamline wants the vectors normalised (a screen's width is 1): the
    // upscaler's scale (to pixels of the vectors' texture) over that size,
    // as Darner gives it.
    constants.mvec_scale = [
        scale(inputs.vectors_scale[0]) / inputs.vectors_size[0].max(1) as f32,
        scale(inputs.vectors_scale[1]) / inputs.vectors_size[1].max(1) as f32,
    ];
    constants.position = position;
    constants.up = up;
    constants.right = right;
    constants.forward = forward;
    constants.near = view.near;
    constants.far = view.far;
    constants.fov = view.fov;
    constants.aspect = view.aspect;
    constants.depth_inverted = u8::from(inputs.depth_inverted);
    constants.camera_motion_included = 1;
    constants.motion_vectors_3d = 0;
    constants.motion_vectors_jittered = u8::from(inputs.vectors_jittered);
    if !crate::streamline::set_constants(frame, &constants) {
        return off(&mut earlier, side.as_mut(), &FAILED[Generator::Dlss.index()], "set_constants");
    }
    if side.is_none() {
        *side = Presenting::new(host, swap_chain, (window, format), true);
    }
    let Some(p) = side.as_mut() else { return off(&mut earlier, None, &FAILED[Generator::Dlss.index()], "presenting_new") };
    let stretch = size != window;
    let path = crate::framewarp::generation_path(p.field_refused);
    // When `size == window` and unwarped with a uniform resting layout, tag
    // `&shown.texture` directly as `HUDLessColor` (with its exact bracketed
    // legacy state) to eliminate a redundant full-frame copy and VRAM target.
    let direct_shown_state = (!stretch)
        .then(|| crate::barriers::bracketed_legacy_state(shown, crate::barriers::ACCESS_COPY_SOURCE))
        .flatten();
    if stretch {
        SL_NON_STRETCH_FRAMES.store(0, Relaxed);
    } else {
        let idle = SL_NON_STRETCH_FRAMES
            .fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1)))
            .unwrap_or(0)
            .saturating_add(1);
        if idle >= SL_IDLE_EVICT_FRAMES {
            retire_sl_stretched(p);
        }
    }
    let need_kept = stretch || direct_shown_state.is_none();
    if !need_kept || stretch {
        let idle = SL_DIRECT_SHOWN_FRAMES
            .fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1)))
            .unwrap_or(0)
            .saturating_add(1);
        if idle >= SL_IDLE_EVICT_FRAMES
            && let Some(old_pics) = p.pictures.take()
        {
            p.retire(Box::new(old_pics));
        }
    } else {
        SL_DIRECT_SHOWN_FRAMES.store(0, Relaxed);
    }
    let hudless: Option<ID3D12Resource> = if !need_kept {
        None
    } else if !stretch {
        p.pictures_for(size, format, 0, &[]).map(|pictures| pictures.kept.clone())
    } else {
        sl_stretched(p, window, format)
    };
    let mut tagged = false;
    let mut has_hudless = false;
    let mut ui_tagged = false;
    let mut warped_for_present: Option<ID3D12Resource> = None;
    let mut composed_ui: Option<crate::ui_surface::Composed> = None;
    let mut work = crate::framewarp::WarpWork::default();
    let mut field = p.warp_field.take();
    let mut field_recorded = false;
    let mut field_identity: Option<bool> = None;
    let mut field_failed = false;
    let mut sl_plane_lease = None;
    let hdr_active = crate::hdr::hdr_active();
    let ran = p.run(host, |list| {
        let mut shown_unread = Vec::new();
        let mut hudless_direct: Option<(&ID3D12Resource, u32, Option<D3D12_RESOURCE_DESC>)> = None;
        // SAFETY: an open list of ours; the title's picture and UI planes read
        // where their layouts allow or bracketed around our reads; our textures
        // enter and leave in their states of rest.
        unsafe {
            if stretch {
                if let Some(kept) = &hudless {
                    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
                    crate::barriers::record_textures(list, &read);
                    list.ResourceBarrier(&[transition(kept, PICTURE_REST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                    sl_plane_lease = crate::planes::record(host, list, kept, window, format, &shown.texture, format, false);
                    list.ResourceBarrier(&[transition(kept, D3D12_RESOURCE_STATE_RENDER_TARGET, PICTURE_REST)]);
                    crate::barriers::record_textures(list, &unread);
                    hudless_direct = Some((kept, PICTURE_REST.0 as u32, Some(stretched_desc(window, format))));
                }
            } else {
                let target = path.and_then(|path| {
                    let fw_in = crate::framewarp::WarpFrameInputs {
                        depth: inputs.copies.depth.clone(),
                        depth_size: inputs.render,
                        depth_inverted: inputs.depth_inverted,
                        reset,
                        view,
                        consumed: inputs.consumed,
                        hold: Box::new(inputs.copies.clone()),
                    };
                    crate::framewarp::record_warp(
                        host,
                        list,
                        shown,
                        window,
                        format,
                        &fw_in,
                        path,
                        &mut work,
                    )
                });
                // After the first warp explicitly write a zero field on
                // still frames. Never recycle the preceding rotation.
                if path == Some(crate::framewarp::WarpPath::RotationField) && (target.is_some() || field.is_some()) {
                    match crate::framewarp::field::Field::ensure(&mut field, &host.device, window) {
                        Ok(()) => {
                            field_identity = field.as_mut().and_then(|f| {
                                f.record_tracked(list, &view, &target.unwrap_or(view), constants.mvec_scale)
                            });
                            field_recorded = field_identity.is_some();
                            field_failed = !field_recorded;
                        }
                        Err(error) => {
                            tracing::warn!(%error, "frame warp: could not create the DLSS-G distortion field");
                            field_failed = true;
                        }
                    }
                }
                let fw_src = work.output.as_ref().filter(|_| use_warped_picture(path, target.is_some(), field_recorded));
                if let Some(src) = fw_src {
                    // `record_warp` leaves `work.output` resting in `COPY_SOURCE`; tag it
                    // directly for Streamline (`ONLY_VALID_NOW`) and hand the same resource
                    // to `host::present` on the serialized graphics queue without a `kept` copy.
                    warped_for_present = Some(src.clone());
                    hudless_direct = Some((src, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, None));
                } else if let Some(shown_state) = direct_shown_state {
                    // Zero-copy HUDless path: bracket `shown` directly around
                    // `streamline::tag` (`ONLY_VALID_NOW`) with its real state.
                    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
                    crate::barriers::record_textures(list, &read);
                    shown_unread = unread;
                    hudless_direct = Some((&shown.texture, shown_state.0 as u32, None));
                } else if let Some(kept) = &hudless {
                    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
                    crate::barriers::record_textures(list, &read);
                    list.ResourceBarrier(&[transition(kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    list.CopyResource(kept, &shown.texture);
                    list.ResourceBarrier(&[transition(kept, D3D12_RESOURCE_STATE_COPY_DEST, PICTURE_REST)]);
                    crate::barriers::record_textures(list, &unread);
                    hudless_direct = Some((kept, PICTURE_REST.0 as u32, Some(picture_desc(size, format))));
                }
            }
        }
        // Compose unified window-sized UI surface (title `over` planes + NeoVI
        // overlay panels) so Streamline DLSS-G receives explicit UI buffers and
        // `host::present` blends the exact same surface onto `back` once.
        let mut over_read = Vec::new();
        let mut over_unread = Vec::new();
        for plane in over {
            let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
            over_read.extend(there);
            over_unread.extend(from);
        }
        crate::barriers::record_textures(list, &over_read);
        composed_ui = crate::ui_surface::compose(host, list, window, over, true, hdr_active && hudless_direct.is_some());
        crate::barriers::record_textures(list, &over_unread);

        let extent = |w: u32, h: u32| crate::streamline::Extent { top: 0, left: 0, width: w, height: h };
        let ui_tag = composed_ui.as_ref().and_then(|ui| {
            if hdr_active {
                ui.has_alpha
                    .then(|| ui.surface.alpha_only.as_ref())
                    .flatten()
                    .map(|tex| {
                        crate::streamline::UiTag::Alpha(crate::streamline::Tag {
                            texture: tex,
                            state: crate::ui_surface::ALPHA_REST.0 as u32,
                            extent: extent(window[0], window[1]),
                            desc: Some(ui.surface.alpha_desc()),
                        })
                    })
            } else {
                Some(crate::streamline::UiTag::ColorAndAlpha(crate::streamline::Tag {
                    texture: &ui.surface.color_alpha,
                    state: crate::ui_surface::REST.0 as u32,
                    extent: extent(window[0], window[1]),
                    desc: Some(ui.surface.color_desc()),
                }))
            }
        });
        has_hudless = hudless_direct.is_some();
        ui_tagged = has_hudless && ui_tag.is_some();
        tagged = crate::streamline::tag(
            frame,
            list,
            crate::streamline::Tag {
                texture: &inputs.copies.depth,
                state: INPUT_REST.0 as u32,
                extent: extent(inputs.render[0], inputs.render[1]),
                desc: Some(inputs.copies.made_for[0]),
            },
            crate::streamline::Tag {
                texture: &inputs.copies.vectors,
                state: INPUT_REST.0 as u32,
                extent: extent(inputs.vectors_size[0], inputs.vectors_size[1]),
                desc: Some(inputs.copies.made_for[1]),
            },
            hudless_direct.map(|(texture, state, desc)| crate::streamline::Tag {
                texture,
                state,
                extent: extent(window[0], window[1]),
                desc,
            }),
            field.as_ref().filter(|_| field_recorded).map(|f| crate::streamline::Tag {
                texture: &f.texture,
                state: crate::framewarp::field::REST.0 as u32,
                extent: extent(f.size[0], f.size[1]),
                desc: None,
            }),
            ui_tag,
        );
        crate::barriers::record_textures(list, &shown_unread);
    });
    if let Some(f) = field.as_mut() {
        f.finish_record(ran, field_identity);
    }
    let ui_surface_for_present = composed_ui.as_ref().map(|c| c.surface.clone());
    p.retire(Box::new((
        hudless,
        inputs.copies.clone(),
        shown.texture.clone(),
        sl_plane_lease,
        composed_ui.map(|c| c.hold),
    )));
    for plane in over {
        p.retire(Box::new(plane.0.texture.clone()));
    }
    if work.output.is_some() || field_recorded {
        p.retire(Box::new((work, field.as_ref().filter(|_| field_recorded).cloned())));
    }
    if field_failed || (field_recorded && !tagged) {
        p.field_refused = true;
        tracing::warn!("frame warp: distortion field unavailable, leaving DLSS-G unwarped until resize");
    } else {
        p.warp_field = field;
    }
    if !ran || !tagged {
        *held(&SL_WARPED) = None;
        *held(&SL_UI) = None;
        return off(&mut earlier, side.as_mut(), &FAILED[Generator::Dlss.index()], "tag_failed");
    }
    *held(&SL_WARPED) = warped_for_present;
    *held(&SL_UI) = ui_surface_for_present;
    let continuous = continuous_interval(&SKIP_PREVIOUS, reset);
    let Some(active_count) = crate::streamline::dlssg(true, count, ui_tagged, true) else {
        return off(&mut earlier, side.as_mut(), &FAILED[Generator::Dlss.index()], "dlssg_on_failed");
    };
    if active_count != count {
        SL_EACH.store(active_count, Relaxed);
        GENERATED_EACH.store(active_count, Relaxed);
    }
    let continuous = continuous && focused && !changed && active_count == count;
    SL_WAS_ON.store(true, Relaxed);
    *earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[Generator::Dlss.index()].fetch_add(u64::from(active_count), Relaxed);
    // How DLSS-G stands (as of the last present), each frame: a change of
    // status is said at once, the rest every ten seconds or so. As Darner
    // does: on, asked for 2 or more, yet showing one frame a present for
    // SL_STUCK_AFTER presents in a row, it is switched off (on again at the
    // next frame), at most SL_STUCK_TRIES times until it shows more again.
    let state = crate::streamline::dlssg_state();
    // This reading covers the preceding interval. Exclude transitions and
    // record it before F9 applies its post-rearm grace estimate.
    SL_PRESENTS.store(recent_presents(SL_PRESENTS.load(Relaxed), continuous, state), Relaxed);
    let (status, presented) = if let Some((status, presented, most)) = state {
        // The panel's shown rate (F9) counts only the frames Streamline actually
        // generated. Allow a brief post-rearm grace window (5 presents) so
        // Alt-Tab recovery does not flicker to 1x, but never fabricate generated
        // frames when DLSS-G has genuinely stopped (#157).
        let grace = REARM_GRACE.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(1))).unwrap_or(0);
        let extra = if presented >= 2 {
            REARM_GRACE.store(0, Relaxed);
            presented - 1
        } else if status == 0 && focused && grace > 0 {
            active_count
        } else {
            0
        };
        crate::overlay::perf::presented_more(u64::from(extra));
        // What the menu offers and a count asked for is held to (monotonic: a
        // transient 1 on resume never downgrades an offered 4x).
        raise_most(&DLSS_MOST, most);
        static STATUS: AtomicU32 = AtomicU32::new(0);
        if STATUS.swap(status, Relaxed) != status {
            tracing::warn!(
                status = format_args!("{status:#x}"),
                "DLSS frame generation: DLSS-G status changed (0 fine; bits: 1 resolution too low, \
                 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 GetCurrentBackBufferIndex not called)"
            );
        }
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let mut last = held(&LAST);
        if last.is_none_or(|t| t.elapsed() >= Duration::from_secs(10)) {
            *last = Some(Instant::now());
            tracing::info!(
                status = format_args!("{status:#x}"),
                presented_each = presented,
                most_generated = most,
                hudless = has_hudless,
                "DLSS frame generation: running"
            );
        }
        (status, presented)
    } else {
        // Issue #205: persistent slDLSSGGetState failures must still feed stuck-FG recovery
        // rather than silently bypassing it.
        (u32::MAX, 1)
    };
    const SL_STUCK_AFTER: u32 = 90;
    const SL_STUCK_TRIES: u32 = 3;
    const SL_RETRY_COOLDOWN: Duration = Duration::from_secs(15);
    if presented >= 2 {
        STUCK.store(0, Relaxed);
        TRIES.store(0, Relaxed);
        *held(&LAST_RETRY) = None;
    } else if !focused {
        // While Alt-Tabbed / unfocused, DWM pauses DLSS-G frame pacing;
        // never burn retry attempts while unfocused.
        STUCK.store(0, Relaxed);
    } else if TRIES.load(Relaxed) < SL_STUCK_TRIES {
        let stuck = STUCK.fetch_add(1, Relaxed) + 1;
        if stuck >= SL_STUCK_AFTER {
            STUCK.store(0, Relaxed);
            let tries = TRIES.fetch_add(1, Relaxed) + 1;
            *held(&LAST_RETRY) = Some(Instant::now());
            // During stuck retries keep reporting only observed presentations.
            *earlier = None;
            SL_WAS_ON.store(false, Relaxed);
            let outcome = if rearm(active_count, 0).is_some() {
                "DLSS-G re-enable scheduled"
            } else {
                "DLSS-G re-arm failed"
            };
            tracing::warn!(
                presents = SL_STUCK_AFTER,
                tries,
                state_ok = state.is_some(),
                status = format_args!("{status:#x}"),
                "DLSS frame generation: showed one frame per present; {outcome}"
            );
        }
    } else {
        // Issue #67 / #205: 30-fps pause/map screens or transient SDK errors can exhaust
        // SL_STUCK_TRIES while the window stays focused. After a cooldown, re-arm automatically
        // so gameplay recovers FG without needing an Alt-Tab cycle.
        let ready_to_rearm = held(&LAST_RETRY).is_some_and(|t| t.elapsed() >= SL_RETRY_COOLDOWN);
        if ready_to_rearm {
            STUCK.store(0, Relaxed);
            TRIES.store(0, Relaxed);
            *held(&LAST_RETRY) = Some(Instant::now());
            *earlier = None;
            SL_WAS_ON.store(false, Relaxed);
            let grace = if state.is_some() { POST_REARM_GRACE } else { 0 };
            match rearm(active_count, grace) {
                Some(rearmed) => tracing::info!(
                    generated_each = rearmed,
                    state_ok = state.is_some(),
                    status = format_args!("{status:#x}"),
                    "DLSS frame generation: cooldown elapsed after stuck retries; DLSS-G re-enable scheduled"
                ),
                None => tracing::warn!(
                    requested = active_count,
                    state_ok = state.is_some(),
                    status = format_args!("{status:#x}"),
                    "DLSS frame generation: cooldown re-arm failed; Streamline unavailable or refused slDLSSGSetOptions"
                ),
            }
        }
    }
    false
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
pub(crate) fn before_resize() -> bool {
    held(&QUEUED).clear();
    *held(&SUBMITTED) = None;
    if crate::streamline::active() && SL_EACH.load(Relaxed) != 0 {
        // Off for the resize (DLSS-G presents on a thread of its own while
        // on); the next frame with inputs turns it on again.
        if !crate::streamline::resizing() { return false; }
        SL_PRESENTS.store(0, Relaxed);
        *held(&SL_EARLIER) = None;
    }
    SL_NON_STRETCH_FRAMES.store(0, Relaxed);
    SL_DIRECT_SHOWN_FRAMES.store(0, Relaxed);
    SL_PAUSE_FRAMES.store(0, Relaxed);
    *held(&SL_WARPED) = None;
    *held(&SL_UI) = None;
    if let Some(p) = held(&SL_SIDE).as_mut() {
        p.wait();
        let finished = p.reap();
        p.field_refused = false;
        if finished != u64::MAX && finished >= p.sent {
            p.warp_field = None;
            drop(held(&SL_STRETCHED).take());
            SL_STRETCHED_LIVE.store(false, Relaxed);
            p.pictures = None;
        } else {
            if let Some(old_field) = p.warp_field.take() {
                p.retire(Box::new(old_field));
            }
            retire_sl_stretched(p);
            if let Some(old_pics) = p.pictures.take() {
                p.retire(Box::new(old_pics));
            }
        }
    }
    {
        // Acquire SWAP_PRESENT before PRESENTING (global lock order) so any
        // in-flight pacer `Present()` finishes before `ResizeBuffers`.
        let _present_guard = held(&SWAP_PRESENT);
        let mut presenting = held(&PRESENTING);
        if let Some(p) = presenting.as_mut() {
            DROPPED.fetch_add(p.waiting.len() as u64, Relaxed);
            p.waiting.clear();
            p.anchor = None;
            p.anew = true;
            p.earlier = None;
            wake_pacer();
            p.wait();
            let finished = p.reap();
            if finished != u64::MAX && finished >= p.sent {
                p.over_ui = None;
                p.pictures = None;
                p.feature = None;
            } else {
                if let Some(old) = p.over_ui.take() {
                    p.retire(Box::new(old));
                }
                if let Some(old_pics) = p.pictures.take() {
                    p.retire(Box::new(old_pics));
                }
                if let Some(old_feat) = p.feature.take() {
                    p.retire(Box::new(old_feat));
                }
            }
        }
    }
    crate::planes::clear_backdrop();
    crate::ui_surface::clear_idle();
    forget_inputs();
    // Even if NR, framewarp, or XeSS FG guards kept queued metadata, drop any
    // idle copy slots after the GPU wait so resize does not hold 2x VRAM.
    if COPIES_ANY.load(Relaxed) {
        let mut pool = held(&COPIES);
        pool.retain(|copies| Arc::strong_count(copies) > 1);
        if pool.is_empty() {
            pool.shrink_to_fit();
        }
        COPIES_ANY.store(!pool.is_empty(), Relaxed);
    }
    true
}

/// Whether the steps between shown pictures start when the card has made the
/// first generated one (`LARP_FG_PACE_MADE`, on unless `0`).
fn pace_from_made() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FG_PACE_MADE").map_or(true, |v| v.trim() != "0"))
}

/// Clamps a measured title frame step before smoothing into `Presenting::interval`.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// Maximum fence-wait / schedule-shift budget for `pacer()`'s anchor so
/// `Shown::Kept` always stays strictly ahead of the next title present across
/// 2x, 3x, and 4x.
fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// The thread that shows the pictures that wait, each at its time.
/// Uses a D3D12 fence completion event (`SetEventOnCompletion`) instead of
/// 500 µs polling, and releases [`PRESENTING`] before blocking on the event or
/// on VSync `Present(1, 0)`.
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    let fence_event = WinEvent::new();
    let wake_event = pace_wake_event();
    let mut presenting = held(&PRESENTING);
    loop {
        if let Some(p) = presenting.as_mut()
            && let Some((value, since)) = p.anchor
        {
            // SAFETY: our fence.
            let done = unsafe { p.fence.GetCompletedValue() };
            if done == u64::MAX {
                p.anchor = None;
                continue;
            }
            let made = done >= value;
            let took = since.elapsed();
            let each = (p.waiting.len() as u32).max(generated_each()).max(1);
            let most = anchor_wait_cap(p.interval, each);
            if made || took >= most {
                p.anchor = None;
                let shift = took.min(most);
                for (at, _) in p.waiting.iter_mut() {
                    *at += shift;
                }
            } else if let (Some(fev), Some(wev)) = (&fence_event, wake_event) {
                let fence = p.fence.clone();
                let rem = most - took;
                let wait_ms = rem.as_millis().clamp(1, u128::from(u32::MAX - 1)) as u32;
                // SAFETY: live fence and auto-reset Win32 event handle.
                let armed = unsafe { fence.SetEventOnCompletion(value, fev.handle()) }.is_ok();
                if armed {
                    // Clear any latched wake while holding `PRESENTING`. Every
                    // caller of `wake_pacer()` holds `PRESENTING`, so no wake
                    // arriving after this reset can be lost before waiting.
                    wev.reset();
                    drop(presenting);
                    let handles = [fev.handle(), wev.handle()];
                    // SAFETY: both handles remain alive for the entire call.
                    unsafe { windows::Win32::System::Threading::WaitForMultipleObjects(&handles, false, wait_ms) };
                    presenting = held(&PRESENTING);
                } else {
                    presenting = WAITING
                        .wait_timeout(presenting, Duration::from_micros(500).min(rem))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                continue;
            } else {
                presenting = WAITING
                    .wait_timeout(presenting, Duration::from_micros(500).min(most - took))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                continue;
            }
        }
        let due = presenting.as_ref().and_then(|p| p.waiting.front().map(|(at, _)| *at));
        presenting = match due {
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            Some(at) => {
                let now = Instant::now();
                if at > now {
                    WAITING.wait_timeout(presenting, at - now).unwrap_or_else(|e| e.into_inner()).0
                } else {
                    let next = presenting.as_mut().and_then(|p| p.waiting.pop_front());
                    if let Some((_, shown)) = next {
                        drop(presenting);
                        let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                        show_unlocked(host, shown);
                        held(&PRESENTING)
                    } else {
                        presenting
                    }
                }
            }
        };
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr] = [Generator::Dlss, Generator::Fsr].map(|g| g.index());
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES.load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::{Arc, AtomicBool, COPY_SLOTS, CopySlot, continuous_interval, copy_slot, dlss_status, recent_presents};

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        use super::{Duration, clamp_step};
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
    }

    #[test]
    fn anchor_wait_cap_keeps_kept_before_next_present() {
        use super::{Duration, anchor_wait_cap};
        for interval in [
            Duration::from_micros(16_667),
            Duration::from_micros(33_333),
            Duration::from_micros(66_667),
            Duration::from_millis(160),
        ] {
            for each in 1..=3 {
                let step = interval / (each + 1);
                let cap = anchor_wait_cap(interval, each);
                let kept_at = step * each + cap;
                assert!(
                    kept_at < interval,
                    "each={each} interval={interval:?}: kept_at={kept_at:?} must stay < interval"
                );
                assert!(cap > Duration::ZERO, "each={each} interval={interval:?}: cap must be positive");
            }
        }
        assert_eq!(anchor_wait_cap(Duration::from_millis(66), 1), Duration::from_millis(32));
        assert_eq!(anchor_wait_cap(Duration::from_millis(34), 1), Duration::from_millis(16));
        assert_eq!(anchor_wait_cap(Duration::from_millis(64), 3), Duration::from_millis(15));
    }

    #[test]
    fn guide_copy_brackets_queue_specific_srvs_on_the_recording_list() {
        use crate::barriers::{ACCESS_SHADER_RESOURCE, holds, resolve_subresource_layout};
        let shape = [2, 2, 2];
        let entries = [([1, 0, 0, 0, 0, 0], 21), ([7, 0, 0, 0, 0, 0], 27)];
        let mut changes = Vec::new();
        super::guide_transitions(
            shape,
            |i| resolve_subresource_layout(shape, if i < 4 { 19 } else { 25 }, entries, i),
            |sub, layout| changes.push((sub[0], layout)),
        ).unwrap();
        assert_eq!(changes, [(1, 21), (7, 27)]);
        assert!(changes.iter().all(|&(_, layout)| holds(layout, ACCESS_SHADER_RESOURCE)));
    }

    #[test]
    fn frame_history_ignores_the_old_camera_on_reset_then_resumes_motion() {
        use super::View;
        let translation = |x| [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 0.0, 0.0, 1.0]];
        let camera = |x: f64| View {
            to_world: translation(x),
            from_world: translation(-x),
            to_clip: translation(0.0),
            from_clip: translation(0.0),
            near: 0.1,
            far: 100.0,
            fov: 1.0,
            aspect: 1.0,
        };
        let mut constants = crate::streamline::Constants::default();
        let mut earlier = None;
        for (x, requested, expected_reset, motion) in [
            (2.0, false, true, 0.0),
            (5.0, false, false, 3.0),
            (90.0, true, true, 0.0),
            (91.0, false, false, 1.0),
        ] {
            let current = camera(x);
            assert_eq!(current.set_history(&mut constants, earlier.as_ref(), requested), expected_reset);
            assert_eq!(constants.reset, u8::from(expected_reset));
            assert_eq!(constants.clip_to_prev_clip, super::single(&translation(motion)));
            assert_eq!(constants.prev_clip_to_clip, super::single(&translation(-motion)));
            earlier = Some(current);
        }
    }

    #[test]
    fn submitted_guides_are_ordered_and_bounded() {
        let mut queue = std::collections::VecDeque::new();
        for i in [Some((1,false)), None, Some((3,false))] {
            super::queue_guides(&mut queue, i, |i| &mut i.1);
        }
        assert_eq!(queue.pop_front(), Some(Some((1,false))));
        assert_eq!(queue.pop_front(), Some(None));
        for n in 4..=6 { super::queue_guides(&mut queue, Some((n,false)), |i| &mut i.1); }
        assert_eq!(queue.len(), 3);
        assert_eq!(queue.pop_front(), Some(Some((4,true))));
        assert_eq!(queue.pop_front(), Some(Some((5,false))));
    }

    #[test]
    fn nr_preserves_warp_only_inputs_and_explicit_misses() {
        for value in [Some(7), None] {
            let mut slot = Some(value);
            assert_eq!(super::read_nr(&mut slot, true, |i| Some(*i)), value);
            assert_eq!(slot, Some(value));
            assert_eq!(super::read_nr(&mut slot, false, |i| Some(*i)), value);
            assert_eq!(slot, None);
            assert_eq!(super::read_nr(&mut slot, false, |i| Some(*i)), None);
        }
    }

    #[test]
    fn distortion_field_and_warped_picture_are_paired() {
        use crate::framewarp::WarpPath::{FrameGeneration, RotationField};
        for recorded in [false, true] {
            assert!(!super::use_warped_picture(None, true, recorded));
            assert!(!super::use_warped_picture(Some(RotationField), false, recorded));
            assert!(!super::use_warped_picture(Some(FrameGeneration), false, recorded));
            assert!(super::use_warped_picture(Some(FrameGeneration), true, recorded));
            assert_eq!(super::use_warped_picture(Some(RotationField), true, recorded), recorded);
        }
    }

    #[test]
    fn dlss_support_status_fits_f10_and_preserves_other_failures() {
        // settings/menu.rs reserves one column at each edge of its 76-column panel.
        for code in [2, 3, 4, 6, 7, 42, i32::MIN, i32::MAX] {
            let why = format!("DLSS: {}", crate::streamline::support_error(code));
            let text = super::unavailable_status(&why);
            assert!(text.starts_with(&format!("DLSS error {code} - ")));
            assert!(text.chars().count() <= 74, "{text}");
            assert!(super::unavailable_status(&format!("{why}; FSR: missing")).ends_with("; FSR: missing."));
        }
        for why in ["FSR: missing", "DLSS: no camera", "DLSS: no camera; FSR: missing"] {
            assert_eq!(super::unavailable_status(why), format!("Not there: {why}."));
        }
    }

    #[test]
    fn abandoned_recording_cannot_clear_or_replay_inputs_after_pointer_reuse() {
        use super::{This, discard_pending, record_pending, submit_pending};
        let ids = [0u32; 2];
        let [a, b]: [This; 2] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
        for stale in [None, Some("discarded")] {
            let mut pending = Vec::new();
            record_pending(&mut pending, a as usize, stale);
            record_pending(&mut pending, b as usize, Some("valid"));
            discard_pending(&mut pending, a as usize);
            let mut seen = Vec::new();
            submit_pending(&mut pending, &[b, a], |input| seen.push(input));
            assert_eq!(seen, [Some("valid")]);
        }
    }

    #[test]
    fn frame_history_recovers_after_a_missed_copy_with_one_reset() {
        use super::{This, carry_reset, discard_pending, record_pending, submit_pending};

        let ids = [0u32; 2];
        let [a, b]: [This; 2] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
        // The bool represents the input's reset flag, without GPU resources.
        let mut pending = Vec::new();
        let record = |p: &mut Vec<(usize, Option<bool>)>, list: This, mut next: Option<bool>| {
            let key = list as usize;
            let prior = p.iter_mut().find(|(k, _)| *k == key).map(|(_, input)| input);
            carry_reset(prior, &mut next, |flag| flag);
            record_pending(p, key, next);
        };
        let present = |p: &mut Vec<(usize, Option<bool>)>, lists: &[This]| {
            let mut submitted: Option<Option<bool>> = None;
            for list in lists {
                submit_pending(p, std::slice::from_ref(list), |mut input| {
                    carry_reset(submitted.as_mut(), &mut input, |flag| flag);
                    submitted = Some(input);
                });
            }
            submitted.flatten()
        };
        for previous in [None, Some(true), Some(false)] {
            for same in [true, false] {
                record(&mut pending, a, previous);
                record(&mut pending, if same { a } else { b }, Some(false));
                assert_eq!(present(&mut pending, &[a, b]), Some(previous.unwrap_or(true)));
                record(&mut pending, b, Some(false));
                assert_eq!(present(&mut pending, &[b]), Some(false));
            }
        }
        record(&mut pending, a, None);
        discard_pending(&mut pending, a as usize);
        record(&mut pending, a, Some(false));
        assert_eq!(present(&mut pending, &[a]), Some(false));
        record(&mut pending, a, Some(true));
        record(&mut pending, b, None);
        assert_eq!(present(&mut pending, &[a, b]), None);
        let others = [0u32; COPY_SLOTS];
        record(&mut pending, a, None);
        for id in &others {
            record(&mut pending, std::ptr::from_ref(id).cast(), Some(false));
        }
        record(&mut pending, b, Some(false));
        assert_eq!(present(&mut pending, &[a, b]), Some(true));
        assert_eq!(pending.len(), COPY_SLOTS);
        record(&mut pending, a, None);
        record(&mut pending, b, Some(false));
        assert_eq!(present(&mut pending, &[b, a]), None);
    }

    #[test]
    fn missed_upscale_invalidates_only_the_matching_submission() {
        use super::{This, record_pending, submit_pending};

        // Only addresses are compared. No command list or GPU resources are needed.
        let ids = [0u32; 3];
        let [a, b, unrelated]: [This; 3] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
        let mut pending = Vec::new();
        let mut submitted = Some("previous");
        record_pending(&mut pending, a as usize, Some("stale"));
        record_pending(&mut pending, b as usize, Some("other"));
        record_pending(&mut pending, a as usize, None);
        submit_pending(&mut pending, &[unrelated], |input| submitted = input);
        assert_eq!(submitted, Some("previous"));
        submit_pending(&mut pending, &[b], |input| submitted = input);
        assert_eq!(submitted, Some("other"));
        submit_pending(&mut pending, &[a], |input| submitted = input);
        assert_eq!(submitted, None);
        assert!(pending.is_empty());

        // A later success on the same list supersedes a miss. Submission order wins.
        record_pending(&mut pending, a as usize, None);
        record_pending(&mut pending, a as usize, Some("recovered"));
        record_pending(&mut pending, b as usize, None);
        let mut events = Vec::new();
        submit_pending(&mut pending, &[b, a, b], |input| events.push(input));
        assert_eq!(events, [None, Some("recovered")]);
        assert!(pending.is_empty());
    }

    #[test]
    fn dlss_status_separates_configured_and_reported_frames() {
        assert_eq!(dlss_status(3, 1, None), "DLSS: taken at the title's next present. 4x requested, cap 2x.");
        let mut seen = 0;
        assert!(dlss_status(1, 3, Some(seen)).contains("waiting for samples"));
        // A reported 1 stays 1 even during F9's five-present grace period.
        for _ in 0..5 {
            seen = recent_presents(seen, true, Some((0, 1, 1)));
        }
        assert_eq!(dlss_status(1, 3, Some(seen)), "DLSS 2x configured, recent average 1.0x.");
        assert_eq!(
            dlss_status(3, 1, Some(seen)),
            "DLSS 2x configured, recent average 1.0x. 4x requested, cap 2x."
        );
        for _ in 0..4 {
            seen = recent_presents(seen, true, Some((0, 2, 1)));
        }
        assert!(dlss_status(1, 3, Some(seen)).ends_with("1.5x."));
        for _ in 0..4 {
            seen = recent_presents(seen, true, Some((0, 2, 1)));
        }
        assert!(dlss_status(1, 3, Some(seen)).ends_with("2.0x."));
    }

    #[test]
    fn reset_present_is_discarded_when_its_count_arrives() {
        let skip = AtomicBool::new(false);
        let mut history = 0;
        for (reset, count, expected) in [(false, 3, 3), (true, 3, 0), (false, 1, 0), (false, 3, 3)] {
            history = recent_presents(history, continuous_interval(&skip, reset), Some((0, count, 3)));
            assert_eq!(history, expected);
        }
    }

    #[test]
    fn dlss_status_discards_stale_and_unavailable_counts() {
        let prior = recent_presents(0, true, Some((0, 4, 3)));
        assert!(dlss_status(3, 3, Some(prior)).ends_with("4.0x."));
        assert_eq!(recent_presents(prior, false, Some((0, 4, 3))), 0);
        for invalid in [None, Some((1, 2, 1)), Some((0, 0, 1)), Some((0, u32::MAX, 1))] {
            assert_eq!(recent_presents(prior, true, invalid), 0);
        }
    }

    #[test]
    fn input_copy_pool_uses_only_idle_slots() {
        let pool: Vec<_> = (0..COPY_SLOTS).map(Arc::new).collect();
        let mut in_flight = pool.clone();
        assert_eq!(copy_slot(&pool[..COPY_SLOTS - 1], |_| true), Some(CopySlot::New));
        assert_eq!(copy_slot(&pool, |_| true), None);

        let last = COPY_SLOTS - 1;
        in_flight.pop();
        assert_eq!(copy_slot(&pool, |&key| key == last), Some(CopySlot::Reuse(last)));
        assert_eq!(copy_slot(&pool, |&key| key == 0), Some(CopySlot::Replace(last)));
    }

    #[test]
    fn copy_idle_eviction_keeps_in_use_and_recent_entries() {
        assert!(super::should_keep_copy(2, 0, 500, super::COPY_IDLE_FRAMES));
        assert!(super::should_keep_copy(1, 400, 500, super::COPY_IDLE_FRAMES));
        assert!(!super::should_keep_copy(1, 380, 500, super::COPY_IDLE_FRAMES));
        assert!(!super::should_keep_copy(1, 0, 500, super::COPY_IDLE_FRAMES));
    }

    #[test]
    fn idle_list_trim_keeps_in_flight_allocators_and_ignores_device_removal() {
        let mut lists = vec![10u64, 5, 2, 12, 3, 4, 1, 6];
        super::trim_idle_lists(&mut lists, u64::MAX, |&s| s, super::MAX_IDLE_LISTS);
        assert_eq!(lists.len(), 8);
        super::trim_idle_lists(&mut lists, 5, |&s| s, super::MAX_IDLE_LISTS);
        assert_eq!(lists.len(), super::MAX_IDLE_LISTS);
        assert!(lists.contains(&10) && lists.contains(&12));
        let mut busy = vec![10u64, 11, 12, 13, 14, 15, 16, 17];
        super::trim_idle_lists(&mut busy, 5, |&s| s, super::MAX_IDLE_LISTS);
        assert_eq!(busy.len(), 8);
    }

    #[test]
    fn streamline_display_action_pauses_transitions_and_resyncs_on_settle() {
        use super::{StreamlineDisplayAction, streamline_display_action};
        let mut last = 0;
        assert_eq!(streamline_display_action(false, 0, &mut last), StreamlineDisplayAction::Proceed);

        // Borderless move across displays: transition pauses first, then resyncs once settled.
        assert_eq!(streamline_display_action(true, 0, &mut last), StreamlineDisplayAction::PauseTransition);
        assert_eq!(last, 0);
        assert_eq!(streamline_display_action(false, 1, &mut last), StreamlineDisplayAction::ResyncOnSettle);
        assert_eq!(last, 1);
        assert_eq!(streamline_display_action(false, 1, &mut last), StreamlineDisplayAction::Proceed);

        // Windowed or fast move without a PauseTransition frame still triggers a resync.
        assert_eq!(streamline_display_action(false, 2, &mut last), StreamlineDisplayAction::ResyncOnSettle);
        assert_eq!(last, 2);
        assert_eq!(streamline_display_action(false, 2, &mut last), StreamlineDisplayAction::Proceed);

        // Transition that never changed display still pauses during the transition, then proceeds.
        assert_eq!(streamline_display_action(true, 2, &mut last), StreamlineDisplayAction::PauseTransition);
        assert_eq!(streamline_display_action(false, 2, &mut last), StreamlineDisplayAction::Proceed);
    }

    #[test]
    fn frame_interval_reseeds_after_display_change_instead_of_lagging_ema() {
        use std::time::Duration;
        use super::{display_frame_interval, update_frame_interval};
        assert_eq!(display_frame_interval(0), None);
        let hz120 = display_frame_interval(120).unwrap();
        let hz60 = display_frame_interval(60).unwrap();
        assert!((hz120.as_secs_f64() - 1.0 / 120.0).abs() < 1e-6);
        assert!((hz60.as_secs_f64() - 1.0 / 60.0).abs() < 1e-6);

        let mut reseed = false;
        let (smoothed, anew) = update_frame_interval(hz120, hz60, &mut reseed);
        assert!(!anew);
        assert!((smoothed.as_secs_f64() - 0.0125).abs() < 5e-4);

        let mut reseed = true;
        let (snapped, anew) = update_frame_interval(hz120, hz60, &mut reseed);
        assert!(!anew);
        assert!(!reseed);
        assert_eq!(snapped, hz60);

        let (capped, anew) = update_frame_interval(hz60, Duration::from_millis(250), &mut reseed);
        assert!(anew);
        assert_eq!(capped, Duration::from_millis(160));
    }
}
