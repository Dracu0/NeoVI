//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// Unique L3 cache masks of the largest size that cover at least one core in
/// `fast`, ordered by lowest processor index.
fn largest_cache_domain_masks(caches: &[(u64, u64)], fast: u64) -> Vec<u64> {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return Vec::new();
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    masks
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs, equally sized L3 domains would otherwise be
/// unioned and disable `fast` placement. When `one_domain` is enabled (the
/// default unless `LARP_CCD_PIN=0`), pick the lowest-numbered domain if it can
/// provide all console processors; otherwise preserve the union.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64, one_domain: bool) -> u64 {
    let masks = largest_cache_domain_masks(caches, fast);
    if one_domain
        && masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

/// Parses `LARP_CCD_PIN`: `Some(true)` for on words, `Some(false)` for off
/// words, `None` when unset, empty, or unrecognized.
fn parse_ccd_pin(value: Option<&std::ffi::OsStr>) -> Option<bool> {
    match larp_core::switch::word_in(
        "LARP_CCD_PIN",
        value,
        &["1", "on", "true", "yes", "0", "off", "false", "no"],
    ) {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

fn ccd_pin() -> Option<bool> {
    static PIN: OnceLock<Option<bool>> = OnceLock::new();
    *PIN.get_or_init(|| parse_ccd_pin(std::env::var_os("LARP_CCD_PIN").as_deref()))
}

fn one_domain(pin: Option<bool>) -> bool {
    pin.unwrap_or(true)
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ, or one sufficiently large domain when equal-sized L3 caches
/// span multiple CCDs and `one_domain` is enabled; otherwise all of that class.
/// `None` where the host does not describe its cores or has several processor
/// groups.
fn preload_cores(cores: &[(u8, u64)], caches: &[(u64, u64)]) -> Option<(u64, u64)> {
    let &[(a, first), (b, second)] = caches else { return None };
    if a == b || a == 0 || b == 0 || first & second != 0 || first == 0 || second == 0 {
        return None;
    }
    let (large, small) = if a > b { (first, second) } else { (second, first) };
    let mut seen = 0;
    let mut large_cpus = 0;
    let mut small_cpus = 0;
    for &(_, core) in cores {
        let in_large = core & large != 0;
        let in_small = core & small != 0;
        if core == 0
            || core & seen != 0
            || (in_large && core & large != core)
            || (in_small && core & small != core)
            || (in_large && in_small)
        {
            return None;
        }
        seen |= core;
        let first_sibling = core & core.wrapping_neg();
        if in_large {
            large_cpus |= first_sibling;
        } else if in_small {
            small_cpus |= first_sibling;
        }
    }
    (seen == (first | second) && large_cpus != 0).then_some((large_cpus, small_cpus))
}

fn better(system: usize) -> Option<u64> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .collect();
    if let Some((large, small)) = preload_cores(&cores, &caches)
        && caches.iter().fold(0, |mask, cache| mask | cache.1) == system as u64
    {
        larp_gpu::set_preload_cores(system, large as usize, small as usize);
    }
    let caches: Vec<_> = caches.into_iter().filter(|cache| cache.1 & fast != 0).collect();
    let pin = ccd_pin();
    let one = one_domain(pin);
    let dies = largest_cache_domain_masks(&caches, fast).len();
    let under = largest_cache_mask(&caches, fast, one);
    tracing::info!(
        on = one,
        from = if pin.is_some() { "set" } else { "default" },
        dies,
        effect = if dies > 1 {
            if one {
                "the title is bound to the first die that holds the console's processors, if one does"
            } else {
                "every die's cores stay the title's"
            }
        } else {
            "none on this processor: its fastest cores share one third-level cache"
        },
        "thread placement: one die of several (LARP_CCD_PIN; unset: true)"
    );
    Some(if under & fast != 0 { under & fast } else { fast })
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Fast,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_CORES").as_deref().map(str::trim) {
            Ok("title") => Mode::Title,
            Ok("free") => Mode::Free,
            Ok("fast") | Err(_) => Mode::Fast,
            Ok(other) => {
                tracing::warn!("thread placement: LARP_CORES={other} is none of fast, title and free; fast is used");
                Mode::Fast
            }
        };
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    if let Some(mask) = bound_to() {
        larp_gpu::set_frame_threads(mask.count_ones() as usize);
        larp_gpu::on_frame_thread(frame_thread);
        if background_ecores_mask().is_some() {
            larp_gpu::on_background_thread(bind_background_ecores);
        }
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
}

static BACKGROUND_MASK: AtomicU64 = AtomicU64::new(0);
fn spare_cores(allowed: u64, fast: u64) -> u64 {
    let slow = allowed & !fast;
    if slow.count_ones() >= 4 && (allowed & fast).count_ones() >= 4 { slow } else { 0 }
}

fn background_ecores_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_BG_ECORES").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false" | "OFF" | "FALSE")
        )
    })
}

fn background_ecores_mask() -> Option<usize> {
    if !background_ecores_enabled() {
        return None;
    }
    let bg = BACKGROUND_MASK.load(Relaxed);
    if bg.count_ones() >= 4 {
        Some(bg as usize)
    } else {
        None
    }
}

/// Number of background E-cores available for offload (0 when disabled or non-hybrid).
pub(crate) fn background_ecores_count() -> usize {
    background_ecores_mask().map_or(0, |m| m.count_ones() as usize)
}

/// Binds (`ecores_only = true`) or unbinds (`false`) the current background worker
/// thread onto non-frame E-cores so background decompression/compiles never preempt
/// P-core title/render threads on hybrid CPUs (e.g. i5-14600KF 6P+8E).
pub(crate) fn bind_background_ecores(ecores_only: bool) {
    let Some(bg_mask) = background_ecores_mask() else { return };
    // Restore the worker's original affinity on bulk loads. Its inherited
    // mask may be narrower than the process-wide mask.
    thread_local! { static OLD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    let previous = OLD.get();
    if ecores_only == (previous != 0) { return; }
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let old = set(current_thread(), if ecores_only { bg_mask } else { previous });
    if old == 0 {
        tracing::debug!("thread placement: background affinity request declined");
        return;
    }
    OLD.set(if ecores_only { old } else { 0 });
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if ecores_only && !LOGGED.swap(true, Relaxed) {
        tracing::info!(
            ecores = listed(bg_mask as u64),
            count = bg_mask.count_ones(),
            "thread placement: background decompression & in-world pipeline workers offloaded to E-cores (LARP_BG_ECORES=1)"
        );
    }
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    static BOUND: OnceLock<Option<usize>> = OnceLock::new();
    *BOUND.get_or_init(|| if mode() == Mode::Fast { chosen() } else { None })
}

/// Computes `(wanted, background)` processor masks within `allowed`, or `None`
/// when `better` imposes no subset restriction on `allowed`.
fn select_placement(allowed: u64, better: u64) -> Option<(u64, u64)> {
    // (Inside what the process was started with.)
    let wanted = better & allowed;
    if wanted == 0 || wanted == allowed {
        return None;
    }
    Some((wanted, spare_cores(allowed, wanted)))
}

/// Fewest processors the title's threads are bound to (`fast`); fewer better ones bind nothing.
const MIN_BOUND: u32 = 12;

fn chosen() -> Option<usize> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return None;
    }
    let Some(better) = better(system) else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return None;
    };
    let Some((wanted, background)) = select_placement(allowed as u64, better) else {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return None;
    };
    // The console gives the title 14 processors: squeezed onto fewer (a laptop's
    // four fast cores, Core Ultra 5 class) its threads queue behind each other
    // and the game stutters; the host's scheduler does better with all.
    if wanted.count_ones() < MIN_BOUND {
        tracing::info!(
            better = listed(wanted),
            "thread placement: the host's better cores are too few for the title's threads; nothing is bound"
        );
        return None;
    }
    BACKGROUND_MASK.store(background, Relaxed);
    tracing::info!(
        bound = listed(wanted),
        free = listed(allowed as u64),
        background = ?background_ecores_mask().map(|m| listed(m as u64)),
        "thread placement: selected title and background processors"
    );
    Some(wanted as usize)
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads bound so far: the title's, the layer's frame threads; and binds
/// the host refused.
static BOUND_THREADS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `THREAD_POWER_THROTTLING_STATE` (Windows 11 `SetThreadInformation` class 3).
#[repr(C)]
struct ThreadPowerThrottlingState {
    version: u32,
    control_mask: u32,
    state_mask: u32,
}

fn disable_ecoqos_enabled_from(val: Option<&str>) -> bool {
    !val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn disable_ecoqos_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| disable_ecoqos_enabled_from(std::env::var("LARP_DISABLE_ECOQOS").ok().as_deref()))
}

/// Clears Windows 11 EcoQoS execution-speed throttling on a performance-critical
/// title or frame thread so hybrid Thread Director never parks it in low-power states.
fn disable_thread_ecoqos(thread: *mut c_void) {
    if !disable_ecoqos_enabled() {
        return;
    }
    const THREAD_POWER_THROTTLING: u32 = 3;
    let state = ThreadPowerThrottlingState { version: 1, control_mask: 1, state_mask: 0 };
    let set_info = host!(
        "kernel32.dll",
        "SetThreadInformation": extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32
    );
    let _ = set_info(
        thread,
        THREAD_POWER_THROTTLING,
        (&raw const state).cast(),
        std::mem::size_of::<ThreadPowerThrottlingState>() as u32,
    );
}

/// Binds `thread` to [`bound_to`]'s processors, if any, and disables EcoQoS
/// throttling (`LARP_DISABLE_ECOQOS`, default on).
fn bind(thread: *mut c_void, side: Side) {
    disable_thread_ecoqos(thread);
    let Some(mask) = bound_to() else { return };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Opts the calling thread out of Windows 11 EcoQoS execution-speed throttling
/// (`LARP_DISABLE_ECOQOS`, default on).
pub(crate) fn disable_current_thread_ecoqos() {
    disable_thread_ecoqos(current_thread());
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run and sets the console's floating-point mode. Called first by such a thread.
pub fn title_thread() {
    console_float_mode();
    bind(current_thread(), Side::Title);
}

/// MXCSR's flush-to-zero (results) and denormals-are-zero (inputs) bits.
#[cfg(target_arch = "x86_64")]
const FTZ_DAZ: u32 = 0x8000 | 0x0040;

/// Whether title threads get [`FTZ_DAZ`]: on unless `LARP_DENORMALS=keep`.
fn flush_denormals() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let keep = std::env::var("LARP_DENORMALS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("keep"));
        tracing::info!(
            flush = !keep,
            "title threads: denormal floats flushed to zero as on the console (LARP_DENORMALS=keep turns it off)"
        );
        !keep
    })
}

/// Enables the console's denormal handling to avoid slow subnormal arithmetic
/// in the title's mixer and the XMA decoder.
pub(crate) fn console_float_mode() {
    if !flush_denormals() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr = 0u32;
        // SAFETY: reads and writes this thread's SSE control word; only the
        // two denormal bits change.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack));
            csr |= FTZ_DAZ;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack));
        }
    }
}

/// A title thread's start routine and its parameter, for [`title_start`].
struct Start {
    start: extern "system" fn(*mut c_void) -> u32,
    parameter: *mut c_void,
    track_entry_exit: bool,
}

/// Where a title image's new thread starts: the console's floating point
/// mode first, then the title's own start routine, evicting any tracked
/// thread-entry RVA when the thread exits.
extern "system" fn title_start(start: *mut c_void) -> u32 {
    // SAFETY: made by `CreateThread` below with `Box::into_raw`, for this
    // thread alone.
    let Start { start, parameter, track_entry_exit } = *unsafe { Box::from_raw(start.cast::<Start>()) };
    struct EvictOnExit(bool);
    impl Drop for EvictOnExit {
        fn drop(&mut self) {
            if self.0 {
                // SAFETY: Win32 thread ID query.
                let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                evict_thread_entry(tid);
            }
        }
    }
    let _evict = EvictOnExit(track_entry_exit);
    console_float_mode();
    start(parameter)
}

/// Binds a thread of the layer's that does a frame's work (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 3]> = Mutex::new([0; 3]);
    let now: [u64; 3] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound to the better cores so far: {} title threads, {} of the layer's frame threads; \
         {} binds refused",
        now[0],
        now[1],
        now[2]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// Maps Windows thread ID -> real RAGE 9 thread entry RVA (when started
/// via the known retail build's trampoline at `title+0x2215ea0`) so
/// `SetThreadPriority` can apply per-RVA priority tiering and hybrid audio
/// placement for both real handles and the `GetCurrentThread()` pseudo-handle.
static THREAD_ENTRY_RVA: Mutex<Option<HashMap<u32, usize>>> = Mutex::new(None);

const THREAD_TRAMPOLINE_RVA: usize = 0x221_5ea0;
const TITLE_MIX_WORKER: usize = 0x221_c1f0;
const SUBRENDER_WORKER: usize = 0x43c_4140;
const RENDER_WRAPPER: usize = 0x23c_efb0;
const RENDER_WORKER: usize = 0x23c_efe0;

/// Extracts the real RAGE 9 thread entry RVA from the known retail build's
/// trampoline parameter block `[real_fn, real_arg, handle]` *before* the child
/// thread is created. Returns `None` without dereferencing `parameter` unless
/// `known_base` is set (known build BLAKE3 verified) and `start` matches
/// `known_base + THREAD_TRAMPOLINE_RVA`.
fn extract_thread_entry_rva_for(
    known_base: Option<usize>,
    start: *const c_void,
    parameter: *mut c_void,
) -> Option<usize> {
    let base = known_base?;
    if start.is_null() || parameter.is_null() {
        return None;
    }
    if (start as usize).wrapping_sub(base) != THREAD_TRAMPOLINE_RVA {
        return None;
    }
    // SAFETY: gated on the verified known retail build (`KNOWN_BLAKE3`); the
    // trampoline at `base + 0x221_5ea0` receives `[real_fn, real_arg, handle]`
    // and we read it synchronously before spawning the child thread.
    let real_fn = unsafe { (parameter as *const usize).read_unaligned() };
    Some(real_fn.wrapping_sub(base))
}

fn extract_thread_entry_rva(start: *const c_void, parameter: *mut c_void) -> Option<usize> {
    let base = crate::runtime::main_image()?;
    let known_base = crate::joinwake::known_build_base().filter(|&b| b == base);
    extract_thread_entry_rva_for(known_base, start, parameter)
}

fn thread_id_of(thread: *mut c_void) -> Option<u32> {
    if thread.is_null() {
        return None;
    }
    // SAFETY: `GetThreadId` accepts real thread handles as well as the
    // `GetCurrentThread()` pseudo-handle (`-2`) and returns 0 on error.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetThreadId(thread) };
    (tid != 0).then_some(tid)
}

fn record_thread_entry(tid: u32, rva: usize) {
    if tid == 0 {
        return;
    }
    let mut map = THREAD_ENTRY_RVA.lock().unwrap_or_else(|e| e.into_inner());
    map.get_or_insert_with(HashMap::new).insert(tid, rva);
}

fn lookup_thread_entry(tid: u32) -> Option<usize> {
    if tid == 0 {
        return None;
    }
    THREAD_ENTRY_RVA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&tid).copied())
}

fn evict_thread_entry(tid: u32) {
    if tid == 0 {
        return;
    }
    let mut map = THREAD_ENTRY_RVA.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = map.as_mut() {
        m.remove(&tid);
    }
}

/// Computes the effective Windows thread priority for a title `SetThreadPriority`
/// call, combining per-RVA tiering (Render/Subrender boost, `SysDependency`
/// lowering) with NeoVI's non-realtime cap and `TIME_CRITICAL` (`>= 15`) audio
/// protection.
fn tier_priority(
    rva: Option<usize>,
    priority: i32,
    audio_override: Option<&str>,
    job_override: Option<&str>,
    cap: Option<i32>,
) -> i32 {
    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
    if priority >= THREAD_PRIORITY_TIME_CRITICAL {
        let default = if cap.is_some_and(|max_p| max_p <= 1) {
            2
        } else {
            priority
        };
        return audio_override
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(default);
    }
    let tiered = match rva {
        // Subrender recording workers (0 -> +2 HIGHEST)
        Some(SUBRENDER_WORKER) if priority < 2 => 2,
        // Render thread (+1 -> +2 HIGHEST); `0x23cefb0` tail-calls `0x23cefe0`.
        Some(RENDER_WRAPPER | RENDER_WORKER) if priority < 2 => 2,
        // SysDependency job workers (+2 -> 0 NORMAL on all CPUs, overridable
        // via `LARP_JOB_PRIO`) so `joinwake` job bursts do not preempt
        // Render/Subrender while avoiding BELOW_NORMAL starvation stalls.
        Some(TITLE_MIX_WORKER) if priority == 2 => job_override
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(0),
        _ => priority,
    };
    match cap {
        Some(max_p) if tiered > max_p => max_p,
        _ => tiered,
    }
}

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    // Extract the real entry RVA before creating the thread so the child
    // cannot free or mutate `parameter` before we read it.
    let entry_rva = extract_thread_entry_rva(start, parameter);
    let (start, parameter, wrapped) = if !start.is_null() && (flush_denormals() || entry_rva.is_some()) {
        // SAFETY: the title passes a thread start routine with this signature.
        let routine = unsafe { std::mem::transmute::<*const c_void, extern "system" fn(*mut c_void) -> u32>(start) };
        let wrapped = Box::into_raw(Box::new(Start {
            start: routine,
            parameter,
            track_entry_exit: entry_rva.is_some(),
        }));
        (title_start as *const c_void, wrapped.cast::<c_void>(), Some(wrapped))
    } else {
        (start, parameter, None)
    };
    let bind_before_start = bound_to().is_some();
    let suspend_for_setup = bind_before_start || entry_rva.is_some();
    let host_flags = if suspend_for_setup { flags | CREATE_SUSPENDED } else { flags };
    let thread = create(attributes, stack, start, parameter, host_flags, id);
    if thread.is_null() {
        if let Some(wrapped) = wrapped {
            // SAFETY: Windows did not create a thread to take ownership.
            drop(unsafe { Box::from_raw(wrapped) });
        }
    } else {
        if let Some(rva) = entry_rva
            && let Some(tid) = thread_id_of(thread)
        {
            record_thread_entry(tid, rva);
        }
        if bind_before_start {
            bind(thread, Side::Title);
        }
        if suspend_for_setup && flags & CREATE_SUSPENDED == 0 {
            host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
        }
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

/// Effective logical processor count available to title and frame threads
/// (the bound P-core / L3-domain pool when `LARP_CORES=fast` binds, else total
/// logical processors).
pub fn effective_frame_threads() -> usize {
    bound_to()
        .map(|m| m.count_ones() as usize)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()))
}

/// Caps title thread priority requests on 6-core/12-thread and smaller CPUs
/// (`LARP_TITLE_PRIORITY_MAX`, default `1` = `THREAD_PRIORITY_ABOVE_NORMAL` on
/// <=12 logical processors, unclamped on larger CPUs; MiniXS #501).
fn title_priority_max() -> Option<i32> {
    static MAX: OnceLock<Option<i32>> = OnceLock::new();
    *MAX.get_or_init(|| {
        if let Ok(raw) = std::env::var("LARP_TITLE_PRIORITY_MAX") {
            let s = raw.trim();
            if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
                return None;
            }
            if let Ok(v) = s.parse::<i32>() {
                tracing::info!(max_priority = v, "title thread priority cap set via LARP_TITLE_PRIORITY_MAX");
                return Some(v.clamp(-2, 15));
            }
        }
        let logical = effective_frame_threads();
        if logical <= 12 {
            tracing::info!(
                max_priority = 1,
                logical,
                "title thread priority capped at ABOVE_NORMAL (+1) on <=12T bound/logical pool (MiniXS #501; LARP_TITLE_PRIORITY_MAX=off disables)"
            );
            Some(1)
        } else {
            None
        }
    })
}

fn recording_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|s| {
        let s = s.trim();
        s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
    })
}

/// Opt-in pending timing on this runtime. Adapted from ka1qux/clancy-larp
/// 9be9ccf (GPL-3.0-or-later). Here list resets can be replayed by helpers,
/// so the runner scopes the boost to the title's actual render phases.
pub fn recording_priority_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| recording_opt_in(std::env::var("LARP_RECORD_PRIORITY").ok().as_deref()))
}

/// Preserve the title's priority cap and any priority change during a phase.
/// In particular, a serial phase can run on a thread with other duties.
pub fn with_recording_priority<T>(record: impl FnOnce() -> T) -> T {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};
    if !recording_priority_enabled() {
        return record();
    }
    // SAFETY: the pseudo-handle is used synchronously on the calling thread.
    let thread = unsafe { GetCurrentThread() };
    record_at_priority(
        title_priority_max(),
        || unsafe { GetThreadPriority(thread) },
        |priority| unsafe { SetThreadPriority(thread, priority) != 0 },
        record,
    )
}

fn record_at_priority<T>(
    cap: Option<i32>,
    get: impl Fn() -> i32,
    set: impl Fn(i32) -> bool,
    record: impl FnOnce() -> T,
) -> T {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_HIGHEST;
    let target = cap.map_or(THREAD_PRIORITY_HIGHEST, |max| max.min(THREAD_PRIORITY_HIGHEST));
    let before = get();
    // GetThreadPriority returns i32::MAX on failure, which also skips the raise.
    if before >= target || !set(target) {
        return record();
    }
    struct Restore<F: Fn()>(F);
    impl<F: Fn()> Drop for Restore<F> {
        fn drop(&mut self) {
            (self.0)();
        }
    }
    let _restore = Restore(|| {
        if get() == target && !set(before) {
            static WARNED: OnceLock<()> = OnceLock::new();
            WARNED.get_or_init(|| tracing::warn!("thread placement: could not restore priority after recording"));
        }
    });
    record()
}

/// Applies per-RVA thread priority tiering (boosting Render/Subrender, lowering
/// `SysDependency` job workers) and clamps non-realtime title `SetThreadPriority`
/// requests to [`title_priority_max`], while ALWAYS preserving
/// `THREAD_PRIORITY_TIME_CRITICAL` (`>= 15`) so the title's real-time audio mixer
/// never drops below audio priority (fixes v0.5.0 audio crackle) and placing the
/// mixer off LP-E cores on hybrid CPUs via `SetThreadSelectedCpuSets`.
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
    let tid = thread_id_of(thread);
    let rva = tid.and_then(lookup_thread_entry);
    if rva == Some(TITLE_MIX_WORKER) && priority >= THREAD_PRIORITY_TIME_CRITICAL {
        larp_core::thread_policy::place_audio_thread(
            thread,
            larp_core::thread_policy::AudioThread::Mixer,
            "title audio mixer",
        );
    }
    let audio_override = std::env::var("LARP_AUDIO_PRIO").ok();
    let job_override = std::env::var("LARP_JOB_PRIO").ok();
    let adjusted = tier_priority(
        rva,
        priority,
        audio_override.as_deref(),
        job_override.as_deref(),
        title_priority_max(),
    );
    if priority >= THREAD_PRIORITY_TIME_CRITICAL && adjusted < priority {
        static LOGGED_TC_CAPS: Mutex<Option<std::collections::HashSet<(u32, Option<usize>)>>> =
            Mutex::new(None);
        let key = (tid.unwrap_or(0), rva);
        let first = LOGGED_TC_CAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(std::collections::HashSet::new)
            .insert(key);
        if first {
            tracing::info!(
                tid = key.0,
                rva = ?rva.map(|v| format!("title+{v:#x}")),
                from = priority,
                to = adjusted,
                "TIME_CRITICAL thread priority capped for PC scheduling"
            );
        }
    } else if let Some(rva) = rva
        && adjusted != priority
    {
        tracing::info!(
            entry = format_args!("title+{rva:#x}"),
            from = priority,
            to = adjusted,
            "thread priority adjusted for PC scheduling"
        );
    }
    host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32)(thread, adjusted)
}

/// Keeps Windows wake boosts active when the title tries to disable them.
pub extern "system" fn SetProcessPriorityBoost(process: *mut c_void, disable: i32) -> i32 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| {
        !std::env::var("LARP_PRIORITY_BOOST")
            .is_ok_and(|value| value.trim() == "0" || value.trim().eq_ignore_ascii_case("allow"))
    });
    if keep && disable != 0 {
        tracing::debug!("priority boost: kept Windows wake boosts enabled");
        return 1;
    }
    host!("kernel32.dll", "SetProcessPriorityBoost": extern "system" fn(*mut c_void, i32) -> i32)(process, disable)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
            hle_export!(SetThreadPriority),
            hle_export!(SetProcessPriorityBoost),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_PROCESSORS, largest_cache_mask, one_domain, parse_ccd_pin, select_placement,
    };
    use std::ffi::OsStr;

    #[test]
    fn recording_priority_requires_explicit_opt_in() {
        for value in [None, Some("0"), Some("off"), Some("false"), Some("other")] {
            assert!(!super::recording_opt_in(value));
        }
        for value in [" 1 ", "ON", "true"] {
            assert!(super::recording_opt_in(Some(value)));
        }
    }

    #[test]
    fn recording_priority_respects_title_cap_and_restores_after_nested_phases() {
        use std::cell::Cell;
        for (cap, expected) in [(None, 2), (Some(15), 2), (Some(1), 1), (Some(0), 0), (Some(-2), -2)] {
            let priority = Cell::new(-2);
            let writes = Cell::new(0);
            let get = || priority.get();
            let set = |p| {
                priority.set(p);
                writes.set(writes.get() + 1);
                true
            };
            let result = super::record_at_priority(cap, get, set, || {
                assert_eq!(get(), expected);
                let nested = super::record_at_priority(cap, get, set, get);
                assert_eq!(get(), expected);
                nested
            });
            assert_eq!(result, expected);
            assert_eq!(get(), -2);
            assert_eq!(writes.get(), if expected == -2 { 0 } else { 2 });
        }
    }

    #[test]
    fn recording_priority_leaves_higher_priorities_and_failed_calls_alone() {
        for existing in [2, 15, i32::MAX] {
            let result = super::record_at_priority(None, || existing, |_| panic!("unexpected write"), || 42);
            assert_eq!(result, 42);
        }
        let result = super::record_at_priority(
            None,
            || 0,
            |p| {
                assert_eq!(p, 2);
                false
            },
            || 42,
        );
        assert_eq!(result, 42);
    }

    #[test]
    fn recording_priority_preserves_a_change_during_the_phase() {
        use std::cell::Cell;
        for changed in [-1, 1, 15, i32::MAX] {
            let priority = Cell::new(0);
            super::record_at_priority(
                None,
                || priority.get(),
                |p| {
                    priority.set(p);
                    true
                },
                || {
                    assert_eq!(priority.get(), 2);
                    priority.set(changed);
                },
            );
            assert_eq!(priority.get(), changed);
        }
    }

    #[test]
    fn background_affinity_respects_classes_and_process_restrictions() {
        assert_eq!(super::spare_cores(0xffff, 0x0fff), 0xf000);
        assert_eq!(super::spare_cores(0x7fff, 0x0fff), 0);
        assert_eq!(super::spare_cores(0xffff, 0xffff), 0);
        assert_eq!(super::spare_cores(0xf001, 0x0fff), 0);
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain_by_default() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second, true),
            first
        );
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second, false),
            first | second
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        for one in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, first), (32, second)], first | second, one),
                first | second
            );
        }
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen,
                true
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen,
                true
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        for one in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, first), (96, second)], first | second, one),
                second
            );
        }
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        for one in [false, true] {
            assert_eq!(
                largest_cache_mask(
                    &[(96, larger_cache), (32, smaller_cache)],
                    larger_cache | smaller_cache,
                    one
                ),
                larger_cache
            );
        }
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest, true), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX, true), 0);
    }

    #[test]
    fn dual_ccd_symmetric_placement_offloads_background_to_ccd1() {
        let allowed = 0xffff_ffffu64;
        let ccd0 = 0x0000_ffffu64;
        let ccd1 = 0xffff_0000u64;
        let caches = [(32, ccd1), (32, ccd0)];

        // Default (LARP_CCD_PIN unset): title on CCD0, background offloaded to CCD1.
        let better_default = largest_cache_mask(&caches, allowed, one_domain(None));
        assert_eq!(better_default, ccd0);
        assert_eq!(select_placement(allowed, better_default), Some((ccd0, ccd1)));

        // LARP_CCD_PIN=0: union across both CCDs -> no placement restriction.
        let better_unpinned = largest_cache_mask(&caches, allowed, one_domain(Some(false)));
        assert_eq!(better_unpinned, allowed);
        assert_eq!(select_placement(allowed, better_unpinned), None);

        // Partial process mask on CCD0 + full CCD1 still offloads to CCD1.
        assert_eq!(
            select_placement(ccd1 | 0x000f, better_default),
            Some((0x000f, ccd1))
        );
    }

    #[test]
    fn dual_ccd_asymmetric_x3d_placement_selects_vcache_and_offloads_other_ccd() {
        let allowed = 0xffff_ffffu64;
        let ccd0 = 0x0000_ffffu64;
        let ccd1 = 0xffff_0000u64;

        // 7950X3D / 9950X3D style: V-Cache on CCD0, regular L3 on CCD1.
        for one in [false, true] {
            let better_ccd0 = largest_cache_mask(&[(96, ccd0), (32, ccd1)], allowed, one);
            assert_eq!(better_ccd0, ccd0);
            assert_eq!(select_placement(allowed, better_ccd0), Some((ccd0, ccd1)));

            // V-Cache on CCD1, regular L3 on CCD0.
            let better_ccd1 = largest_cache_mask(&[(32, ccd0), (96, ccd1)], allowed, one);
            assert_eq!(better_ccd1, ccd1);
            assert_eq!(select_placement(allowed, better_ccd1), Some((ccd1, ccd0)));
        }

        // 7900X3D style (6C/12T per CCD): unequal L3 selects the V-Cache CCD even at 12T.
        let half0 = 0x0fffu64;
        let half1 = 0x0fff_0000u64;
        let better_12t = largest_cache_mask(&[(96, half0), (32, half1)], half0 | half1, true);
        assert_eq!(better_12t, half0);
        assert_eq!(
            select_placement(half0 | half1, better_12t),
            Some((half0, half1))
        );
    }

    #[test]
    fn single_ccd_and_hybrid_placement_behave_as_expected() {
        // Single-CCD 8C/16T (e.g. 5800X3D / 7800X3D / 9800X3D): nothing bound, no offload.
        let single = 0xffffu64;
        let better_single = largest_cache_mask(&[(96, single)], single, true);
        assert_eq!(better_single, single);
        assert_eq!(select_placement(single, better_single), None);
        assert_eq!(select_placement(0x00ff, better_single), None);

        // Single-CCD 6C/12T: nothing bound, no offload.
        let single_6c = 0x0fffu64;
        let better_6c = largest_cache_mask(&[(32, single_6c)], single_6c, true);
        assert_eq!(select_placement(single_6c, better_6c), None);

        // Hybrid P+E (e.g. 6P+8E = 12 P-threads + 8 E-threads): P-cores bound, E-cores offloaded.
        let hybrid = 0x000f_ffffu64;
        let p_cores = 0x0fffu64;
        let e_cores = 0x000f_f000u64;
        let better_hybrid = largest_cache_mask(&[(24, hybrid)], p_cores, true);
        assert_eq!(better_hybrid, p_cores);
        assert_eq!(select_placement(hybrid, better_hybrid), Some((p_cores, e_cores)));
    }

    #[test]
    fn ccd_pin_switch_parses_values_and_preserves_default() {
        assert_eq!(parse_ccd_pin(None), None);
        for empty in ["", "   ", "\r\n"] {
            assert_eq!(parse_ccd_pin(Some(OsStr::new(empty))), None, "{empty:?}");
        }
        for on in ["1", "on", "ON", "true", " YES "] {
            assert_eq!(parse_ccd_pin(Some(OsStr::new(on))), Some(true), "{on:?}");
        }
        for off in ["0", "off", "OFF", "false", " no\r"] {
            assert_eq!(parse_ccd_pin(Some(OsStr::new(off))), Some(false), "{off:?}");
        }
        for junk in ["2", "auto", "ccd"] {
            assert_eq!(parse_ccd_pin(Some(OsStr::new(junk))), None, "{junk:?}");
        }
        assert!(one_domain(None));
        assert!(one_domain(Some(true)));
        assert!(!one_domain(Some(false)));
    }

    #[test]
    fn ecoqos_struct_layout_and_switch_parse() {
        assert_eq!(std::mem::size_of::<super::ThreadPowerThrottlingState>(), 12);
        assert!(super::disable_ecoqos_enabled_from(None));
        assert!(super::disable_ecoqos_enabled_from(Some("1")));
        assert!(!super::disable_ecoqos_enabled_from(Some("0")));
        assert!(!super::disable_ecoqos_enabled_from(Some("off")));
    }

    #[test]
    fn rva_priority_tiering_preserves_time_critical_audio_and_tiers_workers() {
        // TIME_CRITICAL (>= 15) stays 15 on >12T (uncapped), caps to HIGHEST (+2) on
        // <=12T (cap <= 1) for both known and unnamed threads, and honors LARP_AUDIO_PRIO.
        assert_eq!(super::tier_priority(Some(super::TITLE_MIX_WORKER), 15, None, None, None), 15);
        assert_eq!(super::tier_priority(None, 15, None, None, None), 15);
        assert_eq!(super::tier_priority(Some(super::TITLE_MIX_WORKER), 15, None, None, Some(1)), 2);
        assert_eq!(super::tier_priority(None, 15, None, None, Some(1)), 2);
        assert_eq!(super::tier_priority(Some(super::TITLE_MIX_WORKER), 15, Some("15"), None, Some(1)), 15);
        assert_eq!(super::tier_priority(None, 15, Some("2"), None, None), 2);

        // Render and Subrender boost to HIGHEST (+2) when uncapped, or respect the <=12T cap (+1).
        assert_eq!(super::tier_priority(Some(super::SUBRENDER_WORKER), 0, None, None, None), 2);
        assert_eq!(super::tier_priority(Some(super::RENDER_WRAPPER), 1, None, None, None), 2);
        assert_eq!(super::tier_priority(Some(super::RENDER_WORKER), 1, None, None, None), 2);
        assert_eq!(super::tier_priority(Some(super::SUBRENDER_WORKER), 0, None, None, Some(1)), 1);

        // SysDependency job workers lower from +2 to 0 (NORMAL) on all CPUs,
        // still overridable via LARP_JOB_PRIO.
        assert_eq!(super::tier_priority(Some(super::TITLE_MIX_WORKER), 2, None, None, None), 0);
        assert_eq!(super::tier_priority(Some(super::TITLE_MIX_WORKER), 2, None, None, Some(1)), 0);
        assert_eq!(super::tier_priority(Some(super::TITLE_MIX_WORKER), 2, None, Some("-1"), Some(1)), -1);
        assert_eq!(super::tier_priority(Some(super::TITLE_MIX_WORKER), 2, None, Some("1"), None), 1);
    }

    #[test]
    fn extract_thread_entry_rva_gates_on_known_build_and_trampoline_rva() {
        let base = 0x1_4000_0000usize;
        let trampoline = (base + super::THREAD_TRAMPOLINE_RVA) as *const std::ffi::c_void;
        let bogus_param = 0x1000usize as *mut std::ffi::c_void;

        // Unknown build must never dereference `parameter`, even if `start` matches.
        assert_eq!(super::extract_thread_entry_rva_for(None, trampoline, bogus_param), None);

        // Wrong start RVA on known build must not dereference `parameter`.
        let other_start = (base + 0x1234) as *const std::ffi::c_void;
        assert_eq!(super::extract_thread_entry_rva_for(Some(base), other_start, bogus_param), None);

        // Null parameter or null start returns None.
        assert_eq!(super::extract_thread_entry_rva_for(Some(base), trampoline, std::ptr::null_mut()), None);
        assert_eq!(super::extract_thread_entry_rva_for(Some(base), std::ptr::null(), bogus_param), None);

        // Known build + matching trampoline extracts `[real_fn, ...]` synchronously.
        let mut block = Box::new([base + super::TITLE_MIX_WORKER, 0xdead_beef, 0]);
        let extracted = super::extract_thread_entry_rva_for(
            Some(base),
            trampoline,
            block.as_mut_ptr().cast::<std::ffi::c_void>(),
        );
        // Freeing the block afterwards does not affect the already-extracted RVA.
        drop(block);
        assert_eq!(extracted, Some(super::TITLE_MIX_WORKER));
    }

    #[test]
    fn thread_entry_rva_keyed_by_tid_supports_pseudo_handle_and_evicts_on_exit() {
        use std::ffi::c_void;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId};

        assert_eq!(super::thread_id_of(std::ptr::null_mut()), None);

        // Run on a dedicated thread so its TID is isolated from other parallel tests.
        let handle = std::thread::spawn(|| {
            // SAFETY: Win32 thread ID / pseudo-handle queries.
            let tid = unsafe { GetCurrentThreadId() };
            let pseudo = unsafe { GetCurrentThread() };
            assert_eq!(super::thread_id_of(pseudo), Some(tid));

            super::record_thread_entry(tid, super::SUBRENDER_WORKER);
            assert_eq!(
                super::thread_id_of(pseudo).and_then(super::lookup_thread_entry),
                Some(super::SUBRENDER_WORKER)
            );

            extern "system" fn dummy_start(param: *mut c_void) -> u32 {
                let expected = param as usize;
                // Entry is still present while the thread body executes.
                // SAFETY: Win32 pseudo-handle query.
                let pseudo = unsafe { GetCurrentThread() };
                assert_eq!(
                    super::thread_id_of(pseudo).and_then(super::lookup_thread_entry),
                    Some(expected)
                );
                7
            }

            let wrapped = Box::into_raw(Box::new(super::Start {
                start: dummy_start,
                parameter: super::SUBRENDER_WORKER as *mut c_void,
                track_entry_exit: true,
            }));
            assert_eq!(super::title_start(wrapped.cast::<c_void>()), 7);

            // Returning from `title_start` must evict the TID so a reused TID is never misclassified.
            assert_eq!(super::lookup_thread_entry(tid), None);
        });
        handle.join().unwrap();
    }
}
