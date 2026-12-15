//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod agility;
mod census;
mod copyback;
mod first_person_fov;
mod heap_events;
mod hooks;
mod inspect;
mod mips;
mod mods;
mod pieces;
mod run;
mod shader;
mod subrender;
mod translate;
mod rain;
mod weather;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// The process's allocator: mimalloc v3 (3.3.2), whose per-thread heaps
/// keep the translation workers and the recording threads from queueing on
/// the system heap's locks. Only Rust's global allocator goes through
/// mimalloc; the title's CRT `malloc`, `XMemVirtualAlloc`, D3D12 and the
/// driver keep the system's heaps and `VirtualAlloc`.
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: larp_gpu::Counting<mimalloc::MiMalloc> = larp_gpu::Counting(mimalloc::MiMalloc);

/// mimalloc commit tuning: purge freed pages at once (`0` ms instead of v3's
/// 1000 ms, overriding the earlier 200 ms setting) and commit page memory on
/// demand (`1`), part of the lower commit charge tuning. `LARP_MIMALLOC_PURGE_DELAY`
/// accepts `-1..=10000` ms or `default` (leaves mimalloc's own 1000 ms);
/// `MIMALLOC_PURGE_DELAY` and `MIMALLOC_PAGE_COMMIT_ON_DEMAND` always win when set.
///
/// Enum ids of `mi_option_e` in the mimalloc v3 the `mimalloc` 0.1.52 /
/// `libmimalloc-sys` 0.1.49 crates build (their default; no `v2` feature here),
/// checked against `c_src/mimalloc/v3/include/mimalloc.h`:
/// `mi_option_purge_delay` = 15, `mi_option_page_commit_on_demand` = 40.
/// Recheck both when bumping `libmimalloc-sys` (v2 has no
/// `page_commit_on_demand`; its option list ends at 38).
#[cfg(windows)]
const MI_OPTION_PURGE_DELAY: i32 = 15;
#[cfg(windows)]
const MI_OPTION_PAGE_COMMIT_ON_DEMAND: i32 = 40;

#[cfg(windows)]
unsafe extern "C" {
    // Exported by the mimalloc library the `mimalloc` crate links (without
    // its `extended` feature the binding is not re-exported).
    fn mi_option_set_default(option: i32, value: std::ffi::c_long);
}

/// Parses `LARP_MIMALLOC_PURGE_DELAY`: unset or empty -> `Some(0)` (immediate
/// purge); `default` -> `None` (keeps mimalloc's own default); `-1..=10000` ->
/// `Some(ms)`; anything else falls back to `Some(0)`.
#[cfg(any(windows, test))]
fn purge_delay_asked(value: Option<&str>) -> Option<i32> {
    match value.map(str::trim) {
        None | Some("") => Some(0),
        Some(v) if v.eq_ignore_ascii_case("default") => None,
        Some(v) => Some(v.parse::<i32>().ok().filter(|ms| (-1..=10_000).contains(ms)).unwrap_or(0)),
    }
}

/// Resolves the purge-delay default to apply, letting `MIMALLOC_PURGE_DELAY`
/// win whenever it is set and non-empty.
#[cfg(any(windows, test))]
fn resolve_purge_delay(mimalloc_env_set: bool, larp_env: Option<&str>) -> Option<i32> {
    if mimalloc_env_set {
        return None;
    }
    purge_delay_asked(larp_env)
}

/// Sets mimalloc's defaults (immediate purge `0` ms unless overridden by
/// `MIMALLOC_PURGE_DELAY` / `LARP_MIMALLOC_PURGE_DELAY`, and page commit on
/// demand `1`). Uses `mi_option_set_default` so `MIMALLOC_*` environment
/// variables still win even when initialized earlier.
#[cfg(windows)]
fn tune_allocator() {
    let mimalloc_env_set = std::env::var_os("MIMALLOC_PURGE_DELAY").is_some_and(|v| !v.is_empty());
    let larp_env = std::env::var("LARP_MIMALLOC_PURGE_DELAY").ok();
    let purge_delay = resolve_purge_delay(mimalloc_env_set, larp_env.as_deref());
    // SAFETY: writes mimalloc's default option table for valid v3 option ids only.
    unsafe {
        if let Some(ms) = purge_delay {
            mi_option_set_default(MI_OPTION_PURGE_DELAY, std::ffi::c_long::from(ms));
        }
        mi_option_set_default(MI_OPTION_PAGE_COMMIT_ON_DEMAND, 1);
    }
}

/// The build's identity (`build.rs` `build_id`), kept in the executable as
/// `NEOVI-BUILD-ID:<id>;` for the release script to check and logged at start.
#[used]
static BUILD_ID: &str = concat!("NEOVI-BUILD-ID:", env!("NEOVI_BUILD_ID"), ";");

#[derive(Parser)]
#[command(
    name = "neovi",
    version,
    about = "NeoVI — Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Replay a private descriptor table trace on the CPU with the title closed.
    #[cfg(feature = "replay")]
    ReplayTables {
        /// Complete .vkt captured with LARP_TABLE_REPLAY_CAPTURE.
        capture: PathBuf,
        /// New directory for the verification report and timing samples.
        #[arg(long)]
        out: PathBuf,
        /// Even number of four-slot control blocks, from 2 through 64.
        #[arg(long, default_value_t = 12)]
        iterations: u32,
        /// Number of worker threads across independent recorded lanes.
        #[arg(long, default_value_t = 1)]
        workers: usize,
    },
    /// Replay one private HDR sharpening capture without starting the title.
    #[cfg(feature = "replay")]
    Replay {
        /// A complete .vkr captured with LARP_REPLAY_CAPTURE.
        capture: PathBuf,
        /// New directory for raw samples, metadata and HLSL.
        #[arg(long)]
        out: PathBuf,
        /// Trusted local compute DXIL. Defaults to the tiled version of the same shader.
        #[arg(long)]
        candidate: Option<PathBuf>,
        /// Even number of ABBA/BAAB blocks in each of A/A and A/B.
        #[arg(long, default_value_t = 24)]
        blocks: u32,
    },
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core; with --pipelines
        /// 3/4 of them, 2 to 24, fewer on low commit headroom).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Pre-warm the gameplay disk shader cache (`LARP_CACHE_DIR/shaders`)
    /// using the exact same host device limits and cache key as `larp run`.
    PrepareShaders {
        paths: Vec<PathBuf>,
        /// Also warm host D3D12 pipelines for each translated shader (alias for full).
        #[arg(long, conflicts_with = "prepare_mode")]
        pipelines: bool,
        /// Choose offline preparation. Without either flag, only translate shaders.
        #[arg(long, value_enum)]
        prepare_mode: Option<translate::PrepareMode>,
        /// Worker threads. Pipeline checks default to 3/4 of logical CPUs,
        /// capped at 24 (8 on AMD). Low memory can reduce concurrency.
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Target in MB for lowering texture and geometry category budgets,
        /// relative to the console's streaming pool. The native total pool
        /// stays available for required loads. The title drops levels to fit
        /// the category targets.
        #[arg(long, value_name = "MB")]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB")]
        card_budget: Option<u64>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
    /// Put NVIDIA's shader heap setting into this program's driver profile
    /// (`larp-gpu` `nvprofile.rs`). Exit code 0 set, 1 failed, 2 needs
    /// administrator rights, 3 nothing to do here.
    // VILauncher reports the hyphenated spelling (#668).
    #[command(visible_alias = "nv-profile")]
    Nvprofile,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// Declares the process Per-Monitor V2 DPI aware before any window is created.
/// A process that declares nothing is given a work area and monitor scaled down
/// by Windows display scaling (125%, 150%), so the title's window is fitted to
/// that and DWM stretches it back up (a blurry picture). Returns whether it was
/// set.
///
/// Ported from GimzzyLarp af0ce7fb3c (GPL-3.0-or-later).
#[cfg(windows)]
fn dpi_aware() -> bool {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetProcessDpiAwarenessContext(context: isize) -> i32;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR_V2: isize = -4;
    // SAFETY: takes a documented constant context handle and touches no Rust memory.
    unsafe { SetProcessDpiAwarenessContext(PER_MONITOR_V2) != 0 }
}

fn main() -> Result<()> {
    #[cfg(windows)]
    tune_allocator();
    // Before any window: keep the title's window, work area, and swap chain in physical pixels.
    #[cfg(windows)]
    let dpi_aware = dpi_aware();
    larp_core::logging::init();
    #[cfg(windows)]
    tracing::info!(
        per_monitor_v2 = dpi_aware,
        "start: DPI awareness (false: already set, e.g. by compatibility settings, or refused)"
    );
    // Before any window: disable IMM32 and TSF input methods for all threads in
    // the game process so Shift/CapsLock never pops up a CJK IME composition or
    // candidate window over gameplay (`LARP_KEEP_IME=1` opts out).
    #[cfg(windows)]
    {
        let ime = larp_gpu::disable_process_ime();
        tracing::info!(
            suppressed = ime.suppressed,
            imm32_disabled = ime.imm32_disabled,
            tsf_disabled = ime.tsf_disabled,
            "start: IME suppression (set LARP_KEEP_IME=1 to keep system IME)"
        );
    }
    // The baseline launcher inspects this marker before starting a v3 binary
    // on older CPUs. Leave custom builds targeting a lower baseline alone.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "f16c",
        target_feature = "fma",
        target_feature = "lzcnt",
        target_feature = "movbe",
        target_feature = "popcnt",
        target_feature = "sse4.2",
        target_feature = "cmpxchg16b",
    ))]
    std::hint::black_box("NEOVI-CPU:x86-64-v3;");
    // Logs the whole marker so link-time optimisation cannot drop its text.
    tracing::info!(build = std::hint::black_box(BUILD_ID), "neovi build");
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
    let cli = Cli::parse();
    match cli.command {
        #[cfg(feature = "replay")]
        Command::ReplayTables { capture, out, iterations, workers } => {
            larp_gpu::tablefill::replay::run(&capture, &out, iterations, workers)
                .map_err(anyhow::Error::msg)
        }
        #[cfg(feature = "replay")]
        Command::Replay { capture, out, candidate, blocks } => {
            larp_gpu::sharpen::replay::run(&capture, &out, candidate.as_deref(), blocks)
                .map_err(anyhow::Error::msg)
        }
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = std::env::var("LARP_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                larp_hle::translate_as_host(n);
            }
            if pipelines {
                larp_loader::report_unhandled_crashes();
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::PrepareShaders {
            paths,
            pipelines,
            prepare_mode,
            jobs,
        } => {
            use translate::PrepareMode;
            // Include the faulting module in the launcher's current-run diagnostics.
            larp_loader::report_unhandled_crashes();
            let mode = prepare_mode.unwrap_or(if pipelines { PrepareMode::Full } else { PrepareMode::Fast });
            translate::prepare_shaders(paths, mode, jobs)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            title_args,
        } => {
            // Reserve the low-4GiB cushion before mods, their proxies, and
            // driver libraries map into the process and fragment low address
            // space (ported from clancy ae6837132e, GPL-3.0-or-later).
            // Mods load before the title is mapped and started, as LarpCity's do.
            if execute {
                larp_hle::modules::xmem::reserve_low4g_cushion();
                mods::start_ultrawide(exe.parent());
                mods::load_mods();
            }
            run::run(&exe, unimplemented, strict, execute, console, stream_budget, card_budget, &title_args)
        }
        Command::Config => show_config(),
        Command::Nvprofile => std::process::exit(larp_hle::nvprofile::command()),
    }
}

fn show_config() -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = larp_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let game = larp_core::Config::load()?.game_dir;
    anyhow::ensure!(game.is_some(), "no paths given and LARP_GAME_DIR is not set");
    Ok(game.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::ErrorKind;

    #[test]
    fn nvprofile_answers_to_nv_profile_too() {
        for name in ["nvprofile", "nv-profile"] {
            let cli = Cli::try_parse_from(["neovi", name]).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(matches!(cli.command, Command::Nvprofile), "{name}");
            let help = Cli::try_parse_from(["neovi", name, "--help"]).err().expect("subcommand help");
            assert_eq!(help.kind(), ErrorKind::DisplayHelp, "{name}");
        }
        assert!(Cli::try_parse_from(["neovi", "nv_profile"]).is_err());
    }

    #[test]
    fn nvprofile_alias_is_visible_in_help() {
        let help = Cli::try_parse_from(["neovi", "--help"]).err().expect("top-level help");
        assert_eq!(help.kind(), ErrorKind::DisplayHelp);
        let text = help.to_string();
        assert!(text.split_whitespace().any(|word| word == "nvprofile"), "{text}");
        assert!(text.contains("nv-profile"), "{text}");
    }

    #[test]
    fn purge_delay_defaults_to_zero_and_respects_overrides() {
        assert_eq!(purge_delay_asked(None), Some(0));
        assert_eq!(purge_delay_asked(Some("")), Some(0));
        assert_eq!(purge_delay_asked(Some(" ")), Some(0));
        assert_eq!(purge_delay_asked(Some("default")), None);
        assert_eq!(purge_delay_asked(Some(" Default ")), None);
        assert_eq!(purge_delay_asked(Some("0")), Some(0));
        assert_eq!(purge_delay_asked(Some("250")), Some(250));
        assert_eq!(purge_delay_asked(Some(" 10000 ")), Some(10_000));
        assert_eq!(purge_delay_asked(Some("-1")), Some(-1));
        assert_eq!(purge_delay_asked(Some("-2")), Some(0));
        assert_eq!(purge_delay_asked(Some("10001")), Some(0));
        assert_eq!(purge_delay_asked(Some("soon")), Some(0));

        assert_eq!(resolve_purge_delay(false, None), Some(0));
        assert_eq!(resolve_purge_delay(false, Some("250")), Some(250));
        assert_eq!(resolve_purge_delay(false, Some("default")), None);
        assert_eq!(resolve_purge_delay(true, None), None);
        assert_eq!(resolve_purge_delay(true, Some("250")), None);
    }
}
