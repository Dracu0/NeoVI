//! Offline shader preparation. Scan large files in windows across priority-ordered
//! parallel scanners and dispatch largest distinct containers first to workers.
use std::collections::{BinaryHeap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use larp_hle::modules::d3d12x;
use larp_shader::HwStage;
use larp_shader::emit::{self, host};

use super::{VertexStubs, check_pipeline, lock, open_host, worker_threads};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum PrepareMode {
    /// Translate shaders without the additional D3D12 pipeline checks.
    Fast,
    /// Also warm compute and shaders from previously drawn graphics pipelines.
    Balanced,
    /// Request a host pipeline for every successfully translated shader.
    Full,
}

impl PrepareMode {
    /// The title's listed pipelines made for their blobs
    /// (`larp_gpu::pipeline::prepare_listed`): Balanced those a run holds the
    /// title for, Full every one.
    fn listed_scope(self) -> Option<larp_gpu::pipeline::PrepareScope> {
        match self {
            Self::Fast => None,
            Self::Balanced => Some(larp_gpu::pipeline::PrepareScope::Needed),
            Self::Full => Some(larp_gpu::pipeline::PrepareScope::All),
        }
    }

    fn wants_pipeline(self, stage: HwStage, drawn: bool) -> bool {
        match self {
            Self::Fast => false,
            Self::Balanced => matches!(stage, HwStage::Cs) || drawn,
            Self::Full => true,
        }
    }
}

const MAX_BYTES: usize = 256 << 20;

struct QueuedShader {
    bytes: Vec<u8>,
    hash: blake3::Hash,
    drawn: bool,
    seq: u64,
}

impl PartialEq for QueuedShader {
    fn eq(&self, other: &Self) -> bool {
        self.bytes.len() == other.bytes.len() && self.seq == other.seq
    }
}

impl Eq for QueuedShader {}

impl Ord for QueuedShader {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Largest container first (LPT); break ties FIFO for determinism.
        self.bytes
            .len()
            .cmp(&other.bytes.len())
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for QueuedShader {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
struct State {
    waiting: BinaryHeap<QueuedShader>,
    next_seq: u64,
    // Includes containers being processed. Admit a single oversized item alone.
    bytes: usize,
    active: usize,
    closed: bool,
}

#[derive(Default)]
struct Queue {
    state: Mutex<State>,
    ready: Condvar,
    space: Condvar,
}

impl Queue {
    fn push(&self, bytes: Vec<u8>, hash: blake3::Hash, drawn: bool, limit: usize) -> Result<()> {
        let q = lock(&self.state);
        let mut q = self
            .space
            .wait_while(q, |q| {
                !q.closed && q.bytes != 0 && bytes.capacity() > limit.saturating_sub(q.bytes)
            })
            .unwrap_or_else(|e| e.into_inner());
        anyhow::ensure!(!q.closed, "shader worker exited during discovery");
        q.bytes += bytes.capacity();
        let seq = q.next_seq;
        q.next_seq += 1;
        q.waiting.push(QueuedShader {
            bytes,
            hash,
            drawn,
            seq,
        });
        self.ready.notify_one();
        Ok(())
    }

    fn take(&self, slots: &impl Fn() -> usize) -> Option<QueuedShader> {
        let q = lock(&self.state);
        let mut q = self
            .ready
            .wait_while(q, |q| {
                if q.waiting.is_empty() {
                    !q.closed
                } else {
                    q.active >= slots().max(1)
                }
            })
            .unwrap_or_else(|e| e.into_inner());
        let item = q.waiting.pop()?;
        q.active += 1;
        Some(item)
    }

    fn finish(&self, size: usize) {
        let mut q = lock(&self.state);
        q.bytes -= size;
        q.active -= 1;
        // Wake all blocked scanners so a smaller push isn't stuck behind a larger one.
        self.space.notify_all();
        // Another worker may have been held back by a low commit limit.
        self.ready.notify_one();
    }
}

// Close on EOF and on unwinding either side. A failed worker must not leave
// discovery blocked on the byte budget, or peers waiting for an active slot.
struct Close<'a>(&'a Queue);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        let mut q = lock(&self.0.state);
        q.closed = true;
        if std::thread::panicking() {
            q.waiting.clear();
        }
        self.0.ready.notify_all();
        self.0.space.notify_all();
    }
}

#[derive(Default)]
struct Stats {
    done: usize,
    skipped: usize,
    pipelines: usize,
    failed_pipelines: usize,
    shader_time: Duration,
    pipeline_time: Duration,
    total: Option<usize>,
}

impl Stats {
    // Fast mode, policy exclusions and failed translations never attempt a
    // pipeline. A driver rejection does not undo a successful translation.
    fn record_pipeline(&mut self, made: Option<bool>) {
        match made {
            Some(true) => self.pipelines += 1,
            Some(false) => self.failed_pipelines += 1,
            None => {}
        }
    }

    // The total is exact only at EOF. Serialize progress with completions so
    // delayed workers cannot move the launcher's counter backwards.
    fn report(&self) {
        if let Some(total) = self.total {
            println!("PROGRESS {}/{total}", self.done);
            let _ = std::io::stdout().flush();
        }
    }
}

// An inaccessible game file is skippable. Running out of memory means
// preparation is incomplete and must surface to the launcher.
fn check_read(path: &Path, result: std::io::Result<()>) -> Result<()> {
    if let Err(error) = result
        && error.kind() == std::io::ErrorKind::OutOfMemory
    {
        return Err(anyhow::Error::new(error)
            .context(format!("out of memory scanning shaders in {}", path.display())));
    }
    Ok(())
}

fn file_priority(path: &Path) -> u8 {
    if path
        .file_name()
        .is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().contains("shader"))
    {
        return 0;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("exe") || ext.eq_ignore_ascii_case("dll") => 1,
        Some(ext) if ext.eq_ignore_ascii_case("ttpf") => 3,
        _ => 2,
    }
}

fn prioritized_files(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut files: Vec<(PathBuf, u8, u64)> = super::input_files(paths)
        .map(|entry| {
            let size = entry.metadata().map_or(0, |m| m.len());
            let path = entry.into_path();
            let tier = file_priority(&path);
            (path, tier, size)
        })
        .collect();
    // Tier 0 (shader archives) and Tier 1 (exe/dll) run first so translation
    // workers saturate immediately; Tier 2 runs smallest-first; Tier 3 (.ttpf
    // texture databases) scans last in parallel while workers are already busy.
    files.sort_by_key(|(_, tier, size)| (*tier, if *tier == 2 { *size } else { 0 }));
    files.into_iter().map(|(path, _, _)| path).collect()
}

struct SeenSet {
    shards: [Mutex<HashSet<blake3::Hash>>; 16],
    count: AtomicUsize,
}

impl SeenSet {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(HashSet::new())),
            count: AtomicUsize::new(0),
        }
    }

    fn insert(&self, hash: blake3::Hash) -> bool {
        let shard = (hash.as_bytes()[0] & 0x0f) as usize;
        let fresh = lock(&self.shards[shard]).insert(hash);
        if fresh {
            self.count.fetch_add(1, Ordering::Relaxed);
        }
        fresh
    }

    fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }
}

fn scan_parallel(
    paths: &[PathBuf],
    scanner_threads: usize,
    submit: impl Fn(Vec<u8>, blake3::Hash) -> Result<()> + Sync,
    report: impl Fn(usize, usize) + Sync,
) -> Result<(usize, Duration)> {
    let files = prioritized_files(paths);
    if files.is_empty() {
        return Ok((0, Duration::ZERO));
    }
    let scanners = scanner_threads.max(1).min(files.len());
    let seen = SeenSet::new();
    let next = AtomicUsize::new(0);
    let scanned_files = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let hashing_ns = AtomicU64::new(0);
    let last_report = Mutex::new(Instant::now());

    let files = &files;
    let seen = &seen;
    let next = &next;
    let scanned_files = &scanned_files;
    let failed = &failed;
    let first_error = &first_error;
    let hashing_ns = &hashing_ns;
    let last_report = &last_report;
    let submit = &submit;
    let report = &report;

    let run_worker = || {
        let record_error = |err: anyhow::Error| {
            let mut slot = lock(first_error);
            if slot.is_none() {
                *slot = Some(err);
            }
            failed.store(true, Ordering::Release);
        };
        let maybe_report = |files_done: usize, unique: usize| match last_report.try_lock() {
            Ok(mut last) if last.elapsed() >= Duration::from_secs(2) => {
                report(files_done, unique);
                *last = Instant::now();
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut last = e.into_inner();
                if last.elapsed() >= Duration::from_secs(2) {
                    report(files_done, unique);
                    *last = Instant::now();
                }
            }
            _ => {}
        };
        let mut local_hashing = Duration::ZERO;
        while !failed.load(Ordering::Acquire) {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            let Some(path) = files.get(idx) else {
                break;
            };
            // Keep skipping unreadable files. A stopped worker queue or OOM, however,
            // must interrupt all scanners and propagate the original error.
            let mut submitted = Ok(());
            let read = super::discovery::visit(path, |bytes| {
                if failed.load(Ordering::Acquire) {
                    return false;
                }
                let before = Instant::now();
                let hash = blake3::hash(&bytes);
                let fresh = seen.insert(hash);
                local_hashing += before.elapsed();
                if fresh {
                    submitted = submit(bytes.into_owned(), hash);
                }
                let in_flight = (scanned_files.load(Ordering::Relaxed) + 1).min(files.len());
                maybe_report(in_flight, seen.len());
                submitted.is_ok() && !failed.load(Ordering::Acquire)
            });
            if let Err(err) = submitted {
                record_error(err);
                break;
            }
            if let Err(err) = check_read(path, read) {
                record_error(err);
                break;
            }
            let done = scanned_files.fetch_add(1, Ordering::Relaxed) + 1;
            maybe_report(done, seen.len());
        }
        hashing_ns.fetch_add(
            local_hashing.as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
    };

    if scanners == 1 {
        run_worker();
    } else {
        std::thread::scope(|scope| {
            for _ in 1..scanners {
                scope.spawn(run_worker);
            }
            run_worker();
        });
    }

    if let Some(err) = lock(first_error).take() {
        return Err(err);
    }
    Ok((
        seen.len(),
        Duration::from_nanos(hashing_ns.load(Ordering::Relaxed)),
    ))
}

#[cfg(test)]
fn scan(
    paths: &[PathBuf],
    submit: impl FnMut(Vec<u8>, blake3::Hash) -> Result<()> + Send,
    report: impl FnMut(usize, usize) + Send,
) -> Result<(usize, Duration)> {
    let submit = Mutex::new(submit);
    let report = Mutex::new(report);
    scan_parallel(
        paths,
        1,
        |bytes, hash| {
            let mut f = lock(&submit);
            f(bytes, hash)
        },
        |files, unique| {
            let mut f = lock(&report);
            f(files, unique);
        },
    )
}

pub fn prepare_shaders(paths: Vec<PathBuf>, mode: PrepareMode, jobs: Option<usize>) -> Result<()> {
    let pipelines = mode != PrepareMode::Fast;
    let paths = crate::default_paths(paths)?;
    let cfg = larp_core::Config::load()?;
    let cache_dir = cfg.cache_subdir("shaders")?;
    d3d12x::use_shader_cache(cache_dir.clone());
    d3d12x::set_shader_cache_durable(true);
    d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // Before the first translation: the screen effects the game's run keeps
    // change some programs, and so the blobs of their pipelines.
    if let Some(settings) = settings_file(&cfg, cfg.game_dir.as_deref().or(paths.first().map(PathBuf::as_path))) {
        larp_hle::settings::ask_screen_effects_from(&settings);
    }
    // With the title's list of an earlier run, its own pipelines are made
    // (after the shaders), and the per-shader check with stub stages, whose
    // blobs no run reads, is not.
    let listed = mode
        .listed_scope()
        .filter(|_| real_pipelines(std::env::var("LARP_PREPARE_PIPELINES").ok().as_deref()))
        .filter(|_| larp_gpu::pipeline::has_listed_pipelines());
    if !pipelines || listed.is_some() {
        d3d12x::prepare_host_for_cache();
    }
    let device = open_host(pipelines && listed.is_none(), larp_gpu::shader_cache::pipeline_host)?
        .map(|h| (h, host::stub_ps()));

    println!("cache_dir    {}", cache_dir.display());
    println!(
        "host         wave32={} view_heap_limit={} view_title_limit={}",
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::view_heap_limit(),
        larp_shader::emit::view_title_limit()
    );
    println!("containers   scanning for shaders");
    let _ = std::io::stdout().flush();

    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    // This pool starts before discovery, so unlike a batch it cannot cap
    // an excessive --jobs value by the number of containers in advance.
    let amd = emit::host_is_amd();
    let threads = worker_threads(jobs, logical, pipelines, amd, |n| n).min(logical.max(24));
    let scanners = (logical / 4).clamp(2, 6);
    let slots = || larp_gpu::pipeline::compile_slots(threads);
    let queue = Queue::default();
    let stats = Mutex::new(Stats::default());
    let stubs = VertexStubs::default();
    let start = Instant::now();
    let drawn = if mode == PrepareMode::Balanced {
        larp_gpu::pipeline::drawn_shaders_to_prepare()
    } else {
        HashSet::new()
    };
    let history = start.elapsed();
    let blocked_ns = AtomicU64::new(0);
    let ((total, hashing), discovery) = std::thread::scope(|scope| -> Result<_> {
        let _producer = Close(&queue);
        super::spawn_workers(scope, threads, || {
            let _worker = Close(&queue);
            while let Some(item) = queue.take(&slots) {
                let QueuedShader {
                    bytes,
                    hash,
                    drawn: used,
                    ..
                } = item;
                let size = bytes.capacity();
                let before = Instant::now();
                let shader = d3d12x::warm_container_hashed(&bytes, hash.as_bytes());
                let shader_time = before.elapsed();
                let mut pipeline_time = Duration::ZERO;
                let mut made = None;
                if let (Ok(shader), Some(device)) = (&shader, &device)
                    && mode.wants_pipeline(shader.stage, used)
                    && (!amd || !larp_gpu::pipeline::left_out_on_amd(&hash.to_hex()[..16]))
                {
                    let before = Instant::now();
                    made = Some(check_pipeline(device, shader, &stubs).is_ok());
                    pipeline_time = before.elapsed();
                }
                drop(bytes);
                queue.finish(size);
                let mut s = lock(&stats);
                s.done += 1;
                s.skipped += usize::from(shader.is_err());
                s.record_pipeline(made);
                s.shader_time += shader_time;
                s.pipeline_time += pipeline_time;
                if s.done.is_multiple_of(64) || s.total == Some(s.done) {
                    s.report();
                }
            }
        })?;
        let scan_start = Instant::now();
        let counts = scan_parallel(
            &paths,
            scanners,
            |bytes, hash| {
                let used = !drawn.is_empty() && drawn.contains(&hash.to_hex()[..16]);
                let before = Instant::now();
                // Keep the queue small when pressure has throttled workers.
                let budget = if slots() <= 2 {
                    MAX_BYTES / 8
                } else {
                    MAX_BYTES
                };
                queue.push(bytes, hash, used, budget)?;
                blocked_ns.fetch_add(
                    before.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    Ordering::Relaxed,
                );
                Ok(())
            },
            |files, unique| {
                println!(
                    "containers   scanning for shaders (files scanned: {files}, unique shaders: {unique}, processed: {})",
                    lock(&stats).done
                );
                let _ = std::io::stdout().flush();
            },
        )?;
        let mut s = lock(&stats);
        s.total = Some(counts.0);
        s.report();
        Ok((counts, scan_start.elapsed()))
    })?;
    d3d12x::flush_shader_cache();

    let mut s = stats.into_inner().unwrap();
    let mut listed_ms = 0;
    if let Some(scope) = listed {
        let limit = std::env::var("LARP_PREPARE_PIPELINE_LIMIT").ok().and_then(|v| v.trim().parse().ok());
        println!("pipelines    preparing the title's listed pipelines ({scope:?})");
        let _ = std::io::stdout().flush();
        let report = |done: u64, total: u64| {
            println!("PROGRESS {done}/{total}");
            let _ = std::io::stdout().flush();
        };
        match larp_gpu::pipeline::prepare_listed(scope, threads, limit, &report) {
            Some(p) => {
                println!(
                    "pipelines    {} of {} listed ({:?}): {} already on disk, {} made, {} from a blob, {} failed, {} left out, {} ms",
                    p.chosen, p.listed, scope, p.on_disk, p.made, p.loaded, p.failed, p.left_out, p.ms
                );
                s.pipelines = (p.on_disk + p.made + p.loaded) as usize;
                s.failed_pipelines = p.failed as usize;
                listed_ms = p.ms;
            }
            None => println!("pipelines    none prepared (no host device or no readable list)"),
        }
    }

    if total == 0 {
        println!("prepared     0/0 shaders (no shader containers found)");
        return Ok(());
    }
    let blocked = Duration::from_nanos(blocked_ns.load(Ordering::Relaxed));
    if s.failed_pipelines != 0 {
        eprintln!(
            "Shader preparation: {} pipeline checks failed. These pipelines may need to compile during play.",
            s.failed_pipelines,
        );
    }
    let (hits, misses) = d3d12x::shader_cache_stats();
    println!(
        "timing       wall_ms={} scan_ms={} dedup_ms={} enqueue_ms={} shader_worker_ms={} pipeline_worker_ms={} listed_pipelines_ms={listed_ms} workers={threads} mode={mode:?} history_ms={}",
        start.elapsed().as_millis(),
        discovery.as_millis(),
        hashing.as_millis(),
        blocked.as_millis(),
        s.shader_time.as_millis(),
        s.pipeline_time.as_millis(),
        history.as_millis(),
    );
    println!(
        "prepared     {}/{total} shaders ({hits} cached, {misses} newly translated, {} pipelines, {} skipped)",
        s.done - s.skipped,
        s.pipelines,
        s.skipped,
    );
    Ok(())
}

/// The settings file a run of the title in `game_dir` reads (`larp run`: its
/// data folder's `<title id>/settings.ini`), without making any folder.
fn settings_file(cfg: &larp_core::Config, game_dir: Option<&Path>) -> Option<PathBuf> {
    let game_dir = game_dir.filter(|d| d.is_dir())?;
    let manifest = std::fs::read_to_string(game_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    Some(cfg.data_dir.join(format!("{:08X}", title.id)).join("settings.ini"))
}

/// Whether the title's listed pipelines are made (`LARP_PREPARE_PIPELINES`):
/// unless it says `stub` (or `0`, `off`), the older check with stub stages.
fn real_pipelines(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "stub" | "0" | "off" | "false" | "no"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_shader::Container;

    #[test]
    fn pipeline_counts_separate_failures_from_skips() {
        let mut s = Stats::default();
        for result in [None, Some(false), Some(true), None, Some(true)] {
            s.record_pipeline(result);
        }
        assert_eq!((s.pipelines, s.failed_pipelines, s.skipped), (2, 1, 0));
    }

    #[test]
    fn balanced_makes_what_a_run_needs_and_full_every_listed_pipeline() {
        use larp_gpu::pipeline::PrepareScope;
        assert_eq!(PrepareMode::Fast.listed_scope(), None);
        assert_eq!(PrepareMode::Balanced.listed_scope(), Some(PrepareScope::Needed));
        assert_eq!(PrepareMode::Full.listed_scope(), Some(PrepareScope::All));
    }

    #[test]
    fn the_settings_file_is_the_runs_and_nothing_is_made_for_it() -> std::io::Result<()> {
        let root = std::env::temp_dir().join(format!("neovi-settings-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let game = root.join("game");
        std::fs::create_dir_all(&game)?;
        let cfg = larp_core::Config { game_dir: None, cache_dir: root.join("cache"), data_dir: root.join("data") };
        // No manifest: title id 0, as `larp run` has it.
        assert_eq!(settings_file(&cfg, Some(&game)), Some(cfg.data_dir.join("00000000").join("settings.ini")));
        std::fs::write(
            game.join("MicrosoftGame.config"),
            "<Game><TitleId>7952987A</TitleId></Game>",
        )?;
        assert_eq!(settings_file(&cfg, Some(&game)), Some(cfg.data_dir.join("7952987A").join("settings.ini")));
        assert!(!cfg.data_dir.exists(), "no folder is made for the lookup");
        assert_eq!(settings_file(&cfg, Some(&game.join("missing"))), None);
        assert_eq!(settings_file(&cfg, None), None);
        std::fs::remove_dir_all(&root)
    }

    #[test]
    fn the_listed_pipelines_are_made_unless_the_stub_check_is_asked() {
        for value in [None, Some(""), Some("1"), Some("real"), Some("on")] {
            assert!(real_pipelines(value), "{value:?}");
        }
        for value in ["stub", "STUB", "0", "off", " false ", "no"] {
            assert!(!real_pipelines(Some(value)), "{value}");
        }
    }

    #[test]
    fn modes_select_only_the_requested_host_work() {
        use PrepareMode::*;
        assert!(!Fast.wants_pipeline(HwStage::Cs, true));
        assert!(Balanced.wants_pipeline(HwStage::Cs, false));
        assert!(Balanced.wants_pipeline(HwStage::Vs, true));
        assert!(!Balanced.wants_pipeline(HwStage::Vs, false));
        assert!(!Balanced.wants_pipeline(HwStage::Ms, false));
        assert!(Full.wants_pipeline(HwStage::Ms, false));
    }

    #[test]
    fn legacy_flags_and_mode_selection_are_unambiguous() {
        use clap::Parser;
        let parse = |args: &[&str]| {
            crate::Cli::try_parse_from(
                ["neovi", "prepare-shaders"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
        };
        assert!(parse(&[]).is_ok());
        assert!(parse(&["--pipelines"]).is_ok());
        for mode in ["fast", "balanced", "full"] {
            assert!(parse(&["--prepare-mode", mode, "--jobs", "8"]).is_ok());
        }
        assert!(parse(&["--prepare-mode", "unknown"]).is_err());
        assert!(parse(&["--prepare-mode", "fast", "--pipelines"]).is_err());
    }

    #[test]
    fn unreadable_files_are_skipped_but_allocation_failure_stops_preparation() {
        use std::io::{Error, ErrorKind};

        let path = std::path::Path::new("large.rpf");
        check_read(path, Err(Error::from(ErrorKind::PermissionDenied))).unwrap();
        let err = check_read(path, Err(Error::from(ErrorKind::OutOfMemory))).unwrap_err();
        assert!(err.to_string().contains("large.rpf"));
        assert_eq!(err.downcast_ref::<Error>().unwrap().kind(), ErrorKind::OutOfMemory);
    }

    #[test]
    fn scan_stops_at_the_first_rejected_job_for_small_and_windowed_files() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("neovi-stop-{}-{nonce}", std::process::id()));
        for offset in [0, (1 << 20) - 2] {
            let mut data = vec![0; offset];
            for id in 1..=2 {
                let mut shader = [0u8; 32];
                shader[..4].copy_from_slice(b"DXBC");
                shader[4] = id;
                shader[24] = 32;
                data.extend(shader);
            }
            std::fs::write(&path, data)?;
            let mut ids = Vec::new();
            let result = scan(
                std::slice::from_ref(&path),
                |bytes, _| {
                    ids.push(bytes[4]);
                    anyhow::bail!("queue closed")
                },
                |_, _| {},
            );
            std::fs::remove_file(&path)?;
            assert_eq!(result.unwrap_err().to_string(), "queue closed");
            assert_eq!(ids, [1]);
        }
        Ok(())
    }

    #[test]
    fn scan_submits_each_distinct_container_once() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("neovi-scan-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root)?;
        let mut shader = [0u8; 32];
        shader[..4].copy_from_slice(b"DXBC");
        shader[24] = 32;
        let first = root.join("first");
        let other = root.join("other");
        let copy = root.join("copy");
        std::fs::write(&first, shader)?;
        std::fs::write(&other, b"invalid DXBC")?;
        std::fs::write(&copy, [shader, shader].concat())?;

        let paths = [first.clone(), other.clone(), copy.clone()];
        let mut prepared = Vec::new();
        let (n, _) = scan(
            &paths,
            |bytes, _| {
                prepared.push(bytes);
                Ok(())
            },
            |_, _| {},
        )
        .unwrap();
        assert_eq!(n, 1);
        assert_eq!(prepared, [shader]);
        std::fs::remove_file(first)?;
        std::fs::remove_file(other)?;
        std::fs::remove_file(copy)?;
        std::fs::remove_dir(root)
    }

    #[test]
    fn scan_finds_packed_shaders_in_nested_files() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let root =
            std::env::temp_dir().join(format!("neovi-packed-{}-{nonce}", std::process::id()));
        let dir = root.join("nested");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("archive");
        // A raw deflate stream containing a 32-byte DXBC header with no parts.
        let archive = b"SGD5\x00\x32\x17\0\0\0\xe7\xdc\x0d\0\x17\0\0\0\x20\0\0\0\x73\x89\x70\x72\x66\xc0\x02\x14\xa0\x34\x00";
        std::fs::write(&path, archive)?;
        let paths = [root.clone()];
        let mut prepared = Vec::new();
        assert_eq!(
            scan(
                &paths,
                |bytes, _| {
                    prepared.push(bytes);
                    Ok(())
                },
                |_, _| {}
            )
            .unwrap()
            .0,
            1
        );
        assert_eq!(prepared.len(), 1);
        assert_eq!(Container::parse(&prepared[0]).unwrap().size, 32);
        std::fs::remove_file(path)?;
        std::fs::remove_dir(dir)?;
        std::fs::remove_dir(root)
    }

    #[test]
    fn empty_scan_ends_immediately() {
        let (count, _) = scan(&[], |_, _| unreachable!(), |_, _| unreachable!()).unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn oversized_job_runs_alone_and_eof_drains_pending_work() {
        let q = Queue::default();
        let dummy = blake3::hash(&[]);
        std::thread::scope(|scope| {
            let _producer = Close(&q);
            scope.spawn(|| {
                let _worker = Close(&q);
                let mut sizes = Vec::new();
                while let Some(item) = q.take(&|| 1) {
                    sizes.push(item.bytes.len());
                    let s = lock(&q.state);
                    assert!(s.bytes <= 100 || (s.bytes == item.bytes.len() && s.waiting.is_empty()));
                    drop(s);
                    q.finish(item.bytes.capacity());
                }
                assert_eq!(sizes, [40, 40, 40, 10, 200, 5]);
            });
            for size in [40, 40, 40, 10, 200, 5] {
                q.push(vec![0; size], dummy, false, 100).unwrap();
            }
        });
        assert_eq!(lock(&q.state).bytes, 0);
    }

    #[test]
    fn a_stopped_worker_releases_a_blocked_producer() {
        let q = Queue::default();
        let dummy = blake3::hash(&[]);
        q.push(vec![0; 32], dummy, false, 32).unwrap();
        std::thread::scope(|scope| {
            let blocked = scope.spawn(|| q.push(vec![0; 32], dummy, false, 32));
            drop(Close(&q));
            assert!(blocked.join().unwrap().is_err());
        });
    }

    #[test]
    fn workers_drain_queue_when_memory_limits_change() {
        let q = Queue::default();
        let dummy = blake3::hash(&[]);
        let count = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let _producer = Close(&q);
            for _ in 0..4 {
                scope.spawn(|| {
                    let _worker = Close(&q);
                    while let Some(item) = q.take(&|| count.load(Ordering::Relaxed) % 4) {
                        count.fetch_add(1, Ordering::Relaxed);
                        q.finish(item.bytes.capacity());
                    }
                });
            }
            for _ in 0..1000 {
                q.push(vec![0; 8], dummy, false, 64).unwrap();
            }
        });
        assert_eq!(count.into_inner(), 1000);
    }

    #[test]
    fn queue_schedules_largest_containers_first_with_fifo_tie_break() {
        let q = Queue::default();
        for (id, size) in [(1u8, 16usize), (2, 64), (3, 32), (4, 64), (5, 8)] {
            let mut bytes = vec![0u8; size];
            bytes[0] = id;
            let hash = blake3::hash(&bytes);
            q.push(bytes, hash, id == 4, 1024).unwrap();
        }
        drop(Close(&q));
        let mut order = Vec::new();
        while let Some(item) = q.take(&|| 1) {
            assert_eq!(item.hash, blake3::hash(&item.bytes));
            assert_eq!(item.drawn, item.bytes[0] == 4);
            order.push((item.bytes[0], item.bytes.len()));
            q.finish(item.bytes.capacity());
        }
        assert_eq!(order, [(2, 64), (4, 64), (3, 32), (1, 16), (5, 8)]);
        assert_eq!(lock(&q.state).bytes, 0);
    }

    #[test]
    fn prioritized_files_orders_shaders_executables_others_then_ttpf() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("neovi-prio-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root)?;
        let specs = [
            ("textures_00.ttpf", 50usize),
            ("misc_big.rpf", 100),
            ("misc_small.rpf", 10),
            ("XboxBvhBuilder.dll", 40),
            ("game.exe", 60),
            ("shaders.rpf", 200),
            ("Shaders_Extra.bin", 30),
        ];
        for (name, len) in specs {
            std::fs::write(root.join(name), vec![0u8; len])?;
        }

        let ordered = prioritized_files(std::slice::from_ref(&root));
        let names: Vec<String> = ordered
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), specs.len());
        let tier0: HashSet<&str> = names[0..2].iter().map(String::as_str).collect();
        assert_eq!(tier0, HashSet::from(["shaders.rpf", "Shaders_Extra.bin"]));
        let tier1: HashSet<&str> = names[2..4].iter().map(String::as_str).collect();
        assert_eq!(tier1, HashSet::from(["XboxBvhBuilder.dll", "game.exe"]));
        assert_eq!(&names[4..6], ["misc_small.rpf", "misc_big.rpf"]);
        assert_eq!(names[6], "textures_00.ttpf");

        for (name, _) in specs {
            std::fs::remove_file(root.join(name))?;
        }
        std::fs::remove_dir(root)
    }

    #[test]
    fn scan_parallel_deduplicates_across_files_and_propagates_errors() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("neovi-par-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root)?;
        let make_shader = |id: u8| {
            let mut s = [0u8; 32];
            s[..4].copy_from_slice(b"DXBC");
            s[4] = id;
            s[24] = 32;
            s
        };
        let s1 = make_shader(1);
        let s2 = make_shader(2);
        let s3 = make_shader(3);
        let files = [
            ("shaders.rpf", [s1, s2].concat()),
            ("game.exe", [s2, s3].concat()),
            ("extra.bin", s1.to_vec()),
            ("textures.ttpf", [s3, s1].concat()),
        ];
        for (name, data) in &files {
            std::fs::write(root.join(name), data)?;
        }

        let got = Mutex::new(Vec::new());
        let (count, _) = scan_parallel(
            std::slice::from_ref(&root),
            4,
            |bytes, hash| {
                assert_eq!(hash, blake3::hash(&bytes));
                lock(&got).push(bytes[4]);
                Ok(())
            },
            |_, _| {},
        )
        .unwrap();
        let mut ids = got.into_inner().unwrap();
        ids.sort_unstable();
        assert_eq!(count, 3);
        assert_eq!(ids, [1, 2, 3]);

        let err = scan_parallel(
            std::slice::from_ref(&root),
            4,
            |_, _| anyhow::bail!("worker stopped"),
            |_, _| {},
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "worker stopped");

        for (name, _) in &files {
            std::fs::remove_file(root.join(name))?;
        }
        std::fs::remove_dir(root)
    }
}
