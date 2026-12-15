//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! from the selected build target or the default `target/shader-replace/`.
//! They are compiled here so no build leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated), plus a separate -Od tiled-shadow variant for affected
//! Blackwell drivers. Validation is on and also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads.
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

#[path = "build_support/shader_output.rs"]
mod shader_output;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_support/shader_output.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    }
    replacements();
    build_id();
}

/// Embeds `NEOVI_BUILD_ID` (set by `scripts/build-release.ps1` to the commit
/// and a per-build nonce; `dev` otherwise) as `BUILD_ID` in `main.rs`. The
/// release script looks for that exact text in the executable it packages,
/// so it cannot ship an executable left over from an earlier build.
fn build_id() {
    println!("cargo:rerun-if-env-changed=NEOVI_BUILD_ID");
    let id = std::env::var("NEOVI_BUILD_ID").ok().filter(|v| !v.is_empty());
    println!("cargo:rustc-env=NEOVI_BUILD_ID={}", id.as_deref().unwrap_or("dev"));
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time (fallback when a shader
/// has an unresolved or dynamic `#include`).
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn fnv1a_update(mut h: u128, bytes: &[u8]) -> u128 {
    const PRIME: u128 = 0x0000000001000000000000000000013b;
    h = bytes.len() as u128 ^ h;
    h = h.wrapping_mul(PRIME);
    for &b in bytes {
        h = (h ^ u128::from(b)).wrapping_mul(PRIME);
    }
    h
}

const FNV_OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;

fn dxc_signature(dxc: &Path) -> Vec<u8> {
    if let Ok(out) = Command::new(dxc).arg("--version").output()
        && out.status.success()
        && !out.stdout.is_empty()
    {
        return out.stdout;
    }
    // Fallback to compiler binary metadata if `--version` is unavailable.
    let meta = std::fs::metadata(dxc).ok();
    let len = meta.as_ref().map_or(0, |m| m.len());
    let mtime = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    format!("{}:{len}:{mtime}", dxc.display()).into_bytes()
}

/// Computes the deterministic content digest across `file` and all files it
/// transitively `#include`s (sorted by relative path). Falls back to hashing
/// all `*.hlsli` / `*.h` files under `shaders_root` when an `#include` cannot
/// be resolved locally.
fn collect_include_files(
    dir: &Path,
    out: &mut Vec<PathBuf>,
) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_include_files(&path, out);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            out.push(path);
        }
    }
}

fn transitive_include_hash(
    file: &Path,
    shaders_root: &Path,
    text_cache: &mut HashMap<PathBuf, Option<Vec<u8>>>,
    visited: &mut HashSet<PathBuf>,
    deps: &mut Vec<PathBuf>,
) -> bool {
    let mut stack = vec![file.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        let bytes = text_cache
            .entry(cur.clone())
            .or_insert_with(|| std::fs::read(&cur).ok())
            .clone();
        let Some(bytes) = bytes else {
            return false;
        };
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return false;
        };
        let parent = cur.parent().unwrap_or(shaders_root);
        for line in text.lines() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("#include") else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(after_quote) = rest.strip_prefix('"') else {
                return false;
            };
            let Some(end) = after_quote.find('"') else {
                return false;
            };
            let rel = &after_quote[..end];
            let candidate = parent.join(rel);
            let target = if candidate.is_file() {
                candidate
            } else {
                let alt = shaders_root.join(rel);
                if alt.is_file() { alt } else { return false }
            };
            deps.push(target.clone());
            stack.push(target);
        }
    }
    true
}

fn read_hash_manifest(path: &Path) -> HashMap<String, String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let mut map = HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('\t')
            && !k.is_empty()
            && v.len() == 32
        {
            map.insert(k.to_owned(), v.to_owned());
        }
    }
    map
}

fn write_hash_manifest(path: &Path, map: &HashMap<String, String>) -> Result<(), String> {
    let mut entries: Vec<(&String, &String)> = map.iter().collect();
    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut body = String::with_capacity(entries.len() * 64);
    for (k, v) in entries {
        body.push_str(k);
        body.push('\t');
        body.push_str(v);
        body.push('\n');
    }
    let tmp = path.with_extension("tsv.part");
    std::fs::write(&tmp, body).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

fn touch_if_older(path: &Path, min_time: Option<SystemTime>) {
    let Some(min_t) = min_time else { return };
    if modified(path).is_some_and(|m| m >= min_t) {
        return;
    }
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = file.set_modified(min_t.max(SystemTime::now()));
    }
}

/// Computes the newest modification time across all files transitively
/// `#include`d by `file`. Falls back conservatively to `fallback_all` if any
/// file cannot be read or any `#include` directive cannot be resolved locally.
fn transitive_include_mtime(
    file: &Path,
    shaders_root: &Path,
    fallback_all: Option<SystemTime>,
    cache: &mut HashMap<PathBuf, Option<SystemTime>>,
    visiting: &mut HashSet<PathBuf>,
) -> Option<SystemTime> {
    if let Some(&cached) = cache.get(file) {
        return cached;
    }
    let key = file.to_path_buf();
    if !visiting.insert(key.clone()) {
        return modified(file);
    }
    let result = (|| {
        let text = match std::fs::read_to_string(file) {
            Ok(t) => t,
            Err(_) => return fallback_all,
        };
        let parent = file.parent().unwrap_or(shaders_root);
        let mut newest: Option<SystemTime> = None;
        for line in text.lines() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("#include") else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(after_quote) = rest.strip_prefix('"') else {
                return fallback_all;
            };
            let Some(end) = after_quote.find('"') else {
                return fallback_all;
            };
            let rel = &after_quote[..end];
            let candidate = parent.join(rel);
            let target = if candidate.is_file() {
                candidate
            } else {
                let alt = shaders_root.join(rel);
                if alt.is_file() { alt } else { return fallback_all }
            };
            newest = newest.max(modified(&target));
            let nested = transitive_include_mtime(&target, shaders_root, fallback_all, cache, visiting);
            newest = newest.max(nested);
        }
        newest
    })();
    visiting.remove(&key);
    cache.insert(key, result);
    result
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(dxc: &Path, from: &Path, to: &Path, profile: &str, opt: &str) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let run = Command::new(dxc)
        .args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", "-enable-16bit-types", opt, "-Qstrip_reflect"])
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

/// The loader checks beside the executable and two directories above it.
/// Only the usual `target/<triple>/<profile>` layout reaches the packager's
/// shader folder that way. Stage the same files beside other Cargo builds.
fn stage_replacements(out: &Path, built: &[PathBuf]) {
    let cargo_out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    // <profile>/build/larp-<hash>/out
    let Some(bin) = cargo_out.ancestors().nth(2)
        .filter(|p| p.ends_with("build")).and_then(Path::parent) else {
        println!("cargo:warning=Cannot locate the profile folder from {}", cargo_out.display());
        return;
    };
    if bin.ancestors().nth(2) == out.parent() {
        return;
    }
    let dir = bin.join("shader-replace");
    println!("cargo:rerun-if-changed={}", dir.display());
    let stage = |dir: &Path, files: &[PathBuf]| {
        if !shader_output::stage(dir, files).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            println!("cargo:warning=Leaving custom shader folder intact: {}", dir.display());
            return false;
        }
        true
    };
    if stage(&dir, built) {
        let sidecar = out.join("nvidia-od").join("191ecaed66eea3b1.compute.dxil");
        if sidecar.is_file() {
            stage(&dir.join("nvidia-od"), &[sidecar]);
        }
    }
}

// The output directory is locked across builds. Within a build every job
// owns a distinct destination (and staging file). Limit parallel DXC memory
// use even on large machines, and keep cargo -j1 serial.
fn compile_pending(jobs: Vec<(String, &Path, PathBuf, &str, &str, String)>, failed: &mut Vec<String>) -> Vec<(String, String)> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let compiler = dxc();
    let workers = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(jobs.len());
    let queue = std::sync::Mutex::new(jobs.into_iter());
    let succeeded = std::sync::Mutex::new(Vec::new());
    let worker = || {
        let mut local_fail = Vec::new();
        let mut local_ok = Vec::new();
        for (key, from, to, profile, opt, digest) in std::iter::from_fn(|| queue.lock().unwrap().next()) {
            match compile(&compiler, from, &to, profile, opt) {
                Ok(()) => local_ok.push((key, digest)),
                Err(err) => local_fail.push(err),
            }
        }
        if !local_ok.is_empty() {
            succeeded.lock().unwrap().extend(local_ok);
        }
        local_fail
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = (1..workers).map(|_| scope.spawn(worker)).collect();
        failed.extend(worker());
        for handle in others {
            failed.extend(handle.join().unwrap());
        }
    });
    failed.sort_unstable();
    succeeded.into_inner().unwrap()
}

fn replacements() {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR"));
    let repo = manifest.ancestors().nth(2).unwrap();
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    println!("cargo:rerun-if-env-changed=NEOVI_BUILD_TARGET");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    let target = std::env::var_os("NEOVI_BUILD_TARGET")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .unwrap_or_else(|| repo.join("target"));
    let out = target.join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    // Debug, release and cross-target builds can share this output.
    // Serialize freshness checks and publication across DXC staging jobs.
    let guard = std::fs::File::options().create(true).truncate(false).read(true).write(true)
        .open(target.join("shader-replace.lock"))
        .expect("open shader replacement build lock");
    guard.lock().expect("lock shader replacement outputs");
    let manifest_path = out.join(".shader-hashes.tsv");
    let mut hashes = read_hash_manifest(&manifest_path);
    let mut hashes_dirty = false;
    let build_rs_bytes = std::fs::read(manifest.join("build.rs")).unwrap_or_default();
    let shader_out_bytes = std::fs::read(manifest.join("build_support/shader_output.rs")).unwrap_or_default();
    let mut common_hash = fnv1a_update(FNV_OFFSET, &build_rs_bytes);
    common_hash = fnv1a_update(common_hash, &shader_out_bytes);
    let mut dxc_sig_cache: Option<Vec<u8>> = None;
    let mut all_inc_files = Vec::new();
    collect_include_files(&shaders, &mut all_inc_files);
    all_inc_files.sort();
    let mut text_cache: HashMap<PathBuf, Option<Vec<u8>>> = HashMap::new();
    let mut all_includes_hash = FNV_OFFSET;
    for inc in &all_inc_files {
        let rel = inc.strip_prefix(&shaders).unwrap_or(inc).to_string_lossy();
        all_includes_hash = fnv1a_update(all_includes_hash, rel.as_bytes());
        let bytes = text_cache
            .entry(inc.clone())
            .or_insert_with(|| std::fs::read(inc).ok())
            .as_deref()
            .unwrap_or(&[]);
        all_includes_hash = fnv1a_update(all_includes_hash, bytes);
    }
    let build_script_mtime = modified(&manifest.join("build.rs"))
        .max(modified(&manifest.join("build_support/shader_output.rs")));
    let mut all_includes = build_script_mtime;
    newest_include(&shaders, &mut all_includes);
    let mut include_cache: HashMap<PathBuf, Option<SystemTime>> = HashMap::new();
    let mut visiting: HashSet<PathBuf> = HashSet::new();
    let mut jobs = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    let mut built = Vec::new();
    let mut compute_digest = |key_path: &Path, profile: &str, opt: &str, text_cache: &mut HashMap<PathBuf, Option<Vec<u8>>>| -> String {
        let sig = dxc_sig_cache.get_or_insert_with(|| dxc_signature(&dxc()));
        let mut h = fnv1a_update(common_hash, sig);
        h = fnv1a_update(h, profile.as_bytes());
        h = fnv1a_update(h, opt.as_bytes());
        let src_bytes = text_cache
            .entry(key_path.to_path_buf())
            .or_insert_with(|| std::fs::read(key_path).ok())
            .clone()
            .unwrap_or_default();
        h = fnv1a_update(h, &src_bytes);
        let mut visited = HashSet::new();
        let mut deps = Vec::new();
        if transitive_include_hash(key_path, &shaders, text_cache, &mut visited, &mut deps) {
            deps.sort();
            deps.dedup();
            for dep in deps {
                let rel = dep.strip_prefix(&shaders).unwrap_or(&dep).to_string_lossy().into_owned();
                h = fnv1a_update(h, rel.as_bytes());
                let bytes = text_cache
                    .entry(dep.clone())
                    .or_insert_with(|| std::fs::read(&dep).ok())
                    .as_deref()
                    .unwrap_or(&[]);
                h = fnv1a_update(h, bytes);
            }
        } else {
            h = fnv1a_update(h, &all_includes_hash.to_le_bytes());
        }
        format!("{h:032x}")
    };
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        // (The interface sidecars of a replacement go with it: without
        // its `.cbvs`, `.srvs`, `.tsrvs` or `.tuavs` the layer refuses a
        // program that binds what they declare.)
        if !matches!(kind, "hlsl" | "views" | "interface" | "cbvs" | "srvs" | "tsrvs" | "tuavs") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        let extension = if kind == "hlsl" { "dxil" } else { kind };
        let rel_out = format!("{name}.{extension}");
        let to = out.join(&rel_out);
        built.push(to.clone());
        if kind != "hlsl" {
            let need_copy = if modified(&to) >= from && to.is_file() {
                false
            } else {
                match (std::fs::read(path), std::fs::read(&to)) {
                    (Ok(src), Ok(dst)) => src != dst,
                    _ => true,
                }
            };
            if need_copy && let Err(e) = std::fs::copy(path, &to) {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let deps = build_script_mtime.max(transitive_include_mtime(
            path,
            &shaders,
            all_includes,
            &mut include_cache,
            &mut visiting,
        ));
        let min_time = from.max(deps);
        let is_valid = |p: &Path| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() >= 32);
        let digest = compute_digest(path, profile, "-O3", &mut text_cache);
        if is_valid(&to) && hashes.get(&rel_out).map(String::as_str) == Some(digest.as_str()) {
            // Keep timestamps aligned after CI cache restores / fresh checkouts.
            touch_if_older(&to, min_time);
        } else {
            jobs.push((rel_out, path.as_path(), to, profile, "-O3", digest));
        }
        if name == "191ecaed66eea3b1.compute" {
            let dir = out.join("nvidia-od");
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            println!("cargo:rerun-if-changed={}", dir.display());
            let od_rel = format!("nvidia-od/{name}.dxil");
            let od = dir.join(format!("{name}.dxil"));
            let od_digest = compute_digest(path, profile, "-Od", &mut text_cache);
            if is_valid(&od) && hashes.get(&od_rel).map(String::as_str) == Some(od_digest.as_str()) {
                touch_if_older(&od, min_time);
            } else {
                jobs.push((od_rel, path.as_path(), od, profile, "-Od", od_digest));
            }
        }
    }
    let succeeded = compile_pending(jobs, &mut failed);
    for (k, v) in succeeded {
        hashes.insert(k, v);
        hashes_dirty = true;
    }
    if hashes_dirty
        && let Err(e) = write_hash_manifest(&manifest_path, &hashes)
    {
        println!("cargo:warning=Could not save shader hash manifest: {e}");
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
    stage_replacements(&out, &built);
}
