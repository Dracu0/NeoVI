//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry is `blobs/<first two hex digits>/<the rest>` beside the
//!   library's file: a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written by sharded workers (at the compiling workers'
//!   priority while the title is held for its pipelines, below normal in
//!   play), to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The locks shared with
//!   creation are the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call, and the count of
//!   bytes queued ([`ByteGate`]), which a pipeline worker waits on, before
//!   it takes the map, while the queue is full (at most 256 MiB, or an
//!   eighth of the commit and physical RAM headroom); a title thread does not wait, and its
//!   blob is then not kept. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
    DXGI_ERROR_DRIVER_INTERNAL_ERROR,
};
use windows::core::{Error, HRESULT};

/// The cache's folder for pipelines: the entries in `blobs/` under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The entries' folder: one of its own with the GPU capture library in
/// the process, which the host takes no other run's pipelines with
/// (`crate::pix`), under vkd3d-proton one for each host the blobs are made
/// for ([`vkd3d_host`]), and on native Windows scoped to adapter, driver,
/// loaded D3D12 runtime bytes, and mode (`blobs-windows-v2-...`) with
/// one-time `adopt_v1` rename migration from legacy `blobs/`
/// (Darner 7716f34cb6, GPL-3.0-or-later).
fn entries() -> Option<&'static Path> {
    static ENTRIES: OnceLock<PathBuf> = OnceLock::new();
    let dir = DIR.get()?;
    Some(
        ENTRIES
            .get_or_init(|| {
                if crate::pix::capturing() {
                    dir.join("blobs-pix")
                } else if let Some(host) = vkd3d_host() {
                    dir.join(format!("blobs-{host}"))
                } else if let Some(folder) = native_windows_folder() {
                    adopt_v1(dir, &dir.join(folder))
                } else {
                    dir.join("blobs")
                }
            })
            .as_path(),
    )
}

fn format_windows_v2_folder(adapter: &str, driver: &str, runtime: &str, mode: &str) -> String {
    format!("blobs-windows-v2-{adapter}-{driver}-{runtime}-{mode}")
}

// Portable builds unpack the same Agility SDK under different release paths.
// Only fall back to path isolation if we cannot fingerprint the DLL.
fn hash_runtime_file(hasher: &mut blake3::Hasher, path: &Path) {
    let mut contents = blake3::Hasher::new();
    match std::fs::File::open(path).and_then(|file| contents.update_reader(file).map(|h| h.finalize())) {
        Ok(digest) => {
            hasher.update(digest.as_bytes());
        }
        Err(_) => {
            hasher.update(b"unreadable:");
            hasher.update(path.as_os_str().as_encoded_bytes());
        }
    }
}

fn runtime_modules_hash() -> String {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut hasher = blake3::Hasher::new();
    for name in ["d3d12.dll", "D3D12Core.dll"] {
        hasher.update(name.as_bytes());
        hasher.update(b":");
        let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
        // SAFETY: NUL-terminated DLL name; no reference is taken.
        let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
        if handle.is_null() {
            hasher.update(b"not-loaded\0");
            continue;
        }
        let mut path = vec![0u16; ROOM];
        // SAFETY: valid module handle and buffer of length ROOM.
        let len = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
        let Some(slice) = path.get(..len).filter(|s| !s.is_empty() && s.len() < ROOM) else {
            hasher.update(b"no-path\0");
            continue;
        };
        let path = PathBuf::from(std::ffi::OsString::from_wide(slice));
        hash_runtime_file(&mut hasher, &path);
        hasher.update(b"\0");
    }
    hasher.finalize().to_hex()[..16].to_owned()
}

fn native_windows_folder() -> Option<String> {
    if crate::host::on_wine() {
        return None;
    }
    let host = crate::host::host()?;
    let desc = host.nr_adapter()?;
    let adapter = format!(
        "{:04x}{:04x}-{:08x}-{:02x}",
        desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision
    );
    let driver = {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIDevice, IDXGIFactory4,
        };
        use windows::core::Interface;
        // SAFETY: plain DXGI queries on the live host device's adapter LUID.
        let ver = unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()))
                .and_then(|a| a.CheckInterfaceSupport(&IDXGIDevice::IID))
                .ok()
        };
        match ver {
            Some(v) => {
                let u = v as u64;
                format!("{}.{}.{}.{}", (u >> 48) & 0xffff, (u >> 32) & 0xffff, (u >> 16) & 0xffff, u & 0xffff)
            }
            None => "unknown".to_owned(),
        }
    };
    let runtime = runtime_modules_hash();
    let mode = if std::env::var_os("LARP_D3D12_DEBUG").is_some_and(|v| v != "0") {
        "debug"
    } else {
        "normal"
    };
    Some(format_windows_v2_folder(&adapter, &driver, &runtime, mode))
}

/// Adopts legacy `dir/blobs` into `target` by atomic rename on first run with
/// Windows v2 scoping. Leaves `blobs/` completely intact if `target` already
/// exists or if the rename fails.
fn adopt_v1(dir: &Path, target: &Path) -> PathBuf {
    let legacy = dir.join("blobs");
    if target.exists() || !legacy.is_dir() {
        return target.to_path_buf();
    }
    match std::fs::rename(&legacy, target) {
        Ok(()) => {
            tracing::info!(
                from = %legacy.display(),
                to = %target.display(),
                "pipeline blobs: adopted legacy blobs folder into Windows v2 scope"
            );
            target.to_path_buf()
        }
        Err(error) => {
            tracing::warn!(
                from = %legacy.display(),
                to = %target.display(),
                %error,
                "pipeline blobs: could not rename legacy blobs folder; keeping legacy folder intact"
            );
            legacy
        }
    }
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            let ptr = unsafe { blob.GetBufferPointer() }.cast::<u8>();
            let len = unsafe { blob.GetBufferSize() };
            if ptr.is_null() || len < 48 || len > isize::MAX as usize {
                return None;
            }
            // SAFETY: non-null, bounded slice alive until `blob` drops.
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            Some([&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    static CREATED_SAVE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = CREATED_SAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
    match super::manifest::flush() {
        Some(Ok(entries)) => tracing::debug!(entries, "pipeline warm manifest: saved for the next start"),
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline warm manifest: not saved"),
        None => {}
    }
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
/// Detects Proton 11.0-3's broken vkd3d-proton build on Wine + NVIDIA early
/// (exit 79) rather than crashing inside `vkCreateComputePipelines`
/// (Darner cbb97532f1, GPL-3.0-or-later). Set `LARP_ALLOW_PROTON_11_0_3=1`
/// to bypass when running a patched vkd3d-proton inside Proton 11.0-3.
fn detect_broken_proton_11_0_3(
    proton_version: Option<&str>,
    compat_version_file: Option<&str>,
) -> bool {
    let matches_broken = |text: &str| {
        text.split_whitespace()
            .any(|tok| tok == "11.0-3" || tok.starts_with("11.0-3-") || tok.contains("proton-11.0-3"))
    };
    proton_version.is_some_and(matches_broken) || compat_version_file.is_some_and(matches_broken)
}

fn check_broken_proton_nvidia() {
    if !crate::host::on_wine() {
        return;
    }
    if std::env::var_os("LARP_ALLOW_PROTON_11_0_3").is_some_and(|v| v == "1") {
        return;
    }
    let is_nvidia = crate::host::host()
        .and_then(|h| h.nr_adapter())
        .is_some_and(|d| d.VendorId == 0x10de);
    if !is_nvidia {
        return;
    }
    let proton_env = std::env::var("PROTON_VERSION").ok();
    let compat_ver = std::env::var_os("STEAM_COMPAT_TOOL_PATHS").and_then(|paths| {
        for p in std::env::split_paths(&paths) {
            let ver = p.join("version");
            if let Ok(text) = std::fs::read_to_string(ver) {
                return Some(text);
            }
        }
        None
    });
    if detect_broken_proton_11_0_3(proton_env.as_deref(), compat_ver.as_deref()) {
        tracing::error!(
            "Proton 11.0-3's bundled vkd3d-proton crashes NVIDIA drivers inside vkCreateComputePipelines. \
             Switch to another Proton version (or update vkd3d-proton and set LARP_ALLOW_PROTON_11_0_3=1)."
        );
        eprintln!(
            "error: Proton 11.0-3's bundled vkd3d-proton crashes NVIDIA drivers inside vkCreateComputePipelines. \
             Switch to another Proton version (or set LARP_ALLOW_PROTON_11_0_3=1 to override)."
        );
        std::process::exit(79);
    }
}

pub(crate) fn prepare_host() {
    if crate::host::on_wine() {
        check_broken_proton_nvidia();
    }
    if DIR.get().is_none() || !crate::host::on_wine() {
        return;
    }
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if config.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return;
    }
    let config = if config.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{config},{APP_CACHE}") };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
type DriverCall = (u32, &'static str, String, u64);
static CALLS: Mutex<Vec<DriverCall>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// Whether this thread is currently inside a driver pipeline creation call.
    static IN_CALL: Cell<bool> = const { Cell::new(false) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
pub(super) fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// The pipeline this thread is currently creating inside the driver, if any.
/// Safe to invoke from a crash handler: touches only thread-local state with
/// no locks (Darner d085413cbf, GPL-3.0-or-later).
pub fn making_on_this_thread() -> Option<String> {
    IN_CALL.with(|in_call| {
        if !in_call.get() {
            return None;
        }
        LABEL.with(|label| {
            let text = label.try_borrow().ok()?;
            (!text.is_empty()).then(|| text.clone())
        })
    })
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, bool, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let prev_in_call = IN_CALL.with(|flag| flag.replace(true));
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, prev_in_call, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        IN_CALL.with(|flag| flag.set(self.2));
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    describe_calls(&calls, 0)
}

/// The progress thread must not wait on a worker or format under its lock.
pub(super) fn stall_note() -> String {
    stall_snapshot(&CALLS)
}

fn stall_snapshot(registry: &Mutex<Vec<DriverCall>>) -> String {
    let Ok(calls) = registry.try_lock() else {
        return "pipeline calls unavailable".into();
    };
    let visible = calls.len().min(4);
    let omitted = calls.len() - visible;
    let snapshot = calls[..visible].to_vec();
    drop(calls);
    describe_calls(&snapshot, omitted)
}

fn describe_calls(calls: &[DriverCall], omitted: usize) -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    if omitted > 0 {
        let _ = write!(text, ", {omitted} more");
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

#[cfg(test)]
fn validated_payload(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() <= HEADER || &bytes[..8] != TAG {
        return None;
    }
    let payload = &bytes[HEADER..];
    let expected = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    (expected == payload.len() as u64
        && bytes[16..HEADER] == blake3::hash(payload).as_bytes()[..16])
        .then_some(payload)
}

fn hex_pair(pair: &[u8; 2]) -> Option<u8> {
    let digit = |b: u8| char::from(b).to_digit(16).map(|n| n as u8);
    Some((digit(pair[0])? << 4) | digit(pair[1])?)
}

fn parse_hex<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let (pairs, remainder) = hex.as_bytes().as_chunks::<2>();
    if pairs.len() != N || !remainder.is_empty() {
        return None;
    }
    let mut bytes = [0; N];
    for (byte, pair) in bytes.iter_mut().zip(pairs) {
        *byte = hex_pair(pair)?;
    }
    Some(bytes)
}

/// O(1) identity hasher for 16-byte BLAKE3 key prefixes in [`DiskIndex`].
/// Keys are already uniformly distributed cryptographic digests; reading the
/// first 8 bytes directly (and folding the upper 8 bytes when present so the
/// shared shard-prefix byte in `key[0]` never clusters low `hashbrown` bits)
/// avoids per-lookup SipHash overhead.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let word = if let Some((lo, rest)) = bytes.split_first_chunk::<8>() {
            let mut v = u64::from_ne_bytes(*lo);
            if let Some(hi) = rest.first_chunk::<8>() {
                v ^= u64::from_ne_bytes(*hi);
            }
            v
        } else {
            let mut buf = [0u8; 8];
            buf[..bytes.len()].copy_from_slice(bytes);
            u64::from_ne_bytes(buf)
        };
        self.0 ^= word;
    }
}

type KeySet = HashSet<[u8; 16], BuildHasherDefault<IdentityHasher>>;

fn scan_thread_count(bucket_count: usize, logical: usize) -> usize {
    bucket_count.min(logical.clamp(1, 16))
}

/// The 256 pipeline key prefixes. The scan records candidate files from
/// directory metadata; a normal load verifies the header and payload hash.
struct DiskIndex([RwLock<KeySet>; 256]);

impl DiskIndex {
    fn scan(dir: &Path) -> Self {
        let index = Self(std::array::from_fn(|_| RwLock::new(KeySet::default())));
        let Ok(entries) = std::fs::read_dir(dir) else {
            return index;
        };
        let buckets: Vec<_> = entries
            .flatten()
            .filter_map(|entry| {
                if !entry.file_type().ok()?.is_dir() {
                    return None;
                }
                let [prefix] = parse_hex(entry.file_name().to_str()?)?;
                Some((prefix, entry.path()))
            })
            .collect();

        let next = AtomicUsize::new(0);
        let scan_buckets = || {
            while let Some((prefix, path)) = buckets.get(next.fetch_add(1, Relaxed)) {
                let Ok(entries) = std::fs::read_dir(path) else {
                    continue;
                };
                let keys: Vec<_> = entries
                    .flatten()
                    .filter_map(|entry| {
                        let name = entry.file_name();
                        let suffix: [u8; 15] = parse_hex(name.to_str()?)?;
                        if !entry
                            .metadata()
                            .is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
                        {
                            return None;
                        }
                        let mut key = [0; 16];
                        key[0] = *prefix;
                        key[1..].copy_from_slice(&suffix);
                        Some(key)
                    })
                    .collect();
                index.0[usize::from(*prefix)]
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(keys);
            }
        };
        let logical = std::thread::available_parallelism().map_or(8, |n| n.get());
        let threads = scan_thread_count(buckets.len(), logical);
        std::thread::scope(|scope| {
            for _ in 1..threads {
                let _ = std::thread::Builder::new().spawn_scoped(scope, &scan_buckets);
            }
            scan_buckets();
        });
        index
    }

    fn contains(&self, key: &[u8; 16]) -> bool {
        self.0[usize::from(key[0])]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key)
    }

    fn insert(&self, key: [u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key);
    }

    fn remove(&self, key: &[u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
    }
}

static DISK_INDEX: OnceLock<DiskIndex> = OnceLock::new();

fn disk_index(dir: &Path) -> &'static DiskIndex {
    DISK_INDEX.get_or_init(|| DiskIndex::scan(dir))
}

fn invalidate_indexed(name: &str) {
    if let (Some(dir), Some(key)) = (entries(), parse_hex(name)) {
        disk_index(dir).remove(&key);
    }
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// The last graphics or mesh pipeline name for the warm manifest
    /// on this thread ([`take_last_name`]).
    static LAST_NAME: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Takes the graphics or mesh pipeline name recorded for the warm manifest
/// on this thread, whether made, loaded or passed over.
pub(crate) fn take_last_name() -> Option<String> {
    LAST_NAME.with(|name| name.borrow_mut().take())
}

/// The folder this run's blobs are kept in, if a cache folder is configured.
pub(crate) fn entries_dir() -> Option<&'static Path> {
    entries()
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Offline preparation (`super::make::prepare_listed`) wants only blobs on
/// disk: a compute pipeline with its blob there is passed over too.
static PREPARING: AtomicBool = AtomicBool::new(false);

/// This process prepares pipelines offline, for their blobs alone
/// ([`PREPARING`]).
#[allow(dead_code)]
pub(crate) fn preparing() {
    PREPARING.store(true, Release);
}

/// Opt-in full BLAKE3 payload verification before warming passes over a
/// pipeline (`LARP_VERIFY_BLOBS=1`; default OFF for fast metadata-only warm
/// startup). Adapted from GimzzyLarp 390efd3c4e, GPL-3.0-or-later.
fn parse_verify_blobs(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn verify_blobs_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_verify_blobs(std::env::var("LARP_VERIFY_BLOBS").ok().as_deref()))
}

fn on_disk_for_warm(name: &str) -> bool {
    if QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains_key(name)) {
        return true;
    }
    if verify_blobs_enabled() {
        if let Some(dir) = entries()
            && let Some(key) = parse_hex(name)
            && let Some(pack) = super::pso_pack::for_dir(dir)
            && pack.contains(&key)
        {
            if pack.read(&key).is_some() {
                return true;
            }
            COUNTS.damaged.fetch_add(1, Relaxed);
        }
        if valid_payload(name) {
            return true;
        }
        invalidate_indexed(name);
        return false;
    }
    on_disk(name)
}

/// Record the name once for the manifest and check the cache when warming.
/// A compute pipeline always needs its host object in a run (offline
/// preparation excepted, [`PREPARING`]) and never uses the manifest.
fn pass_over_if_on_disk(kind: &str, name: &str) -> bool {
    if kind == "compute" {
        if PREPARING.load(Acquire) && WARMING.get().0 && on_disk_for_warm(name) {
            WARMING.set((true, true));
            return true;
        }
        return false;
    }
    LAST_NAME.with(|last| *last.borrow_mut() = Some(name.to_owned()));
    if WARMING.get().0 && on_disk_for_warm(name) {
        WARMING.set((true, true));
        return true;
    }
    false
}

/// Checks whether the decoded 16-byte pipeline blob name is already in the
/// on-disk index without locking `QUEUED` or counting unpersisted queued writes.
/// Returns `None` if `DISK_INDEX` has not been scanned yet, avoiding a directory
/// walk while callers hold `SHARED`.
pub(crate) fn indexed_on_disk_hex16_if_ready(key: &[u8; 16]) -> Option<bool> {
    Some(DISK_INDEX.get()?.contains(key))
}

/// Checks whether the decoded 16-byte pipeline blob name is already indexed on
/// disk (unlike [`on_disk`], does not lock `QUEUED` or count unpersisted queued writes).
pub(crate) fn indexed_on_disk_hex16(key: &[u8; 16]) -> bool {
    let Some(dir) = entries() else { return false };
    disk_index(dir).contains(key)
}

/// Whether the entry named `name` is queued for the writer or on disk at
/// its full header's length (a damaged one is found when it is read).
pub(crate) fn on_disk(name: &str) -> bool {
    if QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains_key(name)) {
        return true;
    }
    let Some(dir) = entries() else { return false };
    if let Some(key) = parse_hex(name) {
        if let Some(pack) = super::pso_pack::for_dir(dir)
            && pack.contains(&key)
        {
            return true;
        }
        return disk_index(dir).contains(&key);
    }
    std::fs::metadata(path_of(dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(Arc<[u8]>),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

fn read_blob_file(path: &Path) -> Found {
    use std::io::Read;
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Found::Absent,
        Err(_) => return Found::Damaged,
    };
    let mut header = [0u8; HEADER];
    if file.read_exact(&mut header).is_err() || &header[..8] != TAG {
        return Found::Damaged;
    }
    let expected = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let Some(file_len) = file.metadata().ok().and_then(|m| m.len().checked_sub(HEADER as u64)) else {
        return Found::Damaged;
    };
    if expected == 0 || expected != file_len {
        return Found::Damaged;
    }
    let Ok(len) = usize::try_from(expected) else {
        return Found::Damaged;
    };
    // SAFETY: `new_zeroed_slice` initializes every byte to 0, which is a valid `u8`.
    let mut payload: Arc<[u8]> = unsafe { Arc::<[u8]>::new_zeroed_slice(len).assume_init() };
    let buf = Arc::get_mut(&mut payload).expect("fresh Arc has unique ownership");
    if file.read_exact(buf).is_err() {
        return Found::Damaged;
    }
    let mut extra = [0u8; 1];
    loop {
        match file.read(&mut extra) {
            Ok(0) => break,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            _ => return Found::Damaged,
        }
    }
    if header[16..HEADER] != blake3::hash(buf).as_bytes()[..16] {
        return Found::Damaged;
    }
    Found::Blob(payload)
}

/// The entry named `name`: still in the writer's queue, in opt-in `pso.pack`,
/// or in the loose `blobs/` directory.
fn read(name: &str) -> Found {
    if let Some(blob) = QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|q| q.get(name)) {
        return Found::Blob(blob.clone());
    }
    let Some(dir) = entries() else { return Found::Absent };
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    let found = if let Some(key) = parse_hex(name)
        && let Some(pack) = super::pso_pack::for_dir(dir)
        && pack.contains(&key)
    {
        match pack.read(&key) {
            Some(blob) => Found::Blob(blob),
            None => match read_blob_file(&path_of(dir, name)) {
                Found::Blob(blob) => Found::Blob(blob),
                _ => Found::Damaged,
            },
        }
    } else {
        read_blob_file(&path_of(dir, name))
    };
    COUNTS.read.add(began.elapsed());
    found
}

/// The offline preparation hint needs a valid payload, not just a filename.
/// Never use this as a substitute for driver validation when loading a PSO.
pub(super) fn valid_payload(name: &str) -> bool {
    // Check the file in place without building a second, resident PSO.
    use std::io::Read;
    let Some(dir) = entries() else { return false };
    let Ok(mut file) = std::fs::File::open(path_of(dir, name)) else { return false };
    let mut header = [0u8; HEADER];
    if file.read_exact(&mut header).is_err() || &header[..8] != TAG {
        return false;
    }
    let len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if len == 0 || file.metadata().ok().and_then(|m| m.len().checked_sub(HEADER as u64)) != Some(len) {
        return false;
    }
    let mut hash = blake3::Hasher::new();
    hash.update_reader(file).is_ok() && hash.count() == len && header[16..] == hash.finalize().as_bytes()[..16]
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    /// The most bytes queued at once ([`QUEUED_BYTES`]); blobs not kept
    /// for want of room; the workers' waits for room (of a millisecond or
    /// more).
    queue_bytes_peak: AtomicU64,
    no_room: AtomicU64,
    room_wait: Timed,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

impl Counts {
    const fn new() -> Self {
        Self {
            absent: AtomicU64::new(0),
            damaged: AtomicU64::new(0),
            written: AtomicU64::new(0),
            written_bytes: AtomicU64::new(0),
            write_failed: AtomicU64::new(0),
            blob_failed: AtomicU64::new(0),
            queue: AtomicU64::new(0),
            queue_peak: AtomicU64::new(0),
            queue_bytes_peak: AtomicU64::new(0),
            no_room: AtomicU64::new(0),
            room_wait: Timed::new(),
            write: Timed::new(),
            get_blob: Timed::new(),
            read: Timed::new(),
            with_blob: [const { Timed::new() }; 3],
            without: [const { Timed::new() }; 3],
            blob_bytes: [const { AtomicU64::new(0) }; 3],
        }
    }

    fn cache_summary(
        &self,
        shader: (u64, u64, u64),
        loaded_with_blob: u64,
        made_without: u64,
        refused: &Mutex<BTreeMap<i32, u64>>,
    ) -> CacheSummary {
        let refused: u64 = refused.lock().unwrap_or_else(|e| e.into_inner()).values().sum();
        CacheSummary {
            shader_hits: shader.0,
            shader_misses: shader.1,
            shader_store_failures: shader.2,
            loaded_with_blob,
            made_without,
            no_entry: self.absent.load(Relaxed),
            damaged: self.damaged.load(Relaxed),
            refused,
            written: self.written.load(Relaxed),
            pending_writes: self.queue.load(Relaxed),
            write_failed: self.write_failed.load(Relaxed),
            no_blob_from_host: self.blob_failed.load(Relaxed),
            not_kept_no_room: self.no_room.load(Relaxed),
        }
    }
}

static COUNTS: Counts = Counts::new();

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// Blobs handed to the writer and not on disk yet, by name: a second
/// pipeline of the same name meanwhile is given this one.
static QUEUED: Mutex<Option<HashMap<String, Arc<[u8]>>>> = Mutex::new(None);

/// Both a cached load and a fresh compilation can enter the driver compiler.
/// Keep the guard inside the attempt so a refused load still takes the usual
/// fresh path and only a successful creation can replace its blob.
pub(super) struct Attempt<'a> {
    name: &'a str,
    pub(super) cached: Option<&'a [u8]>,
}

impl Attempt<'_> {
    /// The descriptor and everything it references must outlive this call.
    pub(super) unsafe fn create(
        &self,
        desc: larp_shader::emit::host::PipelineDesc<'_>,
    ) -> windows::core::Result<ID3D12PipelineState> {
        let mode = if self.cached.is_some() { "load" } else { "make" };
        // SAFETY: the caller supplies a live descriptor for this attempt.
        unsafe { super::host::compiler_guard::create(desc, self.name, mode) }
    }
}

/// Errors that make further creation attempts on the same device futile.
pub(super) fn device_lost(code: HRESULT) -> bool {
    matches!(
        code,
        DXGI_ERROR_DEVICE_HUNG
            | DXGI_ERROR_DEVICE_REMOVED
            | DXGI_ERROR_DEVICE_RESET
            | DXGI_ERROR_DRIVER_INTERNAL_ERROR
    )
}

/// D3D12 can return a generic error from creation after removing its device.
fn creation_failure(error: Error, removed_reason: impl FnOnce() -> windows::core::Result<()>) -> Error {
    if device_lost(error.code()) {
        return error;
    }
    match removed_reason() {
        Ok(()) => error,
        Err(reason) if device_lost(reason.code()) => reason,
        Err(reason) => {
            tracing::debug!(
                creation_error = %error,
                removal_reason = %reason,
                "pipeline creation: unrecognized GetDeviceRemovedReason result, keeping creation error"
            );
            error
        }
    }
}

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by a fresh attempt,
/// its blob then queued for the writer. Returned once made; queuing waits
/// only on a pipeline worker while the writers' queue is full ([`queue`]),
/// at most [`ROOM_PATIENCE`], and never on a title thread.
pub(super) fn pipeline(
    device: &ID3D12Device,
    name: &str,
    kind: &str,
    create: impl Fn(Attempt<'_>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    if pass_over_if_on_disk(kind, name) {
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let _flight = if super::pso_pack::enabled()
        && let Some(key) = parse_hex(name)
    {
        super::pso_pack::acquire_flight(key)
    } else {
        None
    };
    let began = Instant::now();
    let (found, replace) = match read(name) {
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Attempt { name, cached: Some(&blob) })
            };
            match made {
                Ok(pso) => {
                    COUNTS.with_blob[kind].add(created.elapsed());
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    // Do not invalidate healthy cached blobs or retry fresh PSO
                    // compilation once the D3D12 device is lost (larpcity/larp#4682).
                    // SAFETY: plain device-status query on our live host device.
                    let e = creation_failure(e, || unsafe { device.GetDeviceRemovedReason() });
                    if device_lost(e.code()) {
                        return Err(e);
                    }
                    invalidate_indexed(name);
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            if let (Some(index), Some(key)) = (DISK_INDEX.get(), parse_hex(name)) {
                index.remove(&key);
            }
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            invalidate_indexed(name);
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(Attempt { name, cached: None })?
    };
    COUNTS.without[kind].add(created.elapsed());
    MADE.fetch_add(1, Relaxed);
    crate::drivercache::uncached_pipeline_created();
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    if DIR.get().is_none_or(|dir| !crate::cache_space::admit(dir, 0)) {
        return Ok(pso);
    }
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    // SAFETY: a live pipeline; the blob is copied out before it is let go.
    let blob = unsafe { pso.GetCachedBlob() }.map(|blob| {
        let ptr = unsafe { blob.GetBufferPointer() }.cast::<u8>();
        let len = unsafe { blob.GetBufferSize() };
        if ptr.is_null() || len == 0 || len > isize::MAX as usize {
            return Arc::<[u8]>::from(&[][..]);
        }
        // SAFETY: non-null, bounded slice alive until `blob` drops.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        Arc::<[u8]>::from(bytes)
    });
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => queue(name, blob, replace),
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry { name: String, blob: Arc<[u8]>, replace: bool },
    /// Wakes a writer to save the list of the title's creations, and say
    /// the counts' line after it ([`CREATED_WANTED`], [`run_writer`]).
    Created,
}

/// The bytes of the blobs handed to the writers and not written yet, and
/// the creating threads waiting for room among them ([`queue`]).
///
/// Unbounded, the queue outgrew the writers: up to 24 compiling workers at
/// normal priority against 2 to 8 writers below it, each blob held in
/// memory until written, and the commit charge rose with them (issue #129).
struct ByteGate {
    bytes: Mutex<u64>,
    room: Condvar,
}

impl ByteGate {
    const fn new() -> ByteGate {
        ByteGate { bytes: Mutex::new(0), room: Condvar::new() }
    }

    /// Counts `len` bytes in once they fit under `cap`, waiting up to
    /// `patience` for the writers to make room: whether they were. A blob
    /// larger than `cap` goes when nothing else is queued, so no blob waits
    /// for room that can never be.
    fn acquire(&self, len: u64, cap: u64, patience: Duration) -> bool {
        let deadline = Instant::now() + patience;
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *bytes == 0 || bytes.saturating_add(len) <= cap {
                *bytes += len;
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            bytes = self.room.wait_timeout(bytes, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// `len` bytes were written (or will never be): room for those waiting.
    fn release(&self, len: u64) {
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        *bytes = bytes.saturating_sub(len);
        self.room.notify_all();
    }

    fn queued(&self) -> u64 {
        *self.bytes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The blobs' bytes queued for the writers ([`ByteGate`]).
static QUEUED_BYTES: ByteGate = ByteGate::new();

/// The most bytes queued for the writers at once, and at least what an
/// eighth of the tighter commit/physical RAM headroom allows ([`queue_cap`]).
const QUEUE_CAP: u64 = 256 << 20;
const QUEUE_FLOOR: u64 = 16 << 20;

/// How long a pipeline worker (`super::make`) waits for room before its
/// blob is not kept. Bounds the wait where a writer has stopped or the
/// disk does not answer. A blob not kept is compiled again: by the next
/// run, and in this one too for a graphics pipeline made only for its
/// blob and released (`super::make`), at its first draw.
const ROOM_PATIENCE: Duration = Duration::from_secs(5);

thread_local! {
    /// This thread is a pipeline worker, which waits for room ([`waits_for_room`]).
    static WAITS_FOR_ROOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Called by each pipeline worker as it starts: its blobs wait up to
/// [`ROOM_PATIENCE`] for room in the writers' queue. Every other thread
/// (the title's, making a pipeline a draw waits for) waits for none: with
/// the queue full, its blob is not kept.
pub(crate) fn waits_for_room() {
    WAITS_FOR_ROOM.set(true);
}

/// How long this thread's blobs wait for room ([`waits_for_room`]).
fn room_patience() -> Duration {
    if WAITS_FOR_ROOM.get() { ROOM_PATIENCE } else { Duration::ZERO }
}

/// What the writers' queue may hold: an eighth of the tighter of commit and
/// physical RAM headroom (`super::make::avail_memory_headroom`), between
/// [`QUEUE_FLOOR`] and [`QUEUE_CAP`]; the cap if the headroom is not known.
fn queue_cap(headroom: Option<u64>) -> u64 {
    headroom.map_or(QUEUE_CAP, |h| (h / 8).clamp(QUEUE_FLOOR, QUEUE_CAP))
}

/// Set by [`save_soon`]: the next writer to take a job appends the list of
/// the title's creations first, ahead of the entries queued before it.
static CREATED_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A writer's loop: each job, and before it the list's save if one is
/// wanted (`created`), once for all writers. On shard 0's channel the save
/// waited behind every entry queued there before it, and the title's
/// creations noted meanwhile stayed in memory (`super::created`); a
/// [`Job::Created`] now only wakes an idle writer. Ends when the channel's
/// senders are gone.
fn run_writer(
    jobs: std::sync::mpsc::Receiver<Job>,
    created: &std::sync::atomic::AtomicBool,
    mut entry: impl FnMut(String, Arc<[u8]>, bool),
    mut save: impl FnMut(),
) {
    for job in jobs {
        if created.swap(false, AcqRel) {
            save();
        }
        if let Job::Entry { name, blob, replace } = job {
            entry(name, blob, replace);
        }
    }
}

/// Tracks created blob shard directories with a lock-free `[AtomicBool; 256]`
/// fast path for the active cache's `00`..`ff` buckets, falling back to an
/// `RwLock<HashSet<PathBuf>>` for any non-hex or out-of-tree parent directory.
struct DirCache {
    buckets: [AtomicBool; 256],
    other: RwLock<HashSet<PathBuf>>,
}

impl DirCache {
    fn new() -> Self {
        Self {
            buckets: [const { AtomicBool::new(false) }; 256],
            other: RwLock::new(HashSet::new()),
        }
    }

    fn bucket_slot(base: Option<&Path>, parent: &Path) -> Option<usize> {
        let dir = base?;
        if parent.parent() != Some(dir) {
            return None;
        }
        let [bucket] = parse_hex(parent.file_name()?.to_str()?)?;
        Some(usize::from(bucket))
    }

    fn ensure(&self, base: Option<&Path>, parent: &Path) -> std::io::Result<()> {
        if let Some(slot) = Self::bucket_slot(base, parent) {
            if !self.buckets[slot].load(Acquire) {
                std::fs::create_dir_all(parent)?;
                self.buckets[slot].store(true, Release);
            }
            return Ok(());
        }
        if !self
            .other
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(parent)
        {
            std::fs::create_dir_all(parent)?;
            self.other
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(parent.to_path_buf());
        }
        Ok(())
    }

    fn invalidate(&self, base: Option<&Path>, parent: &Path) {
        if let Some(slot) = Self::bucket_slot(base, parent) {
            self.buckets[slot].store(false, Release);
        } else {
            self.other
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(parent);
        }
    }
}

static FLUSH: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
static CREATED_DIRS: OnceLock<DirCache> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn writer_count(logical: usize) -> usize {
    (logical / 4).clamp(2, 8)
}

fn shard(name: &str, count: usize) -> usize {
    use std::hash::{DefaultHasher, Hash};
    let mut hash = DefaultHasher::new();
    name.hash(&mut hash);
    hash.finish() as usize % count
}

fn created_dirs() -> &'static DirCache {
    CREATED_DIRS.get_or_init(DirCache::new)
}

fn ensure_parent_dir(parent: &Path) -> std::io::Result<()> {
    created_dirs().ensure(entries(), parent)
}

fn invalidate_parent_dir(parent: &Path) {
    created_dirs().invalidate(entries(), parent);
}

/// Minimum interval between `GlobalMemoryStatusEx` samples while queueing
/// blobs, so preload bursts reuse the recent headroom reading.
const HEADROOM_CACHE_MS: u64 = 250;

/// Lock-free cache for the tightest commit/physical memory headroom sample.
struct HeadroomCache {
    epoch: OnceLock<Instant>,
    /// Milliseconds since `epoch`, plus 1 (`0` means never sampled).
    last_ms: AtomicU64,
    /// Cached headroom in bytes (`UNKNOWN` encodes `None`).
    bytes: AtomicU64,
}

impl HeadroomCache {
    const UNKNOWN: u64 = u64::MAX;

    const fn new() -> Self {
        Self {
            epoch: OnceLock::new(),
            last_ms: AtomicU64::new(0),
            bytes: AtomicU64::new(Self::UNKNOWN),
        }
    }

    fn get_at(&self, now: Instant, sample: impl FnOnce() -> Option<u64>) -> Option<u64> {
        let epoch = *self.epoch.get_or_init(|| now);
        let elapsed = now.saturating_duration_since(epoch).as_millis();
        let now_ms = u64::try_from(elapsed).unwrap_or(u64::MAX - 1).saturating_add(1);
        let last = self.last_ms.load(Acquire);
        if last != 0 && now_ms.saturating_sub(last) < HEADROOM_CACHE_MS {
            let cached = self.bytes.load(Acquire);
            return (cached != Self::UNKNOWN).then_some(cached);
        }
        if self
            .last_ms
            .compare_exchange(last, now_ms, AcqRel, Relaxed)
            .is_ok()
        {
            let sampled = sample().map(|v| v.min(Self::UNKNOWN - 1));
            let encoded = sampled.unwrap_or(Self::UNKNOWN);
            self.bytes.store(encoded, Release);
            return sampled;
        }
        let cached = self.bytes.load(Acquire);
        (cached != Self::UNKNOWN).then_some(cached)
    }
}

static HEADROOM_CACHE: HeadroomCache = HeadroomCache::new();

/// Hands `blob` to the writer, once the writers' queue has room for it
/// ([`QUEUED_BYTES`]): waited for here, before [`QUEUED`] is taken, so the
/// lookups of other creating threads go on meanwhile. A blob that finds no
/// room in this thread's patience ([`room_patience`]: a worker's
/// [`ROOM_PATIENCE`], none for a title thread) is not kept.
fn queue(name: &str, blob: Arc<[u8]>, replace: bool) {
    let len = blob.len() as u64;
    let headroom = HEADROOM_CACHE.get_at(Instant::now(), || {
        super::make::avail_memory_headroom().map(|(commit, phys)| commit.min(phys))
    });
    let cap = queue_cap(headroom);
    let patience = room_patience();
    let began = Instant::now();
    let room = QUEUED_BYTES.acquire(len, cap, patience);
    let waited = began.elapsed();
    if waited >= Duration::from_millis(1) {
        COUNTS.room_wait.add(waited);
    }
    if !room {
        if COUNTS.no_room.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                queued_mb = QUEUED_BYTES.queued() / 1_000_000,
                cap_mb = cap / 1_000_000,
                waited_ms = patience.as_millis() as u64,
                "pipeline blobs: the writers' queue had no room for a blob, it is not kept and is compiled again \
                 (the first; the counts line has them all)"
            );
        }
        return;
    }
    COUNTS.queue_bytes_peak.fetch_max(QUEUED_BYTES.queued(), Relaxed);
    let mut queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
    queued
        .get_or_insert_with(HashMap::new)
        .insert(name.to_owned(), Arc::clone(&blob));
    COUNTS
        .queue_peak
        .fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    // Keep insertion and submission in the same order for jobs sharing a key.
    let sent = send(Job::Entry {
        name: name.to_owned(),
        blob: Arc::clone(&blob),
        replace,
    });
    drop(queued);
    if !sent {
        forget(name, &blob);
    }
}

/// Removes a finished job's entry if a later job has not replaced it, and
/// gives its bytes back to the queue ([`QUEUED_BYTES`]): by its own blob,
/// which a replacement under the same name does not change.
fn forget(name: &str, blob: &Arc<[u8]>) {
    QUEUED_BYTES.release(blob.len() as u64);
    {
        let mut guard = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(queued) = guard.as_mut() {
            if queued.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
                queued.remove(name);
            }
            if queued.is_empty() && queued.capacity() > 256 && !super::make::startup_active() {
                *guard = None;
            }
        }
    }
    if COUNTS.queue.fetch_sub(1, AcqRel) == 1 {
        let (lock, done) = &FLUSH;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Queue depth at which blob writer threads boost from `BELOW_NORMAL` to
/// `THREAD_PRIORITY_NORMAL`, and the lower watermark (with hysteresis) at
/// which they drop back to `BELOW_NORMAL`.
const WRITER_RAISE_AT: u64 = 1024;
const WRITER_LOWER_AT: u64 = 256;

/// Maximum seconds clean shutdown waits for queued PSO blobs to reach disk,
/// and bounds for `LARP_BLOB_FLUSH_S`.
const FLUSH_DEFAULT_S: u64 = 90;
const FLUSH_LEAST_S: u64 = 2;
const FLUSH_MOST_S: u64 = 600;
const FLUSH_PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

/// Set once clean shutdown ([`end`]) begins so writers stay at normal priority
/// until every queued blob is written.
static ENDING: AtomicBool = AtomicBool::new(false);

fn writer_wants_normal(queued: u64, raised: bool, bulk: bool, ending: bool) -> bool {
    bulk || ending || queued >= WRITER_RAISE_AT || (raised && queued > WRITER_LOWER_AT)
}

fn sync_writer_priority(current_normal: &Cell<Option<bool>>) {
    let mut state = current_normal.get();
    let raised = state.unwrap_or(false);
    let want = writer_wants_normal(
        COUNTS.queue.load(Relaxed),
        raised,
        super::make::bulk_building(),
        ENDING.load(Acquire),
    );
    super::make::sync_worker_priority(want, &mut state);
    current_normal.set(state);
}

fn flush_timeout_s(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(FLUSH_DEFAULT_S, |s| s.clamp(FLUSH_LEAST_S, FLUSH_MOST_S))
}

fn flush_queue_with(
    limit: Duration,
    progress_every: Duration,
    queue: &AtomicU64,
    flush: &(Mutex<()>, Condvar),
    mut on_progress: impl FnMut(u64, Duration),
) -> (u64, Duration) {
    let began = Instant::now();
    let (lock, done) = flush;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut next_progress = progress_every;
    loop {
        let left = queue.load(Acquire);
        if left == 0 {
            return (0, began.elapsed());
        }
        let elapsed = began.elapsed();
        let remaining = limit.saturating_sub(elapsed);
        if remaining.is_zero() {
            return (left, elapsed);
        }
        let slice = if progress_every.is_zero() {
            remaining
        } else {
            remaining.min(next_progress.saturating_sub(elapsed).max(Duration::from_millis(1)))
        };
        let (next_held, _) = done
            .wait_timeout_while(held, slice, |_| queue.load(Acquire) > 0)
            .unwrap_or_else(|e| e.into_inner());
        held = next_held;
        let left = queue.load(Acquire);
        if left == 0 {
            return (0, began.elapsed());
        }
        let elapsed = began.elapsed();
        if elapsed >= limit {
            return (left, elapsed);
        }
        if !progress_every.is_zero() && elapsed >= next_progress {
            on_progress(left, elapsed);
            while next_progress <= elapsed {
                next_progress += progress_every;
            }
        }
    }
}

/// Sends `job` to a writer shard, starting the pool on first use.
fn send(job: Job) -> bool {
    static WRITERS: OnceLock<Vec<Sender<Job>>> = OnceLock::new();
    let writers = WRITERS.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let count = writer_count(logical);
        let mut writers = Vec::with_capacity(count);
        for i in 0..count {
            let (sender, jobs) = channel();
            let worker = std::thread::Builder::new().name(format!("larp-pipeline-blobs-{i}")).spawn(move || {
                // At the compiling workers' priority during bulk builds, backlog
                // spikes (>= 1024 queued with hysteresis down to <= 256), and
                // clean shutdown; below the title's threads in steady play.
                let current_normal = Cell::new(None);
                sync_writer_priority(&current_normal);
                run_writer(
                    jobs,
                    &CREATED_WANTED,
                    |name, blob, replace| {
                        sync_writer_priority(&current_normal);
                        if let Some(dir) = entries() {
                            write(dir, disk_index(dir), &name, &blob, replace);
                        }
                        forget(&name, &blob);
                    },
                    || {
                        sync_writer_priority(&current_normal);
                        save_created();
                        say("a save of the list");
                    },
                );
            });
            match worker {
                Ok(_) => writers.push(sender),
                Err(error) => tracing::warn!(%error, worker = i, "pipeline blobs: writer thread did not start"),
            }
        }
        writers
    });
    if writers.is_empty() {
        return false;
    }
    let index = match &job {
        Job::Entry { name, .. } => shard(name, writers.len()),
        Job::Created => 0,
    };
    writers[index].send(job).is_ok()
}

/// Writes to a unique temporary path beside the entry, then renames it when whole.
fn write(dir: &Path, index: &DiskIndex, name: &str, blob: &[u8], replace: bool) {
    if !crate::cache_space::admit(dir, blob.len().saturating_add(HEADER)) {
        return;
    }
    let key = parse_hex(name);
    if let Some(key) = key
        && let Some(pack) = super::pso_pack::for_dir(dir)
    {
        let _zone = larp_tracy::zone!("pipeline blob: write (pack)");
        let began = Instant::now();
        match pack.append(&key, blob, replace) {
            Ok(()) => {
                COUNTS.write.add(began.elapsed());
                COUNTS.written.fetch_add(1, Relaxed);
                COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
                return;
            }
            Err(error) => {
                tracing::debug!(%error, name, "pipeline blobs: pso.pack append failed, falling back to loose file");
            }
        }
    }
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    if !replace && std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64) {
        if let Some(key) = key {
            index.insert(key);
        }
        return;
    }
    let began = Instant::now();
    let seq = TMP_SEQ.fetch_add(1, Relaxed);
    let tmp = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let parent = path.parent().expect("blob path has a parent");
        ensure_parent_dir(parent)?;
        let mut file = match std::fs::File::create(&tmp) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                invalidate_parent_dir(parent);
                ensure_parent_dir(parent)?;
                std::fs::File::create(&tmp)?
            }
            result => result?,
        };
        use std::io::Write;
        thread_local! {
            static WRITE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        WRITE_BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.reserve(HEADER + blob.len());
            buf.extend_from_slice(&header(blob));
            buf.extend_from_slice(blob);
            let result = file.write_all(&buf);
            buf.clear();
            if buf.capacity() > (4 << 20) {
                buf.shrink_to(1 << 20);
            }
            result
        })?;
        drop(file);
        std::fs::rename(&tmp, &path)
    })();
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            if let Some(key) = key {
                index.insert(key);
            }
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

/// The host's sweep checks once per second. Start a save at most every
/// 20 s here, including a rebuilt manifest that only reused existing blobs.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if WRITTEN.load(Relaxed) == written && !metadata_pending() {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    request_save();
}

fn metadata_pending() -> bool {
    super::created::waiting() || super::manifest::waiting()
}

/// Cumulative shader-translation and pipeline-blob cache counts since start
/// (`pending_writes` is the live writer queue depth). Non-destructive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CacheSummary {
    shader_hits: u64,
    shader_misses: u64,
    shader_store_failures: u64,
    loaded_with_blob: u64,
    made_without: u64,
    no_entry: u64,
    damaged: u64,
    refused: u64,
    written: u64,
    pending_writes: u64,
    write_failed: u64,
    no_blob_from_host: u64,
    not_kept_no_room: u64,
}

/// The first drain may occur either before or after the render-phase fence.
/// Report cumulative totals at both, without draining counters or flushing the writer.
pub(super) fn report_cache_reuse(checkpoint: &'static str) {
    let (shader_hits, shader_misses) = crate::shader_cache::counts();
    let summary = COUNTS.cache_summary(
        (shader_hits, shader_misses, crate::shader_cache::store_failures()),
        LOADED.load(Relaxed),
        MADE.load(Relaxed),
        &REFUSED,
    );
    // Normal launcher logs use info. Distinguish a manifest refresh
    // from driver refusals or a cache that cannot be persisted.
    tracing::info!(
        checkpoint,
        shader_hits = summary.shader_hits,
        shader_misses = summary.shader_misses,
        shader_store_failures = summary.shader_store_failures,
        loaded_with_blob = summary.loaded_with_blob,
        made_without = summary.made_without,
        no_entry = summary.no_entry,
        damaged = summary.damaged,
        refused = summary.refused,
        written = summary.written,
        pending_writes = summary.pending_writes,
        write_failed = summary.write_failed,
        no_blob_from_host = summary.no_blob_from_host,
        not_kept_no_room = summary.not_kept_no_room,
        "pipelines: {checkpoint} cache reuse"
    );
}

fn shrink_queued() {
    let mut guard = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(queued) = guard.as_mut() {
        if queued.is_empty() {
            *guard = None;
        } else {
            queued.shrink_to_fit();
        }
    }
}

/// Checkpoint a short startup even if the next sweep or normal exit
/// never happens. The progress thread never waits for disk I/O.
pub(super) fn startup_drained() {
    if metadata_pending() {
        request_save();
    }
    shrink_queued();
    report_cache_reuse("startup");
}

fn request_save() {
    // The flag has the next writer to take a job save first
    // ([`run_writer`]); the job wakes one if all are idle.
    CREATED_WANTED.store(true, Release);
    send(Job::Created);
}

/// At the end (`end_title`): keeps blob writers at normal priority and waits
/// up to 90 s (`LARP_BLOB_FLUSH_S`, 2..=600 s) with periodic progress logging
/// for queued PSO blobs to reach disk, then says the counts.
pub(crate) fn end() {
    ENDING.store(true, Release);
    let queued = COUNTS.queue.load(Acquire);
    let env = std::env::var("LARP_BLOB_FLUSH_S")
        .or_else(|_| std::env::var("LARP_NEO_BLOB_FLUSH_S"))
        .ok();
    let limit = Duration::from_secs(flush_timeout_s(env.as_deref()));
    if queued > 0 {
        tracing::info!(
            queued,
            at_most_s = limit.as_secs(),
            "pipeline blobs: writing queued compiled pipelines before exit (LARP_BLOB_FLUSH_S)"
        );
        let (left, waited) = flush_queue_with(
            limit,
            FLUSH_PROGRESS_INTERVAL,
            &COUNTS.queue,
            &FLUSH,
            |remaining, elapsed| {
                tracing::info!(
                    remaining,
                    elapsed_s = elapsed.as_secs(),
                    at_most_s = limit.as_secs(),
                    "pipeline blobs: still flushing queued compiled pipelines"
                );
            },
        );
        if left > 0 {
            tracing::warn!(
                left,
                waited_s = waited.as_secs(),
                "pipeline blobs: shutdown flush timed out with blobs still queued; the next start compiles those again"
            );
        } else if waited >= Duration::from_millis(100) {
            tracing::info!(
                waited_ms = waited.as_millis() as u64,
                "pipeline blobs: every queued blob written"
            );
        }
    }
    super::pso_pack::flush_all();
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        queue_peak_mb = format_args!("{:.1}", COUNTS.queue_bytes_peak.load(Relaxed) as f64 / 1e6),
        not_kept_no_room = COUNTS.no_room.load(Relaxed),
        waits_for_room = %COUNTS.room_wait.text(),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most (entries and MB), blobs not kept for want of room in it, \
         and the times: waits for room, writes, GetCachedBlob, reads, creation with a blob and without by kind, \
         and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_hasher_hashes_blake3_keys_without_shard_collisions() {
        use std::hash::{BuildHasher, Hash};

        // Short (<8), exact (8), and 16-byte slices all hash deterministically.
        let hash_slice = |bytes: &[u8]| {
            let mut h = IdentityHasher::default();
            h.write(bytes);
            h.finish()
        };
        assert_eq!(hash_slice(&[0x12, 0x34]), u64::from_ne_bytes([0x12, 0x34, 0, 0, 0, 0, 0, 0]));
        assert_eq!(
            hash_slice(&[1, 2, 3, 4, 5, 6, 7, 8]),
            u64::from_ne_bytes([1, 2, 3, 4, 5, 6, 7, 8])
        );
        let key16 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        assert_eq!(
            hash_slice(&key16),
            u64::from_ne_bytes([1, 2, 3, 4, 5, 6, 7, 8]) ^ u64::from_ne_bytes([9, 10, 11, 12, 13, 14, 15, 16])
        );

        // Keys sharing shard byte `key[0]` produce well-distributed hashes and
        // exact membership lookups in `KeySet`.
        let mut set = KeySet::default();
        let mut hashes = HashSet::new();
        let mut inserted = Vec::with_capacity(1024);
        let build = BuildHasherDefault::<IdentityHasher>::default();
        for i in 0u32..1024 {
            let digest = blake3::hash(&i.to_le_bytes());
            let mut key: [u8; 16] = digest.as_bytes()[..16].try_into().unwrap();
            key[0] = 0xab;
            let mut h = build.build_hasher();
            key.hash(&mut h);
            hashes.insert(h.finish());
            assert!(set.insert(key));
            inserted.push(key);
        }
        assert_eq!(set.len(), 1024);
        assert_eq!(hashes.len(), 1024, "BLAKE3 prefixes must not collide in IdentityHasher");
        for key in &inserted {
            assert!(set.contains(key));
        }
        let mut absent = inserted[0];
        absent[15] ^= 1;
        assert!(!set.contains(&absent));
    }

    #[test]
    fn scan_thread_count_scales_up_to_sixteen_within_available_buckets() {
        assert_eq!(scan_thread_count(0, 32), 0);
        assert_eq!(scan_thread_count(4, 32), 4);
        assert_eq!(scan_thread_count(256, 1), 1);
        assert_eq!(scan_thread_count(256, 8), 8);
        assert_eq!(scan_thread_count(256, 16), 16);
        assert_eq!(scan_thread_count(256, 32), 16);
        assert_eq!(scan_thread_count(12, 32), 12);
    }

    #[test]
    fn writer_count_scales_up_to_eight() {
        assert_eq!(writer_count(1), 2);
        assert_eq!(writer_count(4), 2);
        assert_eq!(writer_count(8), 2);
        assert_eq!(writer_count(12), 3);
        assert_eq!(writer_count(16), 4);
        assert_eq!(writer_count(24), 6);
        assert_eq!(writer_count(32), 8);
        assert_eq!(writer_count(64), 8);
    }

    #[test]
    fn dir_cache_uses_lock_free_buckets_and_recovers_after_removal() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-dir-cache-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let cache = DirCache::new();

        // Two-hex-digit child of `base` takes the lock-free `[AtomicBool; 256]` fast path.
        let bucket = root.join("af");
        cache.ensure(Some(&root), &bucket)?;
        assert!(bucket.is_dir());
        assert!(cache.buckets[0xaf].load(Acquire));
        assert!(cache.other.read().unwrap().is_empty());

        // External deletion + invalidation clears the atomic bit and recreates cleanly.
        std::fs::remove_dir(&bucket)?;
        assert!(!bucket.exists());
        cache.invalidate(Some(&root), &bucket);
        assert!(!cache.buckets[0xaf].load(Acquire));
        cache.ensure(Some(&root), &bucket)?;
        assert!(bucket.is_dir());
        assert!(cache.buckets[0xaf].load(Acquire));

        // Non-hex parent falls back to the `RwLock<HashSet<PathBuf>>`.
        let non_hex = root.join("custom");
        cache.ensure(Some(&root), &non_hex)?;
        assert!(non_hex.is_dir());
        assert!(cache.other.read().unwrap().contains(&non_hex));
        std::fs::remove_dir(&non_hex)?;
        cache.invalidate(Some(&root), &non_hex);
        assert!(!cache.other.read().unwrap().contains(&non_hex));
        cache.ensure(Some(&root), &non_hex)?;
        assert!(non_hex.is_dir());

        std::fs::remove_dir_all(&root)
    }

    #[test]
    fn cache_summary_reads_cumulative_counters_without_resetting() {
        let counts = Counts::new();
        counts.absent.store(2, Relaxed);
        counts.damaged.store(1, Relaxed);
        counts.written.store(3, Relaxed);
        counts.queue.store(1, Relaxed);
        counts.write_failed.store(1, Relaxed);
        counts.blob_failed.store(2, Relaxed);
        counts.no_room.store(1, Relaxed);
        let refused = Mutex::new(BTreeMap::from([(0x8007_0057_u32 as i32, 1), (0x887A_0021_u32 as i32, 2)]));

        let first = counts.cache_summary((1200, 3, 1), 3806, 4, &refused);
        let again = counts.cache_summary((1200, 3, 1), 3806, 4, &refused);
        assert_eq!(first, again);
        assert_eq!(
            first,
            CacheSummary {
                shader_hits: 1200,
                shader_misses: 3,
                shader_store_failures: 1,
                loaded_with_blob: 3806,
                made_without: 4,
                no_entry: 2,
                damaged: 1,
                refused: 3,
                written: 3,
                pending_writes: 1,
                write_failed: 1,
                no_blob_from_host: 2,
                not_kept_no_room: 1,
            }
        );
        assert_eq!(refused.lock().unwrap().len(), 2);

        counts.written.store(4, Relaxed);
        counts.queue.store(0, Relaxed);
        *refused.lock().unwrap().entry(0x887A_0020_u32 as i32).or_default() += 1;
        let after_second_batch = counts.cache_summary((1850, 5, 2), 6035, 6, &refused);
        assert_eq!(after_second_batch.loaded_with_blob, 6035);
        assert_eq!(after_second_batch.made_without, 6);
        assert_eq!(after_second_batch.shader_hits, 1850);
        assert_eq!(after_second_batch.shader_misses, 5);
        assert_eq!(after_second_batch.shader_store_failures, 2);
        assert_eq!(after_second_batch.refused, 4);
        assert_eq!(after_second_batch.written, 4);
        assert_eq!(after_second_batch.pending_writes, 0);
        assert_eq!(refused.lock().unwrap().len(), 3);
    }

    #[test]
    fn stalled_driver_snapshot_is_bounded_and_never_waits_for_the_registry() {
        let calls = Mutex::new((0..6).map(|i| (i, "make", format!("key-{i}"), 0)).collect());
        let held = calls.lock().unwrap();
        assert_eq!(stall_snapshot(&calls), "pipeline calls unavailable");
        drop(held);
        let note = stall_snapshot(&calls);
        assert!(note.contains("key-3") && !note.contains("key-4") && note.ends_with("2 more"));
    }

    #[test]
    fn only_graphics_and_mesh_record_warm_manifest_names() {
        let _ = take_last_name();
        for kind in ["graphics", "mesh", "compute"] {
            let (skipped, passed) = unless_on_disk(false, || pass_over_if_on_disk(kind, "name"));
            assert!(!skipped && !passed);
            assert_eq!(take_last_name().as_deref(), (kind != "compute").then_some("name"));
        }
    }

    #[test]
    fn scan_uses_metadata_and_load_validates_payload() -> std::io::Result<()> {
        let root = std::env::temp_dir().join(format!("larp-blob-scan-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let name = "01000000000000000000000000000000";
        let key = parse_hex(name).unwrap();
        let path = path_of(&root, name);
        let other = "02000000000000000000000000000000";
        let other_key = parse_hex(other).unwrap();
        let other_path = path_of(&root, other);
        std::fs::create_dir(path.parent().unwrap())?;
        std::fs::create_dir(other_path.parent().unwrap())?;
        std::fs::write(&path, [0u8; HEADER + 1])?;
        std::fs::write(&other_path, [0u8; HEADER])?;
        let index = DiskIndex::scan(&root);
        assert!(index.contains(&key));
        assert!(!index.contains(&other_key));
        assert!(validated_payload(&std::fs::read(&path)?).is_none());

        index.remove(&key);
        write(&root, &index, name, b"repaired", true);
        assert!(index.contains(&key));
        let mut bytes = std::fs::read(&path)?;
        assert_eq!(validated_payload(&bytes), Some(b"repaired".as_slice()));
        bytes[HEADER] ^= 1;
        assert!(validated_payload(&bytes).is_none());

        std::fs::remove_file(&path)?;
        std::fs::remove_dir(path.parent().unwrap())?;
        write(&root, &index, name, b"recreated directory", false);
        assert_eq!(
            validated_payload(&std::fs::read(&path)?),
            Some(b"recreated directory".as_slice())
        );
        std::fs::remove_file(&path)?;
        std::fs::remove_file(&other_path)?;
        std::fs::remove_dir(path.parent().unwrap())?;
        std::fs::remove_dir(other_path.parent().unwrap())?;
        std::fs::remove_dir(root)
    }

    #[test]
    fn flush_waits_for_writes_on_every_shard() -> std::io::Result<()> {
        let root = std::env::temp_dir().join(format!("larp-blob-writers-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        use_pipeline_cache(root.clone());
        let dir = entries().expect("pipeline cache has an entries directory");
        assert!(dir.starts_with(&root));

        let keys: Vec<_> = (0..32).map(|i| format!("{i:032x}")).collect();
        for name in &keys {
            queue(name, Arc::from(name.as_bytes()), false);
        }
        let last = &keys[0];
        queue(last, Arc::from(b"replacement".as_slice()), true);
        end();

        assert_eq!(COUNTS.queue.load(Acquire), 0);
        for name in &keys {
            let path = path_of(dir, name);
            let bytes = std::fs::read(&path)?;
            let expected = if name == last {
                b"replacement".as_slice()
            } else {
                name.as_bytes()
            };
            assert_eq!(validated_payload(&bytes), Some(expected));
            assert!(on_disk(name));
            assert!(valid_payload(name));
            if name == last {
                // A stale index entry or a file with the right length is not enough.
                let mut damaged = bytes;
                damaged[HEADER] ^= 1;
                std::fs::write(&path, damaged)?;
                assert!(!valid_payload(name));
            }
            std::fs::remove_file(path)?;
            assert!(!valid_payload(name));
        }
        std::fs::remove_dir(dir.join("00"))?;
        std::fs::remove_dir(dir)?;
        std::fs::remove_dir(root)
    }

    #[test]
    fn read_blob_file_streams_exact_payload_and_rejects_bad_files() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let path = std::env::temp_dir().join(format!("larp-blob-stream-{}-{nonce}", std::process::id()));
        assert!(matches!(read_blob_file(&path), Found::Absent));

        let payload = b"streamed blob payload";
        let mut bytes = header(payload).to_vec();
        bytes.extend_from_slice(payload);
        std::fs::write(&path, &bytes)?;
        match read_blob_file(&path) {
            Found::Blob(got) => assert_eq!(&*got, payload),
            _ => panic!("expected valid blob"),
        }

        bytes.push(0);
        std::fs::write(&path, &bytes)?;
        assert!(matches!(read_blob_file(&path), Found::Damaged));

        bytes.pop();
        bytes[HEADER] ^= 1;
        std::fs::write(&path, &bytes)?;
        assert!(matches!(read_blob_file(&path), Found::Damaged));

        let empty_header = header(&[]);
        std::fs::write(&path, empty_header)?;
        assert!(matches!(read_blob_file(&path), Found::Damaged));

        std::fs::remove_file(&path)
    }

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// Whether `f`, run on a thread of its own, returns within `within`.
    fn returns_within<T: Send + 'static>(
        f: impl FnOnce() -> T + Send + 'static,
        within: Duration,
    ) -> (std::sync::mpsc::Receiver<T>, bool) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        match rx.recv_timeout(within) {
            Ok(v) => {
                let (tx, rx) = std::sync::mpsc::channel();
                let _ = tx.send(v);
                (rx, true)
            }
            Err(_) => (rx, false),
        }
    }

    #[test]
    fn producers_wait_for_room_and_go_on_when_writers_drain() {
        let gate = Arc::new(ByteGate::new());
        assert!(gate.acquire(60, 100, Duration::from_secs(5)));
        let waiting = Arc::clone(&gate);
        let (rx, returned) =
            returns_within(move || waiting.acquire(60, 100, Duration::from_secs(10)), Duration::from_millis(200));
        assert!(!returned, "a producer over the cap must wait for room");
        assert_eq!(gate.queued(), 60);
        gate.release(60);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true), "room made, the producer goes on");
        assert_eq!(gate.queued(), 60);
        gate.release(60);
        assert_eq!(gate.queued(), 0);
    }

    #[test]
    fn a_blob_over_the_cap_goes_alone_and_a_wait_is_bounded() {
        let gate = ByteGate::new();
        // Larger than the cap, into an empty queue: never a deadlock.
        assert!(gate.acquire(500, 100, Duration::from_millis(50)));
        // Nothing else fits beside it; the wait ends and the blob is not kept.
        let began = Instant::now();
        assert!(!gate.acquire(1, 100, Duration::from_millis(50)));
        assert!(began.elapsed() < Duration::from_secs(5));
        assert_eq!(gate.queued(), 500, "a blob refused room is not counted");
        gate.release(500);
        assert!(gate.acquire(1, 100, Duration::from_millis(50)));
    }

    #[test]
    fn only_pipeline_workers_wait_for_room() {
        // A title thread (any thread not marked) never waits.
        assert_eq!(room_patience(), Duration::ZERO);
        let gate = ByteGate::new();
        assert!(gate.acquire(90, 100, room_patience()));
        let began = Instant::now();
        assert!(!gate.acquire(20, 100, room_patience()));
        assert!(began.elapsed() < Duration::from_secs(1));
        // A pipeline worker does, up to its patience.
        let worker = std::thread::spawn(|| {
            waits_for_room();
            room_patience()
        });
        assert_eq!(worker.join().unwrap(), ROOM_PATIENCE);
        assert_eq!(room_patience(), Duration::ZERO, "marked on the worker's thread only");
    }

    #[test]
    fn queue_cap_tightens_as_commit_headroom_drops() {
        assert_eq!(queue_cap(None), QUEUE_CAP);
        assert_eq!(queue_cap(Some(64 * GIB)), QUEUE_CAP);
        assert_eq!(queue_cap(Some(GIB)), GIB / 8);
        assert_eq!(queue_cap(Some(0)), QUEUE_FLOOR);
        let mut last = 0;
        for headroom in (0..=8 * GIB).step_by(64 * MIB as usize) {
            let cap = queue_cap(Some(headroom));
            assert!(cap >= last && (QUEUE_FLOOR..=QUEUE_CAP).contains(&cap));
            last = cap;
        }
    }

    #[test]
    fn headroom_cache_throttles_sampling_for_window() {
        let cache = HeadroomCache::new();
        let t0 = Instant::now();
        let calls = std::cell::Cell::new(0usize);
        let next = |v: Option<u64>, at: Instant| {
            cache.get_at(at, || {
                calls.set(calls.get() + 1);
                v
            })
        };
        assert_eq!(next(Some(4 * GIB), t0), Some(4 * GIB));
        assert_eq!(calls.get(), 1);
        assert_eq!(next(Some(1 * GIB), t0 + Duration::from_millis(100)), Some(4 * GIB));
        assert_eq!(next(Some(1 * GIB), t0 + Duration::from_millis(HEADROOM_CACHE_MS - 1)), Some(4 * GIB));
        assert_eq!(calls.get(), 1);
        assert_eq!(next(None, t0 + Duration::from_millis(HEADROOM_CACHE_MS)), None);
        assert_eq!(calls.get(), 2);
        assert_eq!(next(Some(2 * GIB), t0 + Duration::from_millis(HEADROOM_CACHE_MS + 10)), None);
        assert_eq!(calls.get(), 2);
        assert_eq!(next(Some(u64::MAX), t0 + Duration::from_millis(HEADROOM_CACHE_MS * 2)), Some(u64::MAX - 1));
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn the_list_is_saved_ahead_of_a_backlog_of_entries_and_once() {
        let (tx, rx) = std::sync::mpsc::channel();
        for i in 0..1000 {
            tx.send(Job::Entry { name: format!("{i:032x}"), blob: Arc::from(b"x".as_slice()), replace: false })
                .unwrap();
        }
        let created = std::sync::atomic::AtomicBool::new(false);
        // `save_soon` after the backlog: the flag, and a token to wake an idle writer.
        created.store(true, Relaxed);
        tx.send(Job::Created).unwrap();
        drop(tx);
        let order = std::cell::RefCell::new(Vec::new());
        run_writer(rx, &created, |name, _, _| order.borrow_mut().push(name), || order.borrow_mut().push("save".into()));
        let order = order.into_inner();
        let saves: Vec<_> = order.iter().enumerate().filter(|(_, n)| *n == "save").map(|(i, _)| i).collect();
        assert_eq!(saves, [0], "saved once, before the entries queued ahead of it");
        assert_eq!(order.len(), 1001);
    }

    #[test]
    fn writers_drain_producers_under_the_cap_and_stop_at_shutdown() {
        let gate = Arc::new(ByteGate::new());
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let peak = Arc::new(AtomicU64::new(0));
        let writer = {
            let (gate, peak) = (Arc::clone(&gate), Arc::clone(&peak));
            std::thread::spawn(move || {
                let created = std::sync::atomic::AtomicBool::new(false);
                run_writer(
                    rx,
                    &created,
                    |_, blob, _| {
                        peak.fetch_max(gate.queued(), Relaxed);
                        std::thread::sleep(Duration::from_micros(200));
                        gate.release(blob.len() as u64);
                    },
                    || {},
                );
            })
        };
        let producers: Vec<_> = (0..8)
            .map(|p| {
                let (gate, tx) = (Arc::clone(&gate), tx.clone());
                std::thread::spawn(move || {
                    for i in 0..50 {
                        let blob: Arc<[u8]> = Arc::from(vec![0u8; 1024]);
                        assert!(gate.acquire(1024, 8 * 1024, Duration::from_secs(30)));
                        tx.send(Job::Entry { name: format!("{p}-{i}"), blob, replace: false }).unwrap();
                    }
                })
            })
            .collect();
        for p in producers {
            p.join().unwrap();
        }
        drop(tx);
        let (_, stopped) = returns_within(move || writer.join().is_ok(), Duration::from_secs(30));
        assert!(stopped, "the writer stops once its senders are gone");
        assert_eq!(gate.queued(), 0);
        assert!(peak.load(Relaxed) <= 8 * 1024, "never more queued than the cap");
    }

    #[test]
    fn writer_priority_hysteresis_and_phase_overrides() {
        // Steady gameplay: below normal until queue hits `WRITER_RAISE_AT` (1024).
        assert!(!writer_wants_normal(0, false, false, false));
        assert!(!writer_wants_normal(WRITER_RAISE_AT - 1, false, false, false));
        assert!(writer_wants_normal(WRITER_RAISE_AT, false, false, false));

        // Once raised, stays at normal through the hysteresis band down to > 256,
        // dropping back to below normal at <= `WRITER_LOWER_AT` (256).
        assert!(writer_wants_normal(WRITER_RAISE_AT - 1, true, false, false));
        assert!(writer_wants_normal(WRITER_LOWER_AT + 1, true, false, false));
        assert!(!writer_wants_normal(WRITER_LOWER_AT, true, false, false));
        assert!(!writer_wants_normal(0, true, false, false));

        // Bulk startup compilation and clean shutdown keep writers at normal regardless of depth.
        for queued in [0, WRITER_LOWER_AT, WRITER_RAISE_AT] {
            for raised in [false, true] {
                assert!(writer_wants_normal(queued, raised, true, false));
                assert!(writer_wants_normal(queued, raised, false, true));
            }
        }
    }

    #[test]
    fn flush_timeout_seconds_clamped_and_parsed() {
        assert_eq!(flush_timeout_s(None), FLUSH_DEFAULT_S);
        assert_eq!(flush_timeout_s(Some("")), FLUSH_DEFAULT_S);
        assert_eq!(flush_timeout_s(Some("soon")), FLUSH_DEFAULT_S);
        assert_eq!(flush_timeout_s(Some(" 45 ")), 45);
        assert_eq!(flush_timeout_s(Some("0")), FLUSH_LEAST_S);
        assert_eq!(flush_timeout_s(Some("1")), FLUSH_LEAST_S);
        assert_eq!(flush_timeout_s(Some("99999")), FLUSH_MOST_S);
    }

    #[test]
    fn flush_queue_waits_for_drain_logs_progress_and_bounds_timeout() {
        // Already empty returns immediately with zero progress reports.
        let empty = AtomicU64::new(0);
        let flush = (Mutex::new(()), Condvar::new());
        let mut ticks = 0usize;
        let (left, _) = flush_queue_with(
            Duration::from_secs(5),
            Duration::from_millis(10),
            &empty,
            &flush,
            |_, _| ticks += 1,
        );
        assert_eq!(left, 0);
        assert_eq!(ticks, 0);

        // Draining across multiple progress slices wakes on completion and reports progress.
        let draining = Arc::new(AtomicU64::new(3));
        let flush = Arc::new((Mutex::new(()), Condvar::new()));
        let worker_q = Arc::clone(&draining);
        let worker_f = Arc::clone(&flush);
        let drainer = std::thread::spawn(move || {
            for next in [2, 1, 0] {
                std::thread::sleep(Duration::from_millis(25));
                worker_q.store(next, Release);
                if next == 0 {
                    let (lock, done) = &*worker_f;
                    let _held = lock.lock().unwrap();
                    done.notify_all();
                }
            }
        });
        let mut progress = Vec::new();
        let (left, waited) = flush_queue_with(
            Duration::from_secs(5),
            Duration::from_millis(15),
            &draining,
            &flush,
            |rem, elapsed| progress.push((rem, elapsed)),
        );
        drainer.join().unwrap();
        assert_eq!(left, 0);
        assert!(waited < Duration::from_secs(2));
        assert!(!progress.is_empty(), "expected periodic progress callbacks while draining");

        // Stalled queue stops once `limit` elapses.
        let stalled = AtomicU64::new(42);
        let flush = (Mutex::new(()), Condvar::new());
        let mut stalled_ticks = 0usize;
        let (left, waited) = flush_queue_with(
            Duration::from_millis(55),
            Duration::from_millis(20),
            &stalled,
            &flush,
            |_, _| stalled_ticks += 1,
        );
        assert_eq!(left, 42);
        assert!(waited >= Duration::from_millis(50));
        assert!(stalled_ticks >= 1);
    }

    #[test]
    fn runtime_identity_follows_bytes_across_release_paths() -> std::io::Result<()> {
        let fingerprint = |path: &Path| {
            let mut h = blake3::Hasher::new();
            hash_runtime_file(&mut h, path);
            h.finalize()
        };
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-runtime-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let a = dir.join("old.dll");
        let b = dir.join("new.dll");
        assert_ne!(fingerprint(&a), fingerprint(&b));
        std::fs::write(&a, b"sdk")?;
        std::fs::copy(&a, &b)?;
        assert_eq!(fingerprint(&a), fingerprint(&b));
        std::fs::write(&b, b"new sdk")?;
        assert_ne!(fingerprint(&a), fingerprint(&b));
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn windows_v2_folder_and_adopt_v1_preserve_legacy_blobs() -> std::io::Result<()> {
        let a = format_windows_v2_folder("10de2b85-00000000-a1", "32.0.15.7216", "0123456789abcdef", "normal");
        assert_eq!(a, "blobs-windows-v2-10de2b85-00000000-a1-32.0.15.7216-0123456789abcdef-normal");
        assert_ne!(a, format_windows_v2_folder("10de2b85-00000000-a1", "32.0.15.7217", "0123456789abcdef", "normal"));
        assert_ne!(a, format_windows_v2_folder("10de2b85-00000000-a1", "32.0.15.7216", "fedcba9876543210", "normal"));
        assert_ne!(a, format_windows_v2_folder("10de2b85-00000000-a1", "32.0.15.7216", "0123456789abcdef", "debug"));

        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-adopt-v1-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(dir.join("blobs").join("aa"))?;
        std::fs::write(dir.join("blobs").join("aa").join("bb"), b"existing")?;
        let target = dir.join(&a);
        // First run adopts legacy `blobs/` into `target` keeping files intact.
        assert_eq!(adopt_v1(&dir, &target), target);
        assert!(!dir.join("blobs").exists());
        assert_eq!(std::fs::read(target.join("aa").join("bb"))?, b"existing");

        // When target already exists, legacy `blobs/` is left completely untouched.
        std::fs::create_dir_all(dir.join("blobs"))?;
        std::fs::write(dir.join("blobs").join("keep"), b"keep")?;
        assert_eq!(adopt_v1(&dir, &target), target);
        assert_eq!(std::fs::read(dir.join("blobs").join("keep"))?, b"keep");

        // When neither exists, returns target without creating directories.
        let missing = dir.join("missing");
        let fresh = dir.join("blobs-windows-v2-fresh");
        assert_eq!(adopt_v1(&missing, &fresh), fresh);
        assert!(!fresh.exists());
        std::fs::remove_dir_all(&dir)
    }

    #[test]
    fn making_on_this_thread_tracks_active_call_and_restores_on_drop() {
        assert_eq!(making_on_this_thread(), None);
        label("compute abcdef0123456789".to_owned());
        assert_eq!(making_on_this_thread(), None, "not yet inside driver call");
        {
            let _outer = call("make", "0001");
            assert_eq!(making_on_this_thread().as_deref(), Some("compute abcdef0123456789"));
            {
                let _inner = call("load", "0002");
                assert_eq!(making_on_this_thread().as_deref(), Some("compute abcdef0123456789"));
            }
            assert_eq!(making_on_this_thread().as_deref(), Some("compute abcdef0123456789"));
        }
        assert_eq!(making_on_this_thread(), None);
        label(String::new());
    }

    #[test]
    fn verify_blobs_parser_defaults_off_and_proton_detector_matches_11_0_3() {
        assert!(!parse_verify_blobs(None));
        assert!(!parse_verify_blobs(Some("0")));
        assert!(parse_verify_blobs(Some("1")));
        assert!(parse_verify_blobs(Some("true")));
        assert!(detect_broken_proton_11_0_3(Some("11.0-3"), None));
        assert!(detect_broken_proton_11_0_3(None, Some("1740000000 proton-11.0-3\n")));
        assert!(!detect_broken_proton_11_0_3(Some("10.0-1"), None));
        assert!(!detect_broken_proton_11_0_3(None, Some("1740000000 proton-11.0-4\n")));
    }
}
