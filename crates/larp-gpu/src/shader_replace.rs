//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash (the binding contract: `shaders/replace/README.md`).
//!
//! The folder ([`folder`]) is `LARP_SHADER_REPLACE=<folder>` when that is
//! set, else the first that exists of `shader-replace` in the executable's
//! folder (a distribution's layout) and `..\..\shader-replace` from it (the
//! build tree: the executable is `target\<target>\<profile>\neovi.exe`,
//! and the build compiles the replacements into `target\shader-replace`).
//! `larp run` and `translate` stop at their start, with the folders
//! they looked for, when none is found or it cannot be read ([`open`]):
//! the programs the layer runs are those with their replacements.
//!
//! The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer
//! prints for a program, and `vertex`, `pixel`, `compute` or `mesh`. Only
//! the code is replaced: the translation still runs (or comes from the
//! shader cache, which therefore never holds a replacement) and its
//! [`HostShader`] is kept, its `dxil` swapped for the file's bytes. So a
//! replacement binds a subset of what the translation binds; that is
//! checked against the container's `PSV0` at the program's first use.
//!
//! The folder is read once per process, at [`open`]; every file is checked
//! then and a file that is not a usable container is refused with one
//! line. A refused file, or a replacement whose bindings the host does not
//! declare, leaves the translation in place.
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views
//! the replacement traces with ray queries ([`View`]): what the translation
//! of a program in `sites::TABLE` declares when its walk is substituted, for
//! a program whose walk is not. [`apply`] adds them to the translation's
//! interface. A view declared with `positions` also has its top level's
//! instance array and the pool of the triangles' positions (`crate::rt`) and
//! the counters (`u252`) bound, for the replacement's position reads. A
//! `heap` line says the replacement also traces structures it picks from the
//! view heap by index, which the layer shows in their slots (`crate::rt`
//! "heap slots").
//!
//! A program that does not translate has no interface to take. Its
//! replacement comes with `<hash>.<stage>.interface` ([`Interface`]): the
//! interface is made from the console's layout and that file
//! ([`without_translation`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use larp_shader::emit::{
    HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler,
    USER_DATA_SPACE, USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_ZERO,
    UserData,
};
use larp_shader::{Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS4, D3D12_FEATURE_DATA_D3D12_OPTIONS4, ID3D12Device,
};

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as the
/// translation of a substituted walk declares it (`emit::sites`: root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to (`crate::rt::POSITION_COUNTS_AT`), all read only but
/// the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A replacement filename's 16 lowercase hexadecimal digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReplacementHash(u64);

impl ReplacementHash {
    fn parse(hash: &str) -> Option<Self> {
        if hash.len() != 16 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u64::from_str_radix(hash, 16).ok().map(Self)
    }
}

impl std::fmt::Display for ReplacementHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

type ReplacementKey = (ReplacementHash, &'static str);

/// A usable file of the folder.
struct File {
    path: PathBuf,
    /// The container, its digest set if the file's did not match.
    bytes: Vec<u8>,
    /// Whether the file's digest was wrong (zero: compiled without
    /// validation) and was set.
    digest_set: bool,
    bindings: Vec<Binding>,
    /// Its program uses native 16-bit types ([`uses_native_16bit`]).
    native_16bit: bool,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
}

// #585 (KleynArt): compiling the old flat tiled-shadow shader can exhaust
// system memory on Blackwell with the 616-620 Windows drivers (#552, #576).
const SHADOW: ReplacementKey = (ReplacementHash(0x191e_caed_66ee_a3b1), "compute");

// #939 (ly05010419, LarpCity #5603): only bypass the Blackwell workaround
// for the known structured -O3 build (DXC 1.8.2502.11, cs_6_6, -Qstrip_reflect).
// load() validates the container and recalculates this digest. Older packs,
// custom replacements and other compiler outputs keep the guarded path.
const STRUCTURED_SHADOW: [u8; 16] = [
    0x81, 0xe6, 0xd9, 0xbc, 0xb4, 0xe0, 0x88, 0x58, 0x03, 0xea, 0x12, 0x92, 0xe8, 0x74, 0x84, 0xa3,
];

fn structured_shadow(bytes: &[u8]) -> bool {
    bytes.len() == 40_636 && bytes[4..20] == STRUCTURED_SHADOW
}

/// Called with the selected DXGI adapter, before preparation or gameplay workers start.
pub(crate) fn needs_shadow_od(vendor: u32, wine: bool, name: &str, umd: impl FnOnce() -> Option<u64>) -> bool {
    if vendor != 0x10de || wine {
        return false;
    }
    let name = name.to_ascii_uppercase();
    let mut words = name.split_ascii_whitespace();
    let blackwell = words.clone().any(|word| word == "BLACKWELL")
        || (!words.clone().any(|word| matches!(word, "ADA" | "QUADRO"))
            && words.any(|word| word == "RTX")
            && words.next().is_some_and(|model| {
                let digits = model.strip_suffix("TI").or_else(|| model.strip_suffix('D')).unwrap_or(model);
                matches!(digits.as_bytes(), [b'5', b'0', b'1'..=b'9', b'0'..=b'9'])
            }));
    if !blackwell {
        return false;
    }
    // DXGI 32.0.16.1692 corresponds to NVIDIA 616.92.
    umd().is_some_and(|version| {
        let build = ((version >> 16) & 0xffff) as u32;
        let revision = (version & 0xffff) as u32;
        revision < 10_000 && (61600..62100).contains(&((build % 10) * 10_000 + revision))
    })
}

struct Replacements {
    files: HashMap<ReplacementKey, File>,
    // The folder opens before adapter selection. Only the affected host reads this file.
    shadow_od: OnceLock<Option<File>>,
}

/// The usable files of the folder, or why the folder was not read.
static FOLDER: OnceLock<Result<Replacements, String>> = OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);

/// The programs whose replacement in use picks structures from the view heap, by hash.
static HEAP: std::sync::Mutex<Vec<ReplacementHash>> = std::sync::Mutex::new(Vec::new());

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x (`USER_GROUP_BASE`), which a dispatch in parts sets;
/// - `strides`: the root SRV `t<SLOT_STRIDES> space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
///
/// The rest of the interface is the console layout's (see [`without_translation`]).
#[derive(Debug, Clone, Default)]
struct Interface {
    group_base: Option<u32>,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

/// The usable file for program `hash` of `stage`.
fn file(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    let key = (ReplacementHash::parse(hash)?, stage);
    files().active(key, crate::host::shadow_od())
}

/// Reads the folder, once. Called at the start of `larp run` and
/// `translate`, before any program is translated; each stops on the error,
/// which names the folders looked for.
pub fn open() -> Result<(), String> {
    FOLDER.get_or_init(|| folder().and_then(|dir| read(&dir))).as_ref().map(|_| ()).map_err(Clone::clone)
}

/// The usable files, read by [`open`] at the start.
fn files() -> &'static Replacements {
    FOLDER.get().and_then(|f| f.as_ref().ok()).expect("shader_replace::open succeeded at the start")
}

/// A deterministic digest of every active shader replacement (bytes, `.views`,
/// and `.interface`), for the pipeline warm manifest (`pipeline::manifest`).
pub(crate) fn identity() -> [u8; 32] {
    match FOLDER.get() {
        Some(Ok(files)) => {
            let native_16bit = files.files.values().any(|f| f.native_16bit).then(native_16bit_ops).flatten();
            files.identity_with(crate::host::shadow_od(), native_16bit)
        }
        _ => *blake3::hash(b"no shader replacements").as_bytes(),
    }
}

impl Replacements {
    fn needs_sidecar(&self, key: ReplacementKey, guarded: bool) -> bool {
        key == SHADOW && guarded && self.files.get(&key).is_some_and(|base| !structured_shadow(&base.bytes))
    }

    /// All lookups (including untranslated programs) and the warm manifest
    /// must agree. A missing or refused sidecar never falls back to -O3.
    fn active(&self, key: ReplacementKey, use_od: bool) -> Option<&File> {
        let base = self.files.get(&key)?;
        if !self.needs_sidecar(key, use_od) {
            return Some(base);
        }
        self.shadow_od
            .get_or_init(|| {
                let path = base.path.parent()?.join("nvidia-od").join(base.path.file_name()?);
                match load(&path) {
                    Ok((_, mut od)) if od.bytes != base.bytes => {
                        od.views.clone_from(&base.views);
                        od.interface.clone_from(&base.interface);
                        od.heap = base.heap;
                        tracing::info!(file = %path.display(), "Blackwell 616-620: using -Od shadow replacement");
                        Some(od)
                    }
                    result => {
                        let why = result.err().unwrap_or_else(|| "identical to the optimized shader".to_owned());
                        tracing::warn!(file = %path.display(), %why, "Blackwell 616-620: skipping shadow replacement");
                        None
                    }
                }
            })
            .as_ref()
    }

    #[cfg(test)]
    fn identity(&self, use_od: bool) -> [u8; 32] {
        self.identity_with(use_od, None)
    }

    fn identity_with(&self, use_od: bool, native_16bit: Option<bool>) -> [u8; 32] {
        let mut hash = blake3::Hasher::new();
        let mut keys: Vec<_> = self.files.keys().copied().collect();
        keys.sort_unstable_by_key(|k| (k.0.0, k.1));
        hash.update(&(keys.len() as u64).to_le_bytes());
        for key in keys {
            let file = self.active(key, use_od);
            if self.needs_sidecar(key, use_od) {
                hash.update(b"nvidia-od");
                hash.update(&[u8::from(file.is_some())]);
            }
            let Some(file) = file else { continue };
            if device_refusal(file.native_16bit, native_16bit).is_some() {
                hash.update(b"no-native-16bit");
                continue;
            }
            hash.update(&key.0.0.to_le_bytes());
            hash.update(&(key.1.len() as u64).to_le_bytes());
            hash.update(key.1.as_bytes());
            hash.update(&(file.bytes.len() as u64).to_le_bytes());
            hash.update(&file.bytes);
            hash.update(&[u8::from(file.heap)]);
            hash.update(&(file.views.len() as u64).to_le_bytes());
            for v in &file.views {
                hash.update(&v.slot.to_le_bytes());
                hash.update(&v.dword.to_le_bytes());
                hash.update(&[u8::from(v.positions)]);
            }
            match &file.interface {
                Some(iface) => {
                    hash.update(&[1]);
                    hash.update(&[u8::from(iface.group_base.is_some())]);
                    hash.update(&iface.group_base.unwrap_or(0).to_le_bytes());
                    hash.update(&[u8::from(iface.strides)]);
                    hash.update(&(iface.samplers.len() as u64).to_le_bytes());
                    for (words, cmp) in &iface.samplers {
                        for w in words {
                            hash.update(&w.to_le_bytes());
                        }
                        hash.update(&[u8::from(*cmp)]);
                    }
                }
                None => {
                    hash.update(&[0]);
                }
            }
        }
        *hash.finalize().as_bytes()
    }
}

/// The replacements' folder: `LARP_SHADER_REPLACE` when set, else the
/// first that exists of `<executable's folder>\shader-replace` and
/// `<executable's folder>\..\..\shader-replace`.
fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE") {
        return Ok(PathBuf::from(dir));
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked: Vec<PathBuf> =
        [Some(at), at.parent().and_then(Path::parent)].into_iter().flatten().map(|d| d.join("shader-replace")).collect();
    looked.iter().find(|d| d.is_dir()).cloned().ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (LARP_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })
}

include!("retired_shaders.rs");

/// Whether `name` (`<hash>.<stage>.<extension>`) belongs to a retired replacement.
fn retired(name: &str) -> bool {
    RETIRED.iter().any(|r| name.strip_prefix(r).is_some_and(|rest| rest.starts_with('.')))
}

fn read(dir: &Path) -> Result<Replacements, String> {
    let mut files = HashMap::new();
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    paths.sort();
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    for path in paths {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()).filter(|n| retired(n)) {
            tracing::info!(file = %path.display(), "shader replacement {name} is retired; the translation is used");
            continue;
        }
        match load(&path) {
            Ok((key, file)) => {
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views").ok_or_else(|| {
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned()
        });
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}.dxil beside it",
                    key.0, key.1
                ));
            }
            let views = views(&path);
            match views {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    // The container was written to trace these views: without them it is not used.
                    let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}.dxil beside it", key.0, key.1));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    Ok(Replacements { files, shadow_od: OnceLock::new() })
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(ReplacementHash, &'static str, ShaderKind)> {
    let (hash, stage) = name.strip_suffix(suffix)?.split_once('.')?;
    let hash = ReplacementHash::parse(hash)?;
    STAGES.iter().find(|s| s.0 == stage).map(|s| (hash, s.0, s.1))
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below
/// `RTAS_VIEWS` and each at most once, the dword a multiple of 8 (a view
/// descriptor is 32 bytes), optionally followed by the word `positions`
/// ([`View`]); and a line `heap` for a replacement that also picks
/// structures from the view heap. Whether it has that line.
fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad =
            |what: &str| format!("line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])", n + 1);
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!("structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)")));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!("dword {dword} is not the start of a descriptor (a multiple of 8)")));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View { k: k as u8, slot, dword, positions });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, "group-base"] => {
                let index = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                if f.group_base.replace(index).is_some() {
                    return Err(bad("the group base declared twice"));
                }
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    Ok(f)
}

/// A file of the folder: its key (hash, stage) and contents, or why it is
/// refused.
fn load(path: &Path) -> Result<(ReplacementKey, File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".dxil") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)".to_owned()
        );
    };
    let mut bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let c = Container::parse(&bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    if c.size != bytes.len() {
        return Err(format!("{} bytes, its container {}", bytes.len(), c.size));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != kind {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC::RTS0).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    let bindings = bindings(&c)?;
    let native_16bit = uses_native_16bit(&c);
    let digest = larp_shader::emit::container_digest(&bytes);
    let digest_set = bytes[4..20] != digest;
    if digest_set {
        bytes[4..20].copy_from_slice(&digest);
    }
    let file = File {
        path: path.to_owned(),
        bytes,
        digest_set,
        bindings,
        native_16bit,
        views: Vec::new(),
        heap: false,
        interface: None,
    };
    Ok(((hash, stage), file))
}

/// `SFI0`'s feature bit for native 16-bit (low precision) types, which dxc
/// sets for a program compiled with `-enable-16bit-types` that uses them
/// (`float16_t`, `uint16_t`).
const SFI0_NATIVE_LOW_PRECISION: u64 = 1 << 18;

/// Whether the container's program uses native 16-bit types (its `SFI0`
/// feature bits), which only a device with native 16-bit shader operations
/// runs.
fn uses_native_16bit(c: &Container) -> bool {
    c.part(FourCC::SFI0)
        .and_then(|p| p.data.get(..8))
        .is_some_and(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) & SFI0_NATIVE_LOW_PRECISION != 0)
}

/// Whether `device` runs native 16-bit shader operations
/// (`D3D12_OPTIONS4.Native16BitShaderOpsSupported`), `None` if the query
/// fails.
fn native_16bit_supported(device: &ID3D12Device) -> Option<bool> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS4,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    asked.is_ok().then_some(options.Native16BitShaderOpsSupported.as_bool())
}

/// [`native_16bit_supported`] of the host device, queried once when first needed.
static NATIVE_16BIT: OnceLock<Option<bool>> = OnceLock::new();

/// Whether the host device runs native 16-bit shader operations: `None`
/// when no host device is available or when the query failed.
fn native_16bit_ops() -> Option<bool> {
    *NATIVE_16BIT.get_or_init(|| {
        let supported = crate::host::host().and_then(|host| native_16bit_supported(&host.device));
        if supported == Some(false) {
            tracing::warn!("{}", native_16bit_missing(crate::host::on_wine()));
        }
        supported
    })
}

/// The warning a run on a device without native 16-bit shader operations
/// goes on with.
fn native_16bit_missing(wine: bool) -> String {
    const WINE_SHADER_CAPS: &str = " Under Wine/Proton these capabilities come from vkd3d-proton: check that \
                                    vkd3d-proton and the Vulkan driver are current.";
    format!(
        "host device: no native 16-bit shader operations (D3D12_OPTIONS4.Native16BitShaderOpsSupported): \
         the shader replacements that use 16-bit floats are not used, and their programs run as translated, \
         which can be slower.{}",
        if wine { WINE_SHADER_CAPS } else { "" }
    )
}

/// Why a replacement cannot run on the host device, if it cannot: its
/// program uses native 16-bit types (`uses`) and the device reports no
/// native 16-bit shader operations (`device`).
/// An unknown answer (no host device yet, as offline, or a failed query)
/// refuses nothing: the pipeline's creation is then the test.
fn device_refusal(uses: bool, device: Option<bool>) -> Option<&'static str> {
    (uses && device == Some(false)).then_some(
        "it uses native 16-bit types (float16_t) and the host device has no native 16-bit shader operations",
    )
}

/// The resources a container binds by register (`PSV0`: the runtime
/// info's size and the info, the resource count, the record size, the
/// records, each starting type, space, lower and upper register, from
/// version 1 (24-byte records) then the resource kind and flags).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c.part(FourCC::PSV0).ok_or("no PSV0 part: its bindings cannot be checked")?.data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Whether the host's root signature declares register `register` of
/// binding `b`'s kind for a stage translated as `host`
/// (`pipeline::host::HostPipeline::new`): user data as root constants at
/// `b0 space0`, root views at `b/t/u<root parameter> space1` (SRVs and UAVs
/// are raw views or, the layer's own, root descriptors), immediate samplers
/// at `s<n> space0`. A structure binds only at a host structure's slot
/// (`t<SLOT_RTAS + k>`), and nothing else does.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    match b.kind {
        2 => {
            (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0) || root(&host.root_cbvs)
        }
        4 => root(&host.root_srvs) && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure,
        7 => root(&host.root_uavs),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log: `t<slot>=<root parameter>/<dword>`, and
/// `+positions` for one declared with them.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions {
            format!("+positions(u{},u{})", crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL)
        } else {
            String::new()
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a container binds the positions' pool (`u<SLOT_POOL> space1`).
fn reads_positions(file: &File) -> bool {
    file.bindings.iter().any(|b| {
        b.kind == 7 && b.space == ROOT_CBV_SPACE && (b.lower..=b.upper).contains(&u32::from(crate::rt::SLOT_POOL))
    })
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the
/// bytes): the name of its dumps (`VKD3D_SHADER_DUMP_PATH`).
fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}

/// The user-data dword index (`ud[4].x`, `b0 space0`) reserved for
/// [`USER_ZERO`] in hand-written graphics-stage replacements (`#2811`).
/// Console graphics stages have at most 16 user SGPRs (`0..15`), so index
/// 16 follows every layout parameter.
const GRAPHICS_USER_ZERO_INDEX: u32 = 16;

fn binds_raw_srv(file: &File, register: u8) -> bool {
    file.bindings.iter().any(|b| {
        b.kind == 4
            && b.space == ROOT_CBV_SPACE
            && !b.structure
            && (b.lower..=b.upper).contains(&u32::from(register))
    })
}

fn binds_raw_uav(file: &File) -> bool {
    file.bindings.iter().any(|b| b.kind == 7 && b.space == ROOT_CBV_SPACE)
}

fn binds_any_rtas(file: &File) -> bool {
    file.bindings.iter().any(|b| {
        b.kind == 4
            && b.space == ROOT_CBV_SPACE
            && b.structure
            && (b.lower..=b.upper).any(|r| u8::try_from(r).is_ok_and(is_rtas_slot))
    })
}

/// Whether a host-computed `RootType::Other(kind)` dword in the translation
/// is unused by `file` and may be relocated if it occupies
/// [`GRAPHICS_USER_ZERO_INDEX`].
fn unused_host_word(file: &File, kind: u32) -> bool {
    if kind == USER_MEMORY_BASE {
        return !binds_raw_srv(file, SLOT_MEMORY);
    }
    if kind == USER_VIEW_BIAS {
        return !binds_raw_uav(file);
    }
    if kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1 {
        return !binds_raw_srv(file, SLOT_MEMORY) && file.views.is_empty() && !binds_any_rtas(file);
    }
    if kind.wrapping_sub(USER_RTAS) < u32::from(RTAS_VIEWS) {
        return file.views.is_empty() && !binds_any_rtas(file);
    }
    kind == USER_QUAD_MASK
}

/// Ensures a graphics-stage replacement has [`USER_ZERO`] bound at
/// [`GRAPHICS_USER_ZERO_INDEX`] (`ud[4].x`), matching how translated graphics
/// shaders bind `USER_ZERO` on NVIDIA (`lower.rs`), so `#2811` dynamic row
/// indexing works on every GPU and backend.
fn with_user_zero(host: &mut HostShader, file: &File) -> Result<(), String> {
    if host.stage == HwStage::Cs {
        return Ok(());
    }
    // Drop any translation-placed USER_ZERO (whose index varies by shader);
    // the replacement reads GRAPHICS_USER_ZERO_INDEX exclusively.
    host.user_data.retain(|u| u.root != RootType::Other(USER_ZERO));
    if let Some(pos) = host.user_data.iter().position(|u| u.index == GRAPHICS_USER_ZERO_INDEX) {
        let conflict = host.user_data[pos];
        match conflict.root {
            RootType::Other(kind) if unused_host_word(file, kind) => {
                let next = host
                    .user_data
                    .iter()
                    .map(|u| u.index + 1)
                    .max()
                    .unwrap_or(0)
                    .max(GRAPHICS_USER_ZERO_INDEX + 1);
                host.user_data[pos].index = next;
            }
            _ => {
                return Err(format!(
                    "user-data dword {} is already bound as {:?}, cannot place USER_ZERO",
                    GRAPHICS_USER_ZERO_INDEX, conflict.root
                ));
            }
        }
    }
    host.user_data.push(UserData {
        index: GRAPHICS_USER_ZERO_INDEX,
        slot: 0,
        root: RootType::Other(USER_ZERO),
        dword: 0,
    });
    host.user_data.sort_by_key(|u| u.index);
    Ok(())
}

/// `host` with the structure views `views` declared as the translation of a
/// substituted walk declares them (`emit::sites`): root SRV `SLOT_RTAS + k`,
/// and a user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the translation already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View]) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
        }
    }
    Ok(with)
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface. The file's path when it did.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<&'static Path> {
    let file = file(hash, stage)?;
    let device_16bit = file.native_16bit.then(native_16bit_ops).flatten();
    apply_file(hash, stage, file, host, device_16bit)
}

fn apply_file<'a>(
    hash: &str,
    stage: &str,
    file: &'a File,
    host: &mut HostShader,
    device_16bit: Option<bool>,
) -> Option<&'a Path> {
    if let Some(why) = device_refusal(file.native_16bit, device_16bit) {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: {why}; the translation is used"
        );
        return None;
    }
    let mut with = host.clone();
    if let Err(why) = with_user_zero(&mut with, file) {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: {why}; the translation is used"
        );
        return None;
    }
    let with = match with_views(&with, &file.views) {
        Ok(with) => with,
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            return None;
        }
    };
    let undeclared = file.bindings.iter().find_map(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        (unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))).then_some(b)
    });
    if let Some(b) = undeclared {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(
            hash,
            stage,
            file = %file.path.display(),
            "shader replacement refused: it binds {b}, which the host does not declare for this program (it \
             declares: {}); the translation is used",
            interface(&with)
        );
        return None;
    }
    *host = with;
    host.dxil = file.bytes.clone();
    // The replacement's own code says how it reads its views: no place is
    // shown an unsigned twin for it (`crate::halves`).
    host.half_views.clear();
    host.half_accesses = 0;
    // And it takes every entry of its tables as a view's slot alone: none
    // is named by its bytes' place for it
    // (`larp_shader::emit::BYTES_IN_HEAP`).
    host.slot_views = host
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Table)
        .map(|u| (u.slot, larp_shader::emit::EVERY_ENTRY))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    // (nor are the translation's meetings its)
    host.lds_meetings = [0; 2];
    REPLACED.fetch_add(1, Relaxed);
    if file.heap {
        let hash = ReplacementHash::parse(hash).expect("file validated the replacement hash");
        let mut heap = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        if !heap.contains(&hash) {
            heap.push(hash);
        }
    }
    tracing::info!(
        hash,
        stage,
        file = %file.path.display(),
        size = file.bytes.len(),
        blake3 = %&blake3::hash(&file.bytes).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(&file.bytes)),
        digest = if file.digest_set { "set (the file's did not match)" } else { "kept" },
        structure_views = %views_text(&file.views),
        heap_structures = file.heap,
        positions = if reads_positions(file) { "read" } else { "not read" },
        interface = %interface(host),
        "shader replaced"
    );
    Some(&file.path)
}

/// Whether the folder has a usable replacement for program `hash` of `stage`.
pub fn has(hash: &str, stage: &str) -> bool {
    file(hash, stage).is_some()
}

/// Program `hash` of `stage` does not translate: said if the folder has a
/// replacement for it, which then is not used.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = file(hash, stage) else {
        return;
    };
    if file.interface.is_some() {
        // Its interface from the layout was refused: said there.
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, the interface
/// its replacement's `.interface` file asks for, if the folder has both: what
/// [`apply`] then puts the replacement in. Made from the console layout
/// `native`, as the translation binds the same parameters:
/// - user data for each `Constants` and `Table` parameter: dword `d` of the
///   parameter at index `user_data + d` (a parameter's ranges share it);
/// - the table lists `t<SLOT_TABLES>` when a table holds views;
/// - root descriptors (`Descriptor` parameters) as root views `b`, `t` or
///   `u<root parameter> space1` by the kind the used-resource list gives (a
///   root UAV gets no bias dword: the replacement reads it from its start);
/// - what the file adds ([`Interface`]).
///
/// A program with a spilled user-data table is refused (its parameters'
/// dwords are not where the layout says), as is a layout parameter of another
/// kind.
pub fn without_translation(hash: &str, stage: &str, native: &NativeProgram) -> Option<HostShader> {
    let file = file(hash, stage)?;
    let f = file.interface.as_ref()?;
    let refuse = |why: String| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        None
    };
    if larp_shader::spill::is_spilled(native) {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        dxil: Vec::new(),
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
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> =
                    native.used.iter().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => return refuse(format!("root descriptor parameter {} is read as {kinds:?}", p.slot)),
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables =
        native.used.iter().any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if f.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    // The bytes each raw buffer view of the heap begins early by, as the
    // translation binds them for a program that reads views from tables or
    // the heap.
    if views_in_tables || f.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if let Some(index) = f.group_base {
        if host.user_data.iter().any(|u| u.index == index) {
            return refuse(format!("user-data dword {index} is the layout's and the group base's"));
        }
        host.user_data.push(UserData { index, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 });
    }
    for &(words, compare) in &f.samplers {
        let mut s = StaticSampler::from_words(words);
        if compare {
            s.filter |= 0x80;
        }
        host.samplers.push(words);
        host.static_samplers.push(s);
    }
    host.user_data.sort_by_key(|u| u.index);
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        interface = %interface(&host),
        "shader replacement: the program does not translate, the replacement's interface is made from the console \
         layout and its .interface file"
    );
    Some(host)
}

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    ReplacementHash::parse(hash).is_some_and(|hash| HEAP.lock().unwrap_or_else(|e| e.into_inner()).contains(&hash))
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [REPLACED.load(Relaxed), REFUSED.load(Relaxed), UNTRANSLATED.load(Relaxed)]
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let [replaced, refused, untranslated] = counts();
    let without_translation = WITHOUT.load(Relaxed);
    tracing::debug!(
        replaced,
        without_translation,
        refused,
        untranslated,
        "shader replacements since the start: programs replaced, of which without a translation (an interface \
         from the layout), files refused (when the folder was read or at the program's first use), files for \
         programs that do not translate"
    );
}

#[cfg(test)]
mod tests {
    use super::{File, ReplacementHash, Replacements, SHADOW, key, needs_shadow_od, retired};
    use std::sync::OnceLock;

    #[test]
    fn shadow_guard_requires_native_blackwell_and_an_affected_driver() {
        let name = "NVIDIA GeForce RTX 5070 Ti";
        let umd = |revision: u64| (32u64 << 48) | (16u64 << 16) | revision;
        for (revision, expected) in [(1599, false), (1600, true), (1692, true), (2099, true), (2100, false)] {
            assert_eq!(needs_shadow_od(0x10de, false, name, || Some(umd(revision))), expected);
        }
        assert!(!needs_shadow_od(0x10de, false, name, || None));
        assert!(!needs_shadow_od(0x10de, false, name, || Some((15 << 16) | 9144)));
        assert!(!needs_shadow_od(0x10de, true, name, || panic!("Wine")));
        assert!(!needs_shadow_od(0x1002, false, name, || panic!("AMD")));
        for other in ["RTX 4090", "Quadro RTX 5000", "RTX 5000 Ada Generation", "RTX 500", "RTX 50000"] {
            assert!(!needs_shadow_od(0x10de, false, other, || panic!("{other}")));
        }
        for model in ["RTX 5060 Ti", "RTX 5070TI", "RTX 5090 Laptop GPU", "RTX PRO 6000 Blackwell"] {
            assert!(needs_shadow_od(0x10de, false, model, || Some(umd(1692))));
        }
    }

    // Packaging checks file names and digests. Also run both actual files
    // through the runtime parser and selector for the system in #894.
    #[test]
    #[ignore = "requires the unpacked Windows release from scripts/build-release.ps1"]
    fn packaged_shadow_variant_for_blackwell_616_92() {
        let dir = std::env::var_os("LARP_SHADER_REPLACE").map(std::path::PathBuf::from).unwrap_or_else(|| {
            let workspace = std::env::var_os("NEOVI_WORKSPACE").map(std::path::PathBuf::from).unwrap_or_else(|| {
                let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap();
                repo.with_file_name(format!("{}-workspace", repo.file_name().unwrap().to_string_lossy()))
            });
            workspace.join("run/current/shader-replace")
        });
        let replacements = super::read(&dir).expect("read packaged shader replacements");
        let selected = |revision| {
            let umd = (32u64 << 48) | (16u64 << 16) | revision;
            needs_shadow_od(0x10de, false, "NVIDIA GeForce RTX 5060 Ti", || Some(umd))
        };
        let name = "191ecaed66eea3b1.compute.dxil";
        let guarded = replacements.active(SHADOW, selected(1692));
        let normal = replacements.active(SHADOW, selected(2147)).expect("load standard shader");
        assert_eq!(normal.path, dir.join(name));
        // Pin both DXC 1.8.2502.11 release fixtures independently of the
        // selection logic. A stale allowlist must fail the structured case.
        match normal.bytes.len() {
            40_636 => {
                assert_eq!(normal.bytes[4..20], 0x81e6d9bcb4e0885803ea1292e87484a3u128.to_be_bytes());
                assert_eq!(guarded.expect("structured shader").path, normal.path);
                assert_eq!(replacements.identity(selected(1692)), replacements.identity(selected(2147)));
                assert!(replacements.shadow_od.get().is_none());
            }
            173_416 => {
                assert_eq!(normal.bytes[4..20], 0xdb878502998aab18dab0af2f90bd33b4u128.to_be_bytes());
                // v0.6.3 shipped the flat shader without a sidecar. Exercise
                // both that layout and the later guarded package.
                let sidecar = dir.join("nvidia-od").join(name);
                if sidecar.try_exists().unwrap() {
                    let guarded = guarded.expect("load distinct legacy sidecar");
                    assert_eq!(guarded.path, sidecar);
                    assert_eq!(guarded.bytes.len(), 513_544);
                    assert_eq!(guarded.bytes[4..20], 0xbf21455fd9183d724ac2c858e484a221u128.to_be_bytes());
                } else {
                    assert!(guarded.is_none());
                }
                assert_ne!(replacements.identity(selected(1692)), replacements.identity(selected(2147)));
                check_rejected_shadow_variants(&normal.bytes, name);
            }
            size => panic!("unexpected shadow fixture ({size} bytes), verify compiler version"),
        }
    }

    fn check_rejected_shadow_variants(legacy: &[u8], name: &str) {
        let dir = std::env::temp_dir().join(format!("larp-shadow-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::create_dir(dir.join("nvidia-od")).unwrap();
        std::fs::write(dir.join(name), legacy).unwrap();
        let mut skipped = None;
        for bytes in [None, Some(legacy), Some(&b"not DXIL"[..])] {
            if let Some(data) = bytes {
                std::fs::write(dir.join("nvidia-od").join(name), data).unwrap();
            }
            let files = super::read(&dir).unwrap();
            assert!(files.active(SHADOW, true).is_none());
            assert_eq!(files.active(SHADOW, false).unwrap().bytes, legacy);
            let identity = files.identity(true);
            assert_ne!(identity, files.identity(false));
            assert_eq!(*skipped.get_or_insert(identity), identity);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shadow_lookup_and_manifest_use_only_the_selected_variant() {
        let file = |byte| File {
            path: std::env::temp_dir()
                .join(format!("missing-shadow-{}", std::process::id()))
                .join("191ecaed66eea3b1.compute.dxil"),
            bytes: vec![byte],
            digest_set: false,
            bindings: vec![],
            native_16bit: false,
            views: vec![],
            heap: false,
            interface: None,
        };
        let pixel = (SHADOW.0, "pixel");
        let other = (ReplacementHash(42), "compute");
        let folder = |base, od: Option<u8>| Replacements {
            files: [(SHADOW, file(base)), (pixel, file(3)), (other, file(4))].into(),
            shadow_od: od.map_or_else(OnceLock::new, |byte| OnceLock::from(Some(file(byte)))),
        };
        let mut structured = folder(1, None);
        let base = structured.files.get_mut(&SHADOW).unwrap();
        base.bytes.resize(40_636, 0);
        base.bytes[4..20].copy_from_slice(&0x81e6d9bcb4e0885803ea1292e87484a3u128.to_be_bytes());
        assert!(std::ptr::eq(
            structured.active(SHADOW, true).unwrap(),
            structured.active(SHADOW, false).unwrap()
        ));
        assert_eq!(structured.identity(true), structured.identity(false));
        assert!(structured.shadow_od.get().is_none());
        structured.files.get_mut(&SHADOW).unwrap().bytes[4] ^= 1;
        assert!(structured.active(SHADOW, true).is_none());
        assert_ne!(structured.identity(true), structured.identity(false));

        let ready = folder(1, Some(2));
        let missing = folder(1, None);
        assert_eq!(ready.active(SHADOW, false).unwrap().bytes, [1]);
        assert_eq!(ready.active(SHADOW, true).unwrap().bytes, [2]);
        assert_eq!(ready.active(pixel, true).unwrap().bytes, [3]);
        assert_eq!(ready.active(other, true).unwrap().bytes, [4]);
        assert_eq!(missing.active(SHADOW, false).unwrap().bytes, [1]);
        assert_eq!(ready.identity(false), missing.identity(false));
        assert!(missing.shadow_od.get().is_none());
        assert!(missing.active(SHADOW, true).is_none());
        assert!(matches!(missing.shadow_od.get(), Some(None)));
        assert_ne!(ready.identity(true), ready.identity(false));
        assert_ne!(ready.identity(true), missing.identity(true));
        assert_ne!(missing.identity(true), missing.identity(false));
        assert_eq!(ready.identity(true), folder(5, Some(2)).identity(true));
        assert_ne!(ready.identity(true), folder(1, Some(5)).identity(true));
    }

    #[test]
    fn retired_replacements_match_whole_names_only() {
        assert!(retired("adc5c689b0552cc2.mesh.dxil"));
        assert!(retired("b7a81f5b96f4ca93.mesh.views"));
        assert!(retired("6697dff15287e544.compute.dxil"));
        assert!(!retired("6697dff15287e544.pixel.dxil"));
        assert!(!retired("adc5c689b0552cc2.meshx.dxil"));
        assert!(!retired("adc5c689b0552cc2.pixel.dxil"));
        assert!(!retired("0000caed66eea3b1.compute.dxil"));
    }

    #[test]
    fn all_eleven_restored_graphics_shaders_are_unretired_and_seven_stay_retired() {
        let restored = [
            "1d7b30217b395cd8.vertex",
            "23f70fe3863757dc.vertex",
            "25ebc92075b62822.vertex",
            "72c739b61097456d.vertex",
            "e732a8b4bea4c0dd.vertex",
            "43e24028d4a1faef.pixel",
            "43fc2af1f70920f1.pixel",
            "456f02b52910aabc.pixel",
            "2d0cace65bc05bb2.pixel",
            "f841ad74ec6e7367.mesh",
            "5bd95fdec765c0d6.mesh",
        ];
        for name in restored {
            assert!(!super::RETIRED.contains(&name), "{name} should be un-retired");
            assert!(!retired(&format!("{name}.dxil")), "{name}.dxil should be un-retired");
        }
        let kept_retired = [
            "adc5c689b0552cc2.mesh",
            "89a622617919c92a.mesh",
            "a6a6702e5c2a8ba9.mesh",
            "b7a81f5b96f4ca93.mesh",
            "64ea0f3428db6a24.pixel",
            "6539386abadf88c7.pixel",
            "6697dff15287e544.compute",
        ];
        assert_eq!(super::RETIRED.len(), kept_retired.len());
        for name in kept_retired {
            assert!(super::RETIRED.contains(&name), "{name} must stay retired");
            assert!(retired(&format!("{name}.dxil")), "{name}.dxil must stay retired");
        }
    }

    #[test]
    fn replacement_hash_preserves_the_filename_format() {
        let (hash, stage, _) = key("0000caed66eea3b1.compute.dxil", ".dxil").unwrap();
        assert_eq!(hash, ReplacementHash(0x0000_caed_66ee_a3b1));
        assert_eq!(hash.to_string(), "0000caed66eea3b1");
        assert_eq!(stage, "compute");
        for invalid in ["0000CAED66EEA3B1", "0000caed66eea3", "0000caed66eea3bZ"] {
            assert!(ReplacementHash::parse(invalid).is_none());
        }
    }
}

#[cfg(test)]
mod user_zero_tests {
    use super::{Binding, File, GRAPHICS_USER_ZERO_INDEX, View, apply_file};
    use larp_shader::emit::{HostShader, ROOT_CBV_SPACE, USER_DATA_SPACE, USER_MEMORY_BASE, USER_ZERO, UserData};
    use larp_shader::emit::sites::{SLOT_RTAS, USER_RTAS};
    use larp_shader::{HwStage, RootType};
    use std::path::PathBuf;

    fn base_host(stage: HwStage, user_data: Vec<UserData>) -> HostShader {
        HostShader {
            stage,
            dxil: vec![1, 2, 3],
            user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: vec![252, 253],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    fn replacement_file(bindings: Vec<Binding>, views: Vec<View>) -> File {
        File {
            path: PathBuf::from("test.dxil"),
            bytes: vec![9, 9, 9, 9],
            digest_set: false,
            bindings,
            native_16bit: false,
            views,
            heap: false,
            interface: None,
        }
    }

    fn b0_binding() -> Binding {
        Binding { kind: 2, space: USER_DATA_SPACE, lower: 0, upper: 0, structure: false }
    }

    #[test]
    fn graphics_replacements_bind_user_zero_at_dword_16_and_compute_skips_it() {
        let base_ud = vec![
            UserData { index: 8, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 9, slot: 1, root: RootType::Table, dword: 0 },
            UserData { index: 14, slot: 4, root: RootType::Constants, dword: 1 },
        ];
        let file = replacement_file(vec![b0_binding()], Vec::new());

        // Non-NVIDIA / translated without USER_ZERO: graphics stages gain USER_ZERO at index 16 (20 dwords).
        for (stage, name) in [(HwStage::Vs, "vertex"), (HwStage::Ps, "pixel"), (HwStage::Ms, "mesh")] {
            let mut host = base_host(stage, base_ud.clone());
            assert!(apply_file("0123456789abcdef", name, &file, &mut host, None).is_some());
            assert_eq!(host.dxil, [9, 9, 9, 9]);
            assert_eq!(host.user_data_dwords(), 20);
            let zeros: Vec<_> = host
                .user_data
                .iter()
                .filter(|u| u.root == RootType::Other(USER_ZERO))
                .collect();
            assert_eq!(
                zeros,
                vec![&UserData { index: GRAPHICS_USER_ZERO_INDEX, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 }]
            );
        }

        // NVIDIA translation already emitted USER_ZERO at another index (15): replaced cleanly at 16.
        let mut with_old_zero = base_ud.clone();
        with_old_zero.push(UserData { index: 15, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 });
        let mut host = base_host(HwStage::Ps, with_old_zero);
        assert!(apply_file("0123456789abcdef", "pixel", &file, &mut host, None).is_some());
        let zeros: Vec<_> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Other(USER_ZERO))
            .collect();
        assert_eq!(zeros.len(), 1);
        assert_eq!(zeros[0].index, GRAPHICS_USER_ZERO_INDEX);

        // Compute shaders do not inject USER_ZERO.
        let mut cs_host = base_host(HwStage::Cs, base_ud.clone());
        assert!(apply_file("0123456789abcdef", "compute", &file, &mut cs_host, None).is_some());
        assert!(!cs_host.user_data.iter().any(|u| u.root == RootType::Other(USER_ZERO)));
        assert_eq!(cs_host.user_data_dwords(), 16);

        // Unused translation USER_MEMORY_BASE at 16 is relocated so USER_ZERO still lands at 16.
        let mut mem_ud = base_ud.clone();
        mem_ud.push(UserData { index: 16, slot: 0, root: RootType::Other(USER_MEMORY_BASE), dword: 0 });
        let mut mem_host = base_host(HwStage::Ps, mem_ud);
        assert!(apply_file("0123456789abcdef", "pixel", &file, &mut mem_host, None).is_some());
        assert!(mem_host
            .user_data
            .contains(&UserData { index: 16, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 }));
        assert!(mem_host
            .user_data
            .contains(&UserData { index: 17, slot: 0, root: RootType::Other(USER_MEMORY_BASE), dword: 0 }));

        // If index 16 holds a live parameter the replacement actually reads, refuse cleanly.
        let mut conflict_ud = base_ud.clone();
        conflict_ud.push(UserData { index: 16, slot: 5, root: RootType::Constants, dword: 0 });
        let mut conflict_host = base_host(HwStage::Ps, conflict_ud);
        let before = conflict_host.clone();
        assert!(apply_file("0123456789abcdef", "pixel", &file, &mut conflict_host, None).is_none());
        assert_eq!(conflict_host, before);

        // Declared .views USER_RTAS goes after USER_ZERO (at index 17).
        let rtas_file = replacement_file(
            vec![
                b0_binding(),
                Binding {
                    kind: 4,
                    space: ROOT_CBV_SPACE,
                    lower: u32::from(SLOT_RTAS),
                    upper: u32::from(SLOT_RTAS),
                    structure: true,
                },
            ],
            vec![View { k: 0, slot: 1, dword: 24, positions: false }],
        );
        let mut rtas_host = base_host(HwStage::Ps, base_ud);
        assert!(apply_file("0123456789abcdef", "pixel", &rtas_file, &mut rtas_host, None).is_some());
        assert!(rtas_host
            .user_data
            .contains(&UserData { index: 16, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 }));
        assert!(rtas_host
            .user_data
            .contains(&UserData { index: 17, slot: 1, root: RootType::Other(USER_RTAS), dword: 24 }));
    }
}

#[cfg(test)]
mod native_16bit_tests {
    use super::{Container, File, ReplacementHash, Replacements, apply_file, device_refusal, native_16bit_missing, uses_native_16bit};
    use larp_shader::HwStage;
    use larp_shader::emit::HostShader;
    use std::path::PathBuf;
    use std::sync::OnceLock;

    /// A container of one `SFI0` part holding `flags`.
    fn with_features(flags: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"DXBC");
        bytes.extend_from_slice(&[0; 16]);
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&52u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&36u32.to_le_bytes());
        bytes.extend_from_slice(b"SFI0");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&flags.to_le_bytes());
        bytes
    }

    #[test]
    fn the_native_low_precision_feature_bit_is_read_from_sfi0() {
        // What dxc 1.10 writes for a cs_6_6 program using float16_t with
        // -enable-16bit-types (0x40000), alone and with other feature bits beside it.
        for flags in [0x4_0000, 0x4_0000 | 0x4000 | 0x2] {
            let bytes = with_features(flags);
            assert!(uses_native_16bit(&Container::parse(&bytes).unwrap()), "{flags:#x}");
        }
        for flags in [0, 0x4000 | 0x2, 0x10] {
            let bytes = with_features(flags);
            assert!(!uses_native_16bit(&Container::parse(&bytes).unwrap()), "{flags:#x}");
        }
        // No SFI0 part: nothing is required.
        let mut none = with_features(0);
        none.truncate(32);
        none[24..28].copy_from_slice(&32u32.to_le_bytes());
        none[28..32].copy_from_slice(&0u32.to_le_bytes());
        assert!(!uses_native_16bit(&Container::parse(&none).unwrap()));
    }

    #[test]
    fn only_a_device_known_to_lack_native_16bit_ops_refuses_a_16bit_replacement() {
        assert!(device_refusal(true, Some(false)).is_some_and(|why| why.contains("16-bit")));
        assert_eq!(device_refusal(true, Some(true)), None);
        // Unknown (no host device yet, offline translate, failed query): not refused here.
        assert_eq!(device_refusal(true, None), None);
        for device in [Some(false), Some(true), None] {
            assert_eq!(device_refusal(false, device), None);
        }
    }

    #[test]
    fn missing_native_16bit_warning_names_capability_and_wine_hint() {
        let native = native_16bit_missing(false);
        for part in ["Native16BitShaderOpsSupported", "shader replacements", "run as translated"] {
            assert!(native.contains(part), "{part:?} in {native}");
        }
        assert!(!native.contains("vkd3d"), "{native}");
        assert!(native_16bit_missing(true).contains("vkd3d-proton"));
    }

    #[test]
    fn apply_file_and_identity_gate_native_16bit_replacements() {
        let file = File {
            path: PathBuf::from("1234567890abcdef.compute.dxil"),
            bytes: vec![7, 7, 7, 7],
            digest_set: false,
            bindings: Vec::new(),
            native_16bit: true,
            views: Vec::new(),
            heap: false,
            interface: None,
        };
        let empty_host = || HostShader {
            stage: HwStage::Cs,
            dxil: vec![1, 2],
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
        };

        let mut refused_host = empty_host();
        assert!(apply_file("1234567890abcdef", "compute", &file, &mut refused_host, Some(false)).is_none());
        assert_eq!(refused_host.dxil, [1, 2]);

        for device in [Some(true), None] {
            let mut ok_host = empty_host();
            assert!(apply_file("1234567890abcdef", "compute", &file, &mut ok_host, device).is_some());
            assert_eq!(ok_host.dxil, [7, 7, 7, 7]);
        }

        let replacements = Replacements {
            files: [((ReplacementHash(0x1234_5678_90ab_cdef), "compute"), file)].into(),
            shadow_od: OnceLock::new(),
        };
        assert_ne!(
            replacements.identity_with(false, Some(false)),
            replacements.identity_with(false, Some(true))
        );
        assert_eq!(
            replacements.identity_with(false, None),
            replacements.identity_with(false, Some(true))
        );
    }
}
