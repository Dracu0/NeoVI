//! Loading a prepared image as a real Windows module and binding it.

use std::collections::HashSet;
use std::ffi::{CString, c_void};
use std::io::{ErrorKind, Read};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use anyhow::{Context, Result, bail};
use larp_pe::{ImageInfo, ImportSymbol};
use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

use crate::thunks::{ImportSite, ThunkBlock, UnimplementedPolicy};
use crate::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, PreparedImage, Provenance, Resolution,
};

/// A title image mapped into this process. A clone names the same mapping
/// (no reference of its own): unload one copy only.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    module: HMODULE,
    path: PathBuf,
    info: ImageInfo,
}

// SAFETY: HMODULE is a process-wide handle (the base address); using it from
// any thread is fine.
unsafe impl Send for LoadedImage {}
// SAFETY: as above; `LoadedImage` has no interior mutability.
unsafe impl Sync for LoadedImage {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingImport {
    pub dll: String,
    pub symbol: String,
}

/// Outcome of [`LoadedImage::bind_imports`].
#[derive(Debug, Default, Clone)]
pub struct BindReport {
    pub hle: usize,
    pub host: usize,
    pub title: usize,
    pub missing: Vec<MissingImport>,
}

/// Writes the prepared copy into `dir` and maps it with the Windows loader.
///
/// `dir` receives derived game data, so it must be outside the repository.
pub fn load(prepared: &PreparedImage, dir: &Path) -> Result<LoadedImage> {
    larp_core::ensure_outside_repo(dir)?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = dir.join(prepared.file_name());
    write_if_changed(&path, &prepared.bytes)?;

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: `wide` is a NUL-terminated path. The image has no entry point
    // and no imports, so loading it runs no title code.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
    if module.is_null() {
        bail!(
            "LoadLibraryExW({}) failed: {}{}",
            path.display(),
            std::io::Error::last_os_error(),
            if prepared.info.has_relocations {
                ""
            } else {
                " (image has no relocations; its preferred base may be taken)"
            }
        );
    }
    let loaded = LoadedImage {
        module,
        path,
        info: prepared.info.clone(),
    };
    // A DLL indexes its TLS properly; only an exe assumes index 0.
    if !loaded.info.is_dll() {
        // SAFETY: just mapped, and no title code has run.
        unsafe { crate::tls::redirect(loaded.base(), &loaded.info) }?;
    }
    // SAFETY: just mapped, and no title code has run.
    unsafe { crate::console_insn::patch_clzero_loops(loaded.base(), &loaded.info) }?;
    tracing::debug!(
        base = format_args!("{:#x}", loaded.base()),
        preferred = format_args!("{:#x}", loaded.info.image_base),
        path = %loaded.path.display(),
        "image mapped"
    );
    crate::threads::mapped(&loaded);
    Ok(loaded)
}

/// Maps the DLLs the title ships in `title_dir` that `main` imports,
/// directly or through each other, in initialisation order (dependencies
/// first). Only DLL names `wanted` accepts are considered, so DLLs the host
/// or our runtime provide stay with them. Imports are not bound.
pub fn load_title_dlls(
    main: &ImageInfo,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_imports(main, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

/// Maps the DLL `name` from `title_dir` like [`load_title_dlls`] does, with
/// the title DLLs it imports (dependencies first, `name` last); empty if
/// `wanted` refuses it or the folder has no such file. For DLLs a title
/// loads itself; `wanted` must refuse those already mapped.
pub fn load_title_dll(
    name: &str,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_dll(name, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

fn map_imports(
    info: &ImageInfo,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        map_dll(&module.dll, dirs, wanted, seen, loaded)?;
    }
    Ok(())
}

fn map_dll(
    name: &str,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    let name = name.to_ascii_lowercase();
    let path = dirs.0.join(&name);
    if !seen.insert(name.clone()) || !wanted(&name) || !path.is_file() {
        return Ok(());
    }
    let original = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let prepared = crate::prepare::prepare_owned(original)
        .with_context(|| format!("preparing {}", path.display()))?;
    let image = load(&prepared, dirs.1).with_context(|| format!("loading {}", path.display()))?;
    drop(prepared);
    map_imports(&image.info, dirs, wanted, seen, loaded)?;
    loaded.push((name, image));
    Ok(())
}

/// Resolves through `inner`, then through the exports of the title's DLLs.
pub struct WithTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [(String, LoadedImage)],
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        self.dlls
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol(symbol))
            .map_or(Resolution::Missing, |address| Resolution::Found {
                address,
                provenance: Provenance::Title,
            })
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<()> {
    if std::fs::File::open(path).is_ok_and(|file| same_image(file, bytes)) {
        return Ok(());
    }
    publish(path, bytes)
}

/// `<file-name>.<pid>.tmp` next to `path`. Only two larp processes can race on
/// one image (loads inside a process run one after another), so the pid is
/// enough. The name is appended to the whole file name, so `image.dll` and
/// `image.exe` never share a staging file.
fn staging_path(path: &Path, pid: u32) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy());
    path.with_file_name(format!("{}.{pid}.tmp", name.unwrap_or_default()))
}

/// Stages `bytes` in [`staging_path`] and renames it over `path`. The staging
/// file is removed on any failure. If the rename fails but `path` already
/// holds exactly `bytes` (another launch published the same image and has it
/// mapped), that copy is accepted.
fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = staging_path(path, std::process::id());
    let written = std::fs::write(&tmp, bytes)
        .with_context(|| format!("writing {}", tmp.display()))
        .and_then(|()| {
            std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))
        });
    let Err(error) = written else {
        return Ok(());
    };
    let _ = std::fs::remove_file(&tmp);
    if std::fs::File::open(path).is_ok_and(|file| same_image(file, bytes)) {
        return Ok(());
    }
    Err(error)
}

/// Compare the cached image without allocating another executable-sized buffer.
fn same_image(mut file: impl Read, bytes: &[u8]) -> bool {
    const CHUNK: usize = 64 * 1024;
    let mut buffer = vec![0; bytes.len().min(CHUNK)];
    for chunk in bytes.chunks(CHUNK) {
        let read = &mut buffer[..chunk.len()];
        if file.read_exact(read).is_err() || read != chunk {
            return false;
        }
    }
    matches!(file.read_exact(&mut [0]), Err(e) if e.kind() == ErrorKind::UnexpectedEof)
}

impl LoadedImage {
    pub fn base(&self) -> usize {
        self.module as usize
    }

    /// Parsed from the original image (imports, entry point, TLS callbacks).
    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// Address of an export of the image, if it has one by that name.
    pub fn export(&self, name: &str) -> Option<usize> {
        let name = CString::new(name).ok()?;
        // SAFETY: valid module handle and NUL-terminated name.
        unsafe { GetProcAddress(self.module, name.as_ptr().cast()) }
            .map(|f| f as *const () as usize)
    }

    /// Address of an export, by name or ordinal.
    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        match symbol {
            ImportSymbol::Name { name, .. } => self.export(name),
            // SAFETY: MAKEINTRESOURCE-style ordinal lookup on a valid module.
            ImportSymbol::Ordinal(o) => unsafe { GetProcAddress(self.module, *o as usize as _) }
                .map(|f| f as *const () as usize),
        }
    }

    /// Fills every IAT slot of the image.
    ///
    /// Each import goes to `resolver`; whatever it cannot resolve gets an
    /// unimplemented-import stub that behaves according to `policy`.
    pub fn bind_imports(
        &self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut report = BindReport::default();
        let mut slots: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut unresolved: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        // Delay-load slots are bound eagerly too, so the title's own
        // delay-load helper (which would ask the host) never runs.
        for module in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &module.entries {
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            Provenance::Host => report.host += 1,
                            Provenance::Title => report.title += 1,
                        }
                        slots.push((entry.iat_slot_rva, address));
                    }
                    Resolution::Missing => {
                        unresolved.push((entry.iat_slot_rva, &module.dll, &entry.symbol));
                    }
                }
            }
        }

        if !unresolved.is_empty() {
            let mut block = ThunkBlock::new(unresolved.len())?;
            for (slot, dll, symbol) in unresolved {
                let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
                    dll: dll.to_owned(),
                    symbol: symbol.to_string(),
                    policy,
                    calls: AtomicU64::new(0),
                }));
                slots.push((slot, block.emit(site)?));
                report.missing.push(MissingImport {
                    dll: site.dll.clone(),
                    symbol: site.symbol.clone(),
                });
            }
            block.seal()?;
        }

        self.write_slots(&slots)?;
        Ok(report)
    }

    /// The IAT slot (RVA) of the import of a DLL whose name holds `dll`
    /// (any case) and whose symbol name holds `symbol`, and the address it
    /// was bound to; None if the image has no such import.
    pub fn bound_import(&self, dll: &str, symbol: &str) -> Option<(u32, usize)> {
        let dll = dll.to_ascii_lowercase();
        let entry = self
            .info
            .imports
            .iter()
            .filter(|m| m.dll.to_ascii_lowercase().contains(&dll))
            .flat_map(|m| &m.entries)
            .find(|e| matches!(&e.symbol, ImportSymbol::Name { name, .. } if name.contains(symbol)))?;
        let slot = (self.base() + entry.iat_slot_rva as usize) as *const u64;
        // SAFETY: the parser only yields slots inside the image, which are
        // readable once mapped.
        Some((entry.iat_slot_rva, unsafe { slot.read_volatile() } as usize))
    }

    /// Puts `hook` in the IAT slot [`Self::bound_import`] finds, once
    /// imports are bound; returns what the slot held (the function to call
    /// on). None if the image has no such import. The title must not run
    /// yet.
    pub fn hook_import(&self, dll: &str, symbol: &str, hook: usize) -> Result<Option<usize>> {
        let Some((rva, original)) = self.bound_import(dll, symbol) else {
            return Ok(None);
        };
        self.write_slots(&[(rva, hook)])?;
        Ok(Some(original))
    }

    fn in_code(&self, rva: u32, len: u32) -> Option<bool> {
        const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
        let end = rva.checked_add(len)?;
        self.info
            .sections
            .iter()
            .find(|section| {
                let section_end = section.rva.checked_add(section.virtual_size);
                rva >= section.rva && section_end.is_some_and(|section_end| end <= section_end)
            })
            .map(|section| section.characteristics & SCN_MEM_EXECUTE != 0)
    }

    fn pointer_slot(&self, rva: u32) -> Result<*mut usize, SlotError> {
        if !rva
            .checked_add(8)
            .is_some_and(|end| end <= self.info.size_of_image)
        {
            return Err(SlotError::OutsideImage { rva });
        }
        if !rva.is_multiple_of(8) {
            return Err(SlotError::Misaligned { rva });
        }
        if self.in_code(rva, 8) != Some(false) {
            return Err(SlotError::NotData { rva });
        }
        Ok((self.base() + rva as usize) as *mut usize)
    }

    /// The address of the code at `rva`, in a code section.
    pub fn code_address(&self, rva: u32) -> Result<usize, SlotError> {
        if rva >= self.info.size_of_image {
            return Err(SlotError::OutsideImage { rva });
        }
        if self.in_code(rva, 1) != Some(true) {
            return Err(SlotError::NotCode { rva });
        }
        Ok(self.base() + rva as usize)
    }

    /// The pointer in the slot at `rva`, read before a hook is placed there.
    ///
    /// # Safety
    /// No title thread runs yet, and the slot's page is readable.
    pub unsafe fn read_pointer(&self, rva: u32) -> Result<usize, SlotError> {
        let slot = self.pointer_slot(rva)?;
        Ok(unsafe { slot.read_volatile() })
    }

    /// Puts `pointer` in the slot at `rva`, for a hook placed before the
    /// title runs.
    ///
    /// # Safety
    /// No title thread runs yet.
    pub unsafe fn write_pointer(&self, rva: u32, pointer: usize) -> Result<(), SlotError> {
        let slot = self.pointer_slot(rva)?;
        unsafe { write_slot(slot, rva, pointer) }
    }

    /// Protects and restores each 4 KiB page once for all IAT slots on it:
    /// import tables can sit in sections with different protections (delay-load
    /// tables in `.didat`), so each page's original protection is restored
    /// individually.
    fn write_slots(&self, slots: &[(u32, usize)]) -> Result<()> {
        write_slots_at(self.base(), slots)
    }

    /// Calls the image's TLS callbacks with `reason` (e.g. `DLL_PROCESS_ATTACH`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, std::ptr::null_mut()) }
    }

    /// # Safety
    /// See [`Self::run_tls_callbacks`].
    unsafe fn tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else { return };
        for &rva in &tls.callback_rvas {
            type TlsCallback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
            // SAFETY: the RVA came from the image's own TLS directory.
            let callback: TlsCallback = unsafe { std::mem::transmute(self.base() + rva as usize) };
            // SAFETY: the caller guarantees imports are bound.
            unsafe { callback(self.module, reason, reserved) };
        }
    }

    /// Initialises a DLL as the Windows loader would: its TLS callbacks,
    /// then `DllMain(DLL_PROCESS_ATTACH)`. From then on it hears of every
    /// thread start and end (see `threads`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first, and the DLLs this one
    /// depends on attached.
    pub unsafe fn attach(&self) -> Result<()> {
        // SAFETY: forwarded from the caller.
        if unsafe { self.notify(DLL_PROCESS_ATTACH, true, std::ptr::null_mut()) } == Some(0) {
            bail!("DllMain returned FALSE");
        }
        crate::threads::attached(self.base());
        Ok(())
    }

    /// `DLL_PROCESS_DETACH` as `FreeLibrary` sends it (TLS callbacks, then
    /// `DllMain`); the image hears of no more threads.
    ///
    /// # Safety
    /// Runs title code. The image must have been attached (or its attach
    /// failed), and no other thread may be using it.
    pub unsafe fn detach(&self) {
        crate::threads::detached(self.base());
        // SAFETY: forwarded from the caller.
        unsafe { self.notify(DLL_PROCESS_DETACH, true, std::ptr::null_mut()) };
    }

    /// Runs the image's TLS callbacks with `reason`, then, if `dll_main` and
    /// the image is a DLL with an entry point, its `DllMain`, whose result
    /// is returned. `reserved` is the entry points' third argument.
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub(crate) unsafe fn notify(
        &self,
        reason: u32,
        dll_main: bool,
        reserved: *mut c_void,
    ) -> Option<i32> {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, reserved) };
        if !dll_main || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        type DllMain = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
        // SAFETY: the entry RVA came from the original image header.
        let main: DllMain =
            unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
        // SAFETY: forwarded from the caller.
        Some(unsafe { main(self.module, reason, reserved) })
    }

    /// Starts the title: on a new thread with the stack size from the image
    /// header, attaches `dlls` in order (see [`Self::attach`]), runs the
    /// image's TLS callbacks (`DLL_PROCESS_ATTACH`), then its original entry
    /// point. `on_start` runs first on that thread, before any title code.
    /// Returns the thread so the caller can join it.
    ///
    /// # Safety
    /// Runs title code. Imports of the image and of `dlls` must be bound.
    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
        on_start: fn(),
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("image has no entry point");
        }
        let stack = usize::try_from(self.info.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(1 << 20);
        std::thread::Builder::new()
            .name("title-main".into())
            .stack_size(stack)
            .spawn(move || {
                on_start();
                #[cfg(feature = "diagnostics")]
                crate::tls_watch::arm_this_thread();
                for (name, dll) in &dlls {
                    // SAFETY: forwarded from the caller of `spawn_main`.
                    unsafe { dll.attach() }.with_context(|| format!("attaching {name}"))?;
                }
                // SAFETY: forwarded from the caller of `spawn_main`.
                unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                crate::threads::attached(self.base());
                type Entry = unsafe extern "system" fn(*mut c_void) -> u32;
                // SAFETY: the entry RVA came from the original image header.
                let entry: Entry =
                    unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
                // SAFETY: forwarded from the caller of `spawn_main`.
                Ok(unsafe { entry(std::ptr::null_mut()) })
            })
            .context("spawning title main thread")
    }

    /// Unmaps the image.
    ///
    /// # Safety
    /// No title code may be running or run later, and no pointer into the
    /// image may be used afterwards.
    pub unsafe fn unload(self) {
        crate::threads::unmapped(self.base());
        // SAFETY: guaranteed by the caller.
        unsafe { FreeLibrary(self.module) };
    }
}

/// Why an address in an image could not be used for a hook.
#[derive(Debug, thiserror::Error)]
pub enum SlotError {
    #[error("{rva:#x} is outside the image")]
    OutsideImage { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not 8-byte aligned")]
    Misaligned { rva: u32 },
    #[error("the pointer slot at {rva:#x} is not in a data section")]
    NotData { rva: u32 },
    #[error("{rva:#x} is not in a code section")]
    NotCode { rva: u32 },
    #[error("the page of the slot at {rva:#x} could not be made writable: {error}")]
    Unwritable { rva: u32, error: std::io::Error },
}

unsafe fn write_slot(slot: *mut usize, rva: u32, value: usize) -> Result<(), SlotError> {
    let mut old = 0;
    if unsafe { VirtualProtect(slot as *const c_void, 8, PAGE_READWRITE, &mut old) } == 0 {
        return Err(SlotError::Unwritable {
            rva,
            error: std::io::Error::last_os_error(),
        });
    }
    unsafe { slot.write_volatile(value) };
    let mut ignored = 0;
    unsafe { VirtualProtect(slot as *const c_void, 8, old, &mut ignored) };
    Ok(())
}

const PAGE_SIZE: usize = 0x1000;
const SLOT_BYTES: usize = std::mem::size_of::<u64>();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PageSpan {
    first: usize,
    second: Option<usize>,
}

fn slot_page_span(addr: usize) -> PageSpan {
    let first = addr & !(PAGE_SIZE - 1);
    let last = addr.saturating_add(SLOT_BYTES - 1) & !(PAGE_SIZE - 1);
    PageSpan {
        first,
        second: (last != first).then_some(last),
    }
}

fn visit_slot_page_groups(
    base: usize,
    slots: &[(u32, usize)],
    mut visit: impl FnMut(PageSpan, &[(u32, usize)]) -> Result<()>,
) -> Result<()> {
    if slots.is_empty() {
        return Ok(());
    }
    if slots.len() == 1 {
        let span = slot_page_span(base.wrapping_add(slots[0].0 as usize));
        return visit(span, slots);
    }
    let mut ordered = slots.to_vec();
    ordered.sort_by_key(|&(rva, _)| {
        let span = slot_page_span(base.wrapping_add(rva as usize));
        (span.first, span.second)
    });
    for group in ordered.chunk_by(|&(a, _), &(b, _)| {
        slot_page_span(base.wrapping_add(a as usize))
            == slot_page_span(base.wrapping_add(b as usize))
    }) {
        let span = slot_page_span(base.wrapping_add(group[0].0 as usize));
        visit(span, group)?;
    }
    Ok(())
}

struct ProtectGuard {
    addr: *const c_void,
    old: u32,
}

impl ProtectGuard {
    /// # Safety
    /// `page` is the base address of a committed 4 KiB page inside the image.
    unsafe fn writable(page: usize, rva: u32) -> Result<Self> {
        let addr = page as *const c_void;
        let mut old = 0;
        // SAFETY: caller guarantees `page` is a valid committed page inside the image.
        if unsafe { VirtualProtect(addr, PAGE_SIZE, PAGE_READWRITE, &mut old) } == 0 {
            bail!(
                "VirtualProtect(IAT page {page:#x}, slot {rva:#x}) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(Self { addr, old })
    }
}

impl Drop for ProtectGuard {
    fn drop(&mut self) {
        let mut ignored = 0;
        // SAFETY: restores the original protection captured in `ProtectGuard::writable`.
        let _ = unsafe { VirtualProtect(self.addr, PAGE_SIZE, self.old, &mut ignored) };
    }
}

/// # Safety
/// `[addr, addr + 8)` must be committed, writable memory inside the image.
unsafe fn write_slot_value(addr: usize, value: u64) {
    if addr.is_multiple_of(SLOT_BYTES) {
        let slot = addr as *mut u64;
        // SAFETY: caller guarantees valid writable memory and alignment was checked.
        unsafe { slot.write_volatile(value) };
    } else {
        let dst = addr as *mut u8;
        for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
            // SAFETY: caller guarantees `[addr, addr + 8)` is writable; `u8` alignment is 1.
            unsafe { dst.add(i).write_volatile(byte) };
        }
    }
}

fn write_slots_at(base: usize, slots: &[(u32, usize)]) -> Result<()> {
    visit_slot_page_groups(base, slots, |span, group| {
        let rva = group[0].0;
        // SAFETY: callers supply RVAs validated to lie inside the mapped image.
        let _first = unsafe { ProtectGuard::writable(span.first, rva) }?;
        let _second = match span.second {
            // SAFETY: a boundary-straddling slot's second page also lies inside the image.
            Some(second) => Some(unsafe { ProtectGuard::writable(second, rva) }?),
            None => None,
        };
        for &(slot_rva, address) in group {
            let addr = base.wrapping_add(slot_rva as usize);
            // SAFETY: the page(s) covering `[addr, addr + 8)` are protected as PAGE_READWRITE.
            unsafe { write_slot_value(addr, address as u64) };
        }
        Ok(())
    })
}

#[cfg(test)]
mod image_cache_tests {
    use std::io::{self, ErrorKind, Read};

    use super::same_image;

    struct ShortReader<'a> {
        data: &'a [u8],
        pos: usize,
        step: usize,
        fail_at: Option<usize>,
    }

    impl<'a> ShortReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                pos: 0,
                step: 0,
                fail_at: None,
            }
        }

        fn failing_at(data: &'a [u8], fail_at: usize) -> Self {
            Self {
                data,
                pos: 0,
                step: 0,
                fail_at: Some(fail_at),
            }
        }
    }

    impl Read for ShortReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.fail_at.is_some_and(|at| self.pos >= at) {
                return Err(io::Error::new(ErrorKind::BrokenPipe, "simulated read error"));
            }
            let remaining = &self.data[self.pos..];
            if remaining.is_empty() || buf.is_empty() {
                return Ok(0);
            }
            let limit = (self.step % 7) + 1;
            self.step += 1;
            let count = remaining.len().min(buf.len()).min(limit);
            let count = match self.fail_at {
                Some(at) => count.min(at.saturating_sub(self.pos).max(1)),
                None => count,
            };
            buf[..count].copy_from_slice(&remaining[..count]);
            self.pos += count;
            Ok(count)
        }
    }

    #[test]
    fn cached_images_must_match_including_their_last_byte_and_length() {
        let expected = vec![0x5a; 131_073];
        assert!(same_image(&expected[..], &expected));
        assert!(same_image(&[][..], &[]));
        assert!(!same_image(&expected[..131_072], &expected));
        assert!(!same_image(&expected[..], &expected[..131_072]));
        let mut other = expected.clone();
        for index in [0, 65_536, expected.len() - 1] {
            other[index] ^= 1;
            assert!(!same_image(&other[..], &expected));
            other[index] ^= 1;
        }
    }

    #[test]
    fn short_reads_and_one_byte_suffixes_preserve_comparison_semantics() {
        let expected: Vec<u8> = (0u32..131_073)
            .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
            .collect();
        assert!(same_image(ShortReader::new(&expected), &expected));
        assert!(same_image(ShortReader::new(&[]), &[]));

        for (file_len, expected_len) in [
            (0, 1),
            (1, 0),
            (65_535, 65_536),
            (65_536, 65_535),
            (131_072, 131_073),
            (131_073, 131_072),
        ] {
            assert!(!same_image(
                ShortReader::new(&expected[..file_len]),
                &expected[..expected_len]
            ));
        }

        let mut other = expected.clone();
        for index in [0, 65_536, expected.len() - 1] {
            other[index] ^= 1;
            assert!(!same_image(ShortReader::new(&other), &expected));
            other[index] ^= 1;
        }
    }

    #[test]
    fn read_errors_mid_stream_and_at_eof_probe_report_mismatch() {
        let expected = vec![0x5a; 131_073];
        for fail_at in [0, 100, 65_536, 65_540, expected.len()] {
            assert!(!same_image(
                ShortReader::failing_at(&expected, fail_at),
                &expected
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::fs::OpenOptionsExt;
    use std::path::PathBuf;

    use super::{publish, staging_path, write_if_changed};

    fn tmp_dir(tag: &str) -> PathBuf {
        static NEXT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "larp-loader-write-if-changed-{tag}-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pattern(seed: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| seed.wrapping_add(i as u8)).collect()
    }

    fn tmp_siblings(dir: &std::path::Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".tmp"))
            .collect()
    }

    #[test]
    fn write_if_changed_preserves_bytes_and_skips_redundant_writes() {
        let dir = tmp_dir("preserves");
        let path = dir.join("image.dll");
        let bytes = pattern(7, 4096);
        write_if_changed(&path, &bytes).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);

        // Hold without FILE_SHARE_DELETE: if write_if_changed attempted a rename
        // over the unchanged file, it would be forced into publish; keeping it
        // read-locked verifies the bounded match check short-circuits cleanly.
        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1) // FILE_SHARE_READ
            .open(&path)
            .unwrap();
        write_if_changed(&path, &bytes).unwrap();
        drop(held);

        let updated = pattern(99, 8192);
        write_if_changed(&path, &updated).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), updated);

        let left = tmp_siblings(&dir);
        assert!(left.is_empty(), "temp files left behind: {left:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn staging_path_appends_pid_to_whole_file_name() {
        let dll = staging_path(std::path::Path::new("image.dll"), 42);
        let exe = staging_path(std::path::Path::new("image.exe"), 42);
        assert_eq!(dll, PathBuf::from("image.dll.42.tmp"));
        assert_ne!(dll, exe);
    }

    #[test]
    fn write_if_changed_does_not_touch_other_images_staging_file() {
        let dir = tmp_dir("neighbour");
        let neighbour = dir.join("image.tmp");
        std::fs::write(&neighbour, b"other writer, mid-write").unwrap();
        let path = dir.join("image.dll");
        let bytes = pattern(3, 4096);
        write_if_changed(&path, &bytes).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(
            std::fs::read(&neighbour).unwrap(),
            b"other writer, mid-write",
            "another writer's staging file was clobbered or renamed away"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn publish_failure_removes_staging_file() {
        let dir = tmp_dir("fail-cleanup");
        let path = dir.join("image.dll");
        std::fs::create_dir(&path).unwrap();
        publish(&path, &pattern(1, 4096)).unwrap_err();
        let left = tmp_siblings(&dir);
        assert!(left.is_empty(), "staging file left behind: {left:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn publish_accepts_in_use_destination_with_same_bytes() {
        let dir = tmp_dir("in-use-same");
        let path = dir.join("image.dll");
        let bytes = pattern(5, 4096);
        std::fs::write(&path, &bytes).unwrap();
        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1) // FILE_SHARE_READ
            .open(&path)
            .unwrap();
        publish(&path, &bytes).unwrap();
        let left = tmp_siblings(&dir);
        assert!(left.is_empty(), "staging file left behind: {left:?}");
        drop(held);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn publish_rejects_in_use_destination_with_different_bytes() {
        let dir = tmp_dir("in-use-diff");
        let path = dir.join("image.dll");
        let old = pattern(5, 4096);
        std::fs::write(&path, &old).unwrap();
        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&path)
            .unwrap();
        publish(&path, &pattern(9, 4096)).unwrap_err();
        let left = tmp_siblings(&dir);
        assert!(left.is_empty(), "staging file left behind: {left:?}");
        drop(held);
        assert_eq!(std::fs::read(&path).unwrap(), old);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod write_slots_tests {
    use std::ffi::c_void;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
        PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
    };

    use super::{PAGE_SIZE, PageSpan, slot_page_span, visit_slot_page_groups, write_slots_at};

    struct PageRegion {
        base: usize,
    }

    impl PageRegion {
        fn new(pages: usize) -> Self {
            // SAFETY: fresh private reservation of `pages` committed 4 KiB pages, freed on Drop.
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    pages * PAGE_SIZE,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            assert!(!ptr.is_null());
            Self { base: ptr as usize }
        }

        fn set_page_protect(&self, page_index: usize, prot: u32) {
            let mut old = 0;
            let addr = (self.base + page_index * PAGE_SIZE) as *const c_void;
            // SAFETY: valid committed page inside our allocation.
            let ok = unsafe { VirtualProtect(addr, PAGE_SIZE, prot, &mut old) };
            assert_ne!(ok, 0);
        }

        fn page_protect(&self, page_index: usize) -> u32 {
            // SAFETY: plain POD struct filled by VirtualQuery.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let addr = (self.base + page_index * PAGE_SIZE) as *const c_void;
            // SAFETY: valid committed page inside our allocation.
            let queried = unsafe {
                VirtualQuery(
                    addr,
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            assert_ne!(queried, 0);
            info.Protect
        }

        fn read_u64_unaligned(&self, rva: u32) -> u64 {
            let ptr = (self.base + rva as usize) as *const [u8; 8];
            // SAFETY: offset is within the allocated pages.
            let bytes = unsafe { std::ptr::read(ptr) };
            u64::from_le_bytes(bytes)
        }
    }

    impl Drop for PageRegion {
        fn drop(&mut self) {
            // SAFETY: `self.base` was returned by `VirtualAlloc(..., MEM_RESERVE)`.
            unsafe { VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn empty_slots_do_not_visit_any_page() {
        let mut visits = 0usize;
        visit_slot_page_groups(0x1000_0000, &[], |_, _| {
            visits += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(visits, 0);
    }

    #[test]
    fn slots_on_same_page_are_grouped_into_one_visit_preserving_duplicate_order() {
        let base = 0x1_4000_0000usize;
        let slots = [
            (0x2010, 0xA1),
            (0x0008, 0xB1),
            (0x2000, 0xA2),
            (0x0FF8, 0xB2), // last aligned 8-byte slot in page 0
            (0x1020, 0xC1),
            (0x0008, 0xB3), // duplicate RVA must keep order after 0xB1
        ];
        let mut groups: Vec<(PageSpan, Vec<(u32, usize)>)> = Vec::new();
        visit_slot_page_groups(base, &slots, |span, group| {
            groups.push((span, group.to_vec()));
            Ok(())
        })
        .unwrap();

        assert_eq!(groups.len(), 3);
        assert_eq!(
            groups[0],
            (
                PageSpan {
                    first: base,
                    second: None,
                },
                vec![(0x0008, 0xB1), (0x0FF8, 0xB2), (0x0008, 0xB3)],
            )
        );
        assert_eq!(
            groups[1],
            (
                PageSpan {
                    first: base + 0x1000,
                    second: None,
                },
                vec![(0x1020, 0xC1)],
            )
        );
        assert_eq!(
            groups[2],
            (
                PageSpan {
                    first: base + 0x2000,
                    second: None,
                },
                vec![(0x2010, 0xA1), (0x2000, 0xA2)],
            )
        );
    }

    #[test]
    fn boundary_straddling_slot_produces_two_page_span() {
        assert_eq!(
            slot_page_span(0x1000_0FF8),
            PageSpan {
                first: 0x1000_0000,
                second: None,
            }
        );
        for off in [0x0FF9usize, 0x0FFC, 0x0FFF] {
            assert_eq!(
                slot_page_span(0x1000_0000 + off),
                PageSpan {
                    first: 0x1000_0000,
                    second: Some(0x1000_1000),
                },
                "offset {off:#x}"
            );
        }
        assert_eq!(
            slot_page_span(0x1000_1000),
            PageSpan {
                first: 0x1000_1000,
                second: None,
            }
        );
        // Unaligned base also groups by actual virtual address (`addr & !0xFFF`).
        assert_eq!(
            slot_page_span(0x1000_0800 + 0x07FC),
            PageSpan {
                first: 0x1000_0000,
                second: Some(0x1000_1000),
            }
        );
    }

    #[test]
    fn write_slots_writes_values_and_restores_distinct_page_protections() {
        let region = PageRegion::new(3);
        region.set_page_protect(0, PAGE_READONLY);
        region.set_page_protect(1, PAGE_EXECUTE_READ);
        region.set_page_protect(2, PAGE_READWRITE);

        let slots = [
            (0x2010, 0x1111_2222_3333_4444),
            (0x0010, 0xAAAA_BBBB_CCCC_DDDD),
            (0x0FF0, 0x0102_0304_0506_0708),
            (0x0FFC, 0xDEAD_BEEF_CAFE_BABE), // straddles page 0 (RO) -> page 1 (RX)
            (0x1040, 0x5555_6666_7777_8888),
            (0x2040, 0x9999_0000_AAAA_BBBB),
        ];
        write_slots_at(region.base, &slots).unwrap();

        for &(rva, expected) in &slots {
            assert_eq!(
                region.read_u64_unaligned(rva),
                expected as u64,
                "slot {rva:#x}"
            );
        }
        assert_eq!(region.page_protect(0), PAGE_READONLY);
        assert_eq!(region.page_protect(1), PAGE_EXECUTE_READ);
        assert_eq!(region.page_protect(2), PAGE_READWRITE);
    }
}
