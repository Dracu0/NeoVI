//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_quad`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). A run's first save scans the
//! files and works out every record's key on the saving thread unless the
//! listed thread seeded the index at startup ([`read_listed_with`], [`seed`]).
//! A file's reading ends at the first record that does not read (one a kill
//! cut short), and the next append writes over it. The files are read through
//! a read-only mapping of their length at open (`LARP_CATALOG_MMAP=0` copies
//! them instead), so a start keeps only the keys and hashes, not the
//! catalogs' bytes, in private memory.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
#[cfg(test)]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex, TryLockError};
#[cfg(test)]
use std::sync::Weak;

use smallvec::SmallVec;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::PCSTR;

use super::Shader;
use super::catalog::Catalog;
use super::host::GraphicsState;
use super::make::Described;

const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
const SHADERS_FILE: &str = "created-shaders.bin";

/// The list of the title's creations in `dir`.
pub(crate) fn listed_file(dir: &Path) -> PathBuf {
    dir.join(FILE)
}
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";
/// The keys of the pipelines actually drawn in earlier runs, a line each, so
/// the next launch preloads them into RAM during startup (`make::listed`).
const DRAWN_FILE: &str = "drawn-pipelines.txt";

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: Vec<u8>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: Vec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let mut data = Vec::new();
        if kind == INPUT_LAYOUT {
            // SAFETY: an input layout's description lies at +8; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                if layout.pInputElementDescs.is_null() {
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize);
                data.extend_from_slice(&layout.NumElements.to_le_bytes());
                for e in elements {
                    let name = CStr::from_ptr(e.SemanticName.0.cast()).to_bytes();
                    data.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    data.extend_from_slice(name);
                    for field in [
                        e.SemanticIndex,
                        e.Format.0 as u32,
                        e.InputSlot,
                        e.AlignedByteOffset,
                        e.InputSlotClass.0 as u32,
                        e.InstanceDataStepRate,
                    ] {
                        data.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            data.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        state.extend_from_slice(&kind.to_le_bytes());
        state.extend_from_slice(&(data.len() as u32).to_le_bytes());
        state.extend_from_slice(&data);
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.count];
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(self.state.as_deref().unwrap_or_default());
        body
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash); and the pipelines a draw asked a quad mask variant of.
#[derive(Default)]
struct Noted {
    keys: HashSet<String>,
    fresh: Vec<(String, Vec<u8>)>,
    shaders: HashSet<String>,
    // The shared shader already owns its immutable container until the end of the run.
    fresh_shaders: Vec<Arc<Shader>>,
    quads: HashSet<String>,
    fresh_quads: Vec<String>,
    drawn: HashSet<String>,
    fresh_drawn: Vec<String>,
}

impl Noted {
    fn note(&mut self, key: &str, record: &Record, shaders: &[Arc<Shader>]) {
        if self.keys.insert(key.to_owned()) {
            self.fresh.push((key.to_owned(), record.body()));
            for s in shaders {
                if self.shaders.insert(s.hash.clone()) {
                    self.fresh_shaders.push(Arc::clone(s));
                }
            }
        }
    }
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    noted.get_or_insert_with(Noted::default).note(key, record, shaders);
}

/// A draw asked for the quad mask variant of the pipeline with `key`.
pub(crate) fn note_quad(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.quads.insert(key.to_owned()) {
        noted.fresh_quads.push(key.to_owned());
    }
}

/// A draw actually bound the graphics pipeline with `key`, so future runs
/// preload its host PSO into RAM during startup.
pub(crate) fn note_drawn(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.drawn.insert(key.to_owned()) {
        noted.fresh_drawn.push(key.to_owned());
    }
}

/// Whether anything waits for a save.
pub(crate) fn waiting() -> bool {
    NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|n| {
            !n.fresh.is_empty()
                || !n.fresh_shaders.is_empty()
                || !n.fresh_quads.is_empty()
                || !n.fresh_drawn.is_empty()
        })
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, the pipelines with a quad mask variant, and the
/// graphics pipelines draws asked for.
#[cfg_attr(test, derive(PartialEq, Debug))]
struct Disk {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
    drawn: HashSet<String>,
    /// Seeded ([`Disk::seeded`]) and not yet checked against the files by
    /// a save ([`Disk::still_seeded`]): the content fingerprints as the seed read them.
    seed: Option<SeedFingerprints>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

const IO_BUFFER: usize = 1024 * 1024;
const CATALOG_BUFFER_CAPACITY: usize = 64 * 1024;

/// A catalog file as it was read, to tell later whether it still holds the
/// exact same bytes without re-parsing its records: missing, or its length
/// and BLAKE3 content hash ([`catalog_fingerprint`]). Using a content digest
/// instead of filesystem metadata avoids timestamp-resolution and delayed-
/// write-time holes (such as FAT's 2 s granularity or same-length in-place
/// overwrites with an unchanged mtime).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FileFingerprint {
    Missing,
    Present { len: u64, hash: blake3::Hash },
}

impl FileFingerprint {
    /// Whether the file at `path` still matches `self` and ends at `whole`
    /// (no torn trailing bytes). Checks length before streaming the digest so
    /// grown, truncated, missing, or torn files reject without hashing.
    fn matches_at(self, path: &Path, whole: u64) -> bool {
        match self {
            Self::Missing => {
                whole == 0 && matches!(File::open(path), Err(error) if error.kind() == io::ErrorKind::NotFound)
            }
            Self::Present { len, hash } => {
                if len != whole {
                    return false;
                }
                let Ok(file) = File::open(path) else { return false };
                if file.metadata().ok().map(|meta| meta.len()) != Some(len) {
                    return false;
                }
                let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
                let mut hasher = blake3::Hasher::new();
                let mut read_len = 0u64;
                loop {
                    let chunk = match reader.fill_buf() {
                        Ok([]) => break,
                        Ok(chunk) => chunk,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => return false,
                    };
                    let n = chunk.len();
                    read_len = read_len.saturating_add(n as u64);
                    if read_len > len {
                        return false;
                    }
                    hasher.update(chunk);
                    reader.consume(n);
                }
                read_len == len && hasher.finalize() == hash
            }
        }
    }
}

/// Content fingerprints of the list and shader store as the listed thread
/// read them ([`read_listed_with`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SeedFingerprints {
    list: FileFingerprint,
    shaders: FileFingerprint,
}

#[cfg(test)]
impl Default for SeedFingerprints {
    fn default() -> Self {
        Self { list: FileFingerprint::Missing, shaders: FileFingerprint::Missing }
    }
}

/// The fingerprint of a catalog's file as it was opened: its full length and
/// a content hash. A torn file's catalog holds only the valid prefix, so its
/// fingerprint's length is the file's and never matches the valid boundary;
/// the first save then reads the file itself and repairs it.
fn catalog_fingerprint(catalog: &Catalog) -> FileFingerprint {
    if catalog.is_missing() {
        FileFingerprint::Missing
    } else {
        FileFingerprint::Present { len: catalog.full_len(), hash: blake3::hash(catalog.bytes()) }
    }
}

impl Disk {
    fn read(dir: &Path) -> io::Result<Self> {
        let catalog = Catalog::open(&dir.join(FILE), list_whole)?;
        let mut keys = HashSet::new();
        let mut states = GraphicsStates::default();
        let whole = visit_listed(catalog.bytes(), |record| {
            keys.insert(record.key_cached(&mut states));
        });
        drop(states);
        drop(catalog);
        let (shaders, shaders_whole) = shader_index(&dir.join(SHADERS_FILE))?;
        Ok(Self {
            keys,
            whole,
            shaders,
            shaders_whole,
            quads: read_keys(&dir.join(QUADS_FILE)),
            drawn: read_keys(&dir.join(DRAWN_FILE)),
            seed: None,
        })
    }

    /// Whether the list and the shader store still hold the exact bytes a seed
    /// read ([`Disk::seeded`]) and end at their last whole record (no torn
    /// record follows). Replaced or rewritten since (even with equal length
    /// and unchanged timestamp), appended to by another larp instance sharing
    /// the cache folder, or unreadable: changed. True for an index not seeded,
    /// or checked already.
    fn still_seeded(&self, dir: &Path) -> bool {
        let Some(seed) = self.seed else { return true };
        seed.list.matches_at(&dir.join(FILE), self.whole)
            && seed.shaders.matches_at(&dir.join(SHADERS_FILE), self.shaders_whole)
    }

    /// The files as [`Disk::read`] would know them, from what the listed
    /// thread read of them already (`make::listed`): the list's keys and
    /// boundary, the stored containers' hashes and boundary. The quad mask
    /// and drawn key files are read here; an error other than a missing file
    /// is returned, so that the first save reads everything itself.
    ///
    /// The boundaries are those of the files when the listed thread read
    /// them at the start, not when the first save runs. A save writes at its
    /// boundary (`open_at`, `set_len`) and leaves out what the index holds,
    /// so the first save checks the files against what the listed thread
    /// read ([`Disk::still_seeded`]) and reads them again if either changed:
    /// records another larp instance sharing the cache folder appended since
    /// the start are kept, and a file replaced since is indexed anew, as
    /// without a seed. Two instances writing one cache folder at once can
    /// still lose each other's appends after that, as they could before
    /// seeding.
    fn seeded(dir: &Path, read: ListedRead) -> io::Result<Self> {
        let ListedRead { keys, whole, shaders, shaders_whole, fingerprints, .. } = read;
        Ok(Self {
            keys,
            whole,
            shaders,
            shaders_whole,
            quads: try_read_keys(&dir.join(QUADS_FILE))?,
            drawn: try_read_keys(&dir.join(DRAWN_FILE))?,
            seed: Some(fingerprints),
        })
    }
}

/// Hands the first save what the listed thread read of the files
/// (`make::listed`), so that the blobs' writer does not read and key them
/// again. Only into an empty index: one a save read already is newer, and
/// one being read (the lock taken) is left to that reading. Without a cache
/// folder, or if a key file does not read, nothing is seeded and the first
/// save reads the files as before. Seeding takes the files' boundaries at
/// the start rather than at the first save ([`Disk::seeded`] on what that
/// means, and how the first save checks them).
pub(crate) fn seed(read: ListedRead) -> bool {
    let Some(dir) = super::blobs::dir() else { return false };
    seed_into(&DISK, dir, read)
}

fn seed_into(disk: &Mutex<Option<Disk>>, dir: &Path, read: ListedRead) -> bool {
    let mut guard = match disk.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    if guard.is_some() {
        return false;
    }
    match Disk::seeded(dir, read) {
        Ok(seeded) => {
            *guard = Some(seeded);
            true
        }
        Err(_) => false,
    }
}

#[cfg(test)]
fn load_disk(dir: &Path) -> io::Result<Disk> {
    Disk::read(dir)
}

/// The save index leaves the record buffer in place for the next read.
#[cfg(test)]
fn index_records(
    input: impl Read,
    tag: &[u8; 8],
    key: fn(&[u8]) -> Option<String>,
) -> io::Result<(HashSet<String>, u64)> {
    let mut keys = HashSet::new();
    let whole = read_records(input, tag, |body| {
        let Some(key) = key(body) else { return false };
        keys.insert(key);
        true
    })?;
    Ok((keys, whole))
}

/// Only a short read ending in Ok(0) is a torn tail. Propagate actual
/// errors (even UnexpectedEof) so a failed save scan cannot truncate the file.
#[cfg(test)]
fn read_field(input: &mut impl Read, mut field: &mut [u8]) -> io::Result<bool> {
    while !field.is_empty() {
        match input.read(field) {
            Ok(0) => return Ok(false),
            Ok(n) => field = &mut field[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// Stop before the first incomplete or rejected record. Both indexes need
/// only one copy of consecutive empty records, but every length counts.
#[cfg(test)]
fn read_records(
    mut input: impl Read,
    tag: &[u8; 8],
    mut accept: impl FnMut(&mut Vec<u8>) -> bool,
) -> io::Result<u64> {
    let mut header = [0; 8];
    if !read_field(&mut input, &mut header)? || &header != tag {
        return Ok(0);
    }
    let mut whole = tag.len() as u64;
    let mut body = Vec::new();
    let mut previous_empty = false;
    let mut len = [0; 4];
    while read_field(&mut input, &mut len)? {
        let len = u32::from_le_bytes(len) as usize;
        if len == 0 && previous_empty {
            whole += 4;
            continue;
        }
        previous_empty = len == 0;
        body.clear();
        // A torn length can claim up to 4 GiB. Grow large records only as
        // bytes arrive, reserving a complete buffer only for small records.
        if body.capacity() == 0 && len <= IO_BUFFER {
            body.try_reserve_exact(len).map_err(io::Error::other)?;
        }
        if input.by_ref().take(len as u64).read_to_end(&mut body)? != len || !accept(&mut body) {
            break;
        }
        whole += 4 + len as u64;
    }
    Ok(whole)
}

fn open_at(path: &Path, whole: u64) -> io::Result<File> {
    let mut file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    // Truncate a torn tail, but not a file that already ends at `whole`: a
    // clean catalog may be mapped while its append runs, and Windows
    // refuses to truncate a mapped file. A clean file is only extended
    // (which a mapping allows).
    if file.metadata()?.len() != whole {
        file.set_len(whole)?;
    }
    file.seek(SeekFrom::Start(whole))?;
    Ok(file)
}

/// Writes `bodies`, each behind its length, at `whole` of the file at
/// `path` (behind `tag` in a new file); the file's length then.
fn append<'a>(path: &Path, whole: u64, tag: &[u8; 8], bodies: impl Iterator<Item = &'a [u8]>) -> std::io::Result<u64> {
    let file = open_at(path, whole)?;
    let mut out = BufWriter::with_capacity(IO_BUFFER, file);
    if whole == 0 {
        out.write_all(tag)?;
    }
    for body in bodies {
        let len = u32::try_from(body.len()).map_err(|_| std::io::ErrorKind::InvalidInput)?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(body)?;
    }
    out.flush()?;
    out.get_ref().sync_data()?;
    out.stream_position()
}

fn append_shaders(path: &Path, whole: u64, shaders: &[Arc<Shader>]) -> io::Result<u64> {
    append(path, whole, SHADERS_TAG, shaders.iter().map(|s| s.container.as_slice()))
}

/// Keep the text lists streaming too. Repeated lines after a failed
/// append are harmless because the reader collects them into a set.
fn append_keys(path: &Path, keys: &[String]) -> io::Result<()> {
    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let mut out = BufWriter::new(file);
    for key in keys {
        writeln!(out, "{key}")?;
    }
    out.flush()
}

/// Reads a newline-delimited key file, returning an error other than a missing file.
fn try_read_keys(path: &Path) -> io::Result<HashSet<String>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(error) => return Err(error),
    };
    let mut keys = HashSet::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            keys.insert(trimmed.to_owned());
        }
    }
    Ok(keys)
}

fn read_keys(path: &Path) -> HashSet<String> {
    let Ok(file) = File::open(path) else { return HashSet::new() };
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .map(|line| line.trim().to_owned())
        .filter(|line| !line.is_empty())
        .collect()
}

/// Appends what was put aside and the files lack: the containers first,
/// so that the list names no shader the store has not. How many creations
/// it wrote and how many the list holds then; `None` with no cache folder
/// or nothing put aside. What a failed write leaves unwritten is put aside
/// again.
pub(crate) fn save() -> Option<std::io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    // Held over the writes: one save at a time.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    save_to(dir, &mut disk, &NOTED, append_shaders)
}

fn save_to(
    dir: &Path,
    disk: &mut Option<Disk>,
    noted_lock: &Mutex<Option<Noted>>,
    write_shaders: fn(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
) -> Option<io::Result<(usize, usize)>> {
    let (fresh, fresh_shaders, fresh_quads, fresh_drawn) = {
        let mut noted = noted_lock.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        if noted.fresh.is_empty()
            && noted.fresh_shaders.is_empty()
            && noted.fresh_quads.is_empty()
            && noted.fresh_drawn.is_empty()
        {
            return None;
        }
        (
            std::mem::take(&mut noted.fresh),
            std::mem::take(&mut noted.fresh_shaders),
            std::mem::take(&mut noted.fresh_quads),
            std::mem::take(&mut noted.fresh_drawn),
        )
    };
    let put_back = |new_shaders: Vec<Arc<Shader>>,
                    new: Vec<(String, Vec<u8>)>,
                    new_quads: Vec<String>,
                    new_drawn: Vec<String>| {
        if let Some(noted) = noted_lock.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            noted.fresh_shaders.extend(new_shaders);
            noted.fresh.extend(new);
            noted.fresh_quads.extend(new_quads);
            noted.fresh_drawn.extend(new_drawn);
        }
    };
    // A seed's boundaries and hashes are the files' at the start: read the
    // files instead if they changed since, rather than cut what another
    // instance appended off at them, or leave out what a replaced file no
    // longer holds ([`Disk::seeded`]).
    if disk.as_ref().is_some_and(|seeded| !seeded.still_seeded(dir)) {
        *disk = None;
    }
    if let Some(seeded) = disk.as_mut() {
        seeded.seed = None;
    }
    let disk = match disk.as_mut() {
        Some(disk) => disk,
        None => match Disk::read(dir) {
            Ok(index) => disk.insert(index),
            Err(e) => {
                put_back(fresh_shaders, fresh, fresh_quads, fresh_drawn);
                return Some(Err(e));
            }
        },
    };
    let new_shaders: Vec<_> = fresh_shaders.into_iter().filter(|s| !disk.shaders.contains(&s.hash)).collect();
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    let new_drawn: Vec<_> = fresh_drawn.into_iter().filter(|key| !disk.drawn.contains(key)).collect();
    if !new_shaders.is_empty() {
        match write_shaders(&dir.join(SHADERS_FILE), disk.shaders_whole, &new_shaders) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(new_shaders.into_iter().map(|s| s.hash.clone()));
            }
            Err(e) => {
                put_back(new_shaders, new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append(&dir.join(FILE), disk.whole, TAG, new.iter().map(|(_, body)| body.as_slice())) {
            Ok(whole) => disk.whole = whole,
            Err(e) => {
                put_back(Vec::new(), new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        match append_keys(&dir.join(QUADS_FILE), &new_quads) {
            Ok(()) => disk.quads.extend(new_quads),
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if !new_drawn.is_empty() {
        match append_keys(&dir.join(DRAWN_FILE), &new_drawn) {
            Ok(()) => disk.drawn.extend(new_drawn),
            Err(e) => {
                put_back(Vec::new(), Vec::new(), Vec::new(), new_drawn);
                return Some(Err(e));
            }
        }
    }
    Some(Ok((count, disk.keys.len())))
}

/// The shader file's valid length: its tag and every whole container.
/// Allocation-free, so that [`Catalog`] can cut the file before the first
/// record a kill left short without reading any container twice.
fn shader_whole(bytes: &[u8]) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    while let Some(len) = at.u32() {
        if at.bytes(len as usize).is_none() {
            break;
        }
        whole += 4 + len as usize;
    }
    whole as u64
}

/// Hash the saved containers in place in the mapped catalog, using parallel
/// batches for large catalogs (#4038). Only complete records advance the
/// append boundary, even when a length was torn.
fn shader_index(path: &Path) -> io::Result<(HashSet<String>, u64)> {
    let catalog = Catalog::open(path, shader_whole)?;
    let mut shaders = HashSet::new();
    let whole = visit_shaders_parallel(catalog.bytes(), |full, _| {
        shaders.insert(full.to_hex()[..16].to_owned());
    });
    Ok((shaders, whole))
}

#[cfg(test)]
fn visit_shaders<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, &'a [u8])) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    while let Some(len) = at.u32() {
        let Some(container) = at.bytes(len as usize) else { break };
        visit(blake3::hash(container), container);
        whole += 4 + len as usize;
    }
    whole as u64
}

// Bound both the payload and the number of records awaiting hashing.
// Duplicate containers can be released between batches, even in a long file.
const BATCH_BYTES: usize = 16 * IO_BUFFER;
const BATCH_RECORDS: usize = 4096;

/// Hash large batches of borrowed container slices in parallel, then emit in
/// file order. A repeated short key always selects the last complete record,
/// even across batches (#4038).
fn hash_shader_batch<'a>(
    batch: &[&'a [u8]],
    bytes: usize,
    max_threads: usize,
    mut visit: impl FnMut(blake3::Hash, &'a [u8]),
) {
    if batch.is_empty() {
        return;
    }
    let threads = max_threads.min(batch.len() / 64);
    if threads <= 1 || bytes < 256 * 1024 {
        for &container in batch {
            visit(blake3::hash(container), container);
        }
        return;
    }

    let chunk_size = (batch.len() / (threads * 4)).clamp(16, 256);
    let mut hashes: Vec<Vec<blake3::Hash>> = vec![Vec::new(); batch.len().div_ceil(chunk_size)];
    let work = Mutex::new(batch.chunks(chunk_size).zip(&mut hashes));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some((chunk, output)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() else {
                    break;
                };
                output.reserve(chunk.len());
                output.extend(chunk.iter().map(|container| blake3::hash(container)));
            });
        }
    });
    for (&container, hash) in batch.iter().zip(hashes.into_iter().flatten()) {
        visit(hash, container);
    }
}

/// Visits every complete container in `bytes` in file order, hashing large
/// batches in parallel directly over the mapped bytes (#4038 + #1945).
/// Consecutive empty records collapse to one visit since callers deduplicate
/// by hash.
fn visit_shaders_parallel<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, &'a [u8])) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    let mut batch: Vec<&'a [u8]> = Vec::new();
    let mut batch_bytes = 0usize;
    let mut previous_empty = false;
    while let Some(len) = at.u32() {
        let Some(container) = at.bytes(len as usize) else { break };
        whole += 4 + len as usize;
        if container.is_empty() && previous_empty {
            continue;
        }
        previous_empty = container.is_empty();
        batch_bytes += container.len();
        batch.push(container);
        if batch.len() == BATCH_RECORDS || batch_bytes >= BATCH_BYTES {
            hash_shader_batch(&batch, batch_bytes, threads, &mut visit);
            batch.clear();
            batch_bytes = 0;
        }
    }
    hash_shader_batch(&batch, batch_bytes, threads, &mut visit);
    whole as u64
}

/// First 8 bytes of a BLAKE3 digest as big-endian `u64`, matching the 16
/// lowercase hex digits `Record::shader` writes.
fn short_hash(full: blake3::Hash) -> u64 {
    let bytes: [u8; 8] = full.as_bytes()[..8].try_into().expect("32-byte digest");
    u64::from_be_bytes(bytes)
}

/// Formats `v` as 16 lowercase ASCII hex digits without heap allocation.
fn hex_u64(v: u64) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 16];
    for (i, byte) in v.to_be_bytes().into_iter().enumerate() {
        out[2 * i] = HEX[(byte >> 4) as usize];
        out[2 * i + 1] = HEX[(byte & 0x0f) as usize];
    }
    out
}

/// Zero-copy shader catalog index borrowing container slices from [`Catalog`],
/// hashed in parallel and resolved lazily into the shared shader table.
pub(crate) struct ListedShaders<'a>(HashMap<u64, (blake3::Hash, &'a [u8], Option<Arc<Shader>>)>);

impl<'a> ListedShaders<'a> {
    /// The index, and the file's length up to its last whole record: the
    /// same keys and boundary as [`shader_index`] reads.
    pub(crate) fn new(bytes: &'a [u8]) -> (Self, u64) {
        let mut entries = HashMap::new();
        let whole = visit_shaders_parallel(bytes, |full, container| {
            entries.insert(short_hash(full), (full, container, None));
        });
        (Self(entries), whole)
    }

    /// The hashes of the stored containers, as [`shader_index`] has them.
    pub(crate) fn hashes(&self) -> HashSet<String> {
        self.0.values().map(|(full, _, _)| full.to_hex()[..16].to_owned()).collect()
    }

    pub(crate) fn resolve(&mut self, stage: &'static str, short: u64) -> Option<Arc<Shader>> {
        let (full, container, cached) = self.0.get_mut(&short)?;
        if let Some(shader) = cached {
            return Some(Arc::clone(shader));
        }
        let shader = super::shared_shader(stage, *full, Cow::Borrowed(container));
        *cached = Some(Arc::clone(&shader));
        Some(shader)
    }

    #[cfg(test)]
    pub(crate) fn resolve_hex(&mut self, stage: &'static str, hex: &str) -> Option<Arc<Shader>> {
        let short = u64::from_str_radix(hex, 16).ok()?;
        self.resolve(stage, short)
    }
}

/// The file's bytes; none for a missing file, any other error returned.
#[cfg(test)]
fn read_or_empty(path: &Path) -> io::Result<Vec<u8>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

/// The stored containers: empty without a file; an error other than a
/// missing file is returned.
#[cfg(test)]
fn container_bytes_in(dir: &Path) -> io::Result<Vec<u8>> {
    read_or_empty(&dir.join(SHADERS_FILE))
}

/// The list of saved creations: empty without a file; an error other than a
/// missing file is returned.
#[cfg(test)]
fn list_bytes_in(dir: &Path) -> io::Result<Vec<u8>> {
    read_or_empty(&dir.join(FILE))
}

#[cfg(test)]
fn parse_shaders(input: impl Read) -> io::Result<(HashMap<String, StoredShader>, u64)> {
    let mut stored = HashMap::new();
    let mut batch = Vec::new();
    let mut bytes = 0;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let whole = read_records(input, SHADERS_TAG, |body| {
        // Do not pin spare capacity from incremental growth in a shared shader.
        body.shrink_to_fit();
        bytes += body.len();
        batch.push(std::mem::take(body));
        if batch.len() == BATCH_RECORDS || bytes >= BATCH_BYTES {
            index_shader_batch(&mut stored, &mut batch, bytes, threads);
            bytes = 0;
        }
        true
    })?;
    index_shader_batch(&mut stored, &mut batch, bytes, threads);
    Ok((stored, whole))
}

/// Hash large batches in parallel, then insert in file order. A repeated
/// short key must always select the last complete record, even across batches.
#[cfg(test)]
fn index_shader_batch(
    stored: &mut HashMap<String, StoredShader>,
    batch: &mut Vec<Vec<u8>>,
    bytes: usize,
    max_threads: usize,
) {
    let mut insert = |hash: blake3::Hash, container| {
        stored.insert(hash.to_hex()[..16].to_owned(), StoredShader::Bytes(hash, container));
    };
    let threads = max_threads.min(batch.len() / 64);
    if threads <= 1 || bytes < 256 * 1024 {
        for container in batch.drain(..) {
            insert(blake3::hash(&container), container);
        }
        return;
    }

    let chunk_size = (batch.len() / (threads * 4)).clamp(16, 256);
    let mut hashes: Vec<Vec<blake3::Hash>> = vec![Vec::new(); batch.len().div_ceil(chunk_size)];
    let work = Mutex::new(batch.chunks(chunk_size).zip(&mut hashes));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some((chunk, output)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() else {
                    break;
                };
                output.extend(chunk.iter().map(|container| blake3::hash(container)));
            });
        }
    });
    for (container, hash) in batch.drain(..).zip(hashes.into_iter().flatten()) {
        insert(hash, container);
    }
}

/// A listed shader may be used by thousands of pipelines. The listing thread
/// hands over its bytes once and caches the shared shader for this replay.
/// The short key identifies a record in this file. The shared table still
/// compares full content hashes with shaders supplied by the title.
#[cfg(test)]
pub(crate) enum StoredShader {
    Bytes(blake3::Hash, Vec<u8>),
    Shared(Arc<Shader>),
}

#[cfg(test)]
impl StoredShader {
    pub(crate) fn resolve(&mut self, stage: &'static str) -> Arc<Shader> {
        match self {
            Self::Shared(shader) => Arc::clone(shader),
            Self::Bytes(hash, bytes) => {
                let shader = super::shared_shader(stage, *hash, Cow::Owned(std::mem::take(bytes)));
                *self = Self::Shared(Arc::clone(&shader));
                shader
            }
        }
    }
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    fn push(file: &mut Vec<u8>, bytes: &[u8]) {
        file.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        file.extend_from_slice(bytes);
    }

    fn container<'a>(stored: &'a HashMap<String, StoredShader>, bytes: &[u8]) -> &'a [u8] {
        let hash = blake3::hash(bytes);
        let StoredShader::Bytes(full, body) = &stored[&hash.to_hex()[..16]] else {
            panic!("replay should resolve shaders lazily");
        };
        assert_eq!(*full, hash);
        assert_eq!(body, bytes);
        body
    }

    #[test]
    fn replay_stops_at_every_torn_header_length_and_body() {
        let mut file = SHADERS_TAG.to_vec();
        let mut ends = vec![file.len()];
        let records = [b"first".as_slice(), b"", b"second", b"first"];
        for bytes in records {
            push(&mut file, bytes);
            ends.push(file.len());
        }
        for end in 0..=file.len() {
            let (stored, whole) = parse_shaders(&file[..end]).unwrap();
            let complete = ends.partition_point(|&size| size <= end);
            assert_eq!(whole, ends[..complete].last().copied().unwrap_or(0) as u64);
            let bodies = &records[..complete.saturating_sub(1)];
            assert_eq!(stored.len(), bodies.len().min(3));
            for bytes in bodies {
                container(&stored, bytes);
            }
        }
        file[0] ^= 1;
        let (stored, whole) = parse_shaders(file.as_slice()).unwrap();
        assert!(stored.is_empty());
        assert_eq!(whole, 0);
    }

    #[test]
    fn empty_runs_count_every_length_and_keep_their_place_in_file_order() {
        let mut file = SHADERS_TAG.to_vec();
        file.resize(file.len() + 4 * 65536, 0);
        push(&mut file, b"middle");
        push(&mut file, b"");
        push(&mut file, b"");
        let end = file.len();
        file.extend_from_slice(&[0; 3]);

        let mut seen = Vec::new();
        let whole = read_records(file.as_slice(), SHADERS_TAG, |body| {
            seen.push(std::mem::take(body));
            true
        })
        .unwrap();
        assert_eq!(whole, end as u64);
        assert_eq!(seen, [b"".as_slice(), b"middle", b""]);
        let (stored, whole) = parse_shaders(file.as_slice()).unwrap();
        assert_eq!(whole, end as u64);
        assert_eq!(stored.len(), 2);
        container(&stored, b"");
        container(&stored, b"middle");

        // An empty pipeline is invalid. Do not skip ahead to a later valid record.
        let mut pipelines = TAG.to_vec();
        push(&mut pipelines, b"");
        push(&mut pipelines, &Record::new(false).body());
        let (keys, saved) = index_records(pipelines.as_slice(), TAG, indexed_key).unwrap();
        assert!(keys.is_empty());
        assert_eq!(saved, TAG.len() as u64);
    }

    #[test]
    fn large_records_cross_buffers_and_read_errors_discard_partial_results() {
        struct Failed(io::ErrorKind);
        impl Read for Failed {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(self.0.into())
            }
        }

        let mut file = SHADERS_TAG.to_vec();
        for _ in 0..BATCH_RECORDS {
            push(&mut file, b"previous");
        }
        let previous = file.len();
        let bytes = vec![42; IO_BUFFER + 3];
        push(&mut file, &bytes);
        let (stored, whole) = parse_shaders(BufReader::with_capacity(31, file.as_slice())).unwrap();
        assert_eq!(whole, file.len() as u64);
        assert_eq!(stored.len(), 2);
        container(&stored, b"previous");
        container(&stored, &bytes);
        for kind in [io::ErrorKind::PermissionDenied, io::ErrorKind::UnexpectedEof] {
            for end in [3, previous + 1, file.len() - 1, file.len()] {
                let error = parse_shaders(file[..end].chain(Failed(kind))).err().unwrap();
                assert_eq!(error.kind(), kind);
            }
        }
    }

    #[test]
    fn parallel_hashes_keep_the_last_buffer_for_each_key_across_batches() {
        let mut stored = HashMap::new();
        for _ in 0..2 {
            let mut batch: Vec<_> = (0..257).map(|i| vec![(i % 128) as u8; 2048]).collect();
            // Equal bytes have equal hashes. Track allocations to tell which copy won.
            let last = batch.last().unwrap().as_ptr();
            index_shader_batch(&mut stored, &mut batch, 257 * 2048, 4);
            assert!(batch.is_empty());
            assert_eq!(stored.len(), 128);
            assert_eq!(container(&stored, &[0; 2048]).as_ptr(), last);
            for i in 1..128 {
                container(&stored, &[i; 2048]);
            }
        }
    }

    #[test]
    fn replay_hands_off_the_container_once_and_shares_the_result() {
        let bytes = b"stored vertex shader for replay".to_vec();
        let ptr = bytes.as_ptr();
        let mut stored = StoredShader::Bytes(blake3::hash(&bytes), bytes);

        let first = stored.resolve("vertex");
        assert_eq!(first.container.as_ptr(), ptr);
        assert!(matches!(&stored, StoredShader::Shared(shader) if Arc::ptr_eq(shader, &first)));
        let again = stored.resolve("pixel");
        assert!(Arc::ptr_eq(&again, &first));
        assert_eq!(again.stage, "vertex");

        let live = super::super::shader("vertex", b"stored vertex shader for replay");
        assert!(Arc::ptr_eq(&live, &first));
    }

    #[test]
    fn replay_reuses_a_title_shader_and_discards_the_duplicate_bytes() {
        let mut bytes = b"shader already supplied by title".to_vec();
        let live = super::super::shader("pixel", &bytes);
        let mut stored = StoredShader::Bytes(blake3::hash(&bytes), bytes.clone());
        bytes.fill(0);

        let replayed = stored.resolve("compute");
        assert_eq!(replayed.stage, "pixel");
        assert!(Arc::ptr_eq(&live, &replayed));
        assert_eq!(replayed.container, b"shader already supplied by title");
        assert!(matches!(stored, StoredShader::Shared(_)));
    }
}

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
pub(crate) fn quads() -> HashSet<String> {
    let Some(dir) = super::blobs::dir() else { return HashSet::new() };
    read_keys(&dir.join(QUADS_FILE))
}

/// Maximum previously-drawn graphics pipelines kept resident on 16 GB class
/// PCs (`total_ram_gib <= LOW_RAM_PRELOAD_GIB`): each kept PSO pins ~150-200 KB
/// of host RAM and ~70 KB of VRAM, so an unbounded history growing over many
/// sessions would exhaust tight RAM. `>= 24 GiB` hosts keep all drawn keys
/// (`usize::MAX`), and `LARP_DRAWN_CAP` overrides (`0`: no cap).
const LOW_RAM_DRAWN_CAP: usize = 6_000;

fn default_drawn_cap(ram_gib: Option<u64>) -> usize {
    if ram_gib.is_some_and(|gb| gb <= super::make::LOW_RAM_PRELOAD_GIB) {
        LOW_RAM_DRAWN_CAP
    } else {
        usize::MAX
    }
}

/// `LARP_DRAWN_CAP`: unset or not a number uses [`default_drawn_cap`]; `0` no cap.
fn drawn_cap(value: Option<&str>, ram_gib: Option<u64>) -> usize {
    match value.map(str::trim).and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => default_drawn_cap(ram_gib),
    }
}

/// `make::key_of` emits 32 hex digits. Only a short hex suffix is a torn key.
/// Preserve complete keys without LF and leave unfamiliar records intact.
fn drawn_whole_prefix(bytes: &[u8]) -> usize {
    let start = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let tail = &bytes[start..];
    let partial = !tail.is_empty() && tail.len() < 32 && tail.iter().all(u8::is_ascii_hexdigit);
    if partial { start } else { bytes.len() }
}

/// The last `cap` distinct keys of the drawn list's `bytes` (its whole lines,
/// ignoring a torn trailing key), plus whether earlier distinct keys were dropped.
fn latest_drawn_capped(bytes: &[u8], cap: usize) -> (HashSet<String>, bool) {
    let whole = drawn_whole_prefix(bytes);
    let mut latest = HashSet::new();
    let mut truncated = false;
    for line in bytes[..whole].split(|&b| b == b'\n').rev() {
        let Some(key) = std::str::from_utf8(line).ok().map(str::trim).filter(|k| !k.is_empty()) else {
            continue;
        };
        if latest.len() < cap {
            latest.insert(key.to_owned());
        } else if !latest.contains(key) {
            truncated = true;
            break;
        }
    }
    (latest, truncated)
}

#[cfg(test)]
fn latest_drawn(bytes: &[u8], cap: usize) -> HashSet<String> {
    latest_drawn_capped(bytes, cap).0
}

/// The keys of the graphics pipelines actually drawn in earlier runs, keeping
/// at most the latest [`drawn_cap`] distinct keys (the file is appended in the
/// order pipelines were first drawn; the file on disk is left untouched).
pub(crate) fn drawn() -> HashSet<String> {
    super::blobs::dir()
        .and_then(|dir| std::fs::read(dir.join(DRAWN_FILE)).ok())
        .map_or_else(HashSet::new, |bytes| {
            let ram_gib = super::make::total_ram_gib();
            let cap = drawn_cap(std::env::var("LARP_DRAWN_CAP").ok().as_deref(), ram_gib);
            let (latest, truncated) = latest_drawn_capped(&bytes, cap);
            if truncated {
                tracing::info!(
                    kept = latest.len(),
                    cap,
                    ram_gib = ?ram_gib,
                    "pipelines: the drawn list is longer than its cap; the pipelines first drawn longest ago are not kept resident (LARP_DRAWN_CAP)"
                );
            }
            latest
        })
}

type Shaders = Vec<(&'static str, String)>;

/// One creation read back from the file.
pub(crate) struct Listed {
    /// Stage and container hash, as `Shader` has them.
    pub(crate) shaders: Shaders,
    /// Validated subobjects in file order. An empty stream is distinct from no stream.
    state: Option<Rc<Stream>>,
}

/// The reader shares byte-identical streams within one file. A pending
/// pipeline keeps the decoded state alive. The index only needs a weak
/// reference so a key lookup alone never pins a full description.
struct Stream {
    bytes: Box<[u8]>,
    #[cfg(test)]
    decoded: std::cell::RefCell<Weak<GraphicsState>>,
    described: OnceCell<Option<Described>>,
}

impl Stream {
    fn new(bytes: &[u8]) -> Rc<Self> {
        Rc::new(Self {
            bytes: Box::from(bytes),
            #[cfg(test)]
            decoded: Default::default(),
            described: OnceCell::new(),
        })
    }

    fn decode(bytes: &[u8]) -> Option<GraphicsState> {
        decode_graphics_state(bytes)
    }

    fn described(&self) -> Option<&Described> {
        self.described
            .get_or_init(|| Self::decode(&self.bytes).map(|g| Described::new(g.describe().to_owned())))
            .as_ref()
    }
}

/// Decodes a validated subobject byte stream into a [`GraphicsState`].
fn decode_graphics_state(bytes: &[u8]) -> Option<GraphicsState> {
    let mut at = Reader(bytes);
    let mut graphics = GraphicsState::default();
    while !at.0.is_empty() {
        let (kind, data) = at.subobject()?;
        if kind == INPUT_LAYOUT {
            let Some((names, elements)) = input_layout(data) else { continue };
            let layout =
                D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 };
            let mut subobject = [0u64; 3];
            subobject[0] = u64::from(kind);
            // SAFETY: the layout fits at +8 of the 24 bytes; the state
            // copies the elements and their names (`names` and
            // `elements` live until after the call).
            unsafe {
                subobject.as_mut_ptr().cast::<u8>().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(layout);
                graphics.read(kind, subobject.as_ptr().cast());
            }
            drop(names);
        } else {
            // The type, then the data as the title had it at +4; the
            // room of the largest subobject, so a short record reads
            // zeros.
            let mut subobject = [0u8; 4 + 336];
            subobject[..4].copy_from_slice(&kind.to_le_bytes());
            let len = data.len().min(336);
            subobject[4..4 + len].copy_from_slice(&data[..len]);
            // SAFETY: a whole subobject of any type the state reads.
            unsafe { graphics.read(kind, subobject.as_ptr()) };
        }
    }
    Some(graphics)
}

/// Deduplicates decoded [`GraphicsState`]s and their cached BLAKE3
/// [`Described`] subtrees across identical raw subobject slices while a
/// catalog is loaded; freed as soon as loading finishes.
#[derive(Default)]
pub(crate) struct GraphicsStates<'a>(HashMap<&'a [u8], (Arc<GraphicsState>, Described)>);

impl<'a> GraphicsStates<'a> {
    pub(crate) fn get(&mut self, raw: &'a [u8]) -> (Arc<GraphicsState>, &Described) {
        let (state, described) = self.0.entry(raw).or_insert_with(|| {
            let built = decode_graphics_state(raw).unwrap_or_default();
            let desc = Described::new(built.describe().to_owned());
            (Arc::new(built), desc)
        });
        (Arc::clone(state), described)
    }
}

/// One creation read back from a mapped catalog, borrowing its raw subobject
/// slice without heap allocations for typical 1-4 shader pipelines.
pub(crate) struct ListedRef<'a> {
    shaders: SmallVec<[(&'static str, u64); 4]>,
    state: Option<&'a [u8]>,
}

impl<'a> ListedRef<'a> {
    pub(crate) fn shaders(&self) -> &[(&'static str, u64)] {
        &self.shaders
    }

    /// The graphics state the title's call made of these subobjects,
    /// deduplicated across identical raw subobject slices via `cache`, paired
    /// with its preformatted `describe()` text (`None` when there is no state).
    pub(crate) fn graphics_cached<'c>(
        &self,
        cache: &'c mut GraphicsStates<'a>,
    ) -> (Option<Arc<GraphicsState>>, Option<&'c Described>) {
        match self.state {
            Some(raw) => {
                let (state, described) = cache.get(raw);
                (Some(state), Some(described))
            }
            None => (None, None),
        }
    }

    /// The key the title pipeline has across runs (`make::key_of`), reusing
    /// decoded graphics states and cached descriptions from `cache`.
    pub(crate) fn key_cached(&self, cache: &mut GraphicsStates<'a>) -> String {
        let (_, described) = self.graphics_cached(cache);
        self.key_with(described.ok_or(""))
    }

    /// The key with a state's cached description (`Ok`), or with a plain
    /// description text (`Err`): the same key for the same text.
    fn key_with(&self, described: Result<&Described, &str>) -> String {
        let shaders = self.shaders();
        let mut stack = [[0u8; 16]; 4];
        let mut heap = Vec::new();
        let hexes: &[[u8; 16]] = if shaders.len() <= stack.len() {
            for (dst, &(_, h)) in stack.iter_mut().zip(shaders) {
                *dst = hex_u64(h);
            }
            &stack[..shaders.len()]
        } else {
            heap.reserve(shaders.len());
            heap.extend(shaders.iter().map(|&(_, h)| hex_u64(h)));
            &heap
        };
        let named = shaders.iter().zip(hexes).map(|(&(stage, _), buf)| {
            (stage, std::str::from_utf8(buf).expect("ASCII hex"))
        });
        match described {
            Ok(described) => described.key(named),
            Err(text) => super::make::key_of_described(named, text),
        }
    }
}

impl Listed {
    #[cfg(test)]
    pub(crate) fn graphics(&self) -> Option<Arc<GraphicsState>> {
        let stream = self.state.as_ref()?;
        if let Some(state) = stream.decoded.borrow().upgrade() {
            return Some(state);
        }
        let state = Arc::new(Stream::decode(&stream.bytes)?);
        if Rc::strong_count(stream) > 1 {
            stream.decoded.replace(Arc::downgrade(&state));
        }
        Some(state)
    }

    /// The key the title pipeline has across runs (`make::key_of`).
    pub(crate) fn key(&self) -> String {
        let named = self.shaders.iter().map(|(stage, hash)| (*stage, hash.as_str()));
        match self.state.as_ref().and_then(|stream| stream.described()) {
            Some(described) => described.key(named),
            None => super::make::key_of_described(named, ""),
        }
    }
}

/// An input layout's names and elements from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<D3D12_INPUT_ELEMENT_DESC>)> {
    let mut at = Reader(data);
    let count = at.u32()?;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    let elements = names
        .iter()
        .zip(fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some((names, elements))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn subobject(&mut self) -> Option<(u32, &'a [u8])> {
        let kind = self.u32()?;
        let len = self.u32()?;
        Some((kind, self.bytes(len as usize)?))
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// Both readers use the same header. The remaining bytes belong to the stream.
fn header(body: &[u8]) -> Option<(Shaders, Option<&[u8]>)> {
    let mut at = Reader(body);
    let count = at.u8()?;
    let mut shaders = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, format!("{:016x}", at.u64()?)));
    }
    Some((shaders, (at.u8()? != 0).then_some(at.0)))
}

#[cfg(test)]
fn record_key(shaders: &[(&str, String)], graphics: Option<&GraphicsState>) -> String {
    super::make::key_of(shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())), graphics)
}

/// The save index reuses the record buffer. Decode directly from that borrow.
#[cfg(test)]
fn indexed_key(body: &[u8]) -> Option<String> {
    let (shaders, bytes) = header(body)?;
    let graphics = match bytes {
        Some(bytes) => Some(Stream::decode(bytes)?),
        None => None,
    };
    Some(record_key(&shaders, graphics.as_ref()))
}

fn listed_ref(body: &[u8]) -> Option<ListedRef<'_>> {
    let mut at = Reader(body);
    let count = at.u8()?;
    let mut shaders = SmallVec::with_capacity(usize::from(count));
    for _ in 0..count {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, at.u64()?));
    }
    let state = match at.u8()? {
        0 => None,
        _ => {
            let raw = at.0;
            while !at.0.is_empty() {
                at.subobject()?;
            }
            Some(raw)
        }
    };
    Some(ListedRef { shaders, state })
}

/// Visits every whole, valid record in `bytes` in place, returning the file's
/// length up to the last whole record (0 for a wrong tag or empty bytes).
pub(crate) fn visit_listed<'a>(bytes: &'a [u8], mut visit: impl FnMut(ListedRef<'a>)) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(len) = at.u32() {
        let Some(body) = at.bytes(len as usize) else { break };
        let Some(record) = listed_ref(body) else { break };
        visit(record);
        whole += 4 + len as usize;
    }
    whole as u64
}

/// The pipelines file's valid length: its tag and every whole, readable
/// record. Allocation-free, so that [`Catalog`] can cut the file before a
/// record a kill left short or that a change to the reading no longer
/// takes, without decoding every record twice.
fn list_whole(bytes: &[u8]) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(len) = at.u32() {
        let Some(body) = at.bytes(len as usize) else { break };
        if !valid_listed(body) {
            break;
        }
        whole += 4 + len as usize;
    }
    whole as u64
}

/// Whether [`listed_ref`] would read `body`, without building its record.
fn valid_listed(body: &[u8]) -> bool {
    let mut at = Reader(body);
    let Some(count) = at.u8() else { return false };
    for _ in 0..count {
        let Some(stage) = at.u8() else { return false };
        if usize::from(stage) >= STAGES.len() || at.u64().is_none() {
            return false;
        }
    }
    match at.u8() {
        None => false,
        Some(0) => true,
        Some(_) => {
            while !at.0.is_empty() {
                if at.u32().is_none() {
                    return false;
                }
                let Some(len) = at.u32() else { return false };
                if at.bytes(len as usize).is_none() {
                    return false;
                }
            }
            true
        }
    }
}

/// What [`read_listed_with`] read of the files: the first save's index, keyed
/// as [`Disk::read`] keys it ([`seed`]), the records naming a shader the store
/// lacks, the target sets of pipelines in `quad-pipelines.txt`, and the
/// catalog mapping telemetry.
pub(crate) struct ListedRead {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    /// Content fingerprints of the files as read, for the first save to verify ([`Disk::still_seeded`]).
    fingerprints: SeedFingerprints,
    pub(crate) without_shader: u64,
    /// Target sets of pipelines listed in `quad-pipelines.txt`, collected in
    /// the same catalog pass so `make::listed` queues matching quad variants
    /// without re-reading or re-hashing the catalog.
    pub(crate) target_sets: HashSet<String>,
    /// The valid bytes of both catalogs, and whether they were mapped, for
    /// the startup line.
    pub(crate) catalog_bytes: u64,
    pub(crate) catalog_mapped: bool,
}

/// Reads the stored containers and the list in `dir` through memory-mapped
/// catalogs, hands each record whose shaders all resolve to `hand` as a
/// `Pending`, collects target sets matching `with_variant`, and keys every
/// record for the first save. An error other than a missing file is returned.
pub(crate) fn read_listed_with(
    dir: &Path,
    with_variant: &HashSet<String>,
    mut hand: impl FnMut(super::make::Pending) -> Arc<super::make::Pending>,
) -> io::Result<ListedRead> {
    let shaders_catalog = Catalog::open(&dir.join(SHADERS_FILE), shader_whole)?;
    let (mut stored, shaders_whole) = ListedShaders::new(shaders_catalog.bytes());
    let shaders_fingerprint = catalog_fingerprint(&shaders_catalog);
    let list_catalog = Catalog::open(&dir.join(FILE), list_whole)?;
    let list_fingerprint = catalog_fingerprint(&list_catalog);
    let mut states = GraphicsStates::default();
    let (mut keys, mut without_shader) = (HashSet::new(), 0);
    let mut target_sets = HashSet::new();
    let whole = visit_listed(list_catalog.bytes(), |listed| {
        let shaders: Option<Vec<Arc<Shader>>> =
            listed.shaders().iter().map(|&(stage, hash)| stored.resolve(stage, hash)).collect();
        let (graphics, described) = listed.graphics_cached(&mut states);
        let Some(shaders) = shaders else {
            let key = listed.key_with(described.ok_or(""));
            if !with_variant.is_empty()
                && with_variant.contains(&key)
                && let Some(g) = &graphics
            {
                target_sets.insert(g.target_set());
            }
            keys.insert(key);
            without_shader += 1;
            return;
        };
        // A container first resolved under another stage keeps that stage.
        let same = shaders.iter().zip(listed.shaders()).all(|(s, &(stage, _))| s.stage == stage);
        let p = hand(super::make::Pending::new_described(shaders, graphics, described));
        let key = if same { p.key().to_owned() } else { listed.key_with(described.ok_or("")) };
        if !with_variant.is_empty()
            && with_variant.contains(&key)
            && let Some(g) = &p.graphics
        {
            target_sets.insert(g.target_set());
        }
        keys.insert(key);
    });
    let fingerprints = SeedFingerprints { list: list_fingerprint, shaders: shaders_fingerprint };
    Ok(ListedRead {
        keys,
        whole,
        shaders: stored.hashes(),
        shaders_whole,
        fingerprints,
        without_shader,
        target_sets,
        catalog_bytes: shaders_catalog.len() as u64 + list_catalog.len() as u64,
        catalog_mapped: shaders_catalog.mapped() && list_catalog.mapped(),
    })
}

#[cfg(test)]
pub(crate) fn read_listed(
    dir: &Path,
    hand: impl FnMut(super::make::Pending) -> Arc<super::make::Pending>,
) -> io::Result<ListedRead> {
    read_listed_with(dir, &HashSet::new(), hand)
}

fn listed<'a>(body: &'a [u8], streams: &mut HashMap<&'a [u8], Rc<Stream>>) -> Option<Listed> {
    let (shaders, bytes) = header(body)?;
    let state = if let Some(bytes) = bytes {
        // Validate before interning so replay stops at the same record as the save index.
        let mut at = Reader(bytes);
        while !at.0.is_empty() {
            at.subobject()?;
        }
        Some(Rc::clone(streams.entry(bytes).or_insert_with(|| Stream::new(bytes))))
    } else {
        None
    };
    Some(Listed { shaders, state })
}

/// The records of a file's bytes, and the length up to the last whole one
/// (0 for a file of another tag, or none).
fn parse(bytes: &[u8]) -> (Vec<Listed>, u64) {
    // Borrow the keys from the input. Only complete stream bytes survive parsing.
    let mut streams = HashMap::new();
    let mut records = Vec::new();
    if !bytes.starts_with(TAG) {
        return (records, 0);
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(record) = at.u32().and_then(|len| Some((len, at.bytes(len as usize)?))).and_then(|(len, body)| {
        listed(body, &mut streams).map(|l| (len, l))
    }) {
        whole += 4 + record.0 as usize;
        records.push(record.1);
    }
    (records, whole as u64)
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    fn push(file: &mut Vec<u8>, shader: u64, state: Option<&[u8]>) {
        let mut record = Record::new(state.is_some());
        record.count = 1;
        record.shaders.push(0);
        record.shaders.extend_from_slice(&shader.to_le_bytes());
        record.state = state.map(<[u8]>::to_vec);
        let body = record.body();
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&body);
    }

    fn subobject(kind: u32, data: &[u8]) -> Vec<u8> {
        let mut out = kind.to_le_bytes().to_vec();
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn only_identical_streams_share_live_graphics_across_shaders() {
        let mut file = TAG.to_vec();
        let mut layout = 1u32.to_le_bytes().to_vec();
        layout.extend_from_slice(&8u32.to_le_bytes());
        layout.extend_from_slice(b"POSITION");
        for field in [0u32, 28, 0, 0, 0, 0] {
            layout.extend_from_slice(&field.to_le_bytes());
        }
        let mut stream = subobject(INPUT_LAYOUT, &layout);
        stream.extend(subobject(9, &42u32.to_le_bytes()));
        push(&mut file, 1, Some(&stream));
        push(&mut file, 2, Some(&stream));
        stream.extend(subobject(9, &73u32.to_le_bytes()));
        push(&mut file, 1, Some(&stream));

        let (records, whole) = parse(&file);
        assert_eq!(whole, file.len() as u64);
        let (keys, saved) = index_records(file.as_slice(), TAG, indexed_key).unwrap();
        assert_eq!(saved, whole);
        assert_eq!(keys, records.iter().map(Listed::key).collect());
        drop(file);
        let key = records[0].key();
        let stream = records[0].state.as_ref().unwrap();
        assert!(stream.decoded.borrow().ptr_eq(&Weak::new()));
        let first = records[0].graphics().unwrap();
        assert!(first.describe().contains("POSITION"));
        assert!(Arc::ptr_eq(&first, &records[1].graphics().unwrap()));
        assert_ne!(records[0].key(), records[1].key());
        assert_ne!(records[0].key(), records[2].key());
        let weak = Arc::downgrade(&first);
        drop(first);
        assert!(weak.upgrade().is_none());
        let rebuilt = records[0].graphics().unwrap();
        let shaders = records[0].shaders.iter().map(|(stage, hash)| (*stage, hash.as_str()));
        assert_eq!(super::super::make::key_of(shaders, Some(&rebuilt)), key);
    }

    #[test]
    fn empty_stream_and_absent_stream_stay_distinct() {
        let mut file = TAG.to_vec();
        push(&mut file, 1, None);
        push(&mut file, 1, Some(&[]));
        let (records, _) = parse(&file);
        assert!(records[0].graphics().is_none());
        assert_eq!(records[1].graphics().unwrap().describe(), GraphicsState::default().describe());
        assert_ne!(records[0].key(), records[1].key());
        let (keys, saved) = index_records(file.as_slice(), TAG, indexed_key).unwrap();
        assert_eq!(saved, file.len() as u64);
        assert_eq!(keys, HashSet::from([records[0].key(), records[1].key()]));
    }

    #[test]
    fn incomplete_subobject_stops_the_file_at_the_last_whole_record() {
        let mask = subobject(9, &42u32.to_le_bytes());
        for len in 1..mask.len() {
            let mut file = TAG.to_vec();
            push(&mut file, 1, Some(&mask));
            let valid = file.len();
            push(&mut file, 2, Some(&mask[..len]));
            push(&mut file, 3, Some(&mask));
            let (records, whole) = parse(&file);
            assert_eq!((records.len(), whole), (1, valid as u64));
            let (keys, saved) = index_records(file.as_slice(), TAG, indexed_key).unwrap();
            assert_eq!(saved, whole);
            assert_eq!(keys, HashSet::from([records[0].key()]));
        }
    }
}

/// Every creation the file holds; empty with no cache
/// folder or no file.
pub(crate) fn list() -> Vec<Listed> {
    let Some(dir) = super::blobs::dir() else { return Vec::new() };
    let Ok(catalog) = Catalog::open(&dir.join(FILE), list_whole) else { return Vec::new() };
    parse(catalog.bytes()).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_indexes_the_same_complete_shaders_as_replay() {
        for (count, len) in [(2, 8), (256, 2048)] {
            let mut bytes = SHADERS_TAG.to_vec();
            for i in 0..count {
                bytes.extend_from_slice(&(len as u32).to_le_bytes());
                bytes.extend_from_slice(&vec![i as u8; len]);
            }
            let whole = bytes.len() as u64;
            bytes.extend_from_slice(&[255, 255, 255, 255, 1, 2]);
            let (keys, saved) = index_records(bytes.as_slice(), SHADERS_TAG, |body| {
                Some(blake3::hash(body).to_hex()[..16].to_owned())
            }).unwrap();
            let (replay, read) = parse_shaders(bytes.as_slice()).unwrap();
            assert_eq!((saved, read), (whole, whole));
            assert_eq!((keys.len(), replay.len()), (count, count));
            for i in 0..count {
                let body = vec![i as u8; len];
                let hash = blake3::hash(&body).to_hex();
                assert!(keys.contains(&hash[..16]));
                let StoredShader::Bytes(full, container) = &replay[&hash[..16]] else {
                    panic!("parsing should leave the container unresolved");
                };
                assert_eq!(*full, blake3::hash(&body));
                assert_eq!(container, &body);
            }
        }
    }

    #[test]
    fn saving_stops_at_the_same_invalid_pipeline_as_replay() {
        let mut bytes = TAG.to_vec();
        for body in [Record::new(false).body(), vec![1, 255], Record::new(true).body()] {
            bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&body);
        }
        let (records, whole) = parse(&bytes);
        let (keys, saved) = index_records(bytes.as_slice(), TAG, indexed_key).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(keys, HashSet::from([records[0].key()]));
        assert_eq!(saved, whole);
    }

    #[test]
    fn text_keys_append_once_per_line_and_read_as_a_set() -> io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("larp-keys-{}-{nonce}", std::process::id()));
        append_keys(&path, &["one".to_owned(), "two".to_owned()])?;
        append_keys(&path, &["one".to_owned()])?;
        assert_eq!(std::fs::read(&path)?, b"one\ntwo\none\n");
        assert_eq!(read_keys(&path), HashSet::from(["one".to_owned(), "two".to_owned()]));
        std::fs::remove_file(path)
    }

    #[test]
    fn drawn_list_scales_cap_by_ram_and_keeps_latest_keys() {
        let text = b"aaa\nbbb\nccc\nbbb\nddd\n";
        assert_eq!(latest_drawn(text, 2), HashSet::from(["ddd".to_owned(), "bbb".to_owned()]));
        assert!(latest_drawn_capped(text, 2).1);
        assert_eq!(latest_drawn(text, 10).len(), 4);
        assert!(!latest_drawn_capped(text, 10).1);
        assert!(!latest_drawn_capped(b"aaa\nbbb\naaa\n", 2).1, "duplicate earlier key is not truncation");
        assert!(latest_drawn(b"", 10).is_empty());
        // A torn last key is excluded while a full 32-hex line without LF is kept.
        assert_eq!(latest_drawn(b"aaa\nbb", 10), HashSet::from(["aaa".to_owned()]));
        let full_hex = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            latest_drawn(format!("aaa\n{full_hex}").as_bytes(), 10),
            HashSet::from(["aaa".to_owned(), full_hex.to_owned()])
        );

        // RAM-scaled defaults: <= 20 GiB caps at 6,000; >= 24 GiB and unknown are uncapped.
        for ram_16gb in [Some(8), Some(15), Some(16), Some(20)] {
            assert_eq!(drawn_cap(None, ram_16gb), LOW_RAM_DRAWN_CAP);
            assert_eq!(drawn_cap(Some(""), ram_16gb), LOW_RAM_DRAWN_CAP);
            assert_eq!(drawn_cap(Some("lots"), ram_16gb), LOW_RAM_DRAWN_CAP);
            assert_eq!(drawn_cap(Some("0"), ram_16gb), usize::MAX);
            assert_eq!(drawn_cap(Some(" 300 "), ram_16gb), 300);
        }
        for ram_high in [Some(23), Some(24), Some(31), Some(32), Some(63), Some(64), None] {
            assert_eq!(drawn_cap(None, ram_high), usize::MAX);
            assert_eq!(drawn_cap(Some("lots"), ram_high), usize::MAX);
            assert_eq!(drawn_cap(Some("0"), ram_high), usize::MAX);
            assert_eq!(drawn_cap(Some(" 4500 "), ram_high), 4500);
        }
    }

    #[cfg(windows)]
    #[test]
    fn an_unreadable_cache_is_not_treated_as_empty() -> std::io::Result<()> {
        use std::os::windows::fs::OpenOptionsExt;

        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-locked-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir)?;
        assert_eq!(load_disk(&dir)?.shaders_whole, 0);
        let shader = dir.join(SHADERS_FILE);
        let pipeline = dir.join(FILE);
        let shaders_whole = append(&shader, 0, SHADERS_TAG, [b"first".as_slice()].into_iter())?;
        let body = Record::new(false).body();
        let whole = append(&pipeline, 0, TAG, [body.as_slice()].into_iter())?;
        for path in [&pipeline, &shader] {
            let lock = std::fs::OpenOptions::new().read(true).share_mode(0).open(path)?;
            assert!(load_disk(&dir).is_err());
            drop(lock);
            let disk = load_disk(&dir)?;
            assert_eq!((disk.whole, disk.shaders_whole), (whole, shaders_whole));
            assert_eq!((disk.keys.len(), disk.shaders.len()), (1, 1));
        }
        std::fs::remove_file(shader)?;
        std::fs::remove_file(pipeline)?;
        std::fs::remove_dir(dir)
    }

    #[test]
    fn append_replaces_an_incomplete_tail_and_writes_the_tag_once() -> std::io::Result<()> {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-created-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let path = dir.join(SHADERS_FILE);
        let large = vec![3; 2 * 1024 * 1024];
        let whole = append(&path, 0, SHADERS_TAG, [large.as_slice()].into_iter())?;
        let mut expected = SHADERS_TAG.to_vec();
        expected.extend_from_slice(&(large.len() as u32).to_le_bytes());
        expected.extend_from_slice(&large);
        assert_eq!(whole, expected.len() as u64);
        std::fs::OpenOptions::new().append(true).open(&path)?.write_all(&[20, 0, 0, 0, 1, 2, 3, 4])?;
        let indexed = load_disk(&dir)?;
        assert_eq!(indexed.shaders_whole, whole);
        assert_eq!(indexed.shaders.len(), 1);
        let end = append(&path, indexed.shaders_whole, SHADERS_TAG, [b"ok".as_slice()].into_iter())?;
        expected.extend_from_slice(&[2, 0, 0, 0, b'o', b'k']);
        assert_eq!(end, expected.len() as u64);
        assert_eq!(std::fs::read(&path)?, expected);
        std::fs::remove_file(path)?;
        std::fs::remove_dir(dir)
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-catalog-mmap-{name}-{}-{}-{seq}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn catalog_file(tag: &[u8], bodies: &[Vec<u8>]) -> Vec<u8> {
        let mut file = tag.to_vec();
        for body in bodies {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(body);
        }
        file
    }

    fn recipe(shaders: &[(u8, u64)]) -> Vec<u8> {
        let mut body = vec![shaders.len() as u8];
        for (stage, hash) in shaders {
            body.push(*stage);
            body.extend_from_slice(&hash.to_le_bytes());
        }
        body.push(0);
        body
    }

    #[test]
    fn mapped_catalogs_parse_in_place_and_share_containers() {
        let dir = temp_dir("mapped");
        let first = b"synthetic mapped container one";
        let second = b"synthetic mapped container two";
        let shaders = catalog_file(SHADERS_TAG, &[first.to_vec(), second.to_vec(), first.to_vec()]);
        let shaders_path = dir.join(SHADERS_FILE);
        std::fs::write(&shaders_path, &shaders).unwrap();
        let catalog = Catalog::open_with(&shaders_path, true, shader_whole).unwrap();
        #[cfg(windows)]
        assert!(catalog.mapped());
        #[cfg(not(windows))]
        assert!(!catalog.mapped(), "a mapping request is the owned fallback off Windows");
        assert_eq!(catalog.len(), shaders.len());
        let mut seen = 0;
        assert_eq!(
            visit_shaders(catalog.bytes(), |_, _| seen += 1),
            shaders.len() as u64
        );
        assert_eq!(seen, 3);
        let (mut stored, stored_whole) = ListedShaders::new(catalog.bytes());
        assert_eq!(stored_whole, shaders.len() as u64);
        let hash = blake3::hash(first).to_hex()[..16].to_owned();
        let vertex = stored.resolve_hex("vertex", &hash).unwrap();
        let pixel = stored.resolve_hex("pixel", &hash).unwrap();
        assert!(Arc::ptr_eq(&vertex, &pixel), "the same container resolves once");
        assert!(stored.resolve_hex("pixel", "ffffffffffffffff").is_none());

        let recipes = catalog_file(TAG, &[recipe(&[(0, 7)]), recipe(&[(1, 9), (5, 11)])]);
        let recipes_path = dir.join(FILE);
        std::fs::write(&recipes_path, &recipes).unwrap();
        let catalog = Catalog::open_with(&recipes_path, true, list_whole).unwrap();
        #[cfg(windows)]
        assert!(catalog.mapped());
        #[cfg(not(windows))]
        assert!(!catalog.mapped(), "a mapping request is the owned fallback off Windows");
        assert_eq!(catalog.len(), recipes.len());
        let (listed, whole) = parse(catalog.bytes());
        assert_eq!(listed.len(), 2);
        assert_eq!(whole, recipes.len() as u64);
        let mut visited = 0;
        assert_eq!(visit_listed(catalog.bytes(), |_| visited += 1), recipes.len() as u64);
        assert_eq!(visited, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_mapped_shaders_keep_last_record_and_match_visit_shaders() {
        let mut file = SHADERS_TAG.to_vec();
        let mut records: Vec<Vec<u8>> = (0..257).map(|i| vec![(i % 128) as u8; 2048]).collect();
        records.push(Vec::new());
        records.push(Vec::new());
        for body in &records {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(body);
        }
        let whole = file.len() as u64;
        // Trailing torn length + bytes.
        file.extend_from_slice(&999u32.to_le_bytes());
        file.extend_from_slice(&[1, 2, 3]);

        let (stored, read_whole) = ListedShaders::new(&file);
        assert_eq!(read_whole, whole);
        assert_eq!(stored.0.len(), 129); // 128 distinct 2 KiB containers + empty
        let mut expected = HashSet::new();
        assert_eq!(
            visit_shaders(&file, |full, _| {
                expected.insert(full.to_hex()[..16].to_owned());
            }),
            whole
        );
        assert_eq!(stored.hashes(), expected);
        // The last 0-filled slice (index 256) won over index 0 and 128.
        let zero_short = short_hash(blake3::hash(&[0u8; 2048]));
        let last_offset = SHADERS_TAG.len() + 256 * (4 + 2048) + 4;
        assert_eq!(stored.0[&zero_short].1.as_ptr(), file[last_offset..].as_ptr());
    }

    #[test]
    fn empty_and_missing_catalogs_are_empty() {
        let dir = temp_dir("empty");
        for path in [dir.join(FILE), dir.join(SHADERS_FILE)] {
            let missing = Catalog::open_with(&path, true, list_whole).unwrap();
            assert_eq!(missing.len(), 0);
            assert!(missing.is_missing());
            assert!(!missing.mapped());
            assert!(missing.bytes().is_empty());
        }
        let path = dir.join(FILE);
        std::fs::write(&path, []).unwrap();
        let empty = Catalog::open_with(&path, true, list_whole).unwrap();
        assert_eq!(empty.len(), 0);
        assert!(!empty.is_missing());
        assert!(!empty.mapped());
        assert!(empty.bytes().is_empty());
        assert_eq!(visit_listed(empty.bytes(), |_| panic!("no record")), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn torn_last_records_are_cut_and_copied_before_the_writer_can_repair_them() {
        let dir = temp_dir("torn");
        let data = b"synthetic torn container";
        let mut shaders = catalog_file(SHADERS_TAG, &[data.to_vec()]);
        let shaders_whole = shaders.len();
        shaders.extend_from_slice(&11u32.to_le_bytes());
        shaders.extend_from_slice(&[1, 2, 3]);
        let shaders_path = dir.join(SHADERS_FILE);
        std::fs::write(&shaders_path, &shaders).unwrap();
        let catalog = Catalog::open_with(&shaders_path, true, shader_whole).unwrap();
        assert!(!catalog.mapped(), "a torn catalog must not keep a mapping the repair truncates");
        assert_eq!(catalog.len(), shaders_whole);
        assert_eq!(catalog.full_len(), shaders.len() as u64);
        let mut seen = 0;
        assert_eq!(visit_shaders(catalog.bytes(), |_, _| seen += 1), shaders_whole as u64);
        assert_eq!(seen, 1);

        let mut recipes = catalog_file(TAG, &[recipe(&[(0, 7)])]);
        let recipes_whole = recipes.len();
        recipes.extend_from_slice(&9u32.to_le_bytes());
        recipes.extend_from_slice(&[4, 5]);
        let recipes_path = dir.join(FILE);
        std::fs::write(&recipes_path, &recipes).unwrap();
        let catalog = Catalog::open_with(&recipes_path, true, list_whole).unwrap();
        assert!(!catalog.mapped());
        assert_eq!(catalog.len(), recipes_whole);
        let (listed, whole) = parse(catalog.bytes());
        assert_eq!(listed.len(), 1);
        assert_eq!(whole, recipes_whole as u64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_after_map_keeps_the_mapped_snapshot() {
        let dir = temp_dir("append");
        let path = dir.join(FILE);
        let first = recipe(&[(0, 7)]);
        let file = catalog_file(TAG, &[first.clone()]);
        std::fs::write(&path, &file).unwrap();
        let catalog = Catalog::open_with(&path, true, list_whole).unwrap();
        #[cfg(windows)]
        assert!(catalog.mapped());
        #[cfg(not(windows))]
        assert!(!catalog.mapped(), "a mapping request is the owned fallback off Windows");
        let snapshot = catalog.len();
        let second = recipe(&[(1, 9)]);
        let whole = append(&path, snapshot as u64, TAG, [second.as_slice()].into_iter()).unwrap();
        // The mapping reads what it opened, not what was appended since.
        assert_eq!(catalog.len(), snapshot);
        assert_eq!(parse(catalog.bytes()).0.len(), 1);
        assert_eq!(whole as usize, file.len() + 4 + second.len());
        let reopened = Catalog::open_with(&path, true, list_whole).unwrap();
        assert_eq!(reopened.len(), whole as usize);
        assert_eq!(parse(reopened.bytes()).0.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fallback_copies_exactly_what_the_mapping_reads() {
        let dir = temp_dir("fallback");
        let path = dir.join(SHADERS_FILE);
        let data = b"synthetic fallback container";
        let file = catalog_file(SHADERS_TAG, &[data.to_vec()]);
        std::fs::write(&path, &file).unwrap();
        let mapped = Catalog::open_with(&path, true, shader_whole).unwrap();
        let copied = Catalog::open_with(&path, false, shader_whole).unwrap();
        #[cfg(windows)]
        assert!(mapped.mapped());
        #[cfg(not(windows))]
        assert!(!mapped.mapped(), "a mapping request is the owned fallback off Windows");
        assert!(!copied.mapped());
        assert_eq!(mapped.bytes(), copied.bytes());
        assert_eq!(mapped.len(), copied.len());
        let mut mapped_seen = 0;
        let mut copied_seen = 0;
        visit_shaders(mapped.bytes(), |_, _| mapped_seen += 1);
        visit_shaders(copied.bytes(), |_, _| copied_seen += 1);
        assert_eq!(mapped_seen, copied_seen);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_torn_catalog_is_repaired_at_the_valid_length_before_appending() {
        let dir = temp_dir("repair");
        let path = dir.join(FILE);
        let mut file = catalog_file(TAG, &[recipe(&[(0, 7)])]);
        let whole = file.len();
        file.extend_from_slice(&13u32.to_le_bytes());
        file.extend_from_slice(&[8, 9, 10]);
        std::fs::write(&path, &file).unwrap();
        let catalog = Catalog::open_with(&path, true, list_whole).unwrap();
        assert!(!catalog.mapped());
        assert_eq!(catalog.len(), whole);
        let next = recipe(&[(5, 11)]);
        let end = append(&path, whole as u64, TAG, [next.as_slice()].into_iter()).unwrap();
        let repaired = std::fs::read(&path).unwrap();
        assert_eq!(repaired.len(), end as usize);
        assert_eq!(parse(&repaired).1, end);
        assert_eq!(parse(&repaired).0.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The process's private bytes, working set, and their peaks; zeroes
    /// where the system does not report them.
    #[cfg(windows)]
    fn process_counters() -> (u64, u64, u64, u64) {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c = PROCESS_MEMORY_COUNTERS {
            cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        // SAFETY: our own process and a sized structure.
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
            return (0, 0, 0, 0);
        }
        (
            c.PagefileUsage as u64,
            c.WorkingSetSize as u64,
            c.PeakPagefileUsage as u64,
            c.PeakWorkingSetSize as u64,
        )
    }

    #[cfg(not(windows))]
    fn process_counters() -> (u64, u64, u64, u64) {
        (0, 0, 0, 0)
    }

    /// Reads a file through a small buffer: its pages are in the system's
    /// cache without the test holding the catalog in private memory.
    fn warm_file(path: &Path) {
        let mut file = File::open(path).unwrap();
        let mut buffer = [0u8; 64 << 10];
        while file.read(&mut buffer).unwrap() > 0 {}
    }

    fn write_synthetic_shaders(path: &Path, containers: usize, len: usize) -> u64 {
        let mut out = BufWriter::new(File::create(path).unwrap());
        out.write_all(SHADERS_TAG).unwrap();
        let mut written = SHADERS_TAG.len() as u64;
        let mut data = vec![0u8; len];
        for container in 0..containers {
            let mut x = (container as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            for word in data.chunks_exact_mut(8) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                word.copy_from_slice(&x.to_le_bytes());
            }
            out.write_all(&(len as u32).to_le_bytes()).unwrap();
            out.write_all(&data).unwrap();
            written += 4 + len as u64;
        }
        out.flush().unwrap();
        written
    }

    fn write_synthetic_recipes(path: &Path, recipes: usize, state_len: usize) -> u64 {
        let mut out = BufWriter::new(File::create(path).unwrap());
        out.write_all(TAG).unwrap();
        let mut written = TAG.len() as u64;
        let mut body = Vec::new();
        for recipe in 0..recipes {
            body.clear();
            body.push(1);
            body.push(0);
            body.extend_from_slice(&(recipe as u64).to_le_bytes());
            body.push(1);
            body.extend_from_slice(&2u32.to_le_bytes());
            body.extend_from_slice(&(state_len as u32).to_le_bytes());
            body.resize(body.len() + state_len, recipe as u8);
            out.write_all(&(body.len() as u32).to_le_bytes()).unwrap();
            out.write_all(&body).unwrap();
            written += 4 + body.len() as u64;
        }
        out.flush().unwrap();
        written
    }

    #[test]
    #[ignore = "offline synthetic benchmark: writes about 95 MB to the temp folder"]
    fn compare_synthetic_catalog_mmap() {
        const CONTAINERS: usize = 16_384;
        const CONTAINER_LEN: usize = 4_096;
        const RECIPES: usize = 32_000;
        const STATE_LEN: usize = 1_000;
        let dir = temp_dir("synthetic-bench");
        let shaders_path = dir.join(SHADERS_FILE);
        let recipes_path = dir.join(FILE);
        let shaders_len = write_synthetic_shaders(&shaders_path, CONTAINERS, CONTAINER_LEN);
        let recipes_len = write_synthetic_recipes(&recipes_path, RECIPES, STATE_LEN);
        warm_file(&shaders_path);
        warm_file(&recipes_path);
        let modes = match std::env::var("LARP_SYNTHETIC_CATALOG_MMAP").ok().as_deref() {
            Some("1") => vec![true],
            Some("0") => vec![false],
            _ => vec![true, false],
        };
        let mut expected = None;
        for mmap in modes {
            let (private_before, working_before, peak_private_before, peak_working_before) = process_counters();
            let began = std::time::Instant::now();
            let shaders = Catalog::open_with(&shaders_path, mmap, shader_whole).unwrap();
            let recipes = Catalog::open_with(&recipes_path, mmap, list_whole).unwrap();
            let opened = began.elapsed();
            let began = std::time::Instant::now();
            let (stored, _) = ListedShaders::new(shaders.bytes());
            let mut fingerprint = blake3::Hasher::new();
            let mut keys: Vec<u64> = stored.0.keys().copied().collect();
            keys.sort_unstable();
            for hash in keys {
                fingerprint.update(&hash.to_le_bytes());
            }
            let mut listed = 0u64;
            visit_listed(recipes.bytes(), |record| {
                listed += 1;
                for &(stage, hash) in record.shaders() {
                    fingerprint.update(stage.as_bytes());
                    fingerprint.update(&hash.to_le_bytes());
                }
                std::hint::black_box(&record);
            });
            let parsed = began.elapsed();
            let (private_after, working_after, peak_private_after, peak_working_after) = process_counters();
            assert_eq!(shaders.len() as u64, shaders_len);
            assert_eq!(recipes.len() as u64, recipes_len);
            assert_eq!(stored.0.len(), CONTAINERS);
            assert_eq!(listed as usize, RECIPES);
            let digest = fingerprint.finalize().to_hex()[..16].to_owned();
            if let Some((expected_digest, expected_shaders, expected_recipes)) = &expected {
                assert_eq!(&digest, expected_digest);
                assert_eq!(shaders_len, *expected_shaders);
                assert_eq!(recipes_len, *expected_recipes);
            } else {
                expected = Some((digest.clone(), shaders_len, recipes_len));
            }
            let mib = |bytes: u64| bytes as f64 / (1 << 20) as f64;
            println!(
                "SYNTHETIC_CATALOG mmap={} mapped={} catalog_bytes={} shaders_bytes={} pipelines_bytes={} \
                 containers={} recipes={} open_ms={:.1} parse_ms={:.1} total_ms={:.1} private_delta_mib={:.1} \
                 working_delta_mib={:.1} peak_private_delta_mib={:.1} peak_working_delta_mib={:.1} fingerprint={}",
                u8::from(mmap),
                u8::from(shaders.mapped() && recipes.mapped()),
                shaders_len + recipes_len,
                shaders_len,
                recipes_len,
                CONTAINERS,
                RECIPES,
                opened.as_secs_f64() * 1000.0,
                parsed.as_secs_f64() * 1000.0,
                (opened + parsed).as_secs_f64() * 1000.0,
                mib(private_after.saturating_sub(private_before)),
                mib(working_after.saturating_sub(working_before)),
                mib(peak_private_after.saturating_sub(peak_private_before)),
                mib(peak_working_after.saturating_sub(peak_working_before)),
                digest,
            );
            drop(stored);
            drop((recipes, shaders));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod seed_tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-seed-{tag}-{}-{}-{seq}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn stored_short(container: &[u8]) -> u64 {
        u64::from_str_radix(&blake3::hash(container).to_hex()[..16], 16).unwrap()
    }

    /// A record body: its shaders by stage number and hash, then a stream
    /// with no subobjects (`stream`) or no stream.
    fn body(shaders: &[(u8, u64)], stream: bool) -> Vec<u8> {
        let mut body = vec![shaders.len() as u8];
        for (stage, hash) in shaders {
            body.push(*stage);
            body.extend_from_slice(&hash.to_le_bytes());
        }
        body.push(u8::from(stream));
        body
    }

    fn file_of(tag: &[u8; 8], bodies: &[&[u8]], torn: Option<(u32, &[u8])>) -> Vec<u8> {
        let mut file = tag.to_vec();
        for body in bodies {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(body);
        }
        if let Some((len, part)) = torn {
            file.extend_from_slice(&len.to_le_bytes());
            file.extend_from_slice(part);
        }
        file
    }

    /// What `make::listed` reads and hands to [`seed`], into `disk`, through
    /// the same [`read_listed`].
    fn seed_like_listed(dir: &Path, disk: &Mutex<Option<Disk>>) -> io::Result<bool> {
        Ok(seed_into(disk, dir, read_listed(dir, Arc::new)?))
    }

    fn write_catalog(dir: &Path, key_files: bool) {
        let (c1, c2) = (b"first stored container".as_slice(), b"second stored container".as_slice());
        let (h1, h2) = (stored_short(c1), stored_short(c2));
        let unstored = stored_short(b"never stored");
        let a = body(&[(1, h1)], false);
        let b = body(&[(0, h2), (1, h1)], true);
        // A record naming a shader the store lacks: still listed (its key
        // counts), though the listed thread cannot queue it.
        let c = body(&[(0, unstored)], false);
        // `h1` again, now under stage 0 after `a` resolved it under stage 1:
        // the resolved shader keeps stage 1, so the record keeps its own key.
        let d = body(&[(0, h1)], false);
        let list = file_of(TAG, &[&a, &b, &c, &d], Some((64, &[1, 2, 3])));
        std::fs::write(dir.join(FILE), list).unwrap();
        let shaders = file_of(SHADERS_TAG, &[c1, c2], Some((100, &[9, 9, 9])));
        std::fs::write(dir.join(SHADERS_FILE), shaders).unwrap();
        if key_files {
            std::fs::write(dir.join(QUADS_FILE), "q1\n\nq2\n").unwrap();
            std::fs::write(dir.join(DRAWN_FILE), "d1\n").unwrap();
        }
    }

    #[test]
    fn a_seeded_index_equals_the_one_a_save_reads() {
        let cases: [(&str, fn(&Path)); 4] = [
            ("full", |dir| write_catalog(dir, true)),
            ("no-key-files", |dir| write_catalog(dir, false)),
            ("wrong-tags", |dir| {
                std::fs::write(dir.join(FILE), b"NOTATAG1\x02\x00\x00\x00\x00\x00").unwrap();
                std::fs::write(dir.join(SHADERS_FILE), b"NOTATAG1\x01\x00\x00\x00\x07").unwrap();
                std::fs::write(dir.join(QUADS_FILE), "q\n").unwrap();
            }),
            ("empty", |_| {}),
        ];
        for (name, setup) in cases {
            let dir = temp_dir(name);
            setup(&dir);
            let disk = Mutex::new(None);
            assert!(seed_like_listed(&dir, &disk).unwrap(), "{name}: seeded");
            let seeded = disk.into_inner().unwrap().unwrap();
            // Left for the first save to check against the files, which
            // are as the seed read them.
            let fingerprints = seeded.seed.unwrap_or_else(|| panic!("{name}: not left to check"));
            let expect_missing = name == "empty";
            assert_eq!(fingerprints.list == FileFingerprint::Missing, expect_missing, "{name}: {fingerprints:?}");
            assert_eq!(fingerprints.shaders == FileFingerprint::Missing, expect_missing, "{name}: {fingerprints:?}");
            // Trusted only where no torn record or unknown tag follows the
            // last whole record: elsewhere the first save reads and repairs.
            assert_eq!(seeded.still_seeded(&dir), name == "empty", "{name}");
            // Every other field as a save reads it.
            let seeded = Disk { seed: None, ..seeded };
            let read = Disk::read(&dir).unwrap();
            assert_eq!(seeded, read, "{name}");
            if name == "full" {
                // Four: `d` keyed by the pending pipeline (stage 1) would be `a`'s.
                assert_eq!(seeded.keys.len(), 4);
                assert_eq!(seeded.shaders.len(), 2);
                assert!(seeded.whole > TAG.len() as u64);
                assert_eq!(seeded.quads.len(), 2);
                assert_eq!(seeded.drawn.len(), 1);
            }
            if name == "wrong-tags" || name == "empty" {
                assert_eq!((seeded.whole, seeded.shaders_whole), (0, 0));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Another larp instance sharing the cache folder appends between this
    /// one's start (the seed) and its first save: the save keeps those
    /// records, as one that read the files itself would.
    #[test]
    fn a_first_save_keeps_records_appended_since_the_seed() {
        let (ours, theirs, mine) = (body(&[(1, 1)], false), body(&[(1, 2)], false), body(&[(1, 3)], false));
        let noted_mine = || Mutex::new(Some(Noted { fresh: vec![("mine".to_owned(), mine.clone())], ..Noted::default() }));
        for grown in [false, true] {
            let dir = temp_dir(if grown { "grown" } else { "unchanged" });
            std::fs::write(dir.join(FILE), file_of(TAG, &[&ours], None)).unwrap();
            let seed = Mutex::new(None);
            assert!(seed_like_listed(&dir, &seed).unwrap());
            let mut disk = seed.into_inner().unwrap();
            let before: &[&[u8]] = if grown {
                std::fs::write(dir.join(FILE), file_of(TAG, &[&ours, &theirs], None)).unwrap();
                &[&ours, &theirs]
            } else {
                &[&ours]
            };
            assert!(matches!(save_to(&dir, &mut disk, &noted_mine(), append_shaders), Some(Ok((1, _)))), "{grown}");
            let after: Vec<&[u8]> = before.iter().copied().chain([mine.as_slice()]).collect();
            assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), file_of(TAG, &after, None), "{grown}");
            let disk = disk.unwrap();
            assert!(disk.seed.is_none(), "{grown}: checked once");
            assert_eq!(disk.keys.len(), after.len(), "{grown}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Another program replaces the shader store between the seed and the
    /// first save with one exactly as long but holding other containers: the
    /// save must not trust the seed's hashes, or it leaves out a container
    /// the list it appends to names. Covers replacement by rename, in-place
    /// rewrite with a later timestamp, and in-place rewrite with the exact
    /// same timestamp (e.g. FAT 2 s granularity or unclosed writer handles).
    #[test]
    fn a_first_save_rereads_when_a_file_is_replaced_with_same_length_contents() {
        let a = super::super::shader("pixel", b"stored shader container A");
        let b = super::super::shader("pixel", b"stored shader container B");
        assert_eq!(a.container.len(), b.container.len());
        assert_ne!(a.hash, b.hash);
        for mode in ["renamed", "in-place", "in-place-same-mtime"] {
            let dir = temp_dir(&format!("replaced-{mode}"));
            let path = dir.join(SHADERS_FILE);
            let seeded = file_of(SHADERS_TAG, &[&a.container], None);
            std::fs::write(&path, &seeded).unwrap();
            let seed = Mutex::new(None);
            assert!(seed_like_listed(&dir, &seed).unwrap());
            let mut disk = seed.into_inner().unwrap();
            assert!(disk.as_ref().unwrap().shaders.contains(&a.hash));
            // Untouched, the seed is trusted.
            assert!(disk.as_ref().unwrap().still_seeded(&dir), "mode={mode}");

            let replaced = file_of(SHADERS_TAG, &[&b.container], None);
            assert_eq!(replaced.len(), seeded.len());
            match mode {
                "renamed" => {
                    let staged = dir.join("staged.bin");
                    std::fs::write(&staged, &replaced).unwrap();
                    std::fs::rename(&staged, &path).unwrap();
                }
                "in-place" => {
                    let then = std::fs::metadata(&path).unwrap().modified().unwrap();
                    let mut file = OpenOptions::new().write(true).truncate(true).open(&path).unwrap();
                    file.write_all(&replaced).unwrap();
                    file.set_modified(then + std::time::Duration::from_secs(2)).unwrap();
                }
                "in-place-same-mtime" => {
                    let then = std::fs::metadata(&path).unwrap().modified().unwrap();
                    let mut file = OpenOptions::new().write(true).truncate(true).open(&path).unwrap();
                    file.write_all(&replaced).unwrap();
                    file.set_modified(then).unwrap();
                    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), then);
                }
                _ => unreachable!(),
            }
            assert_eq!(std::fs::metadata(&path).unwrap().len(), seeded.len() as u64);
            assert!(!disk.as_ref().unwrap().still_seeded(&dir), "mode={mode}: replacement seen");

            let noted = Mutex::new(Some(Noted::default()));
            let mut record = Record::new(false);
            record.shader(&a);
            let key = super::super::make::key_of(std::iter::once((a.stage, a.hash.as_str())), None);
            noted.lock().unwrap().as_mut().unwrap().note(&key, &record, std::slice::from_ref(&a));
            assert!(matches!(save_to(&dir, &mut disk, &noted, append_shaders), Some(Ok((1, 1)))), "mode={mode}");

            let mut stored = Vec::new();
            visit_shaders(&std::fs::read(&path).unwrap(), |_, body| stored.push(body.to_vec()));
            assert_eq!(stored, [b.container.clone(), a.container.clone()], "mode={mode}: A written again");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn an_unreadable_file_is_an_error_and_seeds_nothing() {
        // A folder where a file belongs: not a missing file, an error.
        let dir = temp_dir("unreadable-list");
        std::fs::create_dir_all(dir.join(FILE)).unwrap();
        assert!(list_bytes_in(&dir).is_err());
        assert!(Disk::read(&dir).is_err());
        let disk = Mutex::new(None);
        assert!(seed_like_listed(&dir, &disk).is_err());
        assert!(disk.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);

        let dir = temp_dir("unreadable-shaders");
        std::fs::create_dir_all(dir.join(SHADERS_FILE)).unwrap();
        assert!(container_bytes_in(&dir).is_err());
        assert!(seed_like_listed(&dir, &disk).is_err());
        assert!(disk.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);

        // A key file that does not read: no seed, the save reads it all.
        let dir = temp_dir("unreadable-quads");
        write_catalog(&dir, false);
        std::fs::create_dir_all(dir.join(QUADS_FILE)).unwrap();
        assert!(!seed_like_listed(&dir, &disk).unwrap());
        assert!(disk.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);

        // Missing files are no error: nothing listed, nothing stored.
        let dir = temp_dir("missing");
        assert_eq!(container_bytes_in(&dir).unwrap(), Vec::<u8>::new());
        assert_eq!(list_bytes_in(&dir).unwrap(), Vec::<u8>::new());
        assert_eq!(visit_listed(&list_bytes_in(&dir).unwrap(), |_| panic!("no record")), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_seed_never_replaces_an_index_or_waits_for_one() {
        let dir = temp_dir("present");
        write_catalog(&dir, true);
        let existing = Disk::read(&dir).unwrap();
        let disk = Mutex::new(Some(Disk::read(&dir).unwrap()));
        let other = || {
            let other = HashSet::from(["other".to_owned()]);
            ListedRead {
                keys: other.clone(),
                whole: 1,
                shaders: other,
                shaders_whole: 1,
                fingerprints: SeedFingerprints::default(),
                without_shader: 0,
                target_sets: HashSet::new(),
                catalog_bytes: 0,
                catalog_mapped: false,
            }
        };
        assert!(!seed_into(&disk, &dir, other()));
        assert_eq!(disk.lock().unwrap().as_ref(), Some(&existing));

        // Held by a save reading the files: left to it.
        let empty = Mutex::new(None);
        let held = empty.lock().unwrap();
        assert!(!seed_into(&empty, &dir, other()));
        drop(held);
        assert!(empty.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_listed_with_collects_quad_target_sets_in_one_pass() {
        let dir = temp_dir("quad-targets");
        let c1 = b"quad target container one".as_slice();
        let h1 = stored_short(c1);
        let missing = stored_short(b"missing quad shader");
        let with_state = body(&[(0, h1)], true);
        let missing_with_state = body(&[(0, missing)], true);
        let list = file_of(TAG, &[&with_state, &missing_with_state], None);
        std::fs::write(dir.join(FILE), &list).unwrap();
        std::fs::write(dir.join(SHADERS_FILE), file_of(SHADERS_TAG, &[c1], None)).unwrap();

        let (parsed, _) = parse(&list);
        assert_eq!(parsed.len(), 2);
        let quad_key = parsed[0].key();
        let with_variant = HashSet::from([quad_key]);
        let mut handed = 0usize;
        let read = read_listed_with(&dir, &with_variant, |pending| {
            handed += 1;
            Arc::new(pending)
        })
        .unwrap();
        assert_eq!(handed, 1);
        assert_eq!(read.without_shader, 1);
        assert_eq!(read.target_sets, HashSet::from([GraphicsState::default().target_set()]));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
