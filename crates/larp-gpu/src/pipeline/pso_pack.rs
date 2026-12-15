//! Opt-in append-only mmapped PSO pack (`pso.pack`) + open-addressed index
//! (`pso.idx`) with single-flight `PsoKey` coalescing (`LARP_NEO_PSO_PACK=1`,
//! default OFF). Loose `blobs/` files remain readable at all times.
//!
//! Adapted from larpcity-neo `2f8cabde80`, GPL-3.0-or-later.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

const PACK_FILE: &str = "pso.pack";
const INDEX_FILE: &str = "pso.idx";

const PACK_MAGIC: &[u8; 8] = b"NEOPACK1";
const PACK_VERSION: u32 = 1;
const PACK_HEADER: usize = 32;
const RECORD_HEADER: usize = 16 + 8 + 16; // key + payload len + blake3[..16]

const INDEX_MAGIC: &[u8; 8] = b"NEOIDX01";
const INDEX_VERSION: u32 = 1;
const INDEX_HEADER: usize = 32;
const INDEX_SLOT: usize = 32; // key(16) + offset(8) + len(4) + flags(4)

const MIN_CAP_POW2: u32 = 10; // 1,024 slots
const MAX_CAP_POW2: u32 = 24; // 16,777,216 slots
const DEFAULT_CAP_POW2: u32 = 14; // 16,384 slots (~512 KiB)

/// Whether opt-in `LARP_NEO_PSO_PACK` is enabled (default OFF).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("LARP_NEO_PSO_PACK").ok().as_deref()))
}

fn parse_enabled(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    key: [u8; 16],
    offset: u64,
    len: u32,
    flags: u32,
}

impl Slot {
    const EMPTY: Self = Self { key: [0; 16], offset: 0, len: 0, flags: 0 };

    fn is_empty(&self) -> bool {
        self.key == [0; 16]
    }

    fn encode(&self, out: &mut [u8; INDEX_SLOT]) {
        out[0..16].copy_from_slice(&self.key);
        out[16..24].copy_from_slice(&self.offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.len.to_le_bytes());
        out[28..32].copy_from_slice(&self.flags.to_le_bytes());
    }

    fn decode(bytes: &[u8; INDEX_SLOT]) -> Self {
        Self {
            key: bytes[0..16].try_into().unwrap(),
            offset: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            len: u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
        }
    }
}

struct IndexTable {
    cap_pow2: u32,
    count: u64,
    pack_len: u64,
    slots: Vec<Slot>,
}

impl IndexTable {
    fn new(cap_pow2: u32) -> io::Result<Self> {
        if !(MIN_CAP_POW2..=MAX_CAP_POW2).contains(&cap_pow2) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "pso.idx capacity out of 2^10..=2^24"));
        }
        let cap = 1usize << cap_pow2;
        Ok(Self {
            cap_pow2,
            count: 0,
            pack_len: PACK_HEADER as u64,
            slots: vec![Slot::EMPTY; cap],
        })
    }

    fn mask(&self) -> usize {
        self.slots.len() - 1
    }

    fn start_of(key: &[u8; 16]) -> usize {
        u64::from_le_bytes(key[..8].try_into().unwrap()) as usize
    }

    fn get(&self, key: &[u8; 16]) -> Option<Slot> {
        if *key == [0; 16] {
            return None;
        }
        let mask = self.mask();
        let mut idx = Self::start_of(key) & mask;
        for _ in 0..self.slots.len() {
            let slot = self.slots[idx];
            if slot.is_empty() {
                return None;
            }
            if slot.key == *key && slot.flags == 0 {
                return Some(slot);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    fn needs_grow(&self) -> bool {
        (self.count.saturating_add(1)).saturating_mul(10) > (self.slots.len() as u64).saturating_mul(7)
    }

    fn grow(&mut self) -> io::Result<()> {
        let next_pow2 = self.cap_pow2.checked_add(1).filter(|&p| p <= MAX_CAP_POW2).ok_or_else(|| {
            io::Error::new(io::ErrorKind::StorageFull, "pso.idx reached maximum capacity 2^24")
        })?;
        let mut grown = Self::new(next_pow2)?;
        grown.pack_len = self.pack_len;
        for slot in &self.slots {
            if !slot.is_empty() {
                let _ = grown.insert_raw(*slot);
            }
        }
        *self = grown;
        Ok(())
    }

    /// Inserts or replaces `slot` without checking load factor; returns whether
    /// a new key was added.
    fn insert_raw(&mut self, slot: Slot) -> bool {
        let mask = self.mask();
        let mut idx = Self::start_of(&slot.key) & mask;
        for _ in 0..self.slots.len() {
            let cur = &mut self.slots[idx];
            if cur.is_empty() {
                *cur = slot;
                self.count += 1;
                return true;
            }
            if cur.key == slot.key {
                *cur = slot;
                return false;
            }
            idx = (idx + 1) & mask;
        }
        unreachable!("open-addressed pso.idx kept below 70% load")
    }

    fn insert(&mut self, slot: Slot) -> io::Result<usize> {
        if slot.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "all-zero key reserved for empty slot"));
        }
        if self.get(&slot.key).is_none() && self.needs_grow() {
            self.grow()?;
        }
        let mask = self.mask();
        let mut idx = Self::start_of(&slot.key) & mask;
        loop {
            let cur = &mut self.slots[idx];
            if cur.is_empty() {
                *cur = slot;
                self.count += 1;
                return Ok(idx);
            }
            if cur.key == slot.key {
                *cur = slot;
                return Ok(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn encode_header(&self) -> [u8; INDEX_HEADER] {
        let mut out = [0u8; INDEX_HEADER];
        out[0..8].copy_from_slice(INDEX_MAGIC);
        out[8..12].copy_from_slice(&INDEX_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&self.cap_pow2.to_le_bytes());
        out[16..24].copy_from_slice(&self.count.to_le_bytes());
        out[24..32].copy_from_slice(&self.pack_len.to_le_bytes());
        out
    }

    fn decode_from(file: &mut File, actual_pack_len: u64) -> Option<Self> {
        let file_len = file.metadata().ok()?.len();
        if file_len < INDEX_HEADER as u64 {
            return None;
        }
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut header = [0u8; INDEX_HEADER];
        file.read_exact(&mut header).ok()?;
        if &header[0..8] != INDEX_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(header[8..12].try_into().ok()?);
        let cap_pow2 = u32::from_le_bytes(header[12..16].try_into().ok()?);
        let count = u64::from_le_bytes(header[16..24].try_into().ok()?);
        let pack_len = u64::from_le_bytes(header[24..32].try_into().ok()?);
        if version != INDEX_VERSION
            || !(MIN_CAP_POW2..=MAX_CAP_POW2).contains(&cap_pow2)
            || pack_len < PACK_HEADER as u64
            || pack_len > actual_pack_len
        {
            return None;
        }
        let cap = 1usize << cap_pow2;
        let expected_len = (INDEX_HEADER as u64).checked_add((cap as u64).checked_mul(INDEX_SLOT as u64)?)?;
        if file_len != expected_len {
            return None;
        }
        let mut raw = vec![0u8; cap * INDEX_SLOT];
        file.read_exact(&mut raw).ok()?;
        let mut slots = Vec::with_capacity(cap);
        let mut seen = 0u64;
        for chunk in raw.chunks_exact(INDEX_SLOT) {
            let slot = Slot::decode(chunk.try_into().ok()?);
            if !slot.is_empty() {
                if slot.offset < PACK_HEADER as u64
                    || slot
                        .offset
                        .checked_add(RECORD_HEADER as u64)
                        .and_then(|o| o.checked_add(u64::from(slot.len)))
                        .is_none_or(|end| end > pack_len)
                {
                    return None;
                }
                seen += 1;
            }
            slots.push(slot);
        }
        if seen != count {
            return None;
        }
        Some(Self { cap_pow2, count, pack_len, slots })
    }

    fn write_whole(&self, path: &Path) -> io::Result<()> {
        let tmp = path.with_extension(format!("idx.{}.tmp", std::process::id()));
        let result = (|| -> io::Result<()> {
            let mut file = File::create(&tmp)?;
            file.write_all(&self.encode_header())?;
            let mut buf = Vec::with_capacity((self.slots.len() * INDEX_SLOT).min(1 << 20));
            let mut slot_bytes = [0u8; INDEX_SLOT];
            for slot in &self.slots {
                slot.encode(&mut slot_bytes);
                buf.extend_from_slice(&slot_bytes);
                if buf.len() >= (1 << 20) {
                    file.write_all(&buf)?;
                    buf.clear();
                }
            }
            if !buf.is_empty() {
                file.write_all(&buf)?;
            }
            file.sync_data()?;
            drop(file);
            std::fs::rename(&tmp, path)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }
}

/// Read-only memory mapping of `pso.pack` up to `len` bytes.
struct PackMapping {
    #[cfg(windows)]
    base: *const u8,
    #[cfg(windows)]
    mapping: windows_sys::Win32::Foundation::HANDLE,
    #[cfg(not(windows))]
    file: File,
    len: usize,
}

// SAFETY: the mapping is strictly read-only and immutable for its lifetime;
// readers copy out into an owned `Arc<[u8]>` before dropping the `Arc<PackMapping>`.
unsafe impl Send for PackMapping {}
unsafe impl Sync for PackMapping {}

impl PackMapping {
    #[cfg(windows)]
    fn open(path: &Path, len: u64) -> io::Result<Option<Arc<Self>>> {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY};

        let Ok(map_len) = usize::try_from(len) else {
            return Ok(None);
        };
        if map_len < PACK_HEADER {
            return Ok(None);
        }
        let file = OpenOptions::new().read(true).share_mode(7).open(path)?;
        let actual = file.metadata()?.len();
        if actual < map_len as u64 {
            return Ok(None);
        }
        // SAFETY: read-only file handle alive for `CreateFileMappingW`.
        let mapping = unsafe {
            CreateFileMappingW(file.as_raw_handle() as _, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null())
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: mapping is valid and `map_len <= actual`.
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, map_len) };
        if view.Value.is_null() {
            let err = io::Error::last_os_error();
            // SAFETY: valid mapping handle returned above.
            unsafe { CloseHandle(mapping) };
            return Err(err);
        }
        Ok(Some(Arc::new(Self { base: view.Value.cast::<u8>(), mapping, len: map_len })))
    }

    #[cfg(not(windows))]
    fn open(path: &Path, len: u64) -> io::Result<Option<Arc<Self>>> {
        let Ok(map_len) = usize::try_from(len) else {
            return Ok(None);
        };
        if map_len < PACK_HEADER {
            return Ok(None);
        }
        let file = OpenOptions::new().read(true).open(path)?;
        Ok(Some(Arc::new(Self { file, len: map_len })))
    }

    fn read_verified(&self, slot: Slot) -> Option<Arc<[u8]>> {
        let start = usize::try_from(slot.offset).ok()?;
        let payload_len = usize::try_from(slot.len).ok()?;
        let header_end = start.checked_add(RECORD_HEADER)?;
        let end = header_end.checked_add(payload_len)?;
        if end > self.len || payload_len == 0 {
            return None;
        }
        #[cfg(windows)]
        {
            // SAFETY: `self.base` maps `self.len` immutable bytes; `end <= self.len`.
            let record = unsafe { std::slice::from_raw_parts(self.base.add(start), RECORD_HEADER + payload_len) };
            if record[0..16] != slot.key {
                return None;
            }
            let stored_len = u64::from_le_bytes(record[16..24].try_into().ok()?);
            if stored_len != payload_len as u64 {
                return None;
            }
            let payload = &record[RECORD_HEADER..];
            if record[24..40] != blake3::hash(payload).as_bytes()[..16] {
                return None;
            }
            Some(Arc::from(payload))
        }
        #[cfg(not(windows))]
        {
            let mut file = self.file.try_clone().ok()?;
            file.seek(SeekFrom::Start(slot.offset)).ok()?;
            let mut hdr = [0u8; RECORD_HEADER];
            file.read_exact(&mut hdr).ok()?;
            if hdr[0..16] != slot.key || u64::from_le_bytes(hdr[16..24].try_into().ok()?) != payload_len as u64 {
                return None;
            }
            let mut payload = vec![0u8; payload_len];
            file.read_exact(&mut payload).ok()?;
            if hdr[24..40] != blake3::hash(&payload).as_bytes()[..16] {
                return None;
            }
            Some(Arc::from(payload))
        }
    }
}

#[cfg(windows)]
impl Drop for PackMapping {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        // SAFETY: both `base` and `mapping` were acquired in `PackMapping::open` and are unmapped/closed once.
        unsafe {
            let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.base.cast_mut().cast() });
            let _ = CloseHandle(self.mapping);
        }
    }
}

fn align8(n: u64) -> Option<u64> {
    n.checked_add(7).map(|v| v & !7)
}

fn pack_header_bytes() -> [u8; PACK_HEADER] {
    let mut header = [0u8; PACK_HEADER];
    header[0..8].copy_from_slice(PACK_MAGIC);
    header[8..12].copy_from_slice(&PACK_VERSION.to_le_bytes());
    header
}

fn rebuild_index(pack_path: &Path, actual_len: u64) -> io::Result<IndexTable> {
    let mut table = IndexTable::new(DEFAULT_CAP_POW2)?;
    if actual_len < PACK_HEADER as u64 {
        return Ok(table);
    }
    let mut file = open_pack_rw(pack_path)?;
    let mut header = [0u8; PACK_HEADER];
    file.read_exact(&mut header)?;
    if &header[0..8] != PACK_MAGIC || u32::from_le_bytes(header[8..12].try_into().unwrap()) != PACK_VERSION {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "unrecognized pso.pack header"));
    }
    let mut offset = PACK_HEADER as u64;
    let mut rec_hdr = [0u8; RECORD_HEADER];
    while offset.checked_add(RECORD_HEADER as u64).is_some_and(|e| e <= actual_len) {
        file.seek(SeekFrom::Start(offset))?;
        if file.read_exact(&mut rec_hdr).is_err() {
            break;
        }
        let key: [u8; 16] = rec_hdr[0..16].try_into().unwrap();
        let len = u64::from_le_bytes(rec_hdr[16..24].try_into().unwrap());
        let Some(payload_end) = offset.checked_add(RECORD_HEADER as u64).and_then(|o| o.checked_add(len)) else {
            break;
        };
        let Some(next) = align8(payload_end) else {
            break;
        };
        if len == 0 || payload_end > actual_len || next > actual_len {
            break;
        }
        let Ok(len32) = u32::try_from(len) else {
            break;
        };
        if key != [0; 16] {
            let mut hasher = blake3::Hasher::new();
            let mut remaining = len;
            let mut buf = [0u8; 16 * 1024];
            let mut ok = true;
            while remaining > 0 {
                let take = (remaining as usize).min(buf.len());
                if file.read_exact(&mut buf[..take]).is_err() {
                    ok = false;
                    break;
                }
                hasher.update(&buf[..take]);
                remaining -= take as u64;
            }
            if !ok || hasher.finalize().as_bytes()[..16] != rec_hdr[24..40] {
                break;
            }
            let _ = table.insert(Slot { key, offset, len: len32, flags: 0 })?;
        }
        offset = next;
    }
    table.pack_len = offset;
    Ok(table)
}

fn open_pack_rw(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.share_mode(7);
    }
    opts.open(path)
}

pub(super) struct PsoPack {
    pack_path: PathBuf,
    index_path: PathBuf,
    state: RwLock<PackState>,
}

struct PackState {
    index: IndexTable,
    mapping: Option<Arc<PackMapping>>,
    writer: Option<File>,
}

impl PsoPack {
    pub(super) fn open(dir: &Path) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let pack_path = dir.join(PACK_FILE);
        let index_path = dir.join(INDEX_FILE);
        let mut pack_file = open_pack_rw(&pack_path)?;
        let mut pack_len = pack_file.metadata()?.len();
        if pack_len == 0 {
            pack_file.write_all(&pack_header_bytes())?;
            pack_file.sync_data()?;
            pack_len = PACK_HEADER as u64;
        } else if pack_len < PACK_HEADER as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "short pso.pack header"));
        } else {
            let mut header = [0u8; PACK_HEADER];
            pack_file.read_exact(&mut header)?;
            if &header[0..8] != PACK_MAGIC || u32::from_le_bytes(header[8..12].try_into().unwrap()) != PACK_VERSION {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unrecognized pso.pack header"));
            }
        }
        let index = match File::open(&index_path).ok().and_then(|mut f| IndexTable::decode_from(&mut f, pack_len)) {
            Some(index) => index,
            None => {
                let rebuilt = rebuild_index(&pack_path, pack_len)?;
                rebuilt.write_whole(&index_path)?;
                rebuilt
            }
        };
        let mapping = PackMapping::open(&pack_path, index.pack_len)?;
        Ok(Self {
            pack_path,
            index_path,
            state: RwLock::new(PackState { index, mapping, writer: Some(pack_file) }),
        })
    }

    pub(super) fn contains(&self, key: &[u8; 16]) -> bool {
        self.state.read().unwrap_or_else(|e| e.into_inner()).index.get(key).is_some()
    }

    pub(super) fn read(&self, key: &[u8; 16]) -> Option<Arc<[u8]>> {
        let (slot, mapping) = {
            let state = self.state.read().unwrap_or_else(|e| e.into_inner());
            let slot = state.index.get(key)?;
            (slot, state.mapping.clone())
        };
        if let Some(mapping) = mapping
            && let Some(bytes) = mapping.read_verified(slot)
        {
            return Some(bytes);
        }
        // Fallback if the file grew after the last read mapping was opened.
        let fresh = PackMapping::open(&self.pack_path, slot.offset + RECORD_HEADER as u64 + u64::from(slot.len))
            .ok()??;
        let bytes = fresh.read_verified(slot)?;
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if state.mapping.as_ref().is_none_or(|m| m.len < fresh.len) {
            state.mapping = Some(fresh);
        }
        Some(bytes)
    }

    pub(super) fn append(&self, key: &[u8; 16], payload: &[u8], replace: bool) -> io::Result<()> {
        if *key == [0; 16] || payload.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid pack key or empty payload"));
        }
        let payload_len = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pack payload exceeds u32::MAX"))?;
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if !replace && state.index.get(key).is_some() {
            return Ok(());
        }
        let offset = state.index.pack_len;
        let raw_end = offset
            .checked_add(RECORD_HEADER as u64)
            .and_then(|o| o.checked_add(u64::from(payload_len)))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pack offset overflow"))?;
        let next_end = align8(raw_end)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pack aligned offset overflow"))?;
        let pad_len = (next_end - raw_end) as usize;
        let mut rec_hdr = [0u8; RECORD_HEADER];
        rec_hdr[0..16].copy_from_slice(key);
        rec_hdr[16..24].copy_from_slice(&(u64::from(payload_len)).to_le_bytes());
        rec_hdr[24..40].copy_from_slice(&blake3::hash(payload).as_bytes()[..16]);

        let file = state.writer.as_mut().ok_or_else(|| io::Error::other("pso.pack writer unavailable"))?;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(&rec_hdr)?;
        file.write_all(payload)?;
        if pad_len > 0 {
            let pad = [0u8; 7];
            file.write_all(&pad[..pad_len])?;
        }
        file.flush()?;
        let _ = state.index.insert(Slot { key: *key, offset, len: payload_len, flags: 0 })?;
        state.index.pack_len = next_end;
        // Refresh read mapping after appending so subsequent reads see the new record directly.
        if let Ok(Some(mapping)) = PackMapping::open(&self.pack_path, next_end) {
            state.mapping = Some(mapping);
        }
        Ok(())
    }

    pub(super) fn flush_index(&self) -> io::Result<()> {
        let state = self.state.read().unwrap_or_else(|e| e.into_inner());
        state.index.write_whole(&self.index_path)
    }
}

static PACKS: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<PsoPack>>>>> = OnceLock::new();

pub(super) fn for_dir(dir: &Path) -> Option<Arc<PsoPack>> {
    if !enabled() {
        return None;
    }
    let mut map = PACKS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner());
    map.entry(dir.to_path_buf())
        .or_insert_with(|| match PsoPack::open(dir) {
            Ok(pack) => {
                tracing::info!(dir = %dir.display(), "pipeline blobs: opt-in pso.pack active (LARP_NEO_PSO_PACK=1)");
                Some(Arc::new(pack))
            }
            Err(error) => {
                tracing::warn!(dir = %dir.display(), %error, "pipeline blobs: pso.pack unavailable, using loose blobs");
                None
            }
        })
        .clone()
}

pub(super) fn flush_all() {
    let Some(packs) = PACKS.get() else { return };
    let open: Vec<Arc<PsoPack>> = packs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter_map(Clone::clone)
        .collect();
    for pack in open {
        if let Err(error) = pack.flush_index() {
            tracing::warn!(path = %pack.index_path.display(), %error, "pipeline blobs: pso.idx flush failed");
        }
    }
}

/// Single-flight guard coalescing concurrent creations for the same `PsoKey`
/// when `LARP_NEO_PSO_PACK=1`. A waiter wakes once the leader completes so it
/// can read the newly packed/queued blob instead of compiling in duplicate.
pub(super) struct FlightGuard {
    key: [u8; 16],
    state: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for FlightGuard {
    fn drop(&mut self) {
        ACTIVE_FLIGHTS.with(|active| {
            let mut active = active.borrow_mut();
            if let Some(pos) = active.iter().rposition(|k| *k == self.key) {
                active.remove(pos);
            }
        });
        let (lock, cv) = &*self.state;
        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        cv.notify_all();
        drop(done);
        if let Some(flights) = FLIGHTS.get() {
            let mut map = flights.lock().unwrap_or_else(|e| e.into_inner());
            if map.get(&self.key).is_some_and(|cur| Arc::ptr_eq(cur, &self.state)) {
                map.remove(&self.key);
            }
        }
    }
}

static FLIGHTS: OnceLock<Mutex<HashMap<[u8; 16], Arc<(Mutex<bool>, Condvar)>>>> = OnceLock::new();

thread_local! {
    static ACTIVE_FLIGHTS: std::cell::RefCell<Vec<[u8; 16]>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Acquires single-flight leadership for `key`. Returns `Some(guard)` if this
/// thread is the leader, or `None` after waiting for an existing leader (or if
/// `key` is already active on this thread).
pub(super) fn acquire_flight(key: [u8; 16]) -> Option<FlightGuard> {
    if ACTIVE_FLIGHTS.with(|a| a.borrow().contains(&key)) {
        return None;
    }
    let flights = FLIGHTS.get_or_init(|| Mutex::new(HashMap::new()));
    let existing = {
        let mut map = flights.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cur) = map.get(&key) {
            Some(Arc::clone(cur))
        } else {
            let state = Arc::new((Mutex::new(false), Condvar::new()));
            map.insert(key, Arc::clone(&state));
            ACTIVE_FLIGHTS.with(|a| a.borrow_mut().push(key));
            return Some(FlightGuard { key, state });
        }
    };
    if let Some(wait_on) = existing {
        let (lock, cv) = &*wait_on;
        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-pso-pack-{label}-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parse_enabled_defaults_off() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" true ")));
    }

    #[test]
    fn pack_round_trips_verifies_and_rebuilds_corrupt_index() -> io::Result<()> {
        let dir = temp_dir("roundtrip");
        let k1: [u8; 16] = blake3::hash(b"one").as_bytes()[..16].try_into().unwrap();
        let k2: [u8; 16] = blake3::hash(b"two").as_bytes()[..16].try_into().unwrap();
        let p1 = b"first compiled pipeline blob payload";
        let p2 = b"second payload slightly longer than the first!";
        {
            let pack = PsoPack::open(&dir)?;
            pack.append(&k1, p1, false)?;
            pack.append(&k2, p2, false)?;
            assert!(pack.contains(&k1));
            assert_eq!(pack.read(&k1).as_deref(), Some(p1.as_slice()));
            assert_eq!(pack.read(&k2).as_deref(), Some(p2.as_slice()));
            pack.flush_index()?;
        }
        // Reopen with intact index.
        {
            let pack = PsoPack::open(&dir)?;
            assert_eq!(pack.read(&k1).as_deref(), Some(p1.as_slice()));
            assert_eq!(pack.read(&k2).as_deref(), Some(p2.as_slice()));
        }
        // Corrupt pso.idx and verify rebuild from pso.pack preserves both entries.
        std::fs::write(dir.join(INDEX_FILE), b"corrupt-index-bytes")?;
        {
            let pack = PsoPack::open(&dir)?;
            assert_eq!(pack.read(&k1).as_deref(), Some(p1.as_slice()));
            assert_eq!(pack.read(&k2).as_deref(), Some(p2.as_slice()));
        }
        // Reject payload corruption cleanly.
        let mut bytes = std::fs::read(dir.join(PACK_FILE))?;
        bytes[PACK_HEADER + RECORD_HEADER] ^= 0xff;
        std::fs::write(dir.join(PACK_FILE), bytes)?;
        let pack = PsoPack::open(&dir)?;
        assert_eq!(pack.read(&k1), None);
        std::fs::remove_dir_all(&dir)
    }

    #[test]
    fn index_grows_within_bounds_and_rejects_out_of_range_cap() -> io::Result<()> {
        assert!(IndexTable::new(MIN_CAP_POW2 - 1).is_err());
        assert!(IndexTable::new(MAX_CAP_POW2 + 1).is_err());
        let mut table = IndexTable::new(MIN_CAP_POW2)?;
        for i in 1u32..=900 {
            let key: [u8; 16] = blake3::hash(&i.to_le_bytes()).as_bytes()[..16].try_into().unwrap();
            table.insert(Slot { key, offset: 32 + u64::from(i) * 64, len: 8, flags: 0 })?;
        }
        assert!(table.cap_pow2 > MIN_CAP_POW2);
        assert_eq!(table.count, 900);
        for i in 1u32..=900 {
            let key: [u8; 16] = blake3::hash(&i.to_le_bytes()).as_bytes()[..16].try_into().unwrap();
            assert_eq!(table.get(&key).map(|s| s.offset), Some(32 + u64::from(i) * 64));
        }
        Ok(())
    }

    #[test]
    fn single_flight_coalesces_concurrent_waiters() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let key = [0x42; 16];
        let leader_entered = Arc::new(AtomicBool::new(false));
        let entered_clone = Arc::clone(&leader_entered);
        let ready = Arc::new((Mutex::new(false), Condvar::new()));
        let ready_clone = Arc::clone(&ready);
        let done = Arc::new(AtomicBool::new(false));
        let done_clone = Arc::clone(&done);

        let t1 = std::thread::spawn(move || {
            let guard = acquire_flight(key).expect("first acquires leadership");
            entered_clone.store(true, Ordering::Release);
            {
                let (m, cv) = &*ready_clone;
                let mut r = m.lock().unwrap();
                *r = true;
                cv.notify_all();
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
            done_clone.store(true, Ordering::Release);
            drop(guard);
        });
        {
            let (m, cv) = &*ready;
            let mut r = m.lock().unwrap();
            while !*r {
                r = cv.wait(r).unwrap();
            }
        }
        assert!(leader_entered.load(Ordering::Acquire));
        assert!(acquire_flight(key).is_none());
        assert!(done.load(Ordering::Acquire));
        t1.join().unwrap();
    }
}
