use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        Self::from_parts(converter, &[input])
    }

    /// Streams `parts` directly into the BLAKE3 hasher without concatenating into a temporary buffer.
    pub fn from_parts(converter: &dyn Converter, parts: &[&[u8]]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        for part in parts {
            h.update(part);
        }
        CacheKey(h.finalize())
    }

    /// First byte of the digest, matching the two-hex-digit shard directory.
    pub fn bucket(&self) -> u8 {
        self.0.as_bytes()[0]
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

const WRITER_COUNT: usize = 4;
const WRITER_QUEUE_CAP: usize = 1024;
const PENDING_BYTES: usize = 64 << 20;

enum WriteJob {
    Entry {
        path: PathBuf,
        bucket: u8,
        bytes: Arc<[u8]>,
        replace: bool,
        generation: u64,
    },
    Flush(SyncSender<()>),
}

#[derive(Debug)]
struct PendingEntry {
    bytes: Arc<[u8]>,
    generation: u64,
}

#[derive(Debug, Default)]
struct Pending {
    entries: HashMap<PathBuf, PendingEntry>,
    bytes: usize,
    next_generation: u64,
}

#[derive(Debug)]
struct CacheInner {
    root: PathBuf,
    durable: AtomicBool,
    pending_count: AtomicUsize,
    pending: Mutex<Pending>,
    created_buckets: [AtomicBool; 256],
    writers: OnceLock<Vec<SyncSender<WriteJob>>>,
}

impl CacheInner {
    fn new(root: PathBuf) -> Self {
        Self {
            root,
            durable: AtomicBool::new(false),
            pending_count: AtomicUsize::new(0),
            pending: Mutex::default(),
            created_buckets: [const { AtomicBool::new(false) }; 256],
            writers: OnceLock::new(),
        }
    }

    fn ensure_bucket_dir(&self, bucket: u8, dir: &Path) -> std::io::Result<()> {
        let slot = &self.created_buckets[usize::from(bucket)];
        if !slot.load(Ordering::Acquire) {
            std::fs::create_dir_all(dir)?;
            slot.store(true, Ordering::Release);
        }
        Ok(())
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    inner: Arc<CacheInner>,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache {
            inner: Arc::new(CacheInner::new(root)),
        })
    }

    /// Controls whether background cache writes apply backpressure instead of
    /// shedding entries when the queue is full. Offline preparation sets this
    /// to `true` so every translated shader is persisted.
    pub fn set_durable(&self, durable: bool) {
        self.inner.durable.store(durable, Ordering::Relaxed);
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.0.to_hex();
        self.inner.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Best effort at exit. Never block indefinitely on a stalled writer.
    pub fn flush(&self) {
        self.flush_for(std::time::Duration::from_secs(2));
    }

    /// Waits until all accepted background writes across every writer shard
    /// have completed. Used by offline cache preparation and tests.
    pub fn flush_all(&self) {
        let Some(writers) = self.inner.writers.get() else {
            return;
        };
        let mut rxs = Vec::with_capacity(writers.len());
        for sender in writers {
            let (tx, rx) = sync_channel(1);
            if sender.send(WriteJob::Flush(tx)).is_ok() {
                rxs.push(rx);
            }
        }
        for rx in rxs {
            let _ = rx.recv();
        }
    }

    fn flush_for(&self, timeout: std::time::Duration) {
        let Some(writers) = self.inner.writers.get() else {
            return;
        };
        let start = std::time::Instant::now();
        let mut rxs = Vec::with_capacity(writers.len());
        for sender in writers {
            let (tx, rx) = sync_channel(1);
            let mut barrier = WriteJob::Flush(tx);
            loop {
                match sender.try_send(barrier) {
                    Ok(()) => {
                        rxs.push(rx);
                        break;
                    }
                    Err(TrySendError::Disconnected(_)) => break,
                    Err(TrySendError::Full(job)) => barrier = job,
                }
                if start.elapsed() >= timeout {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        for rx in rxs {
            let remaining = timeout.saturating_sub(start.elapsed());
            let _ = rx.recv_timeout(remaining);
        }
    }

    /// Returns a cached value for `key` (single-open read, or in-memory pending
    /// write) or computes `(value, encoded_bytes)` once, returning `value`
    /// directly from memory while persisting `encoded_bytes` on sharded
    /// background writers. Returns `(value, hit)`.
    pub fn get_or_insert_with<T>(
        &self,
        key: &CacheKey,
        decode: impl Fn(&[u8]) -> Option<T>,
        convert: impl FnOnce() -> Result<(T, Vec<u8>)>,
    ) -> Result<(T, bool)> {
        let path = self.path_for(key);
        let try_pending = || -> Option<T> {
            if self.inner.pending_count.load(Ordering::Acquire) == 0 {
                return None;
            }
            let arc = self
                .inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .get(&path)
                .map(|entry| Arc::clone(&entry.bytes))?;
            decode(&arc)
        };
        let read_disk = || -> (Option<T>, bool) {
            match std::fs::read(&path) {
                Ok(bytes) => match decode(&bytes) {
                    Some(value) => (Some(value), false),
                    None => (None, true),
                },
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, false),
                Err(_) => (None, true),
            }
        };
        {
            let _looking = larp_tracy::zone!("cache: look up");
            if let Some(value) = try_pending() {
                tracing::trace!(key = %key.0.to_hex(), "cache: pending hit");
                return Ok((value, true));
            }
            if let (Some(value), _) = read_disk() {
                tracing::trace!(key = %key.0.to_hex(), "cache: hit");
                return Ok((value, true));
            }
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = try_pending() {
            return Ok((value, true));
        }
        let (found, replace) = read_disk();
        if let Some(value) = found {
            return Ok((value, true));
        }
        let (value, output) = convert()?;

        self.enqueue_write(path.clone(), key.bucket(), output, replace);
        Ok((value, false))
    }

    fn enqueue_write(&self, path: PathBuf, bucket: u8, output: Vec<u8>, replace: bool) {
        let writers = self.inner.writers.get_or_init(|| spawn_writers(&self.inner));
        if writers.is_empty() {
            return;
        }
        let sender = &writers[usize::from(bucket) % writers.len()];
        let durable = self.inner.durable.load(Ordering::Relaxed);
        let bytes: Arc<[u8]> = output.into();
        let len = bytes.len();

        if durable {
            let generation = {
                let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
                if !replace && pending.entries.contains_key(&path) {
                    return;
                }
                pending.next_generation += 1;
                let generation = pending.next_generation;
                if let Some(old) = pending.entries.insert(
                    path.clone(),
                    PendingEntry {
                        bytes: Arc::clone(&bytes),
                        generation,
                    },
                ) {
                    pending.bytes = pending.bytes - old.bytes.len() + len;
                } else {
                    pending.bytes += len;
                    self.inner.pending_count.fetch_add(1, Ordering::Release);
                }
                generation
            };
            let job = WriteJob::Entry {
                path: path.clone(),
                bucket,
                bytes,
                replace,
                generation,
            };
            if sender.send(job).is_err() {
                remove_pending(&self.inner, &path, generation);
            }
            return;
        }

        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        let old_len = match pending.entries.get(&path) {
            Some(_) if !replace => return,
            Some(old) => old.bytes.len(),
            None => 0,
        };
        if len.saturating_sub(old_len) > PENDING_BYTES.saturating_sub(pending.bytes) {
            return;
        }
        pending.next_generation += 1;
        let generation = pending.next_generation;
        let job = WriteJob::Entry {
            path: path.clone(),
            bucket,
            bytes: Arc::clone(&bytes),
            replace,
            generation,
        };
        if sender.try_send(job).is_ok() {
            if let Some(old) = pending.entries.insert(
                path,
                PendingEntry { bytes, generation },
            ) {
                pending.bytes = pending.bytes - old.bytes.len() + len;
            } else {
                pending.bytes += len;
                self.inner.pending_count.fetch_add(1, Ordering::Release);
            }
        }
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let looking = larp_tracy::zone!("cache: look up");
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        let found = path.is_file();
        drop(looking);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if path.is_file() {
            return Ok(path.clone());
        }
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let _zone = larp_tracy::zone!("cache: write");
        write_entry_raw(&self.inner, &path, key.bucket(), &output, true)?;
        Ok(path.clone())
    }
}

fn remove_pending(inner: &CacheInner, path: &Path, generation: u64) {
    let mut state = inner.pending.lock().unwrap_or_else(|e| e.into_inner());
    if state
        .entries
        .get(path)
        .is_some_and(|entry| entry.generation == generation)
        && let Some(removed) = state.entries.remove(path)
    {
        state.bytes -= removed.bytes.len();
        inner.pending_count.fetch_sub(1, Ordering::Release);
    }
}

// Only the cache owns the senders. Dropping its last handle disconnects the
// channels and leaves workers to drain any accepted jobs without joining.
fn spawn_writers(inner: &Arc<CacheInner>) -> Vec<SyncSender<WriteJob>> {
    let mut senders = Vec::with_capacity(WRITER_COUNT);
    for shard in 0..WRITER_COUNT {
        let (sender, rx) = sync_channel(WRITER_QUEUE_CAP);
        let inner = Arc::clone(inner);
        let spawned = std::thread::Builder::new()
            .name(format!("neovi-shader-cache-{shard}"))
            .spawn(move || {
                for job in rx {
                    match job {
                        WriteJob::Entry {
                            path,
                            bucket,
                            bytes,
                            replace,
                            generation,
                        } => {
                            if let Err(e) = write_entry(&inner, &path, bucket, &bytes, replace) {
                                tracing::warn!(
                                    error = %e,
                                    path = %path.display(),
                                    "cache: background write failed"
                                );
                            }
                            remove_pending(&inner, &path, generation);
                        }
                        WriteJob::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            });
        if spawned.is_ok() {
            senders.push(sender);
        }
    }
    senders
}

fn write_entry(
    inner: &CacheInner,
    path: &Path,
    bucket: u8,
    output: &[u8],
    replace: bool,
) -> Result<()> {
    if !replace && is_usable(path) {
        return Ok(());
    }
    write_entry_raw(inner, path, bucket, output, replace)
}

fn write_entry_raw(
    inner: &CacheInner,
    path: &Path,
    bucket: u8,
    output: &[u8],
    replace: bool,
) -> Result<()> {
    let dir = path.parent().expect("hashed path has a parent");
    inner.ensure_bucket_dir(bucket, dir)?;
    // Write-then-rename so readers never see partial output. A stale `.tmp-*`
    // leftover from a previously crashed process must not poison the write:
    // retry with a fresh name on AlreadyExists.
    let mut retried_dir = false;
    let tmp;
    let mut file = loop {
        let candidate = tempfile_in(dir);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                tmp = candidate;
                break file;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !retried_dir => {
                retried_dir = true;
                inner.created_buckets[usize::from(bucket)].store(false, Ordering::Release);
                inner.ensure_bucket_dir(bucket, dir)?;
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    };
    let written = file.write_all(output);
    drop(file);
    let published = written.and_then(|()| std::fs::rename(&tmp, path));
    if published.is_err() {
        let _ = std::fs::remove_file(&tmp);
        if !replace && is_usable(path) {
            return Ok(());
        }
    }
    published?;
    Ok(())
}

/// Whether `path` holds usable cache output: an existing non-empty file.
fn is_usable(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

type FlightMap = HashMap<PathBuf, Arc<Mutex<()>>>;

fn flights() -> &'static Mutex<FlightMap> {
    static FLIGHTS: OnceLock<Mutex<FlightMap>> = OnceLock::new();
    FLIGHTS.get_or_init(Mutex::default)
}

struct Flight<'a> {
    path: &'a Path,
    lock: Option<Arc<Mutex<()>>>,
}

impl<'a> Flight<'a> {
    fn new(path: &'a Path) -> Self {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        let lock = match active.get(path) {
            Some(lock) => Arc::clone(lock),
            None => Arc::clone(active.entry(path.to_path_buf()).or_default()),
        };
        Self {
            path,
            lock: Some(lock),
        }
    }

    fn lock(&self) -> &Mutex<()> {
        self.lock.as_deref().expect("live flight")
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        drop(self.lock.take());
        if active
            .get(self.path)
            .is_some_and(|lock| Arc::strong_count(lock) == 1)
        {
            active.remove(self.path);
        }
    }
}

fn tempfile_in(dir: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Converter;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// Reverses its input, counting the runs; fails on an empty input.
    struct Reverse {
        id: &'static str,
        version: u32,
        runs: AtomicUsize,
    }

    impl Reverse {
        fn new(id: &'static str, version: u32) -> Self {
            Reverse {
                id,
                version,
                runs: AtomicUsize::new(0),
            }
        }

        fn runs(&self) -> usize {
            self.runs.load(Ordering::Relaxed)
        }
    }

    impl Converter for Reverse {
        fn id(&self) -> &'static str {
            self.id
        }

        fn version(&self) -> u32 {
            self.version
        }

        fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
            self.runs.fetch_add(1, Ordering::Relaxed);
            anyhow::ensure!(!input.is_empty(), "nothing to reverse");
            Ok(input.iter().rev().copied().collect())
        }
    }

    struct KeyHelper;
    impl Converter for KeyHelper {
        fn id(&self) -> &'static str {
            "helper"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
            unreachable!()
        }
    }

    /// A fresh cache root outside the source tree, removed when dropped.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("larp-cache-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Every file below `dir`, relative to it.
    fn files(dir: &Path) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let mut pending = vec![dir.to_path_buf()];
        while let Some(next) = pending.pop() {
            for entry in std::fs::read_dir(&next).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else {
                    found.push(path.strip_prefix(dir).unwrap().to_path_buf());
                }
            }
        }
        found
    }

    #[test]
    fn the_key_depends_on_the_converter_its_version_and_the_input() {
        let key = CacheKey::new(&Reverse::new("a", 1), b"input");
        assert_eq!(key, CacheKey::new(&Reverse::new("a", 1), b"input"));
        assert_ne!(key, CacheKey::new(&Reverse::new("b", 1), b"input"));
        assert_ne!(key, CacheKey::new(&Reverse::new("a", 2), b"input"));
        assert_ne!(key, CacheKey::new(&Reverse::new("a", 1), b"inpu"));
        assert_ne!(
            CacheKey::new(&Reverse::new("ab", 1), b""),
            CacheKey::new(&Reverse::new("a", 1), b"b")
        );
        assert_eq!(key.to_hex().len(), 64);
        assert_eq!(format!("{:02x}", key.bucket()), &key.to_hex()[..2]);
    }

    #[test]
    fn cache_key_from_parts_matches_concat_exact() {
        let build = [0xA5u8; 32];
        let wave = [1u8];
        let diag = [0u8];
        let rules = [0x5Au8; 32];
        let container = b"DXBC-some-synthetic-shader-payload-0123456789";
        let concat = [&build[..], &wave[..], &diag[..], &rules[..], &container[..]].concat();
        assert_eq!(
            CacheKey::from_parts(&KeyHelper, &[&build, &wave, &diag, &rules, container]),
            CacheKey::new(&KeyHelper, &concat)
        );
        assert_eq!(
            CacheKey::from_parts(&KeyHelper, &[b"", b"abc", b"", b"def"]),
            CacheKey::new(&KeyHelper, b"abcdef")
        );
    }

    #[test]
    fn an_output_is_stored_under_its_key_and_converted_once() {
        let scratch = Scratch::new("once");
        let cache = Cache::open(&scratch.0).unwrap();
        let reverse = Reverse::new("reverse", 1);

        let path = cache.get_or_convert(&reverse, b"abc").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"cba");
        let hex = CacheKey::new(&reverse, b"abc").to_hex();
        assert_eq!(path, scratch.0.join(&hex[..2]).join(&hex[2..]));
        assert_eq!(path, cache.path_for(&CacheKey::new(&reverse, b"abc")));

        assert_eq!(cache.get_or_convert(&reverse, b"abc").unwrap(), path);
        assert_eq!(reverse.runs(), 1, "the second call is a hit");

        let other = cache.get_or_convert(&reverse, b"abd").unwrap();
        assert_ne!(other, path);
        assert_eq!(std::fs::read(&other).unwrap(), b"dba");
        let newer = Reverse::new("reverse", 2);
        assert_ne!(cache.get_or_convert(&newer, b"abc").unwrap(), path);
        assert_eq!(newer.runs(), 1);
        assert_eq!(
            files(&scratch.0).len(),
            3,
            "outputs only, no temporary files"
        );
    }

    #[test]
    fn a_failed_conversion_stores_nothing_and_is_tried_again() {
        let scratch = Scratch::new("failed");
        let cache = Cache::open(&scratch.0).unwrap();
        let reverse = Reverse::new("reverse", 7);

        let error = cache.get_or_convert(&reverse, b"").unwrap_err();
        assert_eq!(
            format!("{error:#}"),
            "converter reverse v7: nothing to reverse"
        );
        assert!(cache.get_or_convert(&reverse, b"").is_err());
        assert_eq!(reverse.runs(), 2);
        assert_eq!(files(&scratch.0), Vec::<PathBuf>::new());
    }

    #[test]
    fn an_empty_output_is_a_hit_too() {
        struct Nothing(AtomicUsize);
        impl Converter for Nothing {
            fn id(&self) -> &'static str {
                "nothing"
            }
            fn version(&self) -> u32 {
                0
            }
            fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(Vec::new())
            }
        }
        let scratch = Scratch::new("empty");
        let cache = Cache::open(&scratch.0).unwrap();
        let nothing = Nothing(AtomicUsize::new(0));
        let path = cache.get_or_convert(&nothing, b"x").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"");
        assert_eq!(cache.get_or_convert(&nothing, b"x").unwrap(), path);
        assert_eq!(nothing.0.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn threads_converting_the_same_input_all_get_the_whole_output() {
        let scratch = Scratch::new("threads");
        let cache = Cache::open(&scratch.0).unwrap();
        let reverse = Reverse::new("reverse", 1);
        let input: Vec<_> = (0..=255u8).cycle().take(1 << 16).collect();
        let expected: Vec<_> = input.iter().rev().copied().collect();
        let start = std::sync::Barrier::new(8);

        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    let path = cache.get_or_convert(&reverse, &input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), expected);
                });
            }
        });
        assert_eq!(files(&scratch.0).len(), 1);
    }

    #[test]
    fn get_or_insert_with_returns_in_memory_and_flushes_to_disk() {
        let scratch = Scratch::new("insert");
        let cache = Cache::open(&scratch.0).unwrap();
        cache.set_durable(true);
        let calls = AtomicUsize::new(0);
        let key = CacheKey::from_parts(&KeyHelper, &[b"part-a", b"part-b"]);

        let (val, hit) = cache
            .get_or_insert_with(
                &key,
                |b| std::str::from_utf8(b).ok().map(str::to_owned),
                || {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(("decoded-in-memory".to_owned(), b"decoded-in-memory".to_vec()))
                },
            )
            .unwrap();
        assert!(!hit);
        assert_eq!(val, "decoded-in-memory");
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let (val2, hit2) = cache
            .get_or_insert_with(
                &key,
                |b| std::str::from_utf8(b).ok().map(str::to_owned),
                || -> Result<(String, Vec<u8>)> { panic!("must not re-run convert on hit") },
            )
            .unwrap();
        assert!(hit2);
        assert_eq!(val2, "decoded-in-memory");

        cache.flush_all();
        assert_eq!(cache.inner.pending.lock().unwrap().bytes, 0);
        assert_eq!(cache.inner.pending_count.load(Ordering::Acquire), 0);
        let path = cache.path_for(&key);
        assert_eq!(std::fs::read(&path).unwrap(), b"decoded-in-memory");

        let reopened = Cache::open(&scratch.0).unwrap();
        let (val3, hit3) = reopened
            .get_or_insert_with(
                &key,
                |b| std::str::from_utf8(b).ok().map(str::to_owned),
                || -> Result<(String, Vec<u8>)> { panic!("must hit disk after flush") },
            )
            .unwrap();
        assert!(hit3);
        assert_eq!(val3, "decoded-in-memory");

        let (val4, hit4) = reopened
            .get_or_insert_with(
                &key,
                |b| (b != b"decoded-in-memory").then(|| String::from_utf8(b.to_vec()).unwrap()),
                || Ok(("v2-updated".to_owned(), b"v2-updated".to_vec())),
            )
            .unwrap();
        assert!(!hit4);
        assert_eq!(val4, "v2-updated");
        reopened.flush_all();
        assert_eq!(std::fs::read(&path).unwrap(), b"v2-updated");
    }

    #[test]
    fn stalled_writer_bounds_admission_flush_and_last_owner_drop() {
        let scratch = Scratch::new("stalled");
        let cache = Cache::open(&scratch.0).unwrap();
        let (sender, receiver) = sync_channel(1);
        assert!(cache.inner.writers.set(vec![sender]).is_ok());
        cache.enqueue_write("held".into(), 0, vec![1; 16], false);
        std::thread::scope(|scope| {
            for i in 0..16 {
                let c = &cache;
                scope.spawn(move || c.enqueue_write(i.to_string().into(), 0, vec![2; 32], false));
            }
        });
        let state = cache.inner.pending.lock().unwrap();
        assert_eq!((state.entries.len(), state.bytes), (1, 16));
        drop(state);
        cache.flush_for(Duration::ZERO);
        let held = receiver.try_recv().unwrap();
        // Queue space is now available but not enough byte budget.
        cache.enqueue_write("excess".into(), 0, vec![0; PENDING_BYTES], false);
        assert_eq!(cache.inner.pending.lock().unwrap().bytes, 16);
        cache.flush_for(Duration::ZERO);
        drop(cache);
        let WriteJob::Flush(ack) = receiver.try_recv().unwrap() else {
            panic!("expected barrier");
        };
        assert!(ack.send(()).is_err(), "flush must have stopped waiting");
        assert!(receiver.recv().is_err());
        drop(held);
    }

    #[test]
    fn persistence_failure_does_not_discard_successful_conversion() {
        let scratch = Scratch::new("persist-fail");
        let cache = Cache::open(&scratch.0).unwrap();
        let key = CacheKey::new(&KeyHelper, b"blocked");
        let path = cache.path_for(&key);
        std::fs::write(path.parent().unwrap(), b"not a directory").unwrap();
        let result = cache
            .get_or_insert_with(&key, |_| None, || Ok((42, vec![1])))
            .unwrap();
        assert_eq!(result, (42, false));
        cache.flush_all();
        assert_eq!(cache.inner.pending.lock().unwrap().bytes, 0);
        assert_eq!(cache.inner.pending_count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_cache_inside_the_source_tree_is_refused_and_not_created() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("larp-cache-test-refused");
        assert!(Cache::open(&root).is_err());
        assert!(!root.exists());
    }
}
