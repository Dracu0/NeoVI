//! Versions for event textures whose only writer is this drain. A version
//! owns every byte used to produce the resident subresources. The Arc is a
//! generation token, never an address supplied by the guest.

use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::{Mutex, Weak};

use super::{Arc, AtomicU64, Hosted, Late, MIP_HANDLE, OnceLock, Relaxed, Shape, UploadCut};

const LIMIT: u64 = 64 << 20;
static HELD: AtomicU64 = AtomicU64::new(0);
static SAVED: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static REPAIRED: AtomicU64 = AtomicU64::new(0);
static PRESSURE_EPOCH: AtomicU64 = AtomicU64::new(0);
static HELD_HOSTS: Mutex<Vec<Weak<Hosted>>> = Mutex::new(Vec::new());

fn pressured() -> bool {
    crate::cardmem::under_pressure() || crate::heaps::low_ram()
}

fn register_host(host: &Arc<Hosted>) {
    let mut hosts = HELD_HOSTS.lock().unwrap_or_else(|e| e.into_inner());
    if hosts.len() == hosts.capacity() {
        hosts.retain(|w| w.strong_count() > 0);
    }
    hosts.push(Arc::downgrade(host));
}

fn trim_under_pressure() {
    if HELD.load(Relaxed) == 0 {
        return;
    }
    PRESSURE_EPOCH.fetch_add(1, Release);
    let weak_hosts = {
        let mut hosts = HELD_HOSTS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *hosts)
    };
    let mut dropped = Vec::new();
    for weak in weak_hosts {
        let Some(host) = weak.upgrade() else { continue };
        let prev = host.version.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(prev) = prev {
            dropped.push(prev);
        }
    }
    // Drop `Arc<Version>` values strictly outside both `HELD_HOSTS` and `Hosted::version`.
    drop(dropped);
}

pub(super) struct Version {
    address: u64,
    shape: Arc<Shape>,
    tiled: Box<[u8]>,
}

impl Drop for Version {
    fn drop(&mut self) {
        HELD.fetch_sub(self.tiled.len() as u64, Relaxed);
    }
}

pub(super) struct Prepared {
    pub(super) cut: UploadCut,
    version: Option<Arc<Version>>,
    deferred: bool,
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_EXACT_REFILLS").is_ok_and(|v| v == "1"))
}

impl Prepared {
    pub(super) fn new(late: &Late, cut: UploadCut, tiled: &[u8]) -> Option<Self> {
        let mut next = Self { cut, version: None, deferred: false };
        let len = tiled.len() as u64;
        // Admit repeated placements only. Mip handles can be written by
        // other GPU copies. Never assume holes in the thread scratch are zero.
        if enabled() {
            if pressured() {
                trim_under_pressure();
            } else if late.hosted.kind != MIP_HANDLE && late.hosted.ready()
                && (4096..=(8 << 20)).contains(&len)
                && late.shape.runs.as_slice() == [(0, len)]
            {
                let previous = late.hosted.version.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Some(old) = previous
                    && old.address == late.address && Arc::ptr_eq(&old.shape, &late.shape)
                    && old.tiled.as_ref() == tiled
                {
                    next.version = Some(old);
                    next.deferred = true;
                    return Some(next);
                }
                if HELD.fetch_update(Relaxed, Relaxed, |n| (n + len <= LIMIT).then_some(n + len)).is_ok() {
                    next.version = Some(Arc::new(Version {
                        shape: late.shape.clone(), address: late.address, tiled: tiled.into(),
                    }));
                }
            }
        }
        let f = late.shape.footprints.get()?.as_ref()?;
        crate::texture::detile_into(&late.shape.layout, tiled, next.cut.data, &f.parts).then_some(next)
    }

    // Called under host submission ordering, never worker completion
    // ordering. A pending A -> B -> A must still restore A. The reserved
    // upload cut remains mapped and exclusively ours until this decision.
    pub(super) fn submit(self, late: &Late) -> Option<(UploadCut, usize)> {
        if !enabled() { return Some((self.cut, 0)); }
        let Self { cut, version, deferred } = self;
        let is_pressured = pressured();
        let epoch = PRESSURE_EPOCH.load(Acquire);
        let mut resident = late.hosted.version.lock().unwrap_or_else(|e| e.into_inner());
        if deferred {
            let old = version.as_ref().expect("deferred texture version");
            let f = late.shape.footprints.get().and_then(Option::as_ref).expect("prepared footprints");
            if resident.as_ref().is_some_and(|v| Arc::ptr_eq(v, old)) && late.hosted.ready() {
                SAVED.fetch_add(f.total, Relaxed);
                HITS.fetch_add(1, Relaxed);
                let prev = is_pressured.then(|| resident.take()).flatten();
                drop(resident);
                drop(prev);
                drop(version);
                drop(cut);
                if is_pressured {
                    trim_under_pressure();
                }
                return None;
            }
            // This shape and byte sequence already detiled successfully.
            // An intervening event changed the destination, so replay it.
            if !crate::texture::detile_into(&late.shape.layout, &old.tiled, cut.data, &f.parts) {
                crate::host::fail(format_args!("failed to restore an earlier placed texture version"));
            }
            REPAIRED.fetch_add(1, Relaxed);
        }
        // A single-slice layout places the coarser mip chain at
        // the beginning. bytes_from includes the entire shared tail tile.
        // For other layouts it returns the whole allocation.
        let mut prefix = 0;
        static DIRTY: OnceLock<bool> = OnceLock::new();
        if *DIRTY.get_or_init(|| crate::optimization("LARP_DIRTY_MIPS"))
            && let (Some(before), Some(after)) = (&*resident, &version)
            && before.address == after.address && Arc::ptr_eq(&before.shape, &after.shape)
            && after.shape.levels > 1
        {
            for (a, b) in before.tiled.chunks(4096).zip(after.tiled.chunks(4096)) {
                if a != b { break; }
                prefix += a.len();
            }
        }
        let (store, discarded) = if !is_pressured && epoch == PRESSURE_EPOCH.load(Acquire) {
            (version, None)
        } else {
            (None, version)
        };
        let was_none = resident.is_none();
        let has_next = store.is_some();
        let prev = std::mem::replace(&mut *resident, store);
        drop(resident);
        drop(prev);
        drop(discarded);
        if has_next {
            if was_none {
                register_host(&late.hosted);
            }
            if pressured() || epoch != PRESSURE_EPOCH.load(Acquire) {
                trim_under_pressure();
            }
        } else if is_pressured {
            trim_under_pressure();
        }
        Some((cut, prefix))
    }
}

pub(crate) fn counters() -> [u64; 4] {
    [HELD.load(Relaxed), HITS.load(Relaxed), SAVED.load(Relaxed), REPAIRED.load(Relaxed)]
}
