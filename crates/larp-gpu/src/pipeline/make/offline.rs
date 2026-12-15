//! Offline pipeline preparation (`larp prepare-shaders --prepare-mode
//! balanced|full`): the title's listed pipelines made through the run's own
//! path, so that their blobs are the ones a run reads.
//!
//! A run makes the pipelines of `created-pipelines.bin` at its start
//! ([`super::listed`]) and holds the title until they are made
//! ([`super::wait_until_all_made`]): on a cold cache, 10 to 15 minutes. The
//! preparation's older pipeline check made its pipelines with a root
//! signature and stub stages of its own, whose blobs no run reads. Here each
//! listed pipeline is described exactly as [`super::Pending::make`] describes
//! it (the same translation, root signature and graphics state, so the same
//! blob name, `super::super::blobs::name`), and made unless its blob is on
//! disk already: the run that follows passes it over.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Pending, TIER_DRAWN, forget_described, needed_at_start, preload_no_depth_mode};

/// Which of the listed pipelines [`prepare_listed`] makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrepareScope {
    /// Those a run holds the title for at its start
    /// (`LARP_STARTUP_HOLD=needed`, [`needed_at_start`]): compute, drawn
    /// in an earlier run, and those its preload keeps.
    Needed,
    /// Every listed pipeline and the quad mask variants a run makes with
    /// them.
    All,
}

/// What [`prepare_listed`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prepared {
    /// Listed pipelines, with their quad mask variants.
    pub listed: u64,
    /// Of those, the ones the scope chose (and the limit kept).
    pub chosen: u64,
    /// Passed over: their blob was on disk already.
    pub on_disk: u64,
    /// Compiled now, their blob written.
    pub made: u64,
    /// Created from a blob on disk (one whose name was not known before it
    /// was described as a pipeline).
    pub loaded: u64,
    /// Not made: the host refused them or the translation failed.
    pub failed: u64,
    /// Left out by the run as well (`LARP_SKIP_PIPELINES`, the AMD glass prepass).
    pub left_out: u64,
    /// Wall time, ms.
    pub ms: u64,
}

/// What one pipeline came to ([`Pending::prepare_offline`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    OnDisk,
    Created,
    Failed,
}

impl Pending {
    /// As [`Pending::make`] for a pipeline nothing asked for (`warming`),
    /// but nothing is kept: its blob on disk is all that is wanted.
    fn prepare_offline(&self) -> Outcome {
        let compute = self.computes();
        let expected = if compute { None } else { super::super::manifest::expected(&self.key) };
        let decision = super::super::manifest::warm_decision(
            super::super::manifest::mode(),
            true,
            expected.is_some(),
            expected.as_deref().is_some_and(super::super::blobs::on_disk),
        );
        if decision == super::super::manifest::Warm::Skip {
            super::super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
            return Outcome::OnDisk;
        }
        forget_described();
        let (made, passed) = super::super::blobs::unless_on_disk(true, || self.host_pipeline());
        let name = super::super::blobs::take_last_name();
        let checked = match (decision, expected.as_deref()) {
            (super::super::manifest::Warm::Verify, Some(expected)) => {
                super::super::manifest::verified(&self.key, expected, name.as_deref())
            }
            _ => true,
        };
        if !compute && (made.is_some() || passed) {
            super::super::manifest::note(&self.key, name, super::super::samplers::take_run_own());
        } else if !checked {
            super::super::manifest::forget(&self.key);
        }
        match (made, passed) {
            (_, true) => Outcome::OnDisk,
            // Released here: a blob is what was wanted.
            (Some(_), false) => Outcome::Created,
            (None, false) => Outcome::Failed,
        }
    }

    /// Whether a run leaves it out too, so it is not tried here.
    fn left_out(&self) -> bool {
        self.shaders.is_empty()
            || super::super::skipped_shader(&self.shaders).is_some()
            || self.shaders.iter().any(|s| super::left_out_on_amd(&s.hash))
            || super::super::is_dof_noop_shaders(&self.shaders, self.graphics.as_deref())
    }
}

/// The order the pipelines are made in: compute first (a run waits for every
/// one), then those drawn before, then the rest as listed.
fn order(p: &Pending) -> u8 {
    if p.computes() {
        0
    } else if p.preload_tier() == TIER_DRAWN {
        1
    } else {
        2
    }
}

/// At most `limit` of `all`, spread evenly over it in its order: a sample
/// of every kind (`LARP_PREPARE_PIPELINE_LIMIT`, to check a cache's names).
fn sampled<T>(all: Vec<T>, limit: usize) -> Vec<T> {
    if limit >= all.len() {
        return all;
    }
    if limit == 0 {
        return Vec::new();
    }
    let len = all.len();
    let mut next = 0;
    all.into_iter()
        .enumerate()
        .filter_map(|(i, p)| {
            (next < limit && i == next * len / limit).then(|| {
                next += 1;
                p
            })
        })
        .collect()
}

/// Which of `p` the scope chooses ([`PrepareScope`]).
fn chosen(scope: PrepareScope, p: &Pending) -> bool {
    match scope {
        PrepareScope::All => true,
        PrepareScope::Needed => needed_at_start(p.computes(), p.preload_tier(), preload_no_depth_mode()),
    }
}

/// Makes the pipelines of the title's list (`created-pipelines.bin` beside
/// the blobs), of `scope`, at most `limit` of them, on `threads` workers,
/// for their blobs: those with a blob on disk already are passed over.
/// `progress` is told the pipelines done and their total now and then.
/// `None` without a pipeline cache folder, a host device or a list.
///
/// Call it after the shaders are translated (`prepare-shaders`), with the
/// shader and pipeline caches of the run (`d3d12x::use_shader_cache`).
pub fn prepare_listed(
    scope: PrepareScope,
    threads: usize,
    limit: Option<usize>,
    progress: &(dyn Fn(u64, u64) + Sync),
) -> Option<Prepared> {
    let began = Instant::now();
    let dir = super::super::blobs::dir()?;
    crate::host::offline_host()?;
    crate::descriptor::host::probe_view_limit();
    super::super::blobs::preparing();
    super::super::manifest::load();
    let with_variant = super::super::created::quads();
    let drawn = super::super::created::drawn();
    let mut keys = HashSet::new();
    let mut all: Vec<Arc<Pending>> = Vec::new();
    let read = super::super::created::read_listed_with(dir, &with_variant, |pending| {
        let p = Arc::new(pending);
        if keys.insert(p.key.clone()) {
            if drawn.contains(p.key()) {
                p.mark_preload_drawn();
            }
            all.push(Arc::clone(&p));
        }
        p
    });
    let target_sets = match read {
        Ok(read) => read.target_sets,
        Err(e) => {
            tracing::warn!(error = %e, "pipelines: the listed creations could not be read, none prepared");
            return None;
        }
    };
    if all.is_empty() {
        return None;
    }
    if !target_sets.is_empty() {
        let variants: Vec<Arc<Pending>> = all
            .iter()
            .filter(|p| p.graphics.as_deref().is_some_and(|g| target_sets.contains(&g.target_set())))
            .map(|p| Arc::new(Pending::quad_of(p)))
            .collect();
        for q in variants {
            if keys.insert(q.key.clone()) {
                if drawn.contains(q.key()) {
                    q.mark_preload_drawn();
                }
                all.push(q);
            }
        }
    }
    drop(keys);
    let listed = all.len() as u64;
    let mut left_out = 0;
    let mut chosen_ones: Vec<Arc<Pending>> = all
        .into_iter()
        .filter(|p| chosen(scope, p))
        .filter(|p| {
            let out = p.left_out();
            left_out += u64::from(out);
            !out
        })
        .collect();
    chosen_ones.sort_by_key(|p| order(p));
    if let Some(limit) = limit {
        chosen_ones = sampled(chosen_ones, limit);
    }
    let total = chosen_ones.len() as u64;
    tracing::info!(
        ?scope,
        listed,
        chosen = total,
        left_out,
        threads,
        "pipelines: preparing the listed pipelines' blobs offline"
    );
    let made_before = super::super::blobs::MADE.load(Ordering::Relaxed);
    let loaded_before = super::super::blobs::LOADED.load(Ordering::Relaxed);
    let next = AtomicUsize::new(0);
    let counts = [const { AtomicU64::new(0) }; 3];
    let done = AtomicU64::new(0);
    let reported = Mutex::new(0u64);
    let report = |d: u64| {
        let mut last = reported.lock().unwrap_or_else(|e| e.into_inner());
        if d > *last {
            *last = d;
            progress(d, total);
        }
    };
    let threads = threads.max(1);
    std::thread::scope(|s| {
        for worker in 0..threads {
            let (next, counts, done, report, chosen_ones) = (&next, &counts, &done, &report, &chosen_ones);
            let spawned = super::super::worker_builder()
                .name(format!("larp-prepare-pipelines-{worker}"))
                .spawn_scoped(s, move || {
                    super::super::blobs::waits_for_room();
                    loop {
                        // Fewer workers while memory is short, as the run's;
                        // one waiting for room leaves once the list is done.
                        while worker > 0 && worker >= super::super::compile_slots(threads) {
                            if next.load(Ordering::Relaxed) >= chosen_ones.len() {
                                return;
                            }
                            std::thread::sleep(Duration::from_millis(100));
                        }
                        let Some(p) = chosen_ones.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.prepare_offline()))
                            .unwrap_or_else(|panic| {
                                let _ = super::super::blobs::unless_on_disk(false, || ());
                                forget_described();
                                let message = panic
                                    .downcast_ref::<String>()
                                    .map(String::as_str)
                                    .or_else(|| panic.downcast_ref::<&'static str>().copied())
                                    .unwrap_or("non-string panic");
                                tracing::error!(key = %p.key, panic = message, "pipelines: preparing one panicked");
                                Outcome::Failed
                            });
                        counts[outcome as usize].fetch_add(1, Ordering::Relaxed);
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if d.is_multiple_of(256) || d == total {
                            report(d);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, worker, "pipelines: a preparing worker could not start");
            }
        }
    });
    // Before the counts: every blob made is on disk, and every shader
    // translated meanwhile (quad mask variants, shaders the scan did not
    // find) is in the shader cache.
    super::super::blobs::end();
    crate::shader_cache::flush_all();
    match super::super::manifest::flush_unless_foreign() {
        Some(Ok(entries)) => tracing::info!(entries, "pipeline warm manifest: saved for the next start"),
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline warm manifest: not saved"),
        None => {}
    }
    let created = counts[Outcome::Created as usize].load(Ordering::Relaxed);
    let made = super::super::blobs::MADE.load(Ordering::Relaxed) - made_before;
    let prepared = Prepared {
        listed,
        chosen: total,
        on_disk: counts[Outcome::OnDisk as usize].load(Ordering::Relaxed),
        made: made.min(created),
        loaded: (super::super::blobs::LOADED.load(Ordering::Relaxed) - loaded_before).min(created),
        failed: counts[Outcome::Failed as usize].load(Ordering::Relaxed),
        left_out,
        ms: began.elapsed().as_millis() as u64,
    };
    tracing::info!(?prepared, "pipelines: the listed pipelines' blobs are prepared");
    Some(prepared)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outcomes_index_their_counts() {
        assert_eq!(Outcome::OnDisk as usize, 0);
        assert_eq!(Outcome::Created as usize, 1);
        assert_eq!(Outcome::Failed as usize, 2);
    }

    fn pending(shaders: &[(&'static str, &str)]) -> Pending {
        Pending::new(
            shaders.iter().map(|&(stage, name)| super::super::super::shader(stage, name.as_bytes())).collect(),
            None,
        )
    }

    #[test]
    fn compute_goes_first_then_the_drawn_then_the_rest() {
        let compute = pending(&[("compute", "cs")]);
        let drawn = pending(&[("vertex", "vs"), ("pixel", "ps")]);
        drawn.mark_preload_drawn();
        let other = pending(&[("vertex", "vs2"), ("pixel", "ps2")]);
        let mut all = [&other, &drawn, &compute];
        all.sort_by_key(|p| order(p));
        assert_eq!(all.map(|p| p.key().to_owned()), [&compute, &drawn, &other].map(|p| p.key().to_owned()));
    }

    #[test]
    fn the_needed_scope_takes_compute_and_drawn_and_all_takes_every_one() {
        let compute = pending(&[("compute", "cs")]);
        let drawn = pending(&[("vertex", "vs"), ("pixel", "ps")]);
        drawn.mark_preload_drawn();
        for p in [&compute, &drawn] {
            assert!(chosen(PrepareScope::Needed, p));
            assert!(chosen(PrepareScope::All, p));
        }
        // Without a graphics state it is of no preload tier: needed only if
        // the preload keeps that tier, which it never does for none.
        let other = pending(&[("vertex", "vs2"), ("pixel", "ps2")]);
        assert_eq!(
            chosen(PrepareScope::Needed, &other),
            needed_at_start(false, other.preload_tier(), preload_no_depth_mode())
        );
        assert!(chosen(PrepareScope::All, &other));
    }

    #[test]
    fn a_limit_samples_evenly_and_keeps_the_order() {
        let all: Vec<usize> = (0..10).collect();
        assert_eq!(sampled(all.clone(), 20), all);
        assert_eq!(sampled(all.clone(), 10), all);
        assert_eq!(sampled(all.clone(), 0), Vec::<usize>::new());
        assert_eq!(sampled(all.clone(), 5), [0, 2, 4, 6, 8]);
        assert_eq!(sampled(all.clone(), 3), [0, 3, 6]);
        assert_eq!(sampled(all, 1), [0]);
    }

    #[test]
    fn a_pipeline_without_shaders_is_left_out() {
        assert!(pending(&[]).left_out());
        assert!(!pending(&[("compute", "cs")]).left_out());
    }
}
