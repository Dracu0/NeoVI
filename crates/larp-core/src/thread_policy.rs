//! SMT-aware thread priority and soft CPU-set policy (`LARP_SMT_POLICY`).
//!
//! Reduces critical-path `READY` wait and SMT sibling IPC loss during the render
//! half by separating serial frame-critical threads (`PHASES`, `RENDER`) from
//! background helper threads.
//!
//! - Wired callers in this branch:
//!   - `PHASES` and `RENDER`: apply the policy when the thread enters its role.
//!     Restore the previous owner before another thread takes the role.
//!   - Background helpers use [`apply_background_thread`].
//!   - Audio threads use a dedicated policy for decode and mixing.
//! - Uses `SetThreadSelectedCpuSets` (Windows CPU-set placement constraints
//!   subject to process/thread hard affinity, existing CPU-set restrictions, core
//!   parking, and system reservation rules — NEVER calls `SetThreadAffinityMask`).
//! - Builds one canonical hardware partition from validated topology + initial
//!   process hard affinity mask (ignoring transient startup parking), intersects
//!   live assignments with current process affinity, thread hard affinity,
//!   existing explicit/process-default CPU sets, and unparked non-reserved CPU-set
//!   availability, and saves/restores any prior explicit thread CPU-set selection.
//! - The render and background policy defaults to `Prio` (priority tiering only).
//!   Use `LARP_SMT_POLICY=0` to disable that policy.

use std::cmp::Reverse;
use std::marker::PhantomData;
#[cfg(windows)]
use std::sync::Mutex;
use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, Ordering};

/// Minimum physical cores required before applying CPU-set partitioning.
pub const MIN_PHYSICAL_CORES: usize = 6;

/// Minimum x64 record sizes for Windows topology APIs.
const LPI_HEADER_SIZE: usize = 8;
const LPI_CORE_MIN_SIZE: usize = 48;
const LPI_CACHE_MIN_SIZE: usize = 56;
const CPUSET_INFO_MIN_SIZE: usize = 32;

const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_CACHE: u32 = 2;
const CPUSET_TYPE_INFO: u32 = 0;

/// Compile-time ABI proof that byte offsets match `windows-sys` x64 layouts.
#[cfg(windows)]
const _: () = {
    use std::mem::{offset_of, size_of};
    use windows_sys::Win32::System::SystemInformation::{
        CACHE_RELATIONSHIP, GROUP_AFFINITY, PROCESSOR_RELATIONSHIP, SYSTEM_CPU_SET_INFORMATION,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    assert!(offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Relationship) == 0);
    assert!(offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size) == 4);
    assert!(offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous) == LPI_HEADER_SIZE);
    assert!(offset_of!(PROCESSOR_RELATIONSHIP, EfficiencyClass) == 1);
    assert!(offset_of!(PROCESSOR_RELATIONSHIP, GroupCount) == 22);
    assert!(offset_of!(PROCESSOR_RELATIONSHIP, GroupMask) == 24);
    assert!(LPI_HEADER_SIZE + size_of::<PROCESSOR_RELATIONSHIP>() == LPI_CORE_MIN_SIZE);
    assert!(offset_of!(CACHE_RELATIONSHIP, Level) == 0);
    assert!(offset_of!(CACHE_RELATIONSHIP, CacheSize) == 4);
    assert!(offset_of!(CACHE_RELATIONSHIP, GroupCount) == 30);
    assert!(offset_of!(CACHE_RELATIONSHIP, Anonymous) == 32);
    assert!(LPI_HEADER_SIZE + size_of::<CACHE_RELATIONSHIP>() == LPI_CACHE_MIN_SIZE);
    assert!(size_of::<GROUP_AFFINITY>() == 16);
    assert!(size_of::<SYSTEM_CPU_SET_INFORMATION>() == CPUSET_INFO_MIN_SIZE);
};

/// Runtime mode controlled by `LARP_SMT_POLICY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmtPolicyMode {
    /// Disabled: zero priority or CPU-set changes.
    Off,
    /// Priority hints only (`ABOVE_NORMAL` for critical serial, `BELOW_NORMAL`
    /// for background helpers); never calls `SetThreadSelectedCpuSets`.
    Prio,
    /// Default when unset: engages 3-tier soft `SetThreadSelectedCpuSets`
    /// placement + priority tiering on hybrid CPUs (excluding LP-E cores),
    /// while remaining strictly `Prio` (priority-only, zero CPU-set changes)
    /// on homogeneous CPUs such as 9800X3D and 9950X3D.
    HybridAuto,
    /// Full SMT tiering: priority hints + `SetThreadSelectedCpuSets`.
    Full,
}

impl SmtPolicyMode {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Prio => "prio",
            Self::HybridAuto => "hybrid-auto",
            Self::Full => "on",
        }
    }
}

/// Parse `LARP_SMT_POLICY`. Returns `(mode, unrecognized)`.
///
/// Unset selects [`SmtPolicyMode::HybridAuto`]. Empty selects [`SmtPolicyMode::Off`].
/// Unrecognized values fall back to [`SmtPolicyMode::Off`] with `unrecognized = true`.
#[must_use]
pub fn parse_smt_policy_mode(raw: Option<&str>) -> (SmtPolicyMode, bool) {
    let Some(val) = raw else {
        return (SmtPolicyMode::HybridAuto, false);
    };
    match val.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => (SmtPolicyMode::Off, false),
        "prio" | "priority" => (SmtPolicyMode::Prio, false),
        "auto" | "hybrid" | "hybrid-auto" | "hybrid_auto" => (SmtPolicyMode::HybridAuto, false),
        "1" | "on" | "true" | "yes" | "full" => (SmtPolicyMode::Full, false),
        _ => (SmtPolicyMode::Off, true),
    }
}

/// Resolve the effective runtime scheduling mode from the configured
/// [`SmtPolicyMode`] and discovered canonical [`SmtPlan`].
///
/// Homogeneous CPUs stay strictly on [`SmtPolicyMode::Prio`] when configured
/// with [`SmtPolicyMode::HybridAuto`] so Zen 5 / X3D behavior stays identical.
#[must_use]
pub fn resolve_effective_mode(configured: SmtPolicyMode, plan: Option<&SmtPlan>) -> SmtPolicyMode {
    match configured {
        SmtPolicyMode::Off => SmtPolicyMode::Off,
        SmtPolicyMode::Prio => SmtPolicyMode::Prio,
        SmtPolicyMode::HybridAuto => match plan {
            Some(p) if p.kind == SmtTopologyKind::Hybrid => SmtPolicyMode::Full,
            _ => SmtPolicyMode::Prio,
        },
        SmtPolicyMode::Full => {
            if plan.is_some() {
                SmtPolicyMode::Full
            } else {
                SmtPolicyMode::Off
            }
        }
    }
}

/// Active `LARP_SMT_POLICY` mode, cached on first query.
pub fn mode() -> SmtPolicyMode {
    static MODE: OnceLock<SmtPolicyMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_SMT_POLICY").ok();
        let (parsed, invalid) = parse_smt_policy_mode(raw.as_deref());
        if invalid {
            tracing::warn!(
                value = raw.as_deref().unwrap_or(""),
                "thread policy: unrecognized LARP_SMT_POLICY (expected 0/off, prio, hybrid-auto, 1/on); defaulting to off"
            );
        }
        parsed
    })
}

/// Soft CPU-set execution tier on hybrid CPUs.
///
/// L3-less SoC LP-E cores (`lpe_lps`) are NEVER included in any tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridTier {
    /// Tier A (`p_lps`): `title-main`, `RENDER`, `PHASES`, `Host::submit` / `larp-frame-pacer`, `Subrender`.
    TierA,
    /// Tier B (`p_lps | ring_e_lps`): `SysDependency` job workers, descriptor writers, RT/copy helpers, title audio mix.
    TierB,
    /// Tier C (`ring_e_lps` if `>= 4`, else `p_lps | ring_e_lps`; NEVER LP-E): background compilers, dstorage, drivercache, Opus/DSP/XMA audio pools.
    TierC,
}

/// Three-tier topology classification for heterogeneous CPUs (P-cores, L3-ring
/// E-cores, and L3-less SoC LP-E cores).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridTopology {
    /// True when the CPU exposes multiple `EfficiencyClass` tiers.
    pub is_hybrid: bool,
    /// Number of physical P-cores in the primary L3 domain.
    pub p_phys_cores: usize,
    /// Primary logical processor for each physical P-core.
    pub p_primary_lps: Vec<u8>,
    /// All logical processors on P-cores (max `EfficiencyClass`).
    pub p_lps: Vec<u8>,
    /// Lower `EfficiencyClass` logical processors sharing an L3 cache mask with `p_lps`.
    pub ring_e_lps: Vec<u8>,
    /// Lower `EfficiencyClass` logical processors with NO L3 overlap with `p_lps` (SoC LP-E).
    pub lpe_lps: Vec<u8>,
    pub p_mask: u64,
    pub ring_e_mask: u64,
    pub lpe_mask: u64,
    pub p_l3_mask: u64,
}

fn lps_to_mask(lps: &[u8]) -> u64 {
    let mut mask = 0u64;
    for &lp in lps {
        if lp < 64 {
            mask |= 1u64 << lp;
        }
    }
    mask
}

fn sanitize_hardware_cores(raw_cores: &[PhysicalCore]) -> Vec<PhysicalCore> {
    let mut hw_cores: Vec<PhysicalCore> = raw_cores
        .iter()
        .filter_map(|c| {
            let mut lps: Vec<u8> = c.lps.iter().copied().filter(|&lp| lp < 64).collect();
            lps.sort_unstable();
            lps.dedup();
            if lps.is_empty() {
                None
            } else {
                Some(PhysicalCore {
                    efficiency_class: c.efficiency_class,
                    l3_domain: c.l3_domain,
                    l3_size: c.l3_size,
                    lps,
                })
            }
        })
        .collect();
    hw_cores.sort_by_key(|c| c.lps[0]);
    hw_cores
}

fn filter_core_lps_by_mask(core: &PhysicalCore, mask: u64) -> Vec<u8> {
    core.lps
        .iter()
        .copied()
        .filter(|&lp| lp < 64 && (mask & (1u64 << lp)) != 0)
        .collect()
}

impl HybridTopology {
    /// Classify hardware physical cores into P-cores, Ring E-cores (sharing L3
    /// with P-cores), and LP-E cores (no L3 overlap) BEFORE applying
    /// `process_mask`, so masking off P-cores never misclassifies E-cores as P
    /// or LP-E-only subsets as homogeneous.
    #[must_use]
    pub fn from_cores(raw_cores: &[PhysicalCore], process_mask: u64) -> Option<Self> {
        let hw_cores = sanitize_hardware_cores(raw_cores);
        if hw_cores.is_empty() {
            return None;
        }

        let hw_max_eff = hw_cores.iter().map(|c| c.efficiency_class).max()?;
        let hw_min_eff = hw_cores.iter().map(|c| c.efficiency_class).min()?;
        let hw_is_hybrid = hw_max_eff != hw_min_eff;

        if !hw_is_hybrid {
            let mut allowed_cores: Vec<PhysicalCore> = hw_cores
                .iter()
                .filter_map(|c| {
                    let lps = filter_core_lps_by_mask(c, process_mask);
                    if lps.is_empty() {
                        None
                    } else {
                        Some(PhysicalCore {
                            efficiency_class: c.efficiency_class,
                            l3_domain: c.l3_domain,
                            l3_size: c.l3_size,
                            lps,
                        })
                    }
                })
                .collect();
            if allowed_cores.is_empty() {
                return None;
            }
            allowed_cores.sort_by_key(|c| c.lps[0]);
            let p_phys_cores = allowed_cores.len();
            let p_primary_lps: Vec<u8> = allowed_cores.iter().map(|c| c.lps[0]).collect();
            let mut p_lps: Vec<u8> = allowed_cores
                .iter()
                .flat_map(|c| c.lps.iter().copied())
                .collect();
            p_lps.sort_unstable();
            let p_mask = lps_to_mask(&p_lps);
            let p_l3_mask = allowed_cores
                .iter()
                .filter(|c| c.l3_size > 0)
                .fold(0u64, |acc, c| acc | lps_to_mask(&c.lps));
            return Some(Self {
                is_hybrid: false,
                p_phys_cores,
                p_primary_lps,
                p_lps,
                ring_e_lps: Vec::new(),
                lpe_lps: Vec::new(),
                p_mask,
                ring_e_mask: 0,
                lpe_mask: 0,
                p_l3_mask,
            });
        }

        // Hardware P-cores must belong to a validated L3 domain with at least 2
        // physical P-cores (`pick_best_l3_domain` requires `l3_size > 0`), so
        // incomplete or L3-less topologies never leak unvalidated cores into Tier A.
        let hw_p_candidates: Vec<&PhysicalCore> = hw_cores
            .iter()
            .filter(|c| c.efficiency_class == hw_max_eff)
            .collect();
        let (chosen_dom, mut hw_primary_p) = pick_best_l3_domain(&hw_p_candidates, 2)?;
        hw_primary_p.sort_by_key(|c| c.lps[0]);

        let mut p_primary_lps = Vec::new();
        let mut p_lps = Vec::new();
        for c in hw_primary_p {
            let allowed = filter_core_lps_by_mask(c, process_mask);
            if !allowed.is_empty() {
                p_primary_lps.push(allowed[0]);
                p_lps.extend(allowed);
            }
        }
        p_lps.sort_unstable();
        p_lps.dedup();
        let p_phys_cores = p_primary_lps.len();

        let mut ring_e_lps = Vec::new();
        let mut lpe_lps = Vec::new();
        for c in hw_cores.iter().filter(|c| c.efficiency_class < hw_max_eff) {
            let allowed = filter_core_lps_by_mask(c, process_mask);
            if allowed.is_empty() {
                continue;
            }
            if c.l3_size > 0 && c.l3_domain == chosen_dom {
                ring_e_lps.extend(allowed);
            } else {
                lpe_lps.extend(allowed);
            }
        }
        ring_e_lps.sort_unstable();
        ring_e_lps.dedup();
        lpe_lps.sort_unstable();
        lpe_lps.dedup();

        if p_lps.is_empty() && ring_e_lps.is_empty() && lpe_lps.is_empty() {
            return None;
        }

        let p_mask = lps_to_mask(&p_lps);
        let ring_e_mask = lps_to_mask(&ring_e_lps);
        let lpe_mask = lps_to_mask(&lpe_lps);
        let p_l3_mask = p_mask | ring_e_mask;

        Some(Self {
            is_hybrid: true,
            p_phys_cores,
            p_primary_lps,
            p_lps,
            ring_e_lps,
            lpe_lps,
            p_mask,
            ring_e_mask,
            lpe_mask,
            p_l3_mask,
        })
    }

    /// Build [`HybridTopology`] directly from raw core `(efficiency_class, lp_mask)`
    /// and L3 `(cache_size, lp_mask)` descriptors.
    #[must_use]
    pub fn from_masks(
        core_entries: &[(u8, u64)],
        l3_caches: &[(u64, u64)],
        process_mask: u64,
    ) -> Option<Self> {
        let cores = build_cores_from_masks(core_entries, l3_caches)?;
        Self::from_cores(&cores, process_mask)
    }

    /// Parse raw `RelationProcessorCore` and `RelationCache` byte buffers into a
    /// [`HybridTopology`].
    #[must_use]
    pub fn from_lpi_bytes(
        core_bytes: &[u8],
        cache_bytes: &[u8],
        primary_group: u16,
        process_mask: u64,
    ) -> Option<Self> {
        let core_entries = parse_lpi_core_records(core_bytes, primary_group)?;
        let l3_caches = parse_lpi_l3_cache_records(cache_bytes, primary_group)?;
        Self::from_masks(&core_entries, &l3_caches, process_mask)
    }

    /// LP bitmask for a given hybrid execution tier. NEVER includes `lpe_mask`.
    #[must_use]
    pub fn tier_mask(&self, tier: HybridTier) -> u64 {
        let mask = match tier {
            HybridTier::TierA => self.p_mask,
            HybridTier::TierB => self.p_mask | self.ring_e_mask,
            HybridTier::TierC => {
                if self.ring_e_lps.len() >= 4 {
                    self.ring_e_mask
                } else {
                    self.p_mask | self.ring_e_mask
                }
            }
        };
        mask & !self.lpe_mask
    }

    /// Sorted LP indices for a given hybrid execution tier. NEVER includes `lpe_lps`.
    #[must_use]
    pub fn tier_lps(&self, tier: HybridTier) -> Vec<u8> {
        let mut mask = self.tier_mask(tier);
        let mut out = Vec::new();
        while mask != 0 {
            let bit = mask.trailing_zeros() as u8;
            out.push(bit);
            mask &= mask - 1;
        }
        out
    }

    /// Recommended Subrender recording worker count:
    /// - Homogeneous CPUs preserve the existing logical-count rule (`<=12 -> 5`, `<16 -> 6`, `>=16 -> 8`).
    /// - Hybrid CPUs scale from physical P-cores (`(p_phys_cores - 1).clamp(4, 8)`), leaving P-core headroom
    ///   for `RENDER`, `PHASES`, and `title-main` (e.g. `6P -> 5`, `8P -> 7`).
    #[must_use]
    pub fn recommended_subrender_workers(&self) -> usize {
        if !self.is_hybrid {
            let logical = self.p_lps.len();
            if logical <= 12 {
                5
            } else if logical < 16 {
                6
            } else {
                8
            }
        } else {
            self.p_phys_cores.saturating_sub(1).clamp(4, 8)
        }
    }
}

/// Scheduling role for a thread governed by `LARP_SMT_POLICY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadRole {
    /// Serial render-phase driver (`PHASES`: `run_phases`, `enqueueing_lists`).
    CriticalPhases,
    /// Serial GPU submit thread (`RENDER`: `Host::submit`, `submit_begin`).
    CriticalRender,
    /// Background helper (`larp-opus`, `larp-dsp`, `larp-land`, `larp-relay`,
    /// `larp-xma`, `larp-ramtrim`).
    Background,
}

/// CPU-set placement result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementOutcome {
    /// CPU set was applied cleanly.
    Applied,
    /// Canonical tier currently has no unparked/unrestricted eligible LP; retry later.
    TemporarilyIneligible,
    /// Host topology permanently does not support CPU-set partitioning (`<6` cores, flat, multi-group).
    Unsupported,
    /// Transient Win32 query or setter API failure.
    ApiError,
}

/// Saved thread CPU-set selection captured before installing a policy selection.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
enum PriorCpuSet {
    /// Thread inherited the process default (`GetThreadSelectedCpuSets` returned 0 IDs).
    Inherited,
    /// Thread previously had an explicit CPU-set selection that must be restored on relinquish.
    Explicit(Vec<u32>),
}

#[cfg_attr(not(windows), allow(dead_code))]
struct CpuSetSelection {
    prior: PriorCpuSet,
    ids: Vec<u32>,
}

/// Discovered physical core within the process primary processor group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalCore {
    /// Windows `EfficiencyClass` (higher = faster core class, e.g. P-cores > E-cores).
    pub efficiency_class: u8,
    /// L3 cache domain ID (`0..N`) grouping cores sharing an L3 / CCD.
    pub l3_domain: u8,
    /// L3 cache size in bytes (`0` when unavailable).
    pub l3_size: u64,
    /// Logical processor indices (`0..64`) on this physical core; index 0 is primary,
    /// indices `1..` are SMT siblings.
    pub lps: Vec<u8>,
}

/// Topology family chosen by [`SmtPlan::from_cores`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmtTopologyKind {
    /// Heterogeneous P+E (or Zen5 + Zen5c): critical on P-core primary threads
    /// within one L3 domain, with background on E-cores.
    Hybrid,
    /// Multi-CCD (12C/16C dual-CCD Ryzen / X3D): critical on best-L3 eligible CCD
    /// on alternating cores, with background on secondary CCDs.
    MultiCcd,
    /// Single-CCD SMT (8C/16T 9850X3D, 6C/12T): critical on primary threads of
    /// alternating cores, with background on sibling threads of the last two cores.
    SingleCcdSmt,
}

impl SmtTopologyKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::MultiCcd => "multi-ccd",
            Self::SingleCcdSmt => "single-ccd-smt",
        }
    }
}

/// Canonical process-wide CPU-set placement plan derived once from validated
/// hardware topology + initial process hard affinity mask (ignoring transient
/// startup core parking).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmtPlan {
    pub kind: SmtTopologyKind,
    pub physical_cores: usize,
    pub logical_processors: usize,
    /// Primary threads of alternating cores, starting at core 0 in the chosen domain.
    pub critical_phases_lps: Vec<u8>,
    /// Primary threads of alternating cores, starting at core 1 in the chosen domain.
    pub critical_render_lps: Vec<u8>,
    /// Preferred logical processor(s) for background helpers (disjoint from critical cores).
    pub background_lps: Vec<u8>,
}

fn pick_best_l3_domain<'a>(
    candidates: &[&'a PhysicalCore],
    min_cores: usize,
) -> Option<(u8, Vec<&'a PhysicalCore>)> {
    let mut domains: Vec<u8> = candidates
        .iter()
        .filter(|c| c.l3_size > 0)
        .map(|c| c.l3_domain)
        .collect();
    domains.sort_unstable();
    domains.dedup();

    let mut best: Option<(u8, (u64, usize, Reverse<u8>), Vec<&'a PhysicalCore>)> = None;
    for dom in domains {
        let mut group: Vec<&'a PhysicalCore> = candidates
            .iter()
            .copied()
            .filter(|c| c.l3_size > 0 && c.l3_domain == dom)
            .collect();
        if group.len() < min_cores {
            continue;
        }
        group.sort_by_key(|c| c.lps[0]);
        let size = group.iter().map(|c| c.l3_size).max().unwrap_or(0);
        let key = (size, group.len(), Reverse(group[0].lps[0]));
        if best.as_ref().is_none_or(|b| key > b.1) {
            best = Some((dom, key, group));
        }
    }
    best.map(|(dom, _, group)| (dom, group))
}

fn primary_threads<'a>(cores: impl Iterator<Item = &'a PhysicalCore>, offset: usize) -> Vec<u8> {
    cores
        .skip(offset)
        .step_by(2)
        .map(|core| core.lps[0])
        .collect()
}

impl SmtPlan {
    /// Build a canonical CPU-set tiering plan from discovered physical cores,
    /// classifying hardware core classes BEFORE constraining to
    /// `initial_process_mask` (hard process affinity, NOT startup parking).
    #[must_use]
    pub fn from_cores(raw_cores: &[PhysicalCore], initial_process_mask: u64) -> Option<Self> {
        let hw_cores = sanitize_hardware_cores(raw_cores);
        if hw_cores.is_empty() {
            return None;
        }
        let hw_max_eff = hw_cores.iter().map(|c| c.efficiency_class).max().unwrap_or(0);
        let hw_min_eff = hw_cores.iter().map(|c| c.efficiency_class).min().unwrap_or(0);
        let hw_is_hybrid = hw_max_eff != hw_min_eff;

        let mut cores: Vec<PhysicalCore> = hw_cores
            .iter()
            .filter_map(|c| {
                let lps = filter_core_lps_by_mask(c, initial_process_mask);
                if lps.is_empty() {
                    None
                } else {
                    Some(PhysicalCore {
                        efficiency_class: c.efficiency_class,
                        l3_domain: c.l3_domain,
                        l3_size: c.l3_size,
                        lps,
                    })
                }
            })
            .collect();

        if cores.len() < MIN_PHYSICAL_CORES {
            return None;
        }

        let physical_cores = cores.len();
        let logical_processors: usize = cores.iter().map(|c| c.lps.len()).sum();

        let has_smt = cores.iter().any(|c| c.lps.len() >= 2);

        let mut l3_domains: Vec<u8> = cores.iter().map(|c| c.l3_domain).collect();
        l3_domains.sort_unstable();
        l3_domains.dedup();
        let has_multi_ccd = l3_domains.len() > 1;

        if !has_smt && !hw_is_hybrid && !has_multi_ccd {
            return None;
        }

        if hw_is_hybrid {
            // Identify hardware P-core L3 domain on unfiltered hardware first,
            // then intersect with `initial_process_mask` so masked-off P-cores
            // never promote Ring-E cores into Tier A.
            let hw_p_candidates: Vec<&PhysicalCore> = hw_cores
                .iter()
                .filter(|c| c.efficiency_class == hw_max_eff)
                .collect();
            let (chosen_dom, _) = pick_best_l3_domain(&hw_p_candidates, 2)?;
            let mut primary_p: Vec<&PhysicalCore> = cores
                .iter()
                .filter(|c| {
                    c.efficiency_class == hw_max_eff
                        && c.l3_size > 0
                        && c.l3_domain == chosen_dom
                })
                .collect();
            primary_p.sort_by_key(|c| c.lps[0]);
            if primary_p.len() < 2 {
                return None;
            }
            let mut ring_e_cores: Vec<&PhysicalCore> = cores
                .iter()
                .filter(|c| {
                    c.efficiency_class < hw_max_eff
                        && c.l3_size > 0
                        && c.l3_domain == chosen_dom
                })
                .collect();
            ring_e_cores.sort_by_key(|c| c.lps[0]);

            let ring_e_lps: Vec<u8> = ring_e_cores
                .iter()
                .flat_map(|c| c.lps.iter().copied())
                .collect();
            // Tier C: use Ring E-cores when >= 4 are present; otherwise fall back
            // to P + Ring E (NEVER L3-less SoC LP-E cores).
            let background_lps: Vec<u8> = if ring_e_lps.len() >= 4 {
                ring_e_lps
            } else {
                let mut combined: Vec<u8> = primary_p
                    .iter()
                    .flat_map(|c| c.lps.iter().copied())
                    .chain(ring_e_lps.iter().copied())
                    .collect();
                combined.sort_unstable();
                combined.dedup();
                combined
            };
            if background_lps.is_empty() {
                return None;
            }
            return Some(Self {
                kind: SmtTopologyKind::Hybrid,
                physical_cores,
                logical_processors,
                critical_phases_lps: primary_threads(primary_p.iter().copied(), 0),
                critical_render_lps: primary_threads(primary_p.iter().copied(), 1),
                background_lps,
            });
        }

        if !cores.iter().all(|core| core.l3_size > 0) {
            return None;
        }
        if has_multi_ccd {
            let all_refs: Vec<&PhysicalCore> = cores.iter().collect();
            let (chosen_dom, primary_cores) = pick_best_l3_domain(&all_refs, 4)?;
            let mut secondary_cores: Vec<&PhysicalCore> =
                cores.iter().filter(|c| c.l3_domain != chosen_dom).collect();
            secondary_cores.sort_by_key(|c| c.lps[0]);

            let background_lps: Vec<u8> = secondary_cores
                .iter()
                .flat_map(|c| c.lps.iter().copied())
                .collect();
            if background_lps.is_empty() {
                return None;
            }
            return Some(Self {
                kind: SmtTopologyKind::MultiCcd,
                physical_cores,
                logical_processors,
                critical_phases_lps: primary_threads(primary_cores.iter().copied(), 0),
                critical_render_lps: primary_threads(primary_cores.iter().copied(), 1),
                background_lps,
            });
        }

        if !has_smt {
            return None;
        }
        cores.sort_by_key(|c| c.lps[0]);
        let non_critical = &cores[2..];
        let smt_non_critical: Vec<&PhysicalCore> =
            non_critical.iter().filter(|c| c.lps.len() >= 2).collect();
        let mut background_lps: Vec<u8> = if !smt_non_critical.is_empty() {
            let take_from = smt_non_critical.len().saturating_sub(2);
            smt_non_critical[take_from..]
                .iter()
                .flat_map(|c| c.lps[1..].iter().copied())
                .collect()
        } else {
            let take_from = non_critical.len().saturating_sub(2);
            non_critical[take_from..]
                .iter()
                .flat_map(|c| c.lps.iter().copied())
                .collect()
        };
        background_lps.sort_unstable();
        background_lps.dedup();
        if background_lps.is_empty() {
            return None;
        }

        // Keep the two serial roles on separate physical cores, with a
        // second eligible core per role on 6C+ SMT hosts. Leave complete
        // background cores out of both sets.
        let critical_cores: Vec<_> = cores
            .iter()
            .filter(|core| !core.lps.iter().any(|lp| background_lps.contains(lp)))
            .collect();
        Some(Self {
            kind: SmtTopologyKind::SingleCcdSmt,
            physical_cores,
            logical_processors,
            critical_phases_lps: primary_threads(critical_cores.iter().copied(), 0),
            critical_render_lps: primary_threads(critical_cores.iter().copied(), 1),
            background_lps,
        })
    }

    #[must_use]
    pub fn lps_for(&self, role: ThreadRole) -> &[u8] {
        match role {
            ThreadRole::CriticalPhases => &self.critical_phases_lps,
            ThreadRole::CriticalRender => &self.critical_render_lps,
            ThreadRole::Background => &self.background_lps,
        }
    }
}

/// Intersect a role's assigned LPs from the single canonical [`SmtPlan`] with
/// `live_eligible_mask = proc_mask & thread_mask & unparked_available_mask & existing_cpuset_mask`.
#[must_use]
pub fn filter_lps_for_live_eligibility(
    plan: &SmtPlan,
    role: ThreadRole,
    live_eligible_mask: u64,
) -> Vec<u8> {
    plan.lps_for(role)
        .iter()
        .copied()
        .filter(|&lp| lp < 64 && (live_eligible_mask & (1u64 << lp)) != 0)
        .collect()
}

/// Convert a set of existing Windows CPU-set IDs (from `GetThreadSelectedCpuSets`
/// or `GetProcessDefaultCpuSets`) to a group-0 LP bitmask using `inventory`.
#[must_use]
pub fn cpuset_ids_to_lp_mask(cpuset_ids: &[u32], inventory: &CpuSetInventory) -> u64 {
    let mut mask = 0u64;
    for (lp, &id) in inventory.ids.iter().enumerate() {
        if id != 0 && cpuset_ids.contains(&id) {
            mask |= 1u64 << lp;
        }
    }
    mask
}

/// Convert raw `(efficiency_class, lp_mask)` core entries and `(l3_size, lp_mask)`
/// L3 cache entries into validated [`PhysicalCore`] descriptors.
#[must_use]
pub fn build_cores_from_masks(
    core_entries: &[(u8, u64)],
    l3_caches: &[(u64, u64)],
) -> Option<Vec<PhysicalCore>> {
    if core_entries.is_empty() {
        return None;
    }

    let mut seen_core_lps = 0u64;
    for &(_, mask) in core_entries {
        if mask == 0 || (seen_core_lps & mask) != 0 {
            return None;
        }
        seen_core_lps |= mask;
    }

    let mut domains: Vec<(u64, u64)> = l3_caches
        .iter()
        .copied()
        .filter(|&(size, mask)| size > 0 && mask != 0)
        .collect();
    domains.sort_by_key(|&(size, mask)| (mask.trailing_zeros(), mask, Reverse(size)));
    let mut unique_domains: Vec<(u64, u64)> = Vec::new();
    for (size, mask) in domains {
        if let Some(existing) = unique_domains.iter().find(|(_, m)| *m == mask) {
            if existing.0 != size {
                return None;
            }
            continue;
        }
        if unique_domains.iter().any(|(_, m)| (*m & mask) != 0) {
            return None;
        }
        unique_domains.push((size, mask));
    }
    if unique_domains.is_empty() || unique_domains.len() > usize::from(u8::MAX) {
        return None;
    }

    let mut out = Vec::with_capacity(core_entries.len());
    for &(eff, mask) in core_entries {
        let mut matched: Option<(u8, u64)> = None;
        for (idx, &(size, cmask)) in unique_domains.iter().enumerate() {
            let overlap = cmask & mask;
            if overlap == 0 {
                continue;
            }
            if overlap != mask || matched.is_some() {
                return None;
            }
            matched = Some((idx as u8, size));
        }
        // A separate low-power SoC island has no L3 record; mark with sentinel
        // domain `u8::MAX` and `l3_size = 0` so LP-E cores are classified and excluded.
        let (l3_domain, l3_size) = matched.unwrap_or((u8::MAX, 0));

        let mut lps = Vec::new();
        let mut rem = mask;
        while rem != 0 {
            let bit = rem.trailing_zeros() as u8;
            lps.push(bit);
            rem &= rem - 1;
        }
        out.push(PhysicalCore {
            efficiency_class: eff,
            l3_domain,
            l3_size,
            lps,
        });
    }
    Some(out)
}

/// Parse a raw `GetLogicalProcessorInformationEx(RelationProcessorCore)` byte stream.
#[must_use]
pub fn parse_lpi_core_records(bytes: &[u8], primary_group: u16) -> Option<Vec<(u8, u64)>> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let end_hdr = off.checked_add(LPI_HEADER_SIZE)?;
        if end_hdr > bytes.len() {
            return None;
        }
        let rel = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
        let size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
        if size < LPI_HEADER_SIZE {
            return None;
        }
        let next = off.checked_add(size)?;
        if next > bytes.len() {
            return None;
        }
        if rel == RELATION_PROCESSOR_CORE {
            if size < LPI_CORE_MIN_SIZE {
                return None;
            }
            let eff = bytes[off + 9];
            let group_count =
                u16::from_le_bytes(bytes[off + 30..off + 32].try_into().ok()?) as usize;
            let needed = 32usize.checked_add(16usize.checked_mul(group_count.max(1))?)?;
            if size < needed || group_count != 1 {
                return None;
            }
            let mask = u64::from_le_bytes(bytes[off + 32..off + 40].try_into().ok()?);
            let group = u16::from_le_bytes(bytes[off + 40..off + 42].try_into().ok()?);
            if group != primary_group {
                return None;
            }
            out.push((eff, mask));
        }
        off = next;
    }
    (!out.is_empty()).then_some(out)
}

/// Parse a raw `GetLogicalProcessorInformationEx(RelationCache)` byte stream.
#[must_use]
pub fn parse_lpi_l3_cache_records(bytes: &[u8], primary_group: u16) -> Option<Vec<(u64, u64)>> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let end_hdr = off.checked_add(LPI_HEADER_SIZE)?;
        if end_hdr > bytes.len() {
            return None;
        }
        let rel = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
        let size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
        if size < LPI_HEADER_SIZE {
            return None;
        }
        let next = off.checked_add(size)?;
        if next > bytes.len() {
            return None;
        }
        if rel == RELATION_CACHE {
            if size < LPI_CACHE_MIN_SIZE {
                return None;
            }
            let group_count =
                u16::from_le_bytes(bytes[off + 38..off + 40].try_into().ok()?) as usize;
            let needed = 40usize.checked_add(16usize.checked_mul(group_count.max(1))?)?;
            if size < needed {
                return None;
            }
            let level = bytes[off + 8];
            let cache_size = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().ok()?);
            let mask = u64::from_le_bytes(bytes[off + 40..off + 48].try_into().ok()?);
            let group = u16::from_le_bytes(bytes[off + 48..off + 50].try_into().ok()?);
            if level == 3 && group_count <= 1 && group == primary_group && mask != 0 {
                out.push((u64::from(cache_size), mask));
            }
        }
        off = next;
    }
    Some(out)
}

/// Parsed CPU-set inventory for the primary processor group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuSetInventory {
    /// CPU-set IDs including parked processors, excluding other processes' reservations.
    available_ids: [u32; 64],
    /// CPU Set ID per group-0 LP (`0` if absent, parked, or reserved for another process).
    pub ids: [u32; 64],
    /// Bitmask of LPs that are unparked and not reserved to another process.
    pub eligible_mask: u64,
    /// Bitmask of LPs currently reported with the Windows `Parked` flag (`bit 0`).
    pub parked_mask: u64,
}

/// Parse a raw `GetSystemCpuSetInformation` byte stream for `primary_group`.
///
/// Rejects truncated/malformed streams, duplicate LP mappings, and duplicate
/// CPU-set IDs within `primary_group` BEFORE applying parked/reservation filters.
#[must_use]
pub fn parse_cpuset_records(bytes: &[u8], primary_group: u16) -> Option<CpuSetInventory> {
    let mut ids = [0u32; 64];
    let mut available_ids = [0u32; 64];
    let mut seen_lp_mask = 0u64;
    let mut seen_ids = [0u32; 64];
    let mut seen_id_count = 0usize;
    let mut eligible_mask = 0u64;
    let mut parked_mask = 0u64;
    let mut off = 0usize;
    while off < bytes.len() {
        let end_hdr = off.checked_add(8)?;
        if end_hdr > bytes.len() {
            return None;
        }
        let size = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?) as usize;
        let kind = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?);
        if size < 8 {
            return None;
        }
        let next = off.checked_add(size)?;
        if next > bytes.len() {
            return None;
        }
        if kind == CPUSET_TYPE_INFO {
            if size < CPUSET_INFO_MIN_SIZE {
                return None;
            }
            let id = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().ok()?);
            let group = u16::from_le_bytes(bytes[off + 12..off + 14].try_into().ok()?);
            let lp = bytes[off + 14] as usize;
            let all_flags = bytes[off + 19];
            if group == primary_group && lp < 64 && id != 0 {
                let bit = 1u64 << lp;
                if (seen_lp_mask & bit) != 0 || seen_ids[..seen_id_count].contains(&id) {
                    return None;
                }
                seen_lp_mask |= bit;
                seen_ids[seen_id_count] = id;
                seen_id_count += 1;

                // Bit 0 = Parked, Bit 1 = Allocated, Bit 2 = AllocatedToTargetProcess.
                let parked = (all_flags & 0x01) != 0;
                let allocated = (all_flags & 0x02) != 0;
                let allocated_to_target = (all_flags & 0x04) != 0;
                let reserved_for_other = allocated && !allocated_to_target;
                if !reserved_for_other {
                    available_ids[lp] = id;
                }
                if parked {
                    parked_mask |= bit;
                } else if !reserved_for_other {
                    ids[lp] = id;
                    eligible_mask |= bit;
                }
            }
        }
        off = next;
    }
    (seen_lp_mask != 0).then_some(CpuSetInventory {
        available_ids,
        ids,
        eligible_mask,
        parked_mask,
    })
}

#[cfg(windows)]
#[derive(Default)]
struct CriticalOwners {
    phases: Option<CriticalOwner>,
    render: Option<CriticalOwner>,
    active_phases: u32,
}

#[cfg(windows)]
static CRITICAL_OWNERS: Mutex<CriticalOwners> = Mutex::new(CriticalOwners {
    phases: None,
    render: None,
    active_phases: 0,
});

#[cfg(windows)]
struct CriticalOwner {
    thread: usize,
    tid: u32,
    prior_priority: Option<i32>,
    prior_cpu_set: Option<CpuSetSelection>,
    next_placement_check: std::time::Instant,
    retry_restore_at: Option<std::time::Instant>,
}

#[cfg(windows)]
impl Drop for CriticalOwner {
    fn drop(&mut self) {
        close_handle(self.thread);
    }
}

#[cfg(windows)]
impl CriticalOwner {
    fn restore(&mut self) -> bool {
        use windows_sys::Win32::System::Threading::{
            GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };

        if poll_handle_signaled(self.thread) {
            return true;
        }
        if self
            .retry_restore_at
            .is_some_and(|retry| std::time::Instant::now() < retry)
        {
            return false;
        }
        if let Some(prior) = self.prior_cpu_set.as_ref() {
            if !restore_owned_cpuset(self.thread as _, prior) {
                self.retry_restore_at =
                    Some(std::time::Instant::now() + std::time::Duration::from_secs(1));
                tracing::warn!("thread policy: could not restore critical CPU sets");
                return false;
            }
            self.prior_cpu_set = None;
        }
        if let Some(prior) = self.prior_priority
            && unsafe { GetThreadPriority(self.thread as _) } == THREAD_PRIORITY_ABOVE_NORMAL
            && unsafe { SetThreadPriority(self.thread as _, prior) } == 0
        {
            self.retry_restore_at =
                Some(std::time::Instant::now() + std::time::Duration::from_secs(1));
            tracing::warn!("thread policy: could not restore critical thread priority");
            return false;
        }
        true
    }

    fn is_current(&self, tid: u32) -> bool {
        self.tid == tid && !poll_handle_signaled(self.thread)
    }
}

#[cfg(windows)]
fn release_owner(owner: &mut Option<CriticalOwner>) -> bool {
    if owner.as_mut().is_some_and(|owner| !owner.restore()) {
        return false;
    }
    *owner = None;
    true
}

#[cfg(windows)]
fn claim_critical_role(
    owner: &mut Option<CriticalOwner>,
    tid: u32,
    role: ThreadRole,
    name: &str,
    full: bool,
) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };

    let now = std::time::Instant::now();
    if let Some(existing) = owner.as_mut().filter(|owner| owner.is_current(tid)) {
        if full && now >= existing.next_placement_check {
            existing.next_placement_check = now + std::time::Duration::from_secs(1);
            existing.prior_cpu_set =
                refresh_critical_placement(role, name, existing.prior_cpu_set.take());
        }
        return;
    }
    if !release_owner(owner) {
        return;
    }
    let Some(thread) = duplicate_current_thread_handle(
        THREAD_QUERY_LIMITED_INFORMATION
            | THREAD_SET_INFORMATION
            | THREAD_SET_LIMITED_INFORMATION
            | 0x0010_0000,
    ) else {
        return;
    };
    let current = unsafe { GetCurrentThread() };
    let priority = unsafe { GetThreadPriority(current) };
    let prior_priority = (priority < THREAD_PRIORITY_ABOVE_NORMAL
        && unsafe { SetThreadPriority(current, THREAD_PRIORITY_ABOVE_NORMAL) } != 0)
        .then_some(priority);
    let prior_cpu_set = if full {
        apply_cpuset_platform(role, name, None).1
    } else {
        None
    };
    *owner = Some(CriticalOwner {
        thread,
        tid,
        prior_priority,
        prior_cpu_set,
        next_placement_check: now + std::time::Duration::from_secs(1),
        retry_restore_at: None,
    });
}

pub fn enter_critical_phases_thread() {
    #[cfg(windows)]
    {
        let mode = effective_mode();
        if mode == SmtPolicyMode::Off {
            return;
        }
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let mut owners = CRITICAL_OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        if owners.active_phases != 0 {
            if owners
                .phases
                .as_ref()
                .is_some_and(|owner| !poll_handle_signaled(owner.thread))
            {
                return;
            }
            owners.active_phases = 0;
        }
        if owners
            .render
            .as_ref()
            .is_some_and(|owner| owner.is_current(tid))
        {
            if !release_owner(&mut owners.phases) {
                return;
            }
            owners.phases = owners.render.take();
            if let Some(owner) = &mut owners.phases {
                owner.next_placement_check = std::time::Instant::now();
            }
        }
        claim_critical_role(
            &mut owners.phases,
            tid,
            ThreadRole::CriticalPhases,
            "PHASES",
            mode == SmtPolicyMode::Full,
        );
        if owners
            .phases
            .as_ref()
            .is_some_and(|owner| owner.is_current(tid))
        {
            owners.active_phases = tid;
        }
    }
}

pub fn exit_critical_phases_thread() {
    #[cfg(windows)]
    if effective_mode() != SmtPolicyMode::Off {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let mut owners = CRITICAL_OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        if owners.active_phases == tid {
            owners.active_phases = 0;
        }
    }
}

pub fn enter_critical_render_thread() {
    #[cfg(windows)]
    {
        let mode = effective_mode();
        if mode == SmtPolicyMode::Off {
            return;
        }
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let mut owners = CRITICAL_OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        if owners
            .phases
            .as_ref()
            .is_some_and(|owner| owner.is_current(tid))
        {
            // A combined driver keeps the PHASES assignment. The next
            // independent submitter can still claim RENDER.
            release_owner(&mut owners.render);
            return;
        }
        claim_critical_role(
            &mut owners.render,
            tid,
            ThreadRole::CriticalRender,
            "RENDER",
            mode == SmtPolicyMode::Full,
        );
    }
}

/// Scoped background CPU-set selection. Drop the guard after processing one
/// item, before waiting for more work. The guard belongs to the calling thread.
pub struct BackgroundThreadPolicy {
    prior: Option<CpuSetSelection>,
    prior_priority: Option<i32>,
    _thread_local: PhantomData<*mut ()>,
}

impl Drop for BackgroundThreadPolicy {
    fn drop(&mut self) {
        if let Some(prior) = &self.prior
            && !restore_prior_cpuset(prior)
        {
            tracing::warn!("thread policy: could not restore background CPU sets");
        }
        restore_background_priority(self.prior_priority);
    }
}

/// Apply the background tier for jobs that start inside `run_phases`.
/// Bind the returned guard for the duration of the work item:
/// `let _policy = larp_core::thread_policy::apply_background_thread("larp-land");`.
pub fn apply_background_thread(name: &str) -> BackgroundThreadPolicy {
    let mode = effective_mode();
    let render_job = false;
    let _ = (mode, name);
    let prior_priority = if render_job {
        enter_background_priority()
    } else {
        None
    };
    let prior = if render_job && mode == SmtPolicyMode::Full {
        apply_cpuset_platform(ThreadRole::Background, name, None).1
    } else {
        None
    };
    BackgroundThreadPolicy {
        prior,
        prior_priority,
        _thread_local: PhantomData,
    }
}

/// Audio placement is independent of render-phase scheduling.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug)]
pub enum AudioThread {
    Xma,
    OpusDsp,
    Mixer,
}

#[cfg(any(windows, test))]
impl HybridTopology {
    fn audio_worker_priority(&self) -> i32 {
        if !self.is_hybrid && (1..=6).contains(&self.p_phys_cores) { 2 } else { 1 }
    }

    fn audio_candidates(&self, role: AudioThread) -> impl Iterator<Item = u8> + '_ {
        let prefer_ring = match role {
            AudioThread::Xma => 4,
            AudioThread::OpusDsp => 1,
            AudioThread::Mixer => usize::MAX,
        };
        let p_lps = if !self.is_hybrid || self.ring_e_lps.len() >= prefer_ring {
            &[]
        } else {
            self.p_lps.as_slice()
        };
        self.ring_e_lps.iter().chain(p_lps).copied()
    }
}

/// Raise an Opus or DSP worker to its steady-state priority and select its CPU sets.
#[cfg(windows)]
pub fn start_audio_worker(name: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    let priority = match canonical_policy() {
        CanonicalLookup::Ready(c) => c.hybrid.as_ref().map_or(1, HybridTopology::audio_worker_priority),
        _ => 1,
    };
    // SAFETY: this thread's own pseudo-handle.
    let thread = unsafe { GetCurrentThread() };
    if unsafe { SetThreadPriority(thread, priority) } == 0 {
        tracing::warn!(thread = name, priority, "could not raise audio worker priority");
    }
    place_audio_thread(thread, AudioThread::OpusDsp, name);
}

/// Assign a hybrid CPU set for an audio thread for its lifetime.
#[cfg(windows)]
pub fn place_audio_thread(
    thread: windows_sys::Win32::Foundation::HANDLE,
    role: AudioThread,
    name: &str,
) {
    let CanonicalLookup::Ready(canon) = canonical_policy() else { return };
    let Some(topology) = canon.hybrid.as_ref() else { return };
    let candidates: Vec<_> = topology.audio_candidates(role).collect();
    if candidates.is_empty() {
        return;
    }
    let (outcome, _) = select_cpu_sets(canon.primary_group, thread, &candidates, name, None, true);
    if outcome == PlacementOutcome::TemporarilyIneligible && candidates.len() == topology.ring_e_lps.len() {
        let fallback: Vec<_> = topology.audio_candidates(AudioThread::Mixer).collect();
        select_cpu_sets(canon.primary_group, thread, &fallback, name, None, true);
    }
}

#[cfg(windows)]
struct CanonicalPolicy {
    primary_group: u16,
    hybrid: Option<HybridTopology>,
    plan: Option<SmtPlan>,
}

#[cfg(windows)]
enum CanonicalLookup {
    Ready(&'static CanonicalPolicy),
    Unsupported,
    TransientError,
}

fn raw_plan() -> Option<&'static SmtPlan> {
    #[cfg(windows)]
    {
        match canonical_policy() {
            CanonicalLookup::Ready(c) => c.plan.as_ref(),
            CanonicalLookup::Unsupported | CanonicalLookup::TransientError => None,
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Return the canonical discovered [`HybridTopology`] when available on Windows.
#[must_use]
pub fn hybrid_topology() -> Option<&'static HybridTopology> {
    #[cfg(windows)]
    {
        match canonical_policy() {
            CanonicalLookup::Ready(c) => c.hybrid.as_ref(),
            CanonicalLookup::Unsupported | CanonicalLookup::TransientError => None,
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Return the single canonical process-wide plan when soft CPU-set placement is active
/// (`Full` mode on any supported CPU, or `HybridAuto` on a hybrid CPU).
#[must_use]
pub fn plan() -> Option<&'static SmtPlan> {
    match mode() {
        SmtPolicyMode::Off | SmtPolicyMode::Prio => None,
        SmtPolicyMode::Full => raw_plan(),
        SmtPolicyMode::HybridAuto => raw_plan().filter(|p| p.kind == SmtTopologyKind::Hybrid),
    }
}

fn effective_mode() -> SmtPolicyMode {
    let configured = mode();
    match configured {
        SmtPolicyMode::Off | SmtPolicyMode::Prio => configured,
        SmtPolicyMode::HybridAuto | SmtPolicyMode::Full => {
            resolve_effective_mode(configured, raw_plan())
        }
    }
}

/// Soft-pin a persistent background worker to Tier C on hybrid CPUs when
/// affinity is enabled. Four or more ring E-cores take the work, otherwise
/// the worker shares the P and ring E-cores. Both exclude LP-E cores.
pub fn apply_ring_e_thread(name: &str) -> PlacementOutcome {
    if !matches!(mode(), SmtPolicyMode::HybridAuto | SmtPolicyMode::Full)
        || std::env::var("LARP_CORES").as_deref().map(str::trim) == Ok("free")
    {
        return PlacementOutcome::Unsupported;
    }
    #[cfg(windows)]
    {
        apply_hybrid_tier_platform(name, HybridTier::TierC)
    }
    #[cfg(not(windows))]
    {
        let _ = name;
        PlacementOutcome::Unsupported
    }
}

#[cfg(windows)]
fn refresh_critical_placement(
    role: ThreadRole,
    name: &str,
    prior: Option<CpuSetSelection>,
) -> Option<CpuSetSelection> {
    let (outcome, captured) = apply_cpuset_platform(role, name, prior.as_ref());
    if outcome == PlacementOutcome::Applied {
        return captured;
    }
    if let Some(existing) = prior
        && !restore_prior_cpuset(&existing)
    {
        return Some(existing);
    }
    None
}

/// Initialize policy state and emit a single startup summary log line.
pub fn init() {
    static LOGGED: OnceLock<()> = OnceLock::new();
    LOGGED.get_or_init(|| {
        let configured = mode();
        let eff = effective_mode();
        match (configured, eff) {
            (_, SmtPolicyMode::Off) if configured == SmtPolicyMode::Off => {
                tracing::debug!("thread policy: LARP_SMT_POLICY=off");
            }
            (_, SmtPolicyMode::Prio) => {
                tracing::info!(
                    mode = configured.as_str(),
                    effective = eff.as_str(),
                    "thread policy: LARP_SMT_POLICY=prio active (priority tiering only; CPU sets untouched)"
                );
            }
            (SmtPolicyMode::HybridAuto, SmtPolicyMode::Full) => {
                if let Some(p) = plan() {
                    let h = hybrid_topology();
                    tracing::info!(
                        mode = configured.as_str(),
                        topology = p.kind.as_str(),
                        p_lps = ?h.map(|t| &t.p_lps),
                        ring_e_lps = ?h.map(|t| &t.ring_e_lps),
                        lpe_lps = ?h.map(|t| &t.lpe_lps),
                        phases_lps = ?p.critical_phases_lps,
                        render_lps = ?p.critical_render_lps,
                        background_lps = ?p.background_lps,
                        "thread policy: LARP_SMT_POLICY=hybrid-auto active on hybrid CPU (SetThreadSelectedCpuSets + priority tiering; LP-E excluded)"
                    );
                }
            }
            (_, SmtPolicyMode::Full) => match plan() {
                Some(p) => {
                    tracing::info!(
                        mode = configured.as_str(),
                        topology = p.kind.as_str(),
                        physical_cores = p.physical_cores,
                        logical_processors = p.logical_processors,
                        phases_lps = ?p.critical_phases_lps,
                        render_lps = ?p.critical_render_lps,
                        background_lps = ?p.background_lps,
                        "thread policy: LARP_SMT_POLICY=on active (SetThreadSelectedCpuSets + priority tiering)"
                    );
                }
                None => {
                    tracing::info!(
                        mode = configured.as_str(),
                        "thread policy: LARP_SMT_POLICY=on unavailable on this topology or Windows runtime"
                    );
                }
            },
            (_, SmtPolicyMode::Off) | (_, SmtPolicyMode::HybridAuto) => {
                tracing::info!(
                    mode = configured.as_str(),
                    "thread policy: LARP_SMT_POLICY=on unavailable on this topology or Windows runtime"
                );
            }
        }
    });
}

#[cfg(not(windows))]
fn restore_prior_cpuset(_prior: &CpuSetSelection) -> bool {
    true
}

#[cfg(not(windows))]
fn enter_background_priority() -> Option<i32> {
    None
}

#[cfg(not(windows))]
fn restore_background_priority(_prior: Option<i32>) {}

#[cfg(not(windows))]
fn apply_cpuset_platform(
    _role: ThreadRole,
    _name: &str,
    _existing_prior: Option<&CpuSetSelection>,
) -> (PlacementOutcome, Option<CpuSetSelection>) {
    (PlacementOutcome::Unsupported, None)
}

#[cfg(windows)]
fn canonical_policy() -> CanonicalLookup {
    static READY: OnceLock<CanonicalPolicy> = OnceLock::new();
    static UNSUPPORTED: AtomicBool = AtomicBool::new(false);

    if let Some(c) = READY.get() {
        return CanonicalLookup::Ready(c);
    }
    if UNSUPPORTED.load(Ordering::Acquire) {
        return CanonicalLookup::Unsupported;
    }

    use std::time::{Duration, Instant};
    static RETRY_AT: Mutex<Option<Instant>> = Mutex::new(None);
    let mut retry_at = RETRY_AT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = READY.get() {
        return CanonicalLookup::Ready(c);
    }
    if UNSUPPORTED.load(Ordering::Acquire) {
        return CanonicalLookup::Unsupported;
    }
    if retry_at.is_some_and(|next| Instant::now() < next) {
        return CanonicalLookup::TransientError;
    }

    match discover_canonical_policy() {
        DiscoverResult::Ready(c) => {
            let _ = READY.set(c);
            match READY.get() {
                Some(ready) => CanonicalLookup::Ready(ready),
                None => CanonicalLookup::TransientError,
            }
        }
        DiscoverResult::Unsupported => {
            UNSUPPORTED.store(true, Ordering::Release);
            CanonicalLookup::Unsupported
        }
        DiscoverResult::TransientError => {
            *retry_at = Some(Instant::now() + Duration::from_secs(1));
            CanonicalLookup::TransientError
        }
    }
}

#[cfg(windows)]
enum DiscoverResult {
    Ready(CanonicalPolicy),
    Unsupported,
    TransientError,
}

#[cfg(windows)]
fn discover_canonical_policy() -> DiscoverResult {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationCache, RelationProcessorCore,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    let ntdll = unsafe { GetModuleHandleA(c"ntdll.dll".as_ptr().cast()) };
    if !ntdll.is_null()
        && unsafe { GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()) }.is_some()
    {
        return DiscoverResult::Unsupported;
    }
    if set_thread_selected_cpusets_fn().is_none() {
        return DiscoverResult::Unsupported;
    }

    let process = unsafe { GetCurrentProcess() };
    let primary_group = match query_primary_group(process) {
        GroupQuery::Single(g) => g,
        GroupQuery::MultiGroup => return DiscoverResult::Unsupported,
        GroupQuery::ApiError => return DiscoverResult::TransientError,
    };

    let Some((core_words, core_len)) =
        query_lpi_ex(RelationProcessorCore, GetLogicalProcessorInformationEx)
    else {
        return DiscoverResult::TransientError;
    };
    let Some(core_entries) =
        parse_lpi_core_records(words_as_bytes(&core_words, core_len), primary_group)
    else {
        return DiscoverResult::Unsupported;
    };

    let Some((cache_words, cache_len)) =
        query_lpi_ex(RelationCache, GetLogicalProcessorInformationEx)
    else {
        return DiscoverResult::TransientError;
    };
    let Some(l3_caches) =
        parse_lpi_l3_cache_records(words_as_bytes(&cache_words, cache_len), primary_group)
    else {
        return DiscoverResult::Unsupported;
    };

    let Some(cores) = build_cores_from_masks(&core_entries, &l3_caches) else {
        return DiscoverResult::Unsupported;
    };
    let Some(process_mask) = query_process_affinity_mask() else {
        return DiscoverResult::TransientError;
    };
    // Build canonical partition strictly from validated hardware topology + initial
    // process hard affinity mask (NOT startup core parking or dynamic reservations).
    DiscoverResult::Ready(CanonicalPolicy {
        primary_group,
        hybrid: HybridTopology::from_cores(&cores, process_mask),
        plan: SmtPlan::from_cores(&cores, process_mask),
    })
}

#[cfg(windows)]
fn words_as_bytes(words: &[u64], byte_len: usize) -> &[u8] {
    let cap = words.len() * std::mem::size_of::<u64>();
    let clamped = byte_len.min(cap);
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, clamped) }
}

#[cfg(windows)]
fn query_process_affinity_mask() -> Option<u64> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};

    let process = unsafe { GetCurrentProcess() };
    let mut allowed: usize = 0;
    let mut system: usize = 0;
    if unsafe { GetProcessAffinityMask(process, &mut allowed, &mut system) } == 0 || allowed == 0 {
        return None;
    }
    Some(allowed as u64)
}

#[cfg(windows)]
fn query_lpi_ex(
    relation: windows_sys::Win32::System::SystemInformation::LOGICAL_PROCESSOR_RELATIONSHIP,
    api: unsafe extern "system" fn(
        windows_sys::Win32::System::SystemInformation::LOGICAL_PROCESSOR_RELATIONSHIP,
        *mut windows_sys::Win32::System::SystemInformation::SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        *mut u32,
    ) -> i32,
) -> Option<(Vec<u64>, usize)> {
    use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, GetLastError};
    use windows_sys::Win32::System::SystemInformation::SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;

    let mut len: u32 = 0;
    let ok = unsafe { api(relation, std::ptr::null_mut(), &mut len) };
    if ok != 0 || len == 0 || unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
        return None;
    }
    let words = (len as usize).div_ceil(std::mem::size_of::<u64>());
    let mut aligned: Vec<u64> = vec![0u64; words];
    let byte_cap = words * std::mem::size_of::<u64>();
    let mut out_len = u32::try_from(byte_cap).ok()?;
    if unsafe {
        api(
            relation,
            aligned.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
            &mut out_len,
        )
    } == 0
    {
        return None;
    }
    let returned = out_len as usize;
    if returned == 0 || returned > byte_cap {
        return None;
    }
    Some((aligned, returned))
}

#[cfg(windows)]
fn kernel32_proc(name: &[u8]) -> Option<usize> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    debug_assert!(name.ends_with(b"\0"));
    let k32 = unsafe { GetModuleHandleA(b"kernel32.dll\0".as_ptr()) };
    if k32.is_null() {
        return None;
    }
    let proc = unsafe { GetProcAddress(k32, name.as_ptr()) }?;
    Some(proc as usize)
}

#[cfg(windows)]
fn set_thread_selected_cpusets_fn()
-> Option<unsafe extern "system" fn(windows_sys::Win32::Foundation::HANDLE, *const u32, u32) -> i32>
{
    type SetCpuSets =
        unsafe extern "system" fn(windows_sys::Win32::Foundation::HANDLE, *const u32, u32) -> i32;
    static PROC: OnceLock<Option<usize>> = OnceLock::new();
    let addr = (*PROC.get_or_init(|| kernel32_proc(b"SetThreadSelectedCpuSets\0")))?;
    Some(unsafe { std::mem::transmute::<usize, SetCpuSets>(addr) })
}

#[cfg(windows)]
fn query_thread_selected_cpusets(
    thread: windows_sys::Win32::Foundation::HANDLE,
) -> Option<Vec<u32>> {
    use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, GetLastError};
    type GetThreadCpuSets = unsafe extern "system" fn(
        windows_sys::Win32::Foundation::HANDLE,
        *mut u32,
        u32,
        *mut u32,
    ) -> i32;
    static PROC: OnceLock<Option<usize>> = OnceLock::new();
    let addr = (*PROC.get_or_init(|| kernel32_proc(b"GetThreadSelectedCpuSets\0")))?;
    let f: GetThreadCpuSets = unsafe { std::mem::transmute::<usize, GetThreadCpuSets>(addr) };

    let mut ids = vec![0u32; 64];
    let mut required = 0u32;
    let ok = unsafe { f(thread, ids.as_mut_ptr(), ids.len() as u32, &mut required) };
    if ok != 0 {
        ids.truncate((required as usize).min(ids.len()));
        return Some(ids);
    }
    if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER || required == 0 {
        return None;
    }
    let mut bigger = vec![0u32; required as usize];
    let mut req2 = 0u32;
    if unsafe { f(thread, bigger.as_mut_ptr(), bigger.len() as u32, &mut req2) } == 0 {
        return None;
    }
    bigger.truncate((req2 as usize).min(bigger.len()));
    Some(bigger)
}

#[cfg(windows)]
fn query_process_default_cpusets(
    process: windows_sys::Win32::Foundation::HANDLE,
) -> Option<Vec<u32>> {
    use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, GetLastError};
    type GetProcCpuSets = unsafe extern "system" fn(
        windows_sys::Win32::Foundation::HANDLE,
        *mut u32,
        u32,
        *mut u32,
    ) -> i32;
    static PROC: OnceLock<Option<usize>> = OnceLock::new();
    let addr = (*PROC.get_or_init(|| kernel32_proc(b"GetProcessDefaultCpuSets\0")))?;
    let f: GetProcCpuSets = unsafe { std::mem::transmute::<usize, GetProcCpuSets>(addr) };

    let mut ids = vec![0u32; 64];
    let mut required = 0u32;
    let ok = unsafe { f(process, ids.as_mut_ptr(), ids.len() as u32, &mut required) };
    if ok != 0 {
        ids.truncate((required as usize).min(ids.len()));
        return Some(ids);
    }
    if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER || required == 0 {
        return None;
    }
    let mut bigger = vec![0u32; required as usize];
    let mut req2 = 0u32;
    if unsafe { f(process, bigger.as_mut_ptr(), bigger.len() as u32, &mut req2) } == 0 {
        return None;
    }
    bigger.truncate((req2 as usize).min(bigger.len()));
    Some(bigger)
}

#[cfg(windows)]
enum GroupQuery {
    Single(u16),
    MultiGroup,
    ApiError,
}

#[cfg(windows)]
fn query_primary_group(process: windows_sys::Win32::Foundation::HANDLE) -> GroupQuery {
    use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, GetLastError};
    type GetGroups = unsafe extern "system" fn(
        windows_sys::Win32::Foundation::HANDLE,
        *mut u16,
        *mut u16,
    ) -> i32;
    let Some(addr) = kernel32_proc(b"GetProcessGroupAffinity\0") else {
        return GroupQuery::Single(0);
    };
    let f: GetGroups = unsafe { std::mem::transmute::<usize, GetGroups>(addr) };
    let mut groups = [0u16; 8];
    let mut count = groups.len() as u16;
    if unsafe { f(process, &mut count, groups.as_mut_ptr()) } == 0 {
        return if unsafe { GetLastError() } == ERROR_INSUFFICIENT_BUFFER {
            GroupQuery::MultiGroup
        } else {
            GroupQuery::ApiError
        };
    }
    if count != 1 {
        GroupQuery::MultiGroup
    } else {
        GroupQuery::Single(groups[0])
    }
}

#[cfg(windows)]
fn query_thread_group_affinity(
    thread: windows_sys::Win32::Foundation::HANDLE,
) -> Option<(u16, u64)> {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct GroupAffinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }
    type GetThreadGroupAff = unsafe extern "system" fn(
        windows_sys::Win32::Foundation::HANDLE,
        *mut GroupAffinity,
    ) -> i32;
    static PROC: OnceLock<Option<usize>> = OnceLock::new();
    let addr = (*PROC.get_or_init(|| kernel32_proc(b"GetThreadGroupAffinity\0")))?;
    let f: GetThreadGroupAff = unsafe { std::mem::transmute::<usize, GetThreadGroupAff>(addr) };
    let mut ga = GroupAffinity::default();
    if unsafe { f(thread, &mut ga) } == 0 || ga.mask == 0 {
        return None;
    }
    Some((ga.group, ga.mask as u64))
}

#[cfg(windows)]
fn query_primary_group_cpuset_ids(primary_group: u16) -> Option<CpuSetInventory> {
    use windows_sys::Win32::System::SystemInformation::SYSTEM_CPU_SET_INFORMATION;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type GetCpuSets = unsafe extern "system" fn(
        *mut SYSTEM_CPU_SET_INFORMATION,
        u32,
        *mut u32,
        windows_sys::Win32::Foundation::HANDLE,
        u32,
    ) -> i32;
    static PROC: OnceLock<Option<usize>> = OnceLock::new();
    let addr = (*PROC.get_or_init(|| kernel32_proc(b"GetSystemCpuSetInformation\0")))?;
    let f: GetCpuSets = unsafe { std::mem::transmute::<usize, GetCpuSets>(addr) };
    let process = unsafe { GetCurrentProcess() };

    let mut needed = 0u32;
    let _ = unsafe { f(std::ptr::null_mut(), 0, &mut needed, process, 0) };
    if needed == 0 {
        return None;
    }
    let words = (needed as usize).div_ceil(std::mem::size_of::<u64>());
    let mut aligned: Vec<u64> = vec![0u64; words];
    let byte_cap = words * std::mem::size_of::<u64>();
    let mut out_len = u32::try_from(byte_cap).ok()?;
    if unsafe {
        f(
            aligned.as_mut_ptr() as *mut SYSTEM_CPU_SET_INFORMATION,
            out_len,
            &mut out_len,
            process,
            0,
        )
    } == 0
    {
        return None;
    }
    let returned = out_len as usize;
    if returned == 0 || returned > byte_cap {
        return None;
    }
    parse_cpuset_records(words_as_bytes(&aligned, returned), primary_group)
}

#[cfg(windows)]
fn cached_cpuset_inventory(primary_group: u16) -> Option<CpuSetInventory> {
    use std::time::{Duration, Instant};

    static INVENTORY: Mutex<Option<(Instant, Option<CpuSetInventory>)>> = Mutex::new(None);
    let mut cached = INVENTORY.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if let Some((expires, inventory)) = *cached
        && now < expires
    {
        return inventory;
    }
    let inventory = query_primary_group_cpuset_ids(primary_group);
    *cached = Some((now + Duration::from_secs(1), inventory));
    inventory
}

#[cfg(windows)]
fn poll_handle_signaled(h: usize) -> bool {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    unsafe { WaitForSingleObject(h as HANDLE, 0) == 0 }
}

#[cfg(windows)]
fn close_handle(h: usize) {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    if h != 0 {
        let _ = unsafe { CloseHandle(h as HANDLE) };
    }
}

#[cfg(windows)]
fn duplicate_current_thread_handle(access: u32) -> Option<usize> {
    use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread};
    let proc = unsafe { GetCurrentProcess() };
    let thread = unsafe { GetCurrentThread() };
    let mut dup: HANDLE = std::ptr::null_mut();
    let ok = unsafe { DuplicateHandle(proc, thread, proc, &mut dup, access, 0, 0) };
    if ok != 0 && !dup.is_null() {
        Some(dup as usize)
    } else {
        None
    }
}

#[cfg(windows)]
fn restore_prior_cpuset(prior: &CpuSetSelection) -> bool {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    restore_owned_cpuset(unsafe { GetCurrentThread() }, prior)
}

#[cfg(windows)]
fn restore_owned_cpuset(
    thread: windows_sys::Win32::Foundation::HANDLE,
    selection: &CpuSetSelection,
) -> bool {
    let Some(current) = query_thread_selected_cpusets(thread) else {
        return false;
    };
    if !same_cpu_sets(&current, &selection.ids) {
        return true;
    }
    let Some(f) = set_thread_selected_cpusets_fn() else {
        return false;
    };
    match &selection.prior {
        PriorCpuSet::Inherited => unsafe { f(thread, std::ptr::null(), 0) != 0 },
        PriorCpuSet::Explicit(ids) => {
            if ids.is_empty() {
                unsafe { f(thread, std::ptr::null(), 0) != 0 }
            } else {
                unsafe { f(thread, ids.as_ptr(), ids.len() as u32) != 0 }
            }
        }
    }
}

#[cfg(windows)]
fn enter_background_priority() -> Option<i32> {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };

    let thread = unsafe { GetCurrentThread() };
    let current = unsafe { GetThreadPriority(thread) };
    if current > THREAD_PRIORITY_BELOW_NORMAL
        && current != i32::MAX
        && unsafe { SetThreadPriority(thread, THREAD_PRIORITY_BELOW_NORMAL) } != 0
    {
        return Some(current);
    }
    None
}

#[cfg(windows)]
fn restore_background_priority(prior: Option<i32>) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };

    if let Some(prior) = prior {
        let thread = unsafe { GetCurrentThread() };
        if unsafe { GetThreadPriority(thread) } == THREAD_PRIORITY_BELOW_NORMAL
            && unsafe { SetThreadPriority(thread, prior) } == 0
        {
            tracing::warn!("thread policy: could not restore background thread priority");
        }
    }
}

#[cfg(windows)]
fn same_cpu_sets(a: &[u32], b: &[u32]) -> bool {
    a.len() == b.len() && a.iter().all(|id| b.contains(id))
}

#[cfg(windows)]
fn apply_cpuset_platform(
    role: ThreadRole,
    name: &str,
    existing: Option<&CpuSetSelection>,
) -> (PlacementOutcome, Option<CpuSetSelection>) {
    use windows_sys::Win32::System::Threading::GetCurrentThread;

    let canon = match canonical_policy() {
        CanonicalLookup::Ready(c) => c,
        CanonicalLookup::Unsupported => return (PlacementOutcome::Unsupported, None),
        CanonicalLookup::TransientError => return (PlacementOutcome::ApiError, None),
    };
    let Some(plan) = canon.plan.as_ref() else {
        return (PlacementOutcome::Unsupported, None);
    };
    select_cpu_sets(
        canon.primary_group,
        unsafe { GetCurrentThread() },
        plan.lps_for(role),
        name,
        existing,
        false,
    )
}

#[cfg(windows)]
fn select_cpu_sets(
    group: u16,
    thread: windows_sys::Win32::Foundation::HANDLE,
    candidates: &[u8],
    name: &str,
    existing: Option<&CpuSetSelection>,
    include_parked: bool,
) -> (PlacementOutcome, Option<CpuSetSelection>) {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let Some(setter) = set_thread_selected_cpusets_fn() else {
        return (PlacementOutcome::Unsupported, None);
    };
    let process = unsafe { GetCurrentProcess() };
    let (Some(proc_mask), Some((thread_group, thread_mask)), Some(inv)) = (
        query_process_affinity_mask(),
        query_thread_group_affinity(thread),
        cached_cpuset_inventory(group),
    ) else {
        return (PlacementOutcome::ApiError, None);
    };
    if thread_group != group {
        return (PlacementOutcome::TemporarilyIneligible, None);
    }

    // A later selection by the title supersedes our scope's original value.
    let Some(current_ids) = query_thread_selected_cpusets(thread) else {
        return (PlacementOutcome::ApiError, None);
    };
    let prior = match existing.filter(|selection| same_cpu_sets(&selection.ids, &current_ids)) {
        Some(selection) => selection.prior.clone(),
        None if current_ids.is_empty() => PriorCpuSet::Inherited,
        None => PriorCpuSet::Explicit(current_ids.clone()),
    };

    let cpu_set_ids = if include_parked { &inv.available_ids } else { &inv.ids };
    let cpuset_mask = |ids: &[u32]| {
        cpu_set_ids.iter().enumerate()
            .filter(|&(_, id)| *id != 0 && ids.contains(id))
            .fold(0, |mask, (lp, _)| mask | (1u64 << lp))
    };
    let existing_cpuset_mask = match &prior {
        PriorCpuSet::Explicit(ids) => cpuset_mask(ids),
        PriorCpuSet::Inherited => {
            let Some(proc_default_ids) = query_process_default_cpusets(process) else {
                return (PlacementOutcome::ApiError, None);
            };
            if proc_default_ids.is_empty() {
                u64::MAX
            } else {
                cpuset_mask(&proc_default_ids)
            }
        }
    };

    let available_mask = if include_parked { u64::MAX } else { inv.eligible_mask };
    let live_eligible = intersect_live_cpuset_mask(
        u64::MAX, proc_mask, thread_mask, available_mask, existing_cpuset_mask,
    );
    let filtered: Vec<_> = candidates.iter().copied()
        .filter(|&lp| lp < 64 && (live_eligible & (1u64 << lp)) != 0 && cpu_set_ids[lp as usize] != 0)
        .collect();
    if filtered.is_empty() {
        return (PlacementOutcome::TemporarilyIneligible, None);
    }

    let mut selected = [0u32; 64];
    let mut n = 0usize;
    for &lp in &filtered {
        if (lp as usize) < 64 {
            let id = cpu_set_ids[lp as usize];
            if id != 0 && n < selected.len() {
                selected[n] = id;
                n += 1;
            }
        }
    }
    if n == 0 {
        return (PlacementOutcome::TemporarilyIneligible, None);
    }

    let ids = selected[..n].to_vec();
    let ok =
        same_cpu_sets(&ids, &current_ids) || unsafe { setter(thread, ids.as_ptr(), n as u32) != 0 };
    tracing::debug!(
        thread = name,
        lps = ?filtered,
        cpuset_ok = ok,
        "thread CPU-set placement applied"
    );
    if ok {
        (
            PlacementOutcome::Applied,
            Some(CpuSetSelection { prior, ids }),
        )
    } else {
        (PlacementOutcome::ApiError, None)
    }
}

/// Intersect a requested LP `target_mask` with all live Windows scheduling
/// constraints so soft CPU-set binds NEVER widen process affinity, thread hard
/// affinity, parked/reserved CPU-set availability, or pre-existing thread /
/// process-default CPU-set restrictions.
#[must_use]
pub fn intersect_live_cpuset_mask(
    target_mask: u64,
    proc_mask: u64,
    thread_mask: u64,
    eligible_mask: u64,
    existing_cpuset_mask: u64,
) -> u64 {
    target_mask & proc_mask & thread_mask & eligible_mask & existing_cpuset_mask
}

/// Query a thread's current Windows hard group-affinity mask (`GetThreadGroupAffinity`).
#[cfg(windows)]
pub fn query_thread_hard_affinity(thread: *mut std::ffi::c_void) -> Option<u64> {
    query_thread_group_affinity(thread as windows_sys::Win32::Foundation::HANDLE)
        .map(|(_, mask)| mask)
}

#[cfg(not(windows))]
pub fn query_thread_hard_affinity(_thread: *mut std::ffi::c_void) -> Option<u64> {
    None
}

/// Apply soft `SetThreadSelectedCpuSets` for `target_mask` on `thread` using
/// `larp_core`'s validated aligned-u64 live CPU-set inventory and full
/// restriction intersection (process hard affinity, thread hard affinity,
/// unparked non-reserved availability, and any existing thread-selected or
/// inherited process-default CPU sets).
#[cfg(windows)]
pub fn apply_soft_cpuset_mask_to_thread(
    thread: *mut std::ffi::c_void,
    name: &str,
    target_mask: u64,
) -> PlacementOutcome {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if target_mask == 0 {
        return PlacementOutcome::TemporarilyIneligible;
    }
    let process = unsafe { GetCurrentProcess() };
    let primary_group = match canonical_policy() {
        CanonicalLookup::Ready(c) => c.primary_group,
        CanonicalLookup::Unsupported => match query_primary_group(process) {
            GroupQuery::Single(g) => g,
            GroupQuery::MultiGroup => return PlacementOutcome::Unsupported,
            GroupQuery::ApiError => return PlacementOutcome::ApiError,
        },
        CanonicalLookup::TransientError => return PlacementOutcome::ApiError,
    };
    let candidates: Vec<_> = (0..64).filter(|&lp| target_mask & (1u64 << lp) != 0).collect();
    select_cpu_sets(primary_group, thread as HANDLE, &candidates, name, None, false).0
}

#[cfg(not(windows))]
pub fn apply_soft_cpuset_mask_to_thread(
    _thread: *mut std::ffi::c_void,
    _name: &str,
    _target_mask: u64,
) -> PlacementOutcome {
    PlacementOutcome::Unsupported
}

#[cfg(windows)]
fn apply_hybrid_tier_platform(name: &str, tier: HybridTier) -> PlacementOutcome {
    use windows_sys::Win32::System::Threading::GetCurrentThread;

    let canon = match canonical_policy() {
        CanonicalLookup::Ready(c) => c,
        CanonicalLookup::Unsupported => return PlacementOutcome::Unsupported,
        CanonicalLookup::TransientError => return PlacementOutcome::ApiError,
    };
    let Some(topology) = canon.hybrid.as_ref().filter(|topology| topology.is_hybrid) else {
        return PlacementOutcome::Unsupported;
    };
    select_cpu_sets(
        canon.primary_group,
        unsafe { GetCurrentThread() },
        &topology.tier_lps(tier),
        name,
        None,
        false,
    ).0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smt_core(lp0: u8, lp1: u8, eff: u8, l3_domain: u8, l3_size: u64) -> PhysicalCore {
        PhysicalCore {
            efficiency_class: eff,
            l3_domain,
            l3_size,
            lps: vec![lp0, lp1],
        }
    }

    fn single_core(lp: u8, eff: u8, l3_domain: u8, l3_size: u64) -> PhysicalCore {
        PhysicalCore {
            efficiency_class: eff,
            l3_domain,
            l3_size,
            lps: vec![lp],
        }
    }

    #[test]
    fn audio_placement_excludes_low_power_cores() {
        let mut cores: Vec<_> = (0..6).map(|p| smt_core(p * 2, p * 2 + 1, 2, 0, 24)).collect();
        cores.extend((12..20).map(|e| single_core(e, 0, 0, 24)));
        // A missing L3 record can have the same domain ID as the main L3.
        cores.push(single_core(20, 0, 0, 0));
        cores.push(single_core(21, 0, 1, 4));

        let topology = HybridTopology::from_cores(&cores, u64::MAX).unwrap();
        assert_eq!(topology.audio_worker_priority(), 1);
        for role in [AudioThread::OpusDsp, AudioThread::Xma] {
            assert_eq!(topology.audio_candidates(role).collect::<Vec<_>>(), (12..20).collect::<Vec<_>>());
        }
        assert_eq!(topology.audio_candidates(AudioThread::Mixer).count(), 20);
        assert!(topology.audio_candidates(AudioThread::Mixer).all(|lp| lp < 20));

        let few_ring = HybridTopology::from_cores(&cores, ((1 << 15) - 1) | (3 << 20)).unwrap();
        assert_eq!(few_ring.audio_candidates(AudioThread::OpusDsp).collect::<Vec<_>>(), [12, 13, 14]);
        assert_eq!(few_ring.audio_candidates(AudioThread::Xma).count(), 15);
        assert!(few_ring.audio_candidates(AudioThread::Xma).all(|lp| lp < 15));

        let only_p = HybridTopology::from_cores(&cores, ((1 << 12) - 1) | (3 << 20)).unwrap();
        assert_eq!(only_p.audio_candidates(AudioThread::OpusDsp).collect::<Vec<_>>(), (0..12).collect::<Vec<_>>());
    }

    #[test]
    fn audio_worker_priority_uses_physical_cores_on_homogeneous_processors() {
        let cores: Vec<_> = (0..16).map(|p| smt_core(p * 2, p * 2 + 1, 0, 0, 24)).collect();
        let six_core = HybridTopology::from_cores(&cores[..6], u64::MAX).unwrap();
        let sixteen_core = HybridTopology::from_cores(&cores, u64::MAX).unwrap();
        assert_eq!(six_core.audio_worker_priority(), 2);
        assert_eq!(sixteen_core.audio_worker_priority(), 1);
        for topology in [six_core, sixteen_core] {
            assert_eq!(topology.audio_candidates(AudioThread::OpusDsp).count(), 0);
            assert_eq!(topology.audio_candidates(AudioThread::Xma).count(), 0);
            assert_eq!(topology.audio_candidates(AudioThread::Mixer).count(), 0);
        }
    }

    #[test]
    fn env_parsing_handles_all_modes_and_defaults_to_hybrid_auto() {
        assert_eq!(
            parse_smt_policy_mode(None),
            (SmtPolicyMode::HybridAuto, false)
        );
        for v in ["auto", "hybrid", "hybrid-auto", "HYBRID_AUTO"] {
            assert_eq!(
                parse_smt_policy_mode(Some(v)),
                (SmtPolicyMode::HybridAuto, false),
                "value={v:?}"
            );
        }
        for v in ["", "0", "off", "OFF", "false", "no", " 0 "] {
            assert_eq!(
                parse_smt_policy_mode(Some(v)),
                (SmtPolicyMode::Off, false),
                "value={v:?}"
            );
        }
        for v in ["prio", "PRIO", "priority", " prio "] {
            assert_eq!(
                parse_smt_policy_mode(Some(v)),
                (SmtPolicyMode::Prio, false),
                "value={v:?}"
            );
        }
        for v in ["1", "on", "ON", "true", "yes", "full", " 1 "] {
            assert_eq!(
                parse_smt_policy_mode(Some(v)),
                (SmtPolicyMode::Full, false),
                "value={v:?}"
            );
        }
        for v in ["2", "bogus", "affinity"] {
            assert_eq!(
                parse_smt_policy_mode(Some(v)),
                (SmtPolicyMode::Off, true),
                "value={v:?}"
            );
        }
    }

    #[test]
    fn topology_8c16t_zen5_9850x3d() {
        let cores: Vec<PhysicalCore> = (0..8u8)
            .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 96 * 1024 * 1024))
            .collect();
        let plan = SmtPlan::from_cores(&cores, 0xFFFF).expect("8C/16T must produce a plan");
        assert_eq!(plan.kind, SmtTopologyKind::SingleCcdSmt);
        assert_eq!(plan.physical_cores, 8);
        assert_eq!(plan.logical_processors, 16);
        assert_eq!(plan.critical_phases_lps, vec![0, 4, 8]);
        assert_eq!(plan.critical_render_lps, vec![2, 6, 10]);
        assert_eq!(plan.background_lps, vec![13, 15]);
        for &lp in &plan.background_lps {
            assert!(
                lp >= 4,
                "background LP {lp} must not collide with cores 0 or 1"
            );
            assert_eq!(lp % 2, 1, "background LP {lp} should be an SMT sibling");
        }
    }

    #[test]
    fn canonical_partition_ignores_startup_parking_and_respects_existing_cpuset_restriction() {
        // Dual-CCD 16C/32T X3D where CCD1 (LPs 16..31) is parked at startup.
        // Canonical plan built from full process_mask (0xFFFF_FFFF) MUST still be MultiCcd!
        let mut cores = Vec::new();
        for c in 0..8u8 {
            cores.push(smt_core(c * 2, c * 2 + 1, 0, 0, 96 * 1024 * 1024));
        }
        for c in 8..16u8 {
            cores.push(smt_core(c * 2, c * 2 + 1, 0, 1, 32 * 1024 * 1024));
        }
        let canon = SmtPlan::from_cores(&cores, 0xFFFF_FFFF).expect("dual-CCD canonical plan");
        assert_eq!(canon.kind, SmtTopologyKind::MultiCcd);
        assert_eq!(canon.background_lps, (16..32u8).collect::<Vec<_>>());

        // While CCD1 is parked (live eligible = 0x0000_FFFF), BG tier is temporarily ineligible
        // instead of misclassifying BG onto CCD0; once CCD1 unparks (0xFFFF_FFFF), BG uses CCD1!
        assert!(
            filter_lps_for_live_eligibility(&canon, ThreadRole::Background, 0x0000_FFFF).is_empty()
        );
        assert_eq!(
            filter_lps_for_live_eligibility(&canon, ThreadRole::Background, 0xFFFF_FFFF),
            (16..32u8).collect::<Vec<_>>()
        );

        // An existing process-default selection excludes LP 0 but allows the remaining PHASES CPUs.
        let mut inv = CpuSetInventory {
            available_ids: [0; 64],
            ids: [0; 64],
            eligible_mask: 0xFFFF,
            parked_mask: 0,
        };
        for lp in 0..16usize {
            inv.ids[lp] = 256 + lp as u32;
        }
        let proc_default_ids: Vec<u32> = (4..16u32).map(|lp| 256 + lp).collect();
        let existing_mask = cpuset_ids_to_lp_mask(&proc_default_ids, &inv);
        assert_eq!(existing_mask, 0xFFF0);
        assert_eq!(
            filter_lps_for_live_eligibility(&canon, ThreadRole::CriticalPhases, existing_mask),
            vec![4, 8, 12],
        );
    }

    #[test]
    fn topology_6c12t_single_ccd() {
        let cores: Vec<PhysicalCore> = (0..6u8)
            .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 32 * 1024 * 1024))
            .collect();
        let plan = SmtPlan::from_cores(&cores, 0x0FFF).expect("6C/12T must produce a plan");
        assert_eq!(plan.kind, SmtTopologyKind::SingleCcdSmt);
        assert_eq!(plan.critical_phases_lps, vec![0, 4]);
        assert_eq!(plan.critical_render_lps, vec![2, 6]);
        assert_eq!(plan.background_lps, vec![9, 11]);
    }

    #[test]
    fn topology_16c32t_and_12c24t_dual_ccd_ryzen() {
        let mut sym = Vec::new();
        for c in 0..8u8 {
            sym.push(smt_core(c * 2, c * 2 + 1, 0, 0, 32 * 1024 * 1024));
        }
        for c in 8..16u8 {
            sym.push(smt_core(c * 2, c * 2 + 1, 0, 1, 32 * 1024 * 1024));
        }
        let plan = SmtPlan::from_cores(&sym, 0xFFFF_FFFF).expect("16C/32T dual-CCD");
        assert_eq!(plan.kind, SmtTopologyKind::MultiCcd);
        assert_eq!(plan.critical_phases_lps, vec![0, 4, 8, 12]);
        assert_eq!(plan.critical_render_lps, vec![2, 6, 10, 14]);
        assert_eq!(plan.background_lps, (16..32u8).collect::<Vec<_>>());

        let mut vcache_ccd1 = Vec::new();
        for c in 0..8u8 {
            vcache_ccd1.push(smt_core(c * 2, c * 2 + 1, 0, 0, 32 * 1024 * 1024));
        }
        for c in 8..16u8 {
            vcache_ccd1.push(smt_core(c * 2, c * 2 + 1, 0, 1, 96 * 1024 * 1024));
        }
        let plan_x3d = SmtPlan::from_cores(&vcache_ccd1, 0xFFFF_FFFF).expect("X3D dual-CCD");
        assert_eq!(plan_x3d.critical_phases_lps, vec![16, 20, 24, 28]);
        assert_eq!(plan_x3d.critical_render_lps, vec![18, 22, 26, 30]);
        assert_eq!(plan_x3d.background_lps, (0..16u8).collect::<Vec<_>>());

        let mut c12 = Vec::new();
        for c in 0..6u8 {
            c12.push(smt_core(c * 2, c * 2 + 1, 0, 0, 96 * 1024 * 1024));
        }
        for c in 6..12u8 {
            c12.push(smt_core(c * 2, c * 2 + 1, 0, 1, 32 * 1024 * 1024));
        }
        let restricted = SmtPlan::from_cores(&c12, 0x00FF_F003).expect("CCD1 eligible");
        assert_eq!(restricted.critical_phases_lps, vec![12, 16, 20]);
        assert_eq!(restricted.critical_render_lps, vec![14, 18, 22]);
        assert_eq!(restricted.background_lps, vec![0, 1]);
        assert_eq!(SmtPlan::from_cores(&c12, 0x0003_F03F), None);
    }

    #[test]
    fn topology_intel_hybrid_p_and_e_with_and_without_ht_and_domain_split_guard() {
        let mut raptor = Vec::new();
        for c in 0..8u8 {
            raptor.push(smt_core(c * 2, c * 2 + 1, 1, 0, 36 * 1024 * 1024));
        }
        for e in 0..8u8 {
            raptor.push(single_core(16 + e, 0, 0, 36 * 1024 * 1024));
        }
        let plan = SmtPlan::from_cores(&raptor, 0x00FF_FFFF).expect("Raptor Lake hybrid");
        assert_eq!(plan.kind, SmtTopologyKind::Hybrid);
        assert_eq!(plan.critical_phases_lps, vec![0, 4, 8, 12]);
        assert_eq!(plan.critical_render_lps, vec![2, 6, 10, 14]);
        assert_eq!(plan.background_lps, (16..24u8).collect::<Vec<_>>());

        let mut arrow = Vec::new();
        for p in 0..8u8 {
            arrow.push(single_core(p, 1, 0, 36 * 1024 * 1024));
        }
        for e in 0..16u8 {
            arrow.push(single_core(8 + e, 0, 0, 36 * 1024 * 1024));
        }
        let plan_arl = SmtPlan::from_cores(&arrow, 0x00FF_FFFF).expect("Arrow Lake hybrid");
        assert_eq!(plan_arl.kind, SmtTopologyKind::Hybrid);
        assert_eq!(plan_arl.critical_phases_lps, vec![0, 2, 4, 6]);
        assert_eq!(plan_arl.critical_render_lps, vec![1, 3, 5, 7]);
        assert_eq!(plan_arl.background_lps, (8..24u8).collect::<Vec<_>>());

        let split_hybrid = vec![
            smt_core(0, 1, 1, 0, 64 * 1024 * 1024),
            smt_core(2, 3, 1, 1, 32 * 1024 * 1024),
            smt_core(4, 5, 1, 1, 32 * 1024 * 1024),
            smt_core(6, 7, 1, 1, 32 * 1024 * 1024),
            single_core(8, 0, 1, 32 * 1024 * 1024),
            single_core(9, 0, 1, 32 * 1024 * 1024),
        ];
        let split =
            SmtPlan::from_cores(&split_hybrid, 0x03FF).expect("two or more P-cores share a domain");
        assert_eq!(split.critical_phases_lps, vec![2, 6]);
        assert_eq!(split.critical_render_lps, vec![4]);

        let two_p_cores: Vec<_> = [raptor[0].clone(), raptor[1].clone()]
            .into_iter()
            .chain(raptor[8..].iter().cloned())
            .collect();
        let plan =
            SmtPlan::from_cores(&two_p_cores, 0x00FF_FFFF).expect("two P-cores plus E-cores");
        assert_eq!(plan.critical_phases_lps, vec![0]);
        assert_eq!(plan.critical_render_lps, vec![2]);
    }

    #[test]
    fn hybrid_excludes_l3_less_lpe_cores_from_all_tiers() {
        let cores = build_cores_from_masks(
            &[
                (1, 0x03),
                (1, 0x0c),
                (0, 0x10),
                (0, 0x20),
                (0, 0x40),
                (0, 0x80),
            ],
            &[(24 * 1024 * 1024, 0x0f)],
        )
        .unwrap();
        let topo = HybridTopology::from_cores(&cores, 0xff).unwrap();
        assert!(topo.is_hybrid);
        assert_eq!(topo.p_lps, [0, 1, 2, 3]);
        assert!(topo.ring_e_lps.is_empty());
        assert_eq!(topo.lpe_lps, [4, 5, 6, 7]);
        for tier in [HybridTier::TierA, HybridTier::TierB, HybridTier::TierC] {
            assert_eq!(topo.tier_mask(tier) & topo.lpe_mask, 0);
            assert_eq!(topo.tier_lps(tier), [0, 1, 2, 3]);
        }
        let plan = SmtPlan::from_cores(&cores, 0xff).unwrap();
        assert_eq!(plan.critical_phases_lps, [0]);
        assert_eq!(plan.critical_render_lps, [2]);
        assert_eq!(plan.background_lps, [0, 1, 2, 3]);
    }

    fn encode_lpi_cores(entries: &[(u8, u64)]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(entries.len() * 48);
        for &(eff, mask) in entries {
            let mut rec = [0u8; 48];
            rec[0..4].copy_from_slice(&RELATION_PROCESSOR_CORE.to_le_bytes());
            rec[4..8].copy_from_slice(&48u32.to_le_bytes());
            rec[9] = eff;
            rec[30..32].copy_from_slice(&1u16.to_le_bytes());
            rec[32..40].copy_from_slice(&mask.to_le_bytes());
            rec[40..42].copy_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&rec);
        }
        buf
    }

    fn encode_lpi_l3_caches(caches: &[(u32, u64)]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(caches.len() * 56);
        for &(size, mask) in caches {
            let mut rec = [0u8; 56];
            rec[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
            rec[4..8].copy_from_slice(&56u32.to_le_bytes());
            rec[8] = 3;
            rec[12..16].copy_from_slice(&size.to_le_bytes());
            rec[38..40].copy_from_slice(&1u16.to_le_bytes());
            rec[40..48].copy_from_slice(&mask.to_le_bytes());
            rec[48..50].copy_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&rec);
        }
        buf
    }

    fn encode_cpuset_inventory(count: u8) -> Vec<u8> {
        let mut buf = Vec::with_capacity(usize::from(count) * 32);
        for lp in 0..count {
            let mut rec = [0u8; 32];
            rec[0..4].copy_from_slice(&32u32.to_le_bytes());
            rec[4..8].copy_from_slice(&CPUSET_TYPE_INFO.to_le_bytes());
            rec[8..12].copy_from_slice(&(256u32 + u32::from(lp)).to_le_bytes());
            rec[12..14].copy_from_slice(&0u16.to_le_bytes());
            rec[14] = lp;
            rec[19] = 0x00;
            buf.extend_from_slice(&rec);
        }
        buf
    }

    #[test]
    fn synthetic_hybrid_and_amd_topologies_lpi_and_cpuset() {
        // 1. Core Ultra 9 185H: 6P/12T (non-contiguous LPs 0-1, 10-19) + 8E (2-9) + 2LP-E (20-21)
        let u185h_cores = [
            (1u8, 0b11u64 << 0),
            (0, 1u64 << 2),
            (0, 1u64 << 3),
            (0, 1u64 << 4),
            (0, 1u64 << 5),
            (0, 1u64 << 6),
            (0, 1u64 << 7),
            (0, 1u64 << 8),
            (0, 1u64 << 9),
            (1, 0b11u64 << 10),
            (1, 0b11u64 << 12),
            (1, 0b11u64 << 14),
            (1, 0b11u64 << 16),
            (1, 0b11u64 << 18),
            (0, 1u64 << 20),
            (0, 1u64 << 21),
        ];
        let u185h_l3 = [(24 * 1024 * 1024u32, (1u64 << 20) - 1)];
        let core_bytes = encode_lpi_cores(&u185h_cores);
        let cache_bytes = encode_lpi_l3_caches(&u185h_l3);
        let all_22 = (1u64 << 22) - 1;
        let topo = HybridTopology::from_lpi_bytes(&core_bytes, &cache_bytes, 0, all_22)
            .expect("185H topology");
        let inv = parse_cpuset_records(&encode_cpuset_inventory(22), 0).expect("185H cpusets");
        assert_eq!(inv.eligible_mask, all_22);
        assert!(topo.is_hybrid);
        assert_eq!(topo.p_phys_cores, 6);
        assert_eq!(topo.p_lps, vec![0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        assert_eq!(topo.ring_e_lps, vec![2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(topo.lpe_lps, vec![20, 21]);
        assert_eq!(topo.tier_lps(HybridTier::TierA), topo.p_lps);
        assert_eq!(topo.tier_mask(HybridTier::TierB), topo.p_mask | topo.ring_e_mask);
        assert_eq!(topo.tier_lps(HybridTier::TierC), topo.ring_e_lps);
        assert_eq!(topo.tier_mask(HybridTier::TierA) & topo.lpe_mask, 0);
        assert_eq!(topo.tier_mask(HybridTier::TierB) & topo.lpe_mask, 0);
        assert_eq!(topo.tier_mask(HybridTier::TierC) & topo.lpe_mask, 0);
        assert_eq!(topo.recommended_subrender_workers(), 5);
        let parsed_cores = build_cores_from_masks(
            &parse_lpi_core_records(&core_bytes, 0).unwrap(),
            &parse_lpi_l3_cache_records(&cache_bytes, 0).unwrap(),
        )
        .unwrap();
        let plan = SmtPlan::from_cores(&parsed_cores, all_22).expect("185H SmtPlan");
        assert_eq!(plan.kind, SmtTopologyKind::Hybrid);
        assert_eq!(plan.critical_phases_lps, vec![0, 12, 16]);
        assert_eq!(plan.critical_render_lps, vec![10, 14, 18]);
        assert_eq!(plan.background_lps, vec![2, 3, 4, 5, 6, 7, 8, 9]);
        assert!(!plan.background_lps.contains(&20) && !plan.background_lps.contains(&21));
        assert_eq!(
            resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan)),
            SmtPolicyMode::Full
        );

        // 2. Core Ultra 9 285K: 8P/8T (no SMT) + 16E/16T
        let mut u285k_cores = Vec::new();
        for p in 0..8u8 {
            u285k_cores.push((1u8, 1u64 << p));
        }
        for e in 0..16u8 {
            u285k_cores.push((0u8, 1u64 << (8 + e)));
        }
        let all_24 = (1u64 << 24) - 1;
        let topo_285k = HybridTopology::from_lpi_bytes(
            &encode_lpi_cores(&u285k_cores),
            &encode_lpi_l3_caches(&[(36 * 1024 * 1024, all_24)]),
            0,
            all_24,
        )
        .expect("285K topology");
        assert!(topo_285k.is_hybrid);
        assert_eq!(topo_285k.p_phys_cores, 8);
        assert_eq!(topo_285k.p_lps.len(), 8);
        assert_eq!(topo_285k.ring_e_lps.len(), 16);
        assert!(topo_285k.lpe_lps.is_empty());
        assert_eq!(topo_285k.recommended_subrender_workers(), 7);
        assert_eq!(topo_285k.tier_lps(HybridTier::TierC), (8..24u8).collect::<Vec<_>>());

        // 3. Core Ultra 5 245K: 6P/6T (no SMT) + 8E/8T
        let mut u245k_cores = Vec::new();
        for p in 0..6u8 {
            u245k_cores.push((1u8, 1u64 << p));
        }
        for e in 0..8u8 {
            u245k_cores.push((0u8, 1u64 << (6 + e)));
        }
        let all_14 = (1u64 << 14) - 1;
        let topo_245k = HybridTopology::from_lpi_bytes(
            &encode_lpi_cores(&u245k_cores),
            &encode_lpi_l3_caches(&[(24 * 1024 * 1024, all_14)]),
            0,
            all_14,
        )
        .expect("245K topology");
        assert!(topo_245k.is_hybrid);
        assert_eq!(topo_245k.p_phys_cores, 6);
        assert_eq!(topo_245k.p_lps.len(), 6);
        assert_eq!(topo_245k.ring_e_lps.len(), 8);
        assert!(topo_245k.lpe_lps.is_empty());
        assert_eq!(topo_245k.recommended_subrender_workers(), 5);
        assert_eq!(topo_245k.tier_lps(HybridTier::TierC), (6..14u8).collect::<Vec<_>>());

        // 4. Intel Core i5-13400: 6P/12T + 4E/4T
        let mut i5_13400_cores = Vec::new();
        for p in 0..6u8 {
            i5_13400_cores.push((1u8, 0b11u64 << (p * 2)));
        }
        for e in 0..4u8 {
            i5_13400_cores.push((0u8, 1u64 << (12 + e)));
        }
        let all_16 = (1u64 << 16) - 1;
        let topo_13400 = HybridTopology::from_lpi_bytes(
            &encode_lpi_cores(&i5_13400_cores),
            &encode_lpi_l3_caches(&[(20 * 1024 * 1024, all_16)]),
            0,
            all_16,
        )
        .expect("i5-13400 topology");
        assert!(topo_13400.is_hybrid);
        assert_eq!(topo_13400.p_phys_cores, 6);
        assert_eq!(topo_13400.p_lps.len(), 12);
        assert_eq!(topo_13400.ring_e_lps, vec![12, 13, 14, 15]);
        assert!(topo_13400.lpe_lps.is_empty());
        assert_eq!(topo_13400.recommended_subrender_workers(), 5);
        assert_eq!(topo_13400.tier_lps(HybridTier::TierC), vec![12, 13, 14, 15]);

        // 5. Ryzen 9 9950X3D (2-CCD: 16T 96 MiB X3D + 16T 32 MiB freq) -> NOT hybrid, stays Prio!
        let r9950_cores: Vec<(u8, u64)> = (0..16u8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let r9950_l3 = [
            (96 * 1024 * 1024u32, 0x0000_FFFFu64),
            (32 * 1024 * 1024u32, 0xFFFF_0000u64),
        ];
        let r9950_cb = encode_lpi_cores(&r9950_cores);
        let r9950_lb = encode_lpi_l3_caches(&r9950_l3);
        let topo_9950 = HybridTopology::from_lpi_bytes(&r9950_cb, &r9950_lb, 0, 0xFFFF_FFFF)
            .expect("9950X3D topology");
        assert!(!topo_9950.is_hybrid);
        assert_eq!(topo_9950.recommended_subrender_workers(), 8);
        let plan_9950 = SmtPlan::from_cores(
            &build_cores_from_masks(
                &parse_lpi_core_records(&r9950_cb, 0).unwrap(),
                &parse_lpi_l3_cache_records(&r9950_lb, 0).unwrap(),
            )
            .unwrap(),
            0xFFFF_FFFF,
        )
        .expect("9950X3D SmtPlan");
        assert_eq!(plan_9950.kind, SmtTopologyKind::MultiCcd);
        assert_eq!(
            resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan_9950)),
            SmtPolicyMode::Prio
        );

        // 6. Ryzen 7 9800X3D (1-CCD: 8C/16T 96 MiB X3D) -> NOT hybrid, stays Prio!
        let r9800_cores: Vec<(u8, u64)> = (0..8u8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let r9800_l3 = [(96 * 1024 * 1024u32, 0xFFFFu64)];
        let r9800_cb = encode_lpi_cores(&r9800_cores);
        let r9800_lb = encode_lpi_l3_caches(&r9800_l3);
        let topo_9800 = HybridTopology::from_lpi_bytes(&r9800_cb, &r9800_lb, 0, 0xFFFF)
            .expect("9800X3D topology");
        assert!(!topo_9800.is_hybrid);
        assert_eq!(topo_9800.recommended_subrender_workers(), 8);
        let plan_9800 = SmtPlan::from_cores(
            &build_cores_from_masks(
                &parse_lpi_core_records(&r9800_cb, 0).unwrap(),
                &parse_lpi_l3_cache_records(&r9800_lb, 0).unwrap(),
            )
            .unwrap(),
            0xFFFF,
        )
        .expect("9800X3D SmtPlan");
        assert_eq!(plan_9800.kind, SmtTopologyKind::SingleCcdSmt);
        assert_eq!(
            resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan_9800)),
            SmtPolicyMode::Prio
        );
    }

    #[test]
    fn topology_4c_missing_l3_and_wine_flat_gracefully_noop() {
        let cores_4c4t: Vec<PhysicalCore> = (0..4u8)
            .map(|c| single_core(c, 0, 0, 8 * 1024 * 1024))
            .collect();
        assert_eq!(SmtPlan::from_cores(&cores_4c4t, 0x0F), None);

        let cores_4c8t: Vec<PhysicalCore> = (0..4u8)
            .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 16 * 1024 * 1024))
            .collect();
        assert_eq!(SmtPlan::from_cores(&cores_4c8t, 0xFF), None);

        let wine_flat: Vec<PhysicalCore> = (0..8u8).map(|c| single_core(c, 0, 0, 0)).collect();
        assert_eq!(SmtPlan::from_cores(&wine_flat, 0xFF), None);

        let no_l3_smt: Vec<PhysicalCore> = (0..8u8)
            .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 0))
            .collect();
        assert_eq!(SmtPlan::from_cores(&no_l3_smt, 0xFFFF), None);
    }

    #[test]
    fn build_cores_from_masks_enforces_disjoint_cores_and_exact_unambiguous_l3() {
        let core_entries: Vec<(u8, u64)> = (0..16u64).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let l3_caches = [
            (96 * 1024 * 1024, 0x0000_FFFFu64),
            (32 * 1024 * 1024, 0xFFFF_0000u64),
        ];
        let built = build_cores_from_masks(&core_entries, &l3_caches).expect("valid dual-CCD");
        assert_eq!(built.len(), 16);

        let partial_l3 = [(96 * 1024 * 1024, 0x5555_5555u64)];
        assert_eq!(build_cores_from_masks(&core_entries, &partial_l3), None);

        let overlapping_l3 = [
            (96 * 1024 * 1024, 0x0003_FFFFu64),
            (32 * 1024 * 1024, 0xFFFF_0000u64),
        ];
        assert_eq!(build_cores_from_masks(&core_entries, &overlapping_l3), None);

        let bad_cores = [(0u8, 0b0011u64), (0u8, 0b0110u64)];
        assert_eq!(
            build_cores_from_masks(&bad_cores, &[(32 * 1024 * 1024, 0xFu64)]),
            None
        );
    }

    #[test]
    fn lpi_and_cpuset_parsers_validate_lengths_duplicates_parked_and_reserved() {
        let mut core_buf = vec![0u8; 96];
        for (i, mask) in [0b0011u64, 0b1100u64].into_iter().enumerate() {
            let off = i * 48;
            core_buf[off..off + 4].copy_from_slice(&RELATION_PROCESSOR_CORE.to_le_bytes());
            core_buf[off + 4..off + 8].copy_from_slice(&48u32.to_le_bytes());
            core_buf[off + 9] = 1;
            core_buf[off + 30..off + 32].copy_from_slice(&1u16.to_le_bytes());
            core_buf[off + 32..off + 40].copy_from_slice(&mask.to_le_bytes());
            core_buf[off + 40..off + 42].copy_from_slice(&0u16.to_le_bytes());
        }
        assert_eq!(
            parse_lpi_core_records(&core_buf, 0),
            Some(vec![(1, 0b0011), (1, 0b1100)])
        );
        assert_eq!(parse_lpi_core_records(&core_buf[..80], 0), None);

        let mut cache_buf = vec![0u8; 56];
        cache_buf[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
        cache_buf[4..8].copy_from_slice(&56u32.to_le_bytes());
        cache_buf[8] = 3;
        cache_buf[12..16].copy_from_slice(&(96u32 * 1024 * 1024).to_le_bytes());
        cache_buf[38..40].copy_from_slice(&1u16.to_le_bytes());
        cache_buf[40..48].copy_from_slice(&0xFFFFu64.to_le_bytes());
        cache_buf[48..50].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(
            parse_lpi_l3_cache_records(&cache_buf, 0),
            Some(vec![(96 * 1024 * 1024, 0xFFFF)])
        );
        cache_buf[38..40].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(
            parse_lpi_l3_cache_records(&cache_buf, 0),
            Some(vec![(96 * 1024 * 1024, 0xFFFF)])
        );
        cache_buf[38..40].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(parse_lpi_l3_cache_records(&cache_buf, 0), None);

        let push_cs = |buf: &mut Vec<u8>, id: u32, lp: u8, flags: u8| {
            let mut rec = [0u8; 32];
            rec[0..4].copy_from_slice(&32u32.to_le_bytes());
            rec[4..8].copy_from_slice(&CPUSET_TYPE_INFO.to_le_bytes());
            rec[8..12].copy_from_slice(&id.to_le_bytes());
            rec[12..14].copy_from_slice(&0u16.to_le_bytes());
            rec[14] = lp;
            rec[19] = flags;
            buf.extend_from_slice(&rec);
        };
        let mut cs_buf = Vec::new();
        push_cs(&mut cs_buf, 256, 0, 0x00);
        push_cs(&mut cs_buf, 257, 1, 0x02); // Allocated to other -> excluded
        push_cs(&mut cs_buf, 258, 2, 0x06); // Allocated to target -> included
        push_cs(&mut cs_buf, 259, 3, 0x01); // Parked -> excluded from eligible_mask
        let inv = parse_cpuset_records(&cs_buf, 0).expect("valid cpuset stream");
        assert_eq!(inv.eligible_mask, (1u64 << 0) | (1u64 << 2));
        assert_eq!(inv.parked_mask, 1u64 << 3);
        assert_eq!(&inv.available_ids[..4], &[256, 0, 258, 259]);

        // Conflicting duplicate LP record (both eligible and parked for LP 0) must be rejected!
        let mut dup_lp = Vec::new();
        push_cs(&mut dup_lp, 256, 0, 0x00);
        push_cs(&mut dup_lp, 260, 0, 0x01);
        assert_eq!(parse_cpuset_records(&dup_lp, 0), None);

        // Duplicate CPU-set ID across two distinct LPs must be rejected!
        let mut dup_id = Vec::new();
        push_cs(&mut dup_id, 256, 0, 0x00);
        push_cs(&mut dup_id, 256, 1, 0x00);
        assert_eq!(parse_cpuset_records(&dup_id, 0), None);
    }

    #[test]
    fn hardware_classes_are_classified_before_process_affinity_filtering() {
        // Core Ultra 9 185H: 6P/12T (0-1, 10-19) + 8E (2-9) + 2LP-E (20-21)
        let u185h_cores = [
            (1u8, 0b11u64 << 0),
            (0, 1u64 << 2),
            (0, 1u64 << 3),
            (0, 1u64 << 4),
            (0, 1u64 << 5),
            (0, 1u64 << 6),
            (0, 1u64 << 7),
            (0, 1u64 << 8),
            (0, 1u64 << 9),
            (1, 0b11u64 << 10),
            (1, 0b11u64 << 12),
            (1, 0b11u64 << 14),
            (1, 0b11u64 << 16),
            (1, 0b11u64 << 18),
            (0, 1u64 << 20),
            (0, 1u64 << 21),
        ];
        let u185h_l3 = [(24 * 1024 * 1024u64, (1u64 << 20) - 1)];
        let ring_e_mask = 0xFFu64 << 2;
        let lpe_mask = (1u64 << 20) | (1u64 << 21);

        // Mask off ALL P-cores, leaving Ring-E + LP-E. Must NOT promote Ring-E to P!
        let no_p_mask = ring_e_mask | lpe_mask;
        let topo_no_p = HybridTopology::from_masks(&u185h_cores, &u185h_l3, no_p_mask)
            .expect("hybrid topology remains hybrid when P-cores masked");
        assert!(topo_no_p.is_hybrid);
        assert_eq!(topo_no_p.p_phys_cores, 0);
        assert_eq!(topo_no_p.p_mask, 0);
        assert_eq!(topo_no_p.ring_e_mask, ring_e_mask);
        assert_eq!(topo_no_p.lpe_mask, lpe_mask);
        assert_eq!(topo_no_p.tier_mask(HybridTier::TierA), 0);
        assert_eq!(topo_no_p.tier_mask(HybridTier::TierB), ring_e_mask);
        assert_eq!(topo_no_p.tier_mask(HybridTier::TierC), ring_e_mask);

        let parsed = build_cores_from_masks(&u185h_cores, &u185h_l3).unwrap();
        assert_eq!(
            SmtPlan::from_cores(&parsed, no_p_mask),
            None,
            "SmtPlan must not promote Ring-E to P when P-cores are masked off"
        );

        // Mask down to ONLY LP-E cores: must NOT report homogeneous or yield any eligible tier.
        let topo_lpe_only = HybridTopology::from_masks(&u185h_cores, &u185h_l3, lpe_mask)
            .expect("LP-E-only subset stays classified as hybrid");
        assert!(topo_lpe_only.is_hybrid);
        assert_eq!(topo_lpe_only.p_mask, 0);
        assert_eq!(topo_lpe_only.ring_e_mask, 0);
        assert_eq!(topo_lpe_only.lpe_mask, lpe_mask);
        assert_eq!(topo_lpe_only.tier_mask(HybridTier::TierA), 0);
        assert_eq!(topo_lpe_only.tier_mask(HybridTier::TierB), 0);
        assert_eq!(topo_lpe_only.tier_mask(HybridTier::TierC), 0);
        assert_eq!(SmtPlan::from_cores(&parsed, lpe_mask), None);

        // Incomplete hybrid topology where max-class P cores lack an L3 cache record must be rejected.
        let incomplete_cores = [
            (1u8, 0b11u64 << 0),
            (1, 0b11u64 << 2),
            (0, 1u64 << 4),
            (0, 1u64 << 5),
        ];
        assert_eq!(
            HybridTopology::from_masks(&incomplete_cores, &[], 0x3F),
            None,
            "L3-less max-class cores must never leak into Tier A"
        );
    }

    #[test]
    fn intersect_live_cpuset_mask_never_widens_restrictions_and_intersects_dpc_shield() {
        let tier_a = 0b1111_1111u64; // LPs 0..7
        let proc_mask = 0b1111_1111u64;
        let thread_mask = 0b1111_1100u64; // thread hard-restricted off LPs 0..1
        let eligible_mask = 0b0111_1111u64; // LP 7 parked/reserved
        let proc_default_cpuset = 0b0011_1111u64; // inherited process-default restricts to LPs 0..5

        let eff = intersect_live_cpuset_mask(
            tier_a,
            proc_mask,
            thread_mask,
            eligible_mask,
            proc_default_cpuset,
        );
        assert_eq!(eff, 0b0011_1100u64, "must intersect all live constraints");

        // Subsequent DPC shield excluding core 0 (LPs 0..1) applied over existing Tier A (LPs 0..3)
        // keeps intersection inside Tier A rather than widening to Ring-E!
        let existing_tier_a = 0b0000_1111u64;
        let dpc_shield = 0b1111_1100u64;
        let shielded = intersect_live_cpuset_mask(
            dpc_shield,
            0xFFFF,
            0xFFFF,
            0xFFFF,
            existing_tier_a,
        );
        assert_eq!(shielded, 0b0000_1100u64);
    }
    #[cfg(windows)]
    #[test]
    fn priority_only_restores_the_former_owner_on_cross_thread_handoff() {
        use std::sync::{Arc, mpsc::channel};
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority,
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };

        let role = Arc::new(Mutex::new(None));
        let old_role = Arc::clone(&role);
        let (claimed, wait_claimed) = channel();
        let (handed_off, wait_handoff) = channel();
        let first = std::thread::spawn(move || {
            let thread = unsafe { GetCurrentThread() };
            assert_ne!(
                unsafe { SetThreadPriority(thread, THREAD_PRIORITY_NORMAL) },
                0
            );
            claim_critical_role(
                &mut old_role.lock().unwrap(),
                unsafe { GetCurrentThreadId() },
                ThreadRole::CriticalRender,
                "RENDER",
                false,
            );
            claimed.send(unsafe { GetThreadPriority(thread) }).unwrap();
            wait_handoff.recv().unwrap();
            unsafe { GetThreadPriority(thread) }
        });

        assert_eq!(wait_claimed.recv().unwrap(), THREAD_PRIORITY_ABOVE_NORMAL);
        claim_critical_role(
            &mut role.lock().unwrap(),
            unsafe { GetCurrentThreadId() },
            ThreadRole::CriticalRender,
            "RENDER",
            false,
        );
        handed_off.send(()).unwrap();
        assert_eq!(first.join().unwrap(), THREAD_PRIORITY_NORMAL);
        assert!(release_owner(&mut role.lock().unwrap()));
    }
    #[cfg(windows)]
    #[test]
    fn background_priority_is_restored_on_job_exit() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            THREAD_PRIORITY_NORMAL,
        };

        let thread = unsafe { GetCurrentThread() };
        assert_ne!(
            unsafe { SetThreadPriority(thread, THREAD_PRIORITY_NORMAL) },
            0
        );
        let policy = BackgroundThreadPolicy {
            prior: None,
            prior_priority: enter_background_priority(),
            _thread_local: PhantomData,
        };
        assert_eq!(
            unsafe { GetThreadPriority(thread) },
            THREAD_PRIORITY_BELOW_NORMAL
        );
        drop(policy);
        assert_eq!(unsafe { GetThreadPriority(thread) }, THREAD_PRIORITY_NORMAL);
    }
}
