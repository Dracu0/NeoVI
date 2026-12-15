import type { Hardware, LaunchOptions } from './types'

export type CompileWarningField = 'prepareMode' | 'lazyPipelines' | 'subrenderWorkers' | 'asyncCompute'

export interface CompileWarning {
  field: CompileWarningField
  severity: 'warn' | 'high'
  message: string
  params: (string | number)[]
}

export interface CompileWorkerEstimate {
  ramGib: number | null
  availRamGib: number | null
  availCommitGib: number | null
  headroomGib: number | null
  memoryCap: number
  steadyWorkers: number
  holdWorkers: number
  effectiveHoldWorkers: number
  throttledLimit: 1 | 2 | null
}

const GIB = 1024 ** 3
const AMD_VENDOR_ID = 0x1002
// Mirrors `crates/larp-gpu/src/pipeline/make.rs` (`PHYS_PER_WORKER`, `CRITICAL_BYTES`, `COMMIT_LOW_BYTES`).
const PHYS_PER_WORKER_GIB = 1.5
const CRITICAL_GIB = 1
const COMMIT_LOW_GIB = 2
const THROTTLED_WORKERS = 2

export function memoryCapFor(ramGib: number | null): number {
  if (ramGib == null) return 8
  if (ramGib <= 16) return 4
  if (ramGib <= 24) return 6
  if (ramGib <= 32) return 8
  if (ramGib <= 64) return 16
  return 24
}

export function compileWorkerEstimate(hardware: Hardware | null | undefined): CompileWorkerEstimate | null {
  if (!hardware) return null
  const logical = Math.max(1, hardware.logicalCores)
  const ramGib =
    hardware.totalRamBytes != null && hardware.totalRamBytes > 0
      ? Math.floor(hardware.totalRamBytes / GIB)
      : null
  const availRamGib =
    hardware.availRamBytes != null && hardware.availRamBytes >= 0
      ? hardware.availRamBytes / GIB
      : null
  const availCommitGib =
    hardware.availCommitBytes != null && hardware.availCommitBytes >= 0
      ? hardware.availCommitBytes / GIB
      : null
  const headroomGib =
    availRamGib != null && availCommitGib != null
      ? Math.min(availRamGib, availCommitGib)
      : (availRamGib ?? availCommitGib)
  const memCap = memoryCapFor(ramGib)
  const amdCap = hardware.vendorId === AMD_VENDOR_ID ? 8 : Infinity
  const steadyWorkers = Math.max(2, Math.min(Math.max(2, Math.min(24, Math.floor((logical * 3) / 4))), memCap, amdCap))
  const holdWorkers = Math.max(steadyWorkers, Math.min(Math.max(2, Math.min(24, logical)), memCap, amdCap))
  const startCap =
    availRamGib != null
      ? Math.max(THROTTLED_WORKERS, Math.floor(availRamGib / PHYS_PER_WORKER_GIB))
      : Infinity
  const effectiveHoldWorkers = Math.min(holdWorkers, startCap)
  const throttledLimit: 1 | 2 | null =
    headroomGib == null
      ? null
      : headroomGib < CRITICAL_GIB
        ? 1
        : headroomGib < COMMIT_LOW_GIB
          ? 2
          : null

  return {
    ramGib,
    availRamGib,
    availCommitGib,
    headroomGib,
    memoryCap: memCap,
    steadyWorkers,
    holdWorkers,
    effectiveHoldWorkers,
    throttledLimit,
  }
}

export function isReleaseBuildId(id: string | null | undefined): id is string {
  return typeof id === 'string' && /^[0-9a-f]{12}-\d{14}$/i.test(id)
}

export function coreBuildMismatch(
  launcherBuildId: string | null | undefined,
  coreBuildId: string | null | undefined,
): boolean {
  return isReleaseBuildId(launcherBuildId) && isReleaseBuildId(coreBuildId) && launcherBuildId !== coreBuildId
}

export function evaluateCompileWarnings(
  launch: Pick<LaunchOptions, 'prepareMode' | 'lazyPipelines' | 'subrenderWorkers' | 'asyncCompute'>,
  hardware: Hardware | null | undefined,
): CompileWarning[] {
  const warnings: CompileWarning[] = []
  const est = compileWorkerEstimate(hardware)
  const logical = hardware ? Math.max(1, hardware.logicalCores) : null

  if (est && launch.prepareMode === 'full') {
    if (est.throttledLimit != null && est.headroomGib != null) {
      warnings.push({
        field: 'prepareMode',
        severity: 'high',
        message: 'Very low free memory ({0} GiB available). Full preparation will throttle compilation (max {1}). Close background apps, use Balanced or Fast, or enable Lazy Pipeline Compilation.',
        params: [est.headroomGib.toFixed(1), est.throttledLimit],
      })
    } else if (est.ramGib != null && est.ramGib <= 16) {
      warnings.push({
        field: 'prepareMode',
        severity: 'warn',
        message: 'Slow on this PC ({0} GiB RAM, up to {1} compile workers). Full preparation queues all pipelines upfront. Consider Balanced, Fast, or Lazy Pipeline Compilation.',
        params: [est.ramGib, est.effectiveHoldWorkers],
      })
    } else if (est.availRamGib != null && est.availRamGib < 6) {
      warnings.push({
        field: 'prepareMode',
        severity: 'warn',
        message: 'Low free memory ({0} GiB available, up to {1} compile workers). Full preparation may stall longer on startup unless you close background apps or use Balanced or Fast.',
        params: [est.availRamGib.toFixed(1), est.effectiveHoldWorkers],
      })
    } else if (logical != null && logical <= 8) {
      warnings.push({
        field: 'prepareMode',
        severity: 'warn',
        message: 'Slow on this PC ({0} CPU threads, up to {1} compile workers). Full preparation queues all pipelines upfront. Consider Balanced, Fast, or Lazy Pipeline Compilation.',
        params: [logical, est.effectiveHoldWorkers],
      })
    } else if (est.ramGib != null && est.ramGib <= 24 && logical != null && logical >= 12) {
      warnings.push({
        field: 'prepareMode',
        severity: 'warn',
        message: 'Slow on this PC ({0} GiB RAM, up to {1} compile workers). Full preparation queues all pipelines upfront. Consider Balanced, Fast, or Lazy Pipeline Compilation.',
        params: [est.ramGib, est.effectiveHoldWorkers],
      })
    } else if (hardware?.vendorId === AMD_VENDOR_ID && logical != null && logical > 8) {
      warnings.push({
        field: 'prepareMode',
        severity: 'warn',
        message: 'Full preparation is capped at {0} compile workers on AMD GPUs and may take longer on high-core CPUs.',
        params: [est.effectiveHoldWorkers],
      })
    }
  }

  if (est && !launch.lazyPipelines) {
    if (est.throttledLimit != null && est.headroomGib != null) {
      warnings.push({
        field: 'lazyPipelines',
        severity: 'high',
        message: 'Very low free memory ({0} GiB available). Disabling Lazy Pipeline Compilation queues all pipelines upfront and will throttle compilation (max {1}).',
        params: [est.headroomGib.toFixed(1), est.throttledLimit],
      })
    } else if (
      (est.ramGib != null && est.ramGib <= 16) ||
      (est.availRamGib != null && est.availRamGib < 6) ||
      (logical != null && logical <= 8)
    ) {
      warnings.push({
        field: 'lazyPipelines',
        severity: 'warn',
        message: 'Compiling all pipelines upfront can add long startup waits on this PC (up to {0} compile workers). Turn this on or use Balanced or Fast preparation.',
        params: [est.effectiveHoldWorkers],
      })
    }
  }

  if (launch.subrenderWorkers > 5) {
    if (launch.asyncCompute) {
      warnings.push({
        field: 'subrenderWorkers',
        severity: 'warn',
        message: 'Values above 5 disable Async Compute Queue (1 + {0} × 2 > 12 context slots). Set to 5 to keep async compute active.',
        params: [launch.subrenderWorkers],
      })
      warnings.push({
        field: 'asyncCompute',
        severity: 'warn',
        message: 'Turned off at launch because Rendering threads is {0} (needs 5 to fit within 12 context slots).',
        params: [launch.subrenderWorkers],
      })
    }
    if (logical != null && launch.subrenderWorkers > Math.max(5, Math.floor(logical / 2))) {
      warnings.push({
        field: 'subrenderWorkers',
        severity: 'warn',
        message: 'Using {0} recording threads on a {1}-thread CPU leaves fewer cores for shader compilation and frame work.',
        params: [launch.subrenderWorkers, logical],
      })
    }
  }

  return warnings
}

export interface RecommendedLaunchConfig {
  prepareMode: LaunchOptions['prepareMode']
  lazyPipelines: boolean
  subrenderWorkers: number
}

/** Mirrors `pcsetup::recommended_launch_config` (Rust). */
export function recommendedLaunchConfig(
  hardware: Hardware | null | undefined,
  asyncCompute: boolean,
): RecommendedLaunchConfig | null {
  if (!hardware) return null
  const est = compileWorkerEstimate(hardware)
  const logical = Math.max(1, hardware.logicalCores)
  const constrained =
    (est?.ramGib != null && est.ramGib <= 16) ||
    logical <= 8 ||
    (est?.headroomGib != null && est.headroomGib < 6)
  const midTier = (est?.ramGib != null && est.ramGib <= 24) || logical <= 12
  const amd = hardware.vendorId === AMD_VENDOR_ID

  let prepareMode: LaunchOptions['prepareMode'] = 'full'
  let lazyPipelines = false
  if (est?.headroomGib != null && est.headroomGib < 2) {
    prepareMode = 'fast'
    lazyPipelines = true
  } else if (constrained || (est?.ramGib != null && est.ramGib <= 24)) {
    prepareMode = 'balanced'
    lazyPipelines = true
  } else if (midTier || amd) {
    prepareMode = 'balanced'
    lazyPipelines = false
  }

  const subrenderWorkers = asyncCompute
    ? 5
    : Math.max(5, Math.min(8, Math.floor(logical / 2)))

  return { prepareMode, lazyPipelines, subrenderWorkers }
}

export function matchesRecommendedLaunch(
  launch: Pick<LaunchOptions, 'prepareMode' | 'lazyPipelines' | 'subrenderWorkers'>,
  rec: RecommendedLaunchConfig,
): boolean {
  return (
    launch.prepareMode === rec.prepareMode &&
    launch.lazyPipelines === rec.lazyPipelines &&
    launch.subrenderWorkers === rec.subrenderWorkers
  )
}

export function fieldCompileWarnings(
  field: CompileWarningField | string,
  warnings: CompileWarning[],
): CompileWarning[] {
  return warnings.filter(w => w.field === field)
}
