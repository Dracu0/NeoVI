/**
 * Conservative VRAM footprint estimator and 1-click Trim-to-Fit planner for
 * Play / Quick Settings. Pure TypeScript so Node unit tests run directly.
 */

export type VramFitTone = 'ok' | 'warn' | 'bad'

export interface VramFitInput {
  vramBytes: number | null | undefined
  consoleProfile: string
  resolution: string
  upscaler: string
  upscalerMode: string
  rayReconstruction: string
  frameGeneration: string
  keptMipsMb: number | null
}

export interface VramFitEstimate {
  estimatedGb: number
  budgetGb: number
  ratio: number
  percent: number
  tone: VramFitTone
  canTrim: boolean
}

export interface TrimPlan {
  console?: 'series-s'
  resolution?: string
  upscaler_mode?: string
  ray_reconstruction?: 'off'
  frame_generation?: 'off'
  keptMipsMb?: number | null
}

function parseResolutionPixels(res: string, consoleProfile: string): number {
  const m = /^(\d{3,4})x(\d{3,4})$/i.exec(res.trim())
  if (m) return Number(m[1]) * Number(m[2])
  return consoleProfile === 'series-s' ? 1920 * 1080 : 3840 * 2160
}

function scaleFactor(upscaler: string, mode: string): number {
  if (upscaler === 'off') return 0.67
  switch (mode) {
    case 'native': return 1.0
    case 'ultra quality': return 0.77
    case 'quality': return 0.67
    case 'balanced': return 0.58
    case 'performance': return 0.5
    case 'ultra performance': return 0.33
    default: return 0.5
  }
}

export function estimateVramFit(input: VramFitInput): VramFitEstimate | null {
  if (input.vramBytes == null || input.vramBytes <= 0) return null
  const totalGb = input.vramBytes / (1024 ** 3)
  const osReserve = Math.min(1.5, Math.max(0.6, totalGb * 0.1))
  const budgetGb = Math.max(1, totalGb - osReserve)

  const seriesX = input.consoleProfile !== 'series-s'
  let estGb = seriesX ? 6.4 : 4.5

  const outPixels = parseResolutionPixels(input.resolution, input.consoleProfile)
  const scale = scaleFactor(input.upscaler, input.upscalerMode)
  const renderMpx = (outPixels * scale * scale) / 1_000_000
  const outMpx = outPixels / 1_000_000

  estGb += Math.max(0, renderMpx - 1.0) * 0.28
  estGb += Math.max(0, outMpx - 2.07) * 0.16

  if (input.rayReconstruction === 'on') estGb += 0.55
  if (!['default', 'off'].includes(input.frameGeneration)) estGb += 0.45
  if (input.keptMipsMb != null && input.keptMipsMb > 512) {
    estGb += (input.keptMipsMb - 512) / 1024
  }

  const ratio = estGb / budgetGb
  const tone: VramFitTone = ratio <= 0.85 ? 'ok' : ratio <= 1.0 ? 'warn' : 'bad'
  const trim = planVramTrim(input, estGb, budgetGb)
  return {
    estimatedGb: Math.round(estGb * 10) / 10,
    budgetGb: Math.round(budgetGb * 10) / 10,
    ratio,
    percent: Math.min(100, Math.round(ratio * 100)),
    tone,
    canTrim: Object.keys(trim).length > 0 && tone !== 'ok',
  }
}

export function planVramTrim(input: VramFitInput, estGb?: number, budgetGb?: number): TrimPlan {
  const totalGb = (input.vramBytes ?? 0) / (1024 ** 3)
  if (totalGb <= 0) return {}
  const target = budgetGb ?? Math.max(1, totalGb - Math.min(1.5, Math.max(0.6, totalGb * 0.1)))
  let current = estGb ?? (estimateVramFit(input)?.estimatedGb ?? 0)
  const goal = target * 0.85
  if (current <= goal) return {}

  const plan: TrimPlan = {}
  if (input.keptMipsMb != null && input.keptMipsMb > 512) {
    plan.keptMipsMb = 512
    current -= (input.keptMipsMb - 512) / 1024
  }
  if (current > goal && input.rayReconstruction === 'on') {
    plan.ray_reconstruction = 'off'
    current -= 0.55
  }
  if (current > goal && input.upscaler !== 'off' && ['native', 'ultra quality', 'quality'].includes(input.upscalerMode)) {
    plan.upscaler_mode = totalGb <= 8.5 ? 'performance' : 'balanced'
    current -= 0.7
  }
  if (current > goal && input.consoleProfile !== 'series-s' && totalGb <= 10.5) {
    plan.console = 'series-s'
    current -= 1.9
  }
  if (current > goal && !['default', 'off'].includes(input.frameGeneration) && totalGb <= 8.5) {
    plan.frame_generation = 'off'
  }
  return plan
}
