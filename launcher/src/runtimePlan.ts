import type { Hardware, Package } from './types'

export function vendor(gpu?: Hardware): 'nvidia' | 'amd' | 'intel' | 'unknown' {
  switch (gpu?.vendorId) {
    case 0x10de: return 'nvidia'
    case 0x1002: return 'amd'
    case 0x8086: return 'intel'
  }
  const name = gpu?.gpu ?? ''
  if (/nvidia|geforce|rtx|gtx/i.test(name)) return 'nvidia'
  if (/amd|radeon/i.test(name)) return 'amd'
  if (/intel|\barc\b/i.test(name)) return 'intel'
  return 'unknown'
}

// Kept in sync with `crates/larp-gpu/src/dlss/nr/runtime.rs::workstation_card`.
// Workstation numbers overlap across architectures, so require full family branding
// (never bare "RTX 5000").
function workstationRtxSeries(words: string[]): 50 | 40 | 30 | null {
  const joined = words.join(' ')
  if (
    joined === 'PRO 6000 BLACKWELL WORKSTATION EDITION' ||
    joined === 'PRO 6000 BLACKWELL MAX-Q WORKSTATION EDITION' ||
    joined === 'PRO 4000 BLACKWELL SFF EDITION'
  ) {
    return 50
  }
  const base = [...words]
  if (base.length >= 2 && (base[base.length - 2] === 'LAPTOP' || base[base.length - 2] === 'MOBILE') && base[base.length - 1] === 'GPU') {
    base.splice(-2, 2)
  } else if (base.length >= 1 && (base[base.length - 1] === 'LAPTOP' || base[base.length - 1] === 'MOBILE')) {
    base.pop()
  }
  const norm = base.join(' ')
  if (/^(?:A400|A500|A1000|A2000|A3000|A4000|A4500|A5000|A5500|A6000|A1000 6GB|A2000 (?:8GB|12GB)|A3000 12GB)$/.test(norm)) {
    return 30
  }
  if (/^(?:(?:2000|3000|3500|4000|5000|6000) ADA|4000 SFF ADA)(?: GENERATION)?$/.test(norm)) {
    return 40
  }
  if (/^PRO (?:500|1000|2000|3000|4000|4500|5000|6000) BLACKWELL(?: GENERATION)?$/.test(norm)) {
    return 50
  }
  return null
}

export function rtxSeries(gpu?: Hardware): 50 | 40 | 30 | 20 | null {
  if (vendor(gpu) !== 'nvidia') return null
  const name = (gpu?.gpu ?? '').trim()
  const match = /(?:^|\s)GeForce\s+RTX\s+([2-5])0[1-9]\d(?:\s*(?:Ti|D|SUPER))?(?:\s|$)/i.exec(name)
  if (match) return Number(match[1]) * 10 as 50 | 40 | 30 | 20
  const words = name.toUpperCase().split(/\s+/).filter(Boolean)
  if (words[0] === 'RTX') return workstationRtxSeries(words.slice(1))
  if (words[0] === 'NVIDIA' && words[1] === 'RTX') return workstationRtxSeries(words.slice(2))
  return null
}

interface Selection {
  upscaler: string
  generator: string
  generation: string
  rr: string
  neuralRendering?: string
  int8: boolean
  unlocker: boolean
}

export function runtimePlan(packages: Package[], gpu: Hardware | undefined, selected: Selection) {
  const target = vendor(gpu)
  const rtx = target === 'nvidia'
  const automatic = rtx ? 'dlss' : 'fsr'
  const provider = (value: string) =>
    value === 'default' || (!rtx && value === 'dlss') ? automatic : value
  const up = provider(selected.upscaler)
  const fg = provider(selected.generator)
  const wanted = new Set(['agility', 'sdl'])
  if (up !== 'off') wanted.add(up)
  if (up === 'dlss') {
    if (selected.rr === 'on') wanted.add('dlss-rr')
    if (selected.int8) wanted.add('dlss-int8')
  }
  if (selected.neuralRendering === 'on' && up !== 'off') {
    const series = rtxSeries(gpu)
    if (series === 50) wanted.add('dlss-nr')
    else if (series === 20 || series === 30 || series === 40) wanted.add('dlss-nr-compat')
  }
  if (!['default', 'off'].includes(selected.generation)) {
    wanted.add(fg)
    if (fg === 'dlss') {
      wanted.add('streamline')
      if (selected.unlocker && rtxSeries(gpu) !== 50) wanted.add('mfg')
    }
  }
  const recommended = packages.filter(pkg => wanted.has(pkg.id))
  const optional = packages.filter(pkg => !wanted.has(pkg.id))
  const pending = recommended.filter(pkg => pkg.status !== 'Verified')
  return { recommended, optional, pending, verified: recommended.length - pending.length }
}
