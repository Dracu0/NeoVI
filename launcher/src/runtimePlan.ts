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

export function rtxSeries(gpu?: Hardware): 50 | 40 | 30 | 20 | null {
  if (vendor(gpu) !== 'nvidia') return null
  const match = /(?:^|\s)GeForce\s+RTX\s+([2-5])0[1-9]\d(?:\s*(?:Ti|D|SUPER))?(?:\s|$)/i.exec(gpu?.gpu ?? '')
  return match ? (Number(match[1]) * 10 as 50 | 40 | 30 | 20) : null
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
