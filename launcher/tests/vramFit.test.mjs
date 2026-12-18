import assert from 'node:assert/strict'
import test from 'node:test'
import { estimateVramFit, planVramTrim } from '../src/vramFit.ts'

const GiB = 1024 ** 3

test('estimateVramFit reports comfortable fit on 12 GB Series X 1440p Quality and pressure on 8 GB 4K Native', () => {
  const ok = estimateVramFit({
    vramBytes: 12 * GiB,
    consoleProfile: 'series-x',
    resolution: '2560x1440',
    upscaler: 'dlss',
    upscalerMode: 'quality',
    rayReconstruction: 'off',
    frameGeneration: 'off',
    keptMipsMb: null,
  })
  assert.ok(ok)
  assert.equal(ok.tone, 'ok')
  assert.equal(ok.canTrim, false)

  const heavy = estimateVramFit({
    vramBytes: 8 * GiB,
    consoleProfile: 'series-x',
    resolution: '3840x2160',
    upscaler: 'dlss',
    upscalerMode: 'native',
    rayReconstruction: 'on',
    frameGeneration: '2x',
    keptMipsMb: 1536,
  })
  assert.ok(heavy)
  assert.equal(heavy.tone, 'bad')
  assert.equal(heavy.canTrim, true)

  const trim = planVramTrim({
    vramBytes: 8 * GiB,
    consoleProfile: 'series-x',
    resolution: '3840x2160',
    upscaler: 'dlss',
    upscalerMode: 'native',
    rayReconstruction: 'on',
    frameGeneration: '2x',
    keptMipsMb: 1536,
  })
  assert.equal(trim.console, 'series-s')
  assert.equal(trim.ray_reconstruction, 'off')
  assert.equal(trim.keptMipsMb, 512)
})
