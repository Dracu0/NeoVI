import assert from 'node:assert/strict'
import test from 'node:test'
import { rtxSeries, runtimePlan } from '../src/runtimePlan.ts'

const hw = (gpu) => ({
  gpu,
  vendorId: 0x10de,
  vramBytes: 12 * 1024 ** 3,
  logicalCores: 16,
  os: 'Windows 11',
  totalRamBytes: 32 * 1024 ** 3,
  availRamBytes: 16 * 1024 ** 3,
  availCommitBytes: 16 * 1024 ** 3,
})

test('rtxSeries matches dlss/nr/runtime.rs for consumer and workstation RTX cards', () => {
  assert.equal(rtxSeries(hw('NVIDIA GeForce RTX 5090')), 50)
  assert.equal(rtxSeries(hw('NVIDIA RTX PRO 6000 Blackwell Workstation Edition')), 50)
  assert.equal(rtxSeries(hw('NVIDIA RTX PRO 4000 Blackwell SFF Edition')), 50)
  assert.equal(rtxSeries(hw('NVIDIA GeForce RTX 4070 SUPER')), 40)
  assert.equal(rtxSeries(hw('NVIDIA RTX 4000 Ada Generation')), 40)
  assert.equal(rtxSeries(hw('NVIDIA RTX 4000 SFF Ada Generation')), 40)
  assert.equal(rtxSeries(hw('NVIDIA GeForce RTX 3080')), 30)
  assert.equal(rtxSeries(hw('NVIDIA RTX A4500')), 30)
  assert.equal(rtxSeries(hw('NVIDIA RTX A2000 12GB')), 30)
  assert.equal(rtxSeries(hw('NVIDIA GeForce RTX 2080 Ti')), 20)
  assert.equal(rtxSeries(hw('NVIDIA RTX 5000')), null)
  assert.equal(rtxSeries(hw('NVIDIA GeForce GTX 1080 Ti')), null)
})

test('runtimePlan selects signed vs compat DLSS 5 NR runtime for workstation RTX cards', () => {
  const packages = [
    { id: 'agility', status: 'Verified' },
    { id: 'sdl', status: 'Verified' },
    { id: 'dlss', status: 'Verified' },
    { id: 'dlss-nr', status: 'Missing' },
    { id: 'dlss-nr-compat', status: 'Missing' },
  ]
  const sel = { upscaler: 'dlss', generator: 'default', generation: 'off', rr: 'off', neuralRendering: 'on', int8: false, unlocker: false }
  assert.ok(runtimePlan(packages, hw('NVIDIA RTX PRO 6000 Blackwell Workstation Edition'), sel).recommended.some(p => p.id === 'dlss-nr'))
  assert.ok(runtimePlan(packages, hw('NVIDIA RTX 4000 Ada Generation'), sel).recommended.some(p => p.id === 'dlss-nr-compat'))
  assert.ok(runtimePlan(packages, hw('NVIDIA RTX A4500'), sel).recommended.some(p => p.id === 'dlss-nr-compat'))
})
