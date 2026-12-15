import assert from 'node:assert/strict'
import test from 'node:test'
import {
  compileWorkerEstimate,
  coreBuildMismatch,
  evaluateCompileWarnings,
  fieldCompileWarnings,
  matchesRecommendedLaunch,
  recommendedLaunchConfig,
} from '../src/compileWarnings.ts'

const GIB = 1024 ** 3

test('compileWorkerEstimate matches runtime RAM, free-RAM, and AMD caps', () => {
  const laptop16 = compileWorkerEstimate({
    gpu: 'RTX 3060 Laptop GPU',
    vendorId: 0x10de,
    vramBytes: 6 * GIB,
    logicalCores: 12,
    os: 'Windows 11',
    totalRamBytes: 15.8 * GIB,
    availRamBytes: 7.7 * GIB,
    availCommitBytes: 19 * GIB,
  })
  assert.equal(laptop16.ramGib, 15)
  assert.equal(laptop16.memoryCap, 4)
  assert.equal(laptop16.steadyWorkers, 4)
  assert.equal(laptop16.effectiveHoldWorkers, 4)
  assert.equal(laptop16.throttledLimit, null)

  const lowMem = compileWorkerEstimate({
    gpu: 'RTX 4070',
    vendorId: 0x10de,
    vramBytes: 12 * GIB,
    logicalCores: 16,
    os: 'Windows 11',
    totalRamBytes: 31.8 * GIB,
    availRamBytes: 1.4 * GIB,
    availCommitBytes: 12 * GIB,
  })
  assert.equal(lowMem.memoryCap, 8)
  assert.equal(lowMem.effectiveHoldWorkers, 2)
  assert.equal(lowMem.throttledLimit, 2)

  const critical = compileWorkerEstimate({
    gpu: 'RTX 4070',
    vendorId: 0x10de,
    vramBytes: 12 * GIB,
    logicalCores: 16,
    os: 'Windows 11',
    totalRamBytes: 31.8 * GIB,
    availRamBytes: 0.9 * GIB,
    availCommitBytes: 12 * GIB,
  })
  assert.equal(critical.throttledLimit, 1)

  const amdHighCore = compileWorkerEstimate({
    gpu: 'RX 7900 XTX',
    vendorId: 0x1002,
    vramBytes: 24 * GIB,
    logicalCores: 24,
    os: 'Windows 11',
    totalRamBytes: 63.8 * GIB,
    availRamBytes: 40 * GIB,
    availCommitBytes: 60 * GIB,
  })
  assert.equal(amdHighCore.steadyWorkers, 8)
  assert.equal(amdHighCore.effectiveHoldWorkers, 8)
})

test('evaluateCompileWarnings fires live for constrained PCs and clears when fixed', () => {
  const hw16 = {
    gpu: 'RTX 3060 Laptop GPU',
    vendorId: 0x10de,
    vramBytes: 6 * GIB,
    logicalCores: 12,
    os: 'Windows 11',
    totalRamBytes: 15.8 * GIB,
    availRamBytes: 7.7 * GIB,
    availCommitBytes: 19 * GIB,
  }
  const initial = evaluateCompileWarnings(
    { prepareMode: 'full', lazyPipelines: false, subrenderWorkers: 8, asyncCompute: true },
    hw16,
  )
  assert.equal(fieldCompileWarnings('prepareMode', initial).length, 1)
  assert.equal(fieldCompileWarnings('prepareMode', initial)[0].severity, 'warn')
  assert.equal(fieldCompileWarnings('lazyPipelines', initial).length, 1)
  assert.equal(fieldCompileWarnings('subrenderWorkers', initial).length, 2)
  assert.equal(fieldCompileWarnings('asyncCompute', initial).length, 1)

  const fixed = evaluateCompileWarnings(
    { prepareMode: 'balanced', lazyPipelines: true, subrenderWorkers: 5, asyncCompute: true },
    hw16,
  )
  assert.deepEqual(fixed, [])

  const highSeverity = evaluateCompileWarnings(
    { prepareMode: 'full', lazyPipelines: false, subrenderWorkers: 5, asyncCompute: true },
    { ...hw16, availRamBytes: 0.9 * GIB },
  )
  assert.equal(fieldCompileWarnings('prepareMode', highSeverity)[0].severity, 'high')
  assert.equal(fieldCompileWarnings('lazyPipelines', highSeverity)[0].severity, 'high')
  assert.deepEqual(fieldCompileWarnings('prepareMode', highSeverity)[0].params, ['0.9', 1])

  const amdWarn = evaluateCompileWarnings(
    { prepareMode: 'full', lazyPipelines: true, subrenderWorkers: 5, asyncCompute: true },
    {
      gpu: 'RX 7900 XTX',
      vendorId: 0x1002,
      vramBytes: 24 * GIB,
      logicalCores: 24,
      os: 'Windows 11',
      totalRamBytes: 63.8 * GIB,
      availRamBytes: 40 * GIB,
      availCommitBytes: 60 * GIB,
    },
  )
  assert.equal(fieldCompileWarnings('prepareMode', amdWarn).length, 1)
  assert.deepEqual(fieldCompileWarnings('prepareMode', amdWarn)[0].params, [8])

  const beefy = evaluateCompileWarnings(
    { prepareMode: 'full', lazyPipelines: false, subrenderWorkers: 5, asyncCompute: true },
    {
      gpu: 'RTX 4090',
      vendorId: 0x10de,
      vramBytes: 24 * GIB,
      logicalCores: 24,
      os: 'Windows 11',
      totalRamBytes: 63.8 * GIB,
      availRamBytes: 40 * GIB,
      availCommitBytes: 60 * GIB,
    },
  )
  assert.deepEqual(beefy, [])
})

test('coreBuildMismatch ignores dev/missing stamps and catches mismatched releases', () => {
  assert.equal(coreBuildMismatch('dev', 'ab30097b3b03-20261214220658'), false)
  assert.equal(coreBuildMismatch('e60fe511e791-20261214232847', null), false)
  assert.equal(coreBuildMismatch('e60fe511e791-20261214232847', 'e60fe511e791-20261214232847'), false)
  assert.equal(coreBuildMismatch('e60fe511e791-20261214232847', 'ab30097b3b03-20261214220658'), true)
})

test('recommendedLaunchConfig matches pcsetup rules across hardware tiers', () => {
  const hw16 = {
    gpu: 'RTX 3060 Laptop GPU',
    vendorId: 0x10de,
    vramBytes: 6 * GIB,
    logicalCores: 12,
    os: 'Windows 11',
    totalRamBytes: 15.8 * GIB,
    availRamBytes: 7.7 * GIB,
    availCommitBytes: 19 * GIB,
  }
  const laptopRec = recommendedLaunchConfig(hw16, true)
  assert.deepEqual(laptopRec, { prepareMode: 'balanced', lazyPipelines: true, subrenderWorkers: 5 })
  assert.equal(matchesRecommendedLaunch({ prepareMode: 'full', lazyPipelines: false, subrenderWorkers: 8 }, laptopRec), false)
  assert.equal(matchesRecommendedLaunch(laptopRec, laptopRec), true)

  assert.deepEqual(recommendedLaunchConfig({ ...hw16, availRamBytes: 1.5 * GIB }, true), {
    prepareMode: 'fast',
    lazyPipelines: true,
    subrenderWorkers: 5,
  })
  assert.deepEqual(
    recommendedLaunchConfig({ ...hw16, totalRamBytes: 31.8 * GIB, availRamBytes: 20 * GIB }, true),
    { prepareMode: 'balanced', lazyPipelines: false, subrenderWorkers: 5 },
  )
  assert.deepEqual(
    recommendedLaunchConfig({ ...hw16, vendorId: 0x1002, totalRamBytes: 63.8 * GIB, logicalCores: 24, availRamBytes: 40 * GIB }, true),
    { prepareMode: 'balanced', lazyPipelines: false, subrenderWorkers: 5 },
  )
  assert.deepEqual(
    recommendedLaunchConfig({ ...hw16, totalRamBytes: 63.8 * GIB, logicalCores: 24, availRamBytes: 40 * GIB }, true),
    { prepareMode: 'full', lazyPipelines: false, subrenderWorkers: 5 },
  )
  assert.deepEqual(
    recommendedLaunchConfig({ ...hw16, totalRamBytes: 63.8 * GIB, logicalCores: 24, availRamBytes: 40 * GIB }, false),
    { prepareMode: 'full', lazyPipelines: false, subrenderWorkers: 8 },
  )
})
