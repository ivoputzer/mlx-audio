import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { describe, it, before, after } from 'node:test'
import { MLXError, array, clearCache, evalSync, memorySnapshot, tidy } from 'mlx-core'
import {
  DEFAULT_KOKORO_MODEL,
  DEFAULT_KOKORO_VOICE,
  KOKORO_SAMPLE_RATE,
  KokoroModel,
  loadKokoro,
  runTtsCli,
  synthesize,
  synthesizeKokoro,
  version as ttsVersion
} from 'mlx-tts'
import * as kokoroSubpath from 'mlx-tts/kokoro'
import * as ttsCliSubpath from 'mlx-tts/cli'
import * as mlxKokoro from 'mlx-kokoro'
import * as mlxSay from 'mlx-say'
import * as metalTts from 'metal-tts'

const EXPECTED_TTS_VERSION = createRequire(import.meta.url)('../../packages/tts/package.json').version

function createCaptureIo () {
  let out = ''
  let err = ''
  return {
    io: {
      stdout: s => { out += s },
      stderr: s => { err += s }
    },
    getOut: () => out,
    getErr: () => err
  }
}

describe('TTS Facades & CLI Contract', () => {
  let baselineMemory = 0

  before(() => {
    tidy(() => evalSync(array([1.0])))
    clearCache()
    baselineMemory = memorySnapshot().active
  })

  after(() => {
    clearCache()
    assert.equal(
      memorySnapshot().active - baselineMemory,
      0,
      'Expected 0 B active Unified Memory leak in tts/voice scaffold suite'
    )
  })

  it('exposes matching barrel and subpath exports and validates Kokoro contract inputs', async () => {
    assert.equal(ttsVersion, EXPECTED_TTS_VERSION)
    assert.equal(DEFAULT_KOKORO_MODEL, 'mlx-community/Kokoro-82M-bf16')
    assert.equal(DEFAULT_KOKORO_VOICE, 'af_heart')
    assert.equal(KOKORO_SAMPLE_RATE, 24000)
    assert.equal(kokoroSubpath.KokoroModel, KokoroModel)
    assert.equal(kokoroSubpath.synthesize, synthesize)
    assert.equal(kokoroSubpath.synthesizeKokoro, synthesizeKokoro)
    assert.equal(kokoroSubpath.loadKokoro, loadKokoro)
    assert.equal(ttsCliSubpath.runTtsCli, runTtsCli)

    // Facade workspace re-export parity
    assert.equal(mlxKokoro.version, EXPECTED_TTS_VERSION)
    assert.equal(mlxKokoro.KokoroModel, KokoroModel)
    assert.equal(mlxKokoro.synthesizeKokoro, synthesizeKokoro)
    assert.equal(mlxKokoro.loadKokoro, loadKokoro)
    assert.equal(mlxSay.version, EXPECTED_TTS_VERSION)
    assert.equal(mlxSay.synthesize, synthesize)
    assert.equal(metalTts.version, EXPECTED_TTS_VERSION)
    assert.equal(metalTts.synthesize, synthesize)

    // Input validation guards
    await assert.rejects(() => loadKokoro(''), MLXError)
    await assert.rejects(() => loadKokoro('bad\0model'), MLXError)
    await assert.rejects(() => loadKokoro(123), MLXError)
    await assert.rejects(() => loadKokoro(DEFAULT_KOKORO_MODEL, null), MLXError)
    await assert.rejects(() => loadKokoro(DEFAULT_KOKORO_MODEL, []), MLXError)
    await assert.rejects(() => loadKokoro(DEFAULT_KOKORO_MODEL, new Date()), MLXError)

    await assert.rejects(() => synthesize('   '), MLXError)
    await assert.rejects(() => synthesize('hello\0world'), MLXError)
    await assert.rejects(() => synthesizeKokoro('hello', 'bad'), MLXError)
  })

  it('handles runTtsCli --help, --version, invalid flags, and status exit cleanly', async () => {
    const helpCap = createCaptureIo()
    assert.equal(await runTtsCli(['--help'], helpCap.io, { binName: 'mlx-kokoro' }), 0)
    assert.ok(helpCap.getOut().includes('Usage: mlx-kokoro'))

    const verCap = createCaptureIo()
    assert.equal(await runTtsCli(['-V'], verCap.io), 0)
    assert.equal(verCap.getOut(), `mlx-tts v${EXPECTED_TTS_VERSION}\n`)

    const badCap = createCaptureIo()
    assert.equal(await runTtsCli(['--invalid-flag'], badCap.io), 1)
    assert.ok(badCap.getErr().includes('Unknown option'))

    const runCap = createCaptureIo()
    assert.equal(await runTtsCli(['Hello world', '--voice', 'af_heart', '--no-play', '-m', '/nonexistent/kokoro-path'], runCap.io), 1)

    // Default process.stdout / process.stderr callbacks
    const origStdout = process.stdout.write
    const origStderr = process.stderr.write
    let stdBuf = ''
    let errBuf = ''
    process.stdout.write = chunk => { stdBuf += String(chunk); return true }
    process.stderr.write = chunk => { errBuf += String(chunk); return true }
    try {
      assert.equal(await runTtsCli(['--version']), 0)
      assert.ok(stdBuf.includes(`v${EXPECTED_TTS_VERSION}`))
      assert.equal(await runTtsCli(['Hello', '--no-play', '-m', '/nonexistent/kokoro-path']), 1)
      assert.ok(errBuf.length > 0)
    } finally {
      process.stdout.write = origStdout
      process.stderr.write = origStderr
    }
  })
})
