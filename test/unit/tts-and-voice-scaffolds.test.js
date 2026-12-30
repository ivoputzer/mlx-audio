import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { MLXError } from 'mlx-core'
import {
  DEFAULT_KOKORO_MODEL,
  DEFAULT_KOKORO_VOICE,
  ERR_MLX_TTS_NOT_IMPLEMENTED,
  KOKORO_SAMPLE_RATE,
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

describe('Phase 2/3 Draft Workspace Scaffolds (mlx-tts)', () => {
  it('exposes matching barrel and subpath exports and validates Kokoro contract inputs', async () => {
    assert.equal(ttsVersion, '0.0.0-draft.0')
    assert.equal(DEFAULT_KOKORO_MODEL, 'mlx-community/Kokoro-82M-bf16')
    assert.equal(DEFAULT_KOKORO_VOICE, 'af_heart')
    assert.equal(KOKORO_SAMPLE_RATE, 24000)
    assert.equal(kokoroSubpath.synthesize, synthesize)
    assert.equal(kokoroSubpath.synthesizeKokoro, synthesizeKokoro)
    assert.equal(kokoroSubpath.loadKokoro, loadKokoro)
    assert.equal(ttsCliSubpath.runTtsCli, runTtsCli)

    // Facade workspace re-export parity
    assert.equal(mlxKokoro.version, '0.0.0-draft.0')
    assert.equal(mlxKokoro.synthesizeKokoro, synthesizeKokoro)
    assert.equal(mlxKokoro.loadKokoro, loadKokoro)
    assert.equal(mlxSay.version, '0.0.0-draft.0')
    assert.equal(mlxSay.synthesize, synthesize)
    assert.equal(metalTts.version, '0.0.0-draft.0')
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

    // Deterministic Phase 2 not-implemented status error (including null-prototype options)
    const nullProtoOpts = Object.create(null)
    await assert.rejects(
      () => loadKokoro(),
      err => err.code === ERR_MLX_TTS_NOT_IMPLEMENTED && err.message.includes('Phase 2')
    )
    await assert.rejects(
      () => synthesize('Hello Apple Silicon', nullProtoOpts),
      err => err.code === ERR_MLX_TTS_NOT_IMPLEMENTED && err.message.includes('Phase 2')
    )
  })

  it('handles runTtsCli --help, --version, invalid flags, and Phase 2 status exit cleanly', async () => {
    const helpCap = createCaptureIo()
    assert.equal(await runTtsCli(['--help'], helpCap.io, { binName: 'mlx-kokoro' }), 0)
    assert.ok(helpCap.getOut().includes('Usage: mlx-kokoro'))

    const verCap = createCaptureIo()
    assert.equal(await runTtsCli(['-v'], verCap.io), 0)
    assert.equal(verCap.getOut(), 'mlx-tts v0.0.0-draft.0\n')

    const badCap = createCaptureIo()
    assert.equal(await runCliWithUnknownFlag(badCap.io), 1)
    assert.ok(badCap.getErr().includes('Unknown option'))

    const runCap = createCaptureIo()
    assert.equal(await runTtsCli(['Hello world', '--voice', 'af_heart', '--play'], runCap.io), 1)
    assert.ok(runCap.getErr().includes('Phase 2'))

    // Default process.stdout / process.stderr callbacks
    const origStdout = process.stdout.write
    const origStderr = process.stderr.write
    let stdBuf = ''
    let errBuf = ''
    process.stdout.write = chunk => { stdBuf += String(chunk); return true }
    process.stderr.write = chunk => { errBuf += String(chunk); return true }
    try {
      assert.equal(await runTtsCli(['--version']), 0)
      assert.ok(stdBuf.includes('v0.0.0-draft.0'))
      assert.equal(await runTtsCli(['Hello']), 1)
      assert.ok(errBuf.includes('Phase 2'))
    } finally {
      process.stdout.write = origStdout
      process.stderr.write = origStderr
    }
  })
})

function runCliWithUnknownFlag (io) {
  return runTtsCli(['--invalid-flag'], io)
}
