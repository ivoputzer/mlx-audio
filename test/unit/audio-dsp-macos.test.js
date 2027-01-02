import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it } from 'node:test'
import { MLXError } from 'mlx-core'
import {
  encodeWav,
  loadAudio,
  padOrTrim,
  peakNormalize,
  playAudio,
  resample,
  rmsDb,
  saveWav,
  toMono
} from 'mlx-audio'
import * as dspSubpath from 'mlx-audio/dsp'
import * as macosSubpath from 'mlx-audio/macos'

describe('mlx-audio DSP & macOS media I/O bridge', () => {
  it('exposes matching barrel and subpath exports for dsp and macos', () => {
    assert.equal(dspSubpath.toMono, toMono)
    assert.equal(dspSubpath.padOrTrim, padOrTrim)
    assert.equal(dspSubpath.rmsDb, rmsDb)
    assert.equal(dspSubpath.peakNormalize, peakNormalize)
    assert.equal(dspSubpath.resample, resample)
    assert.equal(macosSubpath.loadAudio, loadAudio)
    assert.equal(macosSubpath.playAudio, playAudio)
  })

  it('handles toMono, padOrTrim, rmsDb, and peakNormalize edge cases accurately', () => {
    const monoSrc = new Float32Array([0.2, -0.4])
    const monoCopy = toMono(monoSrc)
    assert.notEqual(monoCopy, monoSrc)
    assert.deepEqual(Array.from(monoCopy), Array.from(monoSrc))

    const stereoSrc = new Float32Array([0.5, -0.5, 0.25, 0.75])
    const downmixed = toMono(stereoSrc, 2)
    assert.deepEqual(Array.from(downmixed), [0.0, 0.5])
    assert.throws(() => toMono(new Float32Array([1, 2, 3]), 2), MLXError)

    // padOrTrim equal, trim, and pad
    const exact = padOrTrim(monoSrc, 2)
    assert.notEqual(exact, monoSrc)
    assert.deepEqual(Array.from(exact), [0.20000000298023224, -0.4000000059604645])
    assert.deepEqual(Array.from(padOrTrim(stereoSrc, 2)), [0.5, -0.5])
    assert.deepEqual(Array.from(padOrTrim(monoSrc, 4)), [monoSrc[0], monoSrc[1], 0, 0])

    // rmsDb empty, silent, and full-scale square wave
    assert.equal(rmsDb(new Float32Array(0)), -Infinity)
    assert.equal(rmsDb(new Float32Array(8)), -Infinity)
    assert.ok(Math.abs(rmsDb(new Float32Array([1, -1, 1, -1])) - 0) < 1e-6)

    // peakNormalize empty, silent, default -1.0 dB, and custom -6.0 dB
    assert.equal(peakNormalize(new Float32Array(0)).length, 0)
    assert.deepEqual(Array.from(peakNormalize(new Float32Array([0, 0]))), [0, 0])

    const normDefault = peakNormalize(new Float32Array([0.1, -0.25, 0.05]))
    const expectedPeak = Math.pow(10, -1.0 / 20)
    assert.ok(Math.abs(Math.abs(normDefault[1]) - expectedPeak) < 1e-6)

    const normCustom = peakNormalize(new Float32Array([0.5, -0.25]), { targetDb: -6.0 })
    assert.ok(Math.abs(normCustom[0] - Math.pow(10, -6.0 / 20)) < 1e-6)
  })

  it('resamples with Kaiser-windowed sinc anti-aliasing while preserving DC & passband', () => {
    assert.throws(() => resample(new Float32Array([1]), 16000, 8000, { taps: 1 }), MLXError)

    // Empty & same-rate fast paths
    assert.equal(resample(new Float32Array(0), 48000, 16000).length, 0)
    const same = resample(new Float32Array([0.25, -0.25]), 16000, 16000)
    assert.deepEqual(Array.from(same), [0.25, -0.25])

    // Tiny input rounding to 0 output length
    assert.equal(resample(new Float32Array([0.5]), 48000, 16000).length, 0)

    // DC unity preservation across upsampling & downsampling
    const dc = new Float32Array(200).fill(0.75)
    const dcUp = resample(dc, 16000, 24000, { taps: 24 })
    assert.equal(dcUp.length, 300)
    for (let i = 0; i < dcUp.length; i++) {
      assert.ok(Math.abs(dcUp[i] - 0.75) < 1e-5)
    }

    // Anti-aliasing: 440 Hz passband vs 14 kHz stopband when downsampling 48 kHz -> 16 kHz (Nyquist 8 kHz)
    const n48 = 4800
    const lowTone = new Float32Array(n48)
    const highTone = new Float32Array(n48)
    for (let i = 0; i < n48; i++) {
      lowTone[i] = Math.sin((2 * Math.PI * 440 * i) / 48000)
      highTone[i] = Math.sin((2 * Math.PI * 14000 * i) / 48000)
    }
    const low16 = resample(lowTone, 48000, 16000, { taps: 32 })
    const high16 = resample(highTone, 48000, 16000, { taps: 32 })
    assert.equal(low16.length, 1600)
    // Interior passband RMS stays near -3.01 dB, stopband alias is heavily attenuated (< -45 dB)
    assert.ok(Math.abs(rmsDb(low16.subarray(100, 1500)) - (-3.0103)) < 0.2)
    assert.ok(rmsDb(high16.subarray(100, 1500)) < -45)
  })

  it('loads audio from Float32Array, WAV buffers, .wav files, and mocked afconvert with deterministic temp cleanup', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-audio-macos-'))
    try {
      assert.rejects(() => loadAudio(new Float32Array([0]), { execFileImpl: 'bad' }), MLXError)

      // 1. Float32Array same rate & resampled
      const fSame = await loadAudio(new Float32Array([0.1, -0.2]))
      assert.equal(fSame.sampleRate, 16000)
      assert.equal(fSame.samples.length, 2)

      const fRes = await loadAudio(new Float32Array(320).fill(0.5), {
        inputSampleRate: 32000,
        sampleRate: 16000,
        taps: 16
      })
      assert.equal(fRes.samples.length, 160)

      // 2. WAV Uint8Array & ArrayBuffer (stereo -> mono & stereo -> stereo resampled)
      const stereo24k = encodeWav(new Float32Array(480).fill(0.25), {
        sampleRate: 24000,
        channels: 2,
        bitDepth: 16
      })
      const fromBytesMono = await loadAudio(stereo24k.buffer, { sampleRate: 16000, mono: true })
      assert.equal(fromBytesMono.channels, 1)
      assert.equal(fromBytesMono.samples.length, 160)

      const fromBytesStereo = await loadAudio(new DataView(stereo24k.buffer), { sampleRate: 16000, mono: false })
      assert.equal(fromBytesStereo.channels, 2)
      assert.equal(fromBytesStereo.samples.length, 320)

      // Same-rate WAV buffer (no resampling branch)
      const fromBytesSame = await loadAudio(stereo24k, { sampleRate: 24000, mono: false })
      assert.equal(fromBytesSame.samples.length, 480)

      // 3. .wav and .wave files on disk
      const wavPath = path.join(tmpDir, 'clip.WAV')
      const wavePath = path.join(tmpDir, 'clip.wave')
      await saveWav(wavPath, new Float32Array(160).fill(0.125), { sampleRate: 16000 })
      await saveWav(wavePath, new Float32Array(160).fill(0.125), { sampleRate: 16000 })
      const fromWavFile = await loadAudio(wavPath, { sampleRate: 16000 })
      const fromWaveFile = await loadAudio(wavePath)
      assert.equal(fromWavFile.samples.length, 160)
      assert.equal(fromWaveFile.samples.length, 160)

      // 4. Non-WAV file missing on disk
      await assert.rejects(
        () => loadAudio(path.join(tmpDir, 'missing.m4a')),
        err => err instanceof MLXError && err.code === 'MLX_ERR_IO'
      )

      // 5. Non-WAV file via mocked afconvert (success + temp cleanup verification)
      const m4aPath = path.join(tmpDir, 'memo.m4a')
      fs.writeFileSync(m4aPath, 'fake-m4a-container')
      let capturedTmpWav = null

      const mockExecOk = (bin, args, opts, cb) => {
        assert.equal(bin, '/usr/bin/afconvert')
        assert.equal(opts.shell, false)
        assert.equal(args[0], '-f')
        assert.equal(args[1], 'WAVE')
        assert.equal(args[2], '-d')
        assert.equal(args[3], 'LEF32@16000')
        capturedTmpWav = args[5]
        fs.writeFileSync(
          capturedTmpWav,
          encodeWav(new Float32Array(160).fill(0.4), { sampleRate: 16000, bitDepth: 32 })
        )
        cb(null, '', '')
      }

      const fromM4a = await loadAudio(m4aPath, { sampleRate: 16000, execFileImpl: mockExecOk })
      assert.equal(fromM4a.samples.length, 160)
      assert.ok(Math.abs(fromM4a.samples[0] - 0.4) < 1e-6)
      assert.equal(fs.existsSync(capturedTmpWav), false)

      // 6. Mocked afconvert failure (both with stderr message and fallback err.message) cleans up temp file
      let failedTmpWav = null
      const mockExecFailStderr = (_bin, args, _opts, cb) => {
        failedTmpWav = args[5]
        fs.writeFileSync(failedTmpWav, 'partial')
        cb(new Error('spawn failed'), '', 'kAudioFileUnsupportedFileTypeError')
      }
      await assert.rejects(
        () => loadAudio(m4aPath, { execFileImpl: mockExecFailStderr }),
        err => err instanceof MLXError && err.message.includes('kAudioFileUnsupportedFileTypeError')
      )
      assert.equal(fs.existsSync(failedTmpWav), false)

      const mockExecFailEmptyStderr = (_bin, _args, _opts, cb) => {
        cb(new Error('generic afconvert error'), '', '')
      }
      await assert.rejects(
        () => loadAudio(m4aPath, { execFileImpl: mockExecFailEmptyStderr }),
        err => err instanceof MLXError && err.message.includes('generic afconvert error')
      )

      // 7. loadAudio AbortSignal validation, pre-abort, and mid-afconvert abort with child.kill & temp cleanup
      await assert.rejects(() => loadAudio(m4aPath, { signal: 'bad' }), MLXError)
      await assert.rejects(
        () => loadAudio(m4aPath, { signal: AbortSignal.abort() }),
        err => err instanceof MLXError && err.message.includes('aborted before start')
      )

      const loadAc = new AbortController()
      let afconvertKilled = null
      let abortedTmpWav = null
      const mockExecAbort = (_bin, args, _opts, cb) => {
        abortedTmpWav = args[5]
        fs.writeFileSync(abortedTmpWav, 'in-progress')
        queueMicrotask(() => {
          loadAc.abort()
          // Late callback after abort is safely ignored
          cb(null, '', '')
        })
        return {
          kill: sig => { afconvertKilled = sig }
        }
      }
      await assert.rejects(
        () => loadAudio(m4aPath, { signal: loadAc.signal, execFileImpl: mockExecAbort }),
        err => err instanceof MLXError && err.message.includes('afconvert aborted')
      )
      assert.equal(afconvertKilled, 'SIGTERM')
      assert.equal(fs.existsSync(abortedTmpWav), false)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it('plays audio paths and Float32Array buffers via mocked afplay with AbortSignal & temp cleanup', async () => {
    await assert.rejects(() => playAudio('clip.wav', { signal: {} }), MLXError)
    await assert.rejects(() => playAudio('clip.wav', { spawnImpl: 123 }), MLXError)

    // Pre-aborted signal with Float32Array never leaves temp file behind
    const preAborted = AbortSignal.abort()
    await assert.rejects(
      () => playAudio(new Float32Array([0.1, -0.1]), { signal: preAborted }),
      err => err instanceof MLXError && err.message.includes('aborted before start')
    )

    // Abort firing during async saveWav() prevents spawning afplay and cleans up temp WAV
    let spawnedAfterSaveAbort = false
    const duringSaveAc = new AbortController()
    const playDuringSavePromise = playAudio(new Float32Array(64).fill(0.1), {
      signal: duringSaveAc.signal,
      spawnImpl: () => {
        spawnedAfterSaveAbort = true
        const c = new EventEmitter()
        c.kill = () => {}
        return c
      }
    })
    duringSaveAc.abort()
    await assert.rejects(
      () => playDuringSavePromise,
      err => err instanceof MLXError && err.message.includes('playback aborted')
    )
    assert.equal(spawnedAfterSaveAbort, false)

    // Process SIGINT / SIGTERM during active afplay kills child cleanly
    for (const sigName of ['SIGINT', 'SIGTERM']) {
      let sigKilled = null
      const spawnOnProcSig = () => {
        const child = new EventEmitter()
        child.kill = sig => {
          sigKilled = sig
          queueMicrotask(() => child.emit('close', null))
        }
        queueMicrotask(() => process.emit(sigName))
        return child
      }
      await assert.rejects(
        () => playAudio('/tmp/example.wav', { signal: null, spawnImpl: spawnOnProcSig }),
        err => err instanceof MLXError && err.message.includes('playback aborted')
      )
      assert.equal(sigKilled, 'SIGTERM')
    }

    // Successful Float32Array playback verifies temp WAV exists during playback and is deleted in finally
    let playedPath = null
    const spawnSuccess = (bin, args, opts) => {
      assert.equal(bin, '/usr/bin/afplay')
      assert.equal(opts.shell, false)
      playedPath = args[0]
      assert.equal(fs.existsSync(playedPath), true)
      const child = new EventEmitter()
      child.kill = () => {}
      queueMicrotask(() => child.emit('close', 0))
      return child
    }
    await playAudio(new Float32Array([0.2, -0.2, 0.1, -0.1]), {
      sampleRate: 24000,
      channels: 2,
      spawnImpl: spawnSuccess
    })
    assert.equal(fs.existsSync(playedPath), false)

    await assert.rejects(() => playAudio(123), MLXError)

    // Active AbortController cancellation kills child and rejects with MLXError
    const ac = new AbortController()
    let killedWith = null
    const spawnAborted = () => {
      const child = new EventEmitter()
      child.kill = sig => {
        killedWith = sig
        queueMicrotask(() => child.emit('close', null))
      }
      queueMicrotask(() => ac.abort())
      return child
    }
    await assert.rejects(
      () => playAudio('/tmp/example.wav', { signal: ac.signal, spawnImpl: spawnAborted }),
      err => err instanceof MLXError && err.message.includes('playback aborted')
    )
    assert.equal(killedWith, 'SIGTERM')

    // Non-zero exit code & spawn error event
    const spawnExitCode = () => {
      const child = new EventEmitter()
      child.kill = () => {}
      queueMicrotask(() => child.emit('close', 2))
      return child
    }
    await assert.rejects(
      () => playAudio('/tmp/example.wav', { spawnImpl: spawnExitCode }),
      err => err instanceof MLXError && err.message.includes('status 2')
    )

    const spawnErrEvent = () => {
      const child = new EventEmitter()
      child.kill = () => {}
      queueMicrotask(() => child.emit('error', new Error('ENOENT afplay')))
      return child
    }
    await assert.rejects(
      () => playAudio('/tmp/example.wav', { spawnImpl: spawnErrEvent }),
      err => err instanceof MLXError && err.message.includes('ENOENT afplay')
    )
  })
})
