import assert from 'node:assert/strict'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  evalSync,
  isfinite,
  memorySnapshot,
  min,
  tidy
} from 'mlx-core'
import {
  clearMelFilterCache,
  logMelSpectrogram,
  melFilters
} from 'mlx-audio'
import * as melSubpath from 'mlx-audio/mel'

describe('mlx-audio Slaney Mel filterbanks & Metal log-Mel spectrogram', () => {
  let baselineMemory = 0

  before(() => {
    tidy(() => evalSync(array([1.0])))
    clearCache()
    baselineMemory = memorySnapshot().active
  })

  after(() => {
    clearMelFilterCache()
    clearCache()
    assert.equal(
      memorySnapshot().active - baselineMemory,
      0,
      'Expected 0 B active Unified Memory leak in audio-mel suite'
    )
  })

  it('exposes matching barrel and subpath exports for mel', () => {
    assert.equal(melSubpath.melFilters, melFilters)
    assert.equal(melSubpath.logMelSpectrogram, logMelSpectrogram)
    assert.equal(melSubpath.clearMelFilterCache, clearMelFilterCache)
  })

  it('generates Slaney-normalized 80 & 128-bin Mel filterbanks with LRU cache eviction & validation', () => {
    clearMelFilterCache()
    using f80 = melFilters()
    using f80Cached = melFilters(16000, 400, 80, { fMin: 0, fMax: 8000 })
    using f128 = melFilters(16000, 400, 128)
    using fSingleFreq = melFilters(16000, 1, 4)

    assert.deepEqual(f80.shape, [201, 80])
    assert.deepEqual(f80Cached.shape, [201, 80])
    assert.deepEqual(f128.shape, [201, 128])
    assert.deepEqual(fSingleFreq.shape, [1, 4])

    const f80Data = f80.toFloat32Array()
    let nonZero = 0
    for (let i = 0; i < f80Data.length; i++) {
      assert.ok(f80Data[i] >= 0)
      if (f80Data[i] > 0) nonZero++
    }
    assert.ok(nonZero > 100)

    // Exercise filter cache eviction (> 16 distinct entries)
    for (let i = 0; i < 18; i++) {
      using fi = melFilters(16000, 400, 16 + i)
      assert.deepEqual(fi.shape, [201, 16 + i])
    }

    assert.throws(() => melFilters(16000, 400, 80, { fMin: -10 }), MLXError)
    assert.throws(() => melFilters(16000, 400, 80, { fMin: 4000, fMax: 4000 }), MLXError)
    assert.throws(() => melFilters(16000, 400, 80, { fMax: 9000 }), MLXError)
    assert.throws(() => melFilters(16000, 400, 80, { norm: 'htk' }), MLXError)
    assert.throws(() => melFilters(16000, 400, 80, { dtype: 'int32' }), MLXError)

    using fUnnormFp16 = melFilters(24000, 1024, 100, { norm: null, dtype: 'float16' })
    assert.deepEqual(fUnnormFp16.shape, [513, 100])
    assert.equal(fUnnormFp16.dtype, 'float16')
  })

  it('computes Whisper-compatible logMelSpectrogram for Float32Array & MLXArray inputs with 0 B leak', () => {
    // 1 second @ 16 kHz (16000 samples -> 100 frames at hopLength=160)
    const pcm = new Float32Array(16000)
    for (let i = 0; i < pcm.length; i++) {
      pcm[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 16000)
    }

    using mel80 = logMelSpectrogram(pcm)
    assert.deepEqual(mel80.shape, [100, 80])
    const finite80 = tidy(() => Boolean(min(isfinite(mel80)).item()))
    assert.equal(finite80, true)

    // 128-bin (Whisper large-v3 / turbo) with float16 MLXArray input, padding, and explicit fMin/fMax
    using audioFp16 = array(pcm, [pcm.length], { dtype: 'float16' })
    using mel128 = logMelSpectrogram(audioFp16, {
      nMels: 128,
      nFft: 400,
      hopLength: 160,
      padding: 160,
      sampleRate: 16000,
      fMin: 0,
      fMax: 8000
    })
    assert.deepEqual(mel128.shape, [101, 128])

    // float32 MLXArray input branch
    using audioFp32 = array(pcm, [pcm.length], { dtype: 'float32' })
    using melFp32 = logMelSpectrogram(audioFp32, { nMels: 80 })
    assert.deepEqual(melFp32.shape, [100, 80])

    // Ultra-short waveform (< nFft / 2 + 1) auto-pads safely without crashing reflect pad,
    // and large hopLength (> minReflectLen) exercises the 1-frame no-trim branch!
    const tiny = new Float32Array(32).fill(0.1)
    using melTiny = logMelSpectrogram(tiny, { nFft: 400, hopLength: 500 })
    assert.deepEqual(melTiny.shape, [1, 80])

    // Vocos / zero-shot TTS natural-log ('ln') & 'log10' Mel modes, norm: null, dropLastFrame: false, Float16Array input, and float16/bfloat16 output dtypes
    const pcm16 = Float16Array.from(pcm)
    using melLn = logMelSpectrogram(pcm16, {
      nMels: 100,
      logScale: 'ln',
      norm: null,
      dropLastFrame: false,
      dtype: 'float16'
    })
    assert.deepEqual(melLn.shape, [101, 100])
    assert.equal(melLn.dtype, 'float16')

    using melLog10 = logMelSpectrogram(pcm, {
      logScale: 'log10',
      floor: 1e-7,
      dtype: 'bfloat16'
    })
    assert.deepEqual(melLog10.shape, [100, 80])
    assert.equal(melLog10.dtype, 'bfloat16')

    // Validation error branches
    assert.throws(() => logMelSpectrogram('bad'), MLXError)
    assert.throws(() => logMelSpectrogram(new Float32Array(0)), MLXError)
    using twoD = array([[1, 2], [3, 4]])
    assert.throws(() => logMelSpectrogram(twoD), MLXError)
    assert.throws(() => logMelSpectrogram(pcm, { fMin: 5000, fMax: 2000 }), MLXError)
    assert.throws(() => logMelSpectrogram(pcm, { logScale: 'db' }), MLXError)
    assert.throws(() => logMelSpectrogram(pcm, { floor: 0 }), MLXError)
    assert.throws(() => logMelSpectrogram(pcm, { norm: 'bad' }), MLXError)
    assert.throws(() => logMelSpectrogram(pcm, { dropLastFrame: 'no' }), MLXError)
    assert.throws(() => logMelSpectrogram(pcm, { dtype: 'uint8' }), MLXError)
  })
})
