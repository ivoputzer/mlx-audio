import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  evalSync,
  full,
  memorySnapshot,
  ones,
  tidy,
  zeros
} from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import { saveWeights } from 'mlx-nn/io'
import * as vadRoot from 'mlx-vad'
import {
  SILERO_SUPPORTED_SAMPLE_RATES,
  SileroEncoderBlock,
  SileroLSTMCell,
  SileroStftFrontend,
  SileroVAD,
  loadSileroVad,
  normalizeSileroConfig,
  sanitizeSileroWeights
} from 'mlx-vad/silero'
import {
  VADStream,
  chunkAudioForStt,
  detectSpeechSegments
} from 'mlx-vad'

const MINI_SILERO_16K = Object.freeze({
  sample_rate: 16000,
  hidden_size: 16,
  encoder_channels: [16, 16, 16, 16]
})

const MINI_SILERO_8K = Object.freeze({
  sampleRate: 8000,
  hiddenSize: 16,
  encoderChannels: [16, 16, 16, 16]
})

/**
 * Sculpts positive non-negative encoder & LSTM input weights and a negative head bias (-3.0)
 * so silent PCM windows output sigmoid(-3.0) ~= 0.047 while voiced speech windows output > 0.85.
 */
function sculptEnergyResponsiveSilero (model) {
  const h = model.hiddenSize
  let inCh = model.config.freq_bins
  for (let i = 0; i < 4; i++) {
    const outCh = model.config.encoder_channels[i]
    model.encoder[i].conv.update({
      weight: full([outCh, 3, inCh], 0.8 / inCh),
      bias: zeros([outCh])
    }, { strict: true, disposeOld: true })
    inCh = outCh
  }
  const biasIh = new Float32Array(4 * h)
  // Negative forget-gate bias [h..2h) ensures cell state decays immediately on silent frames
  for (let i = h; i < 2 * h; i++) biasIh[i] = -4.0
  model.rnn.update({
    weight_ih: full([4 * h, h], 3.0 / h),
    weight_hh: zeros([4 * h, h]),
    bias_ih: array(biasIh),
    bias_hh: zeros([4 * h])
  }, { strict: true, disposeOld: true })
  model.head.update({
    weight: full([1, 1, h], 24.0 / h),
    bias: array([-3.0])
  }, { strict: true, disposeOld: true })
  return model
}

function makeToneSpeechFixture (sampleRate, segments) {
  let total = 0
  for (const s of segments) total += Math.round(s.sec * sampleRate)
  const pcm = new Float32Array(total)
  let offset = 0
  for (const s of segments) {
    const len = Math.round(s.sec * sampleRate)
    if (s.speech) {
      const amp = s.amp ?? 0.6
      for (let i = 0; i < len; i++) {
        pcm[offset + i] = amp * Math.sin((2 * Math.PI * 320 * i) / sampleRate)
      }
    }
    offset += len
  }
  return pcm
}

describe('mlx-vad Stateful Neural SileroVAD, Safetensors Loader & Unified Pipeline Integration', () => {
  let baseMem = 0

  before(() => {
    randomSeed(31)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    baseMem = memorySnapshot().active
  })

  after(() => {
    clearCache()
    const delta = memorySnapshot().active - baseMem
    assert.equal(delta, 0, `Expected 0 B active Unified Memory delta in vad-silero suite, got ${delta} B`)
  })

  it('normalizes Silero 16 kHz / 8 kHz configs and validates sublayer constructors', () => {
    assert.equal(vadRoot.SileroVAD, SileroVAD)
    assert.equal(vadRoot.loadSileroVad, loadSileroVad)
    assert.deepEqual(SILERO_SUPPORTED_SAMPLE_RATES, [8000, 16000])

    const def16 = normalizeSileroConfig()
    assert.equal(def16.sample_rate, 16000)
    assert.equal(def16.window_samples, 512)
    assert.equal(def16.context_samples, 64)
    assert.equal(def16.n_fft, 256)
    assert.equal(def16.hop_length, 128)
    assert.equal(def16.freq_bins, 129)
    assert.equal(def16.hidden_size, 128)

    const cfg8 = normalizeSileroConfig(MINI_SILERO_8K)
    assert.equal(cfg8.sample_rate, 8000)
    assert.equal(cfg8.window_samples, 256)
    assert.equal(cfg8.context_samples, 32)
    assert.equal(cfg8.n_fft, 128)
    assert.equal(cfg8.hop_length, 64)
    assert.equal(cfg8.freq_bins, 65)

    assert.throws(() => normalizeSileroConfig(null), MLXError)
    assert.throws(() => normalizeSileroConfig({ sampleRate: 24000 }), MLXError)
    assert.throws(() => normalizeSileroConfig({ hiddenSize: 0 }), MLXError)
    assert.throws(() => normalizeSileroConfig({ encoderChannels: 'bad' }), MLXError)
    assert.throws(() => normalizeSileroConfig({ encoderChannels: [16, 16] }), MLXError)
    assert.throws(() => normalizeSileroConfig({ hiddenSize: 32, encoderChannels: [16, 16, 16, 16] }), MLXError)
    assert.throws(() => new SileroStftFrontend(255, 128), MLXError)

    // Default option constructors on standalone building blocks
    using stft = new SileroStftFrontend(128, 64)
    using enc = new SileroEncoderBlock(65, 16, 2)
    using cell = new SileroLSTMCell(16, 16)
    using xWave = randomNormal([1, 288, 1])
    using mag = stft(xWave)
    using encOut = enc(mag)
    using x2d = randomNormal([1, 16])
    const [h0, c0] = cell(x2d)
    h0.dispose()
    c0.dispose()
    assert.deepEqual(mag.shape, [1, 4, 65])
    assert.deepEqual(encOut.shape, [1, 2, 16])
  })

  it('maintains stateful LSTM [h, c] & rolling context across Float32Array and 1D/2D MLXArray chunks with 0 B leak', async () => {
    {
      using defModel = new SileroVAD()
      assert.equal(defModel.sampleRate, 16000)
      assert.equal(defModel.windowSamples, 512)
      assert.equal(defModel.contextSamples, 64)
    }

    {
      using model16 = new SileroVAD(MINI_SILERO_16K)
      assert.equal(model16.hasState, false)
      assert.equal(model16.disposed, false)

      const winA = new Float32Array(512).fill(0.1)
      const winB = new Float32Array(512).fill(-0.1)
      const p1 = model16.predict(winA)
      assert.equal(model16.hasState, true)
      assert.ok(p1 >= 0 && p1 <= 1)
      const p2 = model16.predict(winB)
      assert.ok(p2 >= 0 && p2 <= 1)

      // 1D MLXArray forward (after resetState: initializes zero context, then reuses context)
      model16.resetState()
      assert.equal(model16.hasState, false)
      using arr1d = randomNormal([512])
      using out1dA = model16(arr1d)
      using out1dB = model16(arr1d)
      assert.deepEqual(out1dA.shape, [1])
      assert.deepEqual(out1dB.shape, [1])

      // 2D batched MLXArray forward (auto-resets state when batch changes 1 -> 2, then preserves batch=2 state)
      using arr2d = randomNormal([2, 512])
      using out2dA = model16(arr2d)
      using out2dB = model16(arr2d)
      assert.deepEqual(out2dA.shape, [2, 1])
      assert.deepEqual(out2dB.shape, [2, 1])

      // FP16 dtype model exercises dtype cast in forward
      using model8Fp16 = new SileroVAD(MINI_SILERO_8K, { dtype: 'float16' })
      const p8 = model8Fp16.predict(new Float32Array(256))
      assert.ok(p8 >= 0 && p8 <= 1)

      // predictBatch: empty, exact frames, non-multiple tail, resetBefore: true
      assert.equal(model8Fp16.predictBatch(new Float32Array(0)).length, 0)
      const batchExact = model8Fp16.predictBatch(new Float32Array(512), { resetBefore: true })
      assert.equal(batchExact.length, 2)
      const batchTail = model8Fp16.predictBatch(new Float32Array(300))
      assert.equal(batchTail.length, 2)

      // Input validation guards
      using bad3d = zeros([1, 512, 1])
      using badLen1d = zeros([100])
      using badLen2d = zeros([2, 100])
      assert.throws(() => model16(new Float32Array(100)), MLXError)
      assert.throws(() => model16(badLen1d), MLXError)
      assert.throws(() => model16(badLen2d), MLXError)
      assert.throws(() => model16(bad3d), MLXError)
      assert.throws(() => model16('bad'), MLXError)
      assert.throws(() => model16.predict('bad'), MLXError)
      assert.throws(() => model16.predictBatch('bad'), MLXError)
      assert.throws(() => model16.predictBatch(new Float32Array(10), null), MLXError)

      assert.equal(model16.dispose(), true)
      assert.equal(model16.dispose(), false)
      assert.equal(model16.disposed, true)
      {
        await using asyncScoped = new SileroVAD(MINI_SILERO_16K)
        assert.equal(asyncScoped.disposed, false)
      }
      assert.throws(() => model16(arr1d), MLXError)
      assert.throws(() => model16.predict(winA), MLXError)
      assert.throws(() => model16.predictBatch(winA), MLXError)
    }
  })

  it('sanitizes PyTorch & MLX Silero weights, loads .safetensors files/directories, and drives detectSpeechSegments/chunkAudioForStt/VADStream', async () => {
    // 1. sanitizeSileroWeights across PyTorch dual-rate (_model / _model_8k) & MLX schemas
    {
      using basis16 = ones([258, 1, 256])
      using basis8 = ones([130, 1, 128])
      using encPt = ones([16, 129, 3])
      using encMlx = ones([16, 3, 16])
      using encUnprefixedPt = ones([16, 16, 3])
      using headPt = ones([1, 16, 1])
      using headB = ones([1])
      using wx = ones([64, 16])
      using wh = ones([64, 16])

      const s16 = sanitizeSileroWeights({
        '_model.stft.forward_basis_buffer': basis16,
        '_model_8k.stft.forward_basis_buffer': basis8,
        '_model.encoder.0.reparam_conv.weight': encPt,
        'encoder.1.conv.weight': encMlx,
        'encoder.2.conv.weight': encUnprefixedPt,
        '_model.decoder.rnn.bias_ih': headB,
        'rnn.Wx': wx,
        'rnn.Wh': wh,
        '_model.decoder.decoder.2.weight': headPt,
        'head.bias': headB
      })
      try {
        assert.deepEqual(s16['stft.conv.weight'].shape, [258, 256, 1])
        assert.deepEqual(s16['encoder.0.conv.weight'].shape, [16, 3, 129])
        assert.deepEqual(s16['encoder.1.conv.weight'].shape, [16, 3, 16])
        assert.deepEqual(s16['encoder.2.conv.weight'].shape, [16, 3, 16])
        assert.equal(s16['rnn.weight_ih'], wx)
        assert.equal(s16['rnn.weight_hh'], wh)
        assert.deepEqual(s16['head.weight'].shape, [1, 1, 16])
      } finally {
        for (const v of Object.values(s16)) {
          if (v !== encMlx && v !== headB && v !== wx && v !== wh && v.available) v.dispose()
        }
      }

      const s8 = sanitizeSileroWeights({
        '_model.stft.forward_basis_buffer': basis16,
        '_model_8k.stft.forward_basis_buffer': basis8
      }, { sampleRate: 8000 })
      try {
        assert.deepEqual(s8['stft.conv.weight'].shape, [130, 128, 1])
      } finally {
        for (const v of Object.values(s8)) {
          if (v.available) v.dispose()
        }
      }

      assert.throws(() => sanitizeSileroWeights(null), MLXError)
      assert.throws(() => sanitizeSileroWeights({ 'rnn.__proto__.weight': wx }), MLXError)
      assert.throws(() => sanitizeSileroWeights({ 'rnn..weight': wx }), MLXError)
    }

    // 2. loadSileroVad across model.safetensors, weights.safetensors, silero_vad.safetensors, and direct .safetensors file
    const dirModel = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-silero-model-'))
    const dirWeights = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-silero-weights-'))
    const dirNamed = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-silero-named-'))
    const dirBad = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-silero-bad-'))

    try {
      {
        using src16 = sculptEnergyResponsiveSilero(new SileroVAD(MINI_SILERO_16K))
        fs.writeFileSync(path.join(dirModel, 'config.json'), JSON.stringify(MINI_SILERO_16K))
        await saveWeights(src16, path.join(dirModel, 'model.safetensors'))

        fs.writeFileSync(path.join(dirNamed, 'config.json'), JSON.stringify(MINI_SILERO_16K))
        await saveWeights(src16, path.join(dirNamed, 'silero_vad.safetensors'))
      }

      {
        // Full default 8 kHz channels so config-less weights.safetensors & direct file path load cleanly
        using src8Default = sculptEnergyResponsiveSilero(new SileroVAD({ sampleRate: 8000 }))
        await saveWeights(src8Default, path.join(dirWeights, 'weights.safetensors'))
      }

      using loaded16 = await loadSileroVad(dirModel, { revision: 'main', cacheDir: os.tmpdir() })
      using loadedNamed = await loadSileroVad(dirNamed)
      using loadedWeights8 = await loadSileroVad(dirWeights, { sampleRate: 8000 })
      using loadedDirect8 = await loadSileroVad(path.join(dirWeights, 'weights.safetensors'), { sampleRate: 8000 })

      // Verify leading `~/...` and `~` home expansion before direct .safetensors file check
      const prevHome = process.env.HOME
      process.env.HOME = dirWeights
      try {
        using loadedTilde8 = await loadSileroVad('~/weights.safetensors', { sampleRate: 8000 })
        using loadedBareTilde = await loadSileroVad('~', { sampleRate: 8000 })
        assert.equal(loadedTilde8.sampleRate, 8000)
        assert.equal(loadedBareTilde.sampleRate, 8000)
      } finally {
        if (prevHome === undefined) delete process.env.HOME
        else process.env.HOME = prevHome
      }

      assert.equal(loaded16.sampleRate, 16000)
      assert.equal(loadedNamed.sampleRate, 16000)
      assert.equal(loadedWeights8.sampleRate, 8000)
      assert.equal(loadedDirect8.sampleRate, 8000)

      // 3. Seamless integration with detectSpeechSegments, chunkAudioForStt, and VADStream!
      const audio = makeToneSpeechFixture(16000, [
        { speech: false, sec: 0.35 },
        { speech: true, sec: 0.55, amp: 0.65 },
        { speech: false, sec: 0.45 },
        { speech: true, sec: 0.50, amp: 0.65 },
        { speech: false, sec: 0.35 }
      ])

      const segs = detectSpeechSegments(audio, {
        model: loaded16,
        threshold: 0.5,
        negThreshold: 0.35,
        minSpeechMs: 150,
        minSilenceMs: 200,
        speechPadMs: 60
      })
      assert.equal(segs.length, 2)
      assert.ok(segs[0].startSec >= 0.20 && segs[0].endSec <= 1.10)
      assert.ok(segs[1].startSec >= 1.20 && segs[1].endSec <= 2.00)

      const sttChunks = chunkAudioForStt(audio, {
        model: loaded16,
        minSpeechMs: 150,
        minSilenceMs: 200,
        speechPadMs: 60,
        maxChunkSec: 1.0,
        minChunkSec: 0.3
      })
      assert.equal(sttChunks.length, 2)

      // Streaming VADStream with neural SileroVAD + arbitrary 200-sample micro-chunks + isSpeaking tracking
      const stream = new VADStream({
        model: loaded16,
        minSpeechMs: 150,
        minSilenceMs: 200
      })
      assert.equal(stream.model, loaded16)
      assert.equal(stream.frameSamples, 512)
      assert.equal(stream.isSpeaking, false)

      let sawSpeakingTrue = false
      const streamedSegs = []
      for (let pos = 0; pos < audio.length; pos += 200) {
        const sub = audio.subarray(pos, Math.min(audio.length, pos + 200))
        streamedSegs.push(...stream.process(sub))
        if (stream.isSpeaking) sawSpeakingTrue = true
      }
      streamedSegs.push(...stream.flush())
      assert.equal(sawSpeakingTrue, true)
      assert.equal(streamedSegs.length, 2)
      stream.reset()
      assert.equal(loaded16.hasState, false)

      // 8 kHz auto-inferred sampleRate when sampleRate option is omitted
      const audio8k = makeToneSpeechFixture(8000, [{ speech: false, sec: 0.2 }])
      assert.deepEqual(detectSpeechSegments(audio8k, { model: loadedWeights8 }), [])

      // VAD model option validation guards
      assert.throws(() => detectSpeechSegments(audio, { model: {} }), MLXError)
      assert.throws(() => detectSpeechSegments(audio, { model: loadedWeights8, sampleRate: 16000 }), MLXError)
      assert.throws(() => detectSpeechSegments(audio, { threshold: 0 }), MLXError)
      assert.throws(() => detectSpeechSegments(audio, { threshold: 1 }), MLXError)
      assert.throws(() => detectSpeechSegments(audio, { threshold: 0.5, negThreshold: 0.7 }), MLXError)

      loadedNamed.dispose()
      assert.throws(() => detectSpeechSegments(audio, { model: loadedNamed }), MLXError)
      // Resetting a VADStream after external model disposal is safe
      const streamWithDisposed = new VADStream({ model: loadedDirect8 })
      loadedDirect8.dispose()
      streamWithDisposed.reset()
      streamWithDisposed.dispose()
      stream.dispose()

      // 4. loadSileroVad error & cleanup guards
      await assert.rejects(() => loadSileroVad(dirModel, null), MLXError)
      await assert.rejects(() => loadSileroVad(''), MLXError)
      await assert.rejects(() => loadSileroVad('bad\0path'), MLXError)
      await assert.rejects(() => loadSileroVad(dirBad), MLXError)

      fs.writeFileSync(path.join(dirBad, 'config.json'), '{invalid')
      await assert.rejects(() => loadSileroVad(dirBad), MLXError)

      // Mismatched strict weights disposes model cleanly without leaking
      fs.writeFileSync(path.join(dirBad, 'config.json'), JSON.stringify(MINI_SILERO_16K))
      fs.copyFileSync(path.join(dirWeights, 'weights.safetensors'), path.join(dirBad, 'model.safetensors'))
      await assert.rejects(() => loadSileroVad(dirBad), MLXError)
    } finally {
      fs.rmSync(dirModel, { recursive: true, force: true })
      fs.rmSync(dirWeights, { recursive: true, force: true })
      fs.rmSync(dirNamed, { recursive: true, force: true })
      fs.rmSync(dirBad, { recursive: true, force: true })
    }
  })
})
