import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  asyncTidy,
  clearCache,
  isfinite,
  max,
  memorySnapshot,
  min,
  slice,
  sub,
  tidy,
  zeros
} from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomNormal, randomSeed } from 'mlx-core/random'
import { QuantizedLinear, quantize, saveWeights } from 'mlx-nn'
import { resolveModelDir } from 'mlx-nn/io'
import { rmsDb } from 'mlx-audio'
import {
  CustomAlbert,
  DEFAULT_KOKORO_VOICE,
  ISTFTGenerator,
  KOKORO_SAMPLE_RATE,
  KOKORO_VOICES,
  KokoroDecoder,
  KokoroModel,
  KokoroTextEncoder,
  KokoroTokenizer,
  ProsodyPredictor,
  SineGen,
  StyleAdaINResBlock,
  blendVoices,
  istftSynthesis,
  loadKokoro,
  loadVoice,
  normalizeKokoroConfig,
  sanitizeKokoroWeights,
  stftTransform,
  synthesize,
  synthesizeKokoro
} from 'mlx-tts'

const MINI_KOKORO_CFG = Object.freeze({
  n_token: 178,
  hidden_dim: 32,
  style_dim: 32,
  dim_in: 16,
  n_layer: 1,
  max_conv_dim: 32,
  max_dur: 4,
  text_encoder_kernel_size: 3,
  sample_rate: 24000,
  plbert: {
    embedding_size: 32,
    hidden_size: 32,
    num_attention_heads: 4,
    intermediate_size: 64,
    max_position_embeddings: 64,
    num_hidden_layers: 1,
    type_vocab_size: 2
  },
  istftnet: {
    upsample_rates: [2, 2],
    upsample_kernel_sizes: [4, 4],
    upsample_initial_channel: 32,
    resblock_kernel_sizes: [3, 5],
    resblock_dilation_sizes: [[1, 3], [1, 3]],
    gen_istft_n_fft: 8,
    gen_istft_hop_size: 2,
    num_harmonics: 2
  }
})

describe('mlx-tts Kokoro-82M Architecture, ISTFTNet Vocoder, Sanitizer & Voicepack Loader', () => {
  let baselineMemory = 0

  before(() => {
    randomSeed(202603)
    clearCache()
    baselineMemory = memorySnapshot().active
  })

  after(() => {
    randomSeed(202603)
    clearCache()
    const delta = memorySnapshot().active - baselineMemory
    assert.equal(delta, 0, `Expected 0 B active Unified Memory leak in tts-kokoro suite, got ${delta} B`)
  })

  it('roundtrips pure-GPU stftTransform & istftSynthesis accurately across float32 & float16', () => {
    assert.ok(KOKORO_VOICES.includes(DEFAULT_KOKORO_VOICE))
    assert.equal(KOKORO_SAMPLE_RATE, 24000)

    // 1. Exact sinusoidal STFT -> iSTFT roundtrip (nFft=20, hopLength=5)
    const nSamples = 200
    const wave = new Float32Array(nSamples)
    for (let i = 0; i < nSamples; i++) {
      wave[i] = 0.4 * Math.sin((2 * Math.PI * 440 * i) / 24000) + 0.2 * Math.cos((2 * Math.PI * 1200 * i) / 24000)
    }

    {
      using sig = array(wave, [1, nSamples], { dtype: 'float32' })
      const { magnitude, phase } = stftTransform(sig, { nFft: 20, hopLength: 5 })
      try {
        using recon = istftSynthesis(magnitude, phase, { nFft: 20, hopLength: 5 })
        assert.deepEqual(recon.shape, [1, nSamples])
        const err = tidy(() => {
          const a = slice(sig, [0, 20], [1, nSamples - 20])
          const b = slice(recon, [0, 20], [1, nSamples - 20])
          return Number(max(sub(a, b).abs()).item())
        })
        assert.ok(err < 1e-5, `Expected STFT->iSTFT interior error < 1e-5, got ${err}`)
      } finally {
        magnitude.dispose()
        phase.dispose()
      }
    }

    // 2. Short edge-padded 3D float16 input with default options
    {
      using shortFp16 = tidy(() => randomNormal([1, 6, 1]).astype('float16'))
      const { magnitude, phase } = stftTransform(shortFp16)
      try {
        assert.equal(magnitude.dtype, 'float16')
        using recon16 = istftSynthesis(magnitude, phase)
        assert.equal(recon16.dtype, 'float16')
      } finally {
        magnitude.dispose()
        phase.dispose()
      }
    }

    // 3. Validation guards
    using validSig = zeros([1, 20])
    using bad1d = zeros([4])
    using validMag = zeros([1, 5, 11])
    using badBins = zeros([1, 5, 9])
    assert.throws(() => stftTransform('bad'), MLXError)
    assert.throws(() => stftTransform(bad1d, {}), MLXError)
    assert.throws(() => stftTransform(validSig, null), MLXError)
    assert.throws(() => stftTransform(validSig, { nFft: 19 }), MLXError)
    assert.throws(() => istftSynthesis('bad', validMag), MLXError)
    assert.throws(() => istftSynthesis(validMag, validMag, null), MLXError)
    assert.throws(() => istftSynthesis(validMag, badBins, { nFft: 20 }), MLXError)
    assert.throws(() => istftSynthesis(validMag, validMag, { nFft: 19 }), MLXError)
  })

  it('normalizes Kokoro-82M config schemas and validates all architectural invariants', () => {
    const defCfg = normalizeKokoroConfig()
    assert.equal(defCfg.n_token, 178)
    assert.equal(defCfg.hidden_dim, 512)
    assert.equal(defCfg.style_dim, 128)
    assert.equal(defCfg.plbert.hidden_size, 768)
    assert.deepEqual(defCfg.istftnet.upsample_rates, [10, 6])
    assert.equal(defCfg.quantization, null)
    assert.equal(defCfg.vocab, null)

    const customCfg = normalizeKokoroConfig({
      ...MINI_KOKORO_CFG,
      istftnet: {
        upsample_rates: [2, 2],
        upsample_kernel_sizes: [4, 4],
        resblock_kernel_sizes: [3]
      },
      quantization_config: { bits: 4, group_size: 32 },
      vocab: { a: 1 }
    })
    assert.deepEqual(customCfg.quantization, { bits: 4, group_size: 32 })
    assert.deepEqual(customCfg.vocab, { a: 1 })
    assert.deepEqual(customCfg.istftnet.resblock_dilation_sizes, [[1, 3, 5]])

    const qCfg = normalizeKokoroConfig({ quantization: { bits: 8, group_size: 64 } })
    assert.deepEqual(qCfg.quantization, { bits: 8, group_size: 64 })

    assert.throws(() => normalizeKokoroConfig(null), MLXError)
    assert.throws(() => normalizeKokoroConfig({ n_token: 0 }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ hidden_dim: 33 }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ plbert: 'bad' }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ plbert: { hidden_size: 30, num_attention_heads: 4 } }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ istftnet: null }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ istftnet: { upsample_rates: [] } }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ istftnet: { resblock_kernel_sizes: [3], resblock_dilation_sizes: [[]] } }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ istftnet: { gen_istft_n_fft: 15 } }), MLXError)
    assert.throws(() => normalizeKokoroConfig({ istftnet: { upsample_rates: [2, 2], upsample_kernel_sizes: [4, 4], upsample_initial_channel: 10 } }), MLXError)
  })

  it('sanitizes PyTorch & MLX Kokoro checkpoint keys and loads/blends .safetensors voicepacks', async () => {
    using refModel = new KokoroModel(MINI_KOKORO_CFG)

    // Test key remapping, PyTorch OIK->OKI 3D conv transpose, Snake1d alpha reshape, 1D weight_g reshape & BiLSTM bias sum
    using ptConvV = zeros([32, 32, 3])
    using ptAlpha = zeros([1, 16, 1])
    using ptWeightG1d = zeros([32])
    using bIh = array([1, 2, 3, 4], [4])
    using bHh = array([10, 20, 30, 40], [4])
    using singleBias = array([5, 6, 7, 8], [4])
    using dummyScalar = array([1.0])

    const sanitized = sanitizeKokoroWeights({
      'module.bert.pooler.dense.weight': dummyScalar,
      'bert.embeddings.position_ids': dummyScalar,
      'bert.module.embeddings.LayerNorm.gamma': dummyScalar,
      'bert.embeddings.LayerNorm.beta': dummyScalar,
      'text_encoder.cnn.0.0.weight_g': ptWeightG1d,
      'text_encoder.cnn.0.0.weight_v': ptConvV,
      'text_encoder.cnn.0.1.gamma': dummyScalar,
      'text_encoder.cnn.0.1.beta': dummyScalar,
      'text_encoder.cnn.0.1.weight': dummyScalar,
      'predictor.duration_proj.linear_layer.weight': dummyScalar,
      'decoder.asr_res.0.weight_g': ptWeightG1d,
      'decoder.generator.resblocks.0.alpha1.0': ptAlpha,
      'decoder.generator.resblocks.0.alpha2.0': ptAlpha,
      'text_encoder.lstm.Wx_forward': dummyScalar,
      'text_encoder.lstm.Wh_backward': dummyScalar,
      'text_encoder.lstm.weight_ih_l0': dummyScalar,
      'text_encoder.lstm.weight_hh_l0': dummyScalar,
      'text_encoder.lstm.weight_ih_l0_reverse': dummyScalar,
      'text_encoder.lstm.weight_hh_l0_reverse': dummyScalar,
      'predictor.lstm.bias_ih_l0': bIh,
      'predictor.lstm.bias_hh_l0': bHh,
      'predictor.lstm.bias_ih_l0_reverse': singleBias,
      'text_encoder.lstm.bias_ih_forward': bIh,
      'text_encoder.lstm.bias_hh_forward': bHh,
      'text_encoder.lstm.bias_ih_backward': bIh,
      'text_encoder.lstm.bias_hh_backward': singleBias,
      scalar_meta: 42
    }, refModel)

    try {
      assert.equal(Object.hasOwn(sanitized, 'bert.pooler.dense.weight'), false)
      assert.equal(Object.hasOwn(sanitized, 'bert.embeddings.position_ids'), false)
      assert.equal(Object.hasOwn(sanitized, 'bert.embeddings.LayerNorm.weight'), true)
      assert.equal(Object.hasOwn(sanitized, 'bert.embeddings.LayerNorm.bias'), true)
      assert.deepEqual(sanitized['text_encoder.cnn.0.conv.weightG'].shape, [32, 1, 1])
      assert.deepEqual(sanitized['text_encoder.cnn.0.conv.weightV'].shape, [32, 3, 32])
      assert.deepEqual(sanitized['decoder.generator.resblocks.0.acts1.0.alpha'].shape, [1, 1, 16])
      assert.deepEqual(Array.from(sanitized['predictor.lstm.forwardLstm.bias'].toFloat32Array()), [11, 22, 33, 44])
      assert.deepEqual(Array.from(sanitized['predictor.lstm.backwardLstm.bias'].toFloat32Array()), [5, 6, 7, 8])
      assert.deepEqual(Array.from(sanitized['text_encoder.lstm.forwardLstm.bias'].toFloat32Array()), [11, 22, 33, 44])
      assert.deepEqual(Array.from(sanitized['text_encoder.lstm.backwardLstm.bias'].toFloat32Array()), [6, 8, 10, 12])
      assert.equal(sanitized.scalar_meta, 42)
    } finally {
      // Dispose newly allocated transformed tensors
      sanitized['text_encoder.cnn.0.conv.weightG'].dispose()
      sanitized['text_encoder.cnn.0.conv.weightV'].dispose()
      sanitized['decoder.asr_res.weightG'].dispose()
      sanitized['decoder.generator.resblocks.0.acts1.0.alpha'].dispose()
      sanitized['decoder.generator.resblocks.0.acts2.0.alpha'].dispose()
      sanitized['predictor.lstm.forwardLstm.bias'].dispose()
      sanitized['text_encoder.lstm.forwardLstm.bias'].dispose()
      sanitized['text_encoder.lstm.backwardLstm.bias'].dispose()
    }

    // Also verify sanitizeKokoroWeights without target model parameter inspection
    const sanNoModel = sanitizeKokoroWeights({ 'bert_encoder.weight': dummyScalar })
    assert.equal(sanNoModel['bert_encoder.weight'], dummyScalar)

    assert.throws(() => sanitizeKokoroWeights(null), MLXError)
    assert.throws(() => sanitizeKokoroWeights({ '__proto__.weight': dummyScalar }), MLXError)
    assert.throws(() => sanitizeKokoroWeights({ 'bert..weight': dummyScalar }), MLXError)

    // Voicepack loading & blending across all formats
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-voices-'))
    try {
      fs.mkdirSync(path.join(tmpDir, 'voices'))
      {
        using vHeart = array(new Float32Array(32).fill(0.5), [1, 1, 32])
        using vBella = array(new Float32Array(64).fill(1.5), [2, 32])
        using vAdam = array(new Float32Array(32).fill(2.0), [32])
        await saveSafetensors(path.join(tmpDir, 'voices', 'af_heart.safetensors'), { voice: vHeart })
        await saveSafetensors(path.join(tmpDir, 'af_bella.safetensors'), { first_tensor: vBella })
        await saveSafetensors(path.join(tmpDir, 'voices.safetensors'), { am_adam: vAdam })

        using from1d = await loadVoice(vAdam, 'am_adam', { styleDim: 16 })
        using from2d = await loadVoice(vBella, 'af_bella', { styleDim: 16 })
        using from3d = await loadVoice(vHeart, 'af_heart', { styleDim: 16 })
        using fromF32 = await loadVoice(new Float32Array(64).fill(0.25), 'custom', { styleDim: 16 })
        using fromF16 = await loadVoice(new Float16Array(64).fill(0.25), 'custom16', { styleDim: 16 })
        assert.deepEqual(from1d.shape, [1, 1, 32])
        assert.deepEqual(from2d.shape, [2, 1, 32])
        assert.deepEqual(from3d.shape, [1, 1, 32])
        assert.deepEqual(fromF32.shape, [2, 1, 32])
        assert.deepEqual(fromF16.shape, [2, 1, 32])
        assert.equal(fromF16.dtype, 'float16')
      }

      using loadedHeart = await loadVoice(tmpDir, 'af_heart', { styleDim: 16 })
      using loadedBella = await loadVoice(tmpDir, 'af_bella', { styleDim: 16 })
      using loadedAdam = await loadVoice(tmpDir, 'am_adam', { styleDim: 16 })
      using loadedDirectFile = await loadVoice(path.join(tmpDir, 'af_bella.safetensors'), 'af_bella', { styleDim: 16 })
      using loadedViaVoicePath = await loadVoice('ignored', 'af_bella', {
        styleDim: 16,
        voicePath: path.join(tmpDir, 'af_bella.safetensors')
      })
      using loadedViaVoiceDir = await loadVoice('ignored', 'af_heart', {
        styleDim: 16,
        voiceDir: tmpDir
      })
      assert.deepEqual(loadedHeart.shape, [1, 1, 32])
      assert.deepEqual(loadedBella.shape, [2, 1, 32])
      assert.deepEqual(loadedAdam.shape, [1, 1, 32])
      assert.deepEqual(loadedDirectFile.shape, [2, 1, 32])
      assert.deepEqual(loadedViaVoicePath.shape, [2, 1, 32])
      assert.deepEqual(loadedViaVoiceDir.shape, [1, 1, 32])

      // Verify `~` and `~/...` home expansion before file check in loadVoice
      const prevHome = process.env.HOME
      process.env.HOME = tmpDir
      try {
        using tildeFile = await loadVoice('~/af_bella.safetensors', 'af_bella', { styleDim: 16 })
        using tildeDir = await loadVoice('~', 'af_heart', { styleDim: 16 })
        assert.deepEqual(tildeFile.shape, [2, 1, 32])
        assert.deepEqual(tildeDir.shape, [1, 1, 32])
      } finally {
        if (prevHome === undefined) delete process.env.HOME
        else process.env.HOME = prevHome
      }

      using blended = blendVoices(
        { af_heart: 0.6, am_adam: 0.4, ignored: 0 },
        { af_heart: loadedHeart, am_adam: new Float16Array(32).fill(2.0), ignored: loadedAdam },
        { styleDim: 16 }
      )
      assert.deepEqual(blended.shape, [1, 1, 32])
      assert.ok(Math.abs(blended.toFloat32Array()[0] - 1.1) < 1e-5)

      // Error guards on loadVoice & blendVoices
      const emptyVoiceDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-novoice-'))
      try {
        const disposedArr = array([1.0])
        disposedArr.dispose()
        using badVoiceShape = zeros([1, 2, 32])
        await assert.rejects(() => loadVoice(disposedArr), MLXError)
        await assert.rejects(() => loadVoice(badVoiceShape, 'x', { styleDim: 16 }), MLXError)
        await assert.rejects(() => loadVoice(new Float32Array(10), 'x', { styleDim: 16 }), MLXError)
        await assert.rejects(() => loadVoice(tmpDir, '../evil', { styleDim: 16 }), MLXError)
        await assert.rejects(() => loadVoice(tmpDir, 'missing_in_bundle', { styleDim: 16 }), MLXError)
        await assert.rejects(() => loadVoice(emptyVoiceDir, 'missing_voice', { styleDim: 16 }), MLXError)
        await assert.rejects(() => loadVoice(emptyVoiceDir), MLXError)

        using defaultDimVoice = array(new Float32Array(256).fill(0.1), [256])
        using defaultLoaded = await loadVoice(defaultDimVoice)
        using defaultBlended = blendVoices({ a: 1 }, { a: defaultLoaded })
        assert.deepEqual(defaultBlended.shape, [1, 1, 256])

        assert.throws(() => blendVoices(null, {}), MLXError)
        assert.throws(() => blendVoices({}, {}), MLXError)
        assert.throws(() => blendVoices({ a: -1 }, { a: loadedHeart }), MLXError)
        assert.throws(() => blendVoices({ a: 1 }, {}), MLXError)
        assert.throws(() => blendVoices({ a: 0 }, { a: loadedHeart }), MLXError)
      } finally {
        fs.rmSync(emptyVoiceDir, { recursive: true, force: true })
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it('executes KokoroModel forward, 4-bit quantized loadKokoro, voice caching & end-to-end synthesize()', async () => {
    // Submodule default-arg & edge-case branches
    assert.throws(() => new KokoroModel(MINI_KOKORO_CFG, { dtype: 'int32' }), MLXError)
    const normCfg = normalizeKokoroConfig(MINI_KOKORO_CFG)
    {
      using teDefault = new KokoroTextEncoder(normCfg.n_token, 32, 3, 1)
      using sbDefault = new StyleAdaINResBlock(32, 32, 32)
      using ppDefault = new ProsodyPredictor(32, 32, 1, 4)
      using dEnSample = randomNormal([1, 3, 32])
      using styleSample = randomNormal([1, 32])
      const durOut = ppDefault.predictDurations(dEnSample, styleSample)
      durOut.en.dispose()
      durOut.alignMatrix.dispose()
      assert.equal(teDefault.embedding.dims, 32)
      assert.equal(sbDefault.upsample, false)

      using albert = new CustomAlbert(normCfg.n_token, normCfg.plbert)
      using tooLong = zeros([1, 65], 'int32')
      assert.throws(() => albert(tooLong), MLXError)

      using sineGen = new SineGen(24000, 4)
      using f02d = array([[0, 120, 220]], { dtype: 'float32' })
      using f03d = array([[[0], [120], [220]]], { dtype: 'float32' })
      using s2 = sineGen(f02d)
      using s3 = sineGen(f03d, 7)
      assert.deepEqual(s2.shape, [1, 12, 9])
      assert.deepEqual(s3.shape, [1, 12, 9])

      using gen = new ISTFTGenerator(normCfg.style_dim, 24000, normCfg.istftnet, 'float32')
      using xShort = randomNormal([1, 4, 32])
      using f0Long = array([[150, 150, 150, 150, 150, 150]], { dtype: 'float32' })
      using f0Short = array([[150, 150]], { dtype: 'float32' })
      using styleVec = randomNormal([1, 32])
      using wavTrimSource = gen(xShort, styleVec, f0Long)
      using wavTrimH = gen(xShort, styleVec, f0Short, 1)
      assert.equal(wavTrimSource.ndim, 2)
      assert.equal(wavTrimH.ndim, 2)

      using dec = new KokoroDecoder(normCfg, 'float32')
      using asr = randomNormal([1, 2, 32])
      using f0Extra = array([[140, 140, 140, 140, 140, 140]], { dtype: 'float32' })
      using nExtra = array([[0.1, 0.1, 0.1, 0.1, 0.1, 0.1]], { dtype: 'float32' })
      using decOut = dec(asr, f0Extra, nExtra, styleVec)
      assert.equal(decOut.ndim, 2)
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-model-'))
    const q4Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-q4-'))
    const v1Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-v1-'))
    const wDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-w-'))

    try {
      // 1. Direct KokoroModel methods, tokenizer setter, forward 1D/2D & error guards
      {
        using builder = new KokoroModel(MINI_KOKORO_CFG)
        const customTok = new KokoroTokenizer()
        builder.tokenizer = customTok
        assert.equal(builder.tokenizer, customTok)

        using refStyle1d = array(new Float32Array(64).fill(0.1), [64])
        using ids1d = array(new Int32Array([0, 43, 44, 0]), [4], { dtype: 'int32' })
        using ids2d = array(new Int32Array([0, 43, 44, 0]), [1, 4], { dtype: 'int32' })
        using wav1 = builder(ids1d, refStyle1d, { speed: 1.2, seed: 42 })
        using wav2 = builder(ids2d, refStyle1d)
        assert.equal(wav1.ndim, 1)
        assert.equal(wav2.ndim, 1)
        assert.equal(tidy(() => Boolean(min(isfinite(wav1)).item())), true)

        assert.throws(() => builder('bad', refStyle1d), MLXError)
        assert.throws(() => builder.forwardFromIds([0, 0], refStyle1d), MLXError)
        assert.throws(() => builder.forwardFromIds([0, 43, 0], refStyle1d, { speed: 0 }), MLXError)
        assert.throws(() => builder.forwardFromIds('bad', refStyle1d), MLXError)
        using badStyle = zeros([10])
        assert.throws(() => builder.forwardFromIds([0, 43, 0], badStyle), MLXError)

        // Empty-phoneme synthesis returns empty Float32Array(0); unbacked named voice throws IO
        const emptyPcm = await builder.synthesizePhonemes('🚀🚀')
        assert.equal(emptyPcm.length, 0)
        await assert.rejects(() => builder.getVoice('af_heart'), MLXError)
        const unsafeBlend = Object.create(null)
        Object.defineProperty(unsafeBlend, 'constructor', { value: 1, enumerable: true })
        await assert.rejects(() => builder.getVoice(unsafeBlend), MLXError)

        // Save FP32 checkpoint variants & voicepacks
        fs.writeFileSync(path.join(tmpDir, 'config.json'), JSON.stringify(MINI_KOKORO_CFG, null, 2))
        fs.mkdirSync(path.join(tmpDir, 'voices'))
        await saveWeights(builder, path.join(tmpDir, 'model.safetensors'))

        fs.writeFileSync(path.join(v1Dir, 'config.json'), JSON.stringify(MINI_KOKORO_CFG))
        await saveWeights(builder, path.join(v1Dir, 'kokoro-v1_0.safetensors'))

        fs.writeFileSync(path.join(wDir, 'config.json'), JSON.stringify(MINI_KOKORO_CFG))
        await saveWeights(builder, path.join(wDir, 'weights.safetensors'))

        using vHeart = array(new Float32Array(128).fill(0.2), [2, 1, 64])
        using vBella = array(new Float32Array(128).fill(0.4), [2, 1, 64])
        await saveSafetensors(path.join(tmpDir, 'voices', 'af_heart.safetensors'), { voice: vHeart })
        await saveSafetensors(path.join(tmpDir, 'voices', 'af_bella.safetensors'), { voice: vBella })

        // Save 4-bit quantized checkpoint (skipping tiny projection layers like m_source.l_linear with inDims < 32)
        quantize(builder, {
          groupSize: 32,
          bits: 4,
          mode: 'affine',
          predicate: (_p, mod) => ((mod.inDims ?? mod.dims ?? 0) % 32) === 0
        })
        fs.writeFileSync(
          path.join(q4Dir, 'config.json'),
          JSON.stringify({ ...MINI_KOKORO_CFG, quantization: { group_size: 32, bits: 4 } })
        )
        await saveWeights(builder, path.join(q4Dir, 'model.safetensors'))
      }

      // 2. Load FP32 (folded & unfolded), kokoro-v1_0.safetensors, weights.safetensors (float16 & bfloat16), and 4-bit quantized
      {
        using mV1 = await loadKokoro(v1Dir, { foldWeightNorm: false })
        assert.equal(mV1.decoder.F0_conv.isFolded, false)
        assert.equal(mV1.dtype, 'float32')
        using mW = await loadKokoro(wDir, { dtype: 'float16' })
        assert.equal(mW.decoder.F0_conv.isFolded, true)
        assert.equal(mW.dtype, 'float16')

        // Save pre-folded BF16 checkpoint and reload WITHOUT explicit { dtype } -> reflects 'bfloat16' & strict-loads folded weights!
        const foldedBf16Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-folded-bf16-'))
        try {
          using mBf16 = await loadKokoro(wDir, { dtype: 'bfloat16', voiceDir: tmpDir })
          assert.equal(mBf16.dtype, 'bfloat16')
          assert.equal(mBf16.decoder.F0_conv.weight.dtype, 'bfloat16')
          fs.writeFileSync(path.join(foldedBf16Dir, 'config.json'), JSON.stringify(MINI_KOKORO_CFG))
          await saveWeights(mBf16, path.join(foldedBf16Dir, 'model.safetensors'))

          using reloadedFolded = await loadKokoro(foldedBf16Dir, {
            voicePath: path.join(tmpDir, 'voices', 'af_heart.safetensors')
          })
          assert.equal(reloadedFolded.dtype, 'bfloat16')
          assert.equal(reloadedFolded.decoder.F0_conv.isFolded, true)
          const foldedPcm = await reloadedFolded.synthesizePhonemes('həlˈoʊ')
          assert.ok(foldedPcm.length > 0 && foldedPcm.every(Number.isFinite))
        } finally {
          fs.rmSync(foldedBf16Dir, { recursive: true, force: true })
        }
      }

      {
        using qModel = await loadKokoro(q4Dir)
        assert.ok(qModel.bert_encoder instanceof QuantizedLinear)
        assert.equal(qModel.dtype, 'float32')
        const qPcm = await qModel.synthesizePhonemes('həlˈoʊ', {
          voice: new Float32Array(64).fill(0.15)
        })
        assert.ok(qPcm instanceof Float32Array && qPcm.length > 0)
        assert.ok(qPcm.every(Number.isFinite))

        using qBf16 = await loadKokoro(q4Dir, { dtype: 'bfloat16' })
        assert.equal(qBf16.dtype, 'bfloat16')
        const qBf16Pcm = await qBf16.synthesizePhonemes('həlˈoʊ', {
          voice: new Float32Array(64).fill(0.15)
        })
        assert.ok(qBf16Pcm.length > 0 && qBf16Pcm.every(Number.isFinite))
      }

      // Misaki v1.0 vocab diphthong adaptation (vocab without 'B')
      {
        using misakiModel = new KokoroModel({
          ...MINI_KOKORO_CFG,
          decoder_encode_dim: 48,
          vocab: { ' ': 16, A: 24, I: 25, O: 31, W: 39, Y: 41, h: 50, ə: 83, l: 54, ˈ: 156 }
        })
        assert.equal(misakiModel.config.decoder_encode_dim, 48)
        const adaptedPcm = await misakiModel.synthesizePhonemes('həlˈoʊ eɪ aɪ aʊ ɔɪ', {
          voice: new Float32Array(64).fill(0.1)
        })
        assert.ok(adaptedPcm.length > 0 && adaptedPcm.every(Number.isFinite))
      }

      // 3. End-to-end synthesize() & synthesizeKokoro() with cached voice, blended voice, auto-load & empty text
      {
        using loaded = await loadKokoro(tmpDir)
        assert.ok(loaded.tokenizer instanceof KokoroTokenizer)

        // Named voice (populates & hits _voiceCache) + blended voice object + MLXArray voice
        const res1 = await synthesize('Hello world. Welcome!', {
          modelInstance: loaded,
          voice: 'af_heart',
          speed: 1.1
        })
        assert.equal(res1.sampleRate, 24000)
        assert.equal(res1.voice, 'af_heart')
        assert.equal(res1.chunks.length, 2)
        assert.ok(res1.audio.length > 0)
        assert.equal(res1.samples, res1.audio)

        const resCached = await synthesizeKokoro('Hello again!', {
          modelInstance: loaded,
          voice: { af_heart: 0.6, af_bella: 0.4 }
        })
        assert.equal(resCached.voice, 'custom')
        assert.ok(resCached.audio.length > 0)

        const resRawIpa = await synthesizeKokoro('həlˈoʊ', {
          modelInstance: loaded,
          phonemes: true,
          seed: 7,
          maxPhonemes: 200,
          lexicon: { hi: 'hˈaɪ' }
        })
        assert.ok(resRawIpa.audio.length > 0)

        const defaultVoicePcm = await loaded.synthesizePhonemes('hˈaɪ')
        assert.ok(defaultVoicePcm.length > 0)
        using loadedDefaultVoice = await loaded.getVoice()
        assert.equal(loadedDefaultVoice.ndim, 3)

        // Caller disposal of getVoice() result + asyncTidy() scoping + concurrent getVoice() deduplication never corrupts _voiceCache
        using freshCacheModel = await loadKokoro(tmpDir)
        await asyncTidy(async () => {
          const [c1, c2] = await Promise.all([
            freshCacheModel.getVoice('af_heart'),
            freshCacheModel.getVoice('af_heart')
          ])
          c1.dispose()
          c2.dispose()
        })
        const postAsyncTidyPcm = await freshCacheModel.synthesizePhonemes('hˈaɪ', { voice: 'af_heart' })
        assert.ok(postAsyncTidyPcm.length > 0)
        using transientDirect = await freshCacheModel.getVoice(new Float16Array(64).fill(0.1))
        assert.equal(transientDirect.ndim, 3)

        // VoicePrompt protocol on KokoroModel (named + custom label + metadata + synthesizeChunk fallback)
        await using namedPrompt = await freshCacheModel.encodeVoicePrompt('af_heart', {
          refText: 'reference transcript',
          metadata: { speaker: 'heart' }
        })
        assert.equal(namedPrompt.modelType, 'kokoro')
        assert.equal(namedPrompt.voice, 'af_heart')
        assert.equal(namedPrompt.refText, 'reference transcript')
        assert.deepEqual(namedPrompt.metadata, { speaker: 'heart' })
        const chunkDirect = await freshCacheModel.synthesizeChunk({ text: 'Hi!' }, { voice: namedPrompt })
        assert.ok(chunkDirect.audio.length > 0)

        using customPrompt = await freshCacheModel.encodeVoicePrompt(new Float16Array(64).fill(0.2), {
          label: 'cloned_fp16'
        })
        assert.equal(customPrompt.voice, 'cloned_fp16')
        using unlabeledPrompt = await freshCacheModel.encodeVoicePrompt(new Float16Array(64).fill(0.2))
        assert.equal(unlabeledPrompt.voice, 'custom')

        using emptyPrompt = await freshCacheModel.encodeVoicePrompt()
        assert.equal(emptyPrompt.voice, DEFAULT_KOKORO_VOICE)

        const badPrompt = new (namedPrompt.constructor)({ voice: 'bad', embedding: null })
        await assert.rejects(
          () => freshCacheModel.synthesizePhonemes('hˈaɪ', { voice: badPrompt }),
          MLXError
        )
        const emptyChunkRes = await freshCacheModel.synthesizeChunk({}, { voice: 'af_heart' })
        assert.equal(emptyChunkRes.audio.length, 0)
        assert.equal(freshCacheModel.splitText('Hi.').length, 1)
        using pathOnlyModel = new KokoroModel(MINI_KOKORO_CFG, {
          voicePath: path.join(tmpDir, 'voices', 'af_heart.safetensors')
        })
        using pathOnlyVoice = await pathOnlyModel.getVoice('af_heart')
        assert.equal(pathOnlyVoice.ndim, 3)
        await assert.rejects(() => freshCacheModel.getVoice('af_heart', null), MLXError)

        // Symbol.asyncDispose & AbortSignal cancellation on KokoroModel.synthesizePhonemes
        {
          await using asyncKokoro = new KokoroModel(MINI_KOKORO_CFG)
          assert.equal(asyncKokoro.disposed, false)
        }
        await assert.rejects(
          () => freshCacheModel.synthesizePhonemes('hˈaɪ', { voice: 'af_heart', signal: 'bad' }),
          MLXError
        )
        const preAbortedKokoro = new AbortController()
        preAbortedKokoro.abort()
        await assert.rejects(
          () => freshCacheModel.synthesizePhonemes('hˈaɪ', { voice: 'af_heart', signal: preAbortedKokoro.signal }),
          MLXError
        )
        const midAbortedKokoro = new AbortController()
        const midSynthPromise = freshCacheModel.synthesizePhonemes('həlˈoʊ wˈɜɹld', {
          voice: 'af_heart',
          signal: midAbortedKokoro.signal
        })
        midAbortedKokoro.abort()
        await assert.rejects(() => midSynthPromise, MLXError)

        using rawStyleTensor = array(new Float32Array(64).fill(0.3), [64])
        const resEmptyIpa = await synthesize('@@@', {
          modelInstance: loaded,
          voice: rawStyleTensor
        })
        assert.equal(resEmptyIpa.audio.length, 0)
      }

      // Auto-load & auto-dispose when modelInstance is omitted
      const autoRes = await synthesize('Metal TTS', { model: tmpDir })
      assert.ok(autoRes.audio.length > 0)

      await assert.rejects(() => synthesize('Hi', { cacheDir: tmpDir }), MLXError)
      const prevHfCache = process.env.HF_HUB_CACHE
      process.env.HF_HUB_CACHE = v1Dir
      try {
        await assert.rejects(() => synthesize('Hi'), MLXError)
      } finally {
        if (prevHfCache === undefined) delete process.env.HF_HUB_CACHE
        else process.env.HF_HUB_CACHE = prevHfCache
      }
      await assert.rejects(() => synthesize('Hi', { speed: 0 }), MLXError)
      await assert.rejects(() => synthesize('Hi', { modelInstance: {} }), MLXError)
      await assert.rejects(() => loadKokoro('org/missing-kokoro', { revision: 'main', cacheDir: tmpDir }), MLXError)

      // loadKokoro error paths (missing config.json, invalid JSON, missing weights, strict mismatch cleanup)
      const errDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-err-'))
      try {
        await assert.rejects(() => loadKokoro(errDir), MLXError)
        fs.writeFileSync(path.join(errDir, 'config.json'), '{corrupt')
        await assert.rejects(() => loadKokoro(errDir), MLXError)
        fs.writeFileSync(path.join(errDir, 'config.json'), JSON.stringify(MINI_KOKORO_CFG))
        await assert.rejects(() => loadKokoro(errDir), MLXError)
        using dummy = array([1.0])
        await saveSafetensors(path.join(errDir, 'model.safetensors'), { bogus_key: dummy })
        await assert.rejects(() => loadKokoro(errDir), MLXError)
      } finally {
        fs.rmSync(errDir, { recursive: true, force: true })
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
      fs.rmSync(q4Dir, { recursive: true, force: true })
      fs.rmSync(v1Dir, { recursive: true, force: true })
      fs.rmSync(wDir, { recursive: true, force: true })
    }
  })

  it('matches the exact 534-parameter shape manifest of real Kokoro-82M config.json', () => {
    const real82mCfg = {
      dim_in: 64,
      hidden_dim: 512,
      max_conv_dim: 512,
      max_dur: 50,
      n_layer: 3,
      n_mels: 80,
      n_token: 178,
      style_dim: 128,
      text_encoder_kernel_size: 5,
      plbert: {
        embedding_size: 128,
        hidden_size: 768,
        intermediate_size: 2048,
        max_position_embeddings: 512,
        num_attention_heads: 12,
        num_hidden_layers: 12,
        type_vocab_size: 2
      },
      istftnet: {
        gen_istft_hop_size: 5,
        gen_istft_n_fft: 20,
        resblock_dilation_sizes: [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        resblock_kernel_sizes: [3, 7, 11],
        upsample_initial_channel: 512,
        upsample_kernel_sizes: [20, 12],
        upsample_rates: [10, 6]
      }
    }

    using model82m = new KokoroModel(real82mCfg, { dtype: 'bfloat16' })
    assert.equal(model82m.config.decoder_encode_dim, 1024)

    const flat = model82m.flattenedParameters({ trainableOnly: false })
    assert.equal(Object.keys(flat).length, 534)

    // Verify 1024 -> 1024 -> 512 decoder & ISTFTNet vocoder shapes 1:1 against kokoro-v1_0.safetensors
    assert.deepEqual(flat['decoder.encode.conv1.weightG'].shape, [1024, 1, 1])
    assert.deepEqual(flat['decoder.encode.conv1.weightV'].shape, [1024, 3, 514])
    assert.deepEqual(flat['decoder.encode.conv1x1.weightV'].shape, [1024, 1, 514])
    assert.deepEqual(flat['decoder.encode.conv2.weightV'].shape, [1024, 3, 1024])
    assert.deepEqual(flat['decoder.decode.0.conv1.weightV'].shape, [1024, 3, 1090])
    assert.deepEqual(flat['decoder.decode.2.conv2.weightV'].shape, [1024, 3, 1024])
    assert.deepEqual(flat['decoder.decode.3.pool.weightV'].shape, [1090, 1, 3])
    assert.deepEqual(flat['decoder.decode.3.conv1.weightV'].shape, [512, 3, 1090])
    assert.deepEqual(flat['decoder.decode.3.conv1x1.weightV'].shape, [512, 1, 1090])
    assert.deepEqual(flat['decoder.decode.3.conv2.weightV'].shape, [512, 3, 512])
    assert.deepEqual(flat['decoder.generator.ups.0.weightV'].shape, [512, 256, 20])
    assert.deepEqual(flat['decoder.generator.ups.1.weightV'].shape, [256, 128, 12])
    assert.deepEqual(flat['decoder.generator.conv_post.weightV'].shape, [22, 7, 128])
  })

  const CACHED_REPOS = [
    'mlx-community/Kokoro-82M-bf16',
    'mlx-community/Kokoro-82M-4bit',
    'mlx-community/Kokoro-82M-6bit',
    'mlx-community/Kokoro-82M-8bit'
  ].filter(repo => {
    try {
      resolveModelDir(repo)
      return true
    } catch {
      return false
    }
  })

  it(
    'synthesizes finite speech across locally cached Kokoro-82M checkpoints (bf16, 4bit, 6bit, 8bit)',
    { skip: CACHED_REPOS.length === 0 ? 'No cached Kokoro-82M checkpoints in local HF hub' : false },
    async () => {
      for (const repo of CACHED_REPOS) {
        using realModel = await loadKokoro(repo)
        const res = await synthesize('Hello Metal.', {
          modelInstance: realModel,
          voice: 'af_heart'
        })
        assert.equal(res.sampleRate, 24000)
        assert.ok(res.duration > 0.6 && res.duration < 5.0, `${repo} unexpected duration ${res.duration}s`)
        assert.ok(res.audio.every(Number.isFinite), `${repo} produced non-finite samples`)
        const db = rmsDb(res.audio)
        assert.ok(db > -45 && db < -5, `${repo} unexpected RMS energy ${db} dB`)
      }
    }
  )
})
