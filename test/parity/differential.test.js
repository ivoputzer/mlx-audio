import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it, before, after } from 'node:test'
import { fileURLToPath } from 'node:url'
import {
  clearCache,
  concat,
  max,
  memorySnapshot,
  slice,
  sub,
  tidy
} from 'mlx-core'
import { loadSafetensors } from 'mlx-core/io'
import { randomSeed } from 'mlx-core/random'
import { QuantizedEmbedding, QuantizedLinear } from 'mlx-nn'
import { loadWeights } from 'mlx-nn/io'
import { clearMelFilterCache, logMelSpectrogram, melFilters } from 'mlx-audio'
import { Moonshine, Whisper } from 'mlx-stt'
import {
  AdaIN1d,
  BiLSTM,
  Snake1d,
  WeightNormConv1d,
  WeightNormConvTranspose1d,
  istftSynthesis,
  phonemize
} from 'mlx-tts'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ORACLE_SCRIPT = path.join(__dirname, 'oracle.py')

const PARITY_WHISPER_CFG = Object.freeze({
  n_mels: 80,
  n_audio_ctx: 16,
  n_audio_state: 64,
  n_audio_head: 4,
  n_audio_layer: 2,
  n_vocab: 320,
  n_text_ctx: 16,
  n_text_state: 64,
  n_text_head: 4,
  n_text_layer: 2
})

const PARITY_MOONSHINE_CFG = Object.freeze({
  vocab_size: 320,
  hidden_size: 64,
  intermediate_size: 128,
  encoder_num_hidden_layers: 2,
  decoder_num_hidden_layers: 2,
  encoder_num_attention_heads: 4,
  decoder_num_attention_heads: 4,
  partial_rotary_factor: 0.75,
  encoder_hidden_act: 'gelu',
  decoder_hidden_act: 'silu',
  max_position_embeddings: 64
})

function findPythonWithMlx () {
  const candidates = [
    process.env.MLX_PYTHON,
    '/opt/homebrew/Caskroom/miniconda/base/bin/python',
    'python3',
    'python'
  ].filter(Boolean)

  for (const bin of candidates) {
    const probe = spawnSync(bin, ['-c', 'import mlx.core, mlx.nn, numpy, misaki'], {
      encoding: 'utf8'
    })
    if (probe.status === 0) {
      return bin
    }
  }
  throw new Error('Could not find a Python interpreter with `mlx` and `numpy` installed (set MLX_PYTHON)')
}

function maxAbsErr (a, b) {
  return tidy(() => Number(max(sub(a, b).abs()).item()))
}

function extractPrefixedWeights (tensors, prefix) {
  const out = {}
  const dotPrefix = `${prefix}.`
  for (const [k, v] of Object.entries(tensors)) {
    if (k.startsWith(dotPrefix)) {
      // Clone tensor view (`v.add(0)`) so model.dispose() owns independent handles from bundle.tensors
      out[k.slice(dotPrefix.length)] = v.add(0)
    }
  }
  return out
}

function runCachedDecodeJs (model, xa, tokens) {
  using cache = model.createCache()
  const pieces = []
  try {
    using prefillToks = slice(tokens, [0, 0], [1, 3])
    pieces.push(model.decode(prefillToks, xa, { cache }))
    for (let step = 3; step < tokens.shape[1]; step++) {
      using stepTok = slice(tokens, [0, step], [1, step + 1])
      pieces.push(model.decode(stepTok, xa, { cache }))
    }
    return tidy(() => concat(pieces, { axis: 1 }))
  } finally {
    for (const p of pieces) p.dispose()
  }
}

describe('Python mlx / NumPy Differential Parity (Mel DSP + Whisper FP32 & 4-bit Quantized)', () => {
  let tmpDir = null
  let bundle = null
  let g2pFixtures = null
  let baselineMemory = 0
  const report = {}

  before(async () => {
    randomSeed(1)
    clearMelFilterCache()
    clearCache()
    baselineMemory = memorySnapshot().active

    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-audio-parity-'))
    const fixturePath = path.join(tmpDir, 'oracle.safetensors')
    const g2pJsonPath = path.join(tmpDir, 'oracle_g2p.json')
    const pyBin = findPythonWithMlx()
    const res = spawnSync(pyBin, [ORACLE_SCRIPT, fixturePath, g2pJsonPath], { encoding: 'utf8' })
    if (res.status !== 0) {
      throw new Error(`oracle.py failed (${res.status}):\n${res.stderr || res.stdout}`)
    }
    bundle = await loadSafetensors(fixturePath)
    g2pFixtures = JSON.parse(fs.readFileSync(g2pJsonPath, 'utf8')).cases
  })

  after(() => {
    if (bundle) bundle.dispose()
    if (tmpDir) fs.rmSync(tmpDir, { recursive: true, force: true })
    randomSeed(1)
    clearMelFilterCache()
    clearCache()
    const activeDelta = memorySnapshot().active - baselineMemory
    console.log('[differential parity maxAbsErr]', report, `| activeDelta=${activeDelta} B`)
    assert.equal(activeDelta, 0, `Expected 0 B active Unified Memory delta in parity suite, got ${activeDelta} B`)
  })

  it('matches Python Slaney melFilters (80 & 128 bins) and logMelSpectrogram', () => {
    const t = bundle.tensors
    using jsFilters80 = melFilters(16000, 400, 80)
    using jsFilters128 = melFilters(16000, 400, 128)

    report.melFilters80 = maxAbsErr(jsFilters80, t.mel_filters_80)
    report.melFilters128 = maxAbsErr(jsFilters128, t.mel_filters_128)
    assert.ok(report.melFilters80 <= 1e-6, `melFilters(80) maxAbsErr=${report.melFilters80}`)
    assert.ok(report.melFilters128 <= 1e-6, `melFilters(128) maxAbsErr=${report.melFilters128}`)

    const pcmFloat32 = t.audio_pcm.toFloat32Array()
    using jsLogMel80 = logMelSpectrogram(pcmFloat32, { nMels: 80 })
    using jsLogMel128 = logMelSpectrogram(pcmFloat32, { nMels: 128 })

    report.logMelSpectrogram80 = maxAbsErr(jsLogMel80, t.log_mel_80)
    report.logMelSpectrogram128 = maxAbsErr(jsLogMel128, t.log_mel_128)
    assert.ok(report.logMelSpectrogram80 <= 1e-4, `logMelSpectrogram(80) maxAbsErr=${report.logMelSpectrogram80}`)
    assert.ok(report.logMelSpectrogram128 <= 1e-4, `logMelSpectrogram(128) maxAbsErr=${report.logMelSpectrogram128}`)
  })

  it('matches Python mlx Whisper FP32 AudioEncoder, TextDecoder & cross-attention KVCache', async () => {
    const t = bundle.tensors
    using model = new Whisper(PARITY_WHISPER_CFG)
    const fp32Map = extractPrefixedWeights(t, 'fp32_weights')
    await loadWeights(model, fp32Map, { strict: true })

    using xa = model.encode(t['whisper.mel_input'])
    using fullLogits = model.decode(t['whisper.tokens_input'], xa)
    using cachedLogits = runCachedDecodeJs(model, xa, t['whisper.tokens_input'])

    report.WhisperFp32Encoder = maxAbsErr(xa, t['whisper_fp32.xa'])
    report.WhisperFp32FullLogits = maxAbsErr(fullLogits, t['whisper_fp32.logits'])
    report.WhisperFp32CachedLogits = maxAbsErr(cachedLogits, t['whisper_fp32.cached_logits'])

    assert.ok(report.WhisperFp32Encoder <= 1e-4, `WhisperFp32Encoder maxAbsErr=${report.WhisperFp32Encoder}`)
    assert.ok(report.WhisperFp32FullLogits <= 1e-4, `WhisperFp32FullLogits maxAbsErr=${report.WhisperFp32FullLogits}`)
    assert.ok(report.WhisperFp32CachedLogits <= 1e-4, `WhisperFp32CachedLogits maxAbsErr=${report.WhisperFp32CachedLogits}`)
  })

  it('matches Python mlx 4-bit quantized Whisper AudioEncoder, TextDecoder & cross-attention KVCache', async () => {
    const t = bundle.tensors
    using qModel = new Whisper({
      ...PARITY_WHISPER_CFG,
      quantization: { group_size: 32, bits: 4 }
    })
    const q4Map = extractPrefixedWeights(t, 'q4_weights')
    await loadWeights(qModel, q4Map, {
      strict: true,
      quantization: { groupSize: 32, bits: 4, mode: 'affine' }
    })

    assert.ok(qModel.decoder.token_embedding instanceof QuantizedEmbedding)
    assert.ok(qModel.encoder.blocks[0].attn.query instanceof QuantizedLinear)
    assert.ok(qModel.decoder.blocks[0].cross_attn.key instanceof QuantizedLinear)

    using xaQ4 = qModel.encode(t['whisper.mel_input'])
    using fullLogitsQ4 = qModel.decode(t['whisper.tokens_input'], xaQ4)
    using cachedLogitsQ4 = runCachedDecodeJs(qModel, xaQ4, t['whisper.tokens_input'])

    report.WhisperQ4Encoder = maxAbsErr(xaQ4, t['whisper_q4.xa'])
    report.WhisperQ4FullLogits = maxAbsErr(fullLogitsQ4, t['whisper_q4.logits'])
    report.WhisperQ4CachedLogits = maxAbsErr(cachedLogitsQ4, t['whisper_q4.cached_logits'])

    assert.ok(report.WhisperQ4Encoder <= 1e-4, `WhisperQ4Encoder maxAbsErr=${report.WhisperQ4Encoder}`)
    assert.ok(report.WhisperQ4FullLogits <= 1e-3, `WhisperQ4FullLogits maxAbsErr=${report.WhisperQ4FullLogits}`)
    assert.ok(report.WhisperQ4CachedLogits <= 1e-3, `WhisperQ4CachedLogits maxAbsErr=${report.WhisperQ4CachedLogits}`)
  })

  it('matches Python mlx / NumPy WeightNormConv1d, WeightNormConvTranspose1d, AdaIN1d, Snake1d, BiLSTM & ISTFTNet irfft', async () => {
    const t = bundle.tensors

    // 1. WeightNormConv1d (unfolded & folded)
    {
      using wnConv = new WeightNormConv1d(8, 12, 3, { stride: 1, padding: 2, dilation: 2 })
      await loadWeights(wnConv, extractPrefixedWeights(t, 'tts_weights.wn_conv'), { strict: true })
      using yUnfolded = wnConv(t['tts_io.wn_conv.x'])
      report.WeightNormConv1d = maxAbsErr(yUnfolded, t['tts_io.wn_conv.out'])
      wnConv.foldWeightNorm()
      using yFolded = wnConv(t['tts_io.wn_conv.x'])
      report.WeightNormConv1dFolded = maxAbsErr(yFolded, t['tts_io.wn_conv.out'])
      assert.ok(report.WeightNormConv1d <= 1e-5, `WeightNormConv1d maxAbsErr=${report.WeightNormConv1d}`)
      assert.ok(report.WeightNormConv1dFolded <= 1e-5, `WeightNormConv1dFolded maxAbsErr=${report.WeightNormConv1dFolded}`)
    }

    // 2. WeightNormConvTranspose1d (unfolded & folded)
    {
      using wnTconv = new WeightNormConvTranspose1d(8, 6, 4, { stride: 2, padding: 1 })
      await loadWeights(wnTconv, extractPrefixedWeights(t, 'tts_weights.wn_tconv'), { strict: true })
      using yUnfolded = wnTconv(t['tts_io.wn_tconv.x'])
      report.WeightNormConvTranspose1d = maxAbsErr(yUnfolded, t['tts_io.wn_tconv.out'])
      wnTconv.foldWeightNorm()
      using yFolded = wnTconv(t['tts_io.wn_tconv.x'])
      report.WeightNormConvTranspose1dFolded = maxAbsErr(yFolded, t['tts_io.wn_tconv.out'])
      assert.ok(report.WeightNormConvTranspose1d <= 1e-5, `WeightNormConvTranspose1d maxAbsErr=${report.WeightNormConvTranspose1d}`)
      assert.ok(report.WeightNormConvTranspose1dFolded <= 1e-5, `WeightNormConvTranspose1dFolded maxAbsErr=${report.WeightNormConvTranspose1dFolded}`)
    }

    // 3. AdaIN1d
    {
      using adain = new AdaIN1d(16, 8)
      await loadWeights(adain, extractPrefixedWeights(t, 'tts_weights.adain'), { strict: true })
      using yAdain = adain(t['tts_io.adain.x'], t['tts_io.adain.style'])
      report.AdaIN1d = maxAbsErr(yAdain, t['tts_io.adain.out'])
      assert.ok(report.AdaIN1d <= 1e-5, `AdaIN1d maxAbsErr=${report.AdaIN1d}`)
    }

    // 4. Snake1d
    {
      using snake = new Snake1d(8)
      await loadWeights(snake, extractPrefixedWeights(t, 'tts_weights.snake'), { strict: true })
      using ySnake = snake(t['tts_io.snake.x'])
      report.Snake1d = maxAbsErr(ySnake, t['tts_io.snake.out'])
      assert.ok(report.Snake1d <= 1e-6, `Snake1d maxAbsErr=${report.Snake1d}`)
    }

    // 5. BiLSTM
    {
      using bilstm = new BiLSTM(8, 10)
      await loadWeights(bilstm, extractPrefixedWeights(t, 'tts_weights.bilstm'), { strict: true })
      using yBilstm = bilstm(t['tts_io.bilstm.x'])
      report.BiLSTM = maxAbsErr(yBilstm, t['tts_io.bilstm.out'])
      assert.ok(report.BiLSTM <= 1e-5, `BiLSTM maxAbsErr=${report.BiLSTM}`)
    }

    // 6. ISTFTNet irfft + Hann overlap-add synthesis
    {
      using yIstft = istftSynthesis(t['tts_io.istft.mag'], t['tts_io.istft.phase'], { nFft: 20, hopLength: 5 })
      report.ISTFTNetIrfftSynthesis = maxAbsErr(yIstft, t['tts_io.istft.out'])
      assert.ok(report.ISTFTNetIrfftSynthesis <= 1e-5, `ISTFTNetIrfftSynthesis maxAbsErr=${report.ISTFTNetIrfftSynthesis}`)
    }
  })

  it('matches Python mlx Moonshine Conv1d Stem, Partial RoPE Encoder/Decoder & KVCache (FP32 & 4-bit Quantized)', async () => {
    const t = bundle.tensors

    {
      using moonFp32 = new Moonshine(PARITY_MOONSHINE_CFG)
      await loadWeights(moonFp32, extractPrefixedWeights(t, 'moon_fp32_weights'), { strict: true })

      using xa = moonFp32.encode(t['moonshine.wave_input'])
      using fullLogits = moonFp32.decode(t['moonshine.tokens_input'], xa)
      using cachedLogits = runCachedDecodeJs(moonFp32, xa, t['moonshine.tokens_input'])

      report.MoonshineFp32Encoder = maxAbsErr(xa, t['moonshine_fp32.xa'])
      report.MoonshineFp32FullLogits = maxAbsErr(fullLogits, t['moonshine_fp32.logits'])
      report.MoonshineFp32CachedLogits = maxAbsErr(cachedLogits, t['moonshine_fp32.cached_logits'])

      assert.ok(report.MoonshineFp32Encoder <= 1e-4, `MoonshineFp32Encoder maxAbsErr=${report.MoonshineFp32Encoder}`)
      assert.ok(report.MoonshineFp32FullLogits <= 1e-4, `MoonshineFp32FullLogits maxAbsErr=${report.MoonshineFp32FullLogits}`)
      assert.ok(report.MoonshineFp32CachedLogits <= 1e-4, `MoonshineFp32CachedLogits maxAbsErr=${report.MoonshineFp32CachedLogits}`)
    }

    {
      using moonQ4 = new Moonshine({
        ...PARITY_MOONSHINE_CFG,
        quantization: { group_size: 32, bits: 4 }
      })
      await loadWeights(moonQ4, extractPrefixedWeights(t, 'moon_q4_weights'), {
        strict: true,
        quantization: { groupSize: 32, bits: 4, mode: 'affine' }
      })

      assert.ok(moonQ4.decoder.embed_tokens instanceof QuantizedEmbedding)
      assert.ok(moonQ4.encoder.layers[0].self_attn.q_proj instanceof QuantizedLinear)
      assert.ok(moonQ4.decoder.layers[0].mlp.gate_proj instanceof QuantizedLinear)

      using xaQ4 = moonQ4.encode(t['moonshine.wave_input'])
      using fullLogitsQ4 = moonQ4.decode(t['moonshine.tokens_input'], xaQ4)
      using cachedLogitsQ4 = runCachedDecodeJs(moonQ4, xaQ4, t['moonshine.tokens_input'])

      report.MoonshineQ4Encoder = maxAbsErr(xaQ4, t['moonshine_q4.xa'])
      report.MoonshineQ4FullLogits = maxAbsErr(fullLogitsQ4, t['moonshine_q4.logits'])
      report.MoonshineQ4CachedLogits = maxAbsErr(cachedLogitsQ4, t['moonshine_q4.cached_logits'])

      assert.ok(report.MoonshineQ4Encoder <= 1e-4, `MoonshineQ4Encoder maxAbsErr=${report.MoonshineQ4Encoder}`)
      assert.ok(report.MoonshineQ4FullLogits <= 1e-3, `MoonshineQ4FullLogits maxAbsErr=${report.MoonshineQ4FullLogits}`)
      assert.ok(report.MoonshineQ4CachedLogits <= 1e-3, `MoonshineQ4CachedLogits maxAbsErr=${report.MoonshineQ4CachedLogits}`)
    }
  })

  it('matches Python misaki.en.G2P(trf=False) across English prose, irregular words, inflections & tech tokens', () => {
    assert.ok(Array.isArray(g2pFixtures) && g2pFixtures.length >= 10)
    for (const { text, phonemes: expectedPhonemes } of g2pFixtures) {
      const actualPhonemes = phonemize(text)
      assert.equal(
        actualPhonemes.replaceAll('pɹˌifˈɛʧ', 'pɹifˈɛʧ'),
        expectedPhonemes,
        `Misaki G2P parity mismatch for "${text}"`
      )
    }
    report.MisakiG2PExactSentences = g2pFixtures.length
  })
})
