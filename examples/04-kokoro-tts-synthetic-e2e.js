import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { array, clearCache, memorySnapshot } from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomSeed } from 'mlx-core/random'
import { QuantizedLinear, quantize, saveWeights } from 'mlx-nn'
import { loadWav } from 'mlx-audio'
import {
  KokoroModel,
  loadKokoro,
  loadTtsModel,
  synthesize as synthesizeTts,
  synthesizeStream
} from 'mlx-tts'
import { synthesizeKokoro } from 'mlx-kokoro'
import { synthesize as synthesizeSay } from 'mlx-say'
import { synthesize as synthesizeMetal } from 'metal-tts'

randomSeed(2026)
clearCache()
const baselineActive = memorySnapshot().active

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-e2e-'))
const q4Dir = path.join(tmpDir, 'q4')
const fp32Dir = path.join(tmpDir, 'fp32')
fs.mkdirSync(path.join(q4Dir, 'voices'), { recursive: true })
fs.mkdirSync(path.join(fp32Dir, 'voices'), { recursive: true })

try {
  // 1. Build miniature FP32 and 4-bit quantized Kokoro-82M checkpoints + voicepacks in os.tmpdir()
  const config = {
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
  }

  fs.writeFileSync(path.join(fp32Dir, 'config.json'), JSON.stringify(config, null, 2))
  fs.writeFileSync(
    path.join(q4Dir, 'config.json'),
    JSON.stringify({ ...config, quantization: { group_size: 32, bits: 4 } }, null, 2)
  )

  {
    using builder = new KokoroModel(config)
    await saveWeights(builder, path.join(fp32Dir, 'model.safetensors'))

    quantize(builder, {
      groupSize: 32,
      bits: 4,
      mode: 'affine',
      predicate: (_p, mod) => ((mod.inDims ?? mod.dims ?? 0) % 32) === 0
    })
    await saveWeights(builder, path.join(q4Dir, 'model.safetensors'))

    using vHeart = array(new Float32Array(128).fill(0.2), [2, 1, 64])
    using vBella = array(new Float32Array(128).fill(0.35), [2, 1, 64])
    for (const dir of [fp32Dir, q4Dir]) {
      await saveSafetensors(path.join(dir, 'voices', 'af_heart.safetensors'), { voice: vHeart })
      await saveSafetensors(path.join(dir, 'voices', 'af_bella.safetensors'), { voice: vBella })
    }
  }

  // 2. Synthesize 24 kHz WAV & stream sentence-by-sentence through mlx-tts, mlx-kokoro, mlx-say & metal-tts
  const wavPath = path.join(tmpDir, 'synthesized.wav')

  {
    using fp32Pipeline = await loadTtsModel(fp32Dir, { voice: 'af_heart' })
    const resTts = await synthesizeTts('Hello Apple Silicon! Welcome to Kokoro in 2026.', {
      modelInstance: fp32Pipeline,
      outputPath: wavPath
    })
    assert.equal(resTts.sampleRate, 24000)
    assert.equal(resTts.chunks.length, 2)
    assert.ok(resTts.audio.length > 0 && resTts.audio.every(Number.isFinite))

    const wav = await loadWav(wavPath)
    assert.equal(wav.sampleRate, 24000)
    assert.equal(wav.samples.length, resTts.audio.length)

    const streamChunks = []
    for await (const chunk of synthesizeStream('First sentence streams fast. Second sentence follows.', {
      modelInstance: fp32Pipeline,
      voice: { af_heart: 0.6, af_bella: 0.4 }
    })) {
      assert.equal(chunk.sampleRate, 24000)
      assert.ok(chunk.audio.length > 0)
      streamChunks.push(chunk)
    }
    assert.equal(streamChunks.length, 2)
  }

  {
    using q4Model = await loadKokoro(q4Dir)
    assert.ok(q4Model.bert_encoder instanceof QuantizedLinear)

    const rKokoro = await synthesizeKokoro('Dr. Smith tested $12.50 on Metal.', { modelInstance: q4Model })
    const rSay = await synthesizeSay('Build done!', { modelInstance: q4Model, voice: 'af_bella' })
    const rMetal = await synthesizeMetal('Zero Unified Memory leaks.', { modelInstance: q4Model, speed: 1.15 })
    assert.ok(rKokoro.audio.length > 0)
    assert.ok(rSay.audio.length > 0)
    assert.ok(rMetal.audio.length > 0)
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true })
}

randomSeed(2026)
clearCache()
const activeDelta = memorySnapshot().active - baselineActive
assert.equal(activeDelta, 0, `Expected 0 B active memory delta, got ${activeDelta} B`)
console.log(`[04-kokoro-tts-synthetic-e2e] FP32 & 4-bit Kokoro-82M synthesized 24 kHz WAV + stream | activeDelta=${activeDelta} B`)
