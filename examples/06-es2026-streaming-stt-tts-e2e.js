import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { array, clearCache, memorySnapshot, zeros } from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomSeed } from 'mlx-core/random'
import { quantize, saveWeights } from 'mlx-nn'
import { Moonshine, MoonshineAttention, MoonshineMLP, loadSttModel } from 'mlx-stt'
import { KokoroModel, loadTtsModel } from 'mlx-tts'

function makeSpeechBurst (durationSec, sampleRate = 16000, freq = 310) {
  const n = Math.round(durationSec * sampleRate)
  const pcm = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate
    pcm[i] = 0.42 * (0.6 * Math.sin(2 * Math.PI * freq * t) + 0.4 * Math.sin(2 * Math.PI * freq * 2.1 * t))
  }
  return pcm
}

randomSeed(20260401)
clearCache()
const baselineActive = memorySnapshot().active

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-es2026-streaming-e2e-'))
const sttDir = path.join(tmpDir, 'moonshine-stream')
const ttsDir = path.join(tmpDir, 'kokoro-stream')
fs.mkdirSync(sttDir, { recursive: true })
fs.mkdirSync(path.join(ttsDir, 'voices'), { recursive: true })

try {
  // 1. Create miniature 4-bit quantized Moonshine STT checkpoint
  const moonCfg = {
    model_type: 'moonshine',
    vocab_size: 8,
    hidden_size: 32,
    intermediate_size: 64,
    encoder_num_hidden_layers: 1,
    decoder_num_hidden_layers: 1,
    encoder_num_attention_heads: 4,
    decoder_num_attention_heads: 4,
    partial_rotary_factor: 0.5,
    max_position_embeddings: 32,
    bos_token_id: 1,
    eos_token_id: 2,
    pad_token_id: 0,
    quantization: { group_size: 32, bits: 4 }
  }
  const moonTok = {
    model: {
      vocab: {
        '<unk>': 0,
        '<s>': 1,
        '</s>': 2,
        '\u2581Streaming': 3,
        '\u2581Metal': 4
      },
      merges: []
    },
    added_tokens: [
      { id: 1, content: '<s>', special: true },
      { id: 2, content: '</s>', special: true }
    ]
  }
  {
    using builder = new Moonshine({ ...moonCfg, quantization: null })
    for (const [, mod] of builder.decoder.layers.namedModules()) {
      if (mod instanceof MoonshineAttention || mod instanceof MoonshineMLP) {
        for (const [k, p] of Object.entries(mod.parameters())) {
          if (p?.shape) {
            mod.update({ [k]: zeros(p.shape) }, { strict: false, disposeOld: true })
          }
        }
      }
    }
    const embData = new Float32Array(8 * 32)
    for (let d = 0; d < 16; d++) {
      embData[1 * 32 + d] = d < 8 ? 2.0 : -2.0
      embData[3 * 32 + d] = d < 8 ? 4.0 : -4.0
    }
    for (let d = 16; d < 32; d++) {
      embData[3 * 32 + d] = d < 24 ? 4.0 : -4.0
      embData[2 * 32 + d] = d < 24 ? 6.0 : -6.0
    }
    builder.decoder.embed_tokens.update({ weight: array(embData, [8, 32]) }, { strict: true, disposeOld: true })
    quantize(builder, { groupSize: 32, bits: 4 })
    fs.writeFileSync(path.join(sttDir, 'config.json'), JSON.stringify(moonCfg, null, 2))
    fs.writeFileSync(path.join(sttDir, 'tokenizer.json'), JSON.stringify(moonTok, null, 2))
    await saveWeights(builder, path.join(sttDir, 'model.safetensors'))
  }

  // 2. Create miniature Kokoro TTS checkpoint + voicepack
  const kokoroCfg = {
    n_token: 178,
    hidden_dim: 32,
    style_dim: 32,
    dim_in: 16,
    n_layer: 1,
    max_conv_dim: 32,
    max_dur: 3,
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
      resblock_kernel_sizes: [3],
      resblock_dilation_sizes: [[1, 3]],
      gen_istft_n_fft: 8,
      gen_istft_hop_size: 2,
      num_harmonics: 2
    }
  }
  {
    using ttsBuilder = new KokoroModel(kokoroCfg)
    fs.writeFileSync(path.join(ttsDir, 'config.json'), JSON.stringify(kokoroCfg, null, 2))
    await saveWeights(ttsBuilder, path.join(ttsDir, 'model.safetensors'))
    using vHeart = array(new Float32Array(128).fill(0.25), [2, 1, 64])
    await saveSafetensors(path.join(ttsDir, 'voices', 'af_heart.safetensors'), { voice: vHeart })
  }

  // 3. Demonstrate ES2026 `await using`, live chunked `transcribeStream`, and `AsyncIterable` `synthesizeStream`
  {
    await using stt = await loadSttModel(sttDir)
    await using tts = await loadTtsModel(ttsDir, { voice: 'af_heart' })
    await using prompt = await tts.encodeVoicePrompt('af_heart')

    async function * liveMicChunks () {
      yield new Float32Array(2400)
      yield makeSpeechBurst(0.32, 16000, 300)
      yield new Float32Array(4800)
      yield makeSpeechBurst(0.30, 16000, 360)
      yield new Float32Array(4800)
    }

    const sttSegments = []
    for await (const seg of stt.transcribeStream(liveMicChunks(), {
      vadOptions: { minSpeechMs: 120, minSilenceMs: 160 }
    })) {
      sttSegments.push(seg)
    }
    assert.equal(sttSegments.length, 2)

    async function * llmTokenStream () {
      yield 'Node.js and '
      yield 'C++ run fast on Metal. '
      yield 'Second streamed clause!'
    }

    const ttsChunks = []
    for await (const chunk of tts.stream(llmTokenStream(), {
      voice: prompt,
      lexicon: {
        'Node.js': 'nˈoʊd ʤˈeɪˈɛs',
        'C++': 'sˈi plˈʌs plˈʌs'
      }
    })) {
      assert.ok(chunk.audio instanceof Float32Array && chunk.audio.length > 0)
      ttsChunks.push(chunk)
    }
    assert.equal(ttsChunks.length, 2)
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true })
}

randomSeed(20260401)
clearCache()
const activeDelta = memorySnapshot().active - baselineActive
assert.equal(activeDelta, 0, `Expected 0 B active memory delta, got ${activeDelta} B`)
console.log(`[06-es2026-streaming-stt-tts-e2e] await using + transcribeStream + AsyncIterable synthesizeStream | activeDelta=${activeDelta} B`)
