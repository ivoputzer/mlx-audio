import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { clearCache, array, memorySnapshot, zeros } from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomSeed } from 'mlx-core/random'
import { quantize, saveWeights } from 'mlx-nn'
import { SileroVAD } from 'mlx-vad'
import { Moonshine, MoonshineAttention, MoonshineMLP, loadMoonshine } from 'mlx-stt'
import { KokoroModel, loadTtsModel } from 'mlx-tts'
import { createVoiceSession } from 'mlx-voice'

function makeSpeechTone (durationSec, sampleRate = 16000, freq = 290) {
  const n = Math.round(durationSec * sampleRate)
  const pcm = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate
    pcm[i] = 0.4 * (0.6 * Math.sin(2 * Math.PI * freq * t) + 0.4 * Math.sin(2 * Math.PI * freq * 2.2 * t))
  }
  return pcm
}

randomSeed(2026)
clearCache()
const baselineActive = memorySnapshot().active

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-voice-duplex-e2e-'))
const moonDir = path.join(tmpDir, 'moonshine-q4')
const kokoroDir = path.join(tmpDir, 'kokoro-mini')
fs.mkdirSync(moonDir, { recursive: true })
fs.mkdirSync(path.join(kokoroDir, 'voices'), { recursive: true })

try {
  // 1. Build miniature 4-bit quantized Moonshine STT checkpoint in os.tmpdir()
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
        '\u2581Hello': 3,
        '\u2581Moonshine': 4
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

    fs.writeFileSync(path.join(moonDir, 'config.json'), JSON.stringify(moonCfg, null, 2))
    fs.writeFileSync(path.join(moonDir, 'tokenizer.json'), JSON.stringify(moonTok, null, 2))
    await saveWeights(builder, path.join(moonDir, 'model.safetensors'))
  }

  // 2. Build miniature Kokoro-82M TTS checkpoint + af_heart voicepack in os.tmpdir()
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
    fs.writeFileSync(path.join(kokoroDir, 'config.json'), JSON.stringify(kokoroCfg, null, 2))
    await saveWeights(ttsBuilder, path.join(kokoroDir, 'model.safetensors'))
    using vHeart = array(new Float32Array(128).fill(0.25), [2, 1, 64])
    await saveSafetensors(path.join(kokoroDir, 'voices', 'af_heart.safetensors'), { voice: vHeart })
  }

  // 3. Run a 2-turn full-duplex conversation with mid-playback user barge-in!
  {
    using silero = new SileroVAD({ hidden_size: 16, encoder_channels: [16, 16, 16, 16] })
    // Verify SileroVAD initializes & disposes cleanly alongside spectral VADStream duplex turn loop
    assert.equal(silero.windowSamples, 512)

    using sttModel = await loadMoonshine(moonDir)
    using ttsPipeline = await loadTtsModel(kokoroDir, { voice: 'af_heart' })

    const events = []
    let turn1PlaybackStartedResolve
    const turn1PlaybackStarted = new Promise(resolve => {
      turn1PlaybackStartedResolve = resolve
    })

    using session = createVoiceSession({
      stt: sttModel,
      tts: ttsPipeline,
      vadOptions: {
        minSpeechMs: 120,
        minSilenceMs: 160
      },
      onTranscript: ev => events.push(`transcript:${ev.turnId}:${ev.text}`),
      onBargeIn: ev => events.push(`bargein:${ev.turnId}:${ev.reason}`),
      onTurn: async function * (_transcript, { turnId, signal }) {
        if (turnId === 1) {
          yield 'First duplex sentence plays immediately. '
          await new Promise(resolve => {
            const timer = setTimeout(resolve, 200)
            signal.addEventListener('abort', () => {
              clearTimeout(timer)
              resolve()
            }, { once: true })
          })
          if (!signal.aborted) {
            yield 'Second sentence should be cancelled by barge-in.'
          }
        } else {
          yield 'Barge-in succeeded! '
          yield 'Second turn completed cleanly.'
        }
      },
      speaker: async (audio, { turnId, signal }) => {
        assert.ok(audio instanceof Float32Array && audio.length > 0)
        events.push(`speaker-start:${turnId}`)
        if (turnId === 1) {
          turn1PlaybackStartedResolve()
          await new Promise((resolve, reject) => {
            const timer = setTimeout(resolve, 250)
            signal.addEventListener('abort', () => {
              clearTimeout(timer)
              events.push(`speaker-aborted:${turnId}`)
              const abortErr = new Error('Playback aborted by user barge-in')
              abortErr.name = 'AbortError'
              reject(abortErr)
            }, { once: true })
          })
        } else {
          events.push(`speaker-done:${turnId}`)
        }
      }
    })

    // Turn 1: User speaks 250 ms + 250 ms silence -> launches Turn 1
    await session.pushAudio(makeSpeechTone(0.25))
    await session.pushAudio(new Float32Array(4000))

    // Wait until Turn 1's first sentence reaches the speaker, then BARGE IN with Turn 2 speech!
    await turn1PlaybackStarted
    const bargeRes = await session.pushAudio(makeSpeechTone(0.28, 16000, 340))
    assert.equal(bargeRes.bargedIn, true)

    // Complete Turn 2 via trailing silence & flush()
    await session.pushAudio(new Float32Array(4000))
    await session.flush()

    assert.ok(events.includes('bargein:1:speech_onset'))
    assert.ok(events.includes('speaker-aborted:1'))
    assert.equal(events.filter(e => e === 'speaker-done:2').length, 2)
    // Turn 1 was interrupted so only Turn 2's completed assistant response was committed to history
    assert.equal(session.history.filter(h => h.role === 'assistant').length, 1)
    assert.equal(session.state, 'idle')
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true })
}

randomSeed(2026)
clearCache()
const activeDelta = memorySnapshot().active - baselineActive
assert.equal(activeDelta, 0, `Expected 0 B active memory delta, got ${activeDelta} B`)
console.log(`[05-duplex-voice-bargein-e2e] 2-turn Moonshine + Kokoro duplex voice with mid-playback barge-in | activeDelta=${activeDelta} B`)
