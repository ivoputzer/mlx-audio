import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  evalSync,
  memorySnapshot,
  tidy,
  zeros
} from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomNormal, randomSeed } from 'mlx-core/random'
import { saveWeights } from 'mlx-nn/io'
import { encodeWav, loadWav } from 'mlx-audio'
import { VADStream } from 'mlx-vad'
import { Moonshine, MoonshineAttention, MoonshineMLP, Whisper } from 'mlx-stt'
import {
  DEFAULT_KOKORO_MODEL,
  DEFAULT_KOKORO_VOICE,
  KokoroModel,
  loadKokoro,
  loadTtsModel
} from 'mlx-tts'
import * as voiceRoot from 'mlx-voice'
import * as sessionSubpath from 'mlx-voice/session'
import * as cliSubpath from 'mlx-voice/cli'
import {
  DEFAULT_VOICE_STT_MODEL,
  VoiceSession,
  createVoiceSession,
  extractSpeakableClauses,
  runDuplexStream,
  runVoiceCli,
  version
} from 'mlx-voice'

function makeSpeechBurst (durationSec = 0.28, sampleRate = 16000) {
  const n = Math.round(durationSec * sampleRate)
  const buf = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate
    buf[i] = 0.4 * (0.6 * Math.sin(2 * Math.PI * 300 * t) + 0.4 * Math.sin(2 * Math.PI * 700 * t))
  }
  return buf
}

function createCaptureIo (stdin = null) {
  let out = ''
  let err = ''
  return {
    io: {
      stdout: s => { out += s },
      stderr: s => { err += s },
      ...(stdin !== null ? { stdin } : {})
    },
    getOut: () => out,
    getErr: () => err
  }
}

const MINI_KOKORO_CFG = Object.freeze({
  n_token: 178,
  hidden_dim: 32,
  style_dim: 32,
  dim_in: 16,
  n_layer: 1,
  max_conv_dim: 32,
  max_dur: 2,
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
})

const EXPECTED_VOICE_VERSION = createRequire(import.meta.url)('../../packages/voice/package.json').version

describe('mlx-voice Full-Duplex VoiceSession, Streaming Sentence TTS, Barge-In & CLI', () => {
  let baseMem = 0

  before(() => {
    randomSeed(41)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    baseMem = memorySnapshot().active
  })

  after(() => {
    clearCache()
    const delta = memorySnapshot().active - baseMem
    assert.equal(delta, 0, `Expected 0 B active Unified Memory delta in voice-session-cli suite, got ${delta} B`)
  })

  it('extracts speakable streaming clauses and validates VoiceSession constructor & lifecycle guards', async () => {
    assert.equal(version, EXPECTED_VOICE_VERSION)
    assert.equal(DEFAULT_VOICE_STT_MODEL, 'mlx-community/whisper-large-v3-turbo')
    assert.equal(voiceRoot.VoiceSession, VoiceSession)
    assert.equal(voiceRoot.VoiceSession, sessionSubpath.VoiceSession)
    assert.equal(voiceRoot.runVoiceCli, cliSubpath.runVoiceCli)

    assert.throws(() => extractSpeakableClauses(123), MLXError)
    assert.deepEqual(extractSpeakableClauses('', false), { clauses: [], remaining: '' })
    assert.deepEqual(extractSpeakableClauses('  \n\n  ', true), { clauses: [], remaining: '' })

    const partial = extractSpeakableClauses('Pi is 3.14 today. Ready? Go;\nNext fragment', false)
    assert.deepEqual(partial.clauses, ['Pi is 3.14 today.', 'Ready?', 'Go;'])
    assert.equal(partial.remaining, 'Next fragment')
    assert.deepEqual(extractSpeakableClauses(partial.remaining, true), {
      clauses: ['Next fragment'],
      remaining: ''
    })

    // Constructor option guards
    assert.throws(() => createVoiceSession(null), MLXError)
    assert.throws(() => createVoiceSession([]), MLXError)
    assert.throws(() => createVoiceSession({ sttModel: '' }), MLXError)
    assert.throws(() => createVoiceSession({ ttsModel: 'bad\0id' }), MLXError)
    assert.throws(() => createVoiceSession({ voice: 123 }), MLXError)
    assert.throws(() => createVoiceSession({ speed: 0 }), MLXError)
    assert.throws(() => createVoiceSession({ onTurn: 'bad' }), MLXError)
    assert.throws(() => createVoiceSession({ speaker: 'bad' }), MLXError)
    assert.throws(() => createVoiceSession({ vad: {} }), MLXError)

    // External VADStream ownership vs owned VADStream disposal
    const extVad = new VADStream({ sampleRate: 16000 })
    const nullOpts = Object.assign(Object.create(null), {
      vad: extVad,
      voice: 'am_adam',
      speed: 1.15,
      bargeInOnSpeechStart: false
    })
    const extSession = createVoiceSession(nullOpts)
    assert.equal(extSession.vad, extVad)
    assert.equal(extSession.voice, 'am_adam')
    assert.equal(extSession.speed, 1.15)
    assert.equal(extSession.state, 'idle')
    assert.equal(extSession.activeTurnId, null)
    assert.equal(extSession.interrupt(), false)
    await assert.rejects(() => extSession.pushAudio('bad'), MLXError)
    await extSession.pushAudio(new Float32Array(0))
    assert.equal(extSession.dispose(), true)
    assert.equal(extSession.dispose(), false)
    assert.equal(extSession.state, 'closed')
    assert.equal(extVad.disposed, false)
    extVad.dispose()

    await assert.rejects(() => extSession.pushAudio(new Float32Array(320)), MLXError)
    await assert.rejects(() => extSession.say('hello'), MLXError)
    assert.throws(() => extSession.interrupt(), MLXError)
    await assert.rejects(() => extSession.flush(), MLXError)

    {
      using defaultSession = createVoiceSession({ sampleRate: 16000 })
      assert.equal(defaultSession.sttModel, DEFAULT_VOICE_STT_MODEL)
      assert.equal(defaultSession.ttsModel, DEFAULT_KOKORO_MODEL)
      assert.equal(defaultSession.voice, DEFAULT_KOKORO_VOICE)
    }
  })

  it('streams LLM sentence deltas into TTS & speaker, handles deterministic barge-in, say(), interrupt() & afplay spawn', async () => {
    const speechStarts = []
    const transcripts = []
    const responseChunks = []
    const audioOutputs = []
    const bargeIns = []
    const stateChanges = []
    const errors = []

    let turnCount = 0
    let turn1SpeakGateResolve
    const turn1SpeakGate = new Promise(resolve => {
      turn1SpeakGateResolve = resolve
    })

    const session = createVoiceSession({
      vadOptions: { minSpeechMs: 120, minSilenceMs: 160 },
      stt: async samples => {
        assert.ok(samples.length > 0)
        turnCount++
        if (turnCount === 1) return 'first turn question'
        if (turnCount === 2) return { text: 'second turn after barge in' }
        return {}
      },
      tts: async function * (clause, { signal }) {
        if (signal.aborted) return
        yield {
          text: clause,
          phonemes: 'həlˈoʊ',
          audio: new Float32Array(240).fill(0.1),
          sampleRate: 24000,
          duration: 0.01
        }
      },
      onSpeechStart: ev => speechStarts.push(ev),
      onTranscript: ev => transcripts.push(ev),
      onResponseChunk: ev => responseChunks.push(ev),
      onAudioOutput: ev => audioOutputs.push(ev),
      onBargeIn: ev => bargeIns.push(ev),
      onStateChange: ev => stateChanges.push(ev),
      onError: (err, ctx) => errors.push({ err, ctx }),
      onTurn: async function * (transcript, { turnId, signal }) {
        if (turnId === 1) {
          yield ''
          yield 'Clause one! '
          await new Promise(resolve => {
            const t = setTimeout(resolve, 150)
            signal.addEventListener('abort', () => { clearTimeout(t); resolve() }, { once: true })
          })
          yield 'Clause two.'
        } else {
          yield `Echo: ${transcript.slice(0, 6)}`
          yield transcript.slice(6)
        }
      },
      speaker: async (_pcm, { turnId, signal }) => {
        if (turnId === 1) {
          turn1SpeakGateResolve()
          await new Promise((resolve, reject) => {
            const t = setTimeout(resolve, 200)
            signal.addEventListener('abort', () => {
              clearTimeout(t)
              reject(new Error('speaker aborted'))
            }, { once: true })
          })
        }
      }
    })

    // Feed Turn 1 in small multi-chunk slices + leading silence so #slicePcmSpan & #prunePcmBefore cover multi-buffer spans
    await session.pushAudio(new Float32Array(4000))
    const speech1 = makeSpeechBurst(0.28)
    for (let offset = 0; offset < speech1.length; offset += 700) {
      await session.pushAudio(speech1.subarray(offset, Math.min(speech1.length, offset + 700)))
    }
    assert.equal(session.state, 'listening')
    await session.pushAudio(new Float32Array(1200))
    await session.pushAudio(new Float32Array(4000))

    // Wait for Clause 1 to reach speaker, then barge in!
    await turn1SpeakGate
    assert.ok(session.activeTurnId !== null)
    const bargePush = await session.pushAudio(makeSpeechBurst(0.26))
    assert.equal(bargePush.bargedIn, true)

    // Finish Turn 2 via trailing silence, await idle, then push a 3rd silent/empty-transcript turn flushed at EOF
    await session.pushAudio(new Float32Array(4000))
    await session.waitForIdle()
    await session.pushAudio(makeSpeechBurst(0.22))
    const flushedSegs = await session.flush()
    assert.equal(flushedSegs.length, 1)

    assert.ok(speechStarts.length >= 2)
    assert.equal(transcripts.length, 2)
    assert.ok(responseChunks.length >= 2)
    assert.ok(audioOutputs.length >= 2)
    assert.equal(bargeIns.length, 1)
    assert.equal(bargeIns[0].reason, 'speech_onset')
    assert.ok(stateChanges.some(s => s.state === 'speaking'))
    assert.equal(errors.length, 0)

    // speak() / say() preemption, manual interrupt(), and waitForIdle()
    let sayGateResolve
    const sayGate = new Promise(resolve => { sayGateResolve = resolve })
    const slowSession = createVoiceSession({
      tts: async function * (text) {
        yield { samples: new Float32Array(120).fill(0.05) }
        await new Promise(resolve => setTimeout(resolve, 60))
        yield { text, audio: new Float32Array(120).fill(0.05) }
      },
      speaker: async (_pcm, { signal }) => {
        sayGateResolve()
        await new Promise((resolve, reject) => {
          const t = setTimeout(resolve, 150)
          signal.addEventListener('abort', () => {
            clearTimeout(t)
            const e = new Error('aborted')
            e.name = 'AbortError'
            reject(e)
          }, { once: true })
        })
      }
    })

    const firstSayPromise = slowSession.speak('Long greeting one. Long greeting two.')
    await sayGate
    // Preempt first say with a second say, then interrupt manually!
    const secondSayPromise = slowSession.say('Replacement greeting.')
    assert.equal(slowSession.interrupt('user_cancel'), true)
    // Second interrupt on already-aborted active turn returns false
    assert.equal(slowSession.interrupt('duplicate'), false)
    const [r1, r2] = await Promise.all([firstSayPromise, secondSayPromise])
    assert.equal(r1.interrupted, true)
    assert.equal(r2.interrupted, true)
    await slowSession.waitForIdle()
    slowSession.close()

    // play: true with mocked afplay spawnImpl + string onTurn + completed say()
    let spawnedBins = 0
    const playSession = createVoiceSession({
      play: true,
      spawnImpl: (bin, _args) => {
        assert.equal(bin, '/usr/bin/afplay')
        spawnedBins++
        const child = new EventEmitter()
        child.kill = () => setImmediate(() => child.emit('close', 0))
        setImmediate(() => child.emit('close', 0))
        return child
      },
      stt: { transcribe: () => 'hello mac' },
      tts: {
        synthesizeStream: async function * (t) {
          yield { text: t, audio: new Float32Array(160).fill(0.1), sampleRate: 24000 }
        }
      },
      onTurn: t => `Reply: ${t}!`
    })

    const sayDone = await playSession.say('System online.')
    assert.equal(sayDone.interrupted, false)
    await playSession.pushAudio(makeSpeechBurst(0.25))
    await playSession.flush()
    assert.equal(spawnedBins, 2)
    playSession.close()
    session.close()
  })

  it('supports Moonshine, Whisper, KokoroModel, TtsPipeline, lazy disk loading, error propagation & runDuplexStream formats', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-voice-models-'))
    const moonDir = path.join(tmpDir, 'moon')
    const kokoroDir = path.join(tmpDir, 'kokoro')
    fs.mkdirSync(moonDir, { recursive: true })
    fs.mkdirSync(path.join(kokoroDir, 'voices'), { recursive: true })

    try {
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
        max_position_embeddings: 16
      }
      {
        using m = new Moonshine(moonCfg)
        for (const [, mod] of m.decoder.layers.namedModules()) {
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
          embData[4 * 32 + d] = d < 8 ? 4.0 : -4.0
        }
        for (let d = 16; d < 32; d++) {
          embData[4 * 32 + d] = d < 24 ? 4.0 : -4.0
          embData[2 * 32 + d] = d < 24 ? 6.0 : -6.0
        }
        m.decoder.embed_tokens.update({ weight: array(embData, [8, 32]) }, { strict: true, disposeOld: true })
        fs.writeFileSync(path.join(moonDir, 'config.json'), JSON.stringify(moonCfg))
        await saveWeights(m, path.join(moonDir, 'model.safetensors'))

        using k = new KokoroModel(MINI_KOKORO_CFG)
        fs.writeFileSync(path.join(kokoroDir, 'config.json'), JSON.stringify(MINI_KOKORO_CFG))
        await saveWeights(k, path.join(kokoroDir, 'model.safetensors'))
        using vHeart = array(new Float32Array(128).fill(0.2), [2, 1, 64])
        await saveSafetensors(path.join(kokoroDir, 'voices', 'af_heart.safetensors'), { voice: vHeart })
      }

      // 1. Lazy model loading & owned disposal via sttModel + ttsModel paths
      {
        const lazySession = createVoiceSession({
          sttModel: moonDir,
          ttsModel: kokoroDir,
          voice: 'af_heart',
          sttLoadOptions: { strict: true },
          ttsLoadOptions: { strict: true }
        })
        await lazySession.pushAudio(makeSpeechBurst(0.25))
        await lazySession.flush()
        assert.ok(lazySession.history.length >= 2)
        lazySession.close()
      }

      // 2. Direct Whisper + KokoroModel instances & direct Moonshine + TtsPipeline instances
      {
        using whisper = new Whisper({
          n_mels: 16,
          n_audio_ctx: 10,
          n_audio_state: 32,
          n_audio_head: 4,
          n_audio_layer: 1,
          n_vocab: 300,
          n_text_ctx: 16,
          n_text_state: 32,
          n_text_head: 4,
          n_text_layer: 1
        })
        using kokoro = await loadKokoro(kokoroDir)

        using s1 = createVoiceSession({
          stt: whisper,
          tts: kokoro,
          onTurn: () => '' // empty string skips TTS cleanly
        })
        await s1.pushAudio(makeSpeechBurst(0.25))
        await s1.flush()
        const sayRes = await s1.say('Hi.')
        assert.ok(sayRes.audioChunks.length >= 1)

        using pipeline = await loadTtsModel(kokoroDir)
        let sttObjCall = 0
        using s2 = createVoiceSession({
          stt: {
            transcribe: () => {
              sttObjCall++
              return sttObjCall === 1 ? { text: 'ok' } : {}
            }
          },
          tts: {
            stream: async function * (t) {
              yield { text: t, audio: new Float32Array(80) }
            }
          },
          onTurn: () => null // non-string non-iterable response handled cleanly
        })
        await s2.pushAudio(makeSpeechBurst(0.25))
        await s2.flush()
        await s2.pushAudio(makeSpeechBurst(0.25))
        await s2.flush()
        const s2Say = await s2.say('First. Second.')
        assert.equal(s2Say.audioChunks.length, 2)
        using pipeSession = createVoiceSession({ tts: pipeline })
        const sayPipe = await pipeSession.say('Hi.')
        assert.ok(sayPipe.audioChunks.length >= 1)

        // Abort phases: mid-STT, mid-onTurn promise, mid-generator delta (with null delta & complete sentence), onAudioOutput interrupt while VAD isSpeaking, and AbortError / abort-message catch
        const phaseSession = createVoiceSession({
          bargeInOnSpeechStart: false,
          stt: async (_samples, { signal }) => {
            if (!signal.aborted && phaseMode === 'stt') phaseSession.interrupt('mid_stt')
            return 'phase test'
          },
          tts: async function * (t) {
            yield { text: t, audio: new Float32Array(80) }
          },
          onAudioOutput: () => {
            if (phaseMode === 'on_audio') {
              phaseSession.interrupt('mid_audio_emit')
            }
          },
          onTurn: async (_t) => {
            if (phaseMode === 'onturn') {
              phaseSession.interrupt('mid_onturn')
              return 'ignored'
            }
            if (phaseMode === 'gen') {
              return (async function * () {
                yield null
                yield 'Done. '
                phaseSession.interrupt('mid_gen')
                yield 'Never reached.'
              })()
            }
            return 'First clause. Second clause.'
          }
        })
        let phaseMode = 'stt'
        await phaseSession.pushAudio(makeSpeechBurst(0.25))
        await phaseSession.flush()

        phaseMode = 'onturn'
        await phaseSession.pushAudio(makeSpeechBurst(0.25))
        await phaseSession.flush()

        phaseMode = 'gen'
        await phaseSession.pushAudio(makeSpeechBurst(0.25))
        await phaseSession.flush()

        // Put VAD into active speaking state while say() runs, then interrupt inside onAudioOutput (covers vad.isSpeaking ? 'listening' : 'idle' & multi-clause abort)
        phaseMode = 'on_audio'
        await phaseSession.pushAudio(makeSpeechBurst(0.25))
        assert.equal(phaseSession.vad.isSpeaking, true)
        const midAudioRes = await phaseSession.say('Clause A. Clause B.')
        assert.equal(midAudioRes.interrupted, true)
        assert.equal(phaseSession.state, 'listening')
        phaseSession.close()

        // Speaker throwing AbortError (by name) or "playback aborted" (by message) without pre-aborted signal, and error object without message
        const abortNameSession = createVoiceSession({
          tts: async function * (t) { yield { text: t, audio: new Float32Array(40) } },
          speaker: async () => {
            const e = new Error('stopped')
            e.name = 'AbortError'
            throw e
          }
        })
        assert.equal((await abortNameSession.say('Test.')).interrupted, true)
        abortNameSession.close()

        const abortMsgSession = createVoiceSession({
          tts: async function * (t) { yield { text: t, audio: new Float32Array(40) } },
          speaker: async () => { throw new Error('stream aborted early') }
        })
        assert.equal((await abortMsgSession.say('Test.')).interrupted, true)
        abortMsgSession.close()

        const nonAbortEmptyErrSession = createVoiceSession({
          tts: async function * (t) { yield { text: t, audio: new Float32Array(40) } },
          speaker: async () => {
            const e = new Error()
            delete e.message
            throw e
          }
        })
        await assert.rejects(() => nonAbortEmptyErrSession.say('Test.'))
        nonAbortEmptyErrSession.close()

        const primitiveErrSession = createVoiceSession({
          tts: async function * (t) { yield { text: t, audio: new Float32Array(40) } },
          speaker: () => {
            const nonErrorObj = { code: 'CUSTOM_FAIL' }
            return Promise.reject(nonErrorObj)
          }
        })
        await assert.rejects(() => primitiveErrSession.say('Test.'))
        primitiveErrSession.close()
      }

      // 3. Error emission & propagation on invalid stt / tts adapters (with & without 'error' listener)
      {
        const badTtsNoListener = createVoiceSession({ tts: {} })
        await assert.rejects(() => badTtsNoListener.say('Fail.'), MLXError)
        badTtsNoListener.close()

        const capturedErrs = []
        const badSttSession = createVoiceSession({
          stt: {},
          onError: (err, ctx) => capturedErrs.push({ err, ctx })
        })
        await badSttSession.pushAudio(makeSpeechBurst(0.25))
        await badSttSession.flush()
        assert.equal(capturedErrs.length, 1)
        assert.equal(capturedErrs[0].ctx.phase, 'turn')
        badSttSession.close()
      }

      // 4. runDuplexStream across Float32Array, f32le split-byte chunks, s16le chunks, external session & validation guards
      const burst = makeSpeechBurst(0.26)
      const silence = new Float32Array(4000)
      const fullWave = new Float32Array(burst.length + silence.length)
      fullWave.set(burst, 0)
      fullWave.set(silence, burst.length)

      // f32le with odd 1-byte initial chunk (numSamples === 0) + rest
      const rawF32Bytes = new Uint8Array(fullWave.buffer, fullWave.byteOffset, fullWave.byteLength)
      const splitF32 = [rawF32Bytes.subarray(0, 2), rawF32Bytes.subarray(2, 501), rawF32Bytes.subarray(501)]
      const f32Summary = await runDuplexStream(splitF32, {
        inputFormat: 'f32le',
        yieldBetweenChunks: true,
        stt: () => 'streamed float32',
        tts: async function * (t) {
          yield { text: t, audio: new Float32Array(100), sampleRate: 24000 }
        }
      })
      assert.equal(f32Summary.transcripts.length, 1)
      assert.equal(f32Summary.responses.length, 1)
      assert.equal(f32Summary.audioOutputs.length, 1)

      // s16le byte stream + external caller-owned session
      const s16Bytes = new Uint8Array(fullWave.length * 2)
      const dv = new DataView(s16Bytes.buffer)
      for (let i = 0; i < fullWave.length; i++) {
        dv.setInt16(i * 2, Math.round(fullWave[i] * 32767), true)
      }
      using extSession = createVoiceSession({
        stt: () => 'streamed int16',
        tts: async function * (t) {
          yield { text: t, audio: new Float32Array(100), sampleRate: 24000 }
        }
      })
      const s16Summary = await runDuplexStream([s16Bytes], {
        session: extSession,
        inputFormat: 's16le'
      })
      assert.equal(s16Summary.transcripts[0].text, 'streamed int16')
      assert.equal(extSession.disposed, false)

      await assert.rejects(() => runDuplexStream(123), MLXError)
      await assert.rejects(() => runDuplexStream([], null), MLXError)
      await assert.rejects(() => runDuplexStream([], { inputFormat: 'mulaw' }), MLXError)
      await assert.rejects(() => runDuplexStream(['bad-chunk']), MLXError)
      await assert.rejects(() => runDuplexStream(['bad-wav-chunk'], { inputFormat: 'wav' }), MLXError)

      // Streaming RIFF/WAVE inputFormat: 'wav' (split header, JUNK chunk, 16-bit PCM mono, 24kHz stereo float32 resampled, Float32Array passthrough & malformed WAV guards)
      const wav16Mono = encodeWav(fullWave, { sampleRate: 16000, channels: 1, bitDepth: 16 })
      // Insert an odd-sized 5-byte JUNK chunk + 1 pad byte between fmt (bytes 0..35) and data (bytes 36..)
      const junkChunk = new Uint8Array(8 + 6)
      junkChunk.set([0x4a, 0x55, 0x4e, 0x4b, 5, 0, 0, 0, 1, 2, 3, 4, 5, 0])
      const wavWithJunk = new Uint8Array(wav16Mono.length + junkChunk.length)
      wavWithJunk.set(wav16Mono.subarray(0, 36), 0)
      wavWithJunk.set(junkChunk, 36)
      wavWithJunk.set(wav16Mono.subarray(36), 36 + junkChunk.length)

      // Stream in tiny chunks splitting RIFF header (<12 bytes), JUNK chunk, data header, and odd 1-byte PCM tail
      const wavPieces = [
        wavWithJunk.subarray(0, 6),
        wavWithJunk.subarray(6, 42),
        wavWithJunk.subarray(42, 61),
        wavWithJunk.subarray(61),
        new Float32Array(0)
      ]
      const wavSummary = await runDuplexStream(wavPieces, {
        inputFormat: 'wav',
        stt: () => 'streamed wav junk',
        tts: async function * (t) {
          yield { text: t, audio: new Float32Array(80), sampleRate: 24000 }
        }
      })
      assert.equal(wavSummary.transcripts[0].text, 'streamed wav junk')

      // Stereo 24 kHz 32-bit IEEE float WAV resampled on the fly to 16 kHz mono + trailing post-data bytes ignored
      const burst24 = makeSpeechBurst(0.26, 24000)
      const sil24 = new Float32Array(6000)
      const stereo24 = new Float32Array((burst24.length + sil24.length) * 2)
      for (let i = 0; i < burst24.length; i++) {
        stereo24[i * 2] = burst24[i]
        stereo24[i * 2 + 1] = burst24[i]
      }
      const wav24StereoF32 = encodeWav(stereo24, { sampleRate: 24000, channels: 2, bitDepth: 32 })
      const wav24WithFooter = new Uint8Array(wav24StereoF32.length + 8)
      wav24WithFooter.set(wav24StereoF32, 0)
      const wav24Res = await runDuplexStream([wav24WithFooter.subarray(0, 44), wav24WithFooter.subarray(44, 45), wav24WithFooter.subarray(45)], {
        inputFormat: 'wav',
        stt: () => 'resampled stereo float wav',
        tts: async function * (t) {
          yield { text: t, audio: new Float32Array(80), sampleRate: 24000 }
        }
      })
      assert.equal(wav24Res.transcripts[0].text, 'resampled stereo float wav')

      // Malformed WAV stream errors: bad magic, data before fmt, invalid fmt size/bitDepth, truncated header at EOF
      await assert.rejects(
        () => runDuplexStream([new Uint8Array(16)], { inputFormat: 'wav' }),
        MLXError
      )
      const dataBeforeFmt = new Uint8Array(20)
      dataBeforeFmt.set([0x52, 0x49, 0x46, 0x46, 12, 0, 0, 0, 0x57, 0x41, 0x56, 0x45, 0x64, 0x61, 0x74, 0x61, 0, 0, 0, 0])
      await assert.rejects(() => runDuplexStream([dataBeforeFmt], { inputFormat: 'wav' }), MLXError)

      const shortFmt = new Uint8Array(28)
      shortFmt.set([0x52, 0x49, 0x46, 0x46, 20, 0, 0, 0, 0x57, 0x41, 0x56, 0x45, 0x66, 0x6d, 0x74, 0x20, 8, 0, 0, 0])
      await assert.rejects(() => runDuplexStream([shortFmt], { inputFormat: 'wav' }), MLXError)

      const badBitDepthWav = new Uint8Array(wav16Mono.slice(0, 44))
      badBitDepthWav[34] = 8
      await assert.rejects(() => runDuplexStream([badBitDepthWav], { inputFormat: 'wav' }), MLXError)

      await assert.rejects(
        () => runDuplexStream([wav16Mono.subarray(0, 20)], { inputFormat: 'wav' }),
        err => err instanceof MLXError && err.message.includes('truncated WAV')
      )
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it('executes runVoiceCli across file, stdin pipe, --output-dir, --echo/--no-echo, barge-in logging & error paths', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-voice-cli-'))
    try {
      const helpCap = createCaptureIo()
      assert.equal(await runVoiceCli(['--help'], helpCap.io), 0)
      assert.ok(helpCap.getOut().includes('Usage: mlx-voice'))

      const verCap = createCaptureIo()
      assert.equal(await runVoiceCli(['--version'], verCap.io, { version: '0.3.9' }), 0)
      assert.equal(verCap.getOut(), 'mlx-voice v0.3.9\n')

      // CLI argument validation errors
      assert.equal(await runVoiceCli(['--bad-flag'], createCaptureIo().io), 1)
      assert.equal(await runVoiceCli(['a.wav', 'b.wav'], createCaptureIo().io), 1)
      assert.equal(await runVoiceCli(['a.wav', '--speed', '0'], createCaptureIo().io), 1)
      assert.equal(await runVoiceCli(['a.wav', '--input-format', 'ogg'], createCaptureIo().io), 1)
      assert.equal(await runVoiceCli(['--input', ''], createCaptureIo().io), 1)
      assert.equal(await runVoiceCli(['a.wav', '--output-dir', 'bad\0dir'], createCaptureIo().io), 1)
      assert.equal(await runVoiceCli([], createCaptureIo({ isTTY: true }).io), 1)

      // Build input WAV with speech + silence
      const burst = makeSpeechBurst(0.26)
      const silence = new Float32Array(4000)
      const fullWave = new Float32Array(burst.length + silence.length)
      fullWave.set(burst, 0)
      fullWave.set(silence, burst.length)
      const inWav = path.join(tmpDir, 'input.wav')
      const outDir = path.join(tmpDir, 'out-turns')
      fs.writeFileSync(inWav, encodeWav(fullWave, { sampleRate: 16000 }))

      const mockSessionOpts = {
        stt: () => 'hello cli duplex',
        tts: async function * (t) {
          yield { text: t, audio: new Float32Array(240).fill(0.1), sampleRate: 24000 }
        }
      }

      // Verify await using / closeAsync() drains active turn cleanly + 1-clause GPU synthesis prefetch overlaps speaker playback
      const timeline = []
      let releaseFirstSpeaker
      const firstSpeakerGate = new Promise(resolve => { releaseFirstSpeaker = resolve })
      let firstSpeakerEnteredResolve
      const firstSpeakerEntered = new Promise(resolve => { firstSpeakerEnteredResolve = resolve })

      {
        await using prefetchSession = createVoiceSession({
          stt: async () => 'test prefetch',
          tts: async function * (clause) {
            timeline.push(`synth:${clause}`)
            yield { text: clause, audio: new Float32Array(240).fill(0.1), sampleRate: 24000 }
          },
          speaker: async (_audio, { text, signal }) => {
            timeline.push(`play-start:${text}`)
            if (text.startsWith('First')) {
              signal.addEventListener('abort', releaseFirstSpeaker, { once: true })
              firstSpeakerEnteredResolve()
              await firstSpeakerGate
            }
            timeline.push(`play-end:${text}`)
          }
        })

        const sayPromise = prefetchSession.say('First sentence. Second sentence.')
        await firstSpeakerEntered
        // Allow microtask queue to run prefetched clause 2 synthesis BEFORE first clause finishes playing!
        await new Promise(resolve => setImmediate(resolve))
        assert.deepEqual(timeline.slice(0, 3), [
          'synth:First sentence.',
          'play-start:First sentence.',
          'synth:Second sentence.'
        ])
        releaseFirstSpeaker()
        const sayRes = await sayPromise
        assert.equal(sayRes.interrupted, false)
        assert.equal(await prefetchSession.closeAsync(), true)
        assert.equal(await prefetchSession.closeAsync(), false)
      }

      // 1. File input + --output-dir WAV writing + echo responder
      const fileCap = createCaptureIo()
      const fileCode = await runVoiceCli(
        ['--input', inWav, '--output-dir', outDir, '--voice', 'af_heart', '--speed', '1.1'],
        fileCap.io,
        { sessionOptions: mockSessionOpts }
      )
      assert.equal(fileCode, 0)
      assert.ok(fileCap.getOut().includes('[user #1] hello cli duplex'))
      assert.ok(fileCap.getOut().includes('[assistant #1] hello cli duplex'))
      const writtenWav = await loadWav(path.join(outDir, 'turn-001.wav'))
      assert.equal(writtenWav.sampleRate, 24000)
      assert.equal(writtenWav.samples.length, 240)

      // 2. Non-TTY stdin raw float32le pipe + --no-echo + --no-play + barge-in event print
      const rawBytes = new Uint8Array(fullWave.buffer, fullWave.byteOffset, fullWave.byteLength)
      const fakeStdin = {
        isTTY: false,
        async * [Symbol.asyncIterator] () {
          await new Promise(resolve => setImmediate(resolve))
          yield rawBytes
        }
      }
      const pipeCap = createCaptureIo(fakeStdin)
      const pipeCode = await runVoiceCli(
        ['--no-echo', '--no-play'],
        pipeCap.io,
        {
          createSessionImpl: opts => {
            const s = createVoiceSession({ ...opts, ...mockSessionOpts })
            setImmediate(() => s.emit('bargein', { turnId: 1, reason: 'speech_onset', previousState: 'speaking' }))
            return s
          }
        }
      )
      assert.equal(pipeCode, 0)
      assert.ok(pipeCap.getOut().includes('[barge-in #1] (speech_onset)'))

      // 2b. Stdin WAV pipe via `-i - --input-format wav`
      const wavPipeBytes = encodeWav(fullWave, { sampleRate: 16000 })
      const wavStdin = {
        isTTY: true,
        async * [Symbol.asyncIterator] () {
          yield wavPipeBytes
        }
      }
      const wavPipeCap = createCaptureIo(wavStdin)
      const wavPipeCode = await runVoiceCli(
        ['-i', '-', '-f', 'wav', '--no-play'],
        wavPipeCap.io,
        { sessionOptions: mockSessionOpts }
      )
      assert.equal(wavPipeCode, 0)
      assert.ok(wavPipeCap.getOut().includes('[user #1] hello cli duplex'))

      // 3. Error reporting (MLXError with [code] and generic Error) + default process.stdout/stderr
      const errCap1 = createCaptureIo()
      assert.equal(await runVoiceCli(['missing.wav'], errCap1.io), 1)
      assert.ok(errCap1.getErr().includes('mlx-voice error ['))

      const errCap2 = createCaptureIo()
      assert.equal(
        await runVoiceCli(['missing.wav'], errCap2.io, {
          loadAudioImpl: async () => { throw new Error('boom') }
        }),
        1
      )
      assert.ok(errCap2.getErr().includes('mlx-voice error: boom'))

      const origStdout = process.stdout.write
      const origStderr = process.stderr.write
      let stdBuf = ''
      let errBuf = ''
      process.stdout.write = c => { stdBuf += String(c); return true }
      process.stderr.write = c => { errBuf += String(c); return true }
      try {
        assert.equal(await runVoiceCli(['-v']), 0)
        assert.ok(stdBuf.includes(`v${EXPECTED_VOICE_VERSION}`))
        assert.equal(await runVoiceCli(['--bad']), 1)
        assert.ok(errBuf.length > 0)
      } finally {
        process.stdout.write = origStdout
        process.stderr.write = origStderr
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})
