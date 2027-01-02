import assert from 'node:assert/strict'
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
import { randomNormal, randomSeed } from 'mlx-core/random'
import { saveWeights } from 'mlx-nn'
import { saveWav } from 'mlx-audio'
import {
  Whisper,
  WhisperTokenizer,
  compressionRatio,
  detectLanguage,
  formatJson,
  formatSrt,
  formatTimestamp,
  formatTranscription,
  formatTxt,
  formatVtt,
  loadModel,
  loadWhisper,
  runCli,
  transcribe
} from 'mlx-stt'
import * as formatSubpath from 'mlx-stt/format'

const TINY_CFG = Object.freeze({
  n_mels: 16,
  n_audio_ctx: 10,
  n_audio_state: 32,
  n_audio_head: 4,
  n_audio_layer: 1,
  n_vocab: 300,
  n_text_ctx: 20,
  n_text_state: 32,
  n_text_head: 4,
  n_text_layer: 1
})

function makeSpeechTone (length = 3200, sampleRate = 16000) {
  const buf = new Float32Array(length)
  for (let i = 0; i < length; i++) {
    const t = i / sampleRate
    buf[i] = 0.4 * (Math.sin(2 * Math.PI * 300 * t) + 0.5 * Math.sin(2 * Math.PI * 900 * t))
  }
  return buf
}

/**
 * Sets deterministic token-embedding rows on a miniature Whisper model so greedy decoding emits
 * a controlled sequence of tokens (`<|0.00|> -> 'hi' -> <|0.40|> -> <|endoftext|>`) without random weights.
 */
function sculptDeterministicDecoder (model, sequenceTokens, options = {}) {
  const nVocab = model.config.n_vocab
  const nState = model.config.n_text_state
  const nCtx = model.config.n_text_ctx

  // Zero out all decoder block residual outputs (out & mlp2) and ln bias so h = LayerNorm(posEmb[step])!
  for (const block of model.decoder.blocks) {
    block.attn.out.update({
      weight: zeros([nState, nState]),
      bias: zeros([nState])
    }, { disposeOld: true })
    block.cross_attn.out.update({
      weight: zeros([nState, nState]),
      bias: zeros([nState])
    }, { disposeOld: true })
    block.mlp2.update({
      weight: zeros([nState, nState * 4]),
      bias: zeros([nState])
    }, { disposeOld: true })
  }

  // Construct orthogonal one-hot-like zero-mean positional embeddings at each context position
  // and match token_embedding rows so position `pos` strongly activates `sequenceTokens`!
  const posData = new Float32Array(nCtx * nState)
  const embData = new Float32Array(nVocab * nState)

  for (let pos = 0; pos < Math.min(nCtx, nState / 2); pos++) {
    // Dominant zero-mean dipole along dims (2*pos, 2*pos+1): [+50, -50]
    posData[pos * nState + (2 * pos)] = 50.0
    posData[pos * nState + (2 * pos + 1)] = -50.0
  }

  for (const [posStr, tokId] of Object.entries(sequenceTokens)) {
    const pos = Number(posStr)
    const boost = options.boost ?? 2.0
    embData[tokId * nState + (2 * pos)] += boost
    embData[tokId * nState + (2 * pos + 1)] -= boost
  }

  if (options.noSpeechBoost !== undefined) {
    const nsId = model.tokenizer.noSpeech
    embData[nsId * nState + 0] += options.noSpeechBoost
    embData[nsId * nState + 1] -= options.noSpeechBoost
  }

  if (options.langBoostId !== undefined) {
    embData[options.langBoostId * nState + 0] += 5.0
    embData[options.langBoostId * nState + 1] -= 5.0
  }

  model.decoder.update({
    positional_embedding: array(posData, [nCtx, nState]),
    'token_embedding.weight': array(embData, [nVocab, nState])
  }, { disposeOld: true })
}

describe('mlx-stt subtitle formatters, language detector, transcribe() & CLI', () => {
  let baselineMemory = 0

  before(() => {
    randomSeed(7)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    baselineMemory = memorySnapshot().active
  })

  after(() => {
    clearCache()
    assert.equal(
      memorySnapshot().active - baselineMemory,
      0,
      'Expected 0 B active Unified Memory leak in stt-transcribe-cli suite'
    )
  })

  it('formats timestamps and TXT / SRT / VTT / JSON outputs with full validation', () => {
    assert.equal(typeof loadModel, 'function')
    assert.equal(typeof loadWhisper, 'function')
    assert.equal(formatSubpath.formatTimestamp, formatTimestamp)
    assert.equal(formatSubpath.formatTxt, formatTxt)
    assert.equal(formatSubpath.formatSrt, formatSrt)
    assert.equal(formatSubpath.formatVtt, formatVtt)
    assert.equal(formatSubpath.formatJson, formatJson)
    assert.equal(formatSubpath.formatTranscription, formatTranscription)

    assert.equal(formatTimestamp(3661.234), '01:01:01,234')
    assert.equal(formatTimestamp(-2.5, { separator: '.' }), '00:00:00.000')
    assert.throws(() => formatTimestamp(NaN), MLXError)
    assert.throws(() => formatTimestamp(1, 'bad'), MLXError)

    const sampleRes = {
      text: 'Hello world. Second line.',
      language: 'en',
      duration: 4.5,
      segments: [
        { id: 0, start: 0, end: 1.5, text: ' Hello world. ', tokens: [1], avgLogprob: -0.1, noSpeechProb: 0.01 },
        { id: 1, start: 2.0, end: 1.8, tokens: [], avgLogprob: -0.1, noSpeechProb: 0.01 },
        { id: 2, start: 2.0, end: 4.5, text: 'Second line.', tokens: [2], avgLogprob: -0.2, noSpeechProb: 0.02 }
      ]
    }

    assert.equal(formatTranscription(sampleRes, 'txt'), 'Hello world.\nSecond line.\n')
    assert.equal(
      formatTranscription(sampleRes, 'srt'),
      '1\n00:00:00,000 --> 00:00:01,500\nHello world.\n\n2\n00:00:02,000 --> 00:00:04,500\nSecond line.\n'
    )
    assert.equal(
      formatTranscription(sampleRes, 'vtt'),
      'WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello world.\n\n00:00:02.000 --> 00:00:04.500\nSecond line.\n'
    )
    const parsedJson = JSON.parse(formatTranscription(sampleRes, 'json'))
    assert.equal(parsedJson.language, 'en')
    assert.equal(parsedJson.segments.length, 3)

    // Empty / text-fallback formatting branches
    assert.equal(formatTxt({ text: 'Fallback only', segments: [] }), 'Fallback only\n')
    assert.equal(formatTxt({ text: '   ', segments: [{ text: '  ' }] }), '')
    assert.equal(formatTxt({}), '')
    assert.equal(formatSrt({}), '')
    assert.equal(formatVtt({}), 'WEBVTT\n')
    assert.equal(JSON.parse(formatJson({}, { indent: 0 })).language, 'en')

    assert.throws(() => formatTxt(null), MLXError)
    assert.throws(() => formatTxt([]), MLXError)
    assert.throws(() => formatTxt(new Date()), MLXError)
    assert.throws(() => formatJson({}, 'bad'), MLXError)
    assert.throws(() => formatTranscription(sampleRes, 'xml'), MLXError)

    assert.equal(compressionRatio(''), 0)
    assert.ok(compressionRatio('hello '.repeat(50)) > 2.4)
  })

  it('detects language across Float32Array, 2D/3D Mel tensors, pre-encoded xa, and English-only models', () => {
    using model = new Whisper(TINY_CFG)
    const deId = model.tokenizer.getLanguageToken('de')
    sculptDeterministicDecoder(model, {}, { langBoostId: deId })

    // 1. Float32Array audio input
    const langFromAudio = detectLanguage(model, makeSpeechTone(1600))
    assert.equal(langFromAudio.language, 'de')
    assert.ok(langFromAudio.probability > 0.8)

    // 2. 2D Mel tensor (both < targetMelFrames pad branch and > targetMelFrames slice branch)
    using shortMel2d = randomNormal([8, 16])
    using longMel3d = randomNormal([1, 30, 16])
    assert.equal(detectLanguage(model, shortMel2d).language, 'de')
    assert.equal(detectLanguage(model, longMel3d).language, 'de')

    // 3. Already-encoded 3D audio features xa [1, 10, 32]
    using melForXa = randomNormal([20, 16])
    using xa = model.encode(melForXa)
    assert.equal(detectLanguage(model, xa).language, 'de')

    // 4. English-only (.en) single-language fast path
    const enTok = new WhisperTokenizer({ config: { n_vocab: 270, isMultilingual: false } })
    using enModel = new Whisper({ ...TINY_CFG, n_vocab: 270 }, { tokenizer: enTok })
    const enRes = detectLanguage(enModel, makeSpeechTone(800), enTok)
    assert.equal(enRes.language, 'en')
    assert.equal(enRes.probability, 1.0)

    // Validation errors
    assert.throws(() => detectLanguage({}, shortMel2d), MLXError)
    assert.throws(() => detectLanguage(model, shortMel2d, {}), MLXError)
    assert.throws(() => detectLanguage(model, 'bad'), MLXError)
    using scalarMel = array(1.0)
    assert.throws(() => detectLanguage(model, scalarMel), MLXError)
    using wrongMels = randomNormal([10, 12])
    assert.throws(() => detectLanguage(model, wrongMels), MLXError)
  })

  it('runs end-to-end transcribe() with timestamps, no-timestamps, VAD, temperature fallback, no-speech guard & auto-disposal', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-stt-transcribe-'))
    try {
      // Prompt prefix for multilingual timestamps=true has length 3 ([sot, <|en|>, <|transcribe|>]),
      // so step 0 reads position 2 -> emits <|0.00|>,
      // step 1 reads position 3 -> emits 'A' (byte 65),
      // step 2 reads position 4 -> emits 'B' (byte 66),
      // step 3 reads position 5 -> emits <|0.10|>,
      // step 4 reads position 6 -> emits <|0.10|> (second consecutive timestamp -> forces text next!),
      // step 5 reads position 7 -> emits 'C' (byte 67),
      // step 6 reads position 8 -> emits <|0.20|>,
      // step 7 reads position 9 -> emits <|endoftext|>!
      using model = new Whisper(TINY_CFG)
      const tok = model.tokenizer
      const [idA] = tok.encode('A')
      const [idB] = tok.encode('B')
      const [idC] = tok.encode('C')
      const t0 = tok.timestampToToken(0.0)
      const t1 = tok.timestampToToken(0.10)
      const t2 = tok.timestampToToken(0.20)

      sculptDeterministicDecoder(model, {
        2: t0,
        3: idA,
        4: idB,
        5: t1,
        6: t1,
        7: idC,
        8: t2,
        9: tok.eot
      }, { langBoostId: tok.getLanguageToken('en') })

      const speech = makeSpeechTone(6400) // 0.4s -> two 0.2s windows when vad: false (windowMaxSamples = 10*2*160 = 3200)

      // 1. Structured timestamped transcription with VAD + vadOptions + auto language detection + null-proto options
      const nullProtoOpts = Object.assign(Object.create(null), {
        modelInstance: model,
        vad: true,
        vadOptions: { speechPadMs: 80 },
        timestamps: true,
        compressionRatioThreshold: 10.0,
        noSpeechThreshold: null,
        logprobThreshold: null
      })
      const resTs = await transcribe(speech, nullProtoOpts)
      assert.equal(resTs.language, 'en')
      assert.ok(resTs.segments.length >= 2)
      assert.equal(resTs.text.includes('AB'), true)
      assert.equal(resTs.text.includes('C'), true)

      // Pure silence with default vad: true (omitted vadOptions) skips encoder/decoder windows cleanly
      const vadSilence = await transcribe(new Float32Array(1600), { modelInstance: model, language: 'en' })
      assert.equal(vadSilence.segments.length, 0)

      // Short (< windowMaxSamples) non-silent clip (< minSpeechMs so VAD returns []) falls back to full clip window
      const shortNonSilent = makeSpeechTone(800) // 50ms < 200ms minSpeechMs, rmsDb > -55, <= 3200 windowMaxSamples
      const vadShortFallback = await transcribe(shortNonSilent, {
        modelInstance: model,
        language: 'en',
        noSpeechThreshold: null,
        logprobThreshold: null
      })
      assert.ok(vadShortFallback.segments.length >= 1)

      // Exercise extra vocab slots > timestampEnd (n_vocab = 1900 > timestampEnd ~ 1767) & timestamp dominance + consecutive pair
      using wideVocabModel = new Whisper({ ...TINY_CFG, n_vocab: 1900 })
      const wideTok = wideVocabModel.tokenizer
      const wt0 = wideTok.timestampToToken(0.0)
      const wt1 = wideTok.timestampToToken(0.08)
      const wt2 = wideTok.timestampToToken(0.16)
      sculptDeterministicDecoder(wideVocabModel, {
        2: wt0,
        3: idA,
        4: wt1,
        5: wt1,
        6: idB,
        7: wt2,
        8: wideTok.eot
      }, { langBoostId: wideTok.getLanguageToken('en') })
      const wideRes = await transcribe(makeSpeechTone(3200), {
        modelInstance: wideVocabModel,
        language: 'en',
        vad: false,
        timestamps: true,
        noSpeechThreshold: null,
        logprobThreshold: null
      })
      assert.equal(wideRes.text, 'A B')

      // Exercise immediate EOT on step 0 when timestamps: false (generated.length === 0) & >224 rollingPromptTokens trim
      // n_text_ctx=20 -> maxPromptExtra = 10 - 4 - 1 = 5 -> promptPrefix=6 + sotSeq=4 = 10 -> last prompt pos is 9!
      sculptDeterministicDecoder(model, {
        9: tok.eot
      })
      const longPrompt = 'a'.repeat(230)
      const immediateEot = await transcribe(makeSpeechTone(3200), {
        modelInstance: model,
        language: 'en',
        vad: false,
        timestamps: false,
        initialPrompt: longPrompt,
        noSpeechThreshold: null,
        logprobThreshold: null
      })
      assert.equal(immediateEot.segments.length, 0)

      // Exercise >224 rollingPromptTokens slice after emitting segment tokens
      sculptDeterministicDecoder(model, {
        9: idA,
        10: tok.eot
      })
      const trimRolling = await transcribe(makeSpeechTone(3200), {
        modelInstance: model,
        language: 'en',
        vad: false,
        timestamps: false,
        initialPrompt: longPrompt,
        noSpeechThreshold: null,
        logprobThreshold: null
      })
      assert.equal(trimRolling.text, 'A')

      // 2. Non-timestamped mode (`timestamps: false`, `vad: false`, `initialPrompt`, single numeric temperature, `format: 'srt'`)
      // With `initialPrompt: 'P'` (1 token) -> prompt = [sotPrev, P, sot, <|en|>, <|transcribe|>, <|notimestamps|>] (length 6 -> pos 5..7)
      sculptDeterministicDecoder(model, {
        5: idA,
        6: idB,
        7: tok.eot
      })
      const srtOut = await transcribe(speech, {
        modelInstance: model,
        language: 'en',
        task: 'transcribe',
        vad: false,
        timestamps: false,
        initialPrompt: 'P',
        temperatures: 0.0,
        noSpeechThreshold: null,
        logprobThreshold: null,
        format: 'srt'
      })
      assert.equal(typeof srtOut, 'string')
      assert.ok(srtOut.includes('-->'))
      assert.ok(srtOut.includes('AB'))

      // 3. Temperature fallback (>0 categorical sampling) triggered by high logprobThreshold
      const resTempFallback = await transcribe(makeSpeechTone(3200), {
        modelInstance: model,
        language: 'en',
        vad: false,
        timestamps: false,
        temperatures: [0.0, 0.4],
        logprobThreshold: 10.0, // impossible logprob forces fallback from 0.0 -> 0.4!
        noSpeechThreshold: null,
        maxTokens: 3
      })
      assert.equal(resTempFallback.language, 'en')

      // 4. Silence / no_speech_prob early-exit guard
      sculptDeterministicDecoder(model, {}, { noSpeechBoost: 30.0 })
      const silentDecode = await transcribe(makeSpeechTone(3200), {
        modelInstance: model,
        language: 'en',
        vad: false,
        noSpeechThreshold: 0.5,
        logprobThreshold: -0.01
      })
      assert.equal(silentDecode.segments.length, 0)
      assert.equal(silentDecode.text, '')

      // 5. Empty 0-sample audio (both object and formatted string) & whitespace-only non-timestamped decode
      assert.equal((await transcribe(new Float32Array(0), { modelInstance: model })).duration, 0)
      assert.equal(await transcribe(new Float32Array(0), { modelInstance: model, format: 'vtt' }), 'WEBVTT\n')

      const [idSpace] = tok.encode(' ')
      sculptDeterministicDecoder(model, {
        3: idSpace,
        4: tok.eot
      })
      const blankNoTs = await transcribe(makeSpeechTone(3200), {
        modelInstance: model,
        language: 'en',
        vad: false,
        timestamps: false,
        noSpeechThreshold: null,
        logprobThreshold: null
      })
      assert.equal(blankNoTs.segments.length, 0)

      // 6. Auto-loading & auto-disposing owned model from disk + English-only model + execFileImpl passthrough
      const ckptDir = path.join(tmpDir, 'tiny-ckpt')
      fs.mkdirSync(ckptDir)
      fs.writeFileSync(path.join(ckptDir, 'config.json'), JSON.stringify(TINY_CFG))
      sculptDeterministicDecoder(model, { 2: t0, 3: idA, 4: t1, 5: tok.eot })
      await saveWeights(model, path.join(ckptDir, 'model.safetensors'))

      const wavFile = path.join(tmpDir, 'clip.wav')
      await saveWav(wavFile, makeSpeechTone(3200), { sampleRate: 16000 })

      const ownedRes = await transcribe(wavFile, {
        model: ckptDir,
        language: 'en',
        vad: false,
        vadOptions: {},
        noSpeechThreshold: null,
        logprobThreshold: null,
        execFileImpl: () => {}
      })
      assert.equal(ownedRes.text, 'A')

      const enTok = new WhisperTokenizer({ config: { n_vocab: 270, isMultilingual: false } })
      using enModel = new Whisper({ ...TINY_CFG, n_vocab: 270 }, { tokenizer: enTok })
      const enRes = await transcribe(new Float32Array(0), { modelInstance: enModel })
      assert.equal(enRes.language, 'en')

      // 7. SttPipeline, loadSttModel(), transcribeStream() over live AsyncIterable + AbortSignal cancellation
      const { SttPipeline, loadSttModel, transcribeStream, Moonshine } = await import('mlx-stt')
      assert.throws(() => new SttPipeline({}), MLXError)
      {
        const rawPipeModel = await loadSttModel(ckptDir)
        assert.equal(rawPipeModel.modelType, 'whisper')
        assert.equal(rawPipeModel.disposed, false)
        const pipeRes = await rawPipeModel.transcribe(makeSpeechTone(3200), {
          language: 'en',
          vad: false,
          noSpeechThreshold: null,
          logprobThreshold: null
        })
        assert.equal(pipeRes.text, 'A')

        // Stream via pipeline & via transcribe({ modelInstance: SttPipeline })
        const viaPipeModelInst = await transcribe(makeSpeechTone(3200), {
          modelInstance: rawPipeModel,
          language: 'en',
          vad: false,
          noSpeechThreshold: null,
          logprobThreshold: null
        })
        assert.equal(viaPipeModelInst.text, 'A')

        const pipeStreamSegs = []
        for await (const seg of rawPipeModel.transcribeStream(makeSpeechTone(3200), {
          language: 'en',
          vad: false,
          noSpeechThreshold: null,
          logprobThreshold: null
        })) {
          pipeStreamSegs.push(seg)
        }
        assert.equal(pipeStreamSegs.length, 1)

        await assert.rejects(() => rawPipeModel.transcribe(makeSpeechTone(3200), 'bad'), MLXError)
        assert.throws(() => rawPipeModel.transcribeStream(makeSpeechTone(3200), 'bad'), MLXError)

        assert.equal(rawPipeModel.dispose(), true)
        assert.equal(rawPipeModel.dispose(), false)
        assert.equal(rawPipeModel.disposed, true)
        await assert.rejects(() => rawPipeModel.transcribe(makeSpeechTone(3200)), MLXError)
        assert.throws(() => rawPipeModel.transcribeStream(makeSpeechTone(3200)), MLXError)
        await assert.rejects(() => transcribe(makeSpeechTone(3200), { modelInstance: rawPipeModel }), MLXError)
      }
      {
        using syncScopedPipe = new SttPipeline(new Whisper(TINY_CFG, { tokenizer: tok }))
        assert.equal(syncScopedPipe.modelType, 'whisper')
      }
      {
        await using asyncMoonPipe = new SttPipeline(new Moonshine({
          vocab_size: 8,
          hidden_size: 32,
          intermediate_size: 64,
          encoder_num_hidden_layers: 1,
          decoder_num_hidden_layers: 1,
          encoder_num_attention_heads: 4,
          decoder_num_attention_heads: 4
        }))
        assert.equal(asyncMoonPipe.modelType, 'moonshine')
        const moonViaWhisperStream = []
        for await (const seg of transcribeStream(new Float32Array(0), { modelInstance: asyncMoonPipe })) {
          moonViaWhisperStream.push(seg)
        }
        assert.equal(moonViaWhisperStream.length, 0)
      }

      // Live AsyncIterable PCM chunk stream on multilingual Whisper (auto-detecting language on first speech window!)
      // Window 1 prompt: [sot, <|en|>, <|transcribe|>, <|notimestamps|>] (len 4 -> pos 3=idA, pos 4=eot)
      // Window 2 prompt adds `<|startofprev|>, idA` prefix (len 6 -> pos 5=idB, pos 6=eot)
      sculptDeterministicDecoder(model, { 3: idA, 4: tok.eot, 5: idB, 6: tok.eot })
      async function * liveWhisperChunks () {
        yield new Float32Array(2400)
        yield makeSpeechTone(4800)
        yield new Float32Array(4800)
        yield makeSpeechTone(4800)
        yield new Float32Array(4800)
      }
      const liveSegs = []
      for await (const seg of transcribeStream(liveWhisperChunks(), {
        modelInstance: model,
        timestamps: false,
        vadOptions: { minSpeechMs: 100, minSilenceMs: 150 },
        noSpeechThreshold: null,
        logprobThreshold: null
      })) {
        liveSegs.push(seg)
      }
      assert.equal(liveSegs.length, 2)
      assert.equal(liveSegs[0].text, 'A')
      assert.equal(liveSegs[1].text, 'B')

      // Early break from auto-owned transcribeStream disposes Whisper cleanly + execFileImpl forwarding
      sculptDeterministicDecoder(model, { 2: t0, 3: idA, 4: t1, 5: tok.eot })
      await saveWeights(model, path.join(ckptDir, 'model.safetensors'))
      let whisperBreakCount = 0
      for await (const seg of transcribeStream(wavFile, {
        model: ckptDir,
        language: 'en',
        vad: false,
        noSpeechThreshold: null,
        logprobThreshold: null,
        execFileImpl: () => {}
      })) {
        assert.equal(seg.text, 'A')
        if (++whisperBreakCount === 1) break
      }

      // Direct non-stream transcribeStream() on multilingual Whisper without explicit language auto-detects language
      const autoLangDirectSegs = []
      for await (const seg of transcribeStream(makeSpeechTone(3200), {
        modelInstance: model,
        vad: false,
        noSpeechThreshold: null,
        logprobThreshold: null
      })) {
        autoLangDirectSegs.push(seg)
      }
      assert.equal(autoLangDirectSegs.length, 1)

      // transcribeStream validation & AbortSignal errors
      await assert.rejects(
        async () => {
          for await (const _s of transcribeStream(speech, 'bad')) assert.fail(String(_s))
        },
        MLXError
      )
      await assert.rejects(
        async () => {
          for await (const _s of transcribeStream(speech, { signal: 123 })) assert.fail(String(_s))
        },
        MLXError
      )
      const preAborted = new AbortController()
      preAborted.abort()
      await assert.rejects(
        async () => {
          for await (const _s of transcribeStream(speech, { signal: preAborted.signal })) assert.fail(String(_s))
        },
        MLXError
      )
      // Mid-decode abort via evalAsync({ signal })
      const midWhisperCtrl = new AbortController()
      const abortingWhisperPromise = transcribe(makeSpeechTone(3200), {
        modelInstance: model,
        language: 'en',
        vad: false,
        timestamps: false,
        maxTokens: 6,
        noSpeechThreshold: null,
        logprobThreshold: null,
        signal: midWhisperCtrl.signal
      })
      setImmediate(() => midWhisperCtrl.abort())
      await assert.rejects(() => abortingWhisperPromise, MLXError)

      // Validation errors
      await assert.rejects(() => transcribe(speech, 'bad'), MLXError)
      await assert.rejects(() => transcribe(speech, { task: 'invalid' }), MLXError)
      await assert.rejects(() => transcribe(speech, { temperatures: -1 }), MLXError)
      await assert.rejects(() => transcribe(speech, { temperatures: [] }), MLXError)
      await assert.rejects(() => transcribe(speech, { temperatures: [0, -0.2] }), MLXError)
      await assert.rejects(() => transcribe(speech, { format: 'avi' }), MLXError)
      await assert.rejects(() => transcribe(speech, { maxTokens: 0 }), MLXError)
      await assert.rejects(() => transcribe(speech, { modelInstance: {} }), MLXError)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  it('parses all CLI flags, formats stdout / --output files, and reports CLI errors cleanly', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-stt-cli-'))
    try {
      const captureIo = () => {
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

      // --help & --version
      const helpCap = captureIo()
      assert.equal(await runCli(['--help'], helpCap.io, { binName: 'mlx-stt' }), 0)
      assert.ok(helpCap.getOut().includes('Usage: mlx-stt'))

      const expectedVersion = createRequire(import.meta.url)('../../packages/stt/package.json').version
      const verCap = captureIo()
      assert.equal(await runCli(['-v'], verCap.io), 0)
      assert.equal(verCap.getOut(), `mlx-stt v${expectedVersion}\n`)

      // Invalid CLI flag, missing positional, NUL path, NUL --output, bad --format
      const badFlag = captureIo()
      assert.equal(await runCli(['--unknown-flag'], badFlag.io), 1)
      assert.ok(badFlag.getErr().includes('Unknown option'))

      const noPos = captureIo()
      const prevTty = process.stdin.isTTY
      Object.defineProperty(process.stdin, 'isTTY', { value: true, configurable: true })
      try {
        assert.equal(await runCli([], noPos.io), 1)
        assert.ok(noPos.getErr().includes('expected'))

        const dashNoPipe = captureIo()
        assert.equal(await runCli(['-'], dashNoPipe.io), 1)
        assert.ok(dashNoPipe.getErr().includes('requires piped audio'))
      } finally {
        Object.defineProperty(process.stdin, 'isTTY', { value: prevTty, configurable: true })
      }

      const tooManyPos = captureIo()
      assert.equal(await runCli(['a.wav', 'b.wav'], tooManyPos.io), 1)
      assert.ok(tooManyPos.getErr().includes('at most 1'))

      // Piped stdin via "-" and implicit non-TTY stdin (Uint8Array & string chunks) + custom config.version
      let pipedBuf = null
      const pipeCap = captureIo()
      pipeCap.io.stdin = (async function * () {
        yield new Uint8Array([82, 73, 70, 70])
        yield 'WAVE'
      })()
      assert.equal(
        await runCli(['-'], pipeCap.io, {
          version: '9.9.9',
          transcribeImpl: async input => {
            pipedBuf = input
            return 'from stdin\n'
          }
        }),
        0
      )
      assert.ok(pipedBuf instanceof Uint8Array && pipedBuf.byteLength === 8)
      assert.equal(pipeCap.getOut(), 'from stdin\n')

      const customVerCap = captureIo()
      assert.equal(await runCli(['-v'], customVerCap.io, { binName: 'mlx-whisper', version: '0.3.9' }), 0)
      assert.equal(customVerCap.getOut(), 'mlx-whisper v0.3.9\n')

      // Implicit process.stdin when non-TTY and io.stdin is omitted
      const origStdinDesc = Object.getOwnPropertyDescriptor(process, 'stdin')
      const fakeProcStdin = {
        isTTY: false,
        async * [Symbol.asyncIterator] () {
          yield new Uint8Array([1, 2, 3, 4])
        }
      }
      Object.defineProperty(process, 'stdin', { value: fakeProcStdin, configurable: true })
      try {
        const implicitCap = captureIo()
        assert.equal(
          await runCli([], implicitCap.io, {
            transcribeImpl: async input => {
              assert.equal(input.byteLength, 4)
              return 'implicit ok\n'
            }
          }),
          0
        )
        assert.equal(implicitCap.getOut(), 'implicit ok\n')
      } finally {
        if (origStdinDesc) Object.defineProperty(process, 'stdin', origStdinDesc)
      }

      const nulIn = captureIo()
      assert.equal(await runCli(['bad\0.wav'], nulIn.io), 1)

      const nulOut = captureIo()
      assert.equal(await runCli(['clip.wav', '-o', 'bad\0.srt'], nulOut.io), 1)

      const badFmt = captureIo()
      assert.equal(await runCli(['clip.wav', '-f', 'doc'], badFmt.io), 1)

      // Successful stdout & --output file runs + string return passthrough
      const mockResult = {
        text: 'Hello Apple Silicon',
        language: 'en',
        duration: 1.2,
        segments: [
          { id: 0, start: 0, end: 1.2, text: 'Hello Apple Silicon', tokens: [1, 2], avgLogprob: -0.1, noSpeechProb: 0.01 }
        ]
      }

      let receivedOpts = null
      const okCap = captureIo()
      const codeStdout = await runCli(
        ['audio.wav', '-m', 'local/model', '-l', 'en', '--task', 'translate', '-f', 'srt', '--no-vad', '--no-timestamps'],
        okCap.io,
        {
          binName: 'metal-stt',
          transcribeImpl: async (_path, opts) => {
            receivedOpts = opts
            return mockResult
          }
        }
      )
      assert.equal(codeStdout, 0)
      assert.equal(receivedOpts.vad, false)
      assert.equal(receivedOpts.timestamps, false)
      assert.equal(receivedOpts.task, 'translate')
      assert.ok(okCap.getOut().includes('00:00:00,000 --> 00:00:01,200'))

      const outFile = path.join(tmpDir, 'out.vtt')
      const codeFile = await runCli(
        ['audio.wav', '-f', 'vtt', '-o', outFile],
        captureIo().io,
        {
          transcribeImpl: async () => 'WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nDirect\n'
        }
      )
      assert.equal(codeFile, 0)
      assert.ok(fs.readFileSync(outFile, 'utf8').startsWith('WEBVTT'))

      // --stream progressive output across txt, json, srt, vtt (non-empty & empty), and --stream -o <file>
      const mockStreamImpl = async function * () {
        yield { id: 0, start: 0, end: 0.8, text: 'First chunk', tokens: [1], avgLogprob: -0.1, noSpeechProb: 0.01 }
        yield { id: 1, start: 0.8, end: 1.6, text: 'Second chunk', tokens: [2], avgLogprob: -0.1, noSpeechProb: 0.01 }
      }
      for (const [fmt, needle] of [
        ['txt', 'First chunk\nSecond chunk\n'],
        ['json', '"text":"First chunk"'],
        ['srt', '2\n00:00:00,800 --> 00:00:01,600'],
        ['vtt', 'WEBVTT\n\n00:00:00.000 --> 00:00:00.800']
      ]) {
        const sCap = captureIo()
        assert.equal(
          await runCli(['audio.wav', '--stream', '-f', fmt], sCap.io, { transcribeStreamImpl: mockStreamImpl }),
          0
        )
        assert.ok(sCap.getOut().includes(needle), `Expected --stream -f ${fmt} output to include ${needle}`)
      }
      const emptyVttStreamCap = captureIo()
      assert.equal(
        await runCli(['audio.wav', '--stream', '-f', 'vtt'], emptyVttStreamCap.io, {
          transcribeStreamImpl: async function * () {}
        }),
        0
      )
      assert.equal(emptyVttStreamCap.getOut(), 'WEBVTT\n')

      const streamOutFile = path.join(tmpDir, 'streamed.srt')
      assert.equal(
        await runCli(['audio.wav', '--stream', '-f', 'srt', '-o', streamOutFile], captureIo().io, {
          transcribeStreamImpl: mockStreamImpl
        }),
        0
      )
      assert.ok(fs.readFileSync(streamOutFile, 'utf8').includes('Second chunk'))

      const emptyStreamOutFile = path.join(tmpDir, 'streamed-empty.txt')
      assert.equal(
        await runCli(['audio.wav', '--stream', '-l', 'de', '-o', emptyStreamOutFile], captureIo().io, {
          transcribeStreamImpl: async function * () {}
        }),
        0
      )
      assert.equal(fs.readFileSync(emptyStreamOutFile, 'utf8'), '')

      // Default process.stdout / process.stderr fallback coverage + error handling (MLXError & generic Error)
      const origStdout = process.stdout.write
      const origStderr = process.stderr.write
      let stdCaptured = ''
      let errCaptured = ''
      process.stdout.write = chunk => { stdCaptured += String(chunk); return true }
      process.stderr.write = chunk => { errCaptured += String(chunk); return true }
      try {
        assert.equal(await runCli(['--version']), 0)
        assert.ok(stdCaptured.includes(`v${expectedVersion}`))

        assert.equal(
          await runCli(['missing.wav'], {}, {
            transcribeImpl: async () => { throw new MLXError('MLX_ERR_IO', 'disk read failed') }
          }),
          1
        )
        assert.ok(errCaptured.includes('[MLX_ERR_IO]'))

        assert.equal(
          await runCli(['missing.wav'], {}, {
            transcribeImpl: async () => { throw new Error('unexpected failure') }
          }),
          1
        )
        assert.ok(errCaptured.includes('unexpected failure'))
      } finally {
        process.stdout.write = origStdout
        process.stderr.write = origStderr
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})
