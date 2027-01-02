import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import {
  ERR_CODES,
  MLXError,
  array,
  evalAsync,
  isMLXArray,
  pad,
  slice,
  tidy
} from 'mlx-core'
import { resolveModelDir } from 'mlx-nn/io'
import { loadAudio, logMelSpectrogram, padOrTrim, rmsDb } from 'mlx-audio'
import { chunkAudioForStt } from 'mlx-vad'
import { SECONDS_PER_WHISPER_FRAME, extractWhisperWordTimestamps } from './align.js'
import { formatTranscription } from './format.js'
import {
  Moonshine,
  isAudioChunkStream,
  loadMoonshine,
  streamSpeechWindowsFromChunks,
  transcribeMoonshine,
  transcribeMoonshineStream
} from './moonshine.js'
import { WhisperTokenizer, resolveLanguageCode } from './tokenizer.js'
import { Whisper, loadWhisper } from './whisper.js'

const UTF8_ENCODER = new TextEncoder()
const DEFAULT_MODEL = 'mlx-community/whisper-large-v3-turbo'
const DEFAULT_TEMPERATURES = Object.freeze([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
const HOP_LENGTH = 160
const SAMPLE_RATE = 16000

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function detectModelTypeFromDir (repoOrPath, options) {
  const resolveOpts = {}
  if (options.revision !== undefined) resolveOpts.revision = options.revision
  if (options.cacheDir !== undefined) resolveOpts.cacheDir = options.cacheDir

  const modelDir = resolveModelDir(repoOrPath, resolveOpts)
  const configPath = path.join(modelDir, 'config.json')
  if (!fs.existsSync(configPath)) {
    throw new MLXError(ERR_CODES.IO, `loadModel() missing config.json in "${modelDir}"`)
  }

  let rawConfig
  try {
    rawConfig = JSON.parse(fs.readFileSync(configPath, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadModel() failed to parse "${configPath}": ${err.message}`,
      { cause: err }
    )
  }

  const modelType = typeof rawConfig?.model_type === 'string'
    ? rawConfig.model_type.toLowerCase()
    : ''
  const isMoonshineArch = Array.isArray(rawConfig?.architectures) &&
    rawConfig.architectures.some(a => typeof a === 'string' && a.toLowerCase().includes('moonshine'))
  return modelType === 'moonshine' || isMoonshineArch ? 'moonshine' : 'whisper'
}

export async function loadModel (repoOrPath, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'loadModel() options must be a plain object')
  }
  const arch = detectModelTypeFromDir(repoOrPath, options)
  return arch === 'moonshine'
    ? loadMoonshine(repoOrPath, options)
    : loadWhisper(repoOrPath, options)
}

export class SttPipeline {
  #disposed = false

  constructor (model) {
    if (!(model instanceof Whisper) && !(model instanceof Moonshine)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'SttPipeline() expects a Whisper or Moonshine model instance'
      )
    }
    this.model = model
    this.modelType = model instanceof Moonshine ? 'moonshine' : 'whisper'
  }

  get disposed () {
    return this.#disposed
  }

  async transcribe (audioOrPath, options = {}) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'SttPipeline.transcribe() called on a disposed pipeline')
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'SttPipeline.transcribe() options must be a plain object')
    }
    return transcribe(audioOrPath, { ...options, modelInstance: this.model })
  }

  transcribeStream (audioOrIterable, options = {}) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'SttPipeline.transcribeStream() called on a disposed pipeline')
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'SttPipeline.transcribeStream() options must be a plain object')
    }
    return transcribeStream(audioOrIterable, { ...options, modelInstance: this.model })
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    this.model.dispose()
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

export async function loadSttModel (repoOrPath = DEFAULT_MODEL, options = {}) {
  const model = await loadModel(repoOrPath, options)
  return new SttPipeline(model)
}

export function compressionRatio (text) {
  if (typeof text !== 'string' || text.length === 0) {
    return 0
  }
  const raw = UTF8_ENCODER.encode(text)
  const compressed = zlib.deflateSync(raw)
  return raw.length / compressed.length
}

function createMulberry32 (seed) {
  let t = seed >>> 0
  return () => {
    t = (t + 0x6D2B79F5) >>> 0
    let x = Math.imul(t ^ (t >>> 15), 1 | t)
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x)
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
}

function prepareEncoderFeatures (model, melOrAudio) {
  const targetMelFrames = model.config.n_audio_ctx * 2
  const windowSamples = targetMelFrames * HOP_LENGTH
  const nMels = model.config.n_mels

  return tidy(() => {
    if (melOrAudio instanceof Float32Array) {
      const paddedAudio = padOrTrim(melOrAudio, windowSamples)
      const mel = logMelSpectrogram(paddedAudio, { nMels, hopLength: HOP_LENGTH, sampleRate: SAMPLE_RATE })
      return model.encode(mel)
    }

    if (!isMLXArray(melOrAudio)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'Expected a Float32Array audio buffer or MLXArray Mel spectrogram'
      )
    }

    // Already-encoded 3D audio features [1, n_audio_ctx, n_audio_state]
    if (
      melOrAudio.ndim === 3 &&
      melOrAudio.shape[1] <= model.config.n_audio_ctx &&
      melOrAudio.shape[2] === model.config.n_audio_state &&
      melOrAudio.shape[2] !== nMels
    ) {
      return addZeroCopyClone(melOrAudio)
    }

    if (melOrAudio.ndim !== 2 && melOrAudio.ndim !== 3) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Expected 2D [nFrames, nMels] or 3D [1, nFrames, nMels] Mel tensor, got [${melOrAudio.shape.join(', ')}]`
      )
    }

    let mel2d = melOrAudio.ndim === 3 ? slice(melOrAudio, [0, 0, 0], [1, melOrAudio.shape[1], melOrAudio.shape[2]]).squeeze(0) : melOrAudio
    if (mel2d.shape[1] !== nMels) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Mel tensor n_mels (${mel2d.shape[1]}) does not match model n_mels (${nMels})`
      )
    }
    if (mel2d.shape[0] > targetMelFrames) {
      mel2d = slice(mel2d, [0, 0], [targetMelFrames, nMels])
    } else if (mel2d.shape[0] < targetMelFrames) {
      mel2d = pad(mel2d, [[0, targetMelFrames - mel2d.shape[0]], [0, 0]])
    }
    return model.encode(mel2d)
  })
}

function addZeroCopyClone (tensor) {
  return tensor.add(0)
}

export function detectLanguage (model, melOrAudio, tokenizer = model?.tokenizer) {
  if (!(model instanceof Whisper)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'detectLanguage() first argument must be a Whisper instance')
  }
  if (!(tokenizer instanceof WhisperTokenizer)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'detectLanguage() tokenizer must be a WhisperTokenizer instance')
  }

  if (!model.isMultilingual || tokenizer.languageTokens.size <= 1) {
    return {
      language: 'en',
      probability: 1.0,
      scores: { en: 1.0 }
    }
  }

  const logitsVec = tidy(() => {
    const xa = prepareEncoderFeatures(model, melOrAudio)
    const sotTensor = array([[tokenizer.sot]], { dtype: 'int32' })
    const logits = model.decode(sotTensor, xa)
    return logits.toFloat32Array()
  })

  const entries = Array.from(tokenizer.languageTokens.entries())
  let maxLogit = -Infinity
  for (let i = 0; i < entries.length; i++) {
    const id = entries[i][1]
    if (logitsVec[id] > maxLogit) {
      maxLogit = logitsVec[id]
    }
  }

  const expVals = new Float64Array(entries.length)
  let sumExp = 0
  for (let i = 0; i < entries.length; i++) {
    const id = entries[i][1]
    const v = Math.exp(logitsVec[id] - maxLogit)
    expVals[i] = v
    sumExp += v
  }

  const scores = {}
  let bestLang = entries[0][0]
  let bestProb = -1
  for (let i = 0; i < entries.length; i++) {
    const prob = expVals[i] / sumExp
    const code = entries[i][0]
    scores[code] = prob
    if (prob > bestProb) {
      bestProb = prob
      bestLang = code
    }
  }

  return {
    language: bestLang,
    probability: bestProb,
    scores
  }
}

function buildSuppressedTokenSet (tokenizer) {
  const suppressed = new Set([
    tokenizer.sot,
    tokenizer.sotLm,
    tokenizer.sotPrev,
    tokenizer.noSpeech,
    tokenizer.translate,
    tokenizer.transcribe,
    tokenizer.noTimestamps
  ])
  for (const id of tokenizer.languageTokens.values()) {
    suppressed.add(id)
  }
  return suppressed
}

function computeLogProbsInPlace (logits, outLogProbs) {
  let maxVal = -Infinity
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i]
  }
  let sumExp = 0
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]
    if (v > -1e30) {
      sumExp += Math.exp(v - maxVal)
    }
  }
  const logZ = maxVal + Math.log(sumExp)
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]
    outLogProbs[i] = v > -1e30 ? (v - logZ) : -Infinity
  }
}

function sampleOrArgmax (logits, logProbs, temperature, rng) {
  if (temperature === 0) {
    let bestId = 0
    let bestVal = -Infinity
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i]
        bestId = i
      }
    }
    return { tokenId: bestId, logProb: logProbs[bestId] }
  }

  const invTemp = 1.0 / temperature
  let maxScaled = -Infinity
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > -1e30) {
      const sv = logits[i] * invTemp
      if (sv > maxScaled) maxScaled = sv
    }
  }

  const probs = new Float64Array(logits.length)
  let sumP = 0
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > -1e30) {
      const p = Math.exp(logits[i] * invTemp - maxScaled)
      probs[i] = p
      sumP += p
    }
  }

  const target = rng() * sumP
  let acc = 0
  let chosen = 0
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > 0) {
      chosen = i
      acc += probs[i]
      if (acc >= target) {
        break
      }
    }
  }
  return { tokenId: chosen, logProb: logProbs[chosen] }
}

function applyTimestampMasking (logits, logProbs, generated, tokenizer, maxTimestampToken) {
  const tsBegin = tokenizer.timestampBegin
  const tsEnd = Math.min(logits.length - 1, tokenizer.timestampEnd)

  // Mask out any timestamp beyond the window's valid timestamp ceiling
  for (let t = maxTimestampToken + 1; t <= tsEnd; t++) {
    logits[t] = -Infinity
  }

  const genLen = generated.length
  if (genLen === 0) {
    // Whisper initial timestamp rule: begin window at <|0.00|>
    for (let i = 0; i < logits.length; i++) {
      if (i !== tsBegin) logits[i] = -Infinity
    }
    return
  }

  const lastWasTs = tokenizer.isTimestampToken(generated[genLen - 1])
  const penultimateWasTs = genLen >= 2 ? tokenizer.isTimestampToken(generated[genLen - 2]) : true

  // Enforce monotonic timestamps (>= highest seen timestamp)
  let maxSeenTs = tsBegin
  for (let i = 0; i < genLen; i++) {
    const id = generated[i]
    if (tokenizer.isTimestampToken(id) && id > maxSeenTs) {
      maxSeenTs = id
    }
  }
  for (let t = tsBegin; t < maxSeenTs; t++) {
    logits[t] = -Infinity
  }

  if (lastWasTs) {
    if (penultimateWasTs) {
      // Two timestamps in a row (or opening <|0.00|>): next token MUST be non-timestamp text or eot
      for (let t = tsBegin; t <= tsEnd; t++) {
        logits[t] = -Infinity
      }
    } else {
      // Text followed by closing <|t_end|>: next token MUST be new opening timestamp or eot
      for (let i = 0; i < tsBegin; i++) {
        if (i !== tokenizer.eot) logits[i] = -Infinity
      }
      for (let i = tsEnd + 1; i < logits.length; i++) {
        if (i !== tokenizer.eot) logits[i] = -Infinity
      }
    }
  }

  // Whisper timestamp probability dominance check
  computeLogProbsInPlace(logits, logProbs)
  let maxTsLogProb = -Infinity
  let maxTextLogProb = -Infinity
  for (let i = 0; i < logProbs.length; i++) {
    const lp = logProbs[i]
    if (lp <= -1e30) continue
    if (i >= tsBegin && i <= tsEnd) {
      if (lp > maxTsLogProb) maxTsLogProb = lp
    } else if (lp > maxTextLogProb) {
      maxTextLogProb = lp
    }
  }

  if (maxTsLogProb > -1e30 && maxTextLogProb > -1e30) {
    let tsProbSum = 0
    for (let t = tsBegin; t <= tsEnd; t++) {
      if (logProbs[t] > -1e30) {
        tsProbSum += Math.exp(logProbs[t])
      }
    }
    const maxTextProb = Math.exp(maxTextLogProb)
    if (tsProbSum > maxTextProb) {
      for (let i = 0; i < tsBegin; i++) {
        logits[i] = -Infinity
      }
      for (let i = tsEnd + 1; i < logits.length; i++) {
        logits[i] = -Infinity
      }
    }
  }
}

function validateOptionalSignal (signal, fnName) {
  if (signal === undefined || signal === null) {
    return null
  }
  if (typeof signal !== 'object' || typeof signal.aborted !== 'boolean' || typeof signal.addEventListener !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() signal must be an AbortSignal`)
  }
  if (signal.aborted) {
    throw new MLXError(ERR_CODES.IO, `${fnName}() aborted`)
  }
  return signal
}

async function evalTensorToFloat32 (tensor, signal, fnName) {
  try {
    await evalAsync(tensor, signal !== null ? { signal } : {})
    return tensor.toFloat32Array()
  } catch (err) {
    if (signal?.aborted || err?.name === 'AbortError') {
      throw new MLXError(ERR_CODES.IO, `${fnName}() aborted`, { cause: err })
    }
    throw err
  }
}

async function decodeWindowAtTemperature (model, xa, tokenizer, promptTokens, {
  temperature,
  maxTokens,
  timestamps,
  suppressedSet,
  windowDurationSec,
  rng,
  signal,
  fnName
}) {
  const nVocab = model.config.n_vocab
  const maxBudget = Math.max(1, Math.min(maxTokens, model.config.n_text_ctx - promptTokens.length))
  const maxTsToken = tokenizer.timestampToToken(windowDurationSec)
  const sotIndexInPrompt = Math.max(0, promptTokens.indexOf(tokenizer.sot))

  using cache = model.createCache()

  let prefillRaw
  {
    using prefillOut = tidy(() => {
      const promptTensor = array([promptTokens], { dtype: 'int32' })
      return model.decode(promptTensor, xa, { cache })
    })
    prefillRaw = await evalTensorToFloat32(prefillOut, signal, fnName)
  }

  // Measure no_speech_prob from the <|startoftranscript|> position logits
  const sotSlice = prefillRaw.subarray(sotIndexInPrompt * nVocab, (sotIndexInPrompt + 1) * nVocab)
  const tempLogProbs = new Float64Array(nVocab)
  computeLogProbsInPlace(sotSlice, tempLogProbs)
  const noSpeechProb = Math.exp(tempLogProbs[tokenizer.noSpeech])

  const lastPromptOffset = (promptTokens.length - 1) * nVocab
  let stepLogits = new Float32Array(prefillRaw.subarray(lastPromptOffset, lastPromptOffset + nVocab))

  const generated = []
  const generatedProbs = []
  let sumLogprob = 0

  for (let step = 0; step < maxBudget; step++) {
    for (const supId of suppressedSet) {
      if (supId < nVocab) stepLogits[supId] = -Infinity
    }

    if (!timestamps) {
      const tsEnd = Math.min(nVocab - 1, tokenizer.timestampEnd)
      for (let t = tokenizer.timestampBegin; t <= tsEnd; t++) {
        stepLogits[t] = -Infinity
      }
    } else {
      applyTimestampMasking(stepLogits, tempLogProbs, generated, tokenizer, maxTsToken)
    }

    computeLogProbsInPlace(stepLogits, tempLogProbs)
    const { tokenId, logProb } = sampleOrArgmax(stepLogits, tempLogProbs, temperature, rng)

    if (tokenId === tokenizer.eot) {
      break
    }

    generated.push(tokenId)
    generatedProbs.push(Math.exp(logProb))
    sumLogprob += logProb

    if (step + 1 < maxBudget) {
      using nextOut = tidy(() => {
        const nextTok = array([[tokenId]], { dtype: 'int32' })
        return model.decode(nextTok, xa, { cache })
      })
      stepLogits = await evalTensorToFloat32(nextOut, signal, fnName)
    }
  }

  const text = tokenizer.decode(generated, { skipSpecialTokens: true })
  const avgLogprob = generated.length > 0 ? (sumLogprob / generated.length) : -Infinity
  const compRatio = compressionRatio(text)

  return {
    tokens: generated,
    tokenProbs: generatedProbs,
    text,
    avgLogprob,
    noSpeechProb,
    compressionRatio: compRatio
  }
}

async function decodeWindowWithFallback (model, windowSamples, tokenizer, {
  language,
  task,
  timestamps,
  wordTimestamps,
  medfiltWidth,
  temperatures,
  compressionRatioThreshold,
  logprobThreshold,
  noSpeechThreshold,
  maxTokens,
  initialPromptTokens,
  timeOffsetSec,
  windowDurationSec,
  seed,
  signal,
  fnName
}) {
  const sotSeq = tokenizer.sotSequence({ language, task, timestamps })
  const maxPromptExtra = Math.max(0, Math.floor(model.config.n_text_ctx / 2) - sotSeq.length - 1)
  const promptPrefix = initialPromptTokens.length > 0 && maxPromptExtra > 0
    ? [tokenizer.sotPrev, ...initialPromptTokens.slice(-maxPromptExtra)]
    : []
  const promptTokens = [...promptPrefix, ...sotSeq]
  const suppressedSet = buildSuppressedTokenSet(tokenizer)
  const rng = createMulberry32(seed)

  using xa = prepareEncoderFeatures(model, windowSamples)

  let chosen = null
  for (let tIdx = 0; tIdx < temperatures.length; tIdx++) {
    const temp = temperatures[tIdx]
    const candidate = await decodeWindowAtTemperature(model, xa, tokenizer, promptTokens, {
      temperature: temp,
      maxTokens,
      timestamps,
      suppressedSet,
      windowDurationSec,
      rng,
      signal,
      fnName
    })
    chosen = candidate

    // Silence early exit when no_speech_prob is high and logprob is low
    if (
      noSpeechThreshold !== null &&
      candidate.noSpeechProb > noSpeechThreshold &&
      (logprobThreshold === null || candidate.avgLogprob < logprobThreshold)
    ) {
      return { segments: [], silent: true }
    }

    const needsFallback =
      (compressionRatioThreshold !== null && candidate.compressionRatio > compressionRatioThreshold) ||
      (logprobThreshold !== null && candidate.avgLogprob < logprobThreshold)

    if (!needsFallback) {
      break
    }
  }

  const nonSpecialProbs = []
  for (let i = 0; i < chosen.tokens.length; i++) {
    if (!tokenizer.isSpecialToken(chosen.tokens[i])) {
      nonSpecialProbs.push(chosen.tokenProbs[i])
    }
  }

  const attachSegmentWords = (seg, segProbs) => {
    if (!wordTimestamps) return seg
    const relStart = Math.max(0, seg.start - timeOffsetSec)
    const relEnd = Math.max(relStart + SECONDS_PER_WHISPER_FRAME, seg.end - timeOffsetSec)
    const startFrameOffset = Math.min(xa.shape[1] - 1, Math.round(relStart / SECONDS_PER_WHISPER_FRAME))
    const spanFromFrame = Math.max(SECONDS_PER_WHISPER_FRAME, relEnd - startFrameOffset * SECONDS_PER_WHISPER_FRAME)
    const numFrames = Math.max(1, Math.ceil(spanFromFrame / SECONDS_PER_WHISPER_FRAME))

    const words = extractWhisperWordTimestamps(
      model,
      xa,
      tokenizer,
      promptTokens,
      seg.tokens,
      segProbs,
      {
        timeOffsetSec,
        startFrameOffset,
        numFrames,
        medfiltWidth,
        maxDurationSec: spanFromFrame
      }
    )
    return {
      ...seg,
      start: words[0].start,
      end: words[words.length - 1].end,
      words
    }
  }

  if (timestamps) {
    const parsed = tokenizer.decodeWithTimestamps(chosen.tokens, {
      timeOffset: timeOffsetSec,
      windowDuration: windowDurationSec
    })
    const segments = []
    let probCursor = 0
    for (let i = 0; i < parsed.segments.length; i++) {
      const rawSeg = parsed.segments[i]
      const segProbs = nonSpecialProbs.slice(probCursor, probCursor + rawSeg.tokens.length)
      probCursor += rawSeg.tokens.length
      const trimmedText = rawSeg.text.trim()
      if (trimmedText.length === 0) continue
      segments.push(attachSegmentWords({
        start: rawSeg.start,
        end: rawSeg.end,
        text: trimmedText,
        tokens: rawSeg.tokens,
        avgLogprob: chosen.avgLogprob,
        noSpeechProb: chosen.noSpeechProb
      }, segProbs))
    }
    return {
      silent: false,
      segments
    }
  }

  const trimmed = chosen.text.trim()
  if (trimmed.length === 0) {
    return { segments: [], silent: false }
  }

  const textOnlyTokens = chosen.tokens.filter(id => !tokenizer.isSpecialToken(id))
  return {
    silent: false,
    segments: [
      attachSegmentWords({
        start: Math.round(timeOffsetSec * 1000) / 1000,
        end: Math.round((timeOffsetSec + windowDurationSec) * 1000) / 1000,
        text: trimmed,
        tokens: textOnlyTokens,
        avgLogprob: chosen.avgLogprob,
        noSpeechProb: chosen.noSpeechProb
      }, nonSpecialProbs)
    ]
  }
}

function parseTemperatures (rawTemps) {
  if (rawTemps === undefined) {
    return DEFAULT_TEMPERATURES
  }
  if (typeof rawTemps === 'number') {
    if (!Number.isFinite(rawTemps) || rawTemps < 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribe() temperature must be a finite number >= 0')
    }
    return [rawTemps]
  }
  if (!Array.isArray(rawTemps) || rawTemps.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribe() temperatures must be a non-empty array of numbers >= 0')
  }
  for (let i = 0; i < rawTemps.length; i++) {
    if (typeof rawTemps[i] !== 'number' || !Number.isFinite(rawTemps[i]) || rawTemps[i] < 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `transcribe() temperatures[${i}] must be a finite number >= 0, received ${String(rawTemps[i])}`
      )
    }
  }
  return rawTemps
}

function resolveProvidedSttModel (providedInstance, fnName) {
  if (providedInstance === undefined || providedInstance === null) {
    return null
  }
  if (providedInstance instanceof SttPipeline) {
    if (providedInstance.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `${fnName}() received a disposed SttPipeline`)
    }
    return providedInstance.model
  }
  if (providedInstance instanceof Whisper || providedInstance instanceof Moonshine) {
    return providedInstance
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() modelInstance must be a Whisper, Moonshine, or SttPipeline instance`
  )
}

function parseWhisperTranscribeConfig (options, fnName) {
  const task = options.task === undefined ? 'transcribe' : options.task
  if (task !== 'transcribe' && task !== 'translate') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() task must be "transcribe" or "translate", received "${String(task)}"`
    )
  }

  const timestamps = options.timestamps === undefined ? true : Boolean(options.timestamps)
  const wordTimestamps = Boolean(options.wordTimestamps ?? false)
  const medfiltWidth = options.medfiltWidth === undefined ? 7 : options.medfiltWidth
  const useVad = options.vad === undefined ? true : Boolean(options.vad)
  const temperatures = parseTemperatures(options.temperatures)
  const compressionRatioThreshold = options.compressionRatioThreshold === undefined
    ? 2.4
    : options.compressionRatioThreshold
  const logprobThreshold = options.logprobThreshold === undefined
    ? -1.0
    : options.logprobThreshold
  const noSpeechThreshold = options.noSpeechThreshold === undefined
    ? 0.6
    : options.noSpeechThreshold
  const maxTokens = options.maxTokens === undefined ? 224 : options.maxTokens
  if (typeof maxTokens !== 'number' || !Number.isInteger(maxTokens) || maxTokens < 1) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() maxTokens must be a positive integer`)
  }

  return {
    task,
    timestamps,
    wordTimestamps,
    medfiltWidth,
    useVad,
    temperatures,
    compressionRatioThreshold,
    logprobThreshold,
    noSpeechThreshold,
    maxTokens
  }
}

export async function * transcribeStream (audioOrIterable, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribeStream() options must be a plain object')
  }

  const signal = validateOptionalSignal(options.signal, 'transcribeStream')
  const cfg = parseWhisperTranscribeConfig(options, 'transcribeStream')
  const providedModel = resolveProvidedSttModel(options.modelInstance, 'transcribeStream')
  const isStreamInput = isAudioChunkStream(audioOrIterable)

  let audio = null
  if (!isStreamInput) {
    const loadAudioOpts = { sampleRate: SAMPLE_RATE, mono: true }
    if (signal !== null) loadAudioOpts.signal = signal
    if (options.execFileImpl !== undefined) {
      loadAudioOpts.execFileImpl = options.execFileImpl
    }
    audio = await loadAudio(audioOrIterable, loadAudioOpts)
  }

  await using stack = new AsyncDisposableStack()
  const modelRepoOrPath = options.model === undefined ? DEFAULT_MODEL : options.model
  const sttModel = providedModel === null
    ? stack.use(await loadModel(modelRepoOrPath, options.loadOptions ?? {}))
    : providedModel

  if (sttModel instanceof Moonshine) {
    yield * transcribeMoonshineStream(isStreamInput ? audioOrIterable : audio.samples, {
      ...options,
      modelInstance: sttModel,
      signal
    })
    return
  }

  const whisper = sttModel
  const tokenizer = whisper.tokenizer
  const windowMaxSamples = whisper.config.n_audio_ctx * 2 * HOP_LENGTH
  const windowMaxSec = windowMaxSamples / SAMPLE_RATE

  let explicitLanguage = 'en'
  if (whisper.isMultilingual) {
    explicitLanguage = (options.language !== undefined && options.language !== null)
      ? resolveLanguageCode(options.language)
      : null
  }

  const initialPromptTokens = typeof options.initialPrompt === 'string' && options.initialPrompt.length > 0
    ? tokenizer.encode(options.initialPrompt)
    : []
  let rollingPromptTokens = [...initialPromptTokens]
  let nextSegId = 0
  let windowCounter = 0

  async function * decodeWindowSegments (samples, startSec, durationSec, resolvedLanguage) {
    const w = windowCounter++
    const decoded = await decodeWindowWithFallback(whisper, samples, tokenizer, {
      language: resolvedLanguage,
      task: cfg.task,
      timestamps: cfg.timestamps,
      wordTimestamps: cfg.wordTimestamps,
      medfiltWidth: cfg.medfiltWidth,
      temperatures: cfg.temperatures,
      compressionRatioThreshold: cfg.compressionRatioThreshold,
      logprobThreshold: cfg.logprobThreshold,
      noSpeechThreshold: cfg.noSpeechThreshold,
      maxTokens: cfg.maxTokens,
      initialPromptTokens: rollingPromptTokens,
      timeOffsetSec: startSec,
      windowDurationSec: durationSec,
      seed: 1337 + w * 31,
      signal,
      fnName: 'transcribeStream'
    })

    for (let s = 0; s < decoded.segments.length; s++) {
      const seg = decoded.segments[s]
      const entry = {
        id: nextSegId++,
        start: seg.start,
        end: seg.end,
        text: seg.text,
        tokens: seg.tokens,
        avgLogprob: seg.avgLogprob,
        noSpeechProb: seg.noSpeechProb
      }
      if (seg.words !== undefined) {
        entry.words = seg.words
      }
      rollingPromptTokens.push(...seg.tokens)
      yield entry
    }
    if (rollingPromptTokens.length > 224) {
      rollingPromptTokens = rollingPromptTokens.slice(-224)
    }
  }

  const vadOpts = isPlainObject(options.vadOptions) ? options.vadOptions : {}
  if (isStreamInput) {
    let activeLang = explicitLanguage
    for await (const win of streamSpeechWindowsFromChunks(
      audioOrIterable,
      SAMPLE_RATE,
      vadOpts,
      windowMaxSec,
      signal,
      'transcribeStream'
    )) {
      if (activeLang === null) {
        activeLang = detectLanguage(whisper, win.samples, tokenizer).language
      }
      yield * decodeWindowSegments(win.samples, win.startSec, win.durationSec, activeLang)
    }
    return
  }

  if (audio.samples.length === 0) {
    return
  }

  const resolvedLanguage = explicitLanguage ?? detectLanguage(whisper, audio.samples, tokenizer).language
  let windows
  if (cfg.useVad) {
    const chunks = chunkAudioForStt(audio.samples, {
      ...vadOpts,
      sampleRate: SAMPLE_RATE,
      maxChunkSec: windowMaxSec,
      minChunkSec: Math.min(1.0, windowMaxSec * 0.5)
    })
    if (chunks.length > 0) {
      windows = chunks.map(c => ({
        samples: c.samples,
        startSec: c.startSec,
        durationSec: c.durationSec
      }))
    } else if (audio.samples.length <= windowMaxSamples && rmsDb(audio.samples) > -55) {
      windows = [{
        samples: audio.samples,
        startSec: 0,
        durationSec: audio.samples.length / SAMPLE_RATE
      }]
    } else {
      windows = []
    }
  } else {
    windows = []
    for (let offset = 0; offset < audio.samples.length; offset += windowMaxSamples) {
      const sliceEnd = Math.min(audio.samples.length, offset + windowMaxSamples)
      windows.push({
        samples: audio.samples.subarray(offset, sliceEnd),
        startSec: offset / SAMPLE_RATE,
        durationSec: (sliceEnd - offset) / SAMPLE_RATE
      })
    }
  }

  for (let w = 0; w < windows.length; w++) {
    const win = windows[w]
    yield * decodeWindowSegments(win.samples, win.startSec, win.durationSec, resolvedLanguage)
  }
}

export async function transcribe (audioOrPath, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribe() options must be a plain object')
  }

  parseWhisperTranscribeConfig(options, 'transcribe')
  const signal = validateOptionalSignal(options.signal, 'transcribe')
  const format = options.format === undefined || options.format === null ? null : options.format

  if (format !== null && format !== 'txt' && format !== 'srt' && format !== 'vtt' && format !== 'json') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `transcribe() format must be "txt", "srt", "vtt", "json", or null, received "${String(format)}"`
    )
  }

  const providedModel = resolveProvidedSttModel(options.modelInstance, 'transcribe')

  const loadAudioOpts = { sampleRate: SAMPLE_RATE, mono: true }
  if (signal !== null) loadAudioOpts.signal = signal
  if (options.execFileImpl !== undefined) {
    loadAudioOpts.execFileImpl = options.execFileImpl
  }
  const audio = await loadAudio(audioOrPath, loadAudioOpts)

  await using stack = new AsyncDisposableStack()
  const modelRepoOrPath = options.model === undefined ? DEFAULT_MODEL : options.model
  const sttModel = providedModel === null
    ? stack.use(await loadModel(modelRepoOrPath, options.loadOptions ?? {}))
    : providedModel

  if (sttModel instanceof Moonshine) {
    return await transcribeMoonshine(audio.samples, {
      ...options,
      modelInstance: sttModel,
      signal
    })
  }

  const whisper = sttModel
  let resolvedLanguage = 'en'
  if (whisper.isMultilingual) {
    if (options.language !== undefined && options.language !== null) {
      resolvedLanguage = resolveLanguageCode(options.language)
    } else if (audio.samples.length > 0) {
      resolvedLanguage = detectLanguage(whisper, audio.samples, whisper.tokenizer).language
    }
  }

  if (audio.samples.length === 0) {
    const emptyResult = {
      text: '',
      language: resolvedLanguage,
      duration: 0,
      segments: []
    }
    return format !== null ? formatTranscription(emptyResult, format) : emptyResult
  }

  const allSegments = []
  for await (const seg of transcribeStream(audio.samples, {
    ...options,
    language: resolvedLanguage,
    modelInstance: whisper,
    format: null,
    signal
  })) {
    allSegments.push(seg)
  }

  const fullText = allSegments.map(s => s.text).join(' ').trim()
  const result = {
    text: fullText,
    language: resolvedLanguage,
    duration: audio.duration,
    segments: allSegments
  }

  return format !== null ? formatTranscription(result, format) : result
}
