import fs from 'node:fs'
import path from 'node:path'
import { ERR_CODES, MLXError, isMLXArray } from 'mlx-core'
import { resolveModelDir } from 'mlx-nn/io'
import { playAudio, saveWav } from 'mlx-audio'

const DEFAULT_TTS_MODEL = 'mlx-community/Kokoro-82M-bf16'
const DEFAULT_TTS_VOICE = 'af_heart'
const STREAM_CLAUSE_RE = /([.?!;…]+\s+|\n+)/
const TTS_MODEL_REGISTRY = new Map()

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function ensurePlainOptions (options, fnName) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  return options
}

function assertSafeString (value, fnName, label) {
  if (typeof value !== 'string' || value.trim().length === 0 || value.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-empty string without NUL bytes`
    )
  }
  return value
}

function assertPositiveFinite (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a finite number > 0, received ${String(value)}`
    )
  }
  return value
}

function validateAbortSignal (signal, fnName) {
  if (signal === undefined || signal === null) {
    return null
  }
  if (typeof signal.aborted !== 'boolean' || typeof signal.addEventListener !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() signal must be an AbortSignal`)
  }
  if (signal.aborted) {
    throw new MLXError(ERR_CODES.IO, `${fnName}() aborted`)
  }
  return signal
}

export function isTtsModel (candidate) {
  return (
    candidate !== null &&
    (typeof candidate === 'object' || typeof candidate === 'function') &&
    typeof candidate.sampleRate === 'number' &&
    candidate.sampleRate > 0 &&
    (typeof candidate.synthesizeChunk === 'function' || typeof candidate.synthesizePhonemes === 'function')
  )
}

function disposeEmbeddingTree (node) {
  if (isMLXArray(node)) {
    if (node.available) node.dispose()
    return
  }
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      disposeEmbeddingTree(node[i])
    }
    return
  }
  if (isPlainObject(node)) {
    const keys = Object.keys(node)
    for (let i = 0; i < keys.length; i++) {
      disposeEmbeddingTree(node[keys[i]])
    }
  }
}

export class VoicePrompt {
  #disposed = false
  #embedding

  constructor (init = {}) {
    const opts = ensurePlainOptions(init, 'VoicePrompt')
    const modelType = assertSafeString(opts.modelType ?? 'kokoro', 'VoicePrompt', 'modelType').toLowerCase()
    const voice = assertSafeString(opts.voice ?? 'custom', 'VoicePrompt', 'voice')
    const refText = opts.refText === undefined || opts.refText === null
      ? null
      : assertSafeString(opts.refText, 'VoicePrompt', 'refText')
    const sampleRate = opts.sampleRate === undefined || opts.sampleRate === null
      ? null
      : assertPositiveFinite(opts.sampleRate, 'VoicePrompt', 'sampleRate')
    const metadata = opts.metadata === undefined || opts.metadata === null
      ? Object.freeze({})
      : Object.freeze({ ...ensurePlainOptions(opts.metadata, 'VoicePrompt.metadata') })

    this.modelType = modelType
    this.voice = voice
    this.refText = refText
    this.sampleRate = sampleRate
    this.metadata = metadata
    this.#embedding = opts.embedding ?? null
  }

  get embedding () {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'VoicePrompt.embedding accessed after disposal')
    }
    return this.#embedding
  }

  get disposed () {
    return this.#disposed
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    const emb = this.#embedding
    this.#embedding = null
    disposeEmbeddingTree(emb)
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

export function registerTtsModel (modelType, loader) {
  const normalized = assertSafeString(modelType, 'registerTtsModel', 'modelType').trim().toLowerCase()
  if (typeof loader !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'registerTtsModel() loader must be a function')
  }
  TTS_MODEL_REGISTRY.set(normalized, loader)
}

export function unregisterTtsModel (modelType) {
  const normalized = assertSafeString(modelType, 'unregisterTtsModel', 'modelType').trim().toLowerCase()
  return TTS_MODEL_REGISTRY.delete(normalized)
}

export function listTtsModelTypes () {
  return Array.from(TTS_MODEL_REGISTRY.keys())
}

export function resolveTtsModelType (repoOrPath, options = {}) {
  assertSafeString(repoOrPath, 'resolveTtsModelType', 'repoOrPath')
  const opts = ensurePlainOptions(options, 'resolveTtsModelType')
  if (opts.modelType !== undefined && opts.modelType !== null) {
    return assertSafeString(opts.modelType, 'resolveTtsModelType', 'modelType').trim().toLowerCase()
  }

  const resolveOpts = {}
  if (opts.revision !== undefined) resolveOpts.revision = opts.revision
  if (opts.cacheDir !== undefined) resolveOpts.cacheDir = opts.cacheDir

  const modelDir = resolveModelDir(repoOrPath, resolveOpts)
  const configPath = path.join(modelDir, 'config.json')
  if (!fs.existsSync(configPath)) {
    return 'kokoro'
  }

  let rawConfig
  try {
    rawConfig = JSON.parse(fs.readFileSync(configPath, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `resolveTtsModelType() failed to parse "${configPath}": ${err.message}`,
      { cause: err }
    )
  }

  const explicitType = rawConfig?.model_type ?? rawConfig?.tts_type
  if (typeof explicitType === 'string' && explicitType.trim().length > 0) {
    return explicitType.trim().toLowerCase()
  }
  return 'kokoro'
}

async function loadRegisteredTtsModel (modelPathOrId, opts) {
  if (!TTS_MODEL_REGISTRY.has('kokoro')) {
    const { loadKokoro } = await import('./kokoro.js')
    registerTtsModel('kokoro', loadKokoro)
  }
  const modelType = resolveTtsModelType(modelPathOrId, opts)
  const loader = TTS_MODEL_REGISTRY.get(modelType)
  if (loader === undefined) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `Unsupported TTS model_type "${modelType}"; registered types: [${listTtsModelTypes().join(', ')}]`
    )
  }
  return loader(modelPathOrId, opts)
}

async function resolveTtsInstance (opts, fnName) {
  const inst = opts.modelInstance
  if (inst === undefined || inst === null) {
    const loaded = await loadRegisteredTtsModel(opts.model ?? DEFAULT_TTS_MODEL, opts)
    return { model: loaded, ownsModel: true }
  }
  if (inst instanceof TtsPipeline) {
    if (inst.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `${fnName}() received a disposed TtsPipeline`)
    }
    return { model: inst.model, ownsModel: false }
  }
  if (isTtsModel(inst)) {
    if (inst.disposed === true) {
      throw new MLXError(ERR_CODES.DISPOSED, `${fnName}() received a disposed TTS model`)
    }
    return { model: inst, ownsModel: false }
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() modelInstance must be a TTS model or TtsPipeline instance`
  )
}

function defaultSplitText (text) {
  const trimmed = text.trim()
  const pieces = []
  const re = /[.!?…]+(?:\s+|$)|\n+/g
  let last = 0
  let m
  while ((m = re.exec(trimmed)) !== null) {
    const end = m.index + m[0].length
    pieces.push({ text: trimmed.slice(last, end).trim(), phonemes: '' })
    last = end
  }
  const tail = trimmed.slice(last).trim()
  if (tail.length > 0) pieces.push({ text: tail, phonemes: '' })
  return pieces
}

function isTextIterable (value) {
  return (
    value !== null &&
    typeof value === 'object' &&
    (typeof value[Symbol.asyncIterator] === 'function' || typeof value[Symbol.iterator] === 'function')
  )
}

function formatVoiceLabel (voice) {
  if (typeof voice === 'string') return voice
  if (voice instanceof VoicePrompt) return voice.voice
  return 'custom'
}

export class TtsPipeline {
  #disposed = false

  constructor (model, options = {}) {
    if (!isTtsModel(model)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'TtsPipeline() expects a TTS model exposing sampleRate and synthesizeChunk() or synthesizePhonemes()'
      )
    }
    const opts = ensurePlainOptions(options, 'TtsPipeline')
    let defaultVoice
    if (opts.defaultVoice === undefined) {
      defaultVoice = model.defaultVoice ?? DEFAULT_TTS_VOICE
    } else if (opts.defaultVoice instanceof VoicePrompt) {
      defaultVoice = opts.defaultVoice
    } else {
      defaultVoice = assertSafeString(opts.defaultVoice, 'TtsPipeline', 'defaultVoice')
    }

    this.model = model
    this.sampleRate = model.sampleRate
    this.defaultVoice = defaultVoice
  }

  get disposed () {
    return this.#disposed
  }

  async encodeVoicePrompt (voiceOrOptions = this.defaultVoice, options = {}) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'TtsPipeline.encodeVoicePrompt() called on a disposed pipeline')
    }
    if (typeof this.model.encodeVoicePrompt !== 'function') {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'Active TTS model does not implement encodeVoicePrompt()')
    }
    return this.model.encodeVoicePrompt(voiceOrOptions, options)
  }

  async synthesize (text, options = {}) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'TtsPipeline.synthesize() called on a disposed pipeline')
    }
    const opts = ensurePlainOptions(options, 'TtsPipeline.synthesize')
    return synthesize(text, {
      voice: this.defaultVoice,
      ...opts,
      modelInstance: this.model
    })
  }

  stream (text, options = {}) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'TtsPipeline.stream() called on a disposed pipeline')
    }
    const opts = ensurePlainOptions(options, 'TtsPipeline.stream')
    return synthesizeStream(text, {
      voice: this.defaultVoice,
      ...opts,
      modelInstance: this.model
    })
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    if (typeof this.model.dispose === 'function') {
      this.model.dispose()
    }
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

export async function loadTtsModel (modelPathOrId = DEFAULT_TTS_MODEL, options = {}) {
  assertSafeString(modelPathOrId, 'loadTtsModel', 'modelPathOrId')
  const opts = ensurePlainOptions(options, 'loadTtsModel')
  let defaultVoice
  if (opts.voice === undefined) {
    defaultVoice = undefined
  } else if (opts.voice instanceof VoicePrompt) {
    defaultVoice = opts.voice
  } else {
    defaultVoice = assertSafeString(opts.voice, 'loadTtsModel', 'voice')
  }
  const model = await loadRegisteredTtsModel(modelPathOrId, opts)
  return new TtsPipeline(model, defaultVoice !== undefined ? { defaultVoice } : {})
}

export async function * synthesizeStream (input, options = {}) {
  const isIterableInput = typeof input !== 'string'
  if (!isIterableInput) {
    assertSafeString(input, 'synthesizeStream', 'text')
  } else if (!isTextIterable(input)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'synthesizeStream() input must be a non-empty string or Iterable/AsyncIterable of strings'
    )
  }

  const opts = ensurePlainOptions(options, 'synthesizeStream')
  const speed = opts.speed === undefined
    ? 1.0
    : assertPositiveFinite(opts.speed, 'synthesizeStream', 'speed')
  const seed = opts.seed === undefined ? 0 : opts.seed
  const signal = validateAbortSignal(opts.signal, 'synthesizeStream')

  await using stack = new AsyncDisposableStack()
  const { model, ownsModel } = await resolveTtsInstance(opts, 'synthesizeStream')
  if (ownsModel && typeof model.dispose === 'function') {
    stack.defer(() => { model.dispose() })
  }
  const voice = opts.voice === undefined ? (model.defaultVoice ?? DEFAULT_TTS_VOICE) : opts.voice

  const splitReadyText = piece => (typeof model.splitText === 'function'
    ? model.splitText(piece, opts)
    : defaultSplitText(piece))

  const synthesizeSingleChunk = async (chunk, chunkIndex) => {
    const chunkOpts = {
      ...opts,
      voice,
      speed,
      seed: seed + chunkIndex,
      signal
    }
    let audio
    let chunkPhonemes
    if (typeof model.synthesizeChunk === 'function') {
      const out = await model.synthesizeChunk(chunk, chunkOpts)
      audio = out.audio
      chunkPhonemes = out.phonemes ?? chunk.phonemes ?? ''
    } else {
      chunkPhonemes = chunk.phonemes ?? chunk.text
      audio = await model.synthesizePhonemes(chunkPhonemes, chunkOpts)
    }
    if (signal?.aborted) {
      throw new MLXError(ERR_CODES.IO, 'synthesizeStream() aborted')
    }
    return {
      index: chunkIndex,
      text: chunk.text,
      phonemes: chunkPhonemes,
      audio,
      samples: audio,
      sampleRate: model.sampleRate,
      duration: audio.length / model.sampleRate
    }
  }

  const readyQueue = []
  let nextIndex = 0
  let prefetched = null

  const drainReadyQueue = async function * () {
    while (readyQueue.length > 0 || prefetched !== null) {
      const activePromise = prefetched !== null
        ? prefetched
        : synthesizeSingleChunk(readyQueue.shift(), nextIndex++)
      prefetched = null
      const currentResult = await activePromise
      if (readyQueue.length > 0) {
        prefetched = synthesizeSingleChunk(readyQueue.shift(), nextIndex++)
        prefetched.catch(Boolean)
      }
      yield currentResult
    }
  }

  try {
    if (!isIterableInput) {
      readyQueue.push(...splitReadyText(input))
      yield * drainReadyQueue()
      return
    }

    let carry = ''
    for await (const delta of input) {
      if (signal?.aborted) {
        throw new MLXError(ERR_CODES.IO, 'synthesizeStream() aborted')
      }
      if (typeof delta !== 'string' || delta.includes('\0')) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          'synthesizeStream() iterable chunks must be strings without NUL bytes'
        )
      }
      if (delta.length === 0) continue
      carry += delta

      let match
      while ((match = STREAM_CLAUSE_RE.exec(carry)) !== null) {
        const splitEnd = match.index + match[0].length
        const clause = carry.slice(0, splitEnd).trim()
        carry = carry.slice(splitEnd)
        if (clause.length > 0) {
          readyQueue.push(...splitReadyText(clause))
        }
      }

      if (readyQueue.length > 0) {
        yield * drainReadyQueue()
      }
    }

    const tail = carry.trim()
    if (tail.length > 0) {
      readyQueue.push(...splitReadyText(tail))
    }
    if (readyQueue.length > 0) {
      yield * drainReadyQueue()
    }
  } finally {
    if (prefetched !== null) {
      await prefetched.catch(Boolean)
    }
  }
}

export async function synthesize (text, options = {}) {
  assertSafeString(text, 'synthesize', 'text')
  const opts = ensurePlainOptions(options, 'synthesize')
  const speed = opts.speed === undefined
    ? 1.0
    : assertPositiveFinite(opts.speed, 'synthesize', 'speed')
  const outputPath = opts.outputPath === undefined || opts.outputPath === null
    ? null
    : assertSafeString(opts.outputPath, 'synthesize', 'outputPath')
  const shouldPlay = opts.play === true
  const playAudioFn = opts.playAudioImpl === undefined ? playAudio : opts.playAudioImpl
  if (typeof playAudioFn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'synthesize() playAudioImpl must be a function')
  }
  const signal = validateAbortSignal(opts.signal, 'synthesize')

  const { model, ownsModel } = await resolveTtsInstance(opts, 'synthesize')
  const voice = opts.voice === undefined ? (model.defaultVoice ?? DEFAULT_TTS_VOICE) : opts.voice
  const sampleRate = model.sampleRate

  try {
    const pcmChunks = []
    const chunkMeta = []
    let totalSamples = 0

    for await (const step of synthesizeStream(text, { ...opts, speed, voice, signal, modelInstance: model })) {
      pcmChunks.push(step.audio)
      totalSamples += step.audio.length
      chunkMeta.push({
        index: step.index,
        text: step.text,
        phonemes: step.phonemes,
        samples: step.audio.length,
        duration: step.duration
      })
    }

    const merged = new Float32Array(totalSamples)
    let offset = 0
    for (let i = 0; i < pcmChunks.length; i++) {
      merged.set(pcmChunks[i], offset)
      offset += pcmChunks[i].length
    }

    if (outputPath !== null) {
      await saveWav(outputPath, merged, { sampleRate })
    }

    if (shouldPlay && merged.length > 0) {
      const playOpts = { sampleRate }
      if (signal !== null) playOpts.signal = signal
      if (opts.spawnImpl !== undefined) playOpts.spawnImpl = opts.spawnImpl
      await playAudioFn(merged, playOpts)
    }

    const fullPhonemes = chunkMeta.map(c => c.phonemes).filter(Boolean).join(' ')

    return {
      audio: merged,
      samples: merged,
      sampleRate,
      duration: merged.length / sampleRate,
      phonemes: fullPhonemes,
      voice: formatVoiceLabel(voice),
      chunks: chunkMeta
    }
  } finally {
    if (ownsModel && typeof model.dispose === 'function') {
      model.dispose()
    }
  }
}

export async function synthesizeKokoro (text, options = {}) {
  const opts = ensurePlainOptions(options, 'synthesize')
  return synthesize(text, { ...opts, modelType: 'kokoro' })
}
