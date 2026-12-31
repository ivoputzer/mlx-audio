import { ERR_CODES, MLXError } from 'mlx-core'
import { playAudio, saveWav } from 'mlx-audio'
import {
  DEFAULT_KOKORO_MODEL,
  DEFAULT_KOKORO_VOICE,
  KokoroModel,
  loadKokoro
} from './kokoro.js'
import { phonemize, splitTextIntoChunks } from './phonemize.js'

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

async function resolveKokoroInstance (opts, fnName) {
  const inst = opts.modelInstance
  if (inst === undefined || inst === null) {
    const loaded = await loadKokoro(opts.model ?? DEFAULT_KOKORO_MODEL, {
      revision: opts.revision,
      cacheDir: opts.cacheDir,
      voiceDir: opts.voiceDir,
      voicePath: opts.voicePath,
      dtype: opts.dtype
    })
    return { model: loaded, ownsModel: true }
  }
  if (inst instanceof TtsPipeline) {
    if (inst.disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `${fnName}() received a disposed TtsPipeline`)
    }
    return { model: inst.model, ownsModel: false }
  }
  if (inst instanceof KokoroModel) {
    return { model: inst, ownsModel: false }
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() modelInstance must be a KokoroModel or TtsPipeline instance`
  )
}

export class TtsPipeline {
  #disposed = false

  constructor (model, options = {}) {
    if (!(model instanceof KokoroModel)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'TtsPipeline() expects a KokoroModel instance')
    }
    const opts = ensurePlainOptions(options, 'TtsPipeline')
    const defaultVoice = opts.defaultVoice === undefined
      ? DEFAULT_KOKORO_VOICE
      : assertSafeString(opts.defaultVoice, 'TtsPipeline', 'defaultVoice')

    this.model = model
    this.sampleRate = model.sampleRate
    this.defaultVoice = defaultVoice
  }

  get disposed () {
    return this.#disposed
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
    this.model.dispose()
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}

export async function loadTtsModel (modelPathOrId = DEFAULT_KOKORO_MODEL, options = {}) {
  assertSafeString(modelPathOrId, 'loadTtsModel', 'modelPathOrId')
  const opts = ensurePlainOptions(options, 'loadTtsModel')
  const defaultVoice = opts.voice === undefined
    ? DEFAULT_KOKORO_VOICE
    : assertSafeString(opts.voice, 'loadTtsModel', 'voice')
  const model = await loadKokoro(modelPathOrId, opts)
  return new TtsPipeline(model, { defaultVoice })
}

export async function * synthesizeStream (text, options = {}) {
  assertSafeString(text, 'synthesizeStream', 'text')
  const opts = ensurePlainOptions(options, 'synthesizeStream')
  const speed = opts.speed === undefined
    ? 1.0
    : assertPositiveFinite(opts.speed, 'synthesizeStream', 'speed')
  const voice = opts.voice === undefined ? DEFAULT_KOKORO_VOICE : opts.voice
  const seed = opts.seed === undefined ? 0 : opts.seed
  const signal = validateAbortSignal(opts.signal, 'synthesizeStream')

  const chunks = splitTextIntoChunks(text, {
    maxPhonemes: opts.maxPhonemes ?? 450,
    phonemes: opts.phonemes === true,
    lexicon: opts.lexicon ?? null
  })

  const { model, ownsModel } = await resolveKokoroInstance(opts, 'synthesizeStream')
  try {
    for (let i = 0; i < chunks.length; i++) {
      if (signal?.aborted) {
        throw new MLXError(ERR_CODES.IO, 'synthesizeStream() aborted')
      }
      const { text: chunkText, phonemes: chunkIpa } = chunks[i]
      const audio = await model.synthesizePhonemes(chunkIpa, {
        voice,
        voiceDir: opts.voiceDir,
        voicePath: opts.voicePath,
        speed,
        seed: seed + i
      })
      if (signal?.aborted) {
        throw new MLXError(ERR_CODES.IO, 'synthesizeStream() aborted')
      }
      yield {
        index: i,
        text: chunkText,
        phonemes: chunkIpa,
        audio,
        samples: audio,
        sampleRate: model.sampleRate,
        duration: audio.length / model.sampleRate
      }
    }
  } finally {
    if (ownsModel) {
      model.dispose()
    }
  }
}

export async function synthesizeKokoro (text, options = {}) {
  assertSafeString(text, 'synthesize', 'text')
  const opts = ensurePlainOptions(options, 'synthesize')
  const speed = opts.speed === undefined
    ? 1.0
    : assertPositiveFinite(opts.speed, 'synthesize', 'speed')
  const voice = opts.voice === undefined ? DEFAULT_KOKORO_VOICE : opts.voice
  const outputPath = opts.outputPath === undefined || opts.outputPath === null
    ? null
    : assertSafeString(opts.outputPath, 'synthesize', 'outputPath')
  const shouldPlay = opts.play === true
  const playAudioFn = opts.playAudioImpl === undefined ? playAudio : opts.playAudioImpl
  if (typeof playAudioFn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'synthesize() playAudioImpl must be a function')
  }
  const signal = validateAbortSignal(opts.signal, 'synthesize')

  const { model, ownsModel } = await resolveKokoroInstance(opts, 'synthesize')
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

    const fullPhonemes = chunkMeta.length > 0
      ? chunkMeta.map(c => c.phonemes).join(' ')
      : phonemize(text, { phonemes: opts.phonemes === true, lexicon: opts.lexicon ?? null })

    return {
      audio: merged,
      samples: merged,
      sampleRate,
      duration: merged.length / sampleRate,
      phonemes: fullPhonemes,
      voice: typeof voice === 'string' ? voice : 'custom',
      chunks: chunkMeta
    }
  } finally {
    if (ownsModel) {
      model.dispose()
    }
  }
}

export async function synthesize (text, options = {}) {
  return synthesizeKokoro(text, options)
}
