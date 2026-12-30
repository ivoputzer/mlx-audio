import { VADStream } from 'mlx-vad'
import { DEFAULT_KOKORO_MODEL, DEFAULT_KOKORO_VOICE } from 'mlx-tts'

export const DEFAULT_VOICE_STT_MODEL = 'mlx-community/whisper-large-v3-turbo'
export const ERR_MLX_VOICE_NOT_IMPLEMENTED = 'ERR_MLX_VOICE_NOT_IMPLEMENTED'

function assertPlainObject (value, fnName) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new TypeError(`${fnName}() options must be a plain object`)
  }
  const proto = Object.getPrototypeOf(value)
  if (proto !== Object.prototype && proto !== null) {
    throw new TypeError(`${fnName}() options must be a plain object`)
  }
}

function assertCleanString (value, fnName, label) {
  if (typeof value !== 'string' || value.trim().length === 0 || value.includes('\0')) {
    throw new TypeError(`${fnName}() ${label} must be a non-empty string without NUL bytes`)
  }
  return value
}

export class VoiceSession {
  #disposed = false

  constructor (options = {}) {
    assertPlainObject(options, 'createVoiceSession')
    const sampleRate = options.sampleRate === undefined ? 16000 : options.sampleRate
    const sttModel = options.sttModel === undefined
      ? DEFAULT_VOICE_STT_MODEL
      : assertCleanString(options.sttModel, 'createVoiceSession', 'sttModel')
    const ttsModel = options.ttsModel === undefined
      ? DEFAULT_KOKORO_MODEL
      : assertCleanString(options.ttsModel, 'createVoiceSession', 'ttsModel')
    const voice = options.voice === undefined
      ? DEFAULT_KOKORO_VOICE
      : assertCleanString(options.voice, 'createVoiceSession', 'voice')

    this.vad = new VADStream({ sampleRate })
    this.sampleRate = this.vad.sampleRate
    this.sttModel = sttModel
    this.ttsModel = ttsModel
    this.voice = voice
  }

  get disposed () {
    return this.#disposed
  }

  pushAudio (chunk) {
    if (this.#disposed) {
      throw new Error('VoiceSession.pushAudio() called on a disposed session')
    }
    return this.vad.process(chunk)
  }

  async speak (text, options = {}) {
    if (this.#disposed) {
      throw new Error('VoiceSession.speak() called on a disposed session')
    }
    assertCleanString(text, 'VoiceSession.speak', 'text')
    assertPlainObject(options, 'VoiceSession.speak')

    const err = new Error('mlx-voice: duplex voice synthesis lands in v0.1.0 (Phase 3)')
    err.code = ERR_MLX_VOICE_NOT_IMPLEMENTED
    throw err
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    this.vad.dispose()
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}

export function createVoiceSession (options = {}) {
  return new VoiceSession(options)
}
