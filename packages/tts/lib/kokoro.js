import { ERR_CODES, MLXError } from 'mlx-core'

export const DEFAULT_KOKORO_MODEL = 'mlx-community/Kokoro-82M-bf16'
export const DEFAULT_KOKORO_VOICE = 'af_heart'
export const KOKORO_SAMPLE_RATE = 24000
export const ERR_MLX_TTS_NOT_IMPLEMENTED = 'ERR_MLX_TTS_NOT_IMPLEMENTED'

function assertPlainOptions (options, fnName) {
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  const proto = Object.getPrototypeOf(options)
  if (proto !== Object.prototype && proto !== null) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
}

function assertNonEmptyString (value, fnName, label) {
  if (typeof value !== 'string' || value.trim().length === 0 || value.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-empty string without NUL bytes`
    )
  }
}

function createPhase2Error () {
  const err = new Error('mlx-tts: Kokoro-82M neural synthesis lands in v0.1.0 (Phase 2)')
  err.code = ERR_MLX_TTS_NOT_IMPLEMENTED
  return err
}

export async function loadKokoro (modelPathOrId = DEFAULT_KOKORO_MODEL, options = {}) {
  assertNonEmptyString(modelPathOrId, 'loadKokoro', 'modelPathOrId')
  assertPlainOptions(options, 'loadKokoro')
  throw createPhase2Error()
}

export async function synthesizeKokoro (text, options = {}) {
  assertNonEmptyString(text, 'synthesizeKokoro', 'text')
  assertPlainOptions(options, 'synthesizeKokoro')
  throw createPhase2Error()
}

export async function synthesize (text, options = {}) {
  return synthesizeKokoro(text, options)
}
