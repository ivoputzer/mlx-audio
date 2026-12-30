import os from 'node:os'
import path from 'node:path'
import { ERR_CODES, MLXError } from 'mlx-core'

export function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

export function ensurePlainOptions (options, fnName) {
  if (options === undefined) return {}
  if (!isPlainObject(options)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() options must be a plain object`
    )
  }
  return options
}

export function assertSafePath (filePath, fnName, label = 'filePath') {
  if (typeof filePath !== 'string' || filePath.length === 0 || filePath.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-empty string without NUL bytes`
    )
  }
  if (filePath === '~') return os.homedir()
  if (filePath.startsWith('~/')) {
    return path.join(os.homedir(), filePath.slice(2))
  }
  return path.resolve(filePath)
}

export function assertPositiveInt (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a positive integer, received ${String(value)}`
    )
  }
  return value
}

export function assertNonNegativeInt (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-negative integer, received ${String(value)}`
    )
  }
  return value
}

export function assertFiniteNumber (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a finite number, received ${String(value)}`
    )
  }
  return value
}

export function assertBoolean (value, fnName, label) {
  if (typeof value !== 'boolean') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a boolean, received ${String(value)}`
    )
  }
  return value
}

export function assertFloat32Samples (samples, fnName, label = 'samples') {
  if (!(samples instanceof Float32Array)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a Float32Array`
    )
  }
  return samples
}
