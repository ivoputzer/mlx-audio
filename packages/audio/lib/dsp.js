import { ERR_CODES, MLXError } from 'mlx-core'
import {
  assertFiniteNumber,
  assertFloat32Samples,
  assertNonNegativeInt,
  assertPositiveInt,
  ensurePlainOptions
} from './_internal.js'

const KAISER_BETA = 6.0

function besselI0 (x) {
  let sum = 1.0
  let term = 1.0
  const halfSq = 0.25 * x * x
  for (let k = 1; k <= 20; k++) {
    term *= halfSq / (k * k)
    sum += term
    if (term < 1e-12 * sum) break
  }
  return sum
}

const INV_I0_BETA = 1.0 / besselI0(KAISER_BETA)

export function toMono (samples, channels = 1) {
  assertFloat32Samples(samples, 'toMono')
  assertPositiveInt(channels, 'toMono', 'channels')
  if (samples.length % channels !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `toMono() samples.length (${samples.length}) must be divisible by channels (${channels})`
    )
  }
  if (channels === 1) {
    return new Float32Array(samples)
  }
  const numFrames = samples.length / channels
  const out = new Float32Array(numFrames)
  const invCh = 1 / channels
  for (let f = 0; f < numFrames; f++) {
    let acc = 0
    const base = f * channels
    for (let c = 0; c < channels; c++) {
      acc += samples[base + c]
    }
    out[f] = acc * invCh
  }
  return out
}

export function padOrTrim (samples, length) {
  assertFloat32Samples(samples, 'padOrTrim')
  assertNonNegativeInt(length, 'padOrTrim', 'length')
  if (samples.length === length) {
    return new Float32Array(samples)
  }
  if (samples.length > length) {
    return samples.slice(0, length)
  }
  const out = new Float32Array(length)
  out.set(samples, 0)
  return out
}

export function rmsDb (samples) {
  assertFloat32Samples(samples, 'rmsDb')
  if (samples.length === 0) {
    return -Infinity
  }
  let sumSq = 0
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]
    sumSq += s * s
  }
  const rms = Math.sqrt(sumSq / samples.length)
  return rms === 0 ? -Infinity : 20 * Math.log10(rms)
}

export function peakNormalize (samples, options = {}) {
  assertFloat32Samples(samples, 'peakNormalize')
  const opts = ensurePlainOptions(options, 'peakNormalize')
  const targetDb = opts.targetDb === undefined
    ? -1.0
    : assertFiniteNumber(opts.targetDb, 'peakNormalize', 'targetDb')

  let maxAbs = 0
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i])
    if (a > maxAbs) maxAbs = a
  }
  if (samples.length === 0 || maxAbs === 0) {
    return new Float32Array(samples.length)
  }

  const gain = Math.pow(10, targetDb / 20) / maxAbs
  const out = new Float32Array(samples.length)
  for (let i = 0; i < samples.length; i++) {
    out[i] = samples[i] * gain
  }
  return out
}

export function resample (samples, fromRate, toRate, options = {}) {
  assertFloat32Samples(samples, 'resample')
  assertPositiveInt(fromRate, 'resample', 'fromRate')
  assertPositiveInt(toRate, 'resample', 'toRate')
  const opts = ensurePlainOptions(options, 'resample')
  const taps = opts.taps === undefined
    ? 32
    : assertPositiveInt(opts.taps, 'resample', 'taps')
  if (taps < 2) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `resample() taps must be >= 2, received ${taps}`
    )
  }

  const inLen = samples.length
  if (inLen === 0 || fromRate === toRate) {
    return new Float32Array(samples)
  }

  const outLen = Math.round((inLen * toRate) / fromRate)
  if (outLen === 0) {
    return new Float32Array(0)
  }

  const out = new Float32Array(outLen)
  const ratio = fromRate / toRate
  const cutoff = toRate < fromRate ? (toRate / fromRate) : 1.0
  const halfTaps = taps * 0.5
  const radius = halfTaps / cutoff
  const invRadius = 1.0 / radius
  const lastIdx = inLen - 1

  for (let n = 0; n < outLen; n++) {
    const srcPos = n * ratio
    const kStart = Math.ceil(srcPos - radius)
    const kEnd = Math.floor(srcPos + radius)
    let acc = 0
    let weightSum = 0

    for (let k = kStart; k <= kEnd; k++) {
      const delta = srcPos - k
      const normDist = delta * invRadius
      const radArg = 1.0 - normDist * normDist
      const win = radArg <= 0 ? 0 : besselI0(KAISER_BETA * Math.sqrt(radArg)) * INV_I0_BETA
      const x = delta * cutoff
      const sinc = Math.abs(x) < 1e-9 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x)
      const w = sinc * win * cutoff
      weightSum += w
      const idx = k < 0 ? 0 : (k > lastIdx ? lastIdx : k)
      acc += samples[idx] * w
    }

    out[n] = acc / weightSum
  }

  return out
}
