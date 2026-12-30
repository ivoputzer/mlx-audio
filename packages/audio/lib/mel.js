import {
  ERR_CODES,
  MLXError,
  add,
  array,
  div,
  isMLXArray,
  matmul,
  max,
  maximum,
  mul,
  log,
  pad,
  slice,
  sub,
  tidy
} from 'mlx-core'
import { stftMagnitude } from 'mlx-core/fft'
import {
  assertFiniteNumber,
  assertNonNegativeInt,
  assertPositiveInt,
  ensurePlainOptions
} from './_internal.js'

const F_SP = 200.0 / 3.0
const MIN_LOG_HZ = 1000.0
const MIN_LOG_MEL = MIN_LOG_HZ / F_SP
const LOGSTEP = Math.log(6.4) / 27.0
const INV_LN10 = 1.0 / Math.LN10
const MAX_FILTER_CACHE_ENTRIES = 16

const filterTableCache = new Map()

function hzToSlaneyMel (hz) {
  if (hz < MIN_LOG_HZ) {
    return hz / F_SP
  }
  return MIN_LOG_MEL + Math.log(hz / MIN_LOG_HZ) / LOGSTEP
}

function slaneyMelToHz (mel) {
  if (mel < MIN_LOG_MEL) {
    return F_SP * mel
  }
  return MIN_LOG_HZ * Math.exp(LOGSTEP * (mel - MIN_LOG_MEL))
}

function buildSlaneyMelTable (sampleRate, nFft, nMels, fMin, fMax) {
  const key = `${sampleRate}:${nFft}:${nMels}:${fMin}:${fMax}`
  const cached = filterTableCache.get(key)
  if (cached !== undefined) {
    return cached
  }

  const nFreqs = Math.floor(nFft / 2) + 1
  const fftFreqs = new Float64Array(nFreqs)
  const halfRate = sampleRate * 0.5
  const freqDenom = nFreqs > 1 ? (nFreqs - 1) : 1
  for (let k = 0; k < nFreqs; k++) {
    fftFreqs[k] = (k * halfRate) / freqDenom
  }

  const minMel = hzToSlaneyMel(fMin)
  const maxMel = hzToSlaneyMel(fMax)
  const melPoints = new Float64Array(nMels + 2)
  const melStep = (maxMel - minMel) / (nMels + 1)
  for (let m = 0; m < nMels + 2; m++) {
    melPoints[m] = slaneyMelToHz(minMel + m * melStep)
  }

  const fdiff = new Float64Array(nMels + 1)
  for (let m = 0; m < nMels + 1; m++) {
    fdiff[m] = melPoints[m + 1] - melPoints[m]
  }

  // Layout: [nFreqs, nMels] row-major so magnitudes [nFrames, nFreqs] @ filters -> [nFrames, nMels]
  const weights = new Float32Array(nFreqs * nMels)
  for (let m = 0; m < nMels; m++) {
    const fLeft = melPoints[m]
    const fRight = melPoints[m + 2]
    const dLeft = fdiff[m]
    const dRight = fdiff[m + 1]
    const enorm = 2.0 / (fRight - fLeft)

    for (let k = 0; k < nFreqs; k++) {
      const lower = (fftFreqs[k] - fLeft) / dLeft
      const upper = (fRight - fftFreqs[k]) / dRight
      const ramp = Math.min(lower, upper)
      if (ramp > 0) {
        weights[k * nMels + m] = ramp * enorm
      }
    }
  }

  if (filterTableCache.size >= MAX_FILTER_CACHE_ENTRIES) {
    const oldestKey = filterTableCache.keys().next().value
    filterTableCache.delete(oldestKey)
  }
  filterTableCache.set(key, weights)
  return weights
}

export function clearMelFilterCache () {
  filterTableCache.clear()
}

export function melFilters (sampleRate = 16000, nFft = 400, nMels = 80, options = {}) {
  assertPositiveInt(sampleRate, 'melFilters', 'sampleRate')
  assertPositiveInt(nFft, 'melFilters', 'nFft')
  assertPositiveInt(nMels, 'melFilters', 'nMels')
  const opts = ensurePlainOptions(options, 'melFilters')

  const nyquist = sampleRate * 0.5
  const fMin = opts.fMin === undefined
    ? 0
    : assertFiniteNumber(opts.fMin, 'melFilters', 'fMin')
  const fMax = opts.fMax === undefined
    ? nyquist
    : assertFiniteNumber(opts.fMax, 'melFilters', 'fMax')

  if (fMin < 0 || fMax <= fMin || fMax > nyquist) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `melFilters() requires 0 <= fMin (${fMin}) < fMax (${fMax}) <= sampleRate / 2 (${nyquist})`
    )
  }

  const nFreqs = Math.floor(nFft / 2) + 1
  const table = buildSlaneyMelTable(sampleRate, nFft, nMels, fMin, fMax)
  return array(table, [nFreqs, nMels], { dtype: 'float32' })
}

export function logMelSpectrogram (audio, options = {}) {
  const isTensor = isMLXArray(audio)
  const isFloat32 = audio instanceof Float32Array
  if (!isTensor && !isFloat32) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'logMelSpectrogram() expects a 1D Float32Array or 1D MLXArray waveform'
    )
  }
  if (isTensor) {
    audio.assertAvailable()
    if (audio.ndim !== 1) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `logMelSpectrogram() expects a 1D audio tensor, got [${audio.shape.join(', ')}]`
      )
    }
  }

  const rawLen = isTensor ? audio.shape[0] : audio.length
  if (rawLen < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'logMelSpectrogram() audio waveform must contain at least 1 sample'
    )
  }

  const opts = ensurePlainOptions(options, 'logMelSpectrogram')
  const nMels = opts.nMels === undefined
    ? 80
    : assertPositiveInt(opts.nMels, 'logMelSpectrogram', 'nMels')
  const nFft = opts.nFft === undefined
    ? 400
    : assertPositiveInt(opts.nFft, 'logMelSpectrogram', 'nFft')
  const hopLength = opts.hopLength === undefined
    ? 160
    : assertPositiveInt(opts.hopLength, 'logMelSpectrogram', 'hopLength')
  const padding = opts.padding === undefined
    ? 0
    : assertNonNegativeInt(opts.padding, 'logMelSpectrogram', 'padding')
  const sampleRate = opts.sampleRate === undefined
    ? 16000
    : assertPositiveInt(opts.sampleRate, 'logMelSpectrogram', 'sampleRate')

  const filterOpts = {}
  if (opts.fMin !== undefined) filterOpts.fMin = opts.fMin
  if (opts.fMax !== undefined) filterOpts.fMax = opts.fMax

  // Validate filterbank arguments upfront before building GPU graph
  const nFreqs = Math.floor(nFft / 2) + 1
  const nyquist = sampleRate * 0.5
  const fMin = filterOpts.fMin === undefined
    ? 0
    : assertFiniteNumber(filterOpts.fMin, 'logMelSpectrogram', 'fMin')
  const fMax = filterOpts.fMax === undefined
    ? nyquist
    : assertFiniteNumber(filterOpts.fMax, 'logMelSpectrogram', 'fMax')
  if (fMin < 0 || fMax <= fMin || fMax > nyquist) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `logMelSpectrogram() requires 0 <= fMin (${fMin}) < fMax (${fMax}) <= sampleRate / 2 (${nyquist})`
    )
  }

  const filterTable = buildSlaneyMelTable(sampleRate, nFft, nMels, fMin, fMax)
  const minReflectLen = Math.floor(nFft / 2) + 1

  return tidy(() => {
    let x = isTensor
      ? (audio.dtype === 'float32' ? audio : audio.astype('float32'))
      : array(audio, [audio.length], { dtype: 'float32' })

    if (padding > 0) {
      x = pad(x, [[0, padding]], { mode: 'constant', value: 0 })
    }
    if (x.shape[0] < minReflectLen) {
      x = pad(x, [[0, minReflectLen - x.shape[0]]], { mode: 'constant', value: 0 })
    }

    const powerSpec = stftMagnitude(x, {
      nFft,
      hopLength,
      center: true,
      padMode: 'reflect',
      power: true
    })

    const totalFrames = powerSpec.shape[0]
    const trimmedSpec = totalFrames > 1
      ? slice(powerSpec, [0, 0], [totalFrames - 1, nFreqs])
      : powerSpec

    const filters = array(filterTable, [nFreqs, nMels], { dtype: 'float32' })
    const melSpec = matmul(trimmedSpec, filters)
    const logSpec = mul(log(maximum(melSpec, 1e-10)), INV_LN10)
    const dynamicFloor = sub(max(logSpec), 8.0)
    const clamped = maximum(logSpec, dynamicFloor)
    return div(add(clamped, 4.0), 4.0)
  })
}
