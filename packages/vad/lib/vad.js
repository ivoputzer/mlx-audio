import {
  ERR_CODES,
  MLXError,
  add,
  array,
  div,
  mean,
  mul,
  slice,
  square,
  sum,
  tidy
} from 'mlx-core'
import { hannWindow, rfftMagnitude } from 'mlx-core/fft'

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function parseVadOptions (options, fnName) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  const opts = options

  const sampleRate = opts.sampleRate === undefined ? 16000 : opts.sampleRate
  if (typeof sampleRate !== 'number' || !Number.isInteger(sampleRate) || sampleRate < 1000) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() sampleRate must be an integer >= 1000, received ${String(sampleRate)}`
    )
  }

  const frameMs = opts.frameMs === undefined ? 20 : opts.frameMs
  if (typeof frameMs !== 'number' || !Number.isFinite(frameMs) || frameMs <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() frameMs must be a positive finite number, received ${String(frameMs)}`
    )
  }

  const energyThresholdDb = opts.energyThresholdDb === undefined ? -42 : opts.energyThresholdDb
  if (typeof energyThresholdDb !== 'number' || !Number.isFinite(energyThresholdDb)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() energyThresholdDb must be a finite number, received ${String(energyThresholdDb)}`
    )
  }

  const speechBandRatio = opts.speechBandRatio === undefined ? 0.35 : opts.speechBandRatio
  if (typeof speechBandRatio !== 'number' || !Number.isFinite(speechBandRatio) || speechBandRatio < 0 || speechBandRatio > 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() speechBandRatio must be a finite number in [0, 1], received ${String(speechBandRatio)}`
    )
  }

  const minSpeechMs = opts.minSpeechMs === undefined ? 200 : opts.minSpeechMs
  if (typeof minSpeechMs !== 'number' || !Number.isFinite(minSpeechMs) || minSpeechMs < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() minSpeechMs must be a non-negative finite number, received ${String(minSpeechMs)}`
    )
  }

  const minSilenceMs = opts.minSilenceMs === undefined ? 250 : opts.minSilenceMs
  if (typeof minSilenceMs !== 'number' || !Number.isFinite(minSilenceMs) || minSilenceMs < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() minSilenceMs must be a non-negative finite number, received ${String(minSilenceMs)}`
    )
  }

  const speechPadMs = opts.speechPadMs === undefined ? 120 : opts.speechPadMs
  if (typeof speechPadMs !== 'number' || !Number.isFinite(speechPadMs) || speechPadMs < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() speechPadMs must be a non-negative finite number, received ${String(speechPadMs)}`
    )
  }

  const frameSamples = Math.max(4, Math.round((sampleRate * frameMs) / 1000))
  const minSpeechSamples = Math.round((sampleRate * minSpeechMs) / 1000)
  const minSilenceFrames = Math.max(1, Math.round((sampleRate * minSilenceMs) / (1000 * frameSamples)))
  const padSamples = Math.round((sampleRate * speechPadMs) / 1000)

  return {
    sampleRate,
    frameMs,
    energyThresholdDb,
    speechBandRatio,
    minSpeechMs,
    minSilenceMs,
    speechPadMs,
    frameSamples,
    minSpeechSamples,
    minSilenceFrames,
    padSamples
  }
}

function assertSamples (samples, fnName) {
  if (!(samples instanceof Float32Array)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() samples must be a Float32Array`)
  }
}

function computeFrameFeaturesGpu (framedBuffer, numFrames, frameSamples, sampleRate) {
  const nFreqs = Math.floor(frameSamples / 2) + 1
  const binLow = Math.max(1, Math.floor((100 * frameSamples) / sampleRate))
  const maxSpeechHz = Math.min(4000, sampleRate * 0.5)
  const binHigh = Math.min(
    nFreqs,
    Math.max(binLow + 1, Math.ceil((maxSpeechHz * frameSamples) / sampleRate) + 1)
  )

  return tidy(() => {
    const frames = array(framedBuffer, [numFrames, frameSamples], { dtype: 'float32' })
    const meanSq = mean(square(frames), { axis: -1 })
    const win = hannWindow(frameSamples, { periodic: true, dtype: 'float32' })
    const power = rfftMagnitude(mul(frames, win), { power: true })
    const nonDcPower = sum(slice(power, [0, 1], [numFrames, nFreqs]), { axis: -1 })
    const speechPower = sum(slice(power, [0, binLow], [numFrames, binHigh]), { axis: -1 })
    const ratios = div(speechPower, add(nonDcPower, 1e-12))
    return {
      meanSq: meanSq.toFloat32Array(),
      ratios: ratios.toFloat32Array()
    }
  })
}

function meanSqToDb (msq) {
  return msq <= 1e-20 ? -200 : 10 * Math.log10(msq)
}

export function detectSpeechSegments (samples, options = {}) {
  assertSamples(samples, 'detectSpeechSegments')
  const cfg = parseVadOptions(options, 'detectSpeechSegments')

  const totalSamples = samples.length
  if (totalSamples === 0) {
    return []
  }

  const { frameSamples, sampleRate, energyThresholdDb, speechBandRatio, minSpeechSamples, minSilenceFrames, padSamples } = cfg
  const numFrames = Math.ceil(totalSamples / frameSamples)
  const paddedLen = numFrames * frameSamples
  let framedBuffer = samples
  if (paddedLen !== totalSamples) {
    framedBuffer = new Float32Array(paddedLen)
    framedBuffer.set(samples, 0)
  }

  const { meanSq, ratios } = computeFrameFeaturesGpu(framedBuffer, numFrames, frameSamples, sampleRate)
  const sustainDb = energyThresholdDb - 4.0
  const sustainRatio = speechBandRatio * 0.75

  const rawSegments = []
  let inSpeech = false
  let segStartFrame = 0
  let lastActiveFrame = 0
  let silenceCount = 0

  for (let f = 0; f < numFrames; f++) {
    const db = meanSqToDb(meanSq[f])
    const ratio = ratios[f]

    if (!inSpeech) {
      if (db >= energyThresholdDb && ratio >= speechBandRatio) {
        inSpeech = true
        segStartFrame = f
        lastActiveFrame = f
        silenceCount = 0
      }
    } else if (db >= sustainDb && ratio >= sustainRatio) {
      lastActiveFrame = f
      silenceCount = 0
    } else {
      silenceCount++
      if (silenceCount >= minSilenceFrames) {
        const startSample = segStartFrame * frameSamples
        const endSample = Math.min(totalSamples, (lastActiveFrame + 1) * frameSamples)
        if (endSample - startSample >= minSpeechSamples) {
          rawSegments.push({ startSample, endSample })
        }
        inSpeech = false
        silenceCount = 0
      }
    }
  }

  if (inSpeech) {
    const startSample = segStartFrame * frameSamples
    const endSample = Math.min(totalSamples, (lastActiveFrame + 1) * frameSamples)
    if (endSample - startSample >= minSpeechSamples) {
      rawSegments.push({ startSample, endSample })
    }
  }

  if (rawSegments.length === 0) {
    return []
  }

  const merged = []
  for (let i = 0; i < rawSegments.length; i++) {
    const startSample = Math.max(0, rawSegments[i].startSample - padSamples)
    const endSample = Math.min(totalSamples, rawSegments[i].endSample + padSamples)
    const prev = merged.length > 0 ? merged[merged.length - 1] : null
    if (prev !== null && startSample <= prev.endSample) {
      if (endSample > prev.endSample) {
        prev.endSample = endSample
      }
    } else {
      merged.push({ startSample, endSample })
    }
  }

  return merged.map(seg => ({
    startSample: seg.startSample,
    endSample: seg.endSample,
    startSec: seg.startSample / sampleRate,
    endSec: seg.endSample / sampleRate
  }))
}

function findMinEnergyValley (samples, windowStart, windowEnd, frameSamples) {
  let bestSample = windowEnd
  let bestEnergy = Infinity
  for (let pos = windowStart; pos + frameSamples <= windowEnd; pos += frameSamples) {
    let energy = 0
    for (let i = 0; i < frameSamples; i++) {
      const s = samples[pos + i]
      energy += s * s
    }
    if (energy <= bestEnergy) {
      bestEnergy = energy
      bestSample = pos + Math.floor(frameSamples / 2)
    }
  }
  return bestSample
}

export function chunkAudioForStt (samples, options = {}) {
  assertSamples(samples, 'chunkAudioForStt')
  const cfg = parseVadOptions(options, 'chunkAudioForStt')

  const maxChunkSec = options.maxChunkSec === undefined ? 30 : options.maxChunkSec
  if (typeof maxChunkSec !== 'number' || !Number.isFinite(maxChunkSec) || maxChunkSec <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `chunkAudioForStt() maxChunkSec must be a positive finite number, received ${String(maxChunkSec)}`
    )
  }

  const minChunkSec = options.minChunkSec === undefined
    ? Math.min(1.0, maxChunkSec)
    : options.minChunkSec
  if (typeof minChunkSec !== 'number' || !Number.isFinite(minChunkSec) || minChunkSec < 0 || minChunkSec > maxChunkSec) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `chunkAudioForStt() minChunkSec must satisfy 0 <= minChunkSec <= maxChunkSec (${maxChunkSec}), received ${String(minChunkSec)}`
    )
  }

  const segments = detectSpeechSegments(samples, options)
  if (segments.length === 0) {
    return []
  }

  const { sampleRate, frameSamples } = cfg
  const maxChunkSamples = Math.max(frameSamples * 2, Math.round(maxChunkSec * sampleRate))
  const minChunkSamples = Math.min(maxChunkSamples, Math.round(minChunkSec * sampleRate))

  // 1. Split any continuous >maxChunkSec speech segment at local minimum-energy frame valleys
  const boundedSegments = []
  for (let i = 0; i < segments.length; i++) {
    let cursor = segments[i].startSample
    const segEnd = segments[i].endSample

    while (segEnd - cursor > maxChunkSamples) {
      const hardEnd = cursor + maxChunkSamples
      const searchStart = cursor + Math.max(
        minChunkSamples,
        Math.min(maxChunkSamples - frameSamples, Math.floor(maxChunkSamples * 0.7))
      )
      const splitAt = findMinEnergyValley(samples, searchStart, hardEnd, frameSamples)
      boundedSegments.push({ startSample: cursor, endSample: splitAt })
      cursor = splitAt
    }

    boundedSegments.push({ startSample: cursor, endSample: segEnd })
  }

  // 2. Coalesce adjacent speech islands up to maxChunkSamples
  const coalesced = [boundedSegments[0]]
  for (let i = 1; i < boundedSegments.length; i++) {
    const cur = coalesced[coalesced.length - 1]
    const next = boundedSegments[i]
    if (next.endSample - cur.startSample <= maxChunkSamples) {
      cur.endSample = next.endSample
    } else {
      coalesced.push({ startSample: next.startSample, endSample: next.endSample })
    }
  }

  return coalesced.map(win => ({
    samples: samples.slice(win.startSample, win.endSample),
    startSample: win.startSample,
    endSample: win.endSample,
    startSec: win.startSample / sampleRate,
    endSec: win.endSample / sampleRate,
    durationSec: (win.endSample - win.startSample) / sampleRate
  }))
}

export class VADStream {
  #cfg
  #carry
  #carryLen = 0
  #totalFrames = 0
  #totalSamples = 0
  #inSpeech = false
  #segStartFrame = 0
  #lastActiveFrame = 0
  #silenceCount = 0
  #lastEmittedEnd = 0
  #disposed = false

  constructor (options = {}) {
    this.#cfg = parseVadOptions(options, 'VADStream')
    this.#carry = new Float32Array(this.#cfg.frameSamples)
  }

  get sampleRate () {
    return this.#cfg.sampleRate
  }

  get frameSamples () {
    return this.#cfg.frameSamples
  }

  get totalSamplesProcessed () {
    return this.#totalSamples
  }

  get disposed () {
    return this.#disposed
  }

  #assertLive (methodName) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `VADStream.${methodName}() called on a disposed stream`)
    }
  }

  #stepFrames (framedBuf, numFrames, maxEndSample) {
    const {
      frameSamples,
      sampleRate,
      energyThresholdDb,
      speechBandRatio,
      minSpeechSamples,
      minSilenceFrames,
      padSamples
    } = this.#cfg
    const sustainDb = energyThresholdDb - 4.0
    const sustainRatio = speechBandRatio * 0.75
    const { meanSq, ratios } = computeFrameFeaturesGpu(framedBuf, numFrames, frameSamples, sampleRate)
    const emitted = []

    for (let i = 0; i < numFrames; i++) {
      const globalFrame = this.#totalFrames++
      const db = meanSqToDb(meanSq[i])
      const ratio = ratios[i]

      if (!this.#inSpeech) {
        if (db >= energyThresholdDb && ratio >= speechBandRatio) {
          this.#inSpeech = true
          this.#segStartFrame = globalFrame
          this.#lastActiveFrame = globalFrame
          this.#silenceCount = 0
        }
      } else if (db >= sustainDb && ratio >= sustainRatio) {
        this.#lastActiveFrame = globalFrame
        this.#silenceCount = 0
      } else {
        this.#silenceCount++
        if (this.#silenceCount >= minSilenceFrames) {
          const rawStart = this.#segStartFrame * frameSamples
          const rawEnd = Math.min(maxEndSample, (this.#lastActiveFrame + 1) * frameSamples)
          if (rawEnd - rawStart >= minSpeechSamples) {
            const startSample = Math.max(this.#lastEmittedEnd, rawStart - padSamples)
            const endSample = Math.min(maxEndSample, rawEnd + padSamples)
            this.#lastEmittedEnd = endSample
            emitted.push({
              startSample,
              endSample,
              startSec: startSample / sampleRate,
              endSec: endSample / sampleRate
            })
          }
          this.#inSpeech = false
          this.#silenceCount = 0
        }
      }
    }

    return emitted
  }

  process (chunk) {
    this.#assertLive('process')
    assertSamples(chunk, 'VADStream.process')
    if (chunk.length === 0) {
      return []
    }

    this.#totalSamples += chunk.length
    const frameSamples = this.#cfg.frameSamples
    const available = this.#carryLen + chunk.length
    const numFrames = Math.floor(available / frameSamples)

    if (numFrames === 0) {
      this.#carry.set(chunk, this.#carryLen)
      this.#carryLen = available
      return []
    }

    const consumeTotal = numFrames * frameSamples
    const framedBuf = new Float32Array(consumeTotal)
    if (this.#carryLen > 0) {
      framedBuf.set(this.#carry.subarray(0, this.#carryLen), 0)
    }
    const fromChunk = consumeTotal - this.#carryLen
    framedBuf.set(chunk.subarray(0, fromChunk), this.#carryLen)

    const rem = chunk.length - fromChunk
    if (rem > 0) {
      this.#carry.set(chunk.subarray(fromChunk), 0)
    }
    this.#carryLen = rem

    const maxEndSample = this.#totalSamples - this.#carryLen
    return this.#stepFrames(framedBuf, numFrames, maxEndSample)
  }

  flush () {
    this.#assertLive('flush')
    const { frameSamples, sampleRate, minSpeechSamples, padSamples } = this.#cfg
    const emitted = []

    if (this.#carryLen > 0) {
      const paddedFrame = new Float32Array(frameSamples)
      paddedFrame.set(this.#carry.subarray(0, this.#carryLen), 0)
      this.#carryLen = 0
      emitted.push(...this.#stepFrames(paddedFrame, 1, this.#totalSamples))
    }

    if (this.#inSpeech) {
      const rawStart = this.#segStartFrame * frameSamples
      const rawEnd = Math.min(this.#totalSamples, (this.#lastActiveFrame + 1) * frameSamples)
      if (rawEnd - rawStart >= minSpeechSamples) {
        const startSample = Math.max(this.#lastEmittedEnd, rawStart - padSamples)
        const endSample = Math.min(this.#totalSamples, rawEnd + padSamples)
        this.#lastEmittedEnd = endSample
        emitted.push({
          startSample,
          endSample,
          startSec: startSample / sampleRate,
          endSec: endSample / sampleRate
        })
      }
      this.#inSpeech = false
      this.#silenceCount = 0
    }

    return emitted
  }

  reset () {
    this.#assertLive('reset')
    this.#carryLen = 0
    this.#totalFrames = 0
    this.#totalSamples = 0
    this.#inSpeech = false
    this.#segStartFrame = 0
    this.#lastActiveFrame = 0
    this.#silenceCount = 0
    this.#lastEmittedEnd = 0
    return this
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    this.#carry = null
    this.#carryLen = 0
    this.#inSpeech = false
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}
