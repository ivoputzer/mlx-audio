import { execFile as defaultExecFile, spawn as defaultSpawn } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { ERR_CODES, MLXError } from 'mlx-core'
import {
  assertBoolean,
  assertPositiveInt,
  assertSafePath,
  ensurePlainOptions
} from './_internal.js'
import { resample } from './dsp.js'
import { decodeWav, loadWav, saveWav } from './wav.js'

function createTempWavPath (prefix) {
  const nonce = crypto.randomBytes(6).toString('hex')
  return path.join(os.tmpdir(), `${prefix}-${process.pid}-${nonce}.wav`)
}

function resampleDecoded (samples, channels, fromRate, toRate, taps) {
  if (fromRate === toRate) {
    return samples
  }
  if (channels === 1) {
    return resample(samples, fromRate, toRate, { taps })
  }

  const numFrames = samples.length / channels
  const perChannel = new Array(channels)
  for (let c = 0; c < channels; c++) {
    const chBuf = new Float32Array(numFrames)
    for (let f = 0; f < numFrames; f++) {
      chBuf[f] = samples[f * channels + c]
    }
    perChannel[c] = resample(chBuf, fromRate, toRate, { taps })
  }

  const outFrames = perChannel[0].length
  const interleaved = new Float32Array(outFrames * channels)
  for (let f = 0; f < outFrames; f++) {
    const base = f * channels
    for (let c = 0; c < channels; c++) {
      interleaved[base + c] = perChannel[c][f]
    }
  }
  return interleaved
}

function validateOptionalSignal (signal, fnName) {
  if (signal === undefined || signal === null) {
    return null
  }
  if (typeof signal !== 'object' || typeof signal.aborted !== 'boolean' || typeof signal.addEventListener !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() signal must be an AbortSignal`)
  }
  return signal
}

function createProcessScopedSignal (userSignal) {
  const sigController = new AbortController()
  const onSigint = () => sigController.abort(new Error('Interrupted by SIGINT'))
  const onSigterm = () => sigController.abort(new Error('Terminated by SIGTERM'))
  process.once('SIGINT', onSigint)
  process.once('SIGTERM', onSigterm)
  const signal = userSignal !== null
    ? AbortSignal.any([userSignal, sigController.signal])
    : sigController.signal
  const detach = () => {
    process.removeListener('SIGINT', onSigint)
    process.removeListener('SIGTERM', onSigterm)
  }
  return { signal, detach }
}

function runAfconvert (execFileFn, srcPath, dstPath, sampleRate, signal) {
  const args = ['-f', 'WAVE', '-d', `LEF32@${sampleRate}`, srcPath, dstPath]
  const { promise, resolve, reject } = Promise.withResolvers()
  let settled = false
  let child = null

  const onAbort = () => {
    settled = true
    child?.kill?.('SIGTERM')
    reject(new MLXError(ERR_CODES.IO, 'loadAudio() afconvert aborted'))
  }

  signal.addEventListener('abort', onAbort, { once: true })

  child = execFileFn('/usr/bin/afconvert', args, { shell: false, windowsHide: true }, (err, _stdout, stderr) => {
    signal.removeEventListener('abort', onAbort)
    if (settled) return
    settled = true
    if (err) {
      const detail = typeof stderr === 'string' && stderr.trim().length > 0
        ? stderr.trim()
        : err.message
      reject(
        new MLXError(
          ERR_CODES.IO,
          `loadAudio() afconvert failed for "${srcPath}": ${detail}`,
          { cause: err }
        )
      )
      return
    }
    resolve()
  })

  return promise
}

export async function loadAudio (input, options = {}) {
  const opts = ensurePlainOptions(options, 'loadAudio')
  const sampleRate = opts.sampleRate === undefined
    ? 16000
    : assertPositiveInt(opts.sampleRate, 'loadAudio', 'sampleRate')
  const mono = opts.mono === undefined
    ? true
    : assertBoolean(opts.mono, 'loadAudio', 'mono')
  const taps = opts.taps === undefined
    ? 32
    : assertPositiveInt(opts.taps, 'loadAudio', 'taps')
  const userSignal = validateOptionalSignal(opts.signal, 'loadAudio')
  const execFileFn = opts.execFileImpl === undefined ? defaultExecFile : opts.execFileImpl

  if (typeof execFileFn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'loadAudio() execFileImpl must be a function')
  }
  if (userSignal?.aborted) {
    throw new MLXError(ERR_CODES.IO, 'loadAudio() aborted before start')
  }

  if (input instanceof Float32Array) {
    const inputSampleRate = opts.inputSampleRate === undefined
      ? sampleRate
      : assertPositiveInt(opts.inputSampleRate, 'loadAudio', 'inputSampleRate')
    const outSamples = inputSampleRate === sampleRate
      ? new Float32Array(input)
      : resample(input, inputSampleRate, sampleRate, { taps })
    return {
      samples: outSamples,
      sampleRate,
      channels: 1,
      bitDepth: 32,
      duration: outSamples.length / sampleRate
    }
  }

  if (input instanceof Uint8Array || input instanceof ArrayBuffer || ArrayBuffer.isView(input)) {
    const decoded = decodeWav(input, { mono })
    const outSamples = resampleDecoded(decoded.samples, decoded.channels, decoded.sampleRate, sampleRate, taps)
    const numFrames = outSamples.length / decoded.channels
    return {
      samples: outSamples,
      sampleRate,
      channels: decoded.channels,
      bitDepth: decoded.bitDepth,
      duration: numFrames / sampleRate
    }
  }

  const resolvedPath = assertSafePath(input, 'loadAudio', 'input')
  const ext = path.extname(resolvedPath).toLowerCase()

  if (ext === '.wav' || ext === '.wave') {
    const decoded = await loadWav(resolvedPath, { mono })
    const outSamples = resampleDecoded(decoded.samples, decoded.channels, decoded.sampleRate, sampleRate, taps)
    const numFrames = outSamples.length / decoded.channels
    return {
      samples: outSamples,
      sampleRate,
      channels: decoded.channels,
      bitDepth: decoded.bitDepth,
      duration: numFrames / sampleRate
    }
  }

  try {
    await fs.access(resolvedPath)
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadAudio() cannot access "${resolvedPath}": ${err.message}`,
      { cause: err }
    )
  }

  const tmpWavPath = createTempWavPath('mlx-audio-decode')
  const { signal: procSignal, detach } = createProcessScopedSignal(userSignal)
  try {
    await runAfconvert(execFileFn, resolvedPath, tmpWavPath, sampleRate, procSignal)
    const decoded = await loadWav(tmpWavPath, { mono })
    const outSamples = resampleDecoded(decoded.samples, decoded.channels, decoded.sampleRate, sampleRate, taps)
    const numFrames = outSamples.length / decoded.channels
    return {
      samples: outSamples,
      sampleRate,
      channels: decoded.channels,
      bitDepth: decoded.bitDepth,
      duration: numFrames / sampleRate
    }
  } finally {
    detach()
    await fs.rm(tmpWavPath, { force: true })
  }
}

export async function playAudio (input, options = {}) {
  const opts = ensurePlainOptions(options, 'playAudio')
  const sampleRate = opts.sampleRate === undefined
    ? 24000
    : assertPositiveInt(opts.sampleRate, 'playAudio', 'sampleRate')
  const channels = opts.channels === undefined
    ? 1
    : assertPositiveInt(opts.channels, 'playAudio', 'channels')
  const userSignal = validateOptionalSignal(opts.signal, 'playAudio')
  const spawnFn = opts.spawnImpl === undefined ? defaultSpawn : opts.spawnImpl

  if (typeof spawnFn !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'playAudio() spawnImpl must be a function')
  }

  let targetPath
  let tmpWavPath = null

  if (input instanceof Float32Array) {
    tmpWavPath = createTempWavPath('mlx-audio-play')
    targetPath = tmpWavPath
  } else {
    targetPath = assertSafePath(input, 'playAudio', 'input')
  }

  const { signal, detach } = createProcessScopedSignal(userSignal)
  try {
    if (signal.aborted) {
      throw new MLXError(ERR_CODES.IO, 'playAudio() playback aborted before start')
    }

    if (tmpWavPath !== null) {
      await saveWav(tmpWavPath, input, { sampleRate, channels, bitDepth: 16 })
      if (signal.aborted) {
        throw new MLXError(ERR_CODES.IO, 'playAudio() playback aborted')
      }
    }

    const { promise, resolve, reject } = Promise.withResolvers()
    let aborted = false
    const child = spawnFn('/usr/bin/afplay', [targetPath], {
      stdio: 'ignore',
      shell: false
    })

    const onAbort = () => {
      aborted = true
      child.kill('SIGTERM')
    }

    signal.addEventListener('abort', onAbort, { once: true })

    const cleanupListeners = () => {
      signal.removeEventListener('abort', onAbort)
    }

    child.once('error', err => {
      cleanupListeners()
      reject(
        new MLXError(
          ERR_CODES.IO,
          `playAudio() failed to launch afplay: ${err.message}`,
          { cause: err }
        )
      )
    })

    child.once('close', code => {
      cleanupListeners()
      if (aborted) {
        reject(new MLXError(ERR_CODES.IO, 'playAudio() playback aborted'))
        return
      }
      if (code !== 0) {
        reject(new MLXError(ERR_CODES.IO, `playAudio() afplay exited with status ${String(code)}`))
        return
      }
      resolve()
    })

    await promise
  } finally {
    detach()
    if (tmpWavPath !== null) {
      await fs.rm(tmpWavPath, { force: true })
    }
  }
}
