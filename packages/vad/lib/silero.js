import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import {
  ERR_CODES,
  MLXError,
  add,
  array,
  concat,
  contiguous,
  expandDims,
  isMLXArray,
  keep,
  matmul,
  mul,
  pad,
  relu,
  reshape,
  slice,
  split,
  sqrt,
  square,
  squeeze,
  tidy,
  transpose
} from 'mlx-core'
import { sigmoid, tanh } from 'mlx-core/fast'
import { Conv1d, Module, ModuleList } from 'mlx-nn'
import { loadWeights, resolveModelDir } from 'mlx-nn/io'

export const SILERO_SUPPORTED_SAMPLE_RATES = Object.freeze([8000, 16000])

const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function assertPositiveInt (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a positive integer, received ${String(value)}`
    )
  }
  return value
}

function defineSafe (obj, key, value) {
  Object.defineProperty(obj, key, {
    value,
    writable: true,
    enumerable: true,
    configurable: true
  })
}

function hasDangerousSegment (dotKey) {
  const parts = dotKey.split('.')
  for (let i = 0; i < parts.length; i++) {
    if (parts[i].length === 0 || DANGEROUS_KEYS.has(parts[i])) {
      return true
    }
  }
  return false
}

export function normalizeSileroConfig (rawConfig = {}) {
  if (!isPlainObject(rawConfig)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeSileroConfig() config must be a plain object')
  }

  const sampleRate = rawConfig.sample_rate ?? rawConfig.sampleRate ?? 16000
  if (sampleRate !== 16000 && sampleRate !== 8000) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeSileroConfig() sampleRate must be 16000 or 8000, received ${String(sampleRate)}`
    )
  }

  const is16k = sampleRate === 16000
  const windowSamples = is16k ? 512 : 256
  const contextSamples = is16k ? 64 : 32
  const nFft = is16k ? 256 : 128
  const hopLength = is16k ? 128 : 64

  const hiddenSize = assertPositiveInt(
    rawConfig.hidden_size ?? rawConfig.hiddenSize ?? 128,
    'normalizeSileroConfig',
    'hiddenSize'
  )

  const rawChannels = rawConfig.encoder_channels ?? rawConfig.encoderChannels ?? [128, 64, 64, hiddenSize]
  if (!Array.isArray(rawChannels) || rawChannels.length !== 4) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'normalizeSileroConfig() encoderChannels must be a 4-element integer array'
    )
  }
  const encoderChannels = rawChannels.map((c, idx) =>
    assertPositiveInt(c, 'normalizeSileroConfig', `encoderChannels[${idx}]`)
  )
  if (encoderChannels[3] !== hiddenSize) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeSileroConfig() encoderChannels[3] (${encoderChannels[3]}) must match hiddenSize (${hiddenSize})`
    )
  }

  return Object.freeze({
    model_type: 'silero_vad',
    sample_rate: sampleRate,
    window_samples: windowSamples,
    context_samples: contextSamples,
    n_fft: nFft,
    hop_length: hopLength,
    freq_bins: nFft / 2 + 1,
    hidden_size: hiddenSize,
    encoder_channels: Object.freeze(encoderChannels),
    encoder_strides: Object.freeze([1, 2, 2, 1])
  })
}

function buildDftFilterbankWeights (nFft, dtype) {
  const freqBins = nFft / 2 + 1
  const outChannels = freqBins * 2
  const data = new Float32Array(outChannels * nFft)

  for (let k = 0; k < freqBins; k++) {
    const cosOffset = k * nFft
    const sinOffset = (freqBins + k) * nFft
    for (let n = 0; n < nFft; n++) {
      const hann = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / nFft)
      const angle = (2 * Math.PI * k * n) / nFft
      data[cosOffset + n] = hann * Math.cos(angle)
      data[sinOffset + n] = -hann * Math.sin(angle)
    }
  }

  const w = array(data, [outChannels, nFft, 1], { dtype: 'float32' })
  return dtype === 'float32' ? w : tidy(() => w.astype(dtype))
}

export class SileroStftFrontend extends Module {
  constructor (nFft, hopLength, options = {}) {
    super()
    assertPositiveInt(nFft, 'SileroStftFrontend', 'nFft')
    assertPositiveInt(hopLength, 'SileroStftFrontend', 'hopLength')
    if (nFft % 2 !== 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'SileroStftFrontend() nFft must be an even integer')
    }
    const dtype = options.dtype ?? 'float32'
    const freqBins = nFft / 2 + 1
    const rightPad = nFft / 4

    this.conv = new Conv1d(1, freqBins * 2, nFft, {
      stride: hopLength,
      padding: 0,
      bias: false,
      dtype
    })
    const initBasis = buildDftFilterbankWeights(nFft, dtype)
    this.conv.update({ weight: initBasis }, { strict: true, disposeOld: true })

    Object.defineProperties(this, {
      nFft: { value: nFft, enumerable: false },
      hopLength: { value: hopLength, enumerable: false },
      freqBins: { value: freqBins, enumerable: false },
      rightPad: { value: rightPad, enumerable: false }
    })
  }

  forward (x) {
    return tidy(() => {
      // x is [B, context + window, 1]; right-pad so Conv1d yields 4 STFT frames
      const padded = pad(x, [[0, 0], [0, this.rightPad], [0, 0]])
      const spec = this.conv(padded)
      const [realPart, imagPart] = split(spec, 2, { axis: -1 })
      return sqrt(add(add(square(realPart), square(imagPart)), 1e-12))
    })
  }
}

export class SileroEncoderBlock extends Module {
  constructor (inChannels, outChannels, stride, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    this.conv = new Conv1d(inChannels, outChannels, 3, {
      stride,
      padding: 1,
      bias: true,
      dtype
    })
  }

  forward (x) {
    return tidy(() => relu(this.conv(x)))
  }
}

export class SileroLSTMCell extends Module {
  constructor (inputSize, hiddenSize, options = {}) {
    super()
    assertPositiveInt(inputSize, 'SileroLSTMCell', 'inputSize')
    assertPositiveInt(hiddenSize, 'SileroLSTMCell', 'hiddenSize')
    const dtype = options.dtype ?? 'float32'

    const projIh = new Conv1d(inputSize, 4 * hiddenSize, 1, { bias: true, dtype })
    const projHh = new Conv1d(hiddenSize, 4 * hiddenSize, 1, { bias: true, dtype })
    using ih = projIh
    using hh = projHh
    this.weight_ih = tidy(() => squeeze(ih.weight, 1))
    this.weight_hh = tidy(() => squeeze(hh.weight, 1))
    this.bias_ih = tidy(() => ih.bias.add(0))
    this.bias_hh = tidy(() => hh.bias.add(0))

    Object.defineProperties(this, {
      inputSize: { value: inputSize, enumerable: false },
      hiddenSize: { value: hiddenSize, enumerable: false }
    })
  }

  forward (x2d, state = null) {
    return tidy(() => {
      let gates = add(matmul(x2d, this.weight_ih.T), this.bias_ih)
      gates = add(gates, this.bias_hh)
      if (state !== null && state.h !== null) {
        gates = add(gates, matmul(state.h, this.weight_hh.T))
      }

      const [iGate, fGate, gGate, oGate] = split(gates, 4, { axis: -1 })
      const iAct = sigmoid(iGate)
      const gAct = tanh(gGate)
      const oAct = sigmoid(oGate)

      const nextC = (state !== null && state.c !== null)
        ? add(mul(sigmoid(fGate), state.c), mul(iAct, gAct))
        : mul(iAct, gAct)
      const nextH = mul(oAct, tanh(nextC))
      return [nextH, nextC]
    })
  }
}

export class SileroVAD extends Module {
  #h = null
  #c = null
  #context = null
  #batchSize = 0
  #disposed = false

  constructor (config = {}, options = {}) {
    super()
    const normCfg = normalizeSileroConfig(config)
    const dtype = options.dtype ?? 'float32'

    this.stft = new SileroStftFrontend(normCfg.n_fft, normCfg.hop_length, { dtype })

    const blocks = []
    let inCh = normCfg.freq_bins
    for (let i = 0; i < 4; i++) {
      const outCh = normCfg.encoder_channels[i]
      const stride = normCfg.encoder_strides[i]
      blocks.push(new SileroEncoderBlock(inCh, outCh, stride, { dtype }))
      inCh = outCh
    }
    this.encoder = new ModuleList(blocks)
    this.rnn = new SileroLSTMCell(normCfg.hidden_size, normCfg.hidden_size, { dtype })
    this.head = new Conv1d(normCfg.hidden_size, 1, 1, { bias: true, dtype })

    Object.defineProperties(this, {
      config: { value: normCfg, enumerable: false },
      sampleRate: { value: normCfg.sample_rate, enumerable: false },
      windowSamples: { value: normCfg.window_samples, enumerable: false },
      contextSamples: { value: normCfg.context_samples, enumerable: false },
      hiddenSize: { value: normCfg.hidden_size, enumerable: false }
    })
  }

  get disposed () {
    return this.#disposed
  }

  get hasState () {
    return this.#h !== null
  }

  #assertLive (methodName) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `SileroVAD.${methodName}() called on a disposed model`)
    }
  }

  resetState () {
    if (this.#h !== null && this.#h.available) this.#h.dispose()
    if (this.#c !== null && this.#c.available) this.#c.dispose()
    this.#h = null
    this.#c = null
    this.#context = null
    this.#batchSize = 0
    return this
  }

  forward (chunk) {
    this.#assertLive('forward')

    let was1d = false
    let batch = 1
    let chunkFloat32 = null

    if (chunk instanceof Float32Array) {
      if (chunk.length !== this.windowSamples) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `SileroVAD.forward() expected ${this.windowSamples} samples for ${this.sampleRate} Hz, got ${chunk.length}`
        )
      }
      was1d = true
      chunkFloat32 = chunk
    } else if (isMLXArray(chunk) && (chunk.ndim === 1 || chunk.ndim === 2)) {
      was1d = chunk.ndim === 1
      batch = was1d ? 1 : chunk.shape[0]
      const len = was1d ? chunk.shape[0] : chunk.shape[1]
      if (len !== this.windowSamples) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `SileroVAD.forward() expected window length ${this.windowSamples} for ${this.sampleRate} Hz, got ${len}`
        )
      }
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'SileroVAD.forward() expects a Float32Array or 1D/2D MLXArray window'
      )
    }

    if (this.#batchSize !== 0 && this.#batchSize !== batch) {
      this.resetState()
    }
    this.#batchSize = batch

    const ctxLen = this.contextSamples
    const winLen = this.windowSamples
    const prevH = this.#h
    const prevC = this.#c

    const [probOut, nextH, nextC] = tidy(() => {
      let xWithCtx
      if (chunkFloat32 !== null) {
        if (this.#context === null) {
          this.#context = new Float32Array(ctxLen)
        }
        const combined = new Float32Array(ctxLen + winLen)
        combined.set(this.#context, 0)
        combined.set(chunkFloat32, ctxLen)
        this.#context.set(chunkFloat32.subarray(winLen - ctxLen), 0)
        xWithCtx = array(combined, [1, ctxLen + winLen, 1], { dtype: 'float32' })
      } else {
        const x2d = was1d ? expandDims(chunk, 0) : chunk
        const x3d = expandDims(x2d.astype('float32'), -1)
        if (this.#context === null) {
          const zeroCtx = array(new Float32Array(batch * ctxLen), [batch, ctxLen, 1], { dtype: 'float32' })
          xWithCtx = concat([zeroCtx, x3d], { axis: 1 })
        } else {
          const prevCtx = array(this.#context, [batch, ctxLen, 1], { dtype: 'float32' })
          xWithCtx = concat([prevCtx, x3d], { axis: 1 })
        }
        const tailSlice = slice(x3d, [0, winLen - ctxLen, 0], [batch, winLen, 1])
        this.#context = tailSlice.toFloat32Array()
      }

      const targetDtype = this.stft.conv.weight.dtype
      if (xWithCtx.dtype !== targetDtype) {
        xWithCtx = xWithCtx.astype(targetDtype)
      }

      let feat = this.stft(xWithCtx)
      for (const block of this.encoder) {
        feat = block(feat)
      }
      // feat is [B, 1, hiddenSize] -> squeeze frame axis -> [B, hiddenSize]
      const feat2d = reshape(feat, [batch, this.hiddenSize])
      const [hNext, cNext] = this.rnn(feat2d, { h: prevH, c: prevC })
      const hAct = expandDims(relu(hNext), 1)
      const logits = reshape(this.head(hAct), was1d ? [1] : [batch, 1])
      const prob = sigmoid(logits)
      return [prob, keep(hNext), keep(cNext)]
    })

    if (prevH !== null && prevH.available) prevH.dispose()
    if (prevC !== null && prevC.available) prevC.dispose()
    this.#h = nextH
    this.#c = nextC

    return probOut
  }

  predict (chunk) {
    this.#assertLive('predict')
    if (!(chunk instanceof Float32Array)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'SileroVAD.predict() chunk must be a Float32Array')
    }
    return tidy(() => Number(this.forward(chunk).item()))
  }

  predictBatch (samples, options = {}) {
    this.#assertLive('predictBatch')
    if (!(samples instanceof Float32Array)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'SileroVAD.predictBatch() samples must be a Float32Array')
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'SileroVAD.predictBatch() options must be a plain object')
    }
    if (options.resetBefore === true) {
      this.resetState()
    }
    if (samples.length === 0) {
      return new Float32Array(0)
    }

    const win = this.windowSamples
    const numFrames = Math.ceil(samples.length / win)
    const probs = new Float32Array(numFrames)
    const tailBuf = new Float32Array(win)

    for (let i = 0; i < numFrames; i++) {
      const start = i * win
      const end = start + win
      if (end <= samples.length) {
        probs[i] = this.predict(samples.subarray(start, end))
      } else {
        tailBuf.fill(0)
        tailBuf.set(samples.subarray(start), 0)
        probs[i] = this.predict(tailBuf)
      }
    }
    return probs
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    this.resetState()
    super.dispose()
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

function mapSileroKey (rawKey, sampleRate) {
  let key = rawKey
  let isPyTorch = false

  if (key.startsWith('_model_8k.')) {
    if (sampleRate !== 8000) return { mappedKey: null, isPyTorch: true }
    key = key.slice('_model_8k.'.length)
    isPyTorch = true
  } else if (key.startsWith('_model.')) {
    if (sampleRate === 8000) return { mappedKey: null, isPyTorch: true }
    key = key.slice('_model.'.length)
    isPyTorch = true
  }

  if (key === 'stft.forward_basis_buffer') {
    return { mappedKey: 'stft.conv.weight', isPyTorch: true }
  }

  const encPtMatch = /^encoder\.(\d+)\.reparam_conv\.(weight|bias)$/.exec(key)
  if (encPtMatch !== null) {
    return {
      mappedKey: `encoder.${encPtMatch[1]}.conv.${encPtMatch[2]}`,
      isPyTorch: true
    }
  }

  if (key.startsWith('decoder.rnn.')) {
    return {
      mappedKey: `rnn.${key.slice('decoder.rnn.'.length)}`,
      isPyTorch: true
    }
  }

  if (key === 'rnn.Wx') {
    return { mappedKey: 'rnn.weight_ih', isPyTorch }
  }
  if (key === 'rnn.Wh') {
    return { mappedKey: 'rnn.weight_hh', isPyTorch }
  }

  if (key.startsWith('decoder.decoder.2.')) {
    return {
      mappedKey: `head.${key.slice('decoder.decoder.2.'.length)}`,
      isPyTorch: true
    }
  }

  return { mappedKey: key, isPyTorch }
}

export function sanitizeSileroWeights (weights, options = {}) {
  if (!isPlainObject(weights)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'sanitizeSileroWeights() weights must be a plain object')
  }
  const sampleRate = options.sampleRate ?? 16000

  const out = Object.create(null)
  const keys = Object.keys(weights)

  for (let i = 0; i < keys.length; i++) {
    const rawKey = keys[i]
    if (hasDangerousSegment(rawKey)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `sanitizeSileroWeights() unsafe key "${rawKey}"`)
    }

    const tensor = weights[rawKey]
    const { mappedKey, isPyTorch } = mapSileroKey(rawKey, sampleRate)
    if (mappedKey === null) {
      continue
    }

    let finalTensor = tensor
    if (mappedKey.endsWith('.conv.weight') || mappedKey === 'head.weight') {
      if (isMLXArray(tensor) && tensor.ndim === 3) {
        const expectedK = mappedKey === 'head.weight'
          ? 1
          : (mappedKey === 'stft.conv.weight' ? (sampleRate === 16000 ? 256 : 128) : 3)
        if (isPyTorch || (tensor.shape[2] === expectedK && tensor.shape[1] !== expectedK)) {
          finalTensor = tidy(() => contiguous(transpose(tensor, [0, 2, 1])))
        }
      }
    }

    defineSafe(out, mappedKey, finalTensor)
  }

  return out
}

function expandHomePath (rawPath) {
  if (rawPath === '~') return os.homedir()
  if (rawPath.startsWith('~/')) return path.join(os.homedir(), rawPath.slice(2))
  return rawPath
}

export async function loadSileroVad (repoOrPath, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'loadSileroVad() options must be a plain object')
  }
  if (typeof repoOrPath !== 'string' || repoOrPath.length === 0 || repoOrPath.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'loadSileroVad() repoOrPath must be a non-empty string without NUL bytes'
    )
  }

  let weightSource = null
  let rawConfig = {}
  const expandedPath = path.resolve(expandHomePath(repoOrPath))

  if (
    expandedPath.endsWith('.safetensors') &&
    fs.existsSync(expandedPath) &&
    fs.statSync(expandedPath).isFile()
  ) {
    weightSource = expandedPath
  } else {
    const resolveOpts = {}
    if (options.revision !== undefined) resolveOpts.revision = options.revision
    if (options.cacheDir !== undefined) resolveOpts.cacheDir = options.cacheDir
    const modelDir = resolveModelDir(repoOrPath, resolveOpts)

    const configPath = path.join(modelDir, 'config.json')
    if (fs.existsSync(configPath)) {
      try {
        rawConfig = JSON.parse(fs.readFileSync(configPath, 'utf8'))
      } catch (err) {
        throw new MLXError(
          ERR_CODES.IO,
          `loadSileroVad() failed to parse "${configPath}": ${err.message}`,
          { cause: err }
        )
      }
    }

    if (
      fs.existsSync(path.join(modelDir, 'model.safetensors')) ||
      fs.existsSync(path.join(modelDir, 'model.safetensors.index.json'))
    ) {
      weightSource = modelDir
    } else if (fs.existsSync(path.join(modelDir, 'weights.safetensors'))) {
      weightSource = path.join(modelDir, 'weights.safetensors')
    } else if (fs.existsSync(path.join(modelDir, 'silero_vad.safetensors'))) {
      weightSource = path.join(modelDir, 'silero_vad.safetensors')
    } else {
      throw new MLXError(
        ERR_CODES.IO,
        `loadSileroVad() found no .safetensors weights in "${modelDir}"`
      )
    }
  }

  const mergedConfig = {
    ...rawConfig,
    ...(options.sampleRate !== undefined ? { sample_rate: options.sampleRate } : {})
  }
  const model = new SileroVAD(mergedConfig, {
    dtype: options.dtype ?? 'float32'
  })

  try {
    await loadWeights(model, weightSource, {
      strict: options.strict ?? true,
      dtype: options.dtype ?? null,
      sanitize: w => sanitizeSileroWeights(w, { sampleRate: model.sampleRate })
    })
  } catch (err) {
    model.dispose()
    throw err
  }

  model.eval()
  return model
}
