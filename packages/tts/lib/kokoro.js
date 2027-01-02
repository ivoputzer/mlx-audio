import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import {
  ERR_CODES,
  MLXError,
  add,
  arange,
  array,
  atan2,
  broadcastTo,
  clip,
  concat,
  contiguous,
  cos,
  cumsum,
  div,
  evalAsync,
  exp,
  expandDims,
  eye,
  greater,
  isMLXArray,
  keep,
  matmul,
  maximum,
  mul,
  pad,
  repeat,
  reshape,
  round,
  sin,
  slice,
  split,
  sqrt,
  square,
  squeeze,
  sum,
  take,
  tidy,
  transpose,
  where,
  zeros
} from 'mlx-core'
import { conv1d, convTranspose1d } from 'mlx-core/conv'
import { fastScaledDotProductAttention, gelu, sigmoid, tanh } from 'mlx-core/fast'
import { hannWindow, irfft, rfft } from 'mlx-core/fft'
import { loadSafetensors } from 'mlx-core/io'
import { randomKey, randomNormal } from 'mlx-core/random'
import {
  Conv1d,
  Embedding,
  LayerNorm,
  Linear,
  Module,
  ModuleList,
  leakyRelu
} from 'mlx-nn'
import { loadWeights, resolveModelDir } from 'mlx-nn/io'
import {
  AdaIN1d,
  AdaINResBlock1d,
  AdaLayerNorm,
  BiLSTM,
  WeightNormConv1d,
  WeightNormConvTranspose1d
} from './layers.js'
import { phonemize, splitTextIntoChunks } from './phonemize.js'
import {
  TtsPipeline,
  VoicePrompt,
  isTtsModel,
  listTtsModelTypes,
  loadTtsModel,
  registerTtsModel,
  resolveTtsModelType,
  synthesize,
  synthesizeKokoro,
  synthesizeStream,
  unregisterTtsModel
} from './synthesize.js'
import { KokoroTokenizer } from './tokenizer.js'

export const DEFAULT_KOKORO_MODEL = 'mlx-community/Kokoro-82M-bf16'
export const DEFAULT_KOKORO_VOICE = 'af_heart'
export const KOKORO_SAMPLE_RATE = 24000

export const KOKORO_VOICES = Object.freeze([
  'af_heart', 'af_alloy', 'af_aoede', 'af_bella', 'af_jessica', 'af_kore',
  'af_nicole', 'af_nova', 'af_river', 'af_sarah', 'af_sky',
  'am_adam', 'am_echo', 'am_eric', 'am_fenrir', 'am_liam', 'am_michael', 'am_onyx', 'am_puck',
  'bf_alice', 'bf_emma', 'bf_isabella', 'bf_lily',
  'bm_daniel', 'bm_fable', 'bm_george', 'bm_lewis'
])

const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])
const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])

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

function assertPositiveInt (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a positive integer, received ${String(value)}`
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

function assertSafeString (value, fnName, label) {
  if (typeof value !== 'string' || value.trim().length === 0 || value.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-empty string without NUL bytes`
    )
  }
  return value
}

function assertFloatDType (value, fnName) {
  if (!FLOAT_DTYPES.has(value)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() dtype must be one of [float16, bfloat16, float32], received "${String(value)}"`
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

function matchDtype (tensor, targetDtype) {
  return tensor.dtype === targetDtype ? tensor : tensor.astype(targetDtype)
}

function expandHomePath (rawPath) {
  if (rawPath === '~') return os.homedir()
  if (rawPath.startsWith('~/')) return path.join(os.homedir(), rawPath.slice(2))
  return rawPath
}

// ============================================================================
// 1. PURE-GPU STFT & ISTFT OVERLAP-ADD VOCODER PRIMITIVES
// ============================================================================

export function stftTransform (signal, options = {}) {
  if (!isMLXArray(signal) || !signal.available || (signal.ndim !== 2 && signal.ndim !== 3)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'stftTransform() signal must be a live 2D [batch, samples] or 3D [batch, samples, 1] MLXArray'
    )
  }
  const opts = ensurePlainOptions(options, 'stftTransform')
  const nFft = opts.nFft === undefined ? 20 : assertPositiveInt(opts.nFft, 'stftTransform', 'nFft')
  const hopLength = opts.hopLength === undefined ? 5 : assertPositiveInt(opts.hopLength, 'stftTransform', 'hopLength')
  if (nFft % 2 !== 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `stftTransform() nFft (${nFft}) must be an even integer`)
  }

  return tidy(() => {
    const x3d = signal.ndim === 2 ? expandDims(signal, -1) : signal
    const seqLen = x3d.shape[1]
    const padLen = nFft / 2

    let padded
    if (seqLen > padLen) {
      const leftIdx = Int32Array.from({ length: padLen }, (_, i) => padLen - i)
      const rightIdx = Int32Array.from({ length: padLen }, (_, i) => seqLen - 2 - i)
      padded = concat([
        take(x3d, leftIdx, { axis: 1 }),
        x3d,
        take(x3d, rightIdx, { axis: 1 })
      ], { axis: 1 })
    } else {
      padded = pad(x3d, [[0, 0], [padLen, padLen], [0, 0]], { mode: 'edge' })
    }

    const win = hannWindow(nFft, { periodic: true, dtype: 'float32' })
    const frameBasis = reshape(mul(eye(nFft, { dtype: 'float32' }), expandDims(win, 1)), [nFft, nFft, 1])
    const frames = conv1d(padded.astype('float32'), frameBasis, { stride: hopLength })
    const spec = rfft(frames, { n: nFft, axis: -1 })
    const magnitude = sqrt(maximum(add(square(spec.real), square(spec.imag)), 1e-14))
    const phase = atan2(spec.imag, spec.real)
    return {
      magnitude: matchDtype(magnitude, signal.dtype),
      phase: matchDtype(phase, signal.dtype)
    }
  })
}

export function istftSynthesis (magnitude, phase, options = {}) {
  if (
    !isMLXArray(magnitude) || !magnitude.available || magnitude.ndim !== 3 ||
    !isMLXArray(phase) || !phase.available || phase.ndim !== 3
  ) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'istftSynthesis() magnitude and phase must be live 3D [batch, frames, freqBins] MLXArray tensors'
    )
  }
  const opts = ensurePlainOptions(options, 'istftSynthesis')
  const nFft = opts.nFft === undefined ? 20 : assertPositiveInt(opts.nFft, 'istftSynthesis', 'nFft')
  const hopLength = opts.hopLength === undefined ? 5 : assertPositiveInt(opts.hopLength, 'istftSynthesis', 'hopLength')
  const expectedBins = Math.floor(nFft / 2) + 1

  if (
    nFft % 2 !== 0 ||
    magnitude.shape[0] !== phase.shape[0] ||
    magnitude.shape[1] !== phase.shape[1] ||
    magnitude.shape[2] !== expectedBins ||
    phase.shape[2] !== expectedBins
  ) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `istftSynthesis() expected matching [B, L, ${expectedBins}] tensors for even nFft=${nFft}`
    )
  }

  return tidy(() => {
    const [batch, numFrames] = magnitude.shape
    const mag32 = magnitude.astype('float32')
    const phase32 = phase.astype('float32')

    const real = mul(mag32, cos(phase32))
    const imag = mul(mag32, sin(phase32))
    const frames = irfft({ real, imag }, { n: nFft, axis: -1 })

    const win = hannWindow(nFft, { periodic: true, dtype: 'float32' })
    const olaBasis = reshape(mul(eye(nFft, { dtype: 'float32' }), expandDims(win, 0)), [1, nFft, nFft])
    const olaRaw = convTranspose1d(frames, olaBasis, { stride: hopLength })

    const winSqBasis = reshape(square(win), [1, nFft, 1])
    const frameOnes = array(new Float32Array(numFrames).fill(1), [1, numFrames, 1])
    const envRaw = convTranspose1d(frameOnes, winSqBasis, { stride: hopLength })

    const totalLen = (numFrames - 1) * hopLength + nFft
    const trim = nFft / 2
    const stop = Math.max(trim + 1, totalLen - trim)

    const olaTrim = slice(olaRaw, [0, trim, 0], [batch, stop, 1])
    const envTrim = slice(envRaw, [0, trim, 0], [1, stop, 1])
    const wav = squeeze(div(olaTrim, maximum(envTrim, 1e-8)), -1)
    return matchDtype(wav, magnitude.dtype)
  })
}

// ============================================================================
// 2. CONFIGURATION NORMALIZATION
// ============================================================================

export function normalizeKokoroConfig (rawConfig = {}) {
  if (!isPlainObject(rawConfig)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeKokoroConfig() config must be a plain object')
  }

  const nToken = assertPositiveInt(rawConfig.n_token ?? 178, 'normalizeKokoroConfig', 'n_token')
  const hiddenDim = assertPositiveInt(rawConfig.hidden_dim ?? 512, 'normalizeKokoroConfig', 'hidden_dim')
  const styleDim = assertPositiveInt(rawConfig.style_dim ?? 128, 'normalizeKokoroConfig', 'style_dim')
  const dimIn = assertPositiveInt(rawConfig.dim_in ?? 64, 'normalizeKokoroConfig', 'dim_in')
  const nLayer = assertPositiveInt(rawConfig.n_layer ?? 3, 'normalizeKokoroConfig', 'n_layer')
  const maxConvDim = assertPositiveInt(rawConfig.max_conv_dim ?? hiddenDim, 'normalizeKokoroConfig', 'max_conv_dim')
  const decoderEncodeDim = assertPositiveInt(
    rawConfig.decoder_encode_dim ?? (maxConvDim * 2),
    'normalizeKokoroConfig',
    'decoder_encode_dim'
  )
  const maxDur = assertPositiveInt(rawConfig.max_dur ?? 50, 'normalizeKokoroConfig', 'max_dur')
  const textEncoderKernelSize = assertPositiveInt(
    rawConfig.text_encoder_kernel_size ?? 5,
    'normalizeKokoroConfig',
    'text_encoder_kernel_size'
  )
  const sampleRate = assertPositiveInt(
    rawConfig.sample_rate ?? KOKORO_SAMPLE_RATE,
    'normalizeKokoroConfig',
    'sample_rate'
  )

  if (hiddenDim % 2 !== 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `normalizeKokoroConfig() hidden_dim (${hiddenDim}) must be even`)
  }

  const rawPlbert = rawConfig.plbert === undefined ? {} : rawConfig.plbert
  if (!isPlainObject(rawPlbert)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeKokoroConfig() plbert must be a plain object')
  }
  const plbertHidden = assertPositiveInt(rawPlbert.hidden_size ?? 768, 'normalizeKokoroConfig', 'plbert.hidden_size')
  const plbertHeads = assertPositiveInt(
    rawPlbert.num_attention_heads ?? 12,
    'normalizeKokoroConfig',
    'plbert.num_attention_heads'
  )
  if (plbertHidden % plbertHeads !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeKokoroConfig() plbert.hidden_size (${plbertHidden}) must be divisible by num_attention_heads (${plbertHeads})`
    )
  }
  const plbert = Object.freeze({
    embedding_size: assertPositiveInt(rawPlbert.embedding_size ?? 128, 'normalizeKokoroConfig', 'plbert.embedding_size'),
    hidden_size: plbertHidden,
    num_attention_heads: plbertHeads,
    intermediate_size: assertPositiveInt(rawPlbert.intermediate_size ?? 2048, 'normalizeKokoroConfig', 'plbert.intermediate_size'),
    max_position_embeddings: assertPositiveInt(
      rawPlbert.max_position_embeddings ?? 512,
      'normalizeKokoroConfig',
      'plbert.max_position_embeddings'
    ),
    num_hidden_layers: assertPositiveInt(rawPlbert.num_hidden_layers ?? 12, 'normalizeKokoroConfig', 'plbert.num_hidden_layers'),
    type_vocab_size: assertPositiveInt(rawPlbert.type_vocab_size ?? 2, 'normalizeKokoroConfig', 'plbert.type_vocab_size')
  })

  const rawIstft = rawConfig.istftnet === undefined ? {} : rawConfig.istftnet
  if (!isPlainObject(rawIstft)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeKokoroConfig() istftnet must be a plain object')
  }
  const upsampleRates = Array.isArray(rawIstft.upsample_rates) ? rawIstft.upsample_rates : [10, 6]
  const upsampleKernelSizes = Array.isArray(rawIstft.upsample_kernel_sizes) ? rawIstft.upsample_kernel_sizes : [20, 12]
  const resblockKernelSizes = Array.isArray(rawIstft.resblock_kernel_sizes) ? rawIstft.resblock_kernel_sizes : [3, 7, 11]
  const resblockDilationSizes = Array.isArray(rawIstft.resblock_dilation_sizes)
    ? rawIstft.resblock_dilation_sizes
    : resblockKernelSizes.map(() => [1, 3, 5])

  if (
    upsampleRates.length === 0 ||
    upsampleRates.length !== upsampleKernelSizes.length ||
    resblockKernelSizes.length === 0 ||
    resblockKernelSizes.length !== resblockDilationSizes.length
  ) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'normalizeKokoroConfig() istftnet upsample and resblock arrays must be non-empty and length-matched'
    )
  }

  const genNfft = assertPositiveInt(rawIstft.gen_istft_n_fft ?? 20, 'normalizeKokoroConfig', 'gen_istft_n_fft')
  if (genNfft % 2 !== 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeKokoroConfig() gen_istft_n_fft must be even')
  }
  const upsampleInitCh = assertPositiveInt(
    rawIstft.upsample_initial_channel ?? hiddenDim,
    'normalizeKokoroConfig',
    'upsample_initial_channel'
  )
  const divisor = 2 ** upsampleRates.length
  if (upsampleInitCh % divisor !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeKokoroConfig() upsample_initial_channel (${upsampleInitCh}) must be divisible by ${divisor}`
    )
  }

  const istftnet = Object.freeze({
    upsample_rates: Object.freeze(upsampleRates.map((v, i) => assertPositiveInt(v, 'normalizeKokoroConfig', `upsample_rates[${i}]`))),
    upsample_kernel_sizes: Object.freeze(
      upsampleKernelSizes.map((v, i) => assertPositiveInt(v, 'normalizeKokoroConfig', `upsample_kernel_sizes[${i}]`))
    ),
    upsample_initial_channel: upsampleInitCh,
    resblock_kernel_sizes: Object.freeze(
      resblockKernelSizes.map((v, i) => assertPositiveInt(v, 'normalizeKokoroConfig', `resblock_kernel_sizes[${i}]`))
    ),
    resblock_dilation_sizes: Object.freeze(
      resblockDilationSizes.map((row, i) => {
        if (!Array.isArray(row) || row.length === 0) {
          throw new MLXError(ERR_CODES.INVALID_ARG, `normalizeKokoroConfig() resblock_dilation_sizes[${i}] must be a non-empty array`)
        }
        return Object.freeze(row.map((d, j) => assertPositiveInt(d, 'normalizeKokoroConfig', `resblock_dilation_sizes[${i}][${j}]`)))
      })
    ),
    gen_istft_n_fft: genNfft,
    gen_istft_hop_size: assertPositiveInt(rawIstft.gen_istft_hop_size ?? 5, 'normalizeKokoroConfig', 'gen_istft_hop_size'),
    num_harmonics: assertPositiveInt(rawIstft.num_harmonics ?? 8, 'normalizeKokoroConfig', 'num_harmonics')
  })

  const quantization = isPlainObject(rawConfig.quantization)
    ? { ...rawConfig.quantization }
    : (isPlainObject(rawConfig.quantization_config) ? { ...rawConfig.quantization_config } : null)

  const vocab = isPlainObject(rawConfig.vocab) ? { ...rawConfig.vocab } : null

  return Object.freeze({
    n_token: nToken,
    hidden_dim: hiddenDim,
    style_dim: styleDim,
    dim_in: dimIn,
    n_layer: nLayer,
    max_conv_dim: maxConvDim,
    decoder_encode_dim: decoderEncodeDim,
    max_dur: maxDur,
    text_encoder_kernel_size: textEncoderKernelSize,
    sample_rate: sampleRate,
    plbert,
    istftnet,
    quantization,
    vocab
  })
}

// ============================================================================
// 3. KOKORO-82M SUBMODULES (CustomAlbert, TextEncoder, ProsodyPredictor, ISTFTNet)
// ============================================================================

class AlbertEmbeddings extends Module {
  constructor (nToken, embeddingSize, maxPos, typeVocabSize, dtype) {
    super()
    this.word_embeddings = new Embedding(nToken, embeddingSize, { dtype })
    this.position_embeddings = new Embedding(maxPos, embeddingSize, { dtype })
    this.token_type_embeddings = new Embedding(typeVocabSize, embeddingSize, { dtype })
    this.LayerNorm = new LayerNorm(embeddingSize, { eps: 1e-12, dtype })
  }

  forward (inputIds) {
    const [batch, seqLen] = inputIds.shape
    return tidy(() => {
      const posIds = expandDims(arange(0, seqLen, 1, 'int32'), 0)
      const typeIds = zeros([batch, seqLen], 'int32')
      const sumEmb = matchDtype(
        add(
          add(this.word_embeddings(inputIds), this.position_embeddings(posIds)),
          this.token_type_embeddings(typeIds)
        ),
        this.LayerNorm.weight.dtype
      )
      return this.LayerNorm(sumEmb)
    })
  }
}

class AlbertSelfAttention extends Module {
  constructor (hiddenSize, numHeads, dtype) {
    super()
    const headDim = hiddenSize / numHeads
    this.query = new Linear(hiddenSize, hiddenSize, { dtype })
    this.key = new Linear(hiddenSize, hiddenSize, { dtype })
    this.value = new Linear(hiddenSize, hiddenSize, { dtype })
    this.dense = new Linear(hiddenSize, hiddenSize, { dtype })
    this.LayerNorm = new LayerNorm(hiddenSize, { eps: 1e-12, dtype })

    Object.defineProperties(this, {
      hiddenSize: { value: hiddenSize, enumerable: false },
      numHeads: { value: numHeads, enumerable: false },
      headDim: { value: headDim, enumerable: false },
      scale: { value: 1 / Math.sqrt(headDim), enumerable: false }
    })
  }

  forward (x) {
    const [batch, seqLen] = x.shape
    return tidy(() => {
      const q = transpose(reshape(this.query(x), [batch, seqLen, this.numHeads, this.headDim]), [0, 2, 1, 3])
      const k = transpose(reshape(this.key(x), [batch, seqLen, this.numHeads, this.headDim]), [0, 2, 1, 3])
      const v = transpose(reshape(this.value(x), [batch, seqLen, this.numHeads, this.headDim]), [0, 2, 1, 3])
      const attn = fastScaledDotProductAttention(q, k, v, { scale: this.scale })
      const merged = reshape(contiguous(transpose(attn, [0, 2, 1, 3])), [batch, seqLen, this.hiddenSize])
      return this.LayerNorm(add(x, this.dense(merged)))
    })
  }
}

class AlbertLayer extends Module {
  constructor (hiddenSize, numHeads, intermediateSize, dtype) {
    super()
    this.attention = new AlbertSelfAttention(hiddenSize, numHeads, dtype)
    this.ffn = new Linear(hiddenSize, intermediateSize, { dtype })
    this.ffn_output = new Linear(intermediateSize, hiddenSize, { dtype })
    this.full_layer_layer_norm = new LayerNorm(hiddenSize, { eps: 1e-12, dtype })
  }

  forward (x) {
    return tidy(() => {
      const attnOut = this.attention(x)
      const ffnOut = this.ffn_output(gelu(this.ffn(attnOut)))
      return this.full_layer_layer_norm(add(attnOut, ffnOut))
    })
  }
}

class AlbertLayerGroup extends Module {
  constructor (hiddenSize, numHeads, intermediateSize, dtype) {
    super()
    this.albert_layers = new ModuleList([
      new AlbertLayer(hiddenSize, numHeads, intermediateSize, dtype)
    ])
  }

  forward (x) {
    return this.albert_layers[0](x)
  }
}

class AlbertEncoder extends Module {
  constructor (plbertCfg, dtype) {
    super()
    this.embedding_hidden_mapping_in = new Linear(plbertCfg.embedding_size, plbertCfg.hidden_size, { dtype })
    this.albert_layer_groups = new ModuleList([
      new AlbertLayerGroup(plbertCfg.hidden_size, plbertCfg.num_attention_heads, plbertCfg.intermediate_size, dtype)
    ])
    Object.defineProperty(this, 'numHiddenLayers', {
      value: plbertCfg.num_hidden_layers,
      enumerable: false
    })
  }

  forward (emb) {
    return tidy(() => {
      let h = this.embedding_hidden_mapping_in(emb)
      const sharedGroup = this.albert_layer_groups[0]
      for (let i = 0; i < this.numHiddenLayers; i++) {
        h = sharedGroup(h)
      }
      return h
    })
  }
}

export class CustomAlbert extends Module {
  constructor (nToken, plbertCfg, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    this.embeddings = new AlbertEmbeddings(
      nToken,
      plbertCfg.embedding_size,
      plbertCfg.max_position_embeddings,
      plbertCfg.type_vocab_size,
      dtype
    )
    this.encoder = new AlbertEncoder(plbertCfg, dtype)
    Object.defineProperty(this, 'maxPositionEmbeddings', {
      value: plbertCfg.max_position_embeddings,
      enumerable: false
    })
  }

  forward (inputIds) {
    if (inputIds.shape[1] > this.maxPositionEmbeddings) {
      throw new MLXError(
        ERR_CODES.OUT_OF_BOUNDS,
        `CustomAlbert.forward() sequence length (${inputIds.shape[1]}) exceeds max_position_embeddings (${this.maxPositionEmbeddings})`
      )
    }
    return tidy(() => this.encoder(this.embeddings(inputIds)))
  }
}

class TextEncoderConvBlock extends Module {
  constructor (channels, kernelSize, dtype) {
    super()
    this.conv = new WeightNormConv1d(channels, channels, kernelSize, {
      padding: Math.floor((kernelSize - 1) / 2),
      dtype
    })
    this.norm = new LayerNorm(channels, { dtype })
  }

  forward (x) {
    return tidy(() => leakyRelu(this.norm(this.conv(x)), 0.2))
  }
}

export class KokoroTextEncoder extends Module {
  constructor (nToken, hiddenDim, kernelSize, nLayer, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    this.embedding = new Embedding(nToken, hiddenDim, { dtype })
    this.cnn = new ModuleList(
      Array.from({ length: nLayer }, () => new TextEncoderConvBlock(hiddenDim, kernelSize, dtype))
    )
    this.lstm = new BiLSTM(hiddenDim, hiddenDim / 2, { dtype })
  }

  forward (inputIds) {
    return tidy(() => {
      let h = matchDtype(this.embedding(inputIds), this.lstm.forwardLstm.Wx.dtype)
      for (const blk of this.cnn) {
        h = blk(h)
      }
      return this.lstm(h)
    })
  }
}

export class StyleAdaINResBlock extends Module {
  constructor (dimIn, dimOut, styleDim, options = {}) {
    super()
    const upsample = Boolean(options.upsample)
    const dtype = options.dtype ?? 'float32'

    this.norm1 = new AdaIN1d(styleDim, dimIn, { dtype })
    this.norm2 = new AdaIN1d(styleDim, dimOut, { dtype })
    this.conv1 = new WeightNormConv1d(dimIn, dimOut, 3, { padding: 1, dtype })
    this.conv2 = new WeightNormConv1d(dimOut, dimOut, 3, { padding: 1, dtype })

    if (dimIn !== dimOut) {
      this.conv1x1 = new WeightNormConv1d(dimIn, dimOut, 1, { bias: false, dtype })
    }
    if (upsample) {
      this.pool = new WeightNormConvTranspose1d(dimIn, dimIn, 3, {
        stride: 2,
        padding: 1,
        outputPadding: 1,
        groups: dimIn,
        dtype
      })
    }

    Object.defineProperties(this, {
      upsample: { value: upsample, enumerable: false },
      hasShortcutProj: { value: dimIn !== dimOut, enumerable: false }
    })
  }

  forward (x, style) {
    return tidy(() => {
      let sc = this.upsample ? repeat(x, 2, { axis: 1 }) : x
      if (this.hasShortcutProj) {
        sc = this.conv1x1(sc)
      }

      let h = leakyRelu(this.norm1(x, style), 0.2)
      if (this.upsample) {
        h = this.pool(h)
      }
      h = this.conv1(h)
      h = this.conv2(leakyRelu(this.norm2(h, style), 0.2))
      return matchDtype(mul(add(sc, h), Math.SQRT1_2), x.dtype)
    })
  }
}

class DurationEncoder extends Module {
  constructor (hiddenDim, styleDim, nLayer, dtype) {
    super()
    const layers = []
    for (let i = 0; i < nLayer; i++) {
      layers.push(new BiLSTM(hiddenDim + styleDim, hiddenDim / 2, { dtype }))
      layers.push(new AdaLayerNorm(styleDim, hiddenDim, { dtype }))
    }
    this.lstms = new ModuleList(layers)
    Object.defineProperties(this, {
      styleDim: { value: styleDim, enumerable: false }
    })
  }

  forward (x, style) {
    const [batch, seqLen] = x.shape
    return tidy(() => {
      const sExpanded = broadcastTo(expandDims(style, 1), [batch, seqLen, this.styleDim])
      let h = x
      for (let i = 0; i < this.lstms.length; i += 2) {
        h = this.lstms[i](concat([h, sExpanded], { axis: -1 }))
        h = this.lstms[i + 1](h, style)
      }
      return concat([h, sExpanded], { axis: -1 })
    })
  }
}

export class ProsodyPredictor extends Module {
  constructor (hiddenDim, styleDim, nLayer, maxDur, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    const halfDim = hiddenDim / 2

    this.text_encoder = new DurationEncoder(hiddenDim, styleDim, nLayer, dtype)
    this.lstm = new BiLSTM(hiddenDim + styleDim, halfDim, { dtype })
    this.duration_proj = new Linear(hiddenDim, maxDur, { dtype })
    this.shared = new BiLSTM(hiddenDim + styleDim, halfDim, { dtype })

    this.F0 = new ModuleList([
      new StyleAdaINResBlock(hiddenDim, hiddenDim, styleDim, { dtype }),
      new StyleAdaINResBlock(hiddenDim, halfDim, styleDim, { upsample: true, dtype }),
      new StyleAdaINResBlock(halfDim, halfDim, styleDim, { dtype })
    ])
    this.N = new ModuleList([
      new StyleAdaINResBlock(hiddenDim, hiddenDim, styleDim, { dtype }),
      new StyleAdaINResBlock(hiddenDim, halfDim, styleDim, { upsample: true, dtype }),
      new StyleAdaINResBlock(halfDim, halfDim, styleDim, { dtype })
    ])
    this.F0_proj = new Conv1d(halfDim, 1, 1, { dtype })
    this.N_proj = new Conv1d(halfDim, 1, 1, { dtype })
  }

  predictDurations (dEn, style, speed = 1.0) {
    return tidy(() => {
      const d = this.text_encoder(dEn, style)
      const durLogits = this.duration_proj(this.lstm(d))
      const durRaw = div(sum(sigmoid(durLogits), { axis: -1 }), speed)
      const durClamped = clip(round(durRaw), 1, 100)
      const durFloats = durClamped.toFloat32Array()

      const seqLen = dEn.shape[1]
      const durations = new Int32Array(seqLen)
      let totalFrames = 0
      for (let i = 0; i < seqLen; i++) {
        const count = Math.max(1, Math.trunc(durFloats[i]))
        durations[i] = count
        totalFrames += count
      }

      // Build transpose alignment matrix [1, totalFrames, seqLen] directly so [1, F, T] @ [1, T, C] -> [1, F, C]
      const alignData = new Float32Array(totalFrames * seqLen)
      let frameCursor = 0
      for (let t = 0; t < seqLen; t++) {
        const count = durations[t]
        for (let f = 0; f < count; f++) {
          alignData[(frameCursor + f) * seqLen + t] = 1.0
        }
        frameCursor += count
      }

      const alignMatrix = matchDtype(
        array(alignData, [1, totalFrames, seqLen], { dtype: 'float32' }),
        d.dtype
      )
      const en = matmul(alignMatrix, d)
      return { en, alignMatrix, durations, totalFrames }
    })
  }

  predictF0AndN (en, style) {
    return tidy(() => {
      const sharedOut = this.shared(en)
      let f0H = sharedOut
      for (const blk of this.F0) {
        f0H = blk(f0H, style)
      }
      let nH = sharedOut
      for (const blk of this.N) {
        nH = blk(nH, style)
      }
      return {
        f0: squeeze(this.F0_proj(f0H), -1),
        n: squeeze(this.N_proj(nH), -1)
      }
    })
  }
}

export class SineGen extends Module {
  constructor (sampleRate, upsampleScale, options = {}) {
    super()
    const numHarmonics = options.numHarmonics ?? 8
    const sineAmp = options.sineAmp ?? 0.1
    const noiseStd = options.noiseStd ?? 0.003
    const voicedThreshold = options.voicedThreshold ?? 10.0

    Object.defineProperties(this, {
      sampleRate: { value: sampleRate, enumerable: false },
      upsampleScale: { value: upsampleScale, enumerable: false },
      harmonicCount: { value: numHarmonics + 1, enumerable: false },
      sineAmp: { value: sineAmp, enumerable: false },
      noiseStd: { value: noiseStd, enumerable: false },
      voicedThreshold: { value: voicedThreshold, enumerable: false }
    })
  }

  forward (f0, seed = 0) {
    return tidy(() => {
      const f03d = f0.ndim === 2 ? expandDims(f0, -1) : f0
      const f0Up = repeat(f03d.astype('float32'), this.upsampleScale, { axis: 1 })
      const harmonics = reshape(arange(1, this.harmonicCount + 1, 1, 'float32'), [1, 1, this.harmonicCount])
      const fn = mul(f0Up, harmonics)

      const uv = where(greater(f0Up, this.voicedThreshold), 1.0, 0.0)
      const phase = mul(cumsum(div(fn, this.sampleRate), { axis: 1 }), 2 * Math.PI)
      const sines = mul(sin(phase), this.sineAmp)

      const prngKey = randomKey(seed)
      const rawNoise = randomNormal(sines.shape, { key: prngKey, dtype: 'float32' })
      const noiseAmp = add(mul(uv, this.noiseStd), mul(add(mul(uv, -1.0), 1.0), this.sineAmp / 3))
      const waves = add(mul(sines, uv), mul(rawNoise, noiseAmp))
      return matchDtype(waves, f0.dtype)
    })
  }
}

export class SourceModuleHnNSF extends Module {
  constructor (sampleRate, upsampleScale, numHarmonics, dtype) {
    super()
    this.l_sin_gen = new SineGen(sampleRate, upsampleScale, { numHarmonics })
    this.l_linear = new Linear(numHarmonics + 1, 1, { dtype })
  }

  forward (f0, seed = 0) {
    return tidy(() => {
      const sineWaves = this.l_sin_gen(f0, seed)
      return tanh(this.l_linear(sineWaves))
    })
  }
}

export class ISTFTGenerator extends Module {
  constructor (styleDim, sampleRate, istftCfg, dtype) {
    super()
    const rates = istftCfg.upsample_rates
    const kernels = istftCfg.upsample_kernel_sizes
    const initCh = istftCfg.upsample_initial_channel
    const resKernels = istftCfg.resblock_kernel_sizes
    const resDilations = istftCfg.resblock_dilation_sizes
    const nFft = istftCfg.gen_istft_n_fft
    const hopSize = istftCfg.gen_istft_hop_size

    let totalRate = 1
    for (let i = 0; i < rates.length; i++) {
      totalRate *= rates[i]
    }
    const totalUpsample = totalRate * hopSize

    this.m_source = new SourceModuleHnNSF(sampleRate, totalUpsample, istftCfg.num_harmonics, dtype)

    const ups = []
    const noiseConvs = []
    const noiseRes = []
    const resblocks = []

    for (let i = 0; i < rates.length; i++) {
      const u = rates[i]
      const k = kernels[i]
      const cIn = initCh / (2 ** i)
      const cOut = initCh / (2 ** (i + 1))

      ups.push(new WeightNormConvTranspose1d(cIn, cOut, k, {
        stride: u,
        padding: Math.floor((k - u) / 2),
        dtype
      }))

      let remStride = 1
      for (let j = i + 1; j < rates.length; j++) {
        remStride *= rates[j]
      }

      if (remStride > 1) {
        noiseConvs.push(new Conv1d(nFft + 2, cOut, remStride * 2, {
          stride: remStride,
          padding: Math.floor((remStride + 1) / 2),
          dtype
        }))
        noiseRes.push(new AdaINResBlock1d(cOut, styleDim, {
          kernelSize: 7,
          dilations: [1, 3, 5],
          activation: 'snake',
          dtype
        }))
      } else {
        noiseConvs.push(new Conv1d(nFft + 2, cOut, 1, { dtype }))
        noiseRes.push(new AdaINResBlock1d(cOut, styleDim, {
          kernelSize: 11,
          dilations: [1, 3, 5],
          activation: 'snake',
          dtype
        }))
      }

      for (let r = 0; r < resKernels.length; r++) {
        resblocks.push(new AdaINResBlock1d(cOut, styleDim, {
          kernelSize: resKernels[r],
          dilations: resDilations[r],
          activation: 'snake',
          dtype
        }))
      }
    }

    this.ups = new ModuleList(ups)
    this.noise_convs = new ModuleList(noiseConvs)
    this.noise_res = new ModuleList(noiseRes)
    this.resblocks = new ModuleList(resblocks)
    this.conv_post = new WeightNormConv1d(initCh / (2 ** rates.length), nFft + 2, 7, {
      padding: 3,
      dtype
    })

    Object.defineProperties(this, {
      numUpsamples: { value: rates.length, enumerable: false },
      numKernels: { value: resKernels.length, enumerable: false },
      nFft: { value: nFft, enumerable: false },
      hopSize: { value: hopSize, enumerable: false }
    })
  }

  forward (x, style, f0, seed = 0) {
    return tidy(() => {
      const harSource = squeeze(this.m_source(f0, seed), -1)
      const { magnitude: harMag, phase: harPhase } = stftTransform(harSource, {
        nFft: this.nFft,
        hopLength: this.hopSize
      })
      const har = concat([harMag, harPhase], { axis: -1 })

      let h = x
      for (let i = 0; i < this.numUpsamples; i++) {
        h = leakyRelu(h, 0.1)
        let xSource = this.noise_convs[i](har)
        xSource = this.noise_res[i](xSource, style)
        h = this.ups[i](h)

        if (i === this.numUpsamples - 1) {
          h = concat([slice(h, [0, 1, 0], [h.shape[0], 2, h.shape[2]]), h], { axis: 1 })
        }

        const minLen = Math.min(h.shape[1], xSource.shape[1])
        if (h.shape[1] !== minLen) {
          h = slice(h, [0, 0, 0], [h.shape[0], minLen, h.shape[2]])
        }
        if (xSource.shape[1] !== minLen) {
          xSource = slice(xSource, [0, 0, 0], [xSource.shape[0], minLen, xSource.shape[2]])
        }
        h = add(h, xSource)

        let xs = null
        for (let r = 0; r < this.numKernels; r++) {
          const rbOut = this.resblocks[i * this.numKernels + r](h, style)
          xs = xs === null ? rbOut : add(xs, rbOut)
        }
        h = matchDtype(div(xs, this.numKernels), h.dtype)
      }

      const post = this.conv_post(leakyRelu(h, 0.01))
      const [rawLogMag, rawPhase] = split(post, 2, { axis: -1 })
      const specMag = matchDtype(clip(exp(rawLogMag.astype('float32')), null, 100.0), post.dtype)
      const specPhase = sin(rawPhase)
      return istftSynthesis(specMag, specPhase, {
        nFft: this.nFft,
        hopLength: this.hopSize
      })
    })
  }
}

export class KokoroDecoder extends Module {
  constructor (cfg, dtype) {
    super()
    const hiddenDim = cfg.hidden_dim
    const styleDim = cfg.style_dim
    const encodeDim = cfg.decoder_encode_dim
    const asrResDim = cfg.dim_in
    const initCh = cfg.istftnet.upsample_initial_channel

    this.F0_conv = new WeightNormConv1d(1, 1, 3, { stride: 2, padding: 1, dtype })
    this.N_conv = new WeightNormConv1d(1, 1, 3, { stride: 2, padding: 1, dtype })
    this.asr_res = new WeightNormConv1d(hiddenDim, asrResDim, 1, { dtype })

    this.encode = new StyleAdaINResBlock(hiddenDim + 2, encodeDim, styleDim, { dtype })
    const decodeIn = encodeDim + asrResDim + 2
    this.decode = new ModuleList([
      new StyleAdaINResBlock(decodeIn, encodeDim, styleDim, { dtype }),
      new StyleAdaINResBlock(decodeIn, encodeDim, styleDim, { dtype }),
      new StyleAdaINResBlock(decodeIn, encodeDim, styleDim, { dtype }),
      new StyleAdaINResBlock(decodeIn, initCh, styleDim, { upsample: true, dtype })
    ])
    this.generator = new ISTFTGenerator(styleDim, cfg.sample_rate, cfg.istftnet, dtype)
  }

  forward (asr, f0Curve, nCurve, style, seed = 0) {
    return tidy(() => {
      const f0Down = this.F0_conv(expandDims(f0Curve, -1))
      const nDown = this.N_conv(expandDims(nCurve, -1))
      const asrRes = this.asr_res(asr)

      const frameLen = asr.shape[1]
      const f0Trim = f0Down.shape[1] === frameLen
        ? f0Down
        : slice(f0Down, [0, 0, 0], [f0Down.shape[0], frameLen, 1])
      const nTrim = nDown.shape[1] === frameLen
        ? nDown
        : slice(nDown, [0, 0, 0], [nDown.shape[0], frameLen, 1])

      let x = this.encode(concat([asr, f0Trim, nTrim], { axis: -1 }), style)
      for (const blk of this.decode) {
        x = blk(concat([x, asrRes, f0Trim, nTrim], { axis: -1 }), style)
      }
      return this.generator(x, style, f0Curve, seed)
    })
  }
}

// ============================================================================
// 4. WEIGHT SANITIZATION & VOICEPACK LOADER
// ============================================================================

function mapSingleKokoroKey (rawKey) {
  let key = rawKey
  if (key.startsWith('module.')) {
    key = key.slice('module.'.length)
  }
  // Sometimes sub-networks carry an extra `module.` inside DataParallel checkpoints (e.g. `bert.module.*`)
  key = key.replace(/\b(bert|bert_encoder|predictor|text_encoder|decoder)\.module\./g, '$1.')

  if (
    key.startsWith('bert.pooler.') ||
    key === 'bert.embeddings.position_ids'
  ) {
    return null
  }

  key = key
    .replace(/\.LayerNorm\.gamma$/, '.LayerNorm.weight')
    .replace(/\.LayerNorm\.beta$/, '.LayerNorm.bias')
    .replace(/^text_encoder\.cnn\.(\d+)\.0\./, 'text_encoder.cnn.$1.conv.')
    .replace(/^text_encoder\.cnn\.(\d+)\.1\.gamma$/, 'text_encoder.cnn.$1.norm.weight')
    .replace(/^text_encoder\.cnn\.(\d+)\.1\.beta$/, 'text_encoder.cnn.$1.norm.bias')
    .replace(/^text_encoder\.cnn\.(\d+)\.1\./, 'text_encoder.cnn.$1.norm.')
    .replace(/^predictor\.duration_proj\.linear_layer\./, 'predictor.duration_proj.')
    .replace(/^decoder\.asr_res\.0\./, 'decoder.asr_res.')
    .replace(/\.alpha1\.(\d+)$/, '.acts1.$1.alpha')
    .replace(/\.alpha2\.(\d+)$/, '.acts2.$1.alpha')
    .replace(/\.weight_g$/, '.weightG')
    .replace(/\.weight_v$/, '.weightV')

  // MLX-converted BiLSTM keys (*.Wx_forward / *.Wx_backward)
  key = key
    .replace(/\.(Wx|Wh|bias)_forward$/, '.forwardLstm.$1')
    .replace(/\.(Wx|Wh|bias)_backward$/, '.backwardLstm.$1')
    .replace(/\.weight_ih_l0$/, '.forwardLstm.Wx')
    .replace(/\.weight_hh_l0$/, '.forwardLstm.Wh')
    .replace(/\.weight_ih_l0_reverse$/, '.backwardLstm.Wx')
    .replace(/\.weight_hh_l0_reverse$/, '.backwardLstm.Wh')

  return key
}

export function sanitizeKokoroWeights (weights, model = null) {
  if (!isPlainObject(weights)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'sanitizeKokoroWeights() weights must be a plain object')
  }

  let targetParams = model instanceof Module
    ? model.flattenedParameters({ trainableOnly: false })
    : null

  const out = Object.create(null)
  const pendingLstmBiases = Object.create(null)
  const mappedEntries = []

  const keys = Object.keys(weights)
  for (let i = 0; i < keys.length; i++) {
    const rawKey = keys[i]
    if (hasDangerousSegment(rawKey)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `sanitizeKokoroWeights() unsafe key "${rawKey}"`)
    }

    const tensor = weights[rawKey]
    const cleanRaw = rawKey
      .replace(/^module\./, '')
      .replace(/\b(bert|bert_encoder|predictor|text_encoder|decoder)\.module\./g, '$1.')

    const lstmBiasMatch = /^(.+)\.(bias_ih_l0|bias_hh_l0|bias_ih_l0_reverse|bias_hh_l0_reverse|bias_ih_forward|bias_hh_forward|bias_ih_backward|bias_hh_backward)$/.exec(cleanRaw)
    if (lstmBiasMatch !== null) {
      const [, prefix, kind] = lstmBiasMatch
      const dir = (kind.endsWith('_reverse') || kind.endsWith('_backward')) ? 'backwardLstm' : 'forwardLstm'
      const slot = `${prefix}.${dir}.bias`
      if (!Object.hasOwn(pendingLstmBiases, slot)) {
        pendingLstmBiases[slot] = []
      }
      pendingLstmBiases[slot].push(tensor)
      continue
    }

    const mappedKey = mapSingleKokoroKey(rawKey)
    if (mappedKey === null) {
      continue
    }
    mappedEntries.push([mappedKey, tensor])
  }

  // Pre-fold any WeightNormConv* submodules whose checkpoint supplies folded `.weight` instead of `.weightV`
  if (model instanceof Module) {
    const mappedKeySet = new Set(mappedEntries.map(e => e[0]))
    let foldedAny = false
    model.applyToModules((prefix, mod) => {
      if (
        prefix.length > 0 &&
        typeof mod.foldWeightNorm === 'function' &&
        mod.isFolded === false &&
        mappedKeySet.has(`${prefix}.weight`) &&
        !mappedKeySet.has(`${prefix}.weightV`)
      ) {
        mod.foldWeightNorm()
        foldedAny = true
      }
    })
    if (foldedAny) {
      targetParams = model.flattenedParameters({ trainableOnly: false })
    }
  }

  for (let i = 0; i < mappedEntries.length; i++) {
    const [mappedKey, tensor] = mappedEntries[i]
    let finalTensor = tensor
    if (isMLXArray(tensor)) {
      if (mappedKey.endsWith('.alpha') && tensor.ndim === 3 && tensor.shape[2] === 1 && tensor.shape[1] > 1) {
        finalTensor = tidy(() => reshape(tensor, [1, 1, tensor.shape[1]]))
      } else if (mappedKey.endsWith('.weightG') && tensor.ndim === 1) {
        finalTensor = tidy(() => reshape(tensor, [tensor.shape[0], 1, 1]))
      } else if (
        targetParams !== null &&
        Object.hasOwn(targetParams, mappedKey) &&
        tensor.ndim === 3
      ) {
        const expectedShape = targetParams[mappedKey].shape
        if (
          expectedShape.length === 3 &&
          tensor.shape[0] === expectedShape[0] &&
          tensor.shape[1] !== expectedShape[1] &&
          tensor.shape[2] === expectedShape[1] &&
          tensor.shape[1] === expectedShape[2]
        ) {
          finalTensor = tidy(() => contiguous(transpose(tensor, [0, 2, 1])))
        }
      }
    }

    defineSafe(out, mappedKey, finalTensor)
  }

  const biasSlots = Object.keys(pendingLstmBiases)
  for (let i = 0; i < biasSlots.length; i++) {
    const slot = biasSlots[i]
    const parts = pendingLstmBiases[slot]
    const summed = parts.length === 1
      ? parts[0]
      : tidy(() => add(parts[0], parts[1]))
    defineSafe(out, slot, summed)
  }

  return out
}

function normalizeVoiceTensorShape (tensor, styleDim, fnName) {
  const fullDim = styleDim * 2
  if (tensor.ndim === 1 && tensor.shape[0] === fullDim) {
    return tidy(() => contiguous(reshape(tensor, [1, 1, fullDim])))
  }
  if (tensor.ndim === 2 && tensor.shape[1] === fullDim) {
    return tidy(() => contiguous(expandDims(tensor, 1)))
  }
  if (tensor.ndim === 3 && tensor.shape[1] === 1 && tensor.shape[2] === fullDim) {
    return tidy(() => contiguous(tensor))
  }
  throw new MLXError(
    ERR_CODES.SHAPE_MISMATCH,
    `${fnName}() expected voice tensor ending in ${fullDim} dims ([${fullDim}], [N, ${fullDim}], or [N, 1, ${fullDim}]), got [${tensor.shape.join(', ')}]`
  )
}

export async function loadVoice (modelDirOrSource, voiceName = DEFAULT_KOKORO_VOICE, options = {}) {
  const opts = ensurePlainOptions(options, 'loadVoice')
  const styleDim = opts.styleDim === undefined
    ? 128
    : assertPositiveInt(opts.styleDim, 'loadVoice', 'styleDim')
  const fullDim = styleDim * 2

  if (isMLXArray(modelDirOrSource)) {
    if (!modelDirOrSource.available) {
      throw new MLXError(ERR_CODES.DISPOSED, 'loadVoice() received a disposed MLXArray')
    }
    return normalizeVoiceTensorShape(modelDirOrSource, styleDim, 'loadVoice')
  }

  if (modelDirOrSource instanceof Float32Array || modelDirOrSource instanceof Float16Array) {
    if (modelDirOrSource.length === 0 || modelDirOrSource.length % fullDim !== 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `loadVoice() TypedArray length (${modelDirOrSource.length}) must be a positive multiple of ${fullDim}`
      )
    }
    const rows = modelDirOrSource.length / fullDim
    return array(modelDirOrSource, [rows, 1, fullDim])
  }

  let filePath
  let isBundledArchive = false
  if (opts.voicePath !== undefined && opts.voicePath !== null) {
    assertSafeString(opts.voicePath, 'loadVoice', 'voicePath')
    filePath = path.resolve(expandHomePath(opts.voicePath))
  } else {
    assertSafeString(modelDirOrSource, 'loadVoice', 'modelDirOrSource')
    assertSafeString(voiceName, 'loadVoice', 'voiceName')
    if (voiceName.includes('/') || voiceName.includes('\\') || voiceName.includes('..')) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `loadVoice() voiceName "${voiceName}" must be a plain identifier`)
    }

    const expandedSource = path.resolve(expandHomePath(modelDirOrSource))
    if (fs.existsSync(expandedSource) && fs.statSync(expandedSource).isFile()) {
      filePath = expandedSource
    } else {
      const resolvedDir = (opts.voiceDir !== undefined && opts.voiceDir !== null)
        ? path.resolve(expandHomePath(assertSafeString(opts.voiceDir, 'loadVoice', 'voiceDir')))
        : resolveModelDir(modelDirOrSource, {
          revision: opts.revision,
          cacheDir: opts.cacheDir
        })
      const perVoice = path.join(resolvedDir, 'voices', `${voiceName}.safetensors`)
      const rootVoice = path.join(resolvedDir, `${voiceName}.safetensors`)
      const bundledVoices = path.join(resolvedDir, 'voices.safetensors')
      if (fs.existsSync(perVoice)) {
        filePath = perVoice
      } else if (fs.existsSync(rootVoice)) {
        filePath = rootVoice
      } else if (fs.existsSync(bundledVoices)) {
        filePath = bundledVoices
        isBundledArchive = true
      } else {
        throw new MLXError(
          ERR_CODES.IO,
          `loadVoice() could not find voice "${voiceName}" in "${resolvedDir}" (checked voices/${voiceName}.safetensors and voices.safetensors)`
        )
      }
    }
  }

  using bundle = await loadSafetensors(filePath)
  if (isBundledArchive && !Object.hasOwn(bundle.tensors, voiceName)) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadVoice() voice "${voiceName}" not found inside "${filePath}"`
    )
  }
  const names = Object.keys(bundle.tensors)
  const pickedKey = Object.hasOwn(bundle.tensors, voiceName)
    ? voiceName
    : (Object.hasOwn(bundle.tensors, 'voice') ? 'voice' : names[0])
  return normalizeVoiceTensorShape(bundle.tensors[pickedKey], styleDim, 'loadVoice')
}

export function blendVoices (weightsMap, voicesMap, options = {}) {
  if (!isPlainObject(weightsMap) || !isPlainObject(voicesMap)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'blendVoices() weightsMap and voicesMap must be plain objects')
  }
  const opts = ensurePlainOptions(options, 'blendVoices')
  const styleDim = opts.styleDim === undefined
    ? 128
    : assertPositiveInt(opts.styleDim, 'blendVoices', 'styleDim')

  const entries = Object.entries(weightsMap)
  if (entries.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'blendVoices() weightsMap must contain at least one voice')
  }

  let weightSum = 0
  const pairs = []
  for (let i = 0; i < entries.length; i++) {
    const [name, w] = entries[i]
    if (DANGEROUS_KEYS.has(name) || typeof w !== 'number' || !Number.isFinite(w) || w < 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `blendVoices() weight for "${name}" must be a non-negative finite number`)
    }
    if (!Object.hasOwn(voicesMap, name)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `blendVoices() missing voice tensor for "${name}"`)
    }
    if (w > 0) {
      weightSum += w
      pairs.push([voicesMap[name], w])
    }
  }

  if (weightSum <= 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'blendVoices() sum of voice weights must be > 0')
  }

  return tidy(() => {
    let acc = null
    for (let i = 0; i < pairs.length; i++) {
      const [src, rawW] = pairs[i]
      const normW = rawW / weightSum
      const vTensor = (src instanceof Float32Array || src instanceof Float16Array)
        ? array(src, [src.length / (styleDim * 2), 1, styleDim * 2])
        : normalizeVoiceTensorShape(src, styleDim, 'blendVoices')
      const weighted = mul(vTensor.astype('float32'), normW)
      acc = acc === null ? weighted : add(acc, weighted)
    }
    return acc
  })
}

// ============================================================================
// 5. KOKORO MODEL & CHECKPOINT LOADER
// ============================================================================

export class KokoroModel extends Module {
  #disposed = false

  constructor (rawConfig = {}, options = {}) {
    super()
    const opts = ensurePlainOptions(options, 'KokoroModel')
    const cfg = normalizeKokoroConfig(rawConfig)
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'KokoroModel')

    this.bert = new CustomAlbert(cfg.n_token, cfg.plbert, { dtype })
    this.bert_encoder = new Linear(cfg.plbert.hidden_size, cfg.hidden_dim, { dtype })
    this.predictor = new ProsodyPredictor(cfg.hidden_dim, cfg.style_dim, cfg.n_layer, cfg.max_dur, { dtype })
    this.text_encoder = new KokoroTextEncoder(
      cfg.n_token,
      cfg.hidden_dim,
      cfg.text_encoder_kernel_size,
      cfg.n_layer,
      { dtype }
    )
    this.decoder = new KokoroDecoder(cfg, dtype)

    const voiceDir = opts.voiceDir === undefined || opts.voiceDir === null
      ? null
      : assertSafeString(opts.voiceDir, 'KokoroModel', 'voiceDir')
    const voicePath = opts.voicePath === undefined || opts.voicePath === null
      ? null
      : assertSafeString(opts.voicePath, 'KokoroModel', 'voicePath')

    Object.defineProperties(this, {
      config: { value: cfg, enumerable: false },
      modelType: { value: 'kokoro', enumerable: false },
      defaultVoice: { value: DEFAULT_KOKORO_VOICE, enumerable: false },
      sampleRate: { value: cfg.sample_rate, enumerable: false },
      _tokenizer: { value: opts.tokenizer ?? null, writable: true, enumerable: false },
      _modelDir: { value: opts.modelDir ?? null, writable: true, enumerable: false },
      _voiceDir: { value: voiceDir, writable: true, enumerable: false },
      _voicePath: { value: voicePath, writable: true, enumerable: false },
      _voiceCache: { value: new Map(), enumerable: false },
      _voiceInflight: { value: new Map(), enumerable: false }
    })
  }

  get dtype () {
    return this.bert_encoder.scales ? this.bert_encoder.scales.dtype : this.bert_encoder.weight.dtype
  }

  get disposed () {
    return this.#disposed
  }

  get tokenizer () {
    if (this._tokenizer === null) {
      this._tokenizer = KokoroTokenizer.fromPretrained(this._modelDir, this.config)
    }
    return this._tokenizer
  }

  set tokenizer (tok) {
    this._tokenizer = tok
  }

  async #getCachedNamedVoice (voice, options = {}) {
    assertSafeString(voice, 'KokoroModel.getVoice', 'voice')
    const effectiveVoicePath = options.voicePath ?? this._voicePath
    const effectiveVoiceDir = options.voiceDir ?? this._voiceDir
    const baseSource = effectiveVoiceDir ?? this._modelDir

    if (baseSource === null && effectiveVoicePath === null) {
      throw new MLXError(
        ERR_CODES.IO,
        `KokoroModel.getVoice("${voice}") requires a modelDir, voiceDir, voicePath, or an explicit Float32Array/MLXArray voice vector`
      )
    }

    const cacheKey = `${baseSource ?? ''}::${effectiveVoicePath ?? ''}::${voice}`
    const existing = this._voiceCache.get(cacheKey)
    if (existing !== undefined && existing.available) {
      return existing
    }

    const inflight = this._voiceInflight.get(cacheKey)
    if (inflight !== undefined) {
      return inflight
    }

    const pending = (async () => {
      const loaded = await loadVoice(baseSource ?? effectiveVoicePath, voice, {
        styleDim: this.config.style_dim,
        voiceDir: effectiveVoiceDir,
        voicePath: effectiveVoicePath
      })
      keep(loaded)
      this._voiceCache.set(cacheKey, loaded)
      return loaded
    })()

    this._voiceInflight.set(cacheKey, pending)
    try {
      return await pending
    } finally {
      this._voiceInflight.delete(cacheKey)
    }
  }

  async #resolveVoiceForSynthesis (voice, options = {}) {
    if (voice instanceof VoicePrompt) {
      const emb = voice.embedding
      if (!isMLXArray(emb)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, 'KokoroModel() VoicePrompt.embedding must be an MLXArray')
      }
      return { tensor: emb, transient: false }
    }
    if (isMLXArray(voice) || voice instanceof Float32Array || voice instanceof Float16Array) {
      const tensor = await loadVoice(voice, DEFAULT_KOKORO_VOICE, { styleDim: this.config.style_dim })
      return { tensor, transient: true }
    }
    if (isPlainObject(voice)) {
      const names = Object.keys(voice)
      const loadedMap = Object.create(null)
      for (let i = 0; i < names.length; i++) {
        const k = names[i]
        if (DANGEROUS_KEYS.has(k)) {
          throw new MLXError(ERR_CODES.INVALID_ARG, `KokoroModel.getVoice() unsafe blend key "${k}"`)
        }
        defineSafe(loadedMap, k, await this.#getCachedNamedVoice(k, options))
      }
      const tensor = blendVoices(voice, loadedMap, { styleDim: this.config.style_dim })
      return { tensor, transient: true }
    }
    const cached = await this.#getCachedNamedVoice(voice, options)
    return { tensor: cached, transient: false }
  }

  async getVoice (voice = DEFAULT_KOKORO_VOICE, options = {}) {
    const opts = ensurePlainOptions(options, 'KokoroModel.getVoice')
    const { tensor, transient } = await this.#resolveVoiceForSynthesis(voice, opts)
    if (transient) {
      return tensor
    }
    return tidy(() => contiguous(tensor.add(0)))
  }

  async encodeVoicePrompt (voice = DEFAULT_KOKORO_VOICE, options = {}) {
    const opts = ensurePlainOptions(options, 'KokoroModel.encodeVoicePrompt')
    const embedding = await this.getVoice(voice, opts)
    return new VoicePrompt({
      modelType: 'kokoro',
      voice: typeof voice === 'string' ? voice : (opts.label ?? 'custom'),
      refText: opts.refText ?? null,
      sampleRate: this.sampleRate,
      embedding,
      metadata: opts.metadata ?? null
    })
  }

  splitText (text, options = {}) {
    const opts = ensurePlainOptions(options, 'KokoroModel.splitText')
    return splitTextIntoChunks(text, {
      maxPhonemes: opts.maxPhonemes ?? 450,
      phonemes: opts.phonemes === true,
      lexicon: opts.lexicon ?? null
    })
  }

  async synthesizeChunk (chunk, options = {}) {
    const opts = ensurePlainOptions(options, 'KokoroModel.synthesizeChunk')
    const chunkIpa = typeof chunk?.phonemes === 'string' && chunk.phonemes.length > 0
      ? chunk.phonemes
      : phonemize(String(chunk?.text ?? ''), {
        phonemes: opts.phonemes === true,
        lexicon: opts.lexicon ?? null
      })
    const audio = await this.synthesizePhonemes(chunkIpa, opts)
    return { audio, phonemes: chunkIpa }
  }

  selectStyleVector (voicePackTensor, phonemeCount) {
    const styleDim = this.config.style_dim
    const targetDtype = this.bert_encoder.scales?.dtype ?? this.bert_encoder.weight.dtype
    return tidy(() => {
      const normalized = normalizeVoiceTensorShape(voicePackTensor, styleDim, 'KokoroModel.selectStyleVector')
      const idx = Math.min(Math.max(phonemeCount - 1, 0), normalized.shape[0] - 1)
      const row = squeeze(slice(normalized, [idx, 0, 0], [idx + 1, 1, styleDim * 2]), 1)
      return matchDtype(row, targetDtype)
    })
  }

  forwardFromIds (tokenIds, refStyle, options = {}) {
    const opts = ensurePlainOptions(options, 'KokoroModel.forwardFromIds')
    const speed = opts.speed === undefined
      ? 1.0
      : assertPositiveFinite(opts.speed, 'KokoroModel.forwardFromIds', 'speed')
    const seed = opts.seed === undefined ? 0 : opts.seed

    const idsArr = Array.isArray(tokenIds) || tokenIds instanceof Int32Array
      ? Int32Array.from(tokenIds)
      : null
    if (idsArr === null || idsArr.length < 3) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'KokoroModel.forwardFromIds() tokenIds must contain at least [0, phonemeId, 0]'
      )
    }

    const styleDim = this.config.style_dim
    return tidy(() => {
      const inputIds = array(idsArr, [1, idsArr.length], { dtype: 'int32' })
      const computeDtype = this.bert_encoder.scales?.dtype ?? this.bert_encoder.weight.dtype
      const ref2d = matchDtype(
        refStyle.ndim === 1 ? expandDims(refStyle, 0) : refStyle,
        computeDtype
      )
      if (ref2d.ndim !== 2 || ref2d.shape[0] !== 1 || ref2d.shape[1] !== styleDim * 2) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `KokoroModel.forwardFromIds() refStyle must have shape [1, ${styleDim * 2}] or [${styleDim * 2}]`
        )
      }

      const decoderStyle = slice(ref2d, [0, 0], [1, styleDim])
      const predictorStyle = slice(ref2d, [0, styleDim], [1, styleDim * 2])

      const dEn = this.bert_encoder(this.bert(inputIds))
      const { en, alignMatrix } = this.predictor.predictDurations(dEn, predictorStyle, speed)
      const { f0, n } = this.predictor.predictF0AndN(en, predictorStyle)

      const tEn = this.text_encoder(inputIds)
      const asr = matmul(alignMatrix, tEn)
      const wav2d = this.decoder(asr, f0, n, decoderStyle, seed)
      return squeeze(wav2d, 0)
    })
  }

  forward (inputIds, refStyle, options = {}) {
    if (!isMLXArray(inputIds) || !inputIds.available || (inputIds.ndim !== 1 && inputIds.ndim !== 2)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'KokoroModel.forward() inputIds must be a live 1D [seqLen] or 2D [1, seqLen] int32 MLXArray'
      )
    }
    const flatIds = Int32Array.from(inputIds.toTypedArray(), Number)
    return this.forwardFromIds(flatIds, refStyle, options)
  }

  async synthesizePhonemes (phonemeStr, options = {}) {
    const opts = ensurePlainOptions(options, 'KokoroModel.synthesizePhonemes')
    const speed = opts.speed === undefined
      ? 1.0
      : assertPositiveFinite(opts.speed, 'KokoroModel.synthesizePhonemes', 'speed')
    const seed = opts.seed === undefined ? 0 : opts.seed
    const voiceInput = opts.voice === undefined ? DEFAULT_KOKORO_VOICE : opts.voice
    const signal = opts.signal === undefined || opts.signal === null ? null : opts.signal
    if (signal !== null) {
      if (typeof signal.aborted !== 'boolean' || typeof signal.addEventListener !== 'function') {
        throw new MLXError(ERR_CODES.INVALID_ARG, 'KokoroModel.synthesizePhonemes() signal must be an AbortSignal')
      }
      if (signal.aborted) {
        throw new MLXError(ERR_CODES.IO, 'KokoroModel.synthesizePhonemes() aborted')
      }
    }

    const adaptedPhonemes = (this.config.vocab !== null && !Object.hasOwn(this.config.vocab, 'B'))
      ? phonemeStr
        .replace(/eɪ/g, 'A')
        .replace(/aɪ/g, 'I')
        .replace(/oʊ/g, 'O')
        .replace(/aʊ/g, 'W')
        .replace(/ɔɪ/g, 'Y')
      : phonemeStr

    const tokenIds = this.tokenizer.encode(adaptedPhonemes, { addSpecialTokens: true, truncate: true })
    if (tokenIds.length <= 2) {
      return new Float32Array(0)
    }

    const phonemeCount = tokenIds.length - 2
    const { tensor: voicePack, transient: isTransientVoice } = await this.#resolveVoiceForSynthesis(voiceInput, {
      voiceDir: opts.voiceDir,
      voicePath: opts.voicePath
    })

    try {
      using pcm = tidy(() => {
        const refStyle = this.selectStyleVector(voicePack, phonemeCount)
        return this.forwardFromIds(tokenIds, refStyle, { speed, seed })
      })
      try {
        await evalAsync(pcm, signal !== null ? { signal } : {})
      } catch (err) {
        if (signal?.aborted || err?.name === 'AbortError') {
          throw new MLXError(ERR_CODES.IO, 'KokoroModel.synthesizePhonemes() aborted', { cause: err })
        }
        throw err
      }
      return pcm.toFloat32Array()
    } finally {
      if (isTransientVoice) {
        voicePack.dispose()
      }
    }
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    for (const tensor of this._voiceCache.values()) {
      if (tensor.available) {
        tensor.dispose()
      }
    }
    this._voiceCache.clear()
    return super.dispose()
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

export async function loadKokoro (modelPathOrId = DEFAULT_KOKORO_MODEL, options = {}) {
  assertSafeString(modelPathOrId, 'loadKokoro', 'modelPathOrId')
  const opts = ensurePlainOptions(options, 'loadKokoro')

  const resolveOpts = {}
  if (opts.revision !== undefined) resolveOpts.revision = opts.revision
  if (opts.cacheDir !== undefined) resolveOpts.cacheDir = opts.cacheDir

  const modelDir = resolveModelDir(modelPathOrId, resolveOpts)
  const configPath = path.join(modelDir, 'config.json')
  if (!fs.existsSync(configPath)) {
    throw new MLXError(ERR_CODES.IO, `loadKokoro() missing config.json in "${modelDir}"`)
  }

  let rawConfig
  try {
    rawConfig = JSON.parse(fs.readFileSync(configPath, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadKokoro() failed to parse "${configPath}": ${err.message}`,
      { cause: err }
    )
  }

  let weightSource = null
  if (
    fs.existsSync(path.join(modelDir, 'model.safetensors')) ||
    fs.existsSync(path.join(modelDir, 'model.safetensors.index.json'))
  ) {
    weightSource = modelDir
  } else if (fs.existsSync(path.join(modelDir, 'kokoro-v1_0.safetensors'))) {
    weightSource = path.join(modelDir, 'kokoro-v1_0.safetensors')
  } else if (fs.existsSync(path.join(modelDir, 'weights.safetensors'))) {
    weightSource = path.join(modelDir, 'weights.safetensors')
  } else {
    throw new MLXError(
      ERR_CODES.IO,
      `loadKokoro() found no model.safetensors, kokoro-v1_0.safetensors, or weights.safetensors in "${modelDir}"`
    )
  }

  const model = new KokoroModel(rawConfig, {
    dtype: opts.dtype ?? 'float32',
    modelDir,
    voiceDir: opts.voiceDir,
    voicePath: opts.voicePath
  })

  try {
    await loadWeights(model, weightSource, {
      strict: opts.strict ?? true,
      dtype: opts.dtype ?? null,
      quantization: opts.quantization ?? model.config.quantization ?? null,
      sanitize: w => sanitizeKokoroWeights(w, model)
    })
  } catch (err) {
    model.dispose()
    throw err
  }

  if (opts.foldWeightNorm !== false) {
    model.applyToModules((_prefix, mod) => {
      if (typeof mod.foldWeightNorm === 'function') {
        mod.foldWeightNorm()
      }
    })
  }

  model.eval()
  return model
}

registerTtsModel('kokoro', loadKokoro)

export {
  VoicePrompt,
  TtsPipeline,
  isTtsModel,
  registerTtsModel,
  unregisterTtsModel,
  listTtsModelTypes,
  resolveTtsModelType,
  loadTtsModel,
  synthesizeStream,
  synthesizeKokoro,
  synthesize
}
