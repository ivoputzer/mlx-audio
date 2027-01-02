import fs from 'node:fs'
import path from 'node:path'
import {
  ERR_CODES,
  MLXError,
  add,
  array,
  contiguous,
  expandDims,
  isMLXArray,
  keep,
  matmul,
  mul,
  reshape,
  slice,
  softmax,
  squeeze,
  tidy,
  transpose,
  zeros
} from 'mlx-core'
import { fastScaledDotProductAttention, gelu } from 'mlx-core/fast'
import {
  Conv1d,
  Embedding,
  KVCache,
  LayerNorm,
  Linear,
  Module,
  ModuleList
} from 'mlx-nn'
import { loadWeights, resolveModelDir } from 'mlx-nn/io'
import { WhisperTokenizer } from './tokenizer.js'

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

export function sinusoids (length, channels, maxTimescale = 10000) {
  assertPositiveInt(length, 'sinusoids', 'length')
  assertPositiveInt(channels, 'sinusoids', 'channels')
  if (channels % 2 !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `sinusoids() channels (${channels}) must be an even integer`
    )
  }

  const half = channels / 2
  const logIncrement = half > 1 ? Math.log(maxTimescale) / (half - 1) : 0
  const invTimescales = new Float64Array(half)
  for (let j = 0; j < half; j++) {
    invTimescales[j] = Math.exp(-logIncrement * j)
  }

  const data = new Float32Array(length * channels)
  for (let pos = 0; pos < length; pos++) {
    const rowBase = pos * channels
    for (let j = 0; j < half; j++) {
      const angle = pos * invTimescales[j]
      data[rowBase + j] = Math.sin(angle)
      data[rowBase + half + j] = Math.cos(angle)
    }
  }
  return array(data, [length, channels], { dtype: 'float32' })
}

export function normalizeWhisperConfig (rawConfig) {
  if (!isPlainObject(rawConfig)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeWhisperConfig() config must be a plain object')
  }

  const dModel = rawConfig.d_model
  const nMels = assertPositiveInt(
    rawConfig.n_mels ?? rawConfig.num_mel_bins ?? 80,
    'normalizeWhisperConfig',
    'n_mels'
  )
  const nAudioCtx = assertPositiveInt(
    rawConfig.n_audio_ctx ?? rawConfig.max_source_positions ?? 1500,
    'normalizeWhisperConfig',
    'n_audio_ctx'
  )
  const nAudioState = assertPositiveInt(
    rawConfig.n_audio_state ?? dModel ?? 384,
    'normalizeWhisperConfig',
    'n_audio_state'
  )
  const nAudioHead = assertPositiveInt(
    rawConfig.n_audio_head ?? rawConfig.encoder_attention_heads ?? 6,
    'normalizeWhisperConfig',
    'n_audio_head'
  )
  const nAudioLayer = assertPositiveInt(
    rawConfig.n_audio_layer ?? rawConfig.encoder_layers ?? 4,
    'normalizeWhisperConfig',
    'n_audio_layer'
  )
  const nVocab = assertPositiveInt(
    rawConfig.n_vocab ?? rawConfig.vocab_size ?? 51865,
    'normalizeWhisperConfig',
    'n_vocab'
  )
  const nTextCtx = assertPositiveInt(
    rawConfig.n_text_ctx ?? rawConfig.max_target_positions ?? 448,
    'normalizeWhisperConfig',
    'n_text_ctx'
  )
  const nTextState = assertPositiveInt(
    rawConfig.n_text_state ?? dModel ?? nAudioState,
    'normalizeWhisperConfig',
    'n_text_state'
  )
  const nTextHead = assertPositiveInt(
    rawConfig.n_text_head ?? rawConfig.decoder_attention_heads ?? nAudioHead,
    'normalizeWhisperConfig',
    'n_text_head'
  )
  const nTextLayer = assertPositiveInt(
    rawConfig.n_text_layer ?? rawConfig.decoder_layers ?? 4,
    'normalizeWhisperConfig',
    'n_text_layer'
  )

  if (nAudioState % 2 !== 0 || nAudioState % nAudioHead !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeWhisperConfig() n_audio_state (${nAudioState}) must be even and divisible by n_audio_head (${nAudioHead})`
    )
  }
  if (nTextState % nTextHead !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeWhisperConfig() n_text_state (${nTextState}) must be divisible by n_text_head (${nTextHead})`
    )
  }

  const quantization = isPlainObject(rawConfig.quantization)
    ? { ...rawConfig.quantization }
    : (isPlainObject(rawConfig.quantization_config) ? { ...rawConfig.quantization_config } : null)

  let alignmentHeads = null
  const rawAlignmentHeads = rawConfig.alignment_heads ?? rawConfig.alignmentHeads
  if (Array.isArray(rawAlignmentHeads) && rawAlignmentHeads.length > 0) {
    const validPairs = []
    for (let i = 0; i < rawAlignmentHeads.length; i++) {
      const pair = rawAlignmentHeads[i]
      if (
        Array.isArray(pair) &&
        pair.length === 2 &&
        Number.isInteger(pair[0]) &&
        Number.isInteger(pair[1]) &&
        pair[0] >= 0 &&
        pair[0] < nTextLayer &&
        pair[1] >= 0 &&
        pair[1] < nTextHead
      ) {
        validPairs.push(Object.freeze([pair[0], pair[1]]))
      }
    }
    if (validPairs.length > 0) {
      alignmentHeads = Object.freeze(validPairs)
    }
  }

  return Object.freeze({
    n_mels: nMels,
    n_audio_ctx: nAudioCtx,
    n_audio_state: nAudioState,
    n_audio_head: nAudioHead,
    n_audio_layer: nAudioLayer,
    n_vocab: nVocab,
    n_text_ctx: nTextCtx,
    n_text_state: nTextState,
    n_text_head: nTextHead,
    n_text_layer: nTextLayer,
    alignment_heads: alignmentHeads,
    quantization
  })
}

const HF_PROJ_MAP = Object.freeze({
  q_proj: 'query',
  k_proj: 'key',
  v_proj: 'value',
  out_proj: 'out'
})

function mapWhisperWeightKey (rawKey) {
  let key = rawKey
  let isHf = false

  if (key.startsWith('model.')) {
    key = key.slice('model.'.length)
    isHf = true
  }

  if (key === 'alignment_heads' || key === 'encoder.embed_positions.weights') {
    return { mappedKey: null, isHf }
  }

  if (key === 'proj_out.weight') {
    return { mappedKey: 'proj_out.weight', isHf: true }
  }

  if (key === 'encoder._positional_embedding' || key === 'encoder.embed_positions.weight') {
    return { mappedKey: 'encoder.positional_embedding', isHf: key.includes('embed_positions') || isHf }
  }
  if (key === 'decoder.embed_positions.weight') {
    return { mappedKey: 'decoder.positional_embedding', isHf: true }
  }
  if (key.startsWith('decoder.embed_tokens.')) {
    return {
      mappedKey: `decoder.token_embedding.${key.slice('decoder.embed_tokens.'.length)}`,
      isHf: true
    }
  }
  if (key.startsWith('encoder.layer_norm.')) {
    return {
      mappedKey: `encoder.ln_post.${key.slice('encoder.layer_norm.'.length)}`,
      isHf: true
    }
  }
  if (key.startsWith('decoder.layer_norm.')) {
    return {
      mappedKey: `decoder.ln.${key.slice('decoder.layer_norm.'.length)}`,
      isHf: true
    }
  }

  // Hugging Face encoder/decoder transformer layers
  const hfLayerMatch = /^(encoder|decoder)\.layers\.(\d+)\.(.+)$/.exec(key)
  if (hfLayerMatch !== null) {
    const [, side, idx, rest] = hfLayerMatch
    const attnMatch = /^(self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|out_proj)\.(.+)$/.exec(rest)
    if (attnMatch !== null) {
      const attnSlot = attnMatch[1] === 'self_attn' ? 'attn' : 'cross_attn'
      const projSlot = HF_PROJ_MAP[attnMatch[2]]
      return {
        mappedKey: `${side}.blocks.${idx}.${attnSlot}.${projSlot}.${attnMatch[3]}`,
        isHf: true
      }
    }
    if (rest.startsWith('self_attn_layer_norm.')) {
      return {
        mappedKey: `${side}.blocks.${idx}.attn_ln.${rest.slice('self_attn_layer_norm.'.length)}`,
        isHf: true
      }
    }
    if (rest.startsWith('encoder_attn_layer_norm.')) {
      return {
        mappedKey: `${side}.blocks.${idx}.cross_attn_ln.${rest.slice('encoder_attn_layer_norm.'.length)}`,
        isHf: true
      }
    }
    if (rest.startsWith('fc1.')) {
      return {
        mappedKey: `${side}.blocks.${idx}.mlp1.${rest.slice('fc1.'.length)}`,
        isHf: true
      }
    }
    if (rest.startsWith('fc2.')) {
      return {
        mappedKey: `${side}.blocks.${idx}.mlp2.${rest.slice('fc2.'.length)}`,
        isHf: true
      }
    }
    if (rest.startsWith('final_layer_norm.')) {
      return {
        mappedKey: `${side}.blocks.${idx}.mlp_ln.${rest.slice('final_layer_norm.'.length)}`,
        isHf: true
      }
    }
  }

  // OpenAI PyTorch / older MLX Sequential MLP naming: blocks.<i>.mlp.{0,2}.*
  const seqMlpMatch = /^(encoder|decoder)\.blocks\.(\d+)\.mlp\.(0|2)\.(.+)$/.exec(key)
  if (seqMlpMatch !== null) {
    const mlpSlot = seqMlpMatch[3] === '0' ? 'mlp1' : 'mlp2'
    return {
      mappedKey: `${seqMlpMatch[1]}.blocks.${seqMlpMatch[2]}.${mlpSlot}.${seqMlpMatch[4]}`,
      isHf
    }
  }

  return { mappedKey: key, isHf }
}

export function sanitizeWhisperWeights (weights, model = null) {
  if (!isPlainObject(weights)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'sanitizeWhisperWeights() weights must be a plain object')
  }

  const out = Object.create(null)
  let projOutFallback = null

  const keys = Object.keys(weights)
  for (let i = 0; i < keys.length; i++) {
    const rawKey = keys[i]
    if (hasDangerousSegment(rawKey)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `sanitizeWhisperWeights() unsafe key "${rawKey}"`
      )
    }

    const tensor = weights[rawKey]
    if (rawKey === 'alignment_heads' && model !== null && isMLXArray(tensor) && tensor.ndim === 2 && tensor.shape[1] === 2) {
      const flat = tidy(() => tensor.astype('float32').toFloat32Array())
      const pairs = []
      for (let p = 0; p < flat.length; p += 2) {
        const l = Math.trunc(flat[p])
        const h = Math.trunc(flat[p + 1])
        if (l >= 0 && l < model.config.n_text_layer && h >= 0 && h < model.config.n_text_head) {
          pairs.push(Object.freeze([l, h]))
        }
      }
      if (pairs.length > 0) {
        model._alignmentHeads = Object.freeze(pairs)
      }
      continue
    }

    const { mappedKey, isHf } = mapWhisperWeightKey(rawKey)
    if (mappedKey === null) {
      continue
    }
    if (mappedKey === 'proj_out.weight') {
      projOutFallback = tensor
      continue
    }

    let finalTensor = tensor
    if (
      (mappedKey === 'encoder.conv1.weight' || mappedKey === 'encoder.conv2.weight') &&
      isMLXArray(tensor) &&
      tensor.ndim === 3 &&
      (isHf || (tensor.shape[2] === 3 && tensor.shape[1] !== 3))
    ) {
      // Convert PyTorch Conv1d [C_out, C_in, K=3] -> MLX Conv1d [C_out, K=3, C_in]
      finalTensor = tidy(() => contiguous(transpose(tensor, [0, 2, 1])))
    }

    defineSafe(out, mappedKey, finalTensor)
  }

  if (projOutFallback !== null && !Object.hasOwn(out, 'decoder.token_embedding.weight')) {
    defineSafe(out, 'decoder.token_embedding.weight', projOutFallback)
  }

  // Some mlx-community Whisper checkpoints compute fixed sinusoidal encoder positions dynamically
  if (
    model !== null &&
    !Object.hasOwn(out, 'encoder.positional_embedding') &&
    isMLXArray(model?.encoder?.positional_embedding)
  ) {
    const convWeight = out['encoder.conv1.weight']
    const targetPos = isMLXArray(convWeight) && convWeight.dtype !== model.encoder.positional_embedding.dtype
      ? tidy(() => model.encoder.positional_embedding.astype(convWeight.dtype))
      : model.encoder.positional_embedding
    defineSafe(out, 'encoder.positional_embedding', targetPos)
  }

  return out
}

export class WhisperDecoderCache {
  #disposed = false

  constructor (numLayers) {
    assertPositiveInt(numLayers, 'WhisperDecoderCache', 'numLayers')
    this.numLayers = numLayers
    this.selfCaches = Array.from({ length: numLayers }, () => new KVCache({ step: 64 }))
    this.crossCaches = Array.from({ length: numLayers }, () => ({ keys: null, values: null }))
  }

  get offset () {
    return this.selfCaches[0].offset
  }

  get disposed () {
    return this.#disposed
  }

  reset () {
    for (let i = 0; i < this.numLayers; i++) {
      this.selfCaches[i].reset()
      const slot = this.crossCaches[i]
      if (slot.keys !== null && slot.keys.available) slot.keys.dispose()
      if (slot.values !== null && slot.values.available) slot.values.dispose()
      slot.keys = null
      slot.values = null
    }
    return this
  }

  dispose () {
    if (this.#disposed) {
      return false
    }
    this.#disposed = true
    for (let i = 0; i < this.numLayers; i++) {
      this.selfCaches[i].dispose()
      const slot = this.crossCaches[i]
      if (slot.keys !== null && slot.keys.available) slot.keys.dispose()
      if (slot.values !== null && slot.values.available) slot.values.dispose()
      slot.keys = null
      slot.values = null
    }
    return true
  }

  [Symbol.dispose] () {
    this.dispose()
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

export class MultiHeadCrossAttention extends Module {
  constructor (nState, nHead, options = {}) {
    super()
    assertPositiveInt(nState, 'MultiHeadCrossAttention', 'nState')
    assertPositiveInt(nHead, 'MultiHeadCrossAttention', 'nHead')
    if (nState % nHead !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `MultiHeadCrossAttention() nState (${nState}) must be divisible by nHead (${nHead})`
      )
    }
    const dtype = options.dtype ?? 'float32'
    const headDim = nState / nHead

    this.query = new Linear(nState, nState, { bias: true, dtype })
    this.key = new Linear(nState, nState, { bias: false, dtype })
    this.value = new Linear(nState, nState, { bias: true, dtype })
    this.out = new Linear(nState, nState, { bias: true, dtype })

    Object.defineProperties(this, {
      nState: { value: nState, enumerable: false },
      nHead: { value: nHead, enumerable: false },
      headDim: { value: headDim, enumerable: false },
      scale: { value: 1 / Math.sqrt(headDim), enumerable: false }
    })
  }

  forward (x, xa = null, options = {}) {
    const {
      mask = null,
      selfCache = null,
      crossCache = null,
      returnAttentionWeights = false
    } = options
    const [batch, qLen] = x.shape

    return tidy(() => {
      const q = transpose(
        reshape(this.query(x), [batch, qLen, this.nHead, this.headDim]),
        [0, 2, 1, 3]
      )

      let k
      let v
      if (xa === null) {
        let rawK = transpose(
          reshape(this.key(x), [batch, qLen, this.nHead, this.headDim]),
          [0, 2, 1, 3]
        )
        let rawV = transpose(
          reshape(this.value(x), [batch, qLen, this.nHead, this.headDim]),
          [0, 2, 1, 3]
        )
        if (selfCache !== null) {
          const updated = selfCache.updateAndFetch(rawK, rawV)
          rawK = updated[0]
          rawV = updated[1]
        }
        k = rawK
        v = rawV
      } else if (crossCache !== null && crossCache.keys !== null) {
        k = crossCache.keys
        v = crossCache.values
      } else {
        const kvLen = xa.shape[1]
        k = transpose(
          reshape(this.key(xa), [batch, kvLen, this.nHead, this.headDim]),
          [0, 2, 1, 3]
        )
        v = transpose(
          reshape(this.value(xa), [batch, kvLen, this.nHead, this.headDim]),
          [0, 2, 1, 3]
        )
        if (crossCache !== null) {
          keep(k)
          keep(v)
          crossCache.keys = k
          crossCache.values = v
        }
      }

      if (returnAttentionWeights) {
        const scores = mul(matmul(q, transpose(k, [0, 1, 3, 2])), this.scale)
        const weights = softmax(scores, { axis: -1 })
        const attn = matmul(weights, v)
        const merged = reshape(
          contiguous(transpose(attn, [0, 2, 1, 3])),
          [batch, qLen, this.nState]
        )
        return [this.out(merged), weights]
      }

      const sdpaOpts = { scale: this.scale }
      if (mask === 'causal') {
        sdpaOpts.maskMode = 'causal'
      } else if (mask !== null) {
        sdpaOpts.mask = mask
      }

      const attn = fastScaledDotProductAttention(q, k, v, sdpaOpts)
      const merged = reshape(
        contiguous(transpose(attn, [0, 2, 1, 3])),
        [batch, qLen, this.nState]
      )
      return this.out(merged)
    })
  }
}

export class ResidualAttentionBlock extends Module {
  constructor (nState, nHead, { crossAttention = false, dtype = 'float32' } = {}) {
    super()
    this.attn = new MultiHeadCrossAttention(nState, nHead, { dtype })
    this.attn_ln = new LayerNorm(nState, { dtype })

    if (crossAttention) {
      this.cross_attn = new MultiHeadCrossAttention(nState, nHead, { dtype })
      this.cross_attn_ln = new LayerNorm(nState, { dtype })
    }

    const nMlp = nState * 4
    this.mlp1 = new Linear(nState, nMlp, { bias: true, dtype })
    this.mlp2 = new Linear(nMlp, nState, { bias: true, dtype })
    this.mlp_ln = new LayerNorm(nState, { dtype })

    Object.defineProperty(this, 'hasCrossAttention', {
      value: Boolean(crossAttention),
      enumerable: false
    })
  }

  forward (x, xa = null, options = {}) {
    const {
      mask = null,
      selfCache = null,
      crossCache = null,
      returnCrossAttentionWeights = false
    } = options
    return tidy(() => {
      let h = add(x, this.attn(this.attn_ln(x), null, { mask, selfCache }))
      let crossWeights = null
      if (this.hasCrossAttention && xa !== null) {
        if (returnCrossAttentionWeights) {
          const [cOut, cWeights] = this.cross_attn(this.cross_attn_ln(h), xa, {
            crossCache,
            returnAttentionWeights: true
          })
          h = add(h, cOut)
          crossWeights = cWeights
        } else {
          h = add(h, this.cross_attn(this.cross_attn_ln(h), xa, { crossCache }))
        }
      }
      const ffn = this.mlp2(gelu(this.mlp1(this.mlp_ln(h))))
      const out = add(h, ffn)
      return returnCrossAttentionWeights ? [out, crossWeights] : out
    })
  }
}

export class AudioEncoder extends Module {
  constructor (nMels, nCtx, nState, nHead, nLayer, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    this.conv1 = new Conv1d(nMels, nState, 3, { padding: 1, dtype })
    this.conv2 = new Conv1d(nState, nState, 3, { stride: 2, padding: 1, dtype })
    this.positional_embedding = dtype === 'float32'
      ? sinusoids(nCtx, nState)
      : tidy(() => sinusoids(nCtx, nState).astype(dtype))
    this.blocks = new ModuleList(
      Array.from({ length: nLayer }, () => new ResidualAttentionBlock(nState, nHead, { crossAttention: false, dtype }))
    )
    this.ln_post = new LayerNorm(nState, { dtype })

    Object.defineProperties(this, {
      nMels: { value: nMels, enumerable: false },
      nCtx: { value: nCtx, enumerable: false },
      nState: { value: nState, enumerable: false },
      nHead: { value: nHead, enumerable: false },
      nLayer: { value: nLayer, enumerable: false }
    })
  }

  forward (x) {
    if (!isMLXArray(x) || (x.ndim !== 2 && x.ndim !== 3)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'AudioEncoder.forward() expects a 2D [nFrames, nMels] or 3D [batch, nFrames, nMels] MLXArray'
      )
    }
    const lastDim = x.shape[x.ndim - 1]
    if (lastDim !== this.nMels) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `AudioEncoder.forward() expected n_mels=${this.nMels}, got ${lastDim}`
      )
    }

    return tidy(() => {
      const batched = x.ndim === 2 ? expandDims(x, 0) : x
      const weightDtype = this.conv1.weight.dtype
      const input = batched.dtype === weightDtype ? batched : batched.astype(weightDtype)
      let h = gelu(this.conv1(input))
      h = gelu(this.conv2(h))

      const outFrames = h.shape[1]
      if (outFrames > this.nCtx) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `AudioEncoder.forward() downsampled frame count (${outFrames}) exceeds n_audio_ctx (${this.nCtx})`
        )
      }

      const posSlice = outFrames === this.nCtx
        ? this.positional_embedding
        : slice(this.positional_embedding, [0, 0], [outFrames, this.nState])

      h = add(h, posSlice)
      for (const block of this.blocks) {
        h = block(h)
      }
      return this.ln_post(h)
    })
  }
}

function buildOffsetCausalMask (qLen, offset, dtype) {
  const kLen = offset + qLen
  const maskData = new Float32Array(qLen * kLen)
  for (let i = 0; i < qLen; i++) {
    const maxAllowed = offset + i
    const rowBase = i * kLen
    for (let j = maxAllowed + 1; j < kLen; j++) {
      maskData[rowBase + j] = -1e9
    }
  }
  const mask = array(maskData, [1, 1, qLen, kLen], { dtype: 'float32' })
  return dtype === 'float32' ? mask : mask.astype(dtype)
}

export class TextDecoder extends Module {
  constructor (nVocab, nCtx, nState, nHead, nLayer, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    this.token_embedding = new Embedding(nVocab, nState, { dtype })
    this.positional_embedding = zeros([nCtx, nState], { dtype })
    this.blocks = new ModuleList(
      Array.from({ length: nLayer }, () => new ResidualAttentionBlock(nState, nHead, { crossAttention: true, dtype }))
    )
    this.ln = new LayerNorm(nState, { dtype })

    Object.defineProperties(this, {
      nVocab: { value: nVocab, enumerable: false },
      nCtx: { value: nCtx, enumerable: false },
      nState: { value: nState, enumerable: false },
      nHead: { value: nHead, enumerable: false },
      nLayer: { value: nLayer, enumerable: false }
    })
  }

  forward (x, xa, options = {}) {
    if (!isMLXArray(x) || (x.ndim !== 1 && x.ndim !== 2)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'TextDecoder.forward() tokens must be a 1D [seqLen] or 2D [batch, seqLen] MLXArray'
      )
    }
    if (!isMLXArray(xa) || xa.ndim !== 3) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'TextDecoder.forward() xa must be a 3D [batch, audioFrames, nState] MLXArray'
      )
    }

    const cache = options.cache ?? null
    const returnCrossAttentions = Boolean(options.returnCrossAttentions ?? false)
    const was1d = x.ndim === 1
    const seqLen = was1d ? x.shape[0] : x.shape[1]
    const offset = cache !== null ? cache.offset : 0

    if (seqLen < 1 || offset + seqLen > this.nCtx) {
      throw new MLXError(
        ERR_CODES.OUT_OF_BOUNDS,
        `TextDecoder.forward() token window [${offset}..${offset + seqLen}] exceeds n_text_ctx (${this.nCtx})`
      )
    }

    return tidy(() => {
      const tokens2d = was1d ? expandDims(x, 0) : x
      const tokenEmb = this.token_embedding(tokens2d)
      const posEmb = slice(this.positional_embedding, [offset, 0], [offset + seqLen, this.nState])
      let h = add(tokenEmb, posEmb)

      let mask = null
      if (seqLen > 1) {
        mask = offset === 0 ? 'causal' : buildOffsetCausalMask(seqLen, offset, h.dtype)
      }

      const crossAttentions = returnCrossAttentions ? new Array(this.nLayer) : null
      for (let i = 0; i < this.nLayer; i++) {
        const selfCache = cache !== null ? cache.selfCaches[i] : null
        const crossCache = cache !== null ? cache.crossCaches[i] : null
        if (returnCrossAttentions) {
          const [nextH, crossW] = this.blocks[i](h, xa, {
            mask,
            selfCache,
            crossCache,
            returnCrossAttentionWeights: true
          })
          h = nextH
          crossAttentions[i] = was1d ? squeeze(crossW, 0) : crossW
        } else {
          h = this.blocks[i](h, xa, { mask, selfCache, crossCache })
        }
      }

      h = this.ln(h)
      const rawLogits = this.token_embedding.asLinear(h)
      const logits = was1d ? squeeze(rawLogits, 0) : rawLogits
      return returnCrossAttentions ? { logits, crossAttentions } : logits
    })
  }
}

export class Whisper extends Module {
  constructor (config, options = {}) {
    super()
    const normCfg = normalizeWhisperConfig(config)
    const dtype = options.dtype ?? 'float32'

    this.encoder = new AudioEncoder(
      normCfg.n_mels,
      normCfg.n_audio_ctx,
      normCfg.n_audio_state,
      normCfg.n_audio_head,
      normCfg.n_audio_layer,
      { dtype }
    )
    this.decoder = new TextDecoder(
      normCfg.n_vocab,
      normCfg.n_text_ctx,
      normCfg.n_text_state,
      normCfg.n_text_head,
      normCfg.n_text_layer,
      { dtype }
    )

    Object.defineProperties(this, {
      config: { value: normCfg, enumerable: false },
      _alignmentHeads: { value: normCfg.alignment_heads, writable: true, enumerable: false },
      _tokenizer: { value: options.tokenizer ?? null, writable: true, enumerable: false },
      _modelDir: { value: options.modelDir ?? null, writable: true, enumerable: false }
    })
  }

  get alignmentHeads () {
    return this._alignmentHeads
  }

  get tokenizer () {
    if (this._tokenizer === null) {
      this._tokenizer = WhisperTokenizer.fromPretrained(this._modelDir, this.config)
    }
    return this._tokenizer
  }

  set tokenizer (tok) {
    this._tokenizer = tok
  }

  get isMultilingual () {
    return this.config.n_vocab >= 51865 || this.tokenizer.isMultilingual
  }

  createCache () {
    return new WhisperDecoderCache(this.config.n_text_layer)
  }

  encode (mel) {
    return this.encoder(mel)
  }

  decode (tokens, audioFeatures, options = {}) {
    return this.decoder(tokens, audioFeatures, options)
  }

  forward (mel, tokens) {
    return tidy(() => {
      const xa = this.encoder(mel)
      return this.decoder(tokens, xa)
    })
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

export async function loadWhisper (repoOrPath, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'loadWhisper() options must be a plain object')
  }

  const resolveOpts = {}
  if (options.revision !== undefined) resolveOpts.revision = options.revision
  if (options.cacheDir !== undefined) resolveOpts.cacheDir = options.cacheDir

  const modelDir = resolveModelDir(repoOrPath, resolveOpts)
  const configPath = path.join(modelDir, 'config.json')
  if (!fs.existsSync(configPath)) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadWhisper() missing config.json in "${modelDir}"`
    )
  }

  let rawConfig
  try {
    rawConfig = JSON.parse(fs.readFileSync(configPath, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadWhisper() failed to parse "${configPath}": ${err.message}`,
      { cause: err }
    )
  }

  let weightSource = null
  if (
    fs.existsSync(path.join(modelDir, 'model.safetensors')) ||
    fs.existsSync(path.join(modelDir, 'model.safetensors.index.json'))
  ) {
    weightSource = modelDir
  } else if (fs.existsSync(path.join(modelDir, 'weights.safetensors'))) {
    weightSource = path.join(modelDir, 'weights.safetensors')
  } else {
    throw new MLXError(
      ERR_CODES.IO,
      `loadWhisper() found no model.safetensors, model.safetensors.index.json, or weights.safetensors in "${modelDir}"`
    )
  }

  const model = new Whisper(rawConfig, {
    dtype: options.dtype ?? 'float32',
    modelDir
  })

  try {
    await loadWeights(model, weightSource, {
      strict: options.strict ?? true,
      dtype: options.dtype ?? null,
      quantization: options.quantization ?? model.config.quantization ?? null,
      sanitize: w => sanitizeWhisperWeights(w, model)
    })
    model.tokenizer = WhisperTokenizer.fromPretrained(modelDir, model.config)
    model.eval()
    return model
  } catch (err) {
    model.dispose()
    throw err
  }
}

export async function * transcribeStream (audioOrIterable, options = {}) {
  const { transcribeStream: runStream } = await import('./transcribe.js')
  yield * runStream(audioOrIterable, options)
}
