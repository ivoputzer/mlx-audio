import fs from 'node:fs'
import path from 'node:path'
import {
  ERR_CODES,
  MLXError,
  add,
  array,
  contiguous,
  evalAsync,
  expandDims,
  isMLXArray,
  keep,
  mul,
  pad,
  reshape,
  slice,
  squeeze,
  tidy,
  transpose,
  zeros
} from 'mlx-core'
import { fastScaledDotProductAttention, gelu, silu, tanh } from 'mlx-core/fast'
import { loadAudio, rmsDb } from 'mlx-audio'
import { VADStream, chunkAudioForStt } from 'mlx-vad'
import {
  Conv1d,
  Embedding,
  GroupNorm,
  LayerNorm,
  Linear,
  Module,
  ModuleList,
  RMSNorm,
  RoPE
} from 'mlx-nn'
import { loadWeights, resolveModelDir } from 'mlx-nn/io'
import { formatTranscription } from './format.js'
import { WhisperDecoderCache } from './whisper.js'

export const MOONSHINE_SAMPLE_RATE = 16000
export const MIN_MOONSHINE_SAMPLES = 895
export const DEFAULT_MOONSHINE_MODEL = 'moonshine-ai/moonshine-tiny'

const UTF8_ENCODER = new TextEncoder()
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: false })
const METASPACE = '\u2581'
const BYTE_TOKEN_RE = /^<0x([0-9A-Fa-f]{2})>$/
const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])
const VALID_ACTS = new Set(['gelu', 'silu', 'swiglu', 'geglu'])
const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])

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

function assertNonNegativeInt (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-negative integer, received ${String(value)}`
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

export function normalizeMoonshineConfig (rawConfig = {}) {
  if (!isPlainObject(rawConfig)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeMoonshineConfig() config must be a plain object')
  }

  const vocabSize = assertPositiveInt(
    rawConfig.vocab_size ?? 32768,
    'normalizeMoonshineConfig',
    'vocab_size'
  )
  const hiddenSize = assertPositiveInt(
    rawConfig.hidden_size ?? 288,
    'normalizeMoonshineConfig',
    'hidden_size'
  )
  const encoderHiddenSize = assertPositiveInt(
    rawConfig.encoder_hidden_size ?? hiddenSize,
    'normalizeMoonshineConfig',
    'encoder_hidden_size'
  )
  const decoderHiddenSize = assertPositiveInt(
    rawConfig.decoder_hidden_size ?? hiddenSize,
    'normalizeMoonshineConfig',
    'decoder_hidden_size'
  )
  const intermediateSize = assertPositiveInt(
    rawConfig.intermediate_size ?? hiddenSize * 4,
    'normalizeMoonshineConfig',
    'intermediate_size'
  )
  const encoderLayers = assertPositiveInt(
    rawConfig.encoder_num_hidden_layers ?? rawConfig.encoder_layers ?? rawConfig.num_hidden_layers ?? 6,
    'normalizeMoonshineConfig',
    'encoder_num_hidden_layers'
  )
  const decoderLayers = assertPositiveInt(
    rawConfig.decoder_num_hidden_layers ?? rawConfig.decoder_layers ?? rawConfig.num_hidden_layers ?? 6,
    'normalizeMoonshineConfig',
    'decoder_num_hidden_layers'
  )
  const encoderHeads = assertPositiveInt(
    rawConfig.encoder_num_attention_heads ?? rawConfig.encoder_attention_heads ?? rawConfig.num_attention_heads ?? 8,
    'normalizeMoonshineConfig',
    'encoder_num_attention_heads'
  )
  const decoderHeads = assertPositiveInt(
    rawConfig.decoder_num_attention_heads ?? rawConfig.decoder_attention_heads ?? rawConfig.num_attention_heads ?? 8,
    'normalizeMoonshineConfig',
    'decoder_num_attention_heads'
  )
  const encoderKvHeads = assertPositiveInt(
    rawConfig.encoder_num_key_value_heads ?? rawConfig.num_key_value_heads ?? encoderHeads,
    'normalizeMoonshineConfig',
    'encoder_num_key_value_heads'
  )
  const decoderKvHeads = assertPositiveInt(
    rawConfig.decoder_num_key_value_heads ?? rawConfig.num_key_value_heads ?? decoderHeads,
    'normalizeMoonshineConfig',
    'decoder_num_key_value_heads'
  )

  if (encoderHiddenSize % encoderHeads !== 0 || encoderHeads % encoderKvHeads !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeMoonshineConfig() encoder_hidden_size (${encoderHiddenSize}), heads (${encoderHeads}), and kv_heads (${encoderKvHeads}) must be divisible`
    )
  }
  if (decoderHiddenSize % decoderHeads !== 0 || decoderHeads % decoderKvHeads !== 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeMoonshineConfig() decoder_hidden_size (${decoderHiddenSize}), heads (${decoderHeads}), and kv_heads (${decoderKvHeads}) must be divisible`
    )
  }

  const partialRotaryFactor = rawConfig.partial_rotary_factor ?? 0.9
  if (typeof partialRotaryFactor !== 'number' || !Number.isFinite(partialRotaryFactor) || partialRotaryFactor <= 0 || partialRotaryFactor > 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeMoonshineConfig() partial_rotary_factor must be in (0, 1], received ${String(partialRotaryFactor)}`
    )
  }

  const encoderHeadDim = encoderHiddenSize / encoderHeads
  const decoderHeadDim = decoderHiddenSize / decoderHeads
  const encoderRotaryDim = Math.floor((encoderHeadDim * partialRotaryFactor) / 2) * 2
  const decoderRotaryDim = Math.floor((decoderHeadDim * partialRotaryFactor) / 2) * 2
  if (encoderRotaryDim < 2 || decoderRotaryDim < 2) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'normalizeMoonshineConfig() computed rotary_dim must be >= 2'
    )
  }

  const ropeTheta = rawConfig.rope_theta ?? 10000.0
  if (typeof ropeTheta !== 'number' || !Number.isFinite(ropeTheta) || ropeTheta <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeMoonshineConfig() rope_theta must be a positive number, received ${String(ropeTheta)}`
    )
  }

  const encoderHiddenAct = String(rawConfig.encoder_hidden_act ?? rawConfig.hidden_act ?? 'gelu').toLowerCase()
  const decoderHiddenAct = String(rawConfig.decoder_hidden_act ?? 'silu').toLowerCase()
  if (!VALID_ACTS.has(encoderHiddenAct) || !VALID_ACTS.has(decoderHiddenAct)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `normalizeMoonshineConfig() unsupported activation "${encoderHiddenAct}" / "${decoderHiddenAct}"`
    )
  }

  const encoderGatedMlp = rawConfig.encoder_gated_mlp !== undefined
    ? Boolean(rawConfig.encoder_gated_mlp)
    : (encoderHiddenAct === 'swiglu' || encoderHiddenAct === 'geglu')
  const decoderGatedMlp = rawConfig.decoder_gated_mlp !== undefined
    ? Boolean(rawConfig.decoder_gated_mlp)
    : (decoderHiddenAct === 'silu' || decoderHiddenAct === 'swiglu' || decoderHiddenAct === 'geglu')

  const normType = rawConfig.norm_type === 'rmsnorm' || rawConfig.use_rms_norm === true
    ? 'rmsnorm'
    : 'layernorm'
  const normEps = rawConfig.rms_norm_eps ?? rawConfig.layer_norm_eps ?? 1e-5
  if (typeof normEps !== 'number' || !Number.isFinite(normEps) || normEps <= 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeMoonshineConfig() norm eps must be > 0')
  }

  const normBias = rawConfig.norm_bias !== undefined
    ? Boolean(rawConfig.norm_bias)
    : Boolean(rawConfig.layer_norm_bias ?? false)
  const attentionBias = Boolean(rawConfig.attention_bias ?? false)
  const mlpBias = rawConfig.mlp_bias === undefined ? true : Boolean(rawConfig.mlp_bias)
  const convBias = rawConfig.conv_bias === undefined ? true : Boolean(rawConfig.conv_bias)
  const tieWordEmbeddings = rawConfig.tie_word_embeddings === undefined ? true : Boolean(rawConfig.tie_word_embeddings)
  const ropeTraditional = rawConfig.rope_traditional === undefined ? true : Boolean(rawConfig.rope_traditional)

  const maxPositionEmbeddings = assertPositiveInt(
    rawConfig.max_position_embeddings ?? 512,
    'normalizeMoonshineConfig',
    'max_position_embeddings'
  )
  const bosTokenId = assertNonNegativeInt(
    rawConfig.bos_token_id ?? rawConfig.decoder_start_token_id ?? 1,
    'normalizeMoonshineConfig',
    'bos_token_id'
  )
  const eosTokenId = assertNonNegativeInt(
    rawConfig.eos_token_id ?? 2,
    'normalizeMoonshineConfig',
    'eos_token_id'
  )
  const padTokenId = assertNonNegativeInt(
    rawConfig.pad_token_id ?? 0,
    'normalizeMoonshineConfig',
    'pad_token_id'
  )
  const maxTokensPerSec = rawConfig.max_tokens_per_second ?? 7
  if (typeof maxTokensPerSec !== 'number' || !Number.isFinite(maxTokensPerSec) || maxTokensPerSec <= 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'normalizeMoonshineConfig() max_tokens_per_second must be > 0')
  }

  const quantization = isPlainObject(rawConfig.quantization)
    ? { ...rawConfig.quantization }
    : (isPlainObject(rawConfig.quantization_config) ? { ...rawConfig.quantization_config } : null)

  return Object.freeze({
    model_type: 'moonshine',
    vocab_size: vocabSize,
    hidden_size: hiddenSize,
    encoder_hidden_size: encoderHiddenSize,
    decoder_hidden_size: decoderHiddenSize,
    intermediate_size: intermediateSize,
    encoder_num_hidden_layers: encoderLayers,
    decoder_num_hidden_layers: decoderLayers,
    encoder_num_attention_heads: encoderHeads,
    decoder_num_attention_heads: decoderHeads,
    encoder_num_key_value_heads: encoderKvHeads,
    decoder_num_key_value_heads: decoderKvHeads,
    encoder_head_dim: encoderHeadDim,
    decoder_head_dim: decoderHeadDim,
    encoder_rotary_dim: encoderRotaryDim,
    decoder_rotary_dim: decoderRotaryDim,
    partial_rotary_factor: partialRotaryFactor,
    rope_theta: ropeTheta,
    rope_traditional: ropeTraditional,
    encoder_hidden_act: encoderHiddenAct,
    decoder_hidden_act: decoderHiddenAct,
    encoder_gated_mlp: encoderGatedMlp,
    decoder_gated_mlp: decoderGatedMlp,
    norm_type: normType,
    norm_eps: normEps,
    norm_bias: normBias,
    attention_bias: attentionBias,
    mlp_bias: mlpBias,
    conv_bias: convBias,
    tie_word_embeddings: tieWordEmbeddings,
    max_position_embeddings: maxPositionEmbeddings,
    bos_token_id: bosTokenId,
    eos_token_id: eosTokenId,
    pad_token_id: padTokenId,
    max_tokens_per_second: maxTokensPerSec,
    quantization
  })
}

function createNormLayer (dims, normType, eps, bias, dtype) {
  if (normType === 'rmsnorm') {
    return new RMSNorm(dims, { eps, dtype })
  }
  return new LayerNorm(dims, { eps, bias, dtype })
}

function buildSyntheticVocab (vocabSize, bosId, eosId, padId) {
  const vocab = Object.create(null)
  const specialIds = new Set([padId, bosId, eosId])
  vocab['<unk>'] = 0
  vocab['<s>'] = bosId
  vocab['</s>'] = eosId
  if (!Object.hasOwn(vocab, '<pad>') && padId !== 0 && padId !== bosId && padId !== eosId) {
    vocab['<pad>'] = padId
  }

  let nextId = Math.max(3, bosId + 1, eosId + 1, padId + 1)
  for (let b = 0; b < 256 && nextId < vocabSize; b++) {
    const hex = `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`
    vocab[hex] = nextId++
  }
  if (nextId < vocabSize) {
    vocab[METASPACE] = nextId++
  }
  for (let code = 33; code <= 126 && nextId < vocabSize; code++) {
    const ch = String.fromCharCode(code)
    if (!Object.hasOwn(vocab, ch)) {
      vocab[ch] = nextId++
    }
    const metaCh = `${METASPACE}${ch}`
    if (nextId < vocabSize && !Object.hasOwn(vocab, metaCh)) {
      vocab[metaCh] = nextId++
    }
  }
  return { vocab, merges: [], specialIds }
}

export class MoonshineTokenizer {
  constructor (options = {}) {
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'MoonshineTokenizer() options must be a plain object')
    }

    const bosTokenId = assertNonNegativeInt(options.bosTokenId ?? 1, 'MoonshineTokenizer', 'bosTokenId')
    const eosTokenId = assertNonNegativeInt(options.eosTokenId ?? 2, 'MoonshineTokenizer', 'eosTokenId')
    const padTokenId = assertNonNegativeInt(options.padTokenId ?? 0, 'MoonshineTokenizer', 'padTokenId')
    const unkTokenId = assertNonNegativeInt(options.unkTokenId ?? 0, 'MoonshineTokenizer', 'unkTokenId')

    let rawVocab = options.vocab ?? null
    let rawMerges = options.merges ?? []
    const specialIds = new Set([bosTokenId, eosTokenId, padTokenId])

    if (Array.isArray(options.specialTokenIds)) {
      for (let i = 0; i < options.specialTokenIds.length; i++) {
        specialIds.add(options.specialTokenIds[i])
      }
    }

    if (rawVocab === null) {
      const targetSize = assertPositiveInt(options.vocabSize ?? 320, 'MoonshineTokenizer', 'vocabSize')
      const built = buildSyntheticVocab(targetSize, bosTokenId, eosTokenId, padTokenId)
      rawVocab = built.vocab
      rawMerges = built.merges
    } else if (!isPlainObject(rawVocab)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'MoonshineTokenizer() vocab must be a plain object')
    }

    const tokenToId = Object.create(null)
    let maxId = Math.max(bosTokenId, eosTokenId, padTokenId, unkTokenId)
    const keys = Object.keys(rawVocab)
    for (let i = 0; i < keys.length; i++) {
      const piece = keys[i]
      if (DANGEROUS_KEYS.has(piece)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, `MoonshineTokenizer() unsafe vocab token "${piece}"`)
      }
      const id = assertNonNegativeInt(rawVocab[piece], 'MoonshineTokenizer', `vocab["${piece}"]`)
      tokenToId[piece] = id
      if (id > maxId) maxId = id
    }

    const vocabSize = Math.max(maxId + 1, options.vocabSize ?? 0)
    const idToToken = new Array(vocabSize).fill('')
    for (let i = 0; i < keys.length; i++) {
      const piece = keys[i]
      idToToken[tokenToId[piece]] = piece
    }

    const mergeRanks = new Map()
    for (let i = 0; i < rawMerges.length; i++) {
      const entry = rawMerges[i]
      if (Array.isArray(entry) && entry.length === 2) {
        mergeRanks.set(`${entry[0]}\0${entry[1]}`, i)
      } else if (typeof entry === 'string') {
        const sp = entry.indexOf(' ')
        if (sp > 0) {
          mergeRanks.set(`${entry.slice(0, sp)}\0${entry.slice(sp + 1)}`, i)
        }
      }
    }

    this.vocabSize = vocabSize
    this.bosTokenId = bosTokenId
    this.eosTokenId = eosTokenId
    this.padTokenId = padTokenId
    this.unkTokenId = unkTokenId

    Object.defineProperties(this, {
      _tokenToId: { value: tokenToId, enumerable: false },
      _idToToken: { value: idToToken, enumerable: false },
      _mergeRanks: { value: mergeRanks, enumerable: false },
      _specialIds: { value: specialIds, enumerable: false }
    })
  }

  isSpecialToken (id) {
    return this._specialIds.has(id)
  }

  #bpeSymbols (piece) {
    let symbols = Array.from(piece)
    while (symbols.length > 1 && this._mergeRanks.size > 0) {
      let bestIdx = -1
      let bestRank = Infinity
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this._mergeRanks.get(`${symbols[i]}\0${symbols[i + 1]}`)
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank
          bestIdx = i
        }
      }
      if (bestIdx === -1) break
      const merged = `${symbols[bestIdx]}${symbols[bestIdx + 1]}`
      symbols = [
        ...symbols.slice(0, bestIdx),
        merged,
        ...symbols.slice(bestIdx + 2)
      ]
    }
    return symbols
  }

  encode (text, options = {}) {
    if (typeof text !== 'string' || text.includes('\0')) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'MoonshineTokenizer.encode() text must be a string without NUL bytes')
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'MoonshineTokenizer.encode() options must be a plain object')
    }

    const ids = []
    if (options.addBos === true) {
      ids.push(this.bosTokenId)
    }

    if (text.length > 0) {
      const normalized = `${METASPACE}${text.replace(/ /g, METASPACE)}`
      const symbols = Object.hasOwn(this._tokenToId, normalized)
        ? [normalized]
        : this.#bpeSymbols(normalized)

      for (let i = 0; i < symbols.length; i++) {
        const sym = symbols[i]
        if (Object.hasOwn(this._tokenToId, sym)) {
          ids.push(this._tokenToId[sym])
        } else {
          const bytes = UTF8_ENCODER.encode(sym)
          for (let b = 0; b < bytes.length; b++) {
            const byteTok = `<0x${bytes[b].toString(16).toUpperCase().padStart(2, '0')}>`
            ids.push(Object.hasOwn(this._tokenToId, byteTok) ? this._tokenToId[byteTok] : this.unkTokenId)
          }
        }
      }
    }

    if (options.addEos === true) {
      ids.push(this.eosTokenId)
    }
    return ids
  }

  decode (tokenIds, options = {}) {
    if (
      !Array.isArray(tokenIds) &&
      !(tokenIds instanceof Int32Array) &&
      !(tokenIds instanceof Uint32Array)
    ) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'MoonshineTokenizer.decode() tokenIds must be an Array, Int32Array, or Uint32Array'
      )
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'MoonshineTokenizer.decode() options must be a plain object')
    }
    const skipSpecialTokens = options.skipSpecialTokens === undefined ? true : Boolean(options.skipSpecialTokens)

    let out = ''
    let hasText = false
    const pendingBytes = []
    const flushBytes = () => {
      if (pendingBytes.length > 0) {
        out += UTF8_DECODER.decode(Uint8Array.from(pendingBytes))
        pendingBytes.length = 0
        hasText = true
      }
    }

    for (let i = 0; i < tokenIds.length; i++) {
      const id = tokenIds[i]
      if (typeof id !== 'number' || !Number.isInteger(id) || id < 0 || id >= this.vocabSize) {
        throw new MLXError(
          ERR_CODES.OUT_OF_BOUNDS,
          `MoonshineTokenizer.decode() token ID ${String(id)} out of range [0, ${this.vocabSize})`
        )
      }
      if (this._specialIds.has(id)) {
        if (!skipSpecialTokens) {
          flushBytes()
          out += this._idToToken[id]
        }
        continue
      }
      const piece = this._idToToken[id]
      const byteMatch = BYTE_TOKEN_RE.exec(piece)
      if (byteMatch !== null) {
        pendingBytes.push(Number.parseInt(byteMatch[1], 16))
      } else {
        flushBytes()
        let textPiece = piece.replaceAll(METASPACE, ' ')
        if (!hasText && textPiece.startsWith(' ')) {
          textPiece = textPiece.slice(1)
        }
        out += textPiece
        hasText = true
      }
    }
    flushBytes()

    return out
  }

  static fromPretrained (modelDir = null, config = null) {
    const cfg = isPlainObject(config) ? config : {}
    const bosTokenId = cfg.bos_token_id ?? 1
    const eosTokenId = cfg.eos_token_id ?? 2
    const padTokenId = cfg.pad_token_id ?? 0
    const vocabSize = cfg.vocab_size ?? 320

    if (modelDir !== null && modelDir !== undefined) {
      if (typeof modelDir !== 'string' || modelDir.length === 0 || modelDir.includes('\0')) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          'MoonshineTokenizer.fromPretrained() modelDir must be a valid path string or null'
        )
      }
      const tokPath = path.join(modelDir, 'tokenizer.json')
      if (fs.existsSync(tokPath)) {
        let parsed
        try {
          parsed = JSON.parse(fs.readFileSync(tokPath, 'utf8'))
        } catch (err) {
          throw new MLXError(
            ERR_CODES.IO,
            `MoonshineTokenizer.fromPretrained() failed to parse "${tokPath}": ${err.message}`,
            { cause: err }
          )
        }

        const vocab = Object.create(null)
        const rawModelVocab = parsed?.model?.vocab
        if (isPlainObject(rawModelVocab)) {
          const keys = Object.keys(rawModelVocab)
          for (let i = 0; i < keys.length; i++) {
            const k = keys[i]
            if (!DANGEROUS_KEYS.has(k)) {
              vocab[k] = rawModelVocab[k]
            }
          }
        }

        const specialTokenIds = []
        if (Array.isArray(parsed?.added_tokens)) {
          for (let i = 0; i < parsed.added_tokens.length; i++) {
            const entry = parsed.added_tokens[i]
            if (isPlainObject(entry) && typeof entry.content === 'string' && typeof entry.id === 'number') {
              if (!DANGEROUS_KEYS.has(entry.content)) {
                vocab[entry.content] = entry.id
              }
              if (entry.special === true) {
                specialTokenIds.push(entry.id)
              }
            }
          }
        }

        const merges = Array.isArray(parsed?.model?.merges) ? parsed.model.merges : []
        const resolvedBos = vocab['<s>'] ?? vocab['<|startoftranscript|>'] ?? bosTokenId
        const resolvedEos = vocab['</s>'] ?? vocab['<|endoftext|>'] ?? eosTokenId
        const resolvedPad = vocab['<pad>'] ?? padTokenId
        const resolvedUnk = vocab['<unk>'] ?? 0

        return new MoonshineTokenizer({
          vocab,
          merges,
          vocabSize,
          bosTokenId: resolvedBos,
          eosTokenId: resolvedEos,
          padTokenId: resolvedPad,
          unkTokenId: resolvedUnk,
          specialTokenIds
        })
      }
    }

    return new MoonshineTokenizer({
      vocabSize,
      bosTokenId,
      eosTokenId,
      padTokenId
    })
  }
}

export class MoonshineDecoderCache extends WhisperDecoderCache {}

export class AudioPreprocessor extends Module {
  constructor (hiddenSize, options = {}) {
    super()
    assertPositiveInt(hiddenSize, 'AudioPreprocessor', 'hiddenSize')
    const encoderHiddenSize = options.encoderHiddenSize === undefined
      ? hiddenSize
      : assertPositiveInt(options.encoderHiddenSize, 'AudioPreprocessor', 'encoderHiddenSize')
    const convBias = options.convBias === undefined ? true : Boolean(options.convBias)
    const dtype = options.dtype ?? 'float32'

    this.conv1 = new Conv1d(1, hiddenSize, 127, { stride: 64, bias: false, dtype })
    this.groupnorm = new GroupNorm(1, hiddenSize, { eps: 1e-5, pytorchCompatible: true, dtype })
    this.conv2 = new Conv1d(hiddenSize, 2 * hiddenSize, 7, { stride: 3, bias: convBias, dtype })
    this.conv3 = new Conv1d(2 * hiddenSize, hiddenSize, 3, { stride: 2, bias: convBias, dtype })
    if (encoderHiddenSize !== hiddenSize) {
      this.proj = new Linear(hiddenSize, encoderHiddenSize, { bias: false, dtype })
    }

    Object.defineProperties(this, {
      hiddenSize: { value: hiddenSize, enumerable: false },
      encoderHiddenSize: { value: encoderHiddenSize, enumerable: false },
      hasProj: { value: encoderHiddenSize !== hiddenSize, enumerable: false },
      targetDtype: { value: dtype, enumerable: false }
    })
  }

  forward (waveform) {
    return tidy(() => {
      let x
      if (waveform instanceof Float32Array) {
        x = array(waveform, [1, waveform.length, 1], { dtype: 'float32' })
      } else if (isMLXArray(waveform) && waveform.ndim === 1) {
        x = reshape(waveform, [1, waveform.shape[0], 1])
      } else if (isMLXArray(waveform) && waveform.ndim === 2) {
        x = expandDims(waveform, -1)
      } else if (isMLXArray(waveform) && waveform.ndim === 3 && waveform.shape[2] === 1) {
        x = waveform
      } else {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          'AudioPreprocessor.forward() expects a Float32Array or 1D [N], 2D [B, N], or 3D [B, N, 1] MLXArray'
        )
      }

      const numSamples = x.shape[1]
      if (numSamples < MIN_MOONSHINE_SAMPLES) {
        x = pad(x, [[0, 0], [0, MIN_MOONSHINE_SAMPLES - numSamples], [0, 0]])
      }
      const weightDtype = this.conv1.weight.dtype
      if (x.dtype !== weightDtype) {
        x = x.astype(weightDtype)
      }

      let h = tanh(this.conv1(x))
      h = this.groupnorm(h)
      h = gelu(this.conv2(h))
      h = gelu(this.conv3(h))
      if (this.hasProj) {
        h = this.proj(h)
      }
      return h
    })
  }
}

export class MoonshineAttention extends Module {
  constructor (dims, numHeads, options = {}) {
    super()
    assertPositiveInt(dims, 'MoonshineAttention', 'dims')
    assertPositiveInt(numHeads, 'MoonshineAttention', 'numHeads')
    const numKvHeads = options.numKvHeads === undefined
      ? numHeads
      : assertPositiveInt(options.numKvHeads, 'MoonshineAttention', 'numKvHeads')
    const kvDims = options.kvDims === undefined
      ? dims
      : assertPositiveInt(options.kvDims, 'MoonshineAttention', 'kvDims')
    if (dims % numHeads !== 0 || numHeads % numKvHeads !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `MoonshineAttention() dims (${dims}), numHeads (${numHeads}), and numKvHeads (${numKvHeads}) must be divisible`
      )
    }

    const headDim = dims / numHeads
    const bias = Boolean(options.bias ?? false)
    const dtype = options.dtype ?? 'float32'
    const useRope = Boolean(options.useRope ?? true)

    this.q_proj = new Linear(dims, numHeads * headDim, { bias, dtype })
    this.k_proj = new Linear(kvDims, numKvHeads * headDim, { bias, dtype })
    this.v_proj = new Linear(kvDims, numKvHeads * headDim, { bias, dtype })
    this.o_proj = new Linear(numHeads * headDim, dims, { bias, dtype })

    if (useRope) {
      const rotaryDim = options.rotaryDim ?? headDim
      this.rope = new RoPE(rotaryDim, {
        traditional: Boolean(options.ropeTraditional ?? true),
        base: options.ropeTheta ?? 10000.0
      })
    }

    Object.defineProperties(this, {
      dims: { value: dims, enumerable: false },
      kvDims: { value: kvDims, enumerable: false },
      numHeads: { value: numHeads, enumerable: false },
      numKvHeads: { value: numKvHeads, enumerable: false },
      headDim: { value: headDim, enumerable: false },
      scale: { value: 1 / Math.sqrt(headDim), enumerable: false },
      useRope: { value: useRope, enumerable: false }
    })
  }

  forward (x, xa = null, options = {}) {
    const { mask = null, selfCache = null, crossCache = null } = options
    const [batch, qLen] = x.shape
    const offset = selfCache !== null ? selfCache.offset : 0

    return tidy(() => {
      let q = transpose(
        reshape(this.q_proj(x), [batch, qLen, this.numHeads, this.headDim]),
        [0, 2, 1, 3]
      )

      let k
      let v
      if (xa === null) {
        if (this.useRope) {
          q = this.rope(q, offset)
        }
        let rawK = transpose(
          reshape(this.k_proj(x), [batch, qLen, this.numKvHeads, this.headDim]),
          [0, 2, 1, 3]
        )
        let rawV = transpose(
          reshape(this.v_proj(x), [batch, qLen, this.numKvHeads, this.headDim]),
          [0, 2, 1, 3]
        )
        if (this.useRope) {
          rawK = this.rope(rawK, offset)
        }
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
          reshape(this.k_proj(xa), [batch, kvLen, this.numKvHeads, this.headDim]),
          [0, 2, 1, 3]
        )
        v = transpose(
          reshape(this.v_proj(xa), [batch, kvLen, this.numKvHeads, this.headDim]),
          [0, 2, 1, 3]
        )
        if (crossCache !== null) {
          keep(k)
          keep(v)
          crossCache.keys = k
          crossCache.values = v
        }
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
        [batch, qLen, this.dims]
      )
      return this.o_proj(merged)
    })
  }
}

export class MoonshineMLP extends Module {
  constructor (dims, intermediateSize, options = {}) {
    super()
    assertPositiveInt(dims, 'MoonshineMLP', 'dims')
    assertPositiveInt(intermediateSize, 'MoonshineMLP', 'intermediateSize')
    const actName = String(options.hiddenAct ?? 'gelu').toLowerCase()
    const gated = Boolean(options.gated ?? (actName === 'swiglu' || actName === 'geglu'))
    const bias = options.bias === undefined ? true : Boolean(options.bias)
    const dtype = options.dtype ?? 'float32'
    const useSilu = actName === 'silu' || actName === 'swiglu'

    if (gated) {
      this.gate_proj = new Linear(dims, intermediateSize, { bias, dtype })
      this.up_proj = new Linear(dims, intermediateSize, { bias, dtype })
      this.down_proj = new Linear(intermediateSize, dims, { bias, dtype })
    } else {
      this.fc1 = new Linear(dims, intermediateSize, { bias, dtype })
      this.fc2 = new Linear(intermediateSize, dims, { bias, dtype })
    }

    Object.defineProperties(this, {
      dims: { value: dims, enumerable: false },
      intermediateSize: { value: intermediateSize, enumerable: false },
      gated: { value: gated, enumerable: false },
      useSilu: { value: useSilu, enumerable: false }
    })
  }

  forward (x) {
    return tidy(() => {
      const actFn = this.useSilu ? silu : gelu
      if (this.gated) {
        return this.down_proj(mul(actFn(this.gate_proj(x)), this.up_proj(x)))
      }
      return this.fc2(actFn(this.fc1(x)))
    })
  }
}

export class MoonshineEncoderLayer extends Module {
  constructor (config, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    const dims = config.encoder_hidden_size

    this.input_layernorm = createNormLayer(dims, config.norm_type, config.norm_eps, config.norm_bias, dtype)
    this.self_attn = new MoonshineAttention(dims, config.encoder_num_attention_heads, {
      numKvHeads: config.encoder_num_key_value_heads,
      bias: config.attention_bias,
      useRope: true,
      rotaryDim: config.encoder_rotary_dim,
      ropeTheta: config.rope_theta,
      ropeTraditional: config.rope_traditional,
      dtype
    })
    this.post_attention_layernorm = createNormLayer(dims, config.norm_type, config.norm_eps, config.norm_bias, dtype)
    this.mlp = new MoonshineMLP(dims, config.intermediate_size, {
      hiddenAct: config.encoder_hidden_act,
      gated: config.encoder_gated_mlp,
      bias: config.mlp_bias,
      dtype
    })
  }

  forward (x) {
    return tidy(() => {
      const h = add(x, this.self_attn(this.input_layernorm(x)))
      return add(h, this.mlp(this.post_attention_layernorm(h)))
    })
  }
}

export class MoonshineDecoderLayer extends Module {
  constructor (config, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    const dims = config.decoder_hidden_size

    this.input_layernorm = createNormLayer(dims, config.norm_type, config.norm_eps, config.norm_bias, dtype)
    this.self_attn = new MoonshineAttention(dims, config.decoder_num_attention_heads, {
      numKvHeads: config.decoder_num_key_value_heads,
      bias: config.attention_bias,
      useRope: true,
      rotaryDim: config.decoder_rotary_dim,
      ropeTheta: config.rope_theta,
      ropeTraditional: config.rope_traditional,
      dtype
    })
    this.post_attention_layernorm = createNormLayer(dims, config.norm_type, config.norm_eps, config.norm_bias, dtype)
    this.encoder_attn = new MoonshineAttention(dims, config.decoder_num_attention_heads, {
      numKvHeads: config.decoder_num_key_value_heads,
      kvDims: config.encoder_hidden_size,
      bias: config.attention_bias,
      useRope: false,
      dtype
    })
    this.final_layernorm = createNormLayer(dims, config.norm_type, config.norm_eps, config.norm_bias, dtype)
    this.mlp = new MoonshineMLP(dims, config.intermediate_size, {
      hiddenAct: config.decoder_hidden_act,
      gated: config.decoder_gated_mlp,
      bias: config.mlp_bias,
      dtype
    })
  }

  forward (x, xa, options = {}) {
    const { mask = null, selfCache = null, crossCache = null } = options
    return tidy(() => {
      let h = add(x, this.self_attn(this.input_layernorm(x), null, { mask, selfCache }))
      h = add(h, this.encoder_attn(this.post_attention_layernorm(h), xa, { crossCache }))
      return add(h, this.mlp(this.final_layernorm(h)))
    })
  }
}

export class MoonshineEncoder extends Module {
  constructor (config, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    this.preprocessor = new AudioPreprocessor(config.hidden_size, {
      encoderHiddenSize: config.encoder_hidden_size,
      convBias: config.conv_bias,
      dtype
    })
    this.layers = new ModuleList(
      Array.from({ length: config.encoder_num_hidden_layers }, () => new MoonshineEncoderLayer(config, { dtype }))
    )
    this.layer_norm = createNormLayer(
      config.encoder_hidden_size,
      config.norm_type,
      config.norm_eps,
      config.norm_bias,
      dtype
    )
  }

  forward (waveform) {
    return tidy(() => {
      let h = this.preprocessor(waveform)
      for (const layer of this.layers) {
        h = layer(h)
      }
      return this.layer_norm(h)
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

export class MoonshineDecoder extends Module {
  constructor (config, options = {}) {
    super()
    const dtype = options.dtype ?? 'float32'
    const dims = config.decoder_hidden_size

    this.embed_tokens = new Embedding(config.vocab_size, dims, { dtype })
    this.layers = new ModuleList(
      Array.from({ length: config.decoder_num_hidden_layers }, () => new MoonshineDecoderLayer(config, { dtype }))
    )
    this.norm = createNormLayer(dims, config.norm_type, config.norm_eps, config.norm_bias, dtype)
    if (!config.tie_word_embeddings) {
      this.proj_out = new Linear(dims, config.vocab_size, { bias: false, dtype })
    }

    Object.defineProperties(this, {
      numLayers: { value: config.decoder_num_hidden_layers, enumerable: false },
      maxPositions: { value: config.max_position_embeddings, enumerable: false },
      tieWordEmbeddings: { value: config.tie_word_embeddings, enumerable: false }
    })
  }

  forward (tokens, xa, options = {}) {
    if (!isMLXArray(tokens) || (tokens.ndim !== 1 && tokens.ndim !== 2)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'MoonshineDecoder.forward() tokens must be a 1D [seqLen] or 2D [batch, seqLen] MLXArray'
      )
    }
    if (!isMLXArray(xa) || xa.ndim !== 3) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'MoonshineDecoder.forward() xa must be a 3D [batch, audioFrames, hiddenSize] MLXArray'
      )
    }

    const cache = options.cache ?? null
    const was1d = tokens.ndim === 1
    const seqLen = was1d ? tokens.shape[0] : tokens.shape[1]
    const offset = cache !== null ? cache.offset : 0

    if (seqLen < 1 || offset + seqLen > this.maxPositions) {
      throw new MLXError(
        ERR_CODES.OUT_OF_BOUNDS,
        `MoonshineDecoder.forward() token window [${offset}..${offset + seqLen}] exceeds max_position_embeddings (${this.maxPositions})`
      )
    }

    return tidy(() => {
      const tokens2d = was1d ? expandDims(tokens, 0) : tokens
      let h = this.embed_tokens(tokens2d)

      let mask = null
      if (seqLen > 1) {
        mask = offset === 0 ? 'causal' : buildOffsetCausalMask(seqLen, offset, h.dtype)
      }

      for (let i = 0; i < this.numLayers; i++) {
        const selfCache = cache !== null ? cache.selfCaches[i] : null
        const crossCache = cache !== null ? cache.crossCaches[i] : null
        h = this.layers[i](h, xa, { mask, selfCache, crossCache })
      }

      h = this.norm(h)
      const logits = this.tieWordEmbeddings
        ? this.embed_tokens.asLinear(h)
        : this.proj_out(h)
      return was1d ? squeeze(logits, 0) : logits
    })
  }
}

function mapMoonshineKey (rawKey) {
  let key = rawKey
  let isHf = false

  if (key.startsWith('model.')) {
    key = key.slice('model.'.length)
    isHf = true
  }

  if (key.endsWith('.rotary_emb.inv_freq')) {
    return { mappedKey: null, isHf }
  }

  if (key.startsWith('proj_out.')) {
    return { mappedKey: `decoder.${key}`, isHf: true }
  }

  if (
    key.startsWith('encoder.conv1.') ||
    key.startsWith('encoder.conv2.') ||
    key.startsWith('encoder.conv3.') ||
    key.startsWith('encoder.groupnorm.') ||
    key.startsWith('encoder.proj.') ||
    key.startsWith('encoder.embed_proj.')
  ) {
    const rest = key.slice('encoder.'.length).replace(/^embed_proj\./, 'proj.')
    return { mappedKey: `encoder.preprocessor.${rest}`, isHf }
  }

  if (key.startsWith('encoder.norm.')) {
    return { mappedKey: `encoder.layer_norm.${key.slice('encoder.norm.'.length)}`, isHf }
  }
  if (key.startsWith('decoder.layer_norm.')) {
    return { mappedKey: `decoder.norm.${key.slice('decoder.layer_norm.'.length)}`, isHf }
  }

  const layerMatch = /^(encoder|decoder)\.layers\.(\d+)\.(.+)$/.exec(key)
  if (layerMatch !== null) {
    const [, side, idx, rest] = layerMatch
    const normalizedRest = rest
      .replace(/^cross_attn\./, 'encoder_attn.')
      .replace(/^(cross_attn_layernorm|encoder_attn_layernorm)\./, 'post_attention_layernorm.')
      .replace(/^mlp_layernorm\./, 'final_layernorm.')
      .replace(/\.out_proj\./, '.o_proj.')
    return { mappedKey: `${side}.layers.${idx}.${normalizedRest}`, isHf }
  }

  return { mappedKey: key, isHf }
}

const STEM_CONV_KERNELS = Object.freeze({
  'encoder.preprocessor.conv1.weight': 127,
  'encoder.preprocessor.conv2.weight': 7,
  'encoder.preprocessor.conv3.weight': 3
})

export function sanitizeMoonshineWeights (weights, model = null) {
  if (!isPlainObject(weights)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'sanitizeMoonshineWeights() weights must be a plain object')
  }

  const out = Object.create(null)
  const tiedProjFallback = Object.create(null)
  const tieEmbeddings = model === null ? true : model.config.tie_word_embeddings

  const keys = Object.keys(weights)
  for (let i = 0; i < keys.length; i++) {
    const rawKey = keys[i]
    if (hasDangerousSegment(rawKey)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `sanitizeMoonshineWeights() unsafe key "${rawKey}"`
      )
    }

    const tensor = weights[rawKey]
    const { mappedKey, isHf } = mapMoonshineKey(rawKey)
    if (mappedKey === null) {
      continue
    }

    if (mappedKey.startsWith('decoder.proj_out.') && tieEmbeddings) {
      const suffix = mappedKey.slice('decoder.proj_out.'.length)
      defineSafe(tiedProjFallback, suffix, tensor)
      continue
    }

    // Split fused Hugging Face MoonshineDecoderMLP fc1 [2 * intermediate, dims] -> up_proj + gate_proj
    const mlpMatch = /^(encoder|decoder)\.layers\.(\d+)\.mlp\.(fc1|fc2)\.(weight|bias)$/.exec(mappedKey)
    if (mlpMatch !== null && model !== null) {
      const [, side, idxStr, slot, param] = mlpMatch
      const isGated = side === 'decoder' ? model.config.decoder_gated_mlp : model.config.encoder_gated_mlp
      if (isGated) {
        if (slot === 'fc2') {
          defineSafe(out, `${side}.layers.${idxStr}.mlp.down_proj.${param}`, tensor)
          continue
        }
        const half = tensor.shape[0] / 2
        const [upPart, gatePart] = tidy(() => {
          const endUp = tensor.ndim === 2 ? [half, tensor.shape[1]] : [half]
          const startGate = tensor.ndim === 2 ? [half, 0] : [half]
          const endGate = tensor.ndim === 2 ? [tensor.shape[0], tensor.shape[1]] : [tensor.shape[0]]
          const startZero = tensor.ndim === 2 ? [0, 0] : [0]
          return [
            contiguous(slice(tensor, startZero, endUp)),
            contiguous(slice(tensor, startGate, endGate))
          ]
        })
        defineSafe(out, `${side}.layers.${idxStr}.mlp.up_proj.${param}`, upPart)
        defineSafe(out, `${side}.layers.${idxStr}.mlp.gate_proj.${param}`, gatePart)
        continue
      }
    }

    let finalTensor = tensor
    if (Object.hasOwn(STEM_CONV_KERNELS, mappedKey) && isMLXArray(tensor) && tensor.ndim === 3) {
      const expectedK = STEM_CONV_KERNELS[mappedKey]
      if (isHf || (tensor.shape[2] === expectedK && tensor.shape[1] !== expectedK)) {
        finalTensor = tidy(() => contiguous(transpose(tensor, [0, 2, 1])))
      }
    }

    defineSafe(out, mappedKey, finalTensor)
  }

  if (tieEmbeddings) {
    const fbKeys = Object.keys(tiedProjFallback)
    for (let i = 0; i < fbKeys.length; i++) {
      const targetKey = `decoder.embed_tokens.${fbKeys[i]}`
      if (!Object.hasOwn(out, targetKey)) {
        defineSafe(out, targetKey, tiedProjFallback[fbKeys[i]])
      }
    }
  }

  // Populate zero biases matching actual checkpoint float dtype when loading bias-free checkpoints
  if (model !== null) {
    const flatModelParams = model.flattenedParameters({ trainableOnly: false })
    const outKeys = Object.keys(out)
    let fallbackDtype = null
    for (let i = 0; i < outKeys.length; i++) {
      const cand = out[outKeys[i]]
      if (isMLXArray(cand) && FLOAT_DTYPES.has(cand.dtype)) {
        fallbackDtype = cand.dtype
        break
      }
    }

    const paramNames = Object.keys(flatModelParams)
    for (let i = 0; i < paramNames.length; i++) {
      const pName = paramNames[i]
      if (pName.endsWith('.bias') && !Object.hasOwn(out, pName)) {
        const prefix = pName.slice(0, -5)
        const sibling = out[`${prefix}.scales`] ?? out[`${prefix}.weight`]
        const biasDtype = (isMLXArray(sibling) && FLOAT_DTYPES.has(sibling.dtype))
          ? sibling.dtype
          : (fallbackDtype ?? flatModelParams[pName].dtype)
        defineSafe(out, pName, zeros(flatModelParams[pName].shape, { dtype: biasDtype }))
      }
    }
  }

  return out
}

export class Moonshine extends Module {
  constructor (config = {}, options = {}) {
    super()
    const normCfg = normalizeMoonshineConfig(config)
    const dtype = options.dtype ?? 'float32'

    this.encoder = new MoonshineEncoder(normCfg, { dtype })
    this.decoder = new MoonshineDecoder(normCfg, { dtype })

    Object.defineProperties(this, {
      config: { value: normCfg, enumerable: false },
      modelType: { value: 'moonshine', enumerable: false },
      _tokenizer: { value: options.tokenizer ?? null, writable: true, enumerable: false },
      _modelDir: { value: options.modelDir ?? null, writable: true, enumerable: false }
    })
  }

  get tokenizer () {
    if (this._tokenizer === null) {
      this._tokenizer = MoonshineTokenizer.fromPretrained(this._modelDir, this.config)
    }
    return this._tokenizer
  }

  set tokenizer (tok) {
    this._tokenizer = tok
  }

  get isMultilingual () {
    return false
  }

  createCache () {
    return new MoonshineDecoderCache(this.config.decoder_num_hidden_layers)
  }

  encode (waveform) {
    return this.encoder(waveform)
  }

  decode (tokens, audioFeatures, options = {}) {
    return this.decoder(tokens, audioFeatures, options)
  }

  forward (waveform, tokens) {
    return tidy(() => {
      const xa = this.encoder(waveform)
      return this.decoder(tokens, xa)
    })
  }

  async [Symbol.asyncDispose] () {
    this.dispose()
  }
}

export async function loadMoonshine (repoOrPath, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'loadMoonshine() options must be a plain object')
  }

  const resolveOpts = {}
  if (options.revision !== undefined) resolveOpts.revision = options.revision
  if (options.cacheDir !== undefined) resolveOpts.cacheDir = options.cacheDir

  const modelDir = resolveModelDir(repoOrPath, resolveOpts)
  const configPath = path.join(modelDir, 'config.json')
  if (!fs.existsSync(configPath)) {
    throw new MLXError(ERR_CODES.IO, `loadMoonshine() missing config.json in "${modelDir}"`)
  }

  let rawConfig
  try {
    rawConfig = JSON.parse(fs.readFileSync(configPath, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadMoonshine() failed to parse "${configPath}": ${err.message}`,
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
      `loadMoonshine() found no model.safetensors, model.safetensors.index.json, or weights.safetensors in "${modelDir}"`
    )
  }

  const model = new Moonshine(rawConfig, {
    dtype: options.dtype ?? 'float32',
    modelDir
  })

  try {
    await loadWeights(model, weightSource, {
      strict: options.strict ?? true,
      dtype: options.dtype ?? null,
      quantization: options.quantization ?? model.config.quantization ?? null,
      sanitize: w => sanitizeMoonshineWeights(w, model)
    })
  } catch (err) {
    model.dispose()
    throw err
  }

  model.eval()
  return model
}

function greedyNextTokenAndLogprob (logits, bosTokenId) {
  let maxVal = -Infinity
  let bestId = 0
  for (let i = 0; i < logits.length; i++) {
    const v = i === bosTokenId ? -Infinity : logits[i]
    if (v > maxVal) {
      maxVal = v
      bestId = i
    }
  }
  let sumExp = 0
  for (let i = 0; i < logits.length; i++) {
    if (i !== bosTokenId) {
      sumExp += Math.exp(logits[i] - maxVal)
    }
  }
  return { tokenId: bestId, logProb: -Math.log(sumExp) }
}

function validateOptionalSignal (signal, fnName) {
  if (signal === undefined || signal === null) {
    return null
  }
  if (typeof signal !== 'object' || typeof signal.aborted !== 'boolean' || typeof signal.addEventListener !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() signal must be an AbortSignal`)
  }
  if (signal.aborted) {
    throw new MLXError(ERR_CODES.IO, `${fnName}() aborted`)
  }
  return signal
}

async function evalLogitsToFloat32 (logitsTensor, signal, fnName) {
  try {
    await evalAsync(logitsTensor, signal !== null ? { signal } : {})
    return logitsTensor.toFloat32Array()
  } catch (err) {
    if (signal?.aborted || err?.name === 'AbortError') {
      throw new MLXError(ERR_CODES.IO, `${fnName}() aborted`, { cause: err })
    }
    throw err
  }
}

export function isAudioChunkStream (input) {
  if (
    input === null ||
    typeof input !== 'object' ||
    input instanceof Float32Array ||
    input instanceof Uint8Array ||
    input instanceof ArrayBuffer ||
    ArrayBuffer.isView(input)
  ) {
    return false
  }
  return (
    typeof input[Symbol.asyncIterator] === 'function' ||
    typeof input[Symbol.iterator] === 'function'
  )
}

export async function * streamSpeechWindowsFromChunks (chunkIterable, sampleRate, vadOpts, maxChunkSec, signal, fnName) {
  const maxChunkSamples = Math.max(MIN_MOONSHINE_SAMPLES, Math.round(maxChunkSec * sampleRate))
  using vad = new VADStream({ ...vadOpts, sampleRate })
  const pcmChunks = []
  let baseSample = 0
  let totalSamples = 0
  let carryBytes = new Uint8Array(0)

  const sliceSpan = (startSample, endSample) => {
    const s = Math.max(baseSample, startSample)
    const e = Math.min(totalSamples, Math.max(s, endSample))
    const out = new Float32Array(e - s)
    let cursor = baseSample
    let writePos = 0
    for (let i = 0; i < pcmChunks.length; i++) {
      const buf = pcmChunks[i]
      const bStart = cursor
      cursor += buf.length
      const subStart = Math.min(buf.length, Math.max(0, s - bStart))
      const subEnd = Math.max(subStart, Math.min(buf.length, e - bStart))
      const view = buf.subarray(subStart, subEnd)
      out.set(view, writePos)
      writePos += view.length
    }
    return out
  }

  const pruneBefore = target => {
    while (pcmChunks.length > 0 && baseSample + pcmChunks[0].length <= target) {
      baseSample += pcmChunks[0].length
      pcmChunks.shift()
    }
  }

  const emitSegmentWindows = function * (seg) {
    for (let pos = seg.startSample; pos < seg.endSample; pos += maxChunkSamples) {
      const end = Math.min(seg.endSample, pos + maxChunkSamples)
      yield {
        samples: sliceSpan(pos, end),
        startSec: pos / sampleRate,
        durationSec: (end - pos) / sampleRate
      }
    }
    pruneBefore(seg.endSample)
  }

  for await (const rawChunk of chunkIterable) {
    if (signal?.aborted) {
      throw new MLXError(ERR_CODES.IO, `${fnName}() aborted`)
    }
    let pcm
    if (rawChunk instanceof Float32Array) {
      pcm = rawChunk
    } else if (rawChunk instanceof Uint8Array || ArrayBuffer.isView(rawChunk)) {
      const u8 = new Uint8Array(rawChunk.buffer, rawChunk.byteOffset, rawChunk.byteLength)
      const merged = new Uint8Array(carryBytes.length + u8.length)
      merged.set(carryBytes, 0)
      merged.set(u8, carryBytes.length)
      const usable = merged.length - (merged.length % 4)
      carryBytes = merged.slice(usable)
      const count = usable / 4
      const dv = new DataView(merged.buffer, merged.byteOffset, usable)
      pcm = new Float32Array(count)
      for (let i = 0; i < count; i++) {
        pcm[i] = dv.getFloat32(i * 4, true)
      }
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() stream chunks must be Float32Array or Uint8Array`
      )
    }

    if (pcm.length === 0) continue
    pcmChunks.push(new Float32Array(pcm))
    totalSamples += pcm.length
    const segs = vad.process(pcm)
    for (let i = 0; i < segs.length; i++) {
      yield * emitSegmentWindows(segs[i])
    }
    if (!vad.isSpeaking) {
      pruneBefore(Math.max(0, totalSamples - sampleRate * 2))
    }
  }

  const tailSegs = vad.flush()
  for (let i = 0; i < tailSegs.length; i++) {
    yield * emitSegmentWindows(tailSegs[i])
  }
}

async function decodeMoonshineWindow (model, samples, tokenizer, { maxTokens, maxTokensPerSec, signal }) {
  const durationSec = samples.length / MOONSHINE_SAMPLE_RATE
  const ratioCap = Math.max(4, Math.ceil(durationSec * maxTokensPerSec))
  const hardCap = model.config.max_position_embeddings - 1
  const budget = Math.max(1, Math.min(maxTokens, ratioCap, hardCap))

  using xa = model.encode(samples)
  using cache = model.createCache()

  let stepLogits
  {
    using prefillOut = tidy(() => {
      const bosTensor = array([[tokenizer.bosTokenId]], { dtype: 'int32' })
      return model.decode(bosTensor, xa, { cache })
    })
    stepLogits = await evalLogitsToFloat32(prefillOut, signal, 'transcribeMoonshine')
  }

  const generated = []
  let sumLogprob = 0

  for (let step = 0; step < budget; step++) {
    const { tokenId, logProb } = greedyNextTokenAndLogprob(stepLogits, tokenizer.bosTokenId)
    if (tokenId === tokenizer.eosTokenId) {
      break
    }
    generated.push(tokenId)
    sumLogprob += logProb

    if (step + 1 < budget) {
      using nextOut = tidy(() => {
        const nextTok = array([[tokenId]], { dtype: 'int32' })
        return model.decode(nextTok, xa, { cache })
      })
      stepLogits = await evalLogitsToFloat32(nextOut, signal, 'transcribeMoonshine')
    }
  }

  const text = tokenizer.decode(generated, { skipSpecialTokens: true }).trim()
  const avgLogprob = generated.length > 0 ? (sumLogprob / generated.length) : -Infinity
  return { tokens: generated, text, avgLogprob }
}

export async function * transcribeMoonshineStream (audioOrIterable, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribeMoonshineStream() options must be a plain object')
  }

  const signal = validateOptionalSignal(options.signal, 'transcribeMoonshineStream')
  const maxTokens = options.maxTokens === undefined
    ? 256
    : assertPositiveInt(options.maxTokens, 'transcribeMoonshineStream', 'maxTokens')
  const useVad = options.vad === undefined ? true : Boolean(options.vad)

  const providedInstance = options.modelInstance === undefined || options.modelInstance === null
    ? null
    : options.modelInstance
  if (providedInstance !== null && !(providedInstance instanceof Moonshine)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribeMoonshineStream() modelInstance must be a Moonshine instance')
  }

  const isStreamInput = isAudioChunkStream(audioOrIterable)
  let audio = null
  if (!isStreamInput) {
    const loadAudioOpts = { sampleRate: MOONSHINE_SAMPLE_RATE, mono: true }
    if (signal !== null) loadAudioOpts.signal = signal
    if (options.execFileImpl !== undefined) {
      loadAudioOpts.execFileImpl = options.execFileImpl
    }
    audio = await loadAudio(audioOrIterable, loadAudioOpts)
  }

  await using stack = new AsyncDisposableStack()
  const modelRepoOrPath = options.model === undefined ? DEFAULT_MOONSHINE_MODEL : options.model
  const model = providedInstance === null
    ? stack.use(await loadMoonshine(modelRepoOrPath, options.loadOptions ?? {}))
    : providedInstance

  const maxTokensPerSec = options.maxTokensPerSec ?? model.config.max_tokens_per_second
  if (typeof maxTokensPerSec !== 'number' || !Number.isFinite(maxTokensPerSec) || maxTokensPerSec <= 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribeMoonshine() maxTokensPerSec must be > 0')
  }

  const maxChunkSec = options.maxChunkSec ?? 30
  const vadOpts = isPlainObject(options.vadOptions) ? options.vadOptions : {}
  const tokenizer = model.tokenizer
  let segId = 0

  if (isStreamInput) {
    for await (const win of streamSpeechWindowsFromChunks(
      audioOrIterable,
      MOONSHINE_SAMPLE_RATE,
      vadOpts,
      maxChunkSec,
      signal,
      'transcribeMoonshineStream'
    )) {
      const decoded = await decodeMoonshineWindow(model, win.samples, tokenizer, {
        maxTokens,
        maxTokensPerSec,
        signal
      })
      if (decoded.text.length > 0) {
        yield {
          id: segId++,
          start: Math.round(win.startSec * 1000) / 1000,
          end: Math.round((win.startSec + win.durationSec) * 1000) / 1000,
          text: decoded.text,
          tokens: decoded.tokens,
          avgLogprob: decoded.avgLogprob,
          noSpeechProb: 0
        }
      }
    }
    return
  }

  if (audio.samples.length === 0) {
    return
  }

  const windowMaxSamples = Math.max(MIN_MOONSHINE_SAMPLES, Math.round(maxChunkSec * MOONSHINE_SAMPLE_RATE))
  let windows
  if (useVad) {
    const chunks = chunkAudioForStt(audio.samples, {
      ...vadOpts,
      sampleRate: MOONSHINE_SAMPLE_RATE,
      maxChunkSec,
      minChunkSec: Math.min(1.0, maxChunkSec * 0.5)
    })
    if (chunks.length > 0) {
      windows = chunks.map(c => ({
        samples: c.samples,
        startSec: c.startSec,
        durationSec: c.durationSec
      }))
    } else if (audio.samples.length <= windowMaxSamples && rmsDb(audio.samples) > -55) {
      windows = [{
        samples: audio.samples,
        startSec: 0,
        durationSec: audio.samples.length / MOONSHINE_SAMPLE_RATE
      }]
    } else {
      windows = []
    }
  } else {
    windows = []
    for (let offset = 0; offset < audio.samples.length; offset += windowMaxSamples) {
      const sliceEnd = Math.min(audio.samples.length, offset + windowMaxSamples)
      windows.push({
        samples: audio.samples.subarray(offset, sliceEnd),
        startSec: offset / MOONSHINE_SAMPLE_RATE,
        durationSec: (sliceEnd - offset) / MOONSHINE_SAMPLE_RATE
      })
    }
  }

  for (let i = 0; i < windows.length; i++) {
    const win = windows[i]
    const decoded = await decodeMoonshineWindow(model, win.samples, tokenizer, {
      maxTokens,
      maxTokensPerSec,
      signal
    })
    if (decoded.text.length > 0) {
      yield {
        id: segId++,
        start: Math.round(win.startSec * 1000) / 1000,
        end: Math.round((win.startSec + win.durationSec) * 1000) / 1000,
        text: decoded.text,
        tokens: decoded.tokens,
        avgLogprob: decoded.avgLogprob,
        noSpeechProb: 0
      }
    }
  }
}

export { transcribeMoonshineStream as transcribeStream }

export async function transcribeMoonshine (audioOrPath, options = {}) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribeMoonshine() options must be a plain object')
  }

  const format = options.format === undefined || options.format === null ? null : options.format
  if (format !== null && format !== 'txt' && format !== 'srt' && format !== 'vtt' && format !== 'json') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `transcribeMoonshine() format must be "txt", "srt", "vtt", "json", or null, received "${String(format)}"`
    )
  }

  const signal = validateOptionalSignal(options.signal, 'transcribeMoonshine')
  const loadAudioOpts = { sampleRate: MOONSHINE_SAMPLE_RATE, mono: true }
  if (signal !== null) loadAudioOpts.signal = signal
  if (options.execFileImpl !== undefined) {
    loadAudioOpts.execFileImpl = options.execFileImpl
  }

  const providedInstance = options.modelInstance === undefined || options.modelInstance === null
    ? null
    : options.modelInstance
  if (providedInstance !== null && !(providedInstance instanceof Moonshine)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'transcribeMoonshine() modelInstance must be a Moonshine instance')
  }
  const maxTokens = options.maxTokens === undefined
    ? 256
    : assertPositiveInt(options.maxTokens, 'transcribeMoonshine', 'maxTokens')

  const audio = await loadAudio(audioOrPath, loadAudioOpts)
  const language = typeof options.language === 'string' && options.language.length > 0
    ? options.language.toLowerCase()
    : 'en'

  const allSegments = []
  for await (const seg of transcribeMoonshineStream(audio.samples, {
    ...options,
    maxTokens,
    signal
  })) {
    allSegments.push(seg)
  }

  const result = {
    text: allSegments.map(s => s.text).join(' ').trim(),
    language,
    duration: audio.duration,
    segments: allSegments
  }
  return format !== null ? formatTranscription(result, format) : result
}
