import fs from 'node:fs'
import path from 'node:path'
import { ERR_CODES, MLXError } from 'mlx-core'

export const KOKORO_PAD_TOKEN_ID = 0
export const MAX_KOKORO_PHONEMES = 510

const PAD_SYMBOL = '$'
const PUNCTUATION = ';:,.!?¡¿—…"()\u201C\u201D '
const LETTERS = '\u0303ʣʥʦʨᵝꭧAIJKLMNOPQRSTUVWXY\u1D4Aabcdefghijklmnopqrstuvwxyz'
const LETTERS_IPA = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"

const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function buildDefaultVocab () {
  const symbols = [
    PAD_SYMBOL,
    ...Array.from(PUNCTUATION),
    ...Array.from(LETTERS),
    ...Array.from(LETTERS_IPA)
  ]
  const vocab = Object.create(null)
  for (let i = 0; i < symbols.length; i++) {
    vocab[symbols[i]] = i
  }
  return Object.freeze({ vocab: Object.freeze(vocab), nToken: symbols.length })
}

const DEFAULT_TABLE = buildDefaultVocab()

export const KOKORO_DEFAULT_VOCAB = DEFAULT_TABLE.vocab
export const KOKORO_DEFAULT_N_TOKEN = DEFAULT_TABLE.nToken

function sanitizeCustomVocab (rawVocab) {
  if (!isPlainObject(rawVocab)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'KokoroTokenizer() vocab must be a plain object')
  }
  const clean = Object.create(null)
  clean[PAD_SYMBOL] = KOKORO_PAD_TOKEN_ID
  let maxId = KOKORO_PAD_TOKEN_ID

  const keys = Object.keys(rawVocab)
  if (keys.length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'KokoroTokenizer() vocab must not be empty')
  }

  for (let i = 0; i < keys.length; i++) {
    const sym = keys[i]
    if (DANGEROUS_KEYS.has(sym) || sym.length === 0 || sym.includes('\0')) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `KokoroTokenizer() invalid vocab symbol "${sym}"`)
    }
    const id = rawVocab[sym]
    if (typeof id !== 'number' || !Number.isInteger(id) || id < 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `KokoroTokenizer() vocab ID for "${sym}" must be a non-negative integer`
      )
    }
    clean[sym] = id
    if (id > maxId) maxId = id
  }
  return { vocab: Object.freeze(clean), maxId }
}

export class KokoroTokenizer {
  constructor (options = {}) {
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'KokoroTokenizer() options must be a plain object')
    }

    let vocab = KOKORO_DEFAULT_VOCAB
    let inferredSize = KOKORO_DEFAULT_N_TOKEN
    if (options.vocab !== undefined && options.vocab !== null) {
      const parsed = sanitizeCustomVocab(options.vocab)
      vocab = parsed.vocab
      inferredSize = Math.max(parsed.maxId + 1, 1)
    }

    const vocabSize = options.vocabSize === undefined
      ? inferredSize
      : options.vocabSize
    if (typeof vocabSize !== 'number' || !Number.isInteger(vocabSize) || vocabSize < inferredSize) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `KokoroTokenizer() vocabSize must be an integer >= ${inferredSize}, received ${String(vocabSize)}`
      )
    }

    const maxPhonemes = options.maxPhonemes === undefined
      ? MAX_KOKORO_PHONEMES
      : options.maxPhonemes
    if (typeof maxPhonemes !== 'number' || !Number.isInteger(maxPhonemes) || maxPhonemes < 1) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `KokoroTokenizer() maxPhonemes must be a positive integer, received ${String(maxPhonemes)}`
      )
    }

    const idToSymbol = new Array(vocabSize).fill('')
    idToSymbol[KOKORO_PAD_TOKEN_ID] = PAD_SYMBOL
    const syms = Object.keys(vocab)
    for (let i = 0; i < syms.length; i++) {
      const s = syms[i]
      idToSymbol[vocab[s]] = s
    }

    this.vocab = vocab
    this.vocabSize = vocabSize
    this.padTokenId = KOKORO_PAD_TOKEN_ID
    this.maxPhonemes = maxPhonemes
    Object.defineProperty(this, '_idToSymbol', {
      value: Object.freeze(idToSymbol),
      enumerable: false
    })
  }

  hasSymbol (symbol) {
    return typeof symbol === 'string' && Object.hasOwn(this.vocab, symbol)
  }

  encode (phonemes, options = {}) {
    if (typeof phonemes !== 'string' || phonemes.includes('\0')) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'KokoroTokenizer.encode() phonemes must be a string without NUL bytes'
      )
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'KokoroTokenizer.encode() options must be a plain object')
    }
    const addSpecialTokens = options.addSpecialTokens === undefined ? true : Boolean(options.addSpecialTokens)
    const truncate = options.truncate === undefined ? true : Boolean(options.truncate)

    const ids = []
    for (const ch of phonemes) {
      if (Object.hasOwn(this.vocab, ch)) {
        const id = this.vocab[ch]
        if (id !== KOKORO_PAD_TOKEN_ID) {
          ids.push(id)
        }
      }
    }

    if (ids.length > this.maxPhonemes) {
      if (!truncate) {
        throw new MLXError(
          ERR_CODES.OUT_OF_BOUNDS,
          `KokoroTokenizer.encode() phoneme token length (${ids.length}) exceeds maxPhonemes (${this.maxPhonemes})`
        )
      }
      ids.length = this.maxPhonemes
    }

    return addSpecialTokens
      ? [KOKORO_PAD_TOKEN_ID, ...ids, KOKORO_PAD_TOKEN_ID]
      : ids
  }

  decode (tokenIds, options = {}) {
    if (
      !Array.isArray(tokenIds) &&
      !(tokenIds instanceof Int32Array) &&
      !(tokenIds instanceof Uint32Array)
    ) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'KokoroTokenizer.decode() tokenIds must be an Array, Int32Array, or Uint32Array'
      )
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'KokoroTokenizer.decode() options must be a plain object')
    }
    const skipSpecialTokens = options.skipSpecialTokens === undefined ? true : Boolean(options.skipSpecialTokens)

    let out = ''
    for (let i = 0; i < tokenIds.length; i++) {
      const id = tokenIds[i]
      if (typeof id !== 'number' || !Number.isInteger(id) || id < 0 || id >= this.vocabSize) {
        throw new MLXError(
          ERR_CODES.OUT_OF_BOUNDS,
          `KokoroTokenizer.decode() token ID ${String(id)} at index ${i} is out of range [0, ${this.vocabSize})`
        )
      }
      if (skipSpecialTokens && id === KOKORO_PAD_TOKEN_ID) {
        continue
      }
      out += this._idToSymbol[id]
    }
    return out
  }

  static fromPretrained (modelDirOrConfig = null, config = null) {
    let rawCfg = config
    if (typeof modelDirOrConfig === 'string') {
      if (modelDirOrConfig.length === 0 || modelDirOrConfig.includes('\0')) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          'KokoroTokenizer.fromPretrained() modelDir must be a non-empty path without NUL bytes'
        )
      }
      const configPath = path.join(modelDirOrConfig, 'config.json')
      if (fs.existsSync(configPath)) {
        try {
          rawCfg = JSON.parse(fs.readFileSync(configPath, 'utf8'))
        } catch (err) {
          throw new MLXError(
            ERR_CODES.IO,
            `KokoroTokenizer.fromPretrained() failed to parse "${configPath}": ${err.message}`,
            { cause: err }
          )
        }
      }
    } else if (modelDirOrConfig !== null) {
      if (!isPlainObject(modelDirOrConfig)) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          'KokoroTokenizer.fromPretrained() expects a directory path string, plain config object, or null'
        )
      }
      rawCfg = modelDirOrConfig
    }

    if (rawCfg === null || rawCfg === undefined) {
      return new KokoroTokenizer()
    }
    if (!isPlainObject(rawCfg)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'KokoroTokenizer.fromPretrained() config must be a plain object'
      )
    }

    const opts = {}
    if (rawCfg.vocab !== undefined && rawCfg.vocab !== null) {
      opts.vocab = rawCfg.vocab
    }
    if (typeof rawCfg.n_token === 'number') {
      opts.vocabSize = rawCfg.n_token
    }
    const maxPos = rawCfg.plbert?.max_position_embeddings
    if (typeof maxPos === 'number' && Number.isInteger(maxPos) && maxPos >= 3) {
      opts.maxPhonemes = maxPos - 2
    }
    return new KokoroTokenizer(opts)
  }
}
