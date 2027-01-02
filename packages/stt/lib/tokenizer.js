import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { ERR_CODES, MLXError } from 'mlx-core'

const LANGUAGE_ENTRIES = [
  ['en', 'english'],
  ['zh', 'chinese'],
  ['de', 'german'],
  ['es', 'spanish'],
  ['ru', 'russian'],
  ['ko', 'korean'],
  ['fr', 'french'],
  ['ja', 'japanese'],
  ['pt', 'portuguese'],
  ['tr', 'turkish'],
  ['pl', 'polish'],
  ['ca', 'catalan'],
  ['nl', 'dutch'],
  ['ar', 'arabic'],
  ['sv', 'swedish'],
  ['it', 'italian'],
  ['id', 'indonesian'],
  ['hi', 'hindi'],
  ['fi', 'finnish'],
  ['vi', 'vietnamese'],
  ['he', 'hebrew'],
  ['uk', 'ukrainian'],
  ['el', 'greek'],
  ['ms', 'malay'],
  ['cs', 'czech'],
  ['ro', 'romanian'],
  ['da', 'danish'],
  ['hu', 'hungarian'],
  ['ta', 'tamil'],
  ['no', 'norwegian'],
  ['th', 'thai'],
  ['ur', 'urdu'],
  ['hr', 'croatian'],
  ['bg', 'bulgarian'],
  ['lt', 'lithuanian'],
  ['la', 'latin'],
  ['mi', 'maori'],
  ['ml', 'malayalam'],
  ['cy', 'welsh'],
  ['sk', 'slovak'],
  ['te', 'telugu'],
  ['fa', 'persian'],
  ['lv', 'latvian'],
  ['bn', 'bengali'],
  ['sr', 'serbian'],
  ['az', 'azerbaijani'],
  ['sl', 'slovenian'],
  ['kn', 'kannada'],
  ['et', 'estonian'],
  ['mk', 'macedonian'],
  ['br', 'breton'],
  ['eu', 'basque'],
  ['is', 'icelandic'],
  ['hy', 'armenian'],
  ['ne', 'nepali'],
  ['mn', 'mongolian'],
  ['bs', 'bosnian'],
  ['kk', 'kazakh'],
  ['sq', 'albanian'],
  ['sw', 'swahili'],
  ['gl', 'galician'],
  ['mr', 'marathi'],
  ['pa', 'punjabi'],
  ['si', 'sinhala'],
  ['km', 'khmer'],
  ['sn', 'shona'],
  ['yo', 'yoruba'],
  ['so', 'somali'],
  ['af', 'afrikaans'],
  ['oc', 'occitan'],
  ['ka', 'georgian'],
  ['be', 'belarusian'],
  ['tg', 'tajik'],
  ['sd', 'sindhi'],
  ['gu', 'gujarati'],
  ['am', 'amharic'],
  ['yi', 'yiddish'],
  ['lo', 'lao'],
  ['uz', 'uzbek'],
  ['fo', 'faroese'],
  ['ht', 'haitian creole'],
  ['ps', 'pashto'],
  ['tk', 'turkmen'],
  ['nn', 'nynorsk'],
  ['mt', 'maltese'],
  ['sa', 'sanskrit'],
  ['lb', 'luxembourgish'],
  ['my', 'myanmar'],
  ['bo', 'tibetan'],
  ['tl', 'tagalog'],
  ['mg', 'malagasy'],
  ['as', 'assamese'],
  ['tt', 'tatar'],
  ['haw', 'hawaiian'],
  ['ln', 'lingala'],
  ['ha', 'hausa'],
  ['ba', 'bashkir'],
  ['jw', 'javanese'],
  ['su', 'sundanese'],
  ['yue', 'cantonese']
]

export const WHISPER_LANGUAGES = Object.freeze(Object.fromEntries(LANGUAGE_ENTRIES))

const NAME_TO_CODE = new Map()
for (const [code, name] of LANGUAGE_ENTRIES) {
  NAME_TO_CODE.set(code, code)
  NAME_TO_CODE.set(name, code)
}

export function resolveLanguageCode (language) {
  if (typeof language !== 'string' || language.trim().length === 0) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'resolveLanguageCode() language must be a non-empty string')
  }
  const normalized = language.trim().toLowerCase().replace(/^<\|/, '').replace(/\|>$/, '')
  const code = NAME_TO_CODE.get(normalized)
  if (code === undefined) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `Unsupported Whisper language "${language}"`
    )
  }
  return code
}

export function bytesToUnicode () {
  const byteToChar = new Array(256)
  const charToByte = new Map()
  const direct = new Set()

  for (let b = 33; b <= 126; b++) direct.add(b)
  for (let b = 161; b <= 172; b++) direct.add(b)
  for (let b = 174; b <= 255; b++) direct.add(b)

  let extra = 0
  for (let b = 0; b < 256; b++) {
    const codePoint = direct.has(b) ? b : (256 + extra++)
    const ch = String.fromCharCode(codePoint)
    byteToChar[b] = ch
    charToByte.set(ch, b)
  }

  return { byteToChar, charToByte }
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = bytesToUnicode()
const UTF8_ENCODER = new TextEncoder()
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: false })

// GPT-2 / Whisper pre-tokenization pattern
const GPT2_PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu

const TIKTOKEN_ASSET_URL = new URL('../assets/tiktoken.bin.br', import.meta.url)
const TIKTOKEN_BLOCK_BYTES = 200256
const TIKTOKEN_MERGE_COUNT = 50000
const BUILTIN_TIKTOKEN_CACHE = Object.create(null)
let rawTiktokenBundle = null

export function clearWhisperTokenizerCache () {
  rawTiktokenBundle = null
  const keys = Object.keys(BUILTIN_TIKTOKEN_CACHE)
  for (let i = 0; i < keys.length; i++) {
    delete BUILTIN_TIKTOKEN_CACHE[keys[i]]
  }
}

function getBuiltinTiktokenTables (kind) {
  const cached = BUILTIN_TIKTOKEN_CACHE[kind]
  if (cached !== undefined) {
    return cached
  }
  if (rawTiktokenBundle === null) {
    rawTiktokenBundle = zlib.brotliDecompressSync(fs.readFileSync(TIKTOKEN_ASSET_URL))
  }
  const baseOffset = kind === 'gpt2' ? 0 : TIKTOKEN_BLOCK_BYTES
  const leftLoOff = baseOffset + 256
  const leftHiOff = leftLoOff + TIKTOKEN_MERGE_COUNT
  const rightLoOff = leftHiOff + TIKTOKEN_MERGE_COUNT
  const rightHiOff = rightLoOff + TIKTOKEN_MERGE_COUNT

  const idToStr = new Array(kind === 'gpt2' ? 50256 : 50257)
  const tokenToId = new Map()
  const idToToken = new Map()
  const bpeRanks = new Map()

  for (let id = 0; id < 256; id++) {
    const tok = BYTE_TO_CHAR[rawTiktokenBundle[baseOffset + id]]
    idToStr[id] = tok
    tokenToId.set(tok, id)
    idToToken.set(id, tok)
  }

  for (let m = 0; m < TIKTOKEN_MERGE_COUNT; m++) {
    const id = 256 + m
    const leftId = rawTiktokenBundle[leftLoOff + m] | (rawTiktokenBundle[leftHiOff + m] << 8)
    const rightId = rawTiktokenBundle[rightLoOff + m] | (rawTiktokenBundle[rightHiOff + m] << 8)
    const leftTok = idToStr[leftId]
    const rightTok = idToStr[rightId]
    const merged = leftTok + rightTok
    idToStr[id] = merged
    tokenToId.set(merged, id)
    idToToken.set(id, merged)
    bpeRanks.set(`${leftTok}\0${rightTok}`, m)
  }

  let maxBaseId = 50255
  if (kind === 'multilingual') {
    idToStr[50256] = ''
    idToToken.set(50256, '')
    maxBaseId = 50256
  }

  const built = Object.freeze({ tokenToId, idToToken, bpeRanks, maxBaseId })
  BUILTIN_TIKTOKEN_CACHE[kind] = built
  return built
}

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function readJsonFile (filePath) {
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `WhisperTokenizer failed to parse "${filePath}": ${err.message}`,
      { cause: err }
    )
  }
}

function formatTimestampToken (index) {
  return `<|${(index * 0.02).toFixed(2)}|>`
}

function inferWhisperSpecialLayout (config = {}) {
  const rawVocab = config.n_vocab ?? config.vocab_size ?? 51865
  if (typeof rawVocab !== 'number' || !Number.isInteger(rawVocab) || rawVocab < 270) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `WhisperTokenizer vocabSize must be an integer >= 270, received ${String(rawVocab)}`
    )
  }

  if (rawVocab === 51864) {
    return { vocabSize: rawVocab, baseVocabEnd: 50256, isMultilingual: false, numLanguages: 99 }
  }
  if (rawVocab === 51865) {
    return { vocabSize: rawVocab, baseVocabEnd: 50257, isMultilingual: true, numLanguages: 99 }
  }
  if (rawVocab >= 51866) {
    const numLanguages = Math.min(LANGUAGE_ENTRIES.length, 100)
    return { vocabSize: rawVocab, baseVocabEnd: 50257, isMultilingual: true, numLanguages }
  }

  // Miniature / synthetic test checkpoint (270 <= n_vocab < 51864)
  const isMultilingual = config.isMultilingual === undefined ? true : Boolean(config.isMultilingual)
  const maxLangs = Math.max(1, Math.min(4, rawVocab - 266))
  return {
    vocabSize: rawVocab,
    baseVocabEnd: 256,
    isMultilingual,
    numLanguages: maxLangs
  }
}

function populateWhisperSpecials (tokenToId, idToToken, specialIds, layout) {
  const registerSpecial = (tok, id) => {
    tokenToId.set(tok, id)
    idToToken.set(id, tok)
    specialIds.add(id)
    return id
  }

  const ensureSpecial = (tok, fallbackCursorRef) => {
    const existing = tokenToId.get(tok)
    if (existing !== undefined) {
      specialIds.add(existing)
      idToToken.set(existing, tok)
      if (existing >= fallbackCursorRef.next) {
        fallbackCursorRef.next = existing + 1
      }
      return existing
    }
    const assigned = fallbackCursorRef.next++
    return registerSpecial(tok, assigned)
  }

  const cursor = { next: layout.baseVocabEnd }
  const eot = ensureSpecial('<|endoftext|>', cursor)
  const sot = ensureSpecial('<|startoftranscript|>', cursor)

  const languageTokens = new Map()
  for (let i = 0; i < layout.numLanguages; i++) {
    const code = LANGUAGE_ENTRIES[i][0]
    const id = ensureSpecial(`<|${code}|>`, cursor)
    languageTokens.set(code, id)
  }

  const translate = ensureSpecial('<|translate|>', cursor)
  const transcribe = ensureSpecial('<|transcribe|>', cursor)
  const sotLm = ensureSpecial('<|startoflm|>', cursor)
  const sotPrev = ensureSpecial('<|startofprev|>', cursor)
  const noSpeech = ensureSpecial('<|nospeech|>', cursor)
  const noTimestamps = ensureSpecial('<|notimestamps|>', cursor)

  const timestampBegin = tokenToId.get('<|0.00|>') ?? (noTimestamps + 1)
  cursor.next = Math.max(cursor.next, timestampBegin)

  const maxTimestampTokens = Math.min(1501, Math.max(1, layout.vocabSize - timestampBegin))
  for (let t = 0; t < maxTimestampTokens; t++) {
    const tok = formatTimestampToken(t)
    const id = timestampBegin + t
    registerSpecial(tok, id)
  }
  const timestampEnd = timestampBegin + maxTimestampTokens - 1

  return {
    eot,
    sot,
    translate,
    transcribe,
    sotLm,
    sotPrev,
    noSpeech,
    noTimestamps,
    timestampBegin,
    timestampEnd,
    languageTokens
  }
}

export class WhisperTokenizer {
  #tokenToId
  #idToToken
  #bpeRanks
  #specialIds
  #specialRegex
  #bpeCache = new Map()

  constructor ({
    vocab = null,
    merges = null,
    addedTokens = null,
    config = {}
  } = {}) {
    if (!isPlainObject(config)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'WhisperTokenizer() config must be a plain object')
    }

    const tokenToId = new Map()
    const idToToken = new Map()
    const specialIds = new Set()
    const layout = inferWhisperSpecialLayout(config)
    let bpeRanks = new Map()

    let maxBaseId = -1
    if (vocab !== null) {
      if (!isPlainObject(vocab)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, 'WhisperTokenizer() vocab must be a plain object')
      }
      for (const [tok, id] of Object.entries(vocab)) {
        if (typeof id === 'number' && Number.isInteger(id) && id >= 0) {
          tokenToId.set(tok, id)
          idToToken.set(id, tok)
          if (!tok.startsWith('<|') && id > maxBaseId) {
            maxBaseId = id
          }
        }
      }
    } else if (layout.vocabSize >= 51864) {
      const builtin = getBuiltinTiktokenTables(layout.vocabSize === 51864 ? 'gpt2' : 'multilingual')
      for (const [tok, id] of builtin.tokenToId) {
        tokenToId.set(tok, id)
      }
      for (const [id, tok] of builtin.idToToken) {
        idToToken.set(id, tok)
      }
      bpeRanks = builtin.bpeRanks
      maxBaseId = builtin.maxBaseId
    } else {
      // Ensure all 256 GPT-2 single-byte tokens exist in miniature synthetic fallback mode
      for (let b = 0; b < 256; b++) {
        const ch = BYTE_TO_CHAR[b]
        tokenToId.set(ch, b)
        idToToken.set(b, ch)
      }
      maxBaseId = 255
    }

    if (Array.isArray(addedTokens)) {
      for (let i = 0; i < addedTokens.length; i++) {
        const entry = addedTokens[i]
        if (isPlainObject(entry) && typeof entry.content === 'string' && Number.isInteger(entry.id) && entry.id >= 0) {
          tokenToId.set(entry.content, entry.id)
          idToToken.set(entry.id, entry.content)
          if (entry.special !== false) {
            specialIds.add(entry.id)
          }
        }
      }
    }

    if (Array.isArray(merges)) {
      bpeRanks = new Map()
      for (let rank = 0; rank < merges.length; rank++) {
        const item = merges[rank]
        if (typeof item === 'string') {
          const sp = item.indexOf(' ')
          if (sp > 0) {
            bpeRanks.set(`${item.slice(0, sp)}\0${item.slice(sp + 1)}`, rank)
          }
        } else if (Array.isArray(item) && item.length === 2 && typeof item[0] === 'string' && typeof item[1] === 'string') {
          bpeRanks.set(`${item[0]}\0${item[1]}`, rank)
        }
      }
    }

    if (maxBaseId + 1 > layout.baseVocabEnd) {
      layout.baseVocabEnd = maxBaseId + 1
    }
    const meta = populateWhisperSpecials(tokenToId, idToToken, specialIds, layout)

    this.#tokenToId = tokenToId
    this.#idToToken = idToToken
    this.#bpeRanks = bpeRanks
    this.#specialIds = specialIds

    // Build special-token recognizer regex covering standard `<|...|>` tags plus arbitrary escaped `addedTokens`
    const extraSpecials = Iterator.from(this.#specialIds)
      .map(id => this.#idToToken.get(id))
      .filter(tok => typeof tok === 'string' && tok.length > 0 && !/^<\|[a-z0-9.]+\|>$/.test(tok))
      .toArray()
      .sort((a, b) => b.length - a.length)
      .map(tok => RegExp.escape(tok))
    const pattern = extraSpecials.length > 0
      ? `${extraSpecials.join('|')}|<\\|[a-z0-9.]+\\|>`
      : '<\\|[a-z0-9.]+\\|>'
    this.#specialRegex = new RegExp(pattern, 'g')

    this.eot = meta.eot
    this.sot = meta.sot
    this.translate = meta.translate
    this.transcribe = meta.transcribe
    this.sotLm = meta.sotLm
    this.sotPrev = meta.sotPrev
    this.noSpeech = meta.noSpeech
    this.noTimestamps = meta.noTimestamps
    this.timestampBegin = meta.timestampBegin
    this.timestampEnd = meta.timestampEnd
    this.languageTokens = meta.languageTokens
    this.isMultilingual = layout.isMultilingual
    this.vocabSize = Math.max(layout.vocabSize, meta.timestampEnd + 1)
  }

  static fromPretrained (modelDir = null, config = {}) {
    if (modelDir === null || modelDir === undefined) {
      return new WhisperTokenizer({ config })
    }
    if (typeof modelDir !== 'string' || modelDir.length === 0 || modelDir.includes('\0')) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'WhisperTokenizer.fromPretrained() modelDir must be a non-empty string without NUL bytes'
      )
    }

    const resolvedDir = path.resolve(modelDir)
    let resolvedConfig = config
    const cfgPath = path.join(resolvedDir, 'config.json')
    if (Object.keys(config).length === 0 && fs.existsSync(cfgPath)) {
      const diskCfg = readJsonFile(cfgPath)
      if (isPlainObject(diskCfg)) {
        resolvedConfig = diskCfg
      }
    }

    const tokJsonPath = path.join(resolvedDir, 'tokenizer.json')
    if (fs.existsSync(tokJsonPath)) {
      const parsed = readJsonFile(tokJsonPath)
      const vocab = isPlainObject(parsed?.model?.vocab) ? parsed.model.vocab : null
      const merges = Array.isArray(parsed?.model?.merges) ? parsed.model.merges : null
      const addedTokens = Array.isArray(parsed?.added_tokens) ? parsed.added_tokens : null
      return new WhisperTokenizer({ vocab, merges, addedTokens, config: resolvedConfig })
    }

    const vocabJsonPath = path.join(resolvedDir, 'vocab.json')
    if (fs.existsSync(vocabJsonPath)) {
      const vocab = readJsonFile(vocabJsonPath)
      let merges = null
      const mergesPath = path.join(resolvedDir, 'merges.txt')
      if (fs.existsSync(mergesPath)) {
        const lines = fs.readFileSync(mergesPath, 'utf8').split(/\r?\n/)
        merges = lines.filter(l => l.length > 0 && !l.startsWith('#'))
      }
      let addedTokens = null
      const addedPath = path.join(resolvedDir, 'added_tokens.json')
      if (fs.existsSync(addedPath)) {
        const rawAdded = readJsonFile(addedPath)
        if (isPlainObject(rawAdded)) {
          addedTokens = Object.entries(rawAdded).map(([content, id]) => ({
            content,
            id,
            special: true
          }))
        }
      }
      return new WhisperTokenizer({ vocab, merges, addedTokens, config: resolvedConfig })
    }

    return new WhisperTokenizer({ config: resolvedConfig })
  }

  getLanguageToken (language) {
    const code = resolveLanguageCode(language)
    const id = this.languageTokens.get(code)
    if (id === undefined) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Language "${code}" is not present in this WhisperTokenizer (${this.languageTokens.size} languages loaded)`
      )
    }
    return id
  }

  isTimestampToken (tokenId) {
    return Number.isInteger(tokenId) && tokenId >= this.timestampBegin && tokenId <= this.timestampEnd
  }

  isSpecialToken (tokenId) {
    return this.#specialIds.has(tokenId)
  }

  tokenToTimestamp (tokenId) {
    if (!this.isTimestampToken(tokenId)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `tokenToTimestamp() token ID ${String(tokenId)} is outside timestamp range [${this.timestampBegin}, ${this.timestampEnd}]`
      )
    }
    return Math.round((tokenId - this.timestampBegin) * 2) / 100
  }

  timestampToToken (seconds) {
    if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `timestampToToken() seconds must be a non-negative finite number, received ${String(seconds)}`
      )
    }
    const maxIndex = this.timestampEnd - this.timestampBegin
    const stepIdx = Math.min(maxIndex, Math.round(seconds / 0.02))
    return this.timestampBegin + stepIdx
  }

  sotSequence (options = {}) {
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'sotSequence() options must be a plain object')
    }
    const task = options.task === undefined ? 'transcribe' : options.task
    if (task !== 'transcribe' && task !== 'translate') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `sotSequence() task must be "transcribe" or "translate", received "${String(task)}"`
      )
    }
    const timestamps = options.timestamps === undefined ? true : Boolean(options.timestamps)

    const seq = [this.sot]
    if (this.isMultilingual) {
      const lang = options.language === undefined || options.language === null ? 'en' : options.language
      seq.push(this.getLanguageToken(lang))
      seq.push(task === 'translate' ? this.translate : this.transcribe)
    }
    if (!timestamps) {
      seq.push(this.noTimestamps)
    }
    return seq
  }

  #bpe (piece) {
    const cached = this.#bpeCache.get(piece)
    if (cached !== undefined) {
      return cached
    }

    let word = Array.from(piece)
    if (word.length <= 1 || this.#bpeRanks.size === 0) {
      return word
    }

    while (word.length > 1) {
      let bestRank = Infinity
      let bestFirst = null
      let bestSecond = null

      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.#bpeRanks.get(`${word[i]}\0${word[i + 1]}`)
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank
          bestFirst = word[i]
          bestSecond = word[i + 1]
        }
      }

      if (bestFirst === null) {
        break
      }

      const nextWord = []
      let i = 0
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === bestFirst && word[i + 1] === bestSecond) {
          nextWord.push(bestFirst + bestSecond)
          i += 2
        } else {
          nextWord.push(word[i])
          i += 1
        }
      }
      word = nextWord
    }

    if (this.#bpeCache.size >= 4096) {
      this.#bpeCache.clear()
    }
    this.#bpeCache.set(piece, word)
    return word
  }

  #encodePlainSpan (span, outIds) {
    const matches = span.match(GPT2_PAT)
    for (let m = 0; m < matches.length; m++) {
      const utf8 = UTF8_ENCODER.encode(matches[m])
      let mapped = ''
      for (let i = 0; i < utf8.length; i++) {
        mapped += BYTE_TO_CHAR[utf8[i]]
      }
      const bpeTokens = this.#bpe(mapped)
      for (let i = 0; i < bpeTokens.length; i++) {
        const tok = bpeTokens[i]
        const id = this.#tokenToId.get(tok)
        if (id !== undefined) {
          outIds.push(id)
        } else {
          // Byte-level fallback if subword is absent from partial custom vocab
          for (let c = 0; c < tok.length; c++) {
            const byteId = this.#tokenToId.get(tok[c])
            if (byteId !== undefined) {
              outIds.push(byteId)
            }
          }
        }
      }
    }
  }

  encode (text, options = {}) {
    if (typeof text !== 'string') {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'WhisperTokenizer.encode() text must be a string')
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'WhisperTokenizer.encode() options must be a plain object')
    }
    if (text.length === 0) {
      return []
    }

    const allowSpecial = options.allowSpecial === undefined ? false : Boolean(options.allowSpecial)
    const outIds = []

    if (!allowSpecial) {
      this.#encodePlainSpan(text, outIds)
      return outIds
    }

    let lastIdx = 0
    this.#specialRegex.lastIndex = 0
    let match
    while ((match = this.#specialRegex.exec(text)) !== null) {
      const tag = match[0]
      const specialId = this.#tokenToId.get(tag)
      if (specialId !== undefined && this.#specialIds.has(specialId)) {
        if (match.index > lastIdx) {
          this.#encodePlainSpan(text.slice(lastIdx, match.index), outIds)
        }
        outIds.push(specialId)
        lastIdx = match.index + tag.length
      }
    }
    if (lastIdx < text.length) {
      this.#encodePlainSpan(text.slice(lastIdx), outIds)
    }
    return outIds
  }

  decode (tokenIds, options = {}) {
    if (
      !Array.isArray(tokenIds) &&
      !(tokenIds instanceof Int32Array) &&
      !(tokenIds instanceof Uint32Array)
    ) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'WhisperTokenizer.decode() tokenIds must be an Array, Int32Array, or Uint32Array'
      )
    }
    if (!isPlainObject(options)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'WhisperTokenizer.decode() options must be a plain object')
    }

    const skipSpecialTokens = options.skipSpecialTokens === undefined
      ? true
      : Boolean(options.skipSpecialTokens)

    const byteAccumulator = []
    const textParts = []

    const flushBytes = () => {
      if (byteAccumulator.length > 0) {
        textParts.push(UTF8_DECODER.decode(Uint8Array.from(byteAccumulator)))
        byteAccumulator.length = 0
      }
    }

    for (let i = 0; i < tokenIds.length; i++) {
      const id = tokenIds[i]
      if (this.#specialIds.has(id)) {
        if (!skipSpecialTokens) {
          flushBytes()
          textParts.push(this.#idToToken.get(id))
        }
        continue
      }

      const tok = this.#idToToken.get(id)
      if (tok === undefined) {
        continue
      }

      for (let c = 0; c < tok.length; c++) {
        const b = CHAR_TO_BYTE.get(tok[c])
        if (b !== undefined) {
          byteAccumulator.push(b)
        } else {
          flushBytes()
          textParts.push(tok[c])
        }
      }
    }

    flushBytes()
    return textParts.join('')
  }

  decodeWithTimestamps (tokenIds, options = {}) {
    if (
      !Array.isArray(tokenIds) &&
      !(tokenIds instanceof Int32Array) &&
      !(tokenIds instanceof Uint32Array)
    ) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'WhisperTokenizer.decodeWithTimestamps() tokenIds must be an Array, Int32Array, or Uint32Array'
      )
    }
    if (!isPlainObject(options)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'WhisperTokenizer.decodeWithTimestamps() options must be a plain object'
      )
    }
    const timeOffset = options.timeOffset === undefined ? 0 : options.timeOffset
    const windowDuration = options.windowDuration === undefined ? 30.0 : options.windowDuration

    const segments = []
    let currentStart = 0
    let hasExplicitStart = false
    let currentTokens = []

    for (let i = 0; i < tokenIds.length; i++) {
      const id = tokenIds[i]
      if (this.isTimestampToken(id)) {
        const ts = this.tokenToTimestamp(id)
        if (currentTokens.length > 0) {
          const text = this.decode(currentTokens, { skipSpecialTokens: true })
          segments.push({
            start: Math.round((timeOffset + currentStart) * 1000) / 1000,
            end: Math.round((timeOffset + Math.max(currentStart, ts)) * 1000) / 1000,
            text,
            tokens: currentTokens
          })
          currentTokens = []
          currentStart = ts
          hasExplicitStart = true
        } else {
          currentStart = ts
          hasExplicitStart = true
        }
      } else if (!this.#specialIds.has(id)) {
        currentTokens.push(id)
      }
    }

    if (currentTokens.length > 0) {
      const text = this.decode(currentTokens, { skipSpecialTokens: true })
      const fallbackEnd = hasExplicitStart
        ? Math.max(currentStart, windowDuration)
        : windowDuration
      segments.push({
        start: Math.round((timeOffset + currentStart) * 1000) / 1000,
        end: Math.round((timeOffset + fallbackEnd) * 1000) / 1000,
        text,
        tokens: currentTokens
      })
    }

    return {
      text: this.decode(tokenIds, { skipSpecialTokens: true }),
      segments
    }
  }
}
