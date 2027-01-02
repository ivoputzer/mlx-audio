import fs from 'node:fs'
import zlib from 'node:zlib'
import { ERR_CODES, MLXError } from 'mlx-core'
import { KOKORO_DEFAULT_VOCAB } from './tokenizer.js'

const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])
const EN_LEXICON_ASSET_URL = new URL('../assets/en_lexicon.bin.br', import.meta.url)
const UTF8_ENCODER = new TextEncoder()

let builtinLexiconTable = null
const BUILTIN_LOOKUP_CACHE = new Map()

export function clearPhonemizerCache () {
  builtinLexiconTable = null
  BUILTIN_LOOKUP_CACHE.clear()
}

function getBuiltinLexiconTable () {
  if (builtinLexiconTable !== null) {
    return builtinLexiconTable
  }
  const buf = zlib.brotliDecompressSync(fs.readFileSync(EN_LEXICON_ASSET_URL))
  const count = buf.readUInt32LE(4)
  const blockSize = buf.readUInt16LE(8)
  const symCount = buf.readUInt16LE(10)
  const symTable = new Array(symCount)
  for (let i = 0; i < symCount; i++) {
    symTable[i] = String.fromCharCode(buf.readUInt16LE(12 + i * 2))
  }

  const numBlocks = Math.ceil(count / blockSize)
  let cursor = 12 + symCount * 2
  const lcpArr = buf.subarray(cursor, cursor + count)
  cursor += count
  const sufLenArr = buf.subarray(cursor, cursor + count)
  cursor += count
  const sufBase = cursor

  const blockWordOffs = new Uint32Array(numBlocks)
  let wordBytesTotal = 0
  for (let i = 0; i < count; i++) {
    if ((i & (blockSize - 1)) === 0) {
      blockWordOffs[Math.floor(i / blockSize)] = wordBytesTotal
    }
    wordBytesTotal += sufLenArr[i]
  }
  cursor += wordBytesTotal

  const psLenArr = buf.subarray(cursor, cursor + count)
  cursor += count
  const psBase = cursor

  const blockPsOffs = new Uint32Array(numBlocks)
  let psBytesTotal = 0
  for (let i = 0; i < count; i++) {
    if ((i & (blockSize - 1)) === 0) {
      blockPsOffs[Math.floor(i / blockSize)] = psBytesTotal
    }
    psBytesTotal += psLenArr[i]
  }

  builtinLexiconTable = Object.freeze({
    buf,
    count,
    blockSize,
    numBlocks,
    symTable,
    lcpArr,
    sufLenArr,
    sufBase,
    blockWordOffs,
    psLenArr,
    psBase,
    blockPsOffs
  })
  return builtinLexiconTable
}

function decodeLexiconPhonemes (buf, symTable, offset, length) {
  let out = ''
  for (let i = 0; i < length; i++) {
    out += symTable[buf[offset + i]]
  }
  return out
}

function lookupBinaryLexicon (word) {
  const cached = BUILTIN_LOOKUP_CACHE.get(word)
  if (cached !== undefined) {
    return cached
  }

  const table = getBuiltinLexiconTable()
  const {
    buf,
    count,
    blockSize,
    numBlocks,
    symTable,
    lcpArr,
    sufLenArr,
    sufBase,
    blockWordOffs,
    psLenArr,
    psBase,
    blockPsOffs
  } = table

  const target = UTF8_ENCODER.encode(word)
  let lo = 0
  let hi = numBlocks - 1
  let block = 0

  while (lo <= hi) {
    const mid = (lo + hi) >>> 1
    const firstIdx = mid * blockSize
    const aOff = sufBase + blockWordOffs[mid]
    const aLen = sufLenArr[firstIdx]
    const minLen = Math.min(target.length, aLen)
    let cmp = 0
    for (let j = 0; j < minLen; j++) {
      const diff = target[j] - buf[aOff + j]
      if (diff !== 0) {
        cmp = diff
        break
      }
    }
    if (cmp === 0) cmp = target.length - aLen
    if (cmp === 0) {
      const hit = decodeLexiconPhonemes(buf, symTable, psBase + blockPsOffs[mid], psLenArr[firstIdx])
      BUILTIN_LOOKUP_CACHE.set(word, hit)
      return hit
    }
    if (cmp > 0) {
      block = mid
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }

  const start = block * blockSize
  const end = Math.min(count, start + blockSize)
  let wOff = sufBase + blockWordOffs[block]
  let pOff = psBase + blockPsOffs[block]
  let matchedPrefix = 0
  const len0 = sufLenArr[start]
  const min0 = Math.min(target.length, len0)
  while (matchedPrefix < min0 && target[matchedPrefix] === buf[wOff + matchedPrefix]) {
    matchedPrefix++
  }
  wOff += len0
  pOff += psLenArr[start]

  for (let i = start + 1; i < end; i++) {
    const lcp = lcpArr[i]
    const slen = sufLenArr[i]
    const plen = psLenArr[i]
    if (lcp < matchedPrefix) {
      BUILTIN_LOOKUP_CACHE.set(word, null)
      return null
    }
    if (lcp === matchedPrefix) {
      const remLim = Math.min(target.length - lcp, slen)
      let j = 0
      while (j < remLim && target[lcp + j] === buf[wOff + j]) {
        j++
      }
      matchedPrefix = lcp + j
      if (j === slen && target.length === lcp + slen) {
        const hit = decodeLexiconPhonemes(buf, symTable, pOff, plen)
        BUILTIN_LOOKUP_CACHE.set(word, hit)
        return hit
      }
      if (j < slen && (lcp + j === target.length || target[lcp + j] < buf[wOff + j])) {
        BUILTIN_LOOKUP_CACHE.set(word, null)
        return null
      }
    }
    wOff += slen
    pOff += plen
  }

  BUILTIN_LOOKUP_CACHE.set(word, null)
  return null
}

const ONES = [
  'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
  'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen',
  'seventeen', 'eighteen', 'nineteen'
]

const TENS = [
  '', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'
]

const ORDINAL_IRREGULARS = Object.freeze({
  one: 'first',
  two: 'second',
  three: 'third',
  five: 'fifth',
  eight: 'eighth',
  nine: 'ninth',
  twelve: 'twelfth'
})

const ABBREVIATIONS = [
  [/\bMrs\./gi, 'Missus'],
  [/\bMr\./gi, 'Mister'],
  [/\bMs\./gi, 'Miss'],
  [/\bDr\./gi, 'Doctor'],
  [/\bProf\./gi, 'Professor'],
  [/\bJr\./gi, 'Junior'],
  [/\bSr\./gi, 'Senior'],
  [/\bSt\./gi, 'Saint'],
  [/\bvs\./gi, 'versus'],
  [/\betc\./gi, 'et cetera'],
  [/\be\.g\./gi, 'for example'],
  [/\bi\.e\./gi, 'that is']
]

const FREQ_UNITS = Object.freeze({
  ghz: 'gigahertz',
  mhz: 'megahertz',
  khz: 'kilohertz',
  hz: 'hertz'
})

const ATTACHED_UNITS = Object.freeze({
  TB: ['terabyte', 'terabytes'],
  GB: ['gigabyte', 'gigabytes'],
  MB: ['megabyte', 'megabytes'],
  KB: ['kilobyte', 'kilobytes'],
  ms: ['millisecond', 'milliseconds'],
  µs: ['microsecond', 'microseconds'],
  ns: ['nanosecond', 'nanoseconds']
})

const LETTER_PHONEMES = Object.freeze({
  A: 'ˈA',
  B: 'bˈi',
  C: 'sˈi',
  D: 'dˈi',
  E: 'ˈi',
  F: 'ˈɛf',
  G: 'ʤˈi',
  H: 'ˈAʧ',
  I: 'ˈI',
  J: 'ʤˈA',
  K: 'kˈA',
  L: 'ˈɛl',
  M: 'ˈɛm',
  N: 'ˈɛn',
  O: 'ˈO',
  P: 'pˈi',
  Q: 'kjˈu',
  R: 'ˈɑɹ',
  S: 'ˈɛs',
  T: 'tˈi',
  U: 'jˈu',
  V: 'vˈi',
  W: 'dˈʌbᵊlju',
  X: 'ˈɛks',
  Y: 'wˈI',
  Z: 'zˈi'
})

const SPELLED_INITIALISMS = new Set([
  'AI', 'API', 'AST', 'BF', 'CD', 'CI', 'CJS', 'CLI', 'CPU', 'CSS',
  'DB', 'DNS', 'DOM', 'DSP', 'DTW', 'EOF', 'ES', 'ESM', 'FFT', 'FP',
  'FS', 'GC', 'GPU', 'HTML', 'HTTP', 'HTTPS', 'IDE', 'IO', 'IPC', 'ISTFT',
  'JS', 'JSON', 'JWT', 'KV', 'LLM', 'LORA', 'MFCC', 'MLP', 'MLX', 'MP',
  'NPM', 'NVME', 'OIDC', 'OS', 'PCI', 'PCM', 'PR', 'QA', 'QKV', 'RGB',
  'RMS', 'RPC', 'RSA', 'SDK', 'SHA', 'SQL', 'SSD', 'SSH', 'SSL', 'STFT',
  'STT', 'TCP', 'TLS', 'TS', 'TTS', 'UDP', 'UI', 'URL', 'USB', 'UTF',
  'UUID', 'UX', 'VAD', 'VM', 'WAV', 'XML'
])

const NON_ARTICLE_FOLLOWERS = new Set(['and', 'or', 'vs', 'versus', 'to', 'at', 'plus'])

// Core & Apple Silicon / ML domain lexicon overrides in exact Misaki v1.0 / Kokoro-82M IPA
export const ENGLISH_LEXICON = Object.freeze({
  a: 'ɐ',
  an: 'ɐn',
  apple: 'ˈæpᵊl',
  archive: 'ˈɑɹkˌIv',
  async: 'əsˈɪŋk',
  audio: 'ˈɔdiO',
  barge: 'bˈɑɹʤ',
  bfloat: 'bˈiflˌOt',
  cache: 'kˈæʃ',
  clause: 'klˈɔz',
  clean: 'klˈin',
  cleanly: 'klˈinli',
  codebase: 'kˈOdbˌAs',
  colonel: 'kˈɜɹnᵊl',
  duplex: 'dˈuplˌɛks',
  eval: 'ɪvˈæl',
  fetch: 'fˈɛʧ',
  filename: 'fˈIlnˌAm',
  float: 'flˈOt',
  gigabyte: 'ɡˈɪɡəbˌIt',
  gigabytes: 'ɡˈɪɡəbˌIts',
  gigahertz: 'ɡˈɪɡəhˌɜɹts',
  hello: 'həlˈO',
  hertz: 'hˈɜɹts',
  hi: 'hˈI',
  island: 'ˈIlənd',
  kilobyte: 'kˈɪləbˌIt',
  kilobytes: 'kˈɪləbˌIts',
  kilohertz: 'kˈɪləhˌɜɹts',
  kokoro: 'kˈOkəɹO',
  latency: 'lˈAtᵊnsi',
  macos: 'mˈækˌOˈɛs',
  megabyte: 'mˈɛɡəbˌIt',
  megabytes: 'mˈɛɡəbˌIts',
  megahertz: 'mˈɛɡəhˌɜɹts',
  metal: 'mˈɛTᵊl',
  microsecond: 'mˈIkɹOsˌɛkənd',
  microseconds: 'mˈIkɹOsˌɛkəndz',
  millisecond: 'mˈɪləsˌɛkənd',
  milliseconds: 'mˈɪləsˌɛkəndz',
  mlx: 'ˌɛmˌɛlˈɛks',
  moonshine: 'mˈunʃˌIn',
  nanosecond: 'nˈænOsˌɛkənd',
  nanoseconds: 'nˈænOsˌɛkəndz',
  of: 'ʌv',
  on: 'ˌɔn',
  phoneme: 'fˈOnˌim',
  phonemize: 'fˈOnəmˌIz',
  phonemizer: 'fˈOnəmˌIzəɹ',
  pipeline: 'pˈIplˌIn',
  prefetch: 'pɹˌifˈɛʧ',
  quantize: 'kwˈɑntˌIz',
  quantized: 'kwˈɑntˌIzd',
  queue: 'kjˈu',
  runtime: 'ɹˈʌntˌIm',
  safetensor: 'sˈAftˌɛnsəɹ',
  safetensors: 'sˈAftˌɛnsəɹz',
  schedule: 'skˈɛʤˌul',
  second: 'sˈɛkənd',
  silicon: 'sˈɪləkˌɑn',
  stream: 'stɹˈim',
  streaming: 'stɹˈimɪŋ',
  subagent: 'sˌʌbˈAʤᵊnt',
  subtoken: 'sˌʌbtˈOkən',
  subtle: 'sˈʌTᵊl',
  synthesis: 'sˈɪnθəsəs',
  tensor: 'tˈɛnsəɹ',
  tensors: 'tˈɛnsəɹz',
  terabyte: 'tˈɛɹəbˌIt',
  terabytes: 'tˈɛɹəbˌIts',
  the: 'ðə',
  though: 'ðˌO',
  thought: 'θˈɔt',
  through: 'θɹu',
  to: 'tu',
  tokenizer: 'tˈOkənˌIzəɹ',
  tough: 'tˈʌf',
  uint: 'jˈuˌɪnt',
  unified: 'jˈunəfˌId',
  vocoder: 'vˈOkˌOdəɹ',
  voice: 'vˈYs',
  whisper: 'wˈɪspəɹ',
  world: 'wˈɜɹld',
  zero: 'zˈɪɹO'
})

const CONTRACTIONS = Object.freeze({
  "can't": 'kˈænt',
  "won't": 'wˈOnt',
  "don't": 'dˈOnt',
  "doesn't": 'dˈʌzᵊnt',
  "didn't": 'dˈɪdᵊnt',
  "isn't": 'ˈɪzᵊnt',
  "aren't": 'ˌɑɹnt',
  "wasn't": 'wˈʌzᵊnt',
  "weren't": 'wˌɜɹnt',
  "haven't": 'hˈævᵊnt',
  "hasn't": 'hˈæzᵊnt',
  "hadn't": 'hˈædᵊnt',
  "couldn't": 'kˈʊdᵊnt',
  "wouldn't": 'wˈʊdᵊnt',
  "shouldn't": 'ʃˈʊdᵊnt',
  "i'm": 'ˌIm',
  "i've": 'ˌIv',
  "i'll": 'ˌIl',
  "i'd": 'ˌId',
  "you're": 'jʊɹ',
  "you've": 'juv',
  "you'll": 'jul',
  "we're": 'wɪɹ',
  "we've": 'wiv',
  "we'll": 'wil',
  "they're": 'ðɛɹ',
  "they've": 'ðAv',
  "they'll": 'ðAl',
  "it's": 'ɪts',
  "that's": 'ðˈæts',
  "what's": 'wˈʌts',
  "there's": 'ðˈɛɹz',
  "here's": 'hˈɪɹz',
  "let's": 'lˈɛts'
})

const PRODUCTIVE_PREFIXES = Object.freeze([
  ['under', 'ˌʌndəɹ'],
  ['super', 'sˌupəɹ'],
  ['micro', 'mˌIkɹO'],
  ['multi', 'mˌʌlti'],
  ['inter', 'ˌɪntəɹ'],
  ['trans', 'tɹˌænz'],
  ['hyper', 'hˌIpəɹ'],
  ['over', 'ˌOvəɹ'],
  ['auto', 'ˌɔTO'],
  ['anti', 'ˌænti'],
  ['semi', 'sˌɛmi'],
  ['post', 'pˌOst'],
  ['pre', 'pɹˌi'],
  ['non', 'nˌɑn'],
  ['sub', 'sˌʌb'],
  ['out', 'ˌWt'],
  ['mis', 'mˌɪs'],
  ['re', 'ɹˌi'],
  ['un', 'ˌʌn'],
  ['de', 'dˌi'],
  ['co', 'kˌO'],
  ['bi', 'bˌI']
])

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function assertValidText (text, fnName) {
  if (typeof text !== 'string' || text.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() text must be a string without NUL bytes`
    )
  }
}

function validateCustomLexicon (lexicon, fnName) {
  if (lexicon === undefined || lexicon === null) {
    return null
  }
  if (!isPlainObject(lexicon)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() lexicon must be a plain object`)
  }
  const map = Object.create(null)
  const keys = Object.keys(lexicon)
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]
    if (DANGEROUS_KEYS.has(k) || k.includes('\0')) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() invalid lexicon key "${k}"`)
    }
    const v = lexicon[k]
    if (typeof v !== 'string' || v.includes('\0')) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() lexicon value for "${k}" must be a string`)
    }
    map[k.toLowerCase()] = v
  }
  return map
}

function intBelowThousandToWords (n) {
  const parts = []
  const hundreds = Math.floor(n / 100)
  const rem = n % 100
  if (hundreds > 0) {
    parts.push(ONES[hundreds], 'hundred')
  }
  if (rem > 0) {
    if (rem < 20) {
      parts.push(ONES[rem])
    } else {
      const t = TENS[Math.floor(rem / 10)]
      const o = rem % 10
      parts.push(o > 0 ? `${t} ${ONES[o]}` : t)
    }
  }
  return parts.join(' ')
}

export function numberToWords (num) {
  if (typeof num !== 'number' || !Number.isFinite(num) || !Number.isInteger(num)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'numberToWords() expects a finite integer')
  }
  if (num === 0) return 'zero'
  if (num < 0) return `minus ${numberToWords(-num)}`

  const scales = [
    [1_000_000_000, 'billion'],
    [1_000_000, 'million'],
    [1_000, 'thousand']
  ]

  let rem = num
  const chunks = []
  for (let i = 0; i < scales.length; i++) {
    const [divVal, label] = scales[i]
    if (rem >= divVal) {
      const count = Math.floor(rem / divVal)
      rem %= divVal
      chunks.push(`${numberToWords(count)} ${label}`)
    }
  }
  if (rem > 0) {
    chunks.push(intBelowThousandToWords(rem))
  }
  return chunks.join(' ')
}

function ordinalToWords (num) {
  const cardinal = numberToWords(num)
  const words = cardinal.split(' ')
  const last = words[words.length - 1]
  if (Object.hasOwn(ORDINAL_IRREGULARS, last)) {
    words[words.length - 1] = ORDINAL_IRREGULARS[last]
  } else if (last.endsWith('y')) {
    words[words.length - 1] = `${last.slice(0, -1)}ieth`
  } else {
    words[words.length - 1] = `${last}th`
  }
  return words.join(' ')
}

function digitsToSpoken (digitsStr) {
  return Array.from(digitsStr, d => ONES[Number(d)]).join(' ')
}

function expandVersionSegment (seg) {
  if (seg.length > 1 && seg.startsWith('0')) {
    return digitsToSpoken(seg)
  }
  return seg.length > 12 ? digitsToSpoken(seg) : numberToWords(Number(seg))
}

function expandNumericToken (rawDigits) {
  if (rawDigits.length > 12) {
    return digitsToSpoken(rawDigits)
  }
  const val = Number(rawDigits)
  // 4-digit years like 1991 -> nineteen ninety one, 2000 -> two thousand, 2026 -> twenty twenty six
  if (rawDigits.length === 4 && val >= 1100 && val <= 2099) {
    const hi = Math.floor(val / 100)
    const lo = val % 100
    if (val >= 2000 && val <= 2009) {
      return lo === 0 ? 'two thousand' : `two thousand ${ONES[lo]}`
    }
    if (lo === 0) {
      return `${intBelowThousandToWords(hi)} hundred`
    }
    if (lo < 10) {
      return `${intBelowThousandToWords(hi)} oh ${ONES[lo]}`
    }
    return `${intBelowThousandToWords(hi)} ${intBelowThousandToWords(lo)}`
  }
  return numberToWords(val)
}

export function normalizeText (text) {
  assertValidText(text, 'normalizeText')

  let s = text
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/«/g, '\u201C')
    .replace(/»/g, '\u201D')
    .replace(/[\u2013]|--+/g, '—')
    .replace(/\.\.\./g, '…')
    .replace(/\u00A0/g, ' ')

  for (let i = 0; i < ABBREVIATIONS.length; i++) {
    const [pattern, replacement] = ABBREVIATIONS[i]
    s = s.replace(pattern, replacement)
  }

  // Comma-grouped integers first so attached units & currency ($1,250, 24,000 Hz) parse cleanly
  s = s.replace(/\b\d{1,3}(?:,\d{3})+\b/g, m => m.replace(/,/g, ''))

  // Version tags & multi-dot semver: v0.4 -> v zero point four, v0.4.0 -> v zero point four point zero
  s = s.replace(/\b([vV])(\d+(?:\.\d+)+)\b/g, (_m, vPrefix, ver) =>
    `${vPrefix} ${ver.split('.').map(expandVersionSegment).join(' point ')}`
  )
  s = s.replace(/\b(\d+(?:\.\d+){2,})\b/g, (_m, ver) =>
    ver.split('.').map(expandVersionSegment).join(' point ')
  )

  // Frequency units (24kHz, 48 kHz, 2.4GHz, 24000 Hz) and standalone kHz/MHz/GHz/Hz
  s = s.replace(/\b(\d+(?:\.\d+)?)\s*(GHz|MHz|kHz|Hz)\b/gi, (_m, num, unit) =>
    `${num} ${FREQ_UNITS[unit.toLowerCase()]}`
  )
  s = s.replace(/\b(GHz|MHz|kHz|Hz)\b/g, (_m, unit) => FREQ_UNITS[unit.toLowerCase()])

  // Attached storage & latency units: 16GB, 512MB, 12ms, 50µs, 1ns
  s = s.replace(/\b(\d+(?:\.\d+)?)(TB|GB|MB|KB|ms|µs|ns)\b/g, (_m, num, unit) => {
    const [singular, plural] = ATTACHED_UNITS[unit]
    return `${num} ${Number(num) === 1 ? singular : plural}`
  })

  // Attached model-scale / count suffixes: 82M -> 82 million, 7B -> 7 billion
  s = s.replace(/\b(\d+(?:\.\d+)?)([MB])\b/g, (_m, num, scale) =>
    `${num} ${scale === 'M' ? 'million' : 'billion'}`
  )

  // Split mixed letter/digit boundaries (ES2026 -> ES 2026, M4A -> M 4 A, Float16Array -> Float 16 Array)
  // while preserving ordinal suffixes (1st, 2nd, 3rd, 21st, 100th)
  s = s.replace(/([A-Za-z])(\d)/g, '$1 $2')
  s = s.replace(/\b(\d+)([A-Za-z]+)\b/g, (full, digits, letters) =>
    /^(?:st|nd|rd|th)$/i.test(letters) ? full : `${digits} ${letters}`
  )

  // Currency: $12.50, $1, $42.05
  s = s.replace(/\$(\d{1,12})(?:\.(\d{1,2}))?\b/g, (_m, dollarsRaw, centsRaw) => {
    const d = Number(dollarsRaw)
    const dWords = `${numberToWords(d)} ${d === 1 ? 'dollar' : 'dollars'}`
    if (centsRaw === undefined) return dWords
    const padded = centsRaw.length === 1 ? `${centsRaw}0` : centsRaw
    const c = Number(padded)
    if (c === 0) return dWords
    return `${dWords} and ${numberToWords(c)} ${c === 1 ? 'cent' : 'cents'}`
  })

  // Percentages: 99.5% or 100%
  s = s.replace(/\b(\d{1,9})(?:\.(\d+))?%/g, (_m, intPart, fracPart) => {
    const base = numberToWords(Number(intPart))
    return fracPart !== undefined
      ? `${base} point ${digitsToSpoken(fracPart)} percent`
      : `${base} percent`
  })

  // Ordinals: 1st, 2nd, 3rd, 21st, 100th
  s = s.replace(/\b(\d{1,9})(st|nd|rd|th)\b/gi, (_m, digits) => ordinalToWords(Number(digits)))

  // Decimals: -3.14, 3.14
  s = s.replace(/(^|\s)-(\d+)\.(\d+)\b/g, (_m, lead, intPart, fracPart) =>
    `${lead}minus ${numberToWords(Number(intPart))} point ${digitsToSpoken(fracPart)}`
  )
  s = s.replace(/\b(\d+)\.(\d+)\b/g, (_m, intPart, fracPart) =>
    `${numberToWords(Number(intPart))} point ${digitsToSpoken(fracPart)}`
  )

  // Negative integers: -42 -> minus forty two
  s = s.replace(/(^|\s)-(\d{1,12})\b/g, (_m, lead, digits) => `${lead}minus ${expandNumericToken(digits)}`)

  // Plain integers / 4-digit years
  s = s.replace(/\b(\d+)\b/g, (_m, digits) => expandNumericToken(digits))

  return s.replace(/[ \t]+/g, ' ').trim()
}

const VOICELESS_PLURAL_ENDINGS = new Set(['p', 't', 'k', 'f', 'θ'])
const VOICELESS_PAST_ENDINGS = new Set(['p', 'k', 'f', 'θ', 's', 'ʃ', 'ʧ'])
const SIBILANT_ENDINGS = new Set(['s', 'z', 'ʃ', 'ʒ', 'ʧ', 'ʤ'])
const US_TAUS = new Set(['A', 'I', 'O', 'W', 'Y', 'i', 'u', 'æ', 'ɑ', 'ə', 'ɛ', 'ɪ', 'ɹ', 'ʊ', 'ʌ'])
const IPA_VOWELS = new Set([
  'A', 'I', 'O', 'Q', 'W', 'Y',
  'ɑ', 'ɐ', 'ɒ', 'æ', 'ʌ', 'ɔ', 'ə', 'ɚ', 'ɛ', 'ɜ', 'ɪ', 'i', 'ʊ', 'u', 'e', 'a', 'o', 'ᵻ'
])
const IPA_CONSONANTS = new Set([
  'b', 'd', 'f', 'h', 'j', 'k', 'l', 'm', 'n', 'p', 's', 't', 'v', 'w', 'z',
  'ð', 'ŋ', 'ɡ', 'ɹ', 'ɾ', 'T', 'ʃ', 'ʒ', 'ʤ', 'ʧ', 'θ'
])

const DOUBLE_ING_RE = /(?:([bcdgklmnprstvxz])\1|ck)ing$/
const DOUBLE_ED_RE = /([bcdgklmnprstvxz])\1ed$/

function lastPhonemeIndex (ipa) {
  for (let i = ipa.length - 1; i >= 0; i--) {
    const ch = ipa[i]
    if (ch !== 'ˈ' && ch !== 'ˌ' && ch !== 'ː') return i
  }
  return -1
}

function appendPluralIpa (stemIpa) {
  const idx = lastPhonemeIndex(stemIpa)
  const last = idx >= 0 ? stemIpa[idx] : ''
  if (SIBILANT_ENDINGS.has(last)) return `${stemIpa}ᵻz`
  if (VOICELESS_PLURAL_ENDINGS.has(last)) return `${stemIpa}s`
  return `${stemIpa}z`
}

function appendPastIpa (stemIpa) {
  const idx = lastPhonemeIndex(stemIpa)
  const last = idx >= 0 ? stemIpa[idx] : ''
  if (VOICELESS_PAST_ENDINGS.has(last)) return `${stemIpa}t`
  if (last === 'd') return `${stemIpa}ᵻd`
  if (last !== 't') return `${stemIpa}d`
  if (idx >= 1 && US_TAUS.has(stemIpa[idx - 1])) {
    return `${stemIpa.slice(0, idx)}T${stemIpa.slice(idx + 1)}ᵻd`
  }
  return `${stemIpa}ᵻd`
}

function appendIngIpa (stemIpa) {
  const idx = lastPhonemeIndex(stemIpa)
  const last = idx >= 0 ? stemIpa[idx] : ''
  if (last === 't' && idx >= 1 && US_TAUS.has(stemIpa[idx - 1])) {
    return `${stemIpa.slice(0, idx)}T${stemIpa.slice(idx + 1)}ɪŋ`
  }
  return `${stemIpa}ɪŋ`
}

function spellInitialism (letters) {
  let joined = ''
  for (let i = 0; i < letters.length; i++) {
    joined += LETTER_PHONEMES[letters[i].toUpperCase()]
  }
  const demoted = joined.replaceAll('ˌ', '').replaceAll('ˈ', 'ˌ')
  const lastSec = demoted.lastIndexOf('ˌ')
  return `${demoted.slice(0, lastSec)}ˈ${demoted.slice(lastSec + 1)}`
}

function isVowelLetter (ch) {
  return ch === 'a' || ch === 'e' || ch === 'i' || ch === 'o' || ch === 'u' || ch === 'y'
}

const LONG_VOWEL_MAP = Object.freeze({
  a: 'A',
  e: 'i',
  i: 'I',
  o: 'O',
  u: 'ju',
  y: 'I'
})

const SHORT_VOWEL_MAP = Object.freeze({
  a: 'æ',
  e: 'ɛ',
  i: 'ɪ',
  o: 'ɑ',
  u: 'ʌ',
  y: 'ɪ'
})

const COMPOUND_SUFFIXES = Object.freeze([
  'holder',
  'maker',
  'stream',
  'cycle',
  'style',
  'space',
  'frame',
  'guard',
  'plate',
  'line',
  'base',
  'time',
  'name',
  'port',
  'ware',
  'work',
  'book'
])

function hasSilentFinalEPattern (w) {
  return (
    w.length >= 4 &&
    w.endsWith('e') &&
    !w.endsWith('ee') &&
    !w.endsWith('le') &&
    !isVowelLetter(w[w.length - 2]) &&
    isVowelLetter(w[w.length - 3])
  )
}

function applyStressMark (ipa, mark) {
  for (let i = 0; i < ipa.length; i++) {
    if (IPA_VOWELS.has(ipa[i])) {
      return `${ipa.slice(0, i)}${mark}${ipa.slice(i)}`
    }
  }
  return ipa
}

function ensurePrimaryStress (ipa) {
  if (ipa.includes('ˈ')) return ipa
  if (ipa.includes('ˌ')) return ipa.replace('ˌ', 'ˈ')
  return applyStressMark(ipa, 'ˈ')
}

function toSecondaryStress (ipa) {
  if (ipa.includes('ˈ')) return ipa.replaceAll('ˈ', 'ˌ')
  if (ipa.includes('ˌ')) return ipa
  return applyStressMark(ipa, 'ˌ')
}

function phonemizeBareRootByRules (w) {
  const hasSilentFinalE = (
    w.length >= 4 &&
    w.endsWith('e') &&
    !w.endsWith('ee') &&
    !w.endsWith('le') &&
    !w.endsWith('dge') &&
    !w.endsWith('ture') &&
    !(w.endsWith('se') && isVowelLetter(w[w.length - 3]))
  )
  const isMagicVCe = hasSilentFinalEPattern(w)
  const limit = hasSilentFinalE ? w.length - 1 : w.length

  const tokens = []
  let firstVowelIdx = -1
  let i = 0

  if (w.startsWith('kn') || w.startsWith('gn') || w.startsWith('wr') || w.startsWith('ps')) {
    i = 1
  } else if (w.startsWith('wh')) {
    tokens.push('w')
    i = 2
  }

  const pushVowel = ipa => {
    if (firstVowelIdx === -1) firstVowelIdx = tokens.length
    tokens.push(ipa)
  }

  while (i < limit) {
    const rem4 = w.slice(i, i + 4)
    if (rem4 === 'tion') {
      pushVowel('ʃən')
      i += 4
      continue
    }
    if (rem4 === 'sion') {
      pushVowel(i > 0 && isVowelLetter(w[i - 1]) ? 'ʒən' : 'ʃən')
      i += 4
      continue
    }
    if (rem4 === 'ture') {
      pushVowel('ʧɚ')
      i += 4
      continue
    }
    if (rem4 === 'augh') {
      pushVowel('ɔ')
      i += 4
      continue
    }
    if (rem4 === 'ough') {
      pushVowel('O')
      i += 4
      continue
    }

    const rem3 = w.slice(i, i + 3)
    if (rem3 === 'igh') {
      pushVowel('I')
      i += 3
      continue
    }
    if (rem3 === 'tch') {
      tokens.push('ʧ')
      i += 3
      continue
    }
    if (rem3 === 'dge') {
      tokens.push('ʤ')
      i += 3
      continue
    }
    if (rem3 === 'ous' && i + 3 === w.length) {
      pushVowel('əs')
      i += 3
      continue
    }
    if (rem3 === 'ing' && i + 3 === w.length) {
      pushVowel('ɪŋ')
      i += 3
      continue
    }

    // Post-vowel final -se (-ause, -oise, -ose, -ise, -use, -ase) -> voiced 'z'
    const rem2 = w.slice(i, i + 2)
    if (rem2 === 'se' && i + 2 === w.length && i > 0 && isVowelLetter(w[i - 1])) {
      tokens.push('z')
      i += 2
      continue
    }

    if (rem2 === 'qu') { tokens.push('kw'); i += 2; continue }
    if (rem2 === 'ph') { tokens.push('f'); i += 2; continue }
    if (rem2 === 'sh') { tokens.push('ʃ'); i += 2; continue }
    if (rem2 === 'ch') { tokens.push('ʧ'); i += 2; continue }
    if (rem2 === 'th') { tokens.push('θ'); i += 2; continue }
    if (rem2 === 'ng') { tokens.push('ŋ'); i += 2; continue }
    if (rem2 === 'ck') { tokens.push('k'); i += 2; continue }

    if (rem2 === 'ee' || rem2 === 'ea') { pushVowel('i'); i += 2; continue }
    if (rem2 === 'oo') { pushVowel('u'); i += 2; continue }
    if (rem2 === 'ou' || rem2 === 'ow') { pushVowel('W'); i += 2; continue }
    if (rem2 === 'oi' || rem2 === 'oy') { pushVowel('Y'); i += 2; continue }
    if (rem2 === 'ai' || rem2 === 'ay') { pushVowel('A'); i += 2; continue }
    if (rem2 === 'oa') { pushVowel('O'); i += 2; continue }
    if (rem2 === 'au' || rem2 === 'aw') { pushVowel('ɔ'); i += 2; continue }
    if (rem2 === 'er' || rem2 === 'ir' || rem2 === 'ur') {
      pushVowel(i + 2 === w.length ? 'ɚ' : 'ɜɹ')
      i += 2
      continue
    }
    if (rem2 === 'ar') { pushVowel('ɑɹ'); i += 2; continue }
    if (rem2 === 'or') { pushVowel('ɔɹ'); i += 2; continue }
    if (rem2 === 'le' && i + 2 === w.length && i > 0 && !isVowelLetter(w[i - 1])) {
      pushVowel('ᵊl')
      i += 2
      continue
    }

    const ch = w[i]
    const next = i + 1 < w.length ? w[i + 1] : ''
    if (!isVowelLetter(ch) && ch === next) {
      i++
      continue
    }

    if (isVowelLetter(ch)) {
      if (ch === 'y' && i === 0) {
        tokens.push('j')
      } else if (ch === 'y' && i === limit - 1) {
        pushVowel(limit <= 3 ? 'I' : 'i')
      } else if (isMagicVCe && i === limit - 2) {
        pushVowel(LONG_VOWEL_MAP[ch])
      } else {
        pushVowel(SHORT_VOWEL_MAP[ch])
      }
      i++
      continue
    }

    switch (ch) {
      case 'c':
        tokens.push(next === 'e' || next === 'i' || next === 'y' ? 's' : 'k')
        break
      case 'g':
        tokens.push(next === 'e' || next === 'i' || next === 'y' ? 'ʤ' : 'ɡ')
        break
      case 'j':
        tokens.push('ʤ')
        break
      case 'q':
        tokens.push('k')
        break
      case 'r':
        tokens.push('ɹ')
        break
      case 'x':
        tokens.push('ks')
        break
      default:
        if (Object.hasOwn(KOKORO_DEFAULT_VOCAB, ch)) {
          tokens.push(ch)
        }
        break
    }
    i++
  }

  if (firstVowelIdx !== -1) {
    const v = tokens[firstVowelIdx]
    if (IPA_VOWELS.has(v[0])) {
      tokens[firstVowelIdx] = `ˈ${v}`
    }
  }
  return tokens.join('')
}

export function phonemizeWordByRules (rawWord) {
  const w = rawWord.toLowerCase()
  if (w.length === 0) return ''

  for (let s = 0; s < COMPOUND_SUFFIXES.length; s++) {
    const suffix = COMPOUND_SUFFIXES[s]
    if (w.length > suffix.length + 2 && w.endsWith(suffix)) {
      const prefix = w.slice(0, w.length - suffix.length)
      if (hasSilentFinalEPattern(prefix)) {
        return `${ensurePrimaryStress(phonemizeWordByRules(prefix))}${toSecondaryStress(phonemizeWord(suffix, null))}`
      }
    }
  }

  // Apply past-tense / plural assimilation on true OOV inflected neologisms (e.g. "blatched", "fludged", "snauses")
  if (w.length >= 5 && w.endsWith('ed') && !w.endsWith('eed')) {
    const stem = DOUBLE_ED_RE.test(w)
      ? w.slice(0, -3)
      : (w.endsWith('dged') || w.endsWith('sed') ? w.slice(0, -1) : w.slice(0, -2))
    return appendPastIpa(phonemizeBareRootByRules(stem))
  }
  if (w.length >= 5 && (w.endsWith('tches') || w.endsWith('dges') || w.endsWith('uses') || w.endsWith('ases'))) {
    const stem = w.endsWith('tches') ? w.slice(0, -2) : w.slice(0, -1)
    return appendPluralIpa(phonemizeBareRootByRules(stem))
  }

  return phonemizeBareRootByRules(w)
}

function lookupDirectLexicon (lower, customLex) {
  if (customLex !== null && Object.hasOwn(customLex, lower)) {
    return customLex[lower]
  }
  if (Object.hasOwn(CONTRACTIONS, lower)) {
    return CONTRACTIONS[lower]
  }
  if (Object.hasOwn(ENGLISH_LEXICON, lower)) {
    return ENGLISH_LEXICON[lower]
  }
  return lookupBinaryLexicon(lower)
}

function splitCompoundWord (lower, customLex) {
  // 1. Known productive compound suffixes (supports VCe OOV left roots like "tapeline", "tubework")
  for (let i = 0; i < COMPOUND_SUFFIXES.length; i++) {
    const suffix = COMPOUND_SUFFIXES[i]
    if (lower.length <= suffix.length + 2 || !lower.endsWith(suffix)) {
      continue
    }
    const prefix = lower.slice(0, lower.length - suffix.length)
    const isVceStem = hasSilentFinalEPattern(prefix)
    const lexPrefix = lookupDirectLexicon(prefix, customLex)
    if (!isVceStem && lexPrefix === null) {
      continue
    }
    const useVceLive = prefix === 'live' && (customLex === null || !Object.hasOwn(customLex, 'live'))
    const prefixIpa = useVceLive ? 'lˈIv' : (lexPrefix ?? phonemizeWordByRules(prefix))
    const suffixIpa = lookupDirectLexicon(suffix, customLex)
    return `${ensurePrimaryStress(prefixIpa)}${toSecondaryStress(suffixIpa)}`
  }

  // 2. General two-word dictionary compound splitting when both halves (>= 3 chars) exist in lexicon
  if (lower.length >= 6 && /^[a-z]+$/.test(lower)) {
    for (let splitAt = lower.length - 3; splitAt >= 3; splitAt--) {
      const left = lower.slice(0, splitAt)
      const right = lower.slice(splitAt)
      const leftIpa = lookupDirectLexicon(left, customLex)
      if (leftIpa === null || !/[AIOQWYɑɐɒæʌɔəɚɛɜɪiuᵻ]/.test(leftIpa)) continue
      const rightIpa = lookupDirectLexicon(right, customLex) ?? inflectDirectStem(right, customLex)
      if (rightIpa !== null && /[AIOQWYɑɐɒæʌɔəɚɛɜɪiuᵻ]/.test(rightIpa)) {
        return `${ensurePrimaryStress(leftIpa)}${toSecondaryStress(rightIpa)}`
      }
    }
  }

  return null
}

function splitProductivePrefix (lower, customLex) {
  for (let i = 0; i < PRODUCTIVE_PREFIXES.length; i++) {
    const [prefix, prefixIpa] = PRODUCTIVE_PREFIXES[i]
    if (lower.length >= prefix.length + 3 && lower.startsWith(prefix)) {
      const rest = lower.slice(prefix.length)
      const restIpa =
        lookupDirectLexicon(rest, customLex) ??
        inflectDirectStem(rest, customLex) ??
        splitCompoundWord(rest, customLex)
      if (restIpa !== null) {
        return `${prefixIpa}${ensurePrimaryStress(restIpa)}`
      }
    }
  }
  return null
}

function lookupDirectVerbStem (stem, customLex) {
  if (customLex !== null && Object.hasOwn(customLex, stem)) {
    return customLex[stem]
  }
  return lookupBinaryLexicon(`${stem}~`) ?? lookupDirectLexicon(stem, customLex)
}

function resolveCompoundOrPrefixedStem (stem, customLex) {
  return splitProductivePrefix(stem, customLex) ?? splitCompoundWord(stem, customLex)
}

function firstResolved (candidates, primaryFn, fallbackFn, customLex) {
  for (let i = 0; i < candidates.length; i++) {
    const hit = primaryFn(candidates[i], customLex)
    if (hit !== null) return hit
  }
  if (fallbackFn !== null) {
    for (let i = 0; i < candidates.length; i++) {
      const hit = fallbackFn(candidates[i], customLex)
      if (hit !== null) return hit
    }
  }
  return null
}

function inflectDirectStem (lower, customLex, allowCompoundStems = false) {
  const compoundFallback = allowCompoundStems ? resolveCompoundOrPrefixedStem : null

  // Misaki stem_s
  if (lower.length >= 3 && lower.endsWith('s')) {
    const cands = []
    if (!lower.endsWith('ss')) cands.push(lower.slice(0, -1))
    if (lower.length > 4 && lower.endsWith('es') && !lower.endsWith('ies')) cands.push(lower.slice(0, -2))
    if (lower.length > 4 && lower.endsWith('ies')) cands.push(`${lower.slice(0, -3)}y`)
    const hit = firstResolved(cands, lookupDirectLexicon, compoundFallback, customLex)
    if (hit !== null) return appendPluralIpa(hit)
  }

  // Misaki stem_ed (+ doubled consonant & ied -> y)
  if (lower.length >= 4 && lower.endsWith('d')) {
    const cands = []
    if (!lower.endsWith('dd')) cands.push(lower.slice(0, -1))
    if (lower.length > 4 && lower.endsWith('ed') && !lower.endsWith('eed')) {
      cands.push(lower.slice(0, -2))
      if (lower.endsWith('ied')) cands.push(`${lower.slice(0, -3)}y`)
      if (DOUBLE_ED_RE.test(lower)) cands.push(lower.slice(0, -3))
    }
    const hit = firstResolved(cands, lookupDirectVerbStem, compoundFallback, customLex)
    if (hit !== null) return appendPastIpa(hit)
  }

  // Misaki stem_ing (+ restored silent -e & doubled consonant)
  if (lower.length >= 5 && lower.endsWith('ing')) {
    const cands = []
    if (lower.length > 5) cands.push(lower.slice(0, -3))
    cands.push(`${lower.slice(0, -3)}e`)
    if (lower.length > 5 && DOUBLE_ING_RE.test(lower)) cands.push(lower.slice(0, -4))
    const hit = firstResolved(cands, lookupDirectVerbStem, compoundFallback, customLex)
    if (hit !== null) return appendIngIpa(ensurePrimaryStress(hit))
  }

  // -ly adverbs (cleanly -> clean + li, locally -> local + i, happily -> happy + li)
  if (lower.length >= 5 && lower.endsWith('ly')) {
    const stem = lower.slice(0, -2)
    const direct = firstResolved([stem], lookupDirectLexicon, compoundFallback, customLex)
    if (direct !== null) {
      return (stem.endsWith('l') && direct.endsWith('l')) ? `${direct}i` : `${direct}li`
    }
    if (lower.endsWith('ily') && lower.length > 5) {
      const yHit = firstResolved([`${lower.slice(0, -3)}y`], lookupDirectLexicon, compoundFallback, customLex)
      if (yHit !== null) return `${yHit}li`
    }
  }

  return null
}

function phonemizeWord (word, customLex) {
  const lower = word.toLowerCase()
  const direct = lookupDirectLexicon(lower, customLex)
  if (direct !== null) return direct

  if (lower.endsWith("'s") && lower.length > 2) {
    const stem = phonemizeWord(lower.slice(0, -2), customLex)
    return appendPluralIpa(stem)
  }
  if (lower.endsWith("s'") && lower.length > 2) {
    return phonemizeWord(lower.slice(0, -1), customLex)
  }

  const inflected = inflectDirectStem(lower, customLex, true)
  if (inflected !== null) return inflected

  const prefixed = splitProductivePrefix(lower, customLex)
  if (prefixed !== null) return prefixed

  const compound = splitCompoundWord(lower, customLex)
  if (compound !== null) return compound

  return phonemizeWordByRules(lower)
}

const OVERRIDE_SPAN_RE = /\[([^\]]+)\]\(\/([^/\n)]*)\/\)|\/([^\s/][^/\n]*|[^\s/])\/|\/(\s+)\//g
const TOKEN_RE = /\uE000([a-z]+)\uE001|[A-Za-z]+(?:'[A-Za-z]+)*'?|[&+]|(?<!@)@(?!@)|[;:,.!?¡¿—…"()\u201C\u201D]/g
const PLAIN_ALPHA_KEY_RE = /^[a-z]+(?:'[a-z]+)*$/
const CAMEL_SPLIT_RE = /([a-z])(?=[A-Z])|([A-Z]+)(?=[A-Z][a-z])/g
const CLAUSE_BREAK_PUNCT = new Set([';', ':', ',', '.', '!', '?', '—', '…'])
const ATTACH_LEFT_PUNCT = new Set([';', ':', ',', '.', '!', '?', '…', ')', '\u201D'])
const ATTACH_RIGHT_PUNCT = new Set(['¡', '¿', '(', '\u201C'])
const SYMBOL_WORDS = Object.freeze({ '&': 'and', '+': 'plus', '@': 'at' })

function applySpecialLexiconEntries (text, customLex) {
  if (customLex === null) {
    return text
  }
  const specialKeys = Object.keys(customLex)
    .filter(k => k.length > 0 && !PLAIN_ALPHA_KEY_RE.test(k))
    .sort((a, b) => b.length - a.length)
  if (specialKeys.length === 0) {
    return text
  }
  const escaped = specialKeys.map(k => RegExp.escape(k)).join('|')
  const re = new RegExp(`(?<![A-Za-z0-9])(?:${escaped})(?![A-Za-z0-9])`, 'gi')
  return text.replace(re, match => `/${customLex[match.toLowerCase()]}/`)
}

function encodeOverrideIndex (index) {
  let n = index
  let s = ''
  do {
    s = String.fromCharCode(97 + (n % 26)) + s
    n = Math.floor(n / 26) - 1
  } while (n >= 0)
  return s
}

function decodeOverrideIndex (code) {
  let n = 0
  for (let i = 0; i < code.length; i++) {
    n = n * 26 + (code.charCodeAt(i) - 96)
  }
  return n - 1
}

function extractInlineIpaOverrides (text) {
  const overrides = []
  const replaced = text.replace(OVERRIDE_SPAN_RE, (_m, _mdLabel, mdIpa, slashIpa) => {
    const raw = mdIpa !== undefined ? mdIpa : (slashIpa ?? '')
    const clean = raw.trim()
    if (clean.length === 0) return ' '
    const code = encodeOverrideIndex(overrides.length)
    overrides.push(clean)
    return `\uE000${code}\uE001`
  })
  return { replaced, overrides }
}

function isDirectlyKnownWholeWord (word, customLex) {
  const lower = word.toLowerCase()
  if (lookupDirectLexicon(lower, customLex) !== null) return true
  if (lower.endsWith("'s") && lower.length > 2 && lookupDirectLexicon(lower.slice(0, -2), customLex) !== null) {
    return true
  }
  return false
}

function firstSegmentVowelState (ipa, fallback) {
  for (let i = 0; i < ipa.length; i++) {
    const ch = ipa[i]
    if (IPA_VOWELS.has(ch)) return true
    if (IPA_CONSONANTS.has(ch)) return false
  }
  return fallback
}

function resolveContextualWord (item, customLex, futureVowel, isAllCapsText) {
  const { text: word, atClauseStart, hasPrevWord, hasNextWord, nextWordLower } = item
  const lower = word.toLowerCase()

  if (customLex !== null && Object.hasOwn(customLex, lower)) {
    return customLex[lower]
  }

  // 1. Single-letter tokens ('a', 'A', 'I', 'v', 'M', ...)
  if (word.length === 1) {
    if (word === 'a') return 'ɐ'
    if (word === 'A') {
      const isArticle =
        (isAllCapsText || atClauseStart) &&
        hasNextWord &&
        !NON_ARTICLE_FOLLOWERS.has(nextWordLower)
      return isArticle ? 'ɐ' : 'ˈA'
    }
    if (word === 'I') {
      return (hasPrevWord || hasNextWord) ? 'ˌI' : 'ˈI'
    }
    return LETTER_PHONEMES[word.toUpperCase()]
  }

  // 2. Pluralized or possessive uppercase initialisms (APIs, GPUs, LLMs, CPU's)
  if (/^[A-Z]{2,}'?s$/.test(word)) {
    const base = word.endsWith("'s") ? word.slice(0, -2) : word.slice(0, -1)
    if (SPELLED_INITIALISMS.has(base) || lookupDirectLexicon(base.toLowerCase(), null) === null) {
      return appendPluralIpa(spellInitialism(base))
    }
  }

  // 3. All-uppercase initialisms & acronyms (ES, API, CLI, CPU, GPU, STT, TTS, VAD, DTW, LLM, URL, JSON, SQL, ...)
  if (/^[A-Z]{2,}$/.test(word)) {
    if (SPELLED_INITIALISMS.has(word)) {
      return spellInitialism(word)
    }
    if (!isAllCapsText && word === 'ID') {
      return spellInitialism(word)
    }
    const knownWord = lookupDirectLexicon(lower, null)
    if (knownWord === null && (word.length <= 5 || !/[AEIOUY]/.test(word))) {
      return spellInitialism(word)
    }
  }

  // 4. Context-sensitive unstressed English function words matching Misaki prosody
  if (lower === 'the') {
    return futureVowel === true ? 'ði' : 'ðə'
  }
  if (lower === 'to') {
    if (futureVowel === null) return 'tu'
    return futureVowel ? 'tʊ' : 'tə'
  }
  if (lower === 'an') return 'ɐn'
  if (lower === 'of') return 'ʌv'
  if (lower === 'in') return futureVowel === null ? 'ˈɪn' : 'ɪn'

  // 5. Lowercase vowelless consonant abbreviations (e.g. "bf" from bf16, "fp" from fp16, "mp" from mp3)
  if (
    /^[a-z]{2,4}$/.test(lower) &&
    !/[aeiouy]/.test(lower) &&
    lookupDirectLexicon(lower, null) === null
  ) {
    return spellInitialism(lower)
  }

  return phonemizeWord(word, customLex)
}

export function phonemize (text, options = {}) {
  assertValidText(text, 'phonemize')
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'phonemize() options must be a plain object')
  }

  if (options.phonemes === true) {
    return text.trim()
  }

  const customLex = validateCustomLexicon(options.lexicon, 'phonemize')
  const preLexed = applySpecialLexiconEntries(text, customLex)
  const { replaced, overrides } = extractInlineIpaOverrides(preLexed)
  const shouldNormalize = options.normalize === undefined ? true : Boolean(options.normalize)
  const normalized = shouldNormalize ? normalizeText(replaced) : replaced.trim()
  if (normalized.length === 0) {
    return ''
  }

  // 1. Tokenize & split unknown camelCase identifiers (evalAsync -> eval + Async, Float16Array -> Float + 16 + Array)
  const items = []
  let atClauseStart = true
  let multiLetterWords = 0
  let hasLowerAlpha = false
  let match
  TOKEN_RE.lastIndex = 0

  while ((match = TOKEN_RE.exec(normalized)) !== null) {
    const [fullToken, overrideCode] = match
    if (overrideCode !== undefined) {
      items.push({ kind: 'ipa', ipa: overrides[decodeOverrideIndex(overrideCode)] })
      atClauseStart = false
      continue
    }

    if (Object.hasOwn(SYMBOL_WORDS, fullToken)) {
      items.push({ kind: 'word', text: SYMBOL_WORDS[fullToken], atClauseStart })
      atClauseStart = false
      continue
    }

    if (fullToken.length === 1 && !/[A-Za-z]/.test(fullToken)) {
      items.push({ kind: 'punct', text: fullToken })
      if (CLAUSE_BREAK_PUNCT.has(fullToken)) {
        atClauseStart = true
      }
      continue
    }

    const hasCamelBoundary =
      !/^[A-Z]{2,}'?s$/.test(fullToken) &&
      /[a-z][A-Z]|[A-Z]{2,}[a-z]/.test(fullToken) &&
      !isDirectlyKnownWholeWord(fullToken, customLex)
    const subWords = hasCamelBoundary
      ? fullToken.replace(CAMEL_SPLIT_RE, '$1$2 ').split(' ')
      : [fullToken]

    for (let s = 0; s < subWords.length; s++) {
      const w = subWords[s]
      if (w.length > 1) multiLetterWords++
      if (/[a-z]/.test(w)) hasLowerAlpha = true
      items.push({ kind: 'word', text: w, atClauseStart })
      atClauseStart = false
    }
  }

  const isAllCapsText = multiLetterWords >= 2 && !hasLowerAlpha

  // Annotate word adjacency for 'A' vs article 'a' and 'I' prosody
  let seenPrevWord = false
  for (let i = 0; i < items.length; i++) {
    const it = items[i]
    if (it.kind === 'word') {
      it.hasPrevWord = seenPrevWord
      seenPrevWord = true
    } else if (it.kind === 'ipa') {
      seenPrevWord = true
    } else if (CLAUSE_BREAK_PUNCT.has(it.text)) {
      seenPrevWord = false
    }
  }
  let nextWordLower = ''
  let hasNextWord = false
  for (let i = items.length - 1; i >= 0; i--) {
    const it = items[i]
    if (it.kind === 'word') {
      it.hasNextWord = hasNextWord
      it.nextWordLower = nextWordLower
      hasNextWord = true
      nextWordLower = it.text.toLowerCase()
    } else if (it.kind === 'punct' && CLAUSE_BREAK_PUNCT.has(it.text)) {
      hasNextWord = false
      nextWordLower = ''
    }
  }

  // 2. Right-to-left phonological resolution with Misaki futureVowel liaison
  let futureVowel = null
  for (let i = items.length - 1; i >= 0; i--) {
    const it = items[i]
    if (it.kind === 'punct') {
      if (CLAUSE_BREAK_PUNCT.has(it.text)) {
        futureVowel = null
      }
    } else if (it.kind === 'ipa') {
      futureVowel = firstSegmentVowelState(it.ipa, futureVowel)
    } else {
      it.ipa = resolveContextualWord(it, customLex, futureVowel, isAllCapsText)
      futureVowel = firstSegmentVowelState(it.ipa, futureVowel)
    }
  }

  // 3. Reassemble words and attached punctuation
  const pieces = []
  let attachNext = false

  for (let i = 0; i < items.length; i++) {
    const it = items[i]
    if (it.kind === 'punct') {
      const p = it.text
      if (ATTACH_LEFT_PUNCT.has(p) && pieces.length > 0) {
        pieces[pieces.length - 1] += p
      } else if (ATTACH_RIGHT_PUNCT.has(p)) {
        pieces.push(p)
        attachNext = true
      } else if (p === '—') {
        pieces.push('—')
      } else if (pieces.length > 0) {
        pieces[pieces.length - 1] += p
      } else {
        pieces.push(p)
      }
      continue
    }

    const ipa = it.ipa
    if (ipa.length > 0) {
      if (attachNext && pieces.length > 0) {
        pieces[pieces.length - 1] += ipa
        attachNext = false
      } else {
        pieces.push(ipa)
      }
    }
  }

  return pieces.join(' ')
}

function countKokoroSymbols (ipa) {
  let count = 0
  for (const ch of ipa) {
    if (Object.hasOwn(KOKORO_DEFAULT_VOCAB, ch) && KOKORO_DEFAULT_VOCAB[ch] !== 0) {
      count++
    }
  }
  return count
}

function splitUnitsByBoundary (text, regex) {
  const units = []
  let last = 0
  let m
  regex.lastIndex = 0
  while ((m = regex.exec(text)) !== null) {
    const end = m.index + m[0].length
    const piece = text.slice(last, end).trim()
    if (piece.length > 0) units.push(piece)
    last = end
  }
  const tail = text.slice(last).trim()
  if (tail.length > 0) units.push(tail)
  return units
}

function sliceRawPhonemeChunk (rawIpa, maxPhonemes) {
  const chunks = []
  const chars = Array.from(rawIpa.trim())
  let cur = ''
  let curCount = 0
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i]
    const valid = Object.hasOwn(KOKORO_DEFAULT_VOCAB, ch) && KOKORO_DEFAULT_VOCAB[ch] !== 0
    if (valid && curCount + 1 > maxPhonemes) {
      const trimmed = cur.trim()
      if (trimmed.length > 0) {
        chunks.push({ text: trimmed, phonemes: trimmed })
      }
      cur = ch
      curCount = 1
    } else {
      cur += ch
      if (valid) curCount++
    }
  }
  const tail = cur.trim()
  if (tail.length > 0 && countKokoroSymbols(tail) > 0) {
    chunks.push({ text: tail, phonemes: tail })
  }
  return chunks
}

export function splitTextIntoChunks (text, options = {}) {
  assertValidText(text, 'splitTextIntoChunks')
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'splitTextIntoChunks() options must be a plain object')
  }

  const maxPhonemes = options.maxPhonemes === undefined ? 450 : options.maxPhonemes
  if (typeof maxPhonemes !== 'number' || !Number.isInteger(maxPhonemes) || maxPhonemes < 8 || maxPhonemes > 510) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `splitTextIntoChunks() maxPhonemes must be an integer in [8, 510], received ${String(maxPhonemes)}`
    )
  }

  const isRawPhonemes = options.phonemes === true
  const customLex = validateCustomLexicon(options.lexicon, 'splitTextIntoChunks')
  const trimmed = text.trim()
  if (trimmed.length === 0) {
    return []
  }

  if (isRawPhonemes) {
    return sliceRawPhonemeChunk(trimmed, maxPhonemes)
  }

  const toPhonemes = segment => phonemize(segment, { lexicon: customLex })

  // 1. Split into sentence units first, then split oversized sentences on clause/word boundaries
  const sentenceUnits = splitUnitsByBoundary(trimmed, /[.!?…]+(?:\s+|$)|\n+/g)
  const atomicPieces = []

  for (let i = 0; i < sentenceUnits.length; i++) {
    const sent = sentenceUnits[i]
    const sentIpa = toPhonemes(sent)
    const sentLen = countKokoroSymbols(sentIpa)
    if (sentLen === 0) continue
    if (sentLen <= maxPhonemes) {
      atomicPieces.push({ text: sent, phonemes: sentIpa, len: sentLen })
      continue
    }

    const clauses = splitUnitsByBoundary(sent, /[;:,—]+(?:\s+|$)/g)
    for (let c = 0; c < clauses.length; c++) {
      const clause = clauses[c]
      const clauseIpa = toPhonemes(clause)
      const clauseLen = countKokoroSymbols(clauseIpa)
      if (clauseLen === 0) continue
      if (clauseLen <= maxPhonemes) {
        atomicPieces.push({ text: clause, phonemes: clauseIpa, len: clauseLen })
        continue
      }

      const words = clause.split(/\s+/).filter(Boolean)
      for (let w = 0; w < words.length; w++) {
        const word = words[w]
        const wordIpa = toPhonemes(word)
        const wordLen = countKokoroSymbols(wordIpa)
        if (wordLen === 0) continue
        if (wordLen <= maxPhonemes) {
          atomicPieces.push({ text: word, phonemes: wordIpa, len: wordLen })
        } else {
          const sliced = sliceRawPhonemeChunk(wordIpa, maxPhonemes)
          for (let s = 0; s < sliced.length; s++) {
            atomicPieces.push({
              text: sliced[s].text,
              phonemes: sliced[s].phonemes,
              len: countKokoroSymbols(sliced[s].phonemes)
            })
          }
        }
      }
    }
  }

  // 2. Coalesce adjacent sentence/clause pieces up to maxPhonemes when streaming sentence-by-sentence isn't forced
  const coalesce = options.coalesce === undefined ? false : Boolean(options.coalesce)
  if (!coalesce) {
    return atomicPieces.map(({ text: t, phonemes: p }) => ({ text: t, phonemes: p }))
  }

  const merged = []
  let curText = ''
  let curIpa = ''
  let curLen = 0

  for (let i = 0; i < atomicPieces.length; i++) {
    const item = atomicPieces[i]
    const joinOverhead = curLen > 0 ? 1 : 0
    if (curLen > 0 && curLen + joinOverhead + item.len <= maxPhonemes) {
      curText = `${curText} ${item.text}`
      curIpa = `${curIpa} ${item.phonemes}`
      curLen += joinOverhead + item.len
    } else {
      if (curLen > 0) {
        merged.push({ text: curText, phonemes: curIpa })
      }
      curText = item.text
      curIpa = item.phonemes
      curLen = item.len
    }
  }
  if (curLen > 0) {
    merged.push({ text: curText, phonemes: curIpa })
  }
  return merged
}
