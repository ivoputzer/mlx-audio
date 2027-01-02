import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import zlib from 'node:zlib'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '..')
const DEFAULT_OUT_PATH = path.join(ROOT, 'packages/tts/assets/en_lexicon.bin.br')
const BLOCK_SIZE = 64

const US_TAUS = new Set(Array.from('AIOWYiuæɑəɛɪɹʊʌ'))
const DOUBLE_ING_RE = /(?:([bcdgklmnprstvxz])\1|ck)ing$/
const DOUBLE_ED_RE = /([bcdgklmnprstvxz])\1ed$/

// Extra technical base words pulled from us_silver.json when available
const EXTRA_SILVER_WORDS = [
  'argmax',
  'async',
  'bfloat',
  'boolean',
  'conv',
  'gelu',
  'groupnorm',
  'layernorm',
  'matmul',
  'ndarray',
  'silu',
  'softmax',
  'subtoken',
  'tensor',
  'tensors',
  'tokenize'
]

function locateMisakiDataDir (cliArg) {
  if (cliArg) {
    return path.resolve(cliArg)
  }
  if (process.env.MISAKI_DATA_DIR) {
    return path.resolve(process.env.MISAKI_DATA_DIR)
  }
  const pyCandidates = [
    process.env.MLX_PYTHON,
    '/opt/homebrew/Caskroom/miniconda/base/bin/python',
    'python3',
    'python'
  ].filter(Boolean)

  for (const bin of pyCandidates) {
    const probe = spawnSync(
      bin,
      ['-c', 'import misaki, os; print(os.path.join(os.path.dirname(misaki.__file__), "data"))'],
      { encoding: 'utf8' }
    )
    if (probe.status === 0 && probe.stdout.trim().length > 0) {
      return probe.stdout.trim()
    }
  }
  throw new Error('Could not locate Python `misaki` data directory (pass --misaki-data <dir> or set MISAKI_DATA_DIR)')
}

function resolveMisakiValue (entry) {
  const raw = (entry !== null && typeof entry === 'object') ? entry.DEFAULT : entry
  if (typeof raw !== 'string' || raw.length === 0) {
    return null
  }
  // Kokoro v1.0 / Misaki v1.0 American flap & glottal normalization
  return raw.replaceAll('ɾ', 'T').replaceAll('ʔ', 't')
}

export function applyMisakiPlural (stemIpa) {
  if (!stemIpa) return null
  const last = stemIpa[stemIpa.length - 1]
  if ('ptkfθ'.includes(last)) return `${stemIpa}s`
  if ('szʃʒʧʤ'.includes(last)) return `${stemIpa}ᵻz`
  return `${stemIpa}z`
}

export function applyMisakiPast (stemIpa) {
  if (!stemIpa) return null
  const last = stemIpa[stemIpa.length - 1]
  if ('pkfθʃsʧ'.includes(last)) return `${stemIpa}t`
  if (last === 'd') return `${stemIpa}ᵻd`
  if (last !== 't') return `${stemIpa}d`
  if (stemIpa.length < 2) return `${stemIpa}ɪd`
  if (US_TAUS.has(stemIpa[stemIpa.length - 2])) {
    return `${stemIpa.slice(0, -1)}Tᵻd`
  }
  return `${stemIpa}ᵻd`
}

export function applyMisakiIng (stemIpa) {
  if (!stemIpa) return null
  if (
    stemIpa.length > 1 &&
    stemIpa[stemIpa.length - 1] === 't' &&
    US_TAUS.has(stemIpa[stemIpa.length - 2])
  ) {
    return `${stemIpa.slice(0, -1)}Tɪŋ`
  }
  return `${stemIpa}ɪŋ`
}

function predictRegularInflection (word, hasFn, getFn) {
  if (word.length >= 3 && word.endsWith('s')) {
    let stem = null
    if (!word.endsWith('ss') && hasFn(word.slice(0, -1))) {
      stem = word.slice(0, -1)
    } else if (
      (word.endsWith("'s") || (word.length > 4 && word.endsWith('es') && !word.endsWith('ies'))) &&
      hasFn(word.slice(0, -2))
    ) {
      stem = word.slice(0, -2)
    } else if (word.length > 4 && word.endsWith('ies') && hasFn(`${word.slice(0, -3)}y`)) {
      stem = `${word.slice(0, -3)}y`
    }
    if (stem !== null) {
      return { stem, ipa: applyMisakiPlural(getFn(stem)) }
    }
  }

  if (word.length >= 4 && word.endsWith('d')) {
    let stem = null
    if (!word.endsWith('dd') && hasFn(word.slice(0, -1))) {
      stem = word.slice(0, -1)
    } else if (word.length > 4 && word.endsWith('ed') && !word.endsWith('eed')) {
      if (hasFn(word.slice(0, -2))) {
        stem = word.slice(0, -2)
      } else if (word.endsWith('ied') && hasFn(`${word.slice(0, -3)}y`)) {
        stem = `${word.slice(0, -3)}y`
      } else if (DOUBLE_ED_RE.test(word) && hasFn(word.slice(0, -3))) {
        stem = word.slice(0, -3)
      }
    }
    if (stem !== null) {
      return { stem, ipa: applyMisakiPast(getFn(stem)) }
    }
  }

  if (word.length >= 5 && word.endsWith('ing')) {
    let stem = null
    if (word.length > 5 && hasFn(word.slice(0, -3))) {
      stem = word.slice(0, -3)
    } else if (hasFn(`${word.slice(0, -3)}e`)) {
      stem = `${word.slice(0, -3)}e`
    } else if (word.length > 5 && DOUBLE_ING_RE.test(word) && hasFn(word.slice(0, -4))) {
      stem = word.slice(0, -4)
    }
    if (stem !== null) {
      return { stem, ipa: applyMisakiIng(getFn(stem)) }
    }
  }

  if (word.length >= 5 && word.endsWith('ly')) {
    let stem = null
    if (hasFn(word.slice(0, -2))) {
      stem = word.slice(0, -2)
    } else if (word.endsWith('ily') && word.length > 5 && hasFn(`${word.slice(0, -3)}y`)) {
      stem = `${word.slice(0, -3)}y`
    }
    if (stem !== null) {
      const base = getFn(stem)
      const ipa = (stem.endsWith('l') && base.endsWith('l')) ? `${base}i` : `${base}li`
      return { stem, ipa }
    }
  }

  return null
}

export function buildLexiconBinary (goldObj, silverObj = {}) {
  const map = new Map()

  // 1. Seed short high-value base lemmas from us_silver.json (overridden by us_gold.json)
  for (const [k, v] of Object.entries(silverObj)) {
    const kl = k.toLowerCase()
    if (
      /^[a-z]{3,5}$/.test(kl) &&
      !kl.endsWith('s') &&
      !kl.endsWith('ed') &&
      !kl.endsWith('ing') &&
      !kl.endsWith('ly')
    ) {
      const ps = resolveMisakiValue(v)
      if (ps !== null) map.set(kl, ps)
    }
  }
  for (const extra of EXTRA_SILVER_WORDS) {
    if (Object.hasOwn(silverObj, extra)) {
      const ps = resolveMisakiValue(silverObj[extra])
      if (ps !== null) map.set(extra, ps)
    }
  }

  // 2. Fold capitalized entries from us_gold.json first (skipping ALL-UPPER NOUN:null initialism stubs)
  for (const [k, v] of Object.entries(goldObj)) {
    if (k.length >= 2 && k !== k.toLowerCase()) {
      if (k === k.toUpperCase() && v !== null && typeof v === 'object' && v.NOUN === null) {
        continue
      }
      const ps = resolveMisakiValue(v)
      if (ps !== null) map.set(k.toLowerCase(), ps)
    }
  }

  // 3. Explicit lowercase entries from us_gold.json take canonical precedence,
  // plus `<lemma>~` verb-stem entries whenever VERB pronunciation differs from DEFAULT
  for (const [k, v] of Object.entries(goldObj)) {
    if (k === k.toLowerCase()) {
      const ps = resolveMisakiValue(v)
      if (ps !== null) map.set(k, ps)
      if (
        v !== null &&
        typeof v === 'object' &&
        typeof v.VERB === 'string' &&
        v.VERB.length > 0 &&
        !k.endsWith('s')
      ) {
        const verbPs = v.VERB.replaceAll('ɾ', 'T').replaceAll('ʔ', 't')
        if (verbPs !== ps) {
          map.set(`${k}~`, verbPs)
        }
      }
    }
  }

  // Filter strictly to word shapes emitted by phonemize() tokenizer (^[a-z][a-z']*~?$)
  for (const k of Array.from(map.keys())) {
    if (!/^[a-z][a-z']*~?$/.test(k)) {
      map.delete(k)
    }
  }

  const fullSnapshot = new Map(map)

  // 4. Prune strictly redundant regular -s/-ed/-ing/-ly forms while pinning required base lemmas
  const pinned = new Set()
  for (const k of map.keys()) {
    if (k.endsWith('~')) pinned.add(k)
  }
  const byAscLen = Array.from(map.keys()).sort((a, b) => a.length - b.length || (a < b ? -1 : 1))
  for (const word of byAscLen) {
    if (pinned.has(word)) continue
    const target = map.get(word)
    map.delete(word)
    const hit = predictRegularInflection(word, w => map.has(w), w => map.get(w))
    if (hit !== null && hit.ipa === target) {
      pinned.add(hit.stem)
    } else {
      map.set(word, target)
    }
  }

  // Guarantee 100.00% lossless parity across every unpruned + pruned word in fullSnapshot
  for (const [word, expected] of fullSnapshot.entries()) {
    if (map.has(word)) continue
    const hit = predictRegularInflection(word, w => map.has(w), w => map.get(w))
    if (hit === null || hit.ipa !== expected) {
      map.set(word, expected)
    }
  }

  // 5. Sort keys in strict UTF-8 byte order and front-code in 64-entry blocks
  const keys = Array.from(map.keys()).sort((a, b) =>
    Buffer.compare(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8'))
  )
  const n = keys.length

  const symSet = new Set()
  for (const ps of map.values()) {
    for (const ch of ps) symSet.add(ch)
  }
  const syms = Array.from(symSet).sort()
  const symToId = new Map(syms.map((ch, idx) => [ch, idx]))

  const lcps = new Uint8Array(n)
  const sufLens = new Uint8Array(n)
  const psLens = new Uint8Array(n)
  const sufs = new Array(n)
  const psPayloads = new Array(n)
  let prevBytes = Buffer.alloc(0)

  for (let i = 0; i < n; i++) {
    const keyBytes = Buffer.from(keys[i], 'utf8')
    let lcp = 0
    if ((i & (BLOCK_SIZE - 1)) !== 0) {
      const lim = Math.min(prevBytes.length, keyBytes.length, 255)
      while (lcp < lim && prevBytes[lcp] === keyBytes[lcp]) {
        lcp++
      }
    }
    const suf = keyBytes.subarray(lcp)
    if (suf.length > 255) {
      throw new Error(`Lexicon key suffix exceeds 255 bytes: "${keys[i]}"`)
    }
    lcps[i] = lcp
    sufLens[i] = suf.length
    sufs[i] = suf

    const ipaChars = Array.from(map.get(keys[i]))
    if (ipaChars.length > 255) {
      throw new Error(`Lexicon IPA exceeds 255 symbols for "${keys[i]}"`)
    }
    const encodedIpa = new Uint8Array(ipaChars.length)
    for (let j = 0; j < ipaChars.length; j++) {
      encodedIpa[j] = symToId.get(ipaChars[j])
    }
    psLens[i] = encodedIpa.length
    psPayloads[i] = encodedIpa
    prevBytes = keyBytes
  }

  const header = Buffer.alloc(12 + syms.length * 2)
  header.write('MLXL', 0, 'ascii')
  header.writeUInt32LE(n, 4)
  header.writeUInt16LE(BLOCK_SIZE, 8)
  header.writeUInt16LE(syms.length, 10)
  for (let i = 0; i < syms.length; i++) {
    header.writeUInt16LE(syms[i].charCodeAt(0), 12 + i * 2)
  }

  const rawBuffer = Buffer.concat([
    header,
    lcps,
    sufLens,
    ...sufs,
    psLens,
    ...psPayloads
  ])

  const compressedBuffer = zlib.brotliCompressSync(rawBuffer, {
    params: {
      [zlib.constants.BROTLI_PARAM_QUALITY]: 11
    }
  })

  return {
    fullCount: fullSnapshot.size,
    storedCount: n,
    prunedCount: fullSnapshot.size - n,
    symbolCount: syms.length,
    rawBytes: rawBuffer.length,
    compressedBytes: compressedBuffer.length,
    compressedBuffer
  }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
if (isMain) {
  const args = process.argv.slice(2)
  const dataFlagIdx = args.indexOf('--misaki-data')
  const dataArg = dataFlagIdx !== -1 ? args[dataFlagIdx + 1] : null
  const outFlagIdx = args.indexOf('--out')
  const outPath = outFlagIdx !== -1 ? path.resolve(args[outFlagIdx + 1]) : DEFAULT_OUT_PATH

  const dataDir = locateMisakiDataDir(dataArg)
  const gold = JSON.parse(fs.readFileSync(path.join(dataDir, 'us_gold.json'), 'utf8'))
  const silverPath = path.join(dataDir, 'us_silver.json')
  const silver = fs.existsSync(silverPath)
    ? JSON.parse(fs.readFileSync(silverPath, 'utf8'))
    : {}

  const built = buildLexiconBinary(gold, silver)
  fs.mkdirSync(path.dirname(outPath), { recursive: true })
  fs.writeFileSync(outPath, built.compressedBuffer)

  process.stdout.write(
    `[build-en-lexicon] Wrote ${path.relative(ROOT, outPath)} | ` +
    `entries=${built.storedCount} (pruned ${built.prunedCount} from ${built.fullCount}) | ` +
    `symbols=${built.symbolCount} | raw=${(built.rawBytes / 1024).toFixed(1)} KB | ` +
    `brotli-11=${(built.compressedBytes / 1024).toFixed(1)} KB\n`
  )
}
