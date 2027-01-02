import assert from 'node:assert/strict'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { describe, it } from 'node:test'
import { MLXError } from 'mlx-core'
import {
  WHISPER_LANGUAGES,
  WhisperTokenizer,
  bytesToUnicode,
  clearWhisperTokenizerCache,
  resolveLanguageCode,
  version
} from 'mlx-stt'
import * as tokSubpath from 'mlx-stt/tokenizer'
import * as whisperFacade from 'mlx-whisper'

describe('mlx-stt Whisper byte-level BPE & timestamp tokenizer', () => {
  it('exposes matching barrel and subpath exports and 100 Whisper language codes', () => {
    const expectedVersion = createRequire(import.meta.url)('../../packages/stt/package.json').version
    assert.equal(version, expectedVersion)
    assert.equal(tokSubpath.WhisperTokenizer, WhisperTokenizer)
    assert.equal(tokSubpath.WHISPER_LANGUAGES, WHISPER_LANGUAGES)
    assert.equal(tokSubpath.resolveLanguageCode, resolveLanguageCode)
    assert.equal(tokSubpath.bytesToUnicode, bytesToUnicode)
    assert.equal(tokSubpath.clearWhisperTokenizerCache, clearWhisperTokenizerCache)
    assert.equal(whisperFacade.clearWhisperTokenizerCache, clearWhisperTokenizerCache)
    assert.equal(typeof whisperFacade.extractWhisperWordTimestamps, 'function')
    assert.equal(typeof whisperFacade.dtw, 'function')

    assert.equal(Object.keys(WHISPER_LANGUAGES).length, 100)
    assert.equal(resolveLanguageCode('en'), 'en')
    assert.equal(resolveLanguageCode('English'), 'en')
    assert.equal(resolveLanguageCode('<|yue|>'), 'yue')
    assert.equal(resolveLanguageCode('Cantonese'), 'yue')
    assert.throws(() => resolveLanguageCode(''), MLXError)
    assert.throws(() => resolveLanguageCode('klingon'), MLXError)

    const { byteToChar, charToByte } = bytesToUnicode()
    assert.equal(byteToChar.length, 256)
    assert.equal(charToByte.size, 256)
  })

  it('constructs exact Whisper special token layouts for .en (51864), v1/v2 (51865), v3/turbo (51866), and miniature models', () => {
    // 1. English-only (.en, n_vocab = 51864)
    const tokEn = WhisperTokenizer.fromPretrained(null, { n_vocab: 51864 })
    assert.equal(tokEn.isMultilingual, false)
    assert.equal(tokEn.eot, 50256)
    assert.equal(tokEn.sot, 50257)
    assert.equal(tokEn.noTimestamps, 50362)
    assert.equal(tokEn.timestampBegin, 50363)
    assert.equal(tokEn.timestampEnd, 51863)
    assert.deepEqual(tokEn.sotSequence({ timestamps: false }), [50257, 50362])
    assert.throws(() => tokEn.getLanguageToken('yue'), MLXError)

    // 2. Multilingual v1/v2 (n_vocab = 51865)
    const tokMulti = WhisperTokenizer.fromPretrained()
    assert.equal(tokMulti.isMultilingual, true)
    assert.equal(tokMulti.eot, 50257)
    assert.equal(tokMulti.sot, 50258)
    assert.equal(tokMulti.getLanguageToken('en'), 50259)
    assert.equal(tokMulti.translate, 50358)
    assert.equal(tokMulti.transcribe, 50359)
    assert.equal(tokMulti.noTimestamps, 50363)
    assert.equal(tokMulti.timestampBegin, 50364)
    assert.equal(tokMulti.timestampEnd, 51864)
    assert.deepEqual(tokMulti.sotSequence({ language: 'de', task: 'translate', timestamps: true }), [
      50258,
      tokMulti.getLanguageToken('de'),
      50358
    ])
    assert.deepEqual(tokMulti.sotSequence(), [50258, 50259, 50359])

    // 3. Multilingual large-v3 / turbo (n_vocab = 51866, 100 languages incl. yue) + built-in tiktoken BPE subword parity
    const tokV3 = new WhisperTokenizer({ config: { vocab_size: 51866 } })
    assert.equal(tokV3.getLanguageToken('yue'), 50358)
    assert.equal(tokV3.translate, 50359)
    assert.equal(tokV3.transcribe, 50360)
    assert.equal(tokV3.noTimestamps, 50364)
    assert.equal(tokV3.timestampBegin, 50365)
    assert.equal(tokV3.timestampEnd, 51865)

    const phrase = ' Testing our Apple Silicon runtime pipeline and codebase.'
    const v3Ids = tokV3.encode(phrase)
    assert.deepEqual(v3Ids, [45517, 527, 6373, 25351, 34474, 15517, 293, 3089, 17429, 13])
    assert.equal(tokV3.decode([...v3Ids, 50256]), phrase)

    const tokEnCached = WhisperTokenizer.fromPretrained(null, { n_vocab: 51864 })
    assert.equal(tokEnCached.decode(tokEnCached.encode(phrase)), phrase)
    clearWhisperTokenizerCache()
    const tokAfterClear = WhisperTokenizer.fromPretrained(null, { n_vocab: 51864 })
    assert.equal(tokAfterClear.decode(tokAfterClear.encode(phrase)), phrase)

    // 4. Miniature synthetic checkpoint (n_vocab = 512)
    const tokMini = new WhisperTokenizer({ config: { n_vocab: 512, isMultilingual: true } })
    assert.equal(tokMini.eot, 256)
    assert.equal(tokMini.sot, 257)
    assert.equal(tokMini.vocabSize, 512)
    const tokMiniEn = new WhisperTokenizer({ config: { n_vocab: 300, isMultilingual: false } })
    assert.equal(tokMiniEn.isMultilingual, false)

    // Validation errors
    assert.throws(() => new WhisperTokenizer({ config: 'bad' }), MLXError)
    assert.throws(() => new WhisperTokenizer({ config: null }), MLXError)
    assert.throws(() => new WhisperTokenizer({ config: [] }), MLXError)
    assert.throws(() => new WhisperTokenizer({ config: new Date() }), MLXError)
    assert.throws(() => new WhisperTokenizer({ vocab: 'bad' }), MLXError)
    assert.throws(() => new WhisperTokenizer({ config: { n_vocab: 100 } }), MLXError)
    assert.throws(() => WhisperTokenizer.fromPretrained(''), MLXError)
    assert.throws(() => WhisperTokenizer.fromPretrained('bad\0dir'), MLXError)
    assert.throws(() => tokV3.tokenToTimestamp(0), MLXError)
    assert.throws(() => tokV3.timestampToToken(-1), MLXError)
    assert.throws(() => tokV3.sotSequence('bad'), MLXError)
    assert.throws(() => tokV3.sotSequence({ task: 'summarize' }), MLXError)
  })

  it('roundtrips multi-byte UTF-8 across split byte-BPE tokens without U+FFFD corruption and decodes timestamp spans', () => {
    const { byteToChar } = bytesToUnicode()
    const baseVocab = Object.create(null)
    for (let b = 0; b < 256; b++) {
      baseVocab[byteToChar[b]] = b
    }
    // Add BPE merges for "Ġhello" and prototype-sensitive words "constructor" / "__proto__"
    const gSpace = byteToChar[0x20]
    baseVocab[`${gSpace}h`] = 256
    baseVocab.el = 257
    baseVocab.lo = 258
    baseVocab[`${gSpace}hel`] = 259
    baseVocab[`${gSpace}hello`] = 260
    // Omit one merged subword from vocab on purpose to exercise byte-level fallback when merge exists
    const merges = [
      `${gSpace} h`,
      'e l',
      'l o',
      [`${gSpace}h`, 'el'],
      [`${gSpace}hel`, 'lo'],
      ['a', 'b'] // merged 'ab' not in baseVocab -> exercises byte-level fallback!
    ]

    const tok = new WhisperTokenizer({
      vocab: baseVocab,
      merges,
      addedTokens: [
        { id: 300, content: '<|endoftext|>', special: true },
        { id: 301, content: '<|customliteral|>', special: false }
      ],
      config: { n_vocab: 600 }
    })

    // Multi-byte UTF-8 string (4-byte emoji + CJK + accented Latin + "ab" fallback + repeated word for BPE cache hit)
    const sample = ' hello hello 🎙️ 日本語 café ab constructor __proto__'
    const ids = tok.encode(sample)
    assert.ok(ids.includes(260)) // merged 'Ġhello'
    assert.equal(tok.encode('').length, 0)
    assert.equal(tok.decode(ids), sample)
    assert.equal(tok.decode(Int32Array.from(ids)), sample)
    assert.equal(tok.decode(Uint32Array.from(ids)), sample)

    // Special token encoding (allowSpecial: true vs false, plus unrecognized <|foo|> tag)
    const withSpec = '<|startoftranscript|><|en|> hello <|unknown|> world<|endoftext|>'
    const specIds = tok.encode(withSpec, { allowSpecial: true })
    assert.equal(specIds[0], tok.sot)
    assert.equal(specIds[1], tok.getLanguageToken('en'))
    assert.equal(specIds[specIds.length - 1], tok.eot)
    assert.equal(tok.isSpecialToken(tok.sot), true)

    const decodedKeepSpec = tok.decode(specIds, { skipSpecialTokens: false })
    assert.equal(decodedKeepSpec, withSpec)
    assert.equal(tok.decode(tok.encode('<|en|> trailing', { allowSpecial: true })), ' trailing')

    // Timestamp helpers & decodeWithTimestamps (paired + single-timestamp continuation + trailing open span)
    const t0 = tok.timestampToToken(0.0)
    const t1 = tok.timestampToToken(1.24)
    const t2 = tok.timestampToToken(2.5)
    assert.equal(tok.tokenToTimestamp(t1), 1.24)

    // Unknown token ID & non-byte custom token character + RegExp.escape custom addedTokens coverage
    baseVocab['Ω'] = 261
    const tokExtra = new WhisperTokenizer({
      vocab: baseVocab,
      config: { n_vocab: 600 },
      addedTokens: [
        { id: 610, content: '[NOISE]', special: true },
        { id: 611, content: '(C++)', special: true }
      ]
    })
    assert.equal(tokExtra.decode([999999, 261]), 'Ω')
    const customSpecIds = tokExtra.encode('hi [NOISE] (C++)!', { allowSpecial: true })
    assert.ok(customSpecIds.includes(610))
    assert.ok(customSpecIds.includes(611))
    assert.equal(tokExtra.decode(customSpecIds, { skipSpecialTokens: true }), 'hi  !')

    const tsSeq = [
      tok.sot,
      t0,
      ...tok.encode(' hello'),
      t1,
      ...tok.encode(' world'),
      t2,
      t2,
      ...tok.encode(' tail'),
      tok.eot
    ]
    const parsedTs = tok.decodeWithTimestamps(tsSeq, { timeOffset: 10.0, windowDuration: 5.0 })
    assert.equal(parsedTs.text, ' hello world tail')
    assert.equal(parsedTs.segments.length, 3)
    assert.deepEqual(
      parsedTs.segments.map(s => ({ start: s.start, end: s.end, text: s.text })),
      [
        { start: 10.0, end: 11.24, text: ' hello' },
        { start: 11.24, end: 12.5, text: ' world' },
        { start: 12.5, end: 15.0, text: ' tail' }
      ]
    )

    // decodeWithTimestamps with default options and without leading timestamp token
    assert.equal(tok.decodeWithTimestamps([t0, ...tok.encode('ok'), t1]).segments[0].end, 1.24)
    const noTsParsed = tok.decodeWithTimestamps(Uint32Array.from(tok.encode('plain')), {
      windowDuration: 3.5
    })
    assert.equal(noTsParsed.segments.length, 1)
    assert.equal(noTsParsed.segments[0].start, 0)
    assert.equal(noTsParsed.segments[0].end, 3.5)

    // Exercise BPE cache eviction (>= 4096 unique pieces)
    for (let i = 0; i < 4100; i++) {
      tok.encode(`w${i}`)
    }

    assert.throws(() => tok.encode(123), MLXError)
    assert.throws(() => tok.encode('hi', 'bad'), MLXError)
    assert.throws(() => tok.decode('bad'), MLXError)
    assert.throws(() => tok.decode([1], 'bad'), MLXError)
    assert.throws(() => tok.decodeWithTimestamps('bad'), MLXError)
    assert.throws(() => tok.decodeWithTimestamps([1], 'bad'), MLXError)
  })

  it('loads Hugging Face tokenizer.json, vocab.json + merges.txt + added_tokens.json, and config-only directories', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-stt-tok-'))
    try {
      const { byteToChar } = bytesToUnicode()
      const vocab = {}
      for (let b = 0; b < 256; b++) vocab[byteToChar[b]] = b
      vocab.badEntry = -1

      // 1. Directory with tokenizer.json + config.json
      const dir1 = path.join(tmpDir, 'hf-tok-json')
      fs.mkdirSync(dir1)
      fs.writeFileSync(path.join(dir1, 'config.json'), JSON.stringify({ n_vocab: 550 }))
      fs.writeFileSync(
        path.join(dir1, 'tokenizer.json'),
        JSON.stringify({
          model: { vocab, merges: ['a b', 'invalidline'] },
          added_tokens: [{ id: 256, content: '<|endoftext|>', special: true }, 'ignored']
        })
      )
      const t1 = WhisperTokenizer.fromPretrained(dir1)
      assert.equal(t1.eot, 256)
      assert.equal(t1.decode(t1.encode('hello 🎵')), 'hello 🎵')

      // Minimal tokenizer.json with empty model object + non-object config.json
      const dir1b = path.join(tmpDir, 'hf-tok-minimal')
      fs.mkdirSync(dir1b)
      fs.writeFileSync(path.join(dir1b, 'config.json'), JSON.stringify([1, 2, 3]))
      fs.writeFileSync(path.join(dir1b, 'tokenizer.json'), JSON.stringify({}))
      const t1b = WhisperTokenizer.fromPretrained(dir1b)
      assert.equal(t1b.vocabSize, 51865)

      // 2. Directory with vocab.json + merges.txt + added_tokens.json
      const dir2 = path.join(tmpDir, 'hf-vocab-merges')
      fs.mkdirSync(dir2)
      fs.writeFileSync(path.join(dir2, 'vocab.json'), JSON.stringify(vocab))
      fs.writeFileSync(path.join(dir2, 'merges.txt'), '#version: 0.2\na b\n')
      fs.writeFileSync(path.join(dir2, 'added_tokens.json'), JSON.stringify({ '<|endoftext|>': 256 }))
      const t2 = WhisperTokenizer.fromPretrained(dir2, { n_vocab: 550 })
      assert.equal(t2.eot, 256)

      // Directory with vocab.json only (no merges.txt, no added_tokens.json, non-object added_tokens.json)
      const dir2b = path.join(tmpDir, 'hf-vocab-only')
      fs.mkdirSync(dir2b)
      fs.writeFileSync(path.join(dir2b, 'vocab.json'), JSON.stringify(vocab))
      const t2b = WhisperTokenizer.fromPretrained(dir2b, { n_vocab: 550 })
      assert.equal(t2b.vocabSize, 550)

      const dir2c = path.join(tmpDir, 'hf-vocab-array-added')
      fs.mkdirSync(dir2c)
      fs.writeFileSync(path.join(dir2c, 'vocab.json'), JSON.stringify(vocab))
      fs.writeFileSync(path.join(dir2c, 'added_tokens.json'), JSON.stringify([1]))
      const t2c = WhisperTokenizer.fromPretrained(dir2c, { n_vocab: 550 })
      assert.equal(t2c.vocabSize, 550)

      // 3. mlx-community snapshot directory with config.json only (no tokenizer files)
      const dir3 = path.join(tmpDir, 'mlx-only')
      fs.mkdirSync(dir3)
      fs.writeFileSync(path.join(dir3, 'config.json'), JSON.stringify({ n_vocab: 51866 }))
      const t3 = WhisperTokenizer.fromPretrained(dir3)
      assert.equal(t3.vocabSize, 51866)

      // 4. Malformed JSON throws MLXError(MLX_ERR_IO)
      const dirBad = path.join(tmpDir, 'bad-json')
      fs.mkdirSync(dirBad)
      fs.writeFileSync(path.join(dirBad, 'tokenizer.json'), '{corrupt')
      assert.throws(() => WhisperTokenizer.fromPretrained(dirBad), MLXError)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})
