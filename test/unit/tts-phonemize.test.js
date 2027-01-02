import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it } from 'node:test'
import { MLXError } from 'mlx-core'
import * as ttsRoot from 'mlx-tts'
import {
  KOKORO_DEFAULT_N_TOKEN,
  KOKORO_DEFAULT_VOCAB,
  KOKORO_PAD_TOKEN_ID,
  KokoroTokenizer,
  MAX_KOKORO_PHONEMES
} from 'mlx-tts/tokenizer'
import {
  ENGLISH_LEXICON,
  normalizeText,
  numberToWords,
  phonemize,
  phonemizeWordByRules,
  splitTextIntoChunks
} from 'mlx-tts/phonemize'

describe('mlx-tts Kokoro 178-Symbol IPA Tokenizer, English G2P & Sentence Chunker', () => {
  it('constructs the exact 178-symbol Kokoro vocabulary and encodes/decodes with boundary pad=0', () => {
    assert.equal(ttsRoot.KokoroTokenizer, KokoroTokenizer)
    assert.equal(ttsRoot.phonemize, phonemize)
    assert.equal(KOKORO_PAD_TOKEN_ID, 0)
    assert.equal(MAX_KOKORO_PHONEMES, 510)
    assert.equal(KOKORO_DEFAULT_N_TOKEN, 178)
    assert.equal(KOKORO_DEFAULT_VOCAB.$, 0)
    assert.equal(KOKORO_DEFAULT_VOCAB[';'], 1)
    assert.equal(KOKORO_DEFAULT_VOCAB[' '], 16)

    const tok = new KokoroTokenizer()
    assert.equal(tok.vocabSize, 178)
    assert.equal(tok.padTokenId, 0)
    assert.equal(tok.maxPhonemes, 510)
    assert.equal(tok.hasSymbol('ˈ'), true)
    assert.equal(tok.hasSymbol('🚀'), false)
    assert.equal(tok.hasSymbol(123), false)

    // Every single lexicon entry must consist purely of valid Kokoro vocab symbols
    for (const [word, ipa] of Object.entries(ENGLISH_LEXICON)) {
      const ids = tok.encode(ipa, { addSpecialTokens: false })
      assert.equal(
        tok.decode(ids),
        ipa,
        `Lexicon word "${word}" -> "${ipa}" contained non-Kokoro symbol`
      )
    }

    // Boundary wrapping [0, ...ids, 0], pad filtering ($ ignored inside input), and TypedArray decode
    const sampleIpa = 'həlˈoʊ, wˈɜɹld!'
    const wrapped = tok.encode(`$${sampleIpa}🚀`)
    assert.equal(wrapped[0], 0)
    assert.equal(wrapped[wrapped.length - 1], 0)
    assert.equal(tok.decode(wrapped), sampleIpa)
    assert.equal(tok.decode(new Int32Array(wrapped), { skipSpecialTokens: false }), `$${sampleIpa}$`)
    assert.equal(tok.decode(new Uint32Array(wrapped)), sampleIpa)

    // Truncation vs strict maxPhonemes error
    const smallTok = new KokoroTokenizer({ maxPhonemes: 5 })
    assert.deepEqual(smallTok.encode('abcdefg', { addSpecialTokens: false }), smallTok.encode('abcde', { addSpecialTokens: false }))
    assert.throws(() => smallTok.encode('abcdefg', { truncate: false }), MLXError)

    // Custom vocab & fromPretrained directory / config / null-prototype loading
    const nullProtoOpts = Object.create(null)
    nullProtoOpts.vocab = { a: 1, b: 2 }
    nullProtoOpts.vocabSize = 8
    const customTok = new KokoroTokenizer(nullProtoOpts)
    assert.equal(customTok.vocabSize, 8)
    assert.deepEqual(customTok.encode('aba'), [0, 1, 2, 1, 0])

    assert.equal(KokoroTokenizer.fromPretrained().vocabSize, 178)
    const cfgTok = KokoroTokenizer.fromPretrained({
      vocab: { h: 1, i: 2 },
      n_token: 10,
      plbert: { max_position_embeddings: 64 }
    })
    assert.equal(cfgTok.vocabSize, 10)
    assert.equal(cfgTok.maxPhonemes, 62)

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-kokoro-tok-'))
    try {
      // Directory without config.json falls back to default 178-symbol vocab
      assert.equal(KokoroTokenizer.fromPretrained(tmpDir).vocabSize, 178)

      // Directory with config.json
      const configPath = path.join(tmpDir, 'config.json')
      fs.writeFileSync(configPath, JSON.stringify({
        n_token: 178,
        vocab: { ';': 1, a: 43, ˈ: 156 },
        plbert: { max_position_embeddings: 512 }
      }))
      const dirTok = KokoroTokenizer.fromPretrained(tmpDir)
      assert.equal(dirTok.vocabSize, 178)
      assert.deepEqual(dirTok.encode('ˈa;'), [0, 156, 43, 1, 0])

      // Malformed config.json throws MLXError(IO)
      fs.writeFileSync(configPath, '{bad json')
      assert.throws(() => KokoroTokenizer.fromPretrained(tmpDir), MLXError)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }

    // Validation guards
    assert.throws(() => new KokoroTokenizer(null), MLXError)
    assert.throws(() => new KokoroTokenizer([]), MLXError)
    assert.throws(() => new KokoroTokenizer(new Date()), MLXError)
    assert.throws(() => new KokoroTokenizer({ vocab: 'bad' }), MLXError)
    assert.throws(() => new KokoroTokenizer({ vocab: {} }), MLXError)
    assert.throws(() => new KokoroTokenizer({ vocab: { '': 1 } }), MLXError)
    assert.throws(() => new KokoroTokenizer({ vocab: { constructor: 1 } }), MLXError)
    assert.throws(() => new KokoroTokenizer({ vocab: { 'a\0': 1 } }), MLXError)
    assert.throws(() => new KokoroTokenizer({ vocab: { a: -1 } }), MLXError)
    assert.throws(() => new KokoroTokenizer({ vocabSize: 10 }), MLXError)
    assert.throws(() => new KokoroTokenizer({ maxPhonemes: 0 }), MLXError)

    assert.throws(() => tok.encode(123), MLXError)
    assert.throws(() => tok.encode('a\0b'), MLXError)
    assert.throws(() => tok.encode('abc', null), MLXError)
    assert.throws(() => tok.decode('bad'), MLXError)
    assert.throws(() => tok.decode([1], null), MLXError)
    assert.throws(() => tok.decode([-1]), MLXError)
    assert.throws(() => tok.decode([999]), MLXError)

    assert.throws(() => KokoroTokenizer.fromPretrained(''), MLXError)
    assert.throws(() => KokoroTokenizer.fromPretrained('bad\0dir'), MLXError)
    assert.throws(() => KokoroTokenizer.fromPretrained(123), MLXError)
    assert.throws(() => KokoroTokenizer.fromPretrained(null, 'bad'), MLXError)
  })

  it('normalizes numbers, currency, percentages, ordinals, years, decimals & abbreviations', () => {
    assert.equal(numberToWords(0), 'zero')
    assert.equal(numberToWords(-42), 'minus forty two')
    assert.equal(numberToWords(19), 'nineteen')
    assert.equal(numberToWords(40), 'forty')
    assert.equal(numberToWords(305), 'three hundred five')
    assert.equal(numberToWords(1_234_567_890), 'one billion two hundred thirty four million five hundred sixty seven thousand eight hundred ninety')
    assert.throws(() => numberToWords(3.5), MLXError)
    assert.throws(() => numberToWords(NaN), MLXError)

    assert.equal(
      normalizeText('Dr. Smith paid $12.50, $1.01, $1.00, $5.5, and $1 on 1st, 2nd, 3rd, 4th, 5th, 8th, 9th, 12th, 20th & 21st!'),
      'Doctor Smith paid twelve dollars and fifty cents, one dollar and one cent, one dollar, five dollars and fifty cents, and one dollar on first, second, third, fourth, fifth, eighth, ninth, twelfth, twentieth & twenty first!'
    )
    assert.equal(
      normalizeText('Mr. & Mrs. Jones vs. Prof. Lee (Jr., Sr., St. Jude) in 1999, 1900, 1905, 2000, 2005, and 2026 -- 24,000 Hz / 48 kHz...'),
      'Mister & Missus Jones versus Professor Lee (Junior, Senior, Saint Jude) in nineteen ninety nine, nineteen hundred, nineteen oh five, two thousand, two thousand five, and twenty twenty six — twenty four thousand hertz / forty eight kilohertz…'
    )
    assert.equal(
      normalizeText('Ms. Park saw 99.5%, 100%, -3.14, 3.14, -42, and 9999999999999999 e.g. i.e. etc.\u00A0ok'),
      'Miss Park saw ninety nine point five percent, one hundred percent, minus three point one four, three point one four, minus forty two, and nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine for example that is et cetera ok'
    )
    assert.throws(() => normalizeText(123), MLXError)
    assert.throws(() => normalizeText('bad\0text'), MLXError)
  })

  it('phonemizes English prose across lexicon, contractions, morphology, digraph rules & raw IPA escapes', () => {
    const tok = new KokoroTokenizer()

    // Raw phoneme passthrough & null-prototype options
    assert.equal(phonemize('  həlˈoʊ wˈɜɹld  ', { phonemes: true }), 'həlˈoʊ wˈɜɹld')
    assert.equal(phonemize('hi', Object.create(null)), 'hˈaɪ')
    assert.equal(phonemize('   '), '')

    // Inline /.../ IPA escape, quotes, dashes, leading/trailing punctuation, contractions & custom lexicon
    const customLex = {
      KokoroX: 'kˈoʊkəɹoʊˈɛks',
      longish: 'lˈɔŋː',
      stressonly: 'ˈ',
      silent: ''
    }
    const ipa1 = phonemize(
      ', “Hello” — "KokoroX" don\'t! “/kˈoʊkəɹoʊ/” /mˈɛɾəl/ /   / "quote" longish\'s stressonly\'s silent',
      { lexicon: customLex }
    )
    assert.ok(ipa1.includes('“həlˈoʊ”'))
    assert.ok(ipa1.includes('—'))
    assert.ok(ipa1.includes('kˈoʊkəɹoʊˈɛks'))
    assert.ok(ipa1.includes('dˈoʊnt!'))
    assert.ok(ipa1.includes('“kˈoʊkəɹoʊ'))
    assert.equal(tok.decode(tok.encode(ipa1)), ipa1)

    // Morphological suffix inflection (-ing, -ed, -es, -s, -ly, possessive 's)
    const morphIpa = phonemize(
      "making walking running wanted walked called lived goes places parts hands boxes quickly happily apple's place's part's",
      { normalize: false }
    )
    assert.ok(morphIpa.includes('mˈeɪkɪŋ'))
    assert.ok(morphIpa.includes('wˈɔkɪŋ'))
    assert.ok(morphIpa.includes('wˈɑntɪd'))
    assert.ok(morphIpa.includes('wˈɔkt'))
    assert.ok(morphIpa.includes('kˈɔld'))
    assert.ok(morphIpa.includes('lˈɪvd'))
    assert.ok(morphIpa.includes('ɡˈoʊz'))
    assert.ok(morphIpa.includes('plˈeɪsɪz'))
    assert.ok(morphIpa.includes('pˈɑɹts'))
    assert.ok(morphIpa.includes('hˈændz'))
    assert.ok(morphIpa.includes('kwˈɪkli'))
    assert.equal(tok.decode(tok.encode(morphIpa)), morphIpa)

    // Out-of-vocabulary rule engine coverage (silent initials, magic-e, digraphs, soft c/g, vowels)
    assert.equal(phonemizeWordByRules(''), '')
    const ruleWords = [
      'knack', 'gnome', 'wrist', 'psalm', 'whale',
      'nation', 'vision', 'mission', 'nature', 'bough',
      'bright', 'catch', 'badge', 'singing',
      'queen', 'phone', 'ship', 'chat', 'thin', 'ring', 'duck',
      'tree', 'team', 'moon', 'cloud', 'boy', 'rain', 'boat', 'haul',
      'fern', 'river', 'star', 'fork', 'table',
      'letter', 'yes', 'sky', 'happy', 'rate', 'tube', 'cede', 'cite',
      'gem', 'giant', 'gym', 'cat', 'goat', 'jump', 'qatar', 'box', 'zion', 'tion'
    ]
    for (const w of ruleWords) {
      const p = phonemizeWordByRules(w)
      assert.ok(p.length > 0, `Expected non-empty IPA for "${w}"`)
      assert.equal(tok.decode(tok.encode(p)), p, `Rule IPA "${p}" for "${w}" must use valid Kokoro symbols`)
    }
    // Non-vocab characters inside direct phonemizeWordByRules call are dropped safely
    assert.equal(phonemizeWordByRules('a1b'), 'ˈæb')

    // Compound silent-e decomposition & expanded technical lexicon
    assert.equal(phonemize('pipeline'), 'pˈaɪplˌaɪn')
    assert.equal(phonemizeWordByRules('pipeline'), 'pˈaɪplˌaɪn')
    assert.equal(phonemizeWordByRules('tapeline'), 'tˈeɪplˌaɪn')
    assert.equal(phonemizeWordByRules('catline'), 'kˈætlaɪn')
    assert.equal(phonemizeWordByRules('aline'), 'ˈælaɪn')

    const expectedCompounds = [
      ['pipeline', 'pˈaɪplˌaɪn'],
      ['codebase', 'kˈoʊdbˌeɪs'],
      ['runtime', 'ɹˈʌntˌaɪm'],
      ['filename', 'fˈaɪlnˌeɪm'],
      ['timeframe', 'tˈaɪmfɹˌeɪm'],
      ['whitespace', 'wˈaɪtspˌeɪs'],
      ['nameplate', 'nˈeɪmplˌeɪt'],
      ['safeguard', 'sˈeɪfɡˌɑɹd'],
      ['safetensors', 'sˈeɪftˌɛnsɚz'],
      ['baseline', 'bˈeɪslˌaɪn'],
      ['guideline', 'ɡˈaɪdlˌaɪn'],
      ['sideline', 'sˈaɪdlˌaɪn'],
      ['timeline', 'tˈaɪmlˌaɪn'],
      ['lifecycle', 'lˈaɪfsˌaɪkəl'],
      ['lifestyle', 'lˈaɪfstˌaɪl'],
      ['livestream', 'lˈaɪvstɹˌim'],
      ['airport', 'ˈɛɹpˌɔɹt'],
      ['tapeware', 'tˈeɪpwˌɛɹ'],
      ['tubework', 'tjˈubwˌɜɹk'],
      ['notebook', 'nˈoʊtbˌʊk'],
      ['pacemaker', 'pˈeɪsmˌeɪkɚ'],
      ['placeholder', 'plˈeɪshˌoʊldɚ']
    ]
    for (const [word, expectedIpa] of expectedCompounds) {
      assert.equal(phonemize(word), expectedIpa, `Unexpected compound IPA for "${word}"`)
    }

    // Technical & hardware terms in ENGLISH_LEXICON + inflected compounds
    const techIpa = phonemize(
      'Apple Silicon macOS Kokoro Whisper Moonshine quantize quantized vocoder phoneme barge duplex latency guidelines livestreaming safeguarded'
    )
    assert.ok(techIpa.includes('ˈæpəl'))
    assert.ok(techIpa.includes('sˈɪlɪkən'))
    assert.ok(techIpa.includes('mˈækˌoʊˈɛs'))
    assert.ok(techIpa.includes('kˈoʊkəɹoʊ'))
    assert.ok(techIpa.includes('wˈɪspɚ'))
    assert.ok(techIpa.includes('mˈunʃˌaɪn'))
    assert.ok(techIpa.includes('kwˈɑntˌaɪz'))
    assert.ok(techIpa.includes('kwˈɑntˌaɪzd'))
    assert.ok(techIpa.includes('vˈoʊkˌoʊdɚ'))
    assert.ok(techIpa.includes('fˈoʊnim'))
    assert.ok(techIpa.includes('bˈɑɹʤ'))
    assert.ok(techIpa.includes('dˈuplˌɛks'))
    assert.ok(techIpa.includes('lˈeɪtənsi'))
    assert.ok(techIpa.includes('ɡˈaɪdlˌaɪnz'))
    assert.ok(techIpa.includes('lˈaɪvstɹˌimɪŋ'))
    assert.ok(techIpa.includes('sˈeɪfɡˌɑɹdɪd'))
    assert.equal(tok.decode(tok.encode(techIpa)), techIpa)

    // Stress normalization & custom-lexicon compound branches (secondary->primary, unstressed->stressed, vowelless, live override, non-compound fallback)
    assert.equal(phonemize('withholder zorkline inline'), 'wˈɪðhˌoʊldɚ zˈɔɹklaɪn ˈɪnlaɪn')
    assert.equal(
      phonemize('livestream secrootline vowellessport', {
        lexicon: { secroot: 'sˌɛk', vowelless: 'st', port: 'pˌɔɹt', line: 'laɪn' }
      }),
      'lˈaɪvstɹˌim sˈɛklˌaɪn stpˌɔɹt'
    )
    assert.equal(
      phonemize('livestream vowellessbook', {
        lexicon: { live: 'lˈɪv', vowelless: 'st', book: 'bk' }
      }),
      'lˈɪvstɹˌim stbk'
    )

    // Non-alphabetic technical lexicon keys escaped via RegExp.escape() ('C++', 'Node.js', 'MP3')
    const escapedLexIpa = phonemize('Run C++ and Node.js with MP3!', {
      lexicon: {
        'C++': 'sˈi plˈʌs plˈʌs',
        'Node.js': 'nˈoʊd ʤˈeɪˈɛs',
        MP3: 'ˌɛmpˌiθɹˈi'
      }
    })
    assert.ok(escapedLexIpa.includes('sˈi plˈʌs plˈʌs'))
    assert.ok(escapedLexIpa.includes('nˈoʊd ʤˈeɪˈɛs'))
    assert.ok(escapedLexIpa.includes('ˌɛmpˌiθɹˈi!'))
    // Confirm '.' in 'Node.js' is escaped and does NOT match 'NodeXjs'
    assert.equal(
      phonemize('NodeXjs', { lexicon: { 'Node.js': 'nˈoʊd ʤˈeɪˈɛs' } }).includes('nˈoʊd ʤˈeɪˈɛs'),
      false
    )

    // Validation guards
    assert.throws(() => phonemize('hello', null), MLXError)
    assert.throws(() => phonemize('hello', { lexicon: 'bad' }), MLXError)
    assert.throws(() => phonemize('hello', { lexicon: { constructor: 'a' } }), MLXError)
    assert.throws(() => phonemize('hello', { lexicon: { 'a\0': 'a' } }), MLXError)
    assert.throws(() => phonemize('hello', { lexicon: { a: 123 } }), MLXError)
    assert.throws(() => phonemize('hello', { lexicon: { a: 'a\0' } }), MLXError)
  })

  it('splits multi-paragraph prose and oversized clauses/words into bounded <= maxPhonemes chunks', () => {
    const tok = new KokoroTokenizer()
    assert.deepEqual(splitTextIntoChunks('   '), [])
    assert.deepEqual(splitTextIntoChunks('12345', { phonemes: true, maxPhonemes: 10 }), [])
    assert.deepEqual(splitTextIntoChunks('@@@', { coalesce: true }), [])

    // Raw phoneme chunking (including leading spaces & ignored non-Kokoro emoji)
    const rawChunks = splitTextIntoChunks('həlˈoʊ' + ' '.repeat(10) + '🚀wˈɜɹldhəlˈoʊwˈɜɹld', {
      phonemes: true,
      maxPhonemes: 8
    })
    assert.ok(rawChunks.length >= 3)
    assert.ok(rawChunks.every(c => tok.encode(c.phonemes, { addSpecialTokens: false }).length <= 8))

    // Sentence-level streaming chunks (coalesce: false default) vs coalesced chunks (coalesce: true)
    const prose = '@@@\nHello Apple Silicon.\nWelcome to Metal neural speech!'
    const sentChunks = splitTextIntoChunks(prose, { maxPhonemes: 100 })
    assert.equal(sentChunks.length, 2)
    assert.equal(sentChunks[0].text, 'Hello Apple Silicon.')
    assert.equal(sentChunks[1].text, 'Welcome to Metal neural speech!')

    const coalesced = splitTextIntoChunks(prose, { maxPhonemes: 100, coalesce: true })
    assert.equal(coalesced.length, 1)

    const coalescedTight = splitTextIntoChunks('Hi. Hello there. Good day.', {
      maxPhonemes: 20,
      coalesce: true
    })
    assert.equal(coalescedTight.length, 2)

    // Oversized sentence -> clause fallback -> word fallback -> super-long single word fallback
    const longClause = 'alpha beta, gamma @@@ supercalifragilisticexpialidocious, @@@'
    const splitSmall = splitTextIntoChunks(longClause, { maxPhonemes: 12 })
    assert.ok(splitSmall.length >= 3)
    for (const ch of splitSmall) {
      const ids = tok.encode(ch.phonemes, { addSpecialTokens: false })
      assert.ok(ids.length >= 1 && ids.length <= 12, `Chunk exceeded maxPhonemes=12: ${ids.length}`)
    }

    // Validation guards
    assert.throws(() => splitTextIntoChunks(null), MLXError)
    assert.throws(() => splitTextIntoChunks('ok', null), MLXError)
    assert.throws(() => splitTextIntoChunks('ok', { maxPhonemes: 4 }), MLXError)
    assert.throws(() => splitTextIntoChunks('ok', { maxPhonemes: 511 }), MLXError)
  })
})
