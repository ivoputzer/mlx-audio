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
  clearPhonemizerCache,
  normalizeText,
  numberToWords,
  phonemize,
  phonemizeWordByRules,
  splitTextIntoChunks
} from 'mlx-tts/phonemize'

describe('mlx-tts Kokoro 178-Symbol IPA Tokenizer, Misaki English G2P & Sentence Chunker', () => {
  it('constructs the exact 178-symbol Kokoro v1.0 vocabulary and encodes/decodes with boundary pad=0', () => {
    assert.equal(ttsRoot.KokoroTokenizer, KokoroTokenizer)
    assert.equal(ttsRoot.phonemize, phonemize)
    assert.equal(ttsRoot.clearPhonemizerCache, clearPhonemizerCache)
    assert.equal(KOKORO_PAD_TOKEN_ID, 0)
    assert.equal(MAX_KOKORO_PHONEMES, 510)
    assert.equal(KOKORO_DEFAULT_N_TOKEN, 178)
    assert.equal(KOKORO_DEFAULT_VOCAB.$, 0)
    assert.equal(KOKORO_DEFAULT_VOCAB[';'], 1)
    assert.equal(KOKORO_DEFAULT_VOCAB['('], 12)
    assert.equal(KOKORO_DEFAULT_VOCAB[')'], 13)
    assert.equal(KOKORO_DEFAULT_VOCAB[' '], 16)
    assert.equal(KOKORO_DEFAULT_VOCAB.A, 24)
    assert.equal(KOKORO_DEFAULT_VOCAB.I, 25)
    assert.equal(KOKORO_DEFAULT_VOCAB.O, 31)
    assert.equal(KOKORO_DEFAULT_VOCAB.T, 36)
    assert.equal(KOKORO_DEFAULT_VOCAB.W, 39)
    assert.equal(KOKORO_DEFAULT_VOCAB.Y, 41)
    assert.equal(KOKORO_DEFAULT_VOCAB['ᵊ'], 42)
    assert.equal(KOKORO_DEFAULT_VOCAB['ᵻ'], 177)

    const tok = new KokoroTokenizer()
    assert.equal(tok.vocabSize, 178)
    assert.equal(tok.padTokenId, 0)
    assert.equal(tok.maxPhonemes, 510)
    assert.equal(tok.hasSymbol('ˈ'), true)
    assert.equal(tok.hasSymbol('ᵊ'), true)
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
    const sampleIpa = 'həlˈO, wˈɜɹld!'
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
      assert.equal(KokoroTokenizer.fromPretrained(tmpDir).vocabSize, 178)

      const configPath = path.join(tmpDir, 'config.json')
      fs.writeFileSync(configPath, JSON.stringify({
        n_token: 178,
        vocab: { ';': 1, a: 43, ˈ: 156 },
        plbert: { max_position_embeddings: 512 }
      }))
      const dirTok = KokoroTokenizer.fromPretrained(tmpDir)
      assert.equal(dirTok.vocabSize, 178)
      assert.deepEqual(dirTok.encode('ˈa;'), [0, 156, 43, 1, 0])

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

  it('normalizes numbers, currency, percentages, ordinals, years, versions, units & alphanumeric tokens', () => {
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
      normalizeText('Mr. & Mrs. Jones vs. Prof. Lee (Jr., Sr., St. Jude) in 1991, 1900, 1905, 2000, 2005, and 2026 -- 24,000 Hz / 48 kHz...'),
      'Mister & Missus Jones versus Professor Lee (Junior, Senior, Saint Jude) in nineteen ninety one, nineteen hundred, nineteen oh five, two thousand, two thousand five, and twenty twenty six — twenty four thousand hertz / forty eight kilohertz…'
    )
    assert.equal(
      normalizeText('Ms. Park saw 99.5%, 100%, -3.14, 3.14, -42, and 9999999999999999 e.g. i.e. etc.\u00A0«ok»'),
      'Miss Park saw ninety nine point five percent, one hundred percent, minus three point one four, three point one four, minus forty two, and nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine for example that is et cetera \u201Cok\u201D'
    )
    assert.equal(
      normalizeText('ES2026 FP16 BF16 M4A MP3 ARM64 Float16Array v0.4 v0.4.0 v0.04 v1.9999999999999 1.2.3 24kHz kHz 82M 7B 1GB 16GB 1ms 12ms 50µs 10ns'),
      'ES twenty twenty six FP sixteen BF sixteen M four A MP three ARM sixty four Float sixteen Array v zero point four v zero point four point zero v zero point zero four v one point nine nine nine nine nine nine nine nine nine nine nine nine nine one point two point three twenty four kilohertz kilohertz eighty two million seven billion one gigabyte sixteen gigabytes one millisecond twelve milliseconds fifty microseconds ten nanoseconds'
    )
    assert.throws(() => normalizeText(123), MLXError)
    assert.throws(() => normalizeText('bad\0text'), MLXError)
  })

  it('unpacks en_lexicon.bin.br lazily, supports clearPhonemizerCache(), and covers binary-search & morphology edge cases', () => {
    const tok = new KokoroTokenizer()
    clearPhonemizerCache()

    // Smoke test phrase from v0.4 audio round-trip bug report
    const smokeIpa = phonemize(
      'Streaming ES2026 audio on Apple Silicon Metal.\nSecond clause prefetched cleanly.'
    )
    assert.equal(
      smokeIpa,
      'stɹˈimɪŋ ˌiˈɛs twˈɛnti twˈɛnti sˈɪks ˈɔdiO ˌɔn ˈæpᵊl sˈɪləkˌɑn mˈɛTᵊl. sˈɛkənd klˈɔz pɹˌifˈɛʧt klˈinli.'
    )
    assert.equal(tok.decode(tok.encode(smokeIpa)), smokeIpa)

    // Exercise binary search boundaries: exact block anchor ("abecedarian"),
    // prefix miss ("prefetc"), LCP drop miss ("prefetzz"), after last block ("zzzzzzz"), and cache reuse
    const boundaryIpa = phonemize('abecedarian abecedarian prefetc prefetzz zzzzzzz colonel archive cache subtle island schedule')
    assert.ok(boundaryIpa.includes('ˌAbisidˈɛɹiən'))
    assert.ok(boundaryIpa.includes('kˈɜɹnᵊl ˈɑɹkˌIv kˈæʃ sˈʌTᵊl ˈIlənd skˈɛʤˌul'))
    assert.equal(tok.decode(tok.encode(boundaryIpa)), boundaryIpa)

    // Clear cache and verify identical deterministic output on reload
    clearPhonemizerCache()
    assert.equal(
      phonemize('clause through though thought tough queue'),
      'klˈɔz θɹu ðˌO θˈɔt tˈʌf kjˈu'
    )

    // Inline Markdown [text](/ipa/) overrides (including 28 overrides to exercise multi-letter base-26 sentinel codes),
    // empty overrides, standalone /ipa/ spans, punctuation attachment, symbols (& + @), and custom lexicon
    const manyOverrides = Array.from({ length: 28 }, (_, idx) => `[w${idx}](/kˈO/)`).join(' ')
    assert.equal(phonemize(manyOverrides), Array(28).fill('kˈO').join(' '))
    assert.equal(phonemize('[silent](//) /   /'), '')

    const customLex = {
      KokoroX: 'kˈOkəɹOˈɛks',
      longish: 'lˈɔŋː',
      stressonly: 'ˈ',
      silent: ''
    }
    const ipa1 = phonemize(
      ', “Hello” — "KokoroX" don\'t! “[Kokoro](/kˈOkəɹO/)” /mˈɛTᵊl/ (A & B + C @ D) "quote" longish\'s stressonly\'s stressonlyed stressonlying silent',
      { lexicon: customLex }
    )
    assert.ok(ipa1.includes('“həlˈO”'))
    assert.ok(ipa1.includes('—'))
    assert.ok(ipa1.includes('kˈOkəɹOˈɛks'))
    assert.ok(ipa1.includes('dˈOnt!'))
    assert.ok(ipa1.includes('“kˈOkəɹO”'))
    assert.ok(ipa1.includes('(ˈA ænd bˈi plˈʌs sˈi æt dˈi)'))
    assert.equal(tok.decode(tok.encode(ipa1)), ipa1)

    // Raw phoneme passthrough & null-prototype options
    assert.equal(phonemize('  həlˈO wˈɜɹld  ', { phonemes: true }), 'həlˈO wˈɜɹld')
    assert.equal(phonemize('hi', Object.create(null)), 'hˈI')
    assert.equal(phonemize('   '), '')
  })

  it('handles initialisms, camelCase, function-word prosody, inflections, all 22 productive prefixes, compounds & fallback rules', () => {
    const tok = new KokoroTokenizer()

    // Uppercase initialisms, plural/possessive initialisms, lowercase vowelless abbreviations, and ALL-CAPS prose
    assert.equal(
      phonemize('ES API CLI CPU GPU STT TTS VAD DTW LLM URL JSON SQL RGB IO UI OS PR CI CD'),
      'ˌiˈɛs ˌApˌiˈI sˌiˌɛlˈI sˌipˌijˈu ʤˌipˌijˈu ˌɛstˌitˈi tˌitˌiˈɛs vˌiˌAdˈi dˌitˌidˈʌbᵊlju ˌɛlˌɛlˈɛm jˌuˌɑɹˈɛl ʤˌAˌɛsˌOˈɛn ˌɛskjˌuˈɛl ˌɑɹʤˌibˈi ˌIˈO jˌuˈI ˌOˈɛs pˌiˈɑɹ sˌiˈI sˌidˈi'
    )
    assert.equal(
      phonemize("GPUs CPU's RAMs ID ZQWX ZQWXRT ZORKAB bf16 fp16 mp3 M4A ARM64 Float16Array evalAsync XMLHttpRequest Apple's YouTube's"),
      'ʤˌipˌijˈuz sˌipˌijˈuz ɹˈæmz ˌIdˈi zˌikjˌudˌʌbᵊljuˈɛks zˌikjˌudˌʌbᵊljuˌɛksˌɑɹtˈi zˈɔɹkæb bˌiˈɛf sˌɪkstˈin ˌɛfpˈi sˌɪkstˈin ˌɛmpˈi θɹˈi ˈɛm fˈɔɹ ˈA ˈɑɹm sˈɪksti fˈɔɹ flˈOt sˌɪkstˈin əɹˈA ɪvˈæl əsˈɪŋk ˌɛksˌɛmˈɛl ˌAʧtˌitˌipˈi ɹəkwˈɛst ˈæpᵊlz jˈutˌubz'
    )
    // Shouted ALL-CAPS sentence treats 'A' as article and 'ID' as lowercase word/context rather than mid-sentence acronym
    assert.equal(phonemize('A FAST APPLE METAL MODEL'), 'ɐ fˈæst ˈæpᵊl mˈɛTᵊl mˈɑdᵊl')
    // Single-letter 'a', 'A' (article vs letter), and 'I' (connected vs standalone)
    assert.equal(phonemize('A second test. a cat. Type A. I'), 'ɐ sˈɛkənd tˈɛst. ɐ kˈæt. tˈIp ˈA. ˈI')
    assert.equal(phonemize('I see a dog'), 'ˌI sˈi ɐ dˈɔɡ')

    // Unstressed function-word liaison (the -> ðə/ði, to -> tə/tʊ/tu, an -> ɐn, of -> ʌv, in -> ɪn/ˈɪn)
    assert.equal(
      phonemize('the apple and the banana to eat or to go to! Come in, stay in the room of gold with an owl.'),
      'ði ˈæpᵊl ænd ðə bənˈænə tʊ ˈit ɔɹ tə ɡˌO tu! kˈʌm ˈɪn, stˈA ɪn ðə ɹˈum ʌv ɡˈOld wɪð ɐn ˈWl.'
    )

    // Morphological suffix inflection (-s, -es, -ies, 's, s', -ed, -ied, doubled -ed, flap -ed, -ing, flap -ing, doubled -ing, -ly, -ily)
    const morphIpa = phonemize(
      "making walking running getting waiting wanted chatted walked lived needed clauses boxes latencies quickly locally happily dogs' zork's zorks' zorkifies zorkified zorkifying zorkapped zorkapping zorkily zorkally",
      {
        normalize: false,
        lexicon: {
          zork: 'zˈɔɹk',
          zorkify: 'zˈɔɹkəfˌI',
          zorkap: 'zˈɔɹkæp',
          zorky: 'zˈɔɹki',
          zorkal: 'zˈɔɹkᵊl'
        }
      }
    )
    assert.ok(morphIpa.includes('mˈAkɪŋ'))
    assert.ok(morphIpa.includes('wˈɔkɪŋ'))
    assert.ok(morphIpa.includes('ɹˈʌnɪŋ'))
    assert.ok(morphIpa.includes('ɡˈɛTɪŋ'))
    assert.ok(morphIpa.includes('wˈATɪŋ'))
    assert.ok(morphIpa.includes('wˈɑntᵻd'))
    assert.ok(morphIpa.includes('ʧˈæTᵻd'))
    assert.ok(morphIpa.includes('wˈɔkt'))
    assert.ok(morphIpa.includes('lˈɪvd'))
    assert.ok(morphIpa.includes('nˈidᵻd'))
    assert.ok(morphIpa.includes('klˈɔzᵻz'))
    assert.ok(morphIpa.includes('bˈɑksᵻz'))
    assert.ok(morphIpa.includes('lˈAtᵊnsiz'))
    assert.ok(morphIpa.includes('kwˈɪkli'))
    assert.ok(morphIpa.includes('lˈOkəli'))
    assert.ok(morphIpa.includes('zˈɔɹkᵊli'))
    assert.ok(morphIpa.includes('dˈɔɡz'))
    assert.ok(morphIpa.includes('zˈɔɹks'))
    assert.ok(morphIpa.includes('zˈɔɹkəfˌIz'))
    assert.ok(morphIpa.includes('zˈɔɹkəfˌId'))
    assert.ok(morphIpa.includes('zˈɔɹkæpt'))
    assert.ok(morphIpa.includes('zˈɔɹkæpɪŋ'))
    assert.ok(morphIpa.includes('zˈɔɹkili'))
    assert.equal(tok.decode(tok.encode(morphIpa)), morphIpa)

    // All 22 productive prefixes decomposing onto OOV-in-full-dict known stems (e.g. custom stem "zork")
    const prefixedWords = [
      'prezork', 'rezork', 'unzork', 'nonzork', 'dezork', 'subzork',
      'overzork', 'underzork', 'outzork', 'miszork', 'cozork', 'autozork',
      'microzork', 'multizork', 'interzork', 'transzork', 'hyperzork',
      'superzork', 'antizork', 'semizork', 'postzork', 'bizork',
      'precompiled', 'dequantized', 'subtokens', 'nonblocking'
    ]
    for (const pw of prefixedWords) {
      const p = phonemize(pw, { lexicon: { zork: 'zˈɔɹk' } })
      assert.ok(p.includes('ˈ'), `Expected primary stress on prefixed word "${pw}" -> "${p}"`)
      assert.equal(tok.decode(tok.encode(p)), p)
    }

    // Two-word dictionary compound splitting & VCe compound splitting
    assert.equal(phonemize('safetensors'), 'sˈAftˌɛnsəɹz')
    assert.equal(phonemize('filterbanks'), 'fˈɪltəɹbˌæŋks')
    assert.equal(phonemize('voicepacks'), 'vˈYspˌæks')
    assert.equal(phonemize('tapeline'), 'tˈAplˌIn')
    assert.equal(phonemize('tapeware'), 'tˈApwˌɛɹ')
    assert.equal(phonemize('tubework'), 'tˈubwˌɜɹk')
    assert.equal(phonemize('zubework'), 'zjˈubwˌɜɹk')
    assert.equal(phonemize('livemaker'), 'lˈIvmˌAkəɹ')
    assert.equal(phonemize('livemaker', { lexicon: { live: 'lˈɪv' } }), 'lˈɪvmˌAkəɹ')
    assert.equal(phonemize('qxzbline qxzbs qxzbed qxzbings qxzbly qxzbily tapelinely prezystreamily', {
      lexicon: { zystreamy: 'zˈIstɹˌimi' }
    }).includes('tˈAplˌInli'), true)
    assert.equal(phonemize('zorkstream', { lexicon: { zork: 'zˌɔɹk' } }), 'zˈɔɹkstɹˌim')
    assert.equal(
      phonemize('vowellessbook secrootline tapeholder', {
        lexicon: { vowelless: 'st', book: 'bk', secroot: 'sˌɛk', line: 'laɪn', holder: 'hˌOldəɹ' }
      }),
      'stbk sˈɛklˌaɪn tˈAphˌOldəɹ'
    )
    // Exercise custom-lexicon vowelless non-suffix fallback in general 2-part compound loop
    assert.equal(
      phonemize('brrzrk', { lexicon: { brr: 'bɹ', zrk: 'zɹk' } }),
      'bɹzɹk'
    )

    // Out-of-vocabulary fallback rule engine coverage (trigraphs, digraphs, magic-e, post-vowel -se, OOV -ed/-es)
    assert.equal(phonemizeWordByRules(''), '')
    assert.equal(phonemizeWordByRules('blatched'), 'blˈæʧt')
    assert.equal(phonemizeWordByRules('fludged'), 'flˈʌʤd')
    assert.equal(phonemizeWordByRules('snapped'), 'snˈæpt')
    assert.equal(phonemizeWordByRules('knoised'), 'nˈYzd')
    assert.equal(phonemizeWordByRules('blatches'), 'blˈæʧᵻz')
    assert.equal(phonemizeWordByRules('fludges'), 'flˈʌʤᵻz')
    assert.equal(phonemizeWordByRules('zorkauses'), 'zˈɔɹkɔzᵻz')
    assert.equal(phonemizeWordByRules('flaught'), 'flˈɔt')
    assert.equal(phonemizeWordByRules('zorkture'), 'zˈɔɹkʧɚ')
    assert.equal(phonemizeWordByRules('zorkous'), 'zˈɔɹkəs')
    assert.equal(phonemizeWordByRules('tapeline'), 'tˈAplˌIn')
    assert.equal(phonemizeWordByRules('a1b'), 'ˈæb')

    const ruleWords = [
      'knack', 'gnome', 'wrist', 'psalm', 'whale',
      'nation', 'vision', 'mission', 'nature', 'bough', 'caught',
      'bright', 'catch', 'badge', 'singing', 'famous', 'clause', 'noise',
      'queen', 'phone', 'ship', 'chat', 'thin', 'ring', 'duck',
      'tree', 'team', 'moon', 'cloud', 'boy', 'rain', 'boat', 'haul', 'claw',
      'fern', 'river', 'star', 'fork', 'table',
      'letter', 'yes', 'sky', 'happy', 'rate', 'cede', 'cite', 'mode', 'tube', 'type',
      'gem', 'giant', 'gym', 'cat', 'goat', 'jump', 'qatar', 'box', 'zion', 'tion', 'brr'
    ]
    for (const w of ruleWords) {
      const p = phonemizeWordByRules(w)
      assert.ok(p.length > 0, `Expected non-empty IPA for "${w}"`)
      assert.equal(tok.decode(tok.encode(p)), p, `Rule IPA "${p}" for "${w}" must use valid Kokoro symbols`)
    }

    // Non-alphabetic technical lexicon keys escaped via RegExp.escape() ('C++', 'Node.js', 'MP3')
    const escapedLexIpa = phonemize('Run C++ and Node.js with MP3!', {
      lexicon: {
        'C++': 'sˈi plˈʌs plˈʌs',
        'Node.js': 'nˈOd ʤˌAˈɛs',
        MP3: 'ˌɛmpˌiθɹˈi'
      }
    })
    assert.ok(escapedLexIpa.includes('sˈi plˈʌs plˈʌs'))
    assert.ok(escapedLexIpa.includes('nˈOd ʤˌAˈɛs'))
    assert.ok(escapedLexIpa.includes('ˌɛmpˌiθɹˈi!'))
    assert.equal(
      phonemize('NodeXjs', { lexicon: { 'Node.js': 'nˈOd ʤˌAˈɛs' } }).includes('nˈOd ʤˌAˈɛs'),
      false
    )

    // Leading/standalone punctuation attachment branches
    assert.equal(phonemize('¡Hola! — "hi" ~'), '¡ˈOlˌɑ! —" hˈI"')
    assert.equal(phonemize('"'), '"')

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
    assert.deepEqual(splitTextIntoChunks('~~~', { coalesce: true }), [])

    const rawChunks = splitTextIntoChunks('həlˈO' + ' '.repeat(10) + '🚀wˈɜɹldhəlˈOwˈɜɹld', {
      phonemes: true,
      maxPhonemes: 8
    })
    assert.ok(rawChunks.length >= 3)
    assert.ok(rawChunks.every(c => tok.encode(c.phonemes, { addSpecialTokens: false }).length <= 8))

    const prose = '~~~\nHello Apple Silicon.\nWelcome to Metal neural speech!'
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

    const longClause = 'alpha beta, gamma ~~~ supercalifragilisticexpialidocious, ~~~'
    const splitSmall = splitTextIntoChunks(longClause, { maxPhonemes: 12 })
    assert.ok(splitSmall.length >= 3)
    for (const ch of splitSmall) {
      const ids = tok.encode(ch.phonemes, { addSpecialTokens: false })
      assert.ok(ids.length >= 1 && ids.length <= 12, `Chunk exceeded maxPhonemes=12: ${ids.length}`)
    }

    assert.throws(() => splitTextIntoChunks(null), MLXError)
    assert.throws(() => splitTextIntoChunks('ok', null), MLXError)
    assert.throws(() => splitTextIntoChunks('ok', { maxPhonemes: 4 }), MLXError)
    assert.throws(() => splitTextIntoChunks('ok', { maxPhonemes: 511 }), MLXError)
  })
})
