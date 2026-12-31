import assert from 'node:assert/strict'
import { fuzz, test } from 'yieldx'
import {
  MLXError,
  array,
  clearCache,
  evalSync,
  isfinite,
  memorySnapshot,
  min,
  tidy
} from 'mlx-core'
import {
  clearMelFilterCache,
  decodeWav,
  encodeWav,
  logMelSpectrogram,
  padOrTrim,
  peakNormalize,
  resample,
  toMono
} from 'mlx-audio'
import { VADStream, detectSpeechSegments } from 'mlx-vad'
import {
  WhisperTokenizer,
  dtw,
  formatSrt,
  formatTimestamp,
  formatVtt,
  medianFilter
} from 'mlx-stt'
import {
  KokoroTokenizer,
  normalizeText,
  phonemize,
  splitTextIntoChunks
} from 'mlx-tts'
import { extractSpeakableClauses, runDuplexStream } from 'mlx-voice'

function createMulberry32 (seed) {
  let t = seed >>> 0
  return () => {
    t = (t + 0x6D2B79F5) >>> 0
    let x = Math.imul(t ^ (t >>> 15), 1 | t)
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x)
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
}

function pick (rng, items) {
  return items[Math.floor(rng() * items.length)]
}

function randInt (rng, low, highInclusive) {
  return low + Math.floor(rng() * (highInclusive - low + 1))
}

const UNICODE_POOL = [
  'a', 'Z', '0', ' ', '\n', 'é', 'ü', 'ß', 'Ω', 'Ж',
  '語', '音', '認', '識', '€', '—', '🎙️', '🚀', '🧪', '🍎'
]

const ITERATIONS = Math.max(8, Math.min(500, Number(process.env.FUZZ_ITERATIONS ?? 32)))
const SEEDS = Array.from({ length: ITERATIONS }, (_, idx) => 202601 + idx * 97)

export default async function * () {
  tidy(() => evalSync(array([1.0])))
  clearMelFilterCache()
  clearCache()
  const suiteStartActive = memorySnapshot().active
  const sharedTokenizer = WhisperTokenizer.fromPretrained(null, { n_vocab: 51866 })
  const sharedKokoroTokenizer = new KokoroTokenizer()

  const G2P_TOKEN_POOL = [
    'Hello', 'Apple', 'Silicon', 'Dr.', 'Mr.', '$12.50', '2026', '99.5%', '21st',
    '-42', '3.14', 'don\'t', 'making', 'walked', 'knight', 'nation', 'vision',
    '/kˈoʊkəɹoʊ/', ',', '.', '!', '?', ';', '—', '\n', '🚀'
  ]

  yield * fuzz(
    SEEDS,
    seed => `seeded WAV, sinc resample, Metal log-Mel, VADStream, byte-BPE & SRT/VTT fuzz [seed=${seed}]`,
    async seed => {
      clearCache()
      const iterBase = memorySnapshot().active
      const rng = createMulberry32(seed)

      // 1. Valid & mutated/malformed RIFF/WAVE fuzzing
      const channels = pick(rng, [1, 2, 4])
      const bitDepth = pick(rng, [16, 32])
      const wavRate = pick(rng, [8000, 16000, 24000, 44100, 48000])
      const numFrames = randInt(rng, 1, 256)
      const rawSamples = new Float32Array(numFrames * channels)
      for (let i = 0; i < rawSamples.length; i++) {
        rawSamples[i] = (rng() * 2.4) - 1.2
      }
      const encoded = encodeWav(rawSamples, { sampleRate: wavRate, channels, bitDepth })
      const decoded = decodeWav(encoded, { mono: rng() < 0.5 })
      assert.equal(decoded.sampleRate, wavRate)
      assert.ok(decoded.samples.every(Number.isFinite))

      // Mutate/truncate random WAV header & chunk bytes; must never crash with non-MLXError
      const mutated = new Uint8Array(encoded.subarray(0, randInt(rng, 0, encoded.length)))
      const flips = randInt(rng, 1, 6)
      for (let f = 0; f < flips && mutated.length > 0; f++) {
        mutated[randInt(rng, 0, mutated.length - 1)] = randInt(rng, 0, 255)
      }
      try {
        const maybe = decodeWav(mutated)
        assert.ok(maybe.samples instanceof Float32Array)
      } catch (err) {
        assert.ok(err instanceof MLXError)
      }

      // 2. Arbitrary sample-rate sinc resampling & DSP normalization
      const monoIn = toMono(rawSamples, channels)
      const fromRate = randInt(rng, 8000, 48000)
      const toRate = randInt(rng, 8000, 48000)
      const taps = pick(rng, [4, 8, 16, 32])
      const resampled = peakNormalize(resample(monoIn, fromRate, toRate, { taps }))
      assert.ok(resampled.every(Number.isFinite))

      // 3. Metal GPU logMelSpectrogram across varying lengths, mel bins, hops & paddings
      const melInput = padOrTrim(resampled, randInt(rng, 16, 2048))
      const nMels = pick(rng, [40, 80, 128])
      const hopLength = pick(rng, [80, 160])
      const padding = randInt(rng, 0, 200)
      {
        using mel = logMelSpectrogram(melInput, { nMels, hopLength, padding })
        evalSync(mel)
        assert.equal(mel.shape[1], nMels)
        assert.equal(tidy(() => Boolean(min(isfinite(mel)).item())), true)
      }

      // 4. Streaming VADStream with randomized micro-chunk boundaries
      const vadLen = randInt(rng, 1600, 9600)
      const vadSignal = new Float32Array(vadLen)
      const burstStart = Math.floor(vadLen * 0.2)
      const burstEnd = Math.floor(vadLen * 0.75)
      for (let i = burstStart; i < burstEnd; i++) {
        vadSignal[i] = 0.35 * Math.sin((2 * Math.PI * 350 * i) / 16000)
      }
      const batchSegs = detectSpeechSegments(vadSignal, { sampleRate: 16000 })
      assert.ok(Array.isArray(batchSegs))

      {
        using stream = new VADStream({ sampleRate: 16000 })
        let pos = 0
        while (pos < vadSignal.length) {
          const step = randInt(rng, 1, 513)
          const end = Math.min(vadSignal.length, pos + step)
          const out = stream.process(vadSignal.subarray(pos, end))
          for (const seg of out) {
            assert.ok(seg.endSample >= seg.startSample)
          }
          pos = end
        }
        const tail = stream.flush()
        for (const seg of tail) {
          assert.ok(seg.endSample <= vadSignal.length)
        }
      }

      // 5. Multi-byte UTF-8 byte-BPE roundtrip without U+FFFD replacement corruption
      const charCount = randInt(rng, 1, 48)
      let randText = ''
      for (let c = 0; c < charCount; c++) {
        randText += pick(rng, UNICODE_POOL)
      }
      const tokenIds = sharedTokenizer.encode(randText)
      const roundtripped = sharedTokenizer.decode(tokenIds)
      assert.equal(roundtripped, randText)
      assert.equal(roundtripped.includes('\uFFFD'), false)

      // 6. SRT / VTT timestamp edge-case formatting
      const tStart = (rng() * 7200) - 5.0
      const tEnd = tStart + rng() * 30.0
      const srtTs = formatTimestamp(tStart, { separator: ',' })
      const vttTs = formatTimestamp(tEnd, { separator: '.' })
      assert.match(srtTs, /^\d{2,}:\d{2}:\d{2},\d{3}$/)
      assert.match(vttTs, /^\d{2,}:\d{2}:\d{2}\.\d{3}$/)

      const dummyRes = {
        text: randText.trim() || 'ok',
        language: 'en',
        duration: 10,
        segments: [
          {
            id: 0,
            start: Math.max(0, tStart),
            end: Math.max(0, tEnd),
            text: randText.trim() || 'ok',
            tokens: tokenIds,
            avgLogprob: -0.2,
            noSpeechProb: 0.05
          }
        ]
      }
      assert.ok(formatSrt(dummyRes).includes('-->'))
      assert.ok(formatVtt(dummyRes).startsWith('WEBVTT'))

      // 7. Kokoro English G2P text normalization, sentence/clause chunking & 178-symbol IPA tokenizer invariants
      const g2pCount = randInt(rng, 2, 28)
      const proseTokens = []
      for (let g = 0; g < g2pCount; g++) {
        proseTokens.push(pick(rng, G2P_TOKEN_POOL))
      }
      const rawProse = proseTokens.join(' ')
      const normProse = normalizeText(rawProse)
      assert.equal(normProse.includes('\0'), false)

      const ipaStr = phonemize(rawProse)
      const kokoroIds = sharedKokoroTokenizer.encode(ipaStr)
      assert.equal(kokoroIds[0], 0)
      assert.equal(kokoroIds[kokoroIds.length - 1], 0)
      assert.ok(kokoroIds.every(id => Number.isInteger(id) && id >= 0 && id < sharedKokoroTokenizer.vocabSize))
      const decodedIpa = sharedKokoroTokenizer.decode(kokoroIds)
      assert.equal(decodedIpa, ipaStr.slice(0, decodedIpa.length))

      const maxPhonemes = randInt(rng, 12, 120)
      const chunks = splitTextIntoChunks(rawProse, {
        maxPhonemes,
        coalesce: rng() < 0.5
      })
      for (const ch of chunks) {
        const chIds = sharedKokoroTokenizer.encode(ch.phonemes, { addSpecialTokens: false })
        assert.ok(chIds.length >= 1 && chIds.length <= maxPhonemes)
      }

      const G2P_COMPOUND_POOL = ['pipeline', 'codebase', 'runtime', 'safetensors', 'livestream', 'guideline']
      const compoundSample = pick(rng, G2P_COMPOUND_POOL)
      const compoundIpa = phonemize(compoundSample)
      assert.equal(sharedKokoroTokenizer.decode(sharedKokoroTokenizer.encode(compoundIpa)), compoundIpa)

      // 8. Cross-attention DTW monotonic path & medianFilter invariants
      const dtwRows = randInt(rng, 1, 10)
      const dtwCols = randInt(rng, 1, 16)
      const rawMat = new Float32Array(dtwRows * dtwCols)
      for (let i = 0; i < rawMat.length; i++) {
        rawMat[i] = (rng() * 6.0) - 3.0
      }
      const filtWidth = pick(rng, [1, 3, 5, 7])
      const smoothed = medianFilter({ data: rawMat, rows: dtwRows, cols: dtwCols }, filtWidth)
      assert.equal(smoothed.data.length, dtwRows * dtwCols)
      const dtwPath = dtw(smoothed)
      assert.equal(dtwPath.textIndices[0], 0)
      assert.equal(dtwPath.timeIndices[0], 0)
      assert.equal(dtwPath.textIndices[dtwPath.textIndices.length - 1], dtwRows - 1)
      assert.equal(dtwPath.timeIndices[dtwPath.timeIndices.length - 1], dtwCols - 1)
      for (let k = 1; k < dtwPath.textIndices.length; k++) {
        assert.ok(dtwPath.textIndices[k] >= dtwPath.textIndices[k - 1])
        assert.ok(dtwPath.timeIndices[k] >= dtwPath.timeIndices[k - 1])
      }

      // 9. Duplex streaming sentence-clause splitter & arbitrary byte-chunk duplex pipeline invariants
      let accClauses = []
      let remBuf = ''
      let cursor = 0
      while (cursor < rawProse.length) {
        const step = randInt(rng, 1, 9)
        remBuf += rawProse.slice(cursor, cursor + step)
        cursor += step
        const splitRes = extractSpeakableClauses(remBuf, false)
        accClauses.push(...splitRes.clauses)
        remBuf = splitRes.remaining
      }
      accClauses = [...accClauses, ...extractSpeakableClauses(remBuf, true).clauses]
      const oneshotClauses = extractSpeakableClauses(rawProse, true).clauses
      assert.equal(accClauses.join(' ').replace(/\s+/g, ' '), oneshotClauses.join(' ').replace(/\s+/g, ' '))

      // Stream vadSignal sliced at arbitrary odd byte offsets into runDuplexStream with 0 B leak
      const pcmBytes = new Uint8Array(vadSignal.buffer, vadSignal.byteOffset, vadSignal.byteLength)
      const oddByteChunks = []
      let bPos = 0
      while (bPos < pcmBytes.length) {
        const bStep = randInt(rng, 3, 611)
        oddByteChunks.push(pcmBytes.subarray(bPos, Math.min(pcmBytes.length, bPos + bStep)))
        bPos += bStep
      }
      const duplexSummary = await runDuplexStream(oddByteChunks, {
        inputFormat: 'f32le',
        stt: () => 'fuzz turn.',
        tts: async function * (t) {
          yield { text: t, audio: new Float32Array(120), sampleRate: 24000 }
        }
      })
      assert.ok(Array.isArray(duplexSummary.transcripts))

      clearMelFilterCache()
      clearCache()
      const iterDelta = memorySnapshot().active - iterBase
      assert.equal(iterDelta, 0, `Seed ${seed} leaked ${iterDelta} B of active Unified Memory`)
    }
  )

  yield test`entire audio/vad/stt fuzz suite finishes with 0 B active Unified Memory delta`(() => {
    clearMelFilterCache()
    clearCache()
    assert.equal(memorySnapshot().active - suiteStartActive, 0)
  })
}
