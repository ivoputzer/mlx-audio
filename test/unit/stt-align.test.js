import assert from 'node:assert/strict'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  evalSync,
  memorySnapshot,
  tidy,
  zeros
} from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import * as sttRoot from 'mlx-stt'
import {
  SECONDS_PER_WHISPER_FRAME,
  alignCrossAttentionWords,
  dtw,
  extractWhisperWordTimestamps,
  medianFilter,
  resolveAlignmentHeads,
  splitTokensIntoWords
} from 'mlx-stt/align'
import {
  ResidualAttentionBlock,
  Whisper,
  WhisperTokenizer,
  formatJson,
  formatSrt,
  formatTranscription,
  formatVtt,
  normalizeWhisperConfig,
  runCli,
  transcribe
} from 'mlx-stt'

const MINI_WHISPER_CFG = Object.freeze({
  n_mels: 80,
  n_audio_ctx: 16,
  n_audio_state: 32,
  n_audio_head: 4,
  n_audio_layer: 2,
  n_vocab: 51865,
  n_text_ctx: 32,
  n_text_state: 32,
  n_text_head: 4,
  n_text_layer: 2
})

function makeSpeechBurst (durationSec = 0.4) {
  const n = Math.round(durationSec * 16000)
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    out[i] = 0.35 * Math.sin((2 * Math.PI * 300 * i) / 16000)
  }
  return out
}

describe('mlx-stt Cross-Attention DTW Word-Level Timestamps & Subtitle Formatters', () => {
  let baseMem = 0

  before(() => {
    randomSeed(23)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    baseMem = memorySnapshot().active
  })

  after(() => {
    clearCache()
    const delta = memorySnapshot().active - baseMem
    assert.equal(delta, 0, `Expected 0 B active Unified Memory delta in stt-align suite, got ${delta} B`)
  })

  it('computes monotonic DTW paths and reflect-padded sliding median filters across 1D/2D/flat matrices', () => {
    assert.equal(sttRoot.dtw, dtw)
    assert.equal(sttRoot.medianFilter, medianFilter)
    assert.equal(SECONDS_PER_WHISPER_FRAME, 0.02)

    // Clear diagonal trough at (0, 1..2), (1, 3..4), (2, 5..7)
    const cost2d = [
      [2.0, -3.0, -3.0, 2.0, 2.0, 2.0, 2.0, 2.0],
      [2.0, 2.0, 2.0, -3.0, -3.0, 2.0, 2.0, 2.0],
      [2.0, 2.0, 2.0, 2.0, 2.0, -3.0, -3.0, -3.0]
    ]
    const path1 = dtw(cost2d)
    assert.equal(path1.textIndices[0], 0)
    assert.equal(path1.textIndices[path1.textIndices.length - 1], 2)
    for (let i = 1; i < path1.textIndices.length; i++) {
      assert.ok(path1.textIndices[i] >= path1.textIndices[i - 1])
      assert.ok(path1.timeIndices[i] >= path1.timeIndices[i - 1])
    }

    // Many tokens vs few frames exercises vertical step & col-0 boundary trace
    const tallPath = dtw({
      data: new Float32Array([
        -2, 1,
        -2, 1,
        -2, 1,
        1, -2,
        1, -2
      ]),
      rows: 5,
      cols: 2
    })
    assert.equal(tallPath.textIndices[0], 0)
    assert.equal(tallPath.textIndices[tallPath.textIndices.length - 1], 4)
    assert.equal(tallPath.timeIndices[0], 0)
    assert.equal(tallPath.timeIndices[tallPath.timeIndices.length - 1], 1)

    // 1D TypedArray & 2D TypedArray rows into dtw
    const row1dPath = dtw(new Float32Array([-1, -2, -1]))
    assert.deepEqual(Array.from(row1dPath.textIndices), [0, 0, 0])
    assert.deepEqual(Array.from(row1dPath.timeIndices), [0, 1, 2])
    const typedRowsPath = dtw([new Float32Array([-2, 1]), new Float64Array([1, -2])])
    assert.deepEqual(Array.from(typedRowsPath.textIndices), [0, 1])

    // Median filter: 1D, 2D array, flat object, width=1 copy, and narrow multi-bounce reflection (cols=2, width=7)
    const impulse1d = new Float32Array([1, 1, 100, 1, 1])
    assert.deepEqual(Array.from(medianFilter(impulse1d, 3)), [1, 1, 1, 1, 1])
    assert.deepEqual(Array.from(medianFilter(impulse1d, 1)), [1, 1, 100, 1, 1])

    const filt2d = medianFilter([[0, 10, 0], [5, -5, 5]], 3)
    assert.equal(filt2d.length, 2)
    assert.deepEqual(Array.from(filt2d[0]), [0, 0, 0])
    assert.deepEqual(Array.from(filt2d[1]), [5, 5, 5])

    const narrowFlat = medianFilter({ data: new Float32Array([2, 8]), rows: 1, cols: 2 })
    assert.equal(narrowFlat.rows, 1)
    assert.equal(narrowFlat.cols, 2)
    assert.equal(narrowFlat.data.length, 2)

    // Validation guards
    assert.throws(() => dtw(null), MLXError)
    assert.throws(() => dtw([]), MLXError)
    assert.throws(() => dtw([[]]), MLXError)
    assert.throws(() => dtw([[1, 2], [3]]), MLXError)
    assert.throws(() => dtw([[1, NaN]]), MLXError)
    assert.throws(() => dtw(new Float32Array(0)), MLXError)
    assert.throws(() => dtw({ data: 'bad', rows: 1, cols: 1 }), MLXError)
    assert.throws(() => dtw({ data: new Float32Array([NaN]), rows: 1, cols: 1 }), MLXError)

    assert.throws(() => medianFilter([[1, 2]], 0), MLXError)
    assert.throws(() => medianFilter([[1, 2]], 4), MLXError)
    assert.throws(() => medianFilter([[1, 2]], 'bad'), MLXError)
  })

  it('resolves alignment heads, groups multi-byte BPE subwords, and aligns synthetic cross-attention matrices', () => {
    const cfgWithValidAndInvalidHeads = normalizeWhisperConfig({
      ...MINI_WHISPER_CFG,
      alignment_heads: [[0, 1], [1, 3], 'bad', [-1, 0], [9, 0], [0, 9]]
    })
    assert.deepEqual(cfgWithValidAndInvalidHeads.alignment_heads, [[0, 1], [1, 3]])
    assert.deepEqual(resolveAlignmentHeads(cfgWithValidAndInvalidHeads), [[0, 1], [1, 3]])

    const cfgOnlyInvalidHeads = normalizeWhisperConfig({
      ...MINI_WHISPER_CFG,
      alignmentHeads: [['invalid']]
    })
    assert.equal(cfgOnlyInvalidHeads.alignment_heads, null)
    // Default fallback: top half of n_text_layer=2 -> layer 1, heads 0..3
    assert.deepEqual(resolveAlignmentHeads(cfgOnlyInvalidHeads), [[1, 0], [1, 1], [1, 2], [1, 3]])
    assert.equal(resolveAlignmentHeads({}).length, 12)
    assert.throws(() => resolveAlignmentHeads(null), MLXError)

    // Subword-to-word grouping with multi-byte UTF-8 emoji/accents + contractions + special tokens
    const tok = new WhisperTokenizer({ config: { n_vocab: 51865 } })
    const rawIds = tok.encode('Hello café 🚀!')
    const idsWithSpecials = [tok.timestampBegin, ...rawIds, tok.eot]
    const probs = idsWithSpecials.map((_, idx) => 0.5 + (idx % 4) * 0.1)

    const grouped = splitTokensIntoWords(tok, idsWithSpecials, probs)
    assert.deepEqual(grouped.map(w => w.word), ['Hello', 'café', '🚀!'])
    assert.ok(grouped.every(w => w.probability > 0 && w.probability <= 1))

    // All-special returns empty
    assert.deepEqual(splitTokensIntoWords(tok, [tok.sot, tok.eot]), [])

    // Custom minimal tokenizer without isSpecialToken (including empty & whitespace pieces)
    const minMap = ['', '   ', 'pipe', 'line', ' fast']
    const minTok = {
      decode: ids => ids.map(i => minMap[i] ?? '').join('')
    }
    const minWords = splitTokensIntoWords(minTok, [0, 1, 2, 3, 4])
    assert.deepEqual(minWords.map(w => w.word), ['pipeline', 'fast'])
    assert.equal(minWords[0].probability, 1)

    assert.deepEqual(splitTokensIntoWords(minTok, [1]), [])

    assert.throws(() => splitTokensIntoWords(null, [1]), MLXError)
    assert.throws(() => splitTokensIntoWords(minTok, 'bad'), MLXError)
    assert.throws(() => splitTokensIntoWords(minTok, [2], [0.9, 0.8]), MLXError)

    // Cross-attention DTW alignment across 2 heads, 3 tokens ('pipe', 'line', ' fast'), 20 frames (0.40 s)
    const numHeads = 2
    const numTokens = 3
    const numFrames = 20
    const headWeights = new Float32Array(numHeads * numTokens * numFrames)
    for (let h = 0; h < numHeads; h++) {
      for (let f = 0; f < numFrames; f++) {
        // Token 0 peaks on frames 0..5, Token 1 peaks on frames 6..11, Token 2 peaks on frames 12..19
        headWeights[(h * numTokens + 0) * numFrames + f] = f < 6 ? 10 : 0.1
        headWeights[(h * numTokens + 1) * numFrames + f] = (f >= 6 && f < 12) ? 10 : 0.1
        headWeights[(h * numTokens + 2) * numFrames + f] = f >= 12 ? 10 : 0.1
      }
    }

    const aligned = alignCrossAttentionWords({
      headWeights,
      numHeads,
      numTokens,
      numFrames,
      tokenizer: minTok,
      tokenIds: [2, 3, 4],
      tokenProbs: [0.9, 0.8, 0.95],
      timeOffsetSec: 1.0
    })
    assert.equal(aligned.length, 2)
    assert.equal(aligned[0].word, 'pipeline')
    assert.equal(aligned[0].start, 1.0)
    assert.equal(aligned[0].end, 1.24)
    assert.equal(aligned[0].probability, 0.85)
    assert.equal(aligned[1].word, 'fast')
    assert.equal(aligned[1].start, 1.24)
    assert.equal(aligned[1].end, 1.4)
    assert.equal(aligned[1].probability, 0.95)

    // Edge sizes: 1 token x 1 frame (Float64Array), 1 token x 4 frames (even < medfiltWidth), 1 token x 3 frames (odd < medfiltWidth), all-special empty
    const oneByOne = alignCrossAttentionWords({
      headWeights: new Float64Array([1]),
      numHeads: 1,
      numTokens: 1,
      numFrames: 1,
      tokenizer: minTok,
      tokenIds: [2],
      maxDurationSec: 0.02
    })
    assert.equal(oneByOne.length, 1)
    assert.equal(oneByOne[0].word, 'pipe')

    const oneByFour = alignCrossAttentionWords({
      headWeights: new Float32Array([0.1, 0.9, 0.9, 0.1]),
      numHeads: 1,
      numTokens: 1,
      numFrames: 4,
      tokenizer: minTok,
      tokenIds: [2]
    })
    assert.equal(oneByFour.length, 1)

    const oneByThree = alignCrossAttentionWords({
      headWeights: new Float32Array([0.1, 0.9, 0.1]),
      numHeads: 1,
      numTokens: 1,
      numFrames: 3,
      tokenizer: minTok,
      tokenIds: [2]
    })
    assert.equal(oneByThree.length, 1)

    assert.deepEqual(alignCrossAttentionWords({
      headWeights: new Float32Array([1]),
      numHeads: 1,
      numTokens: 1,
      numFrames: 1,
      tokenizer: tok,
      tokenIds: [tok.eot]
    }), [])

    assert.throws(() => alignCrossAttentionWords(null), MLXError)
    assert.throws(() => alignCrossAttentionWords({
      headWeights: new Float32Array(3),
      numHeads: 1,
      numTokens: 2,
      numFrames: 2,
      tokenizer: minTok,
      tokenIds: [2, 3]
    }), MLXError)
    assert.throws(() => alignCrossAttentionWords({
      headWeights: new Float32Array(4),
      numHeads: 1,
      numTokens: 2,
      numFrames: 2,
      tokenizer: minTok,
      tokenIds: [2]
    }), MLXError)
  })

  it('extracts cross-attention weights from Whisper, populates segment.words in transcribe() & CLI, and formats word-timed SRT/VTT/JSON', async () => {
    // 1. ResidualAttentionBlock without cross-attention + 1D TextDecoder returnCrossAttentions
    {
      using encOnlyBlock = new ResidualAttentionBlock(16, 4, { crossAttention: false })
      using xIn = randomNormal([1, 4, 16])
      const [bOut, bWeights] = encOnlyBlock(xIn, null, { returnCrossAttentionWeights: true })
      try {
        assert.deepEqual(bOut.shape, [1, 4, 16])
        assert.equal(bWeights, null)
      } finally {
        bOut.dispose()
      }
    }

    {
      using model = new Whisper({
        ...MINI_WHISPER_CFG,
        alignment_heads: [[1, 0], [1, 1]]
      })
      // Bias token 'a' (byte 97 -> id 64 in GPT-2 byte table) & timestamp tokens so transcribe emits words
      const tok = model.tokenizer
      const wordTokIds = tok.encode('Hello world')

      using xa = tidy(() => randomNormal([1, 16, 32]))
      using tok1d = array([tok.sot, ...wordTokIds], { dtype: 'int32' })
      const dec1d = model.decode(tok1d, xa, { returnCrossAttentions: true })
      try {
        assert.equal(dec1d.logits.ndim, 2)
        assert.equal(dec1d.crossAttentions.length, 2)
        assert.equal(dec1d.crossAttentions[0].ndim, 3)
      } finally {
        dec1d.logits.dispose()
        for (const t of dec1d.crossAttentions) t.dispose()
      }

      // Direct extractWhisperWordTimestamps (empty tokens + full-xa unsliced + sliced sub-span)
      assert.deepEqual(extractWhisperWordTimestamps(model, xa, tok, [tok.sot], []), [])
      const fullWords = extractWhisperWordTimestamps(model, xa, tok, [tok.sot], wordTokIds)
      assert.equal(fullWords.length, 2)
      assert.equal(fullWords[0].word, 'Hello')
      assert.equal(fullWords[1].word, 'world')

      const slicedWords = extractWhisperWordTimestamps(
        model,
        xa,
        tok,
        [tok.sot],
        wordTokIds,
        wordTokIds.map(() => 0.9),
        { startFrameOffset: 2, numFrames: 10, timeOffsetSec: 0.5 }
      )
      assert.equal(slicedWords.length, 2)
      assert.ok(slicedWords[0].start >= 0.54)

      // 2. End-to-end transcribe() with wordTimestamps: true (sculpted deterministic tiny Whisper emitting 'hi')
      using detModel = new Whisper({
        n_mels: 16,
        n_audio_ctx: 10,
        n_audio_state: 32,
        n_audio_head: 4,
        n_audio_layer: 1,
        n_vocab: 300,
        n_text_ctx: 20,
        n_text_state: 32,
        n_text_head: 4,
        n_text_layer: 1
      })
      const detTok = detModel.tokenizer
      const hiIds = detTok.encode('hi')
      for (const block of detModel.decoder.blocks) {
        block.attn.out.update({ weight: zeros([32, 32]), bias: zeros([32]) }, { disposeOld: true })
        block.cross_attn.out.update({ weight: zeros([32, 32]), bias: zeros([32]) }, { disposeOld: true })
        block.mlp2.update({ weight: zeros([32, 128]), bias: zeros([32]) }, { disposeOld: true })
      }
      const posData = new Float32Array(20 * 32)
      const embData = new Float32Array(300 * 32)
      for (let pos = 0; pos < 16; pos++) {
        posData[pos * 32 + 2 * pos] = 50.0
        posData[pos * 32 + 2 * pos + 1] = -50.0
      }
      const boostTok = (pos, id, val = 4.0) => {
        embData[id * 32 + 2 * pos] += val
        embData[id * 32 + 2 * pos + 1] -= val
      }
      // timestamps=true prompt has length 3 ([sot, en, transcribe]) -> whitespace span <|0.00|> ' ' <|0.10|> followed by <|0.10|> 'hi' <|0.20|> eot
      const spaceId = detTok.encode(' ')[0]
      boostTok(2, detTok.timestampBegin)
      boostTok(3, spaceId)
      boostTok(4, detTok.timestampBegin + 5)
      boostTok(5, detTok.timestampBegin + 5)
      boostTok(6, hiIds[0])
      boostTok(7, hiIds[1])
      boostTok(8, detTok.timestampBegin + 10)
      boostTok(9, detTok.eot)
      detModel.decoder.update({
        positional_embedding: array(posData, [20, 32]),
        'token_embedding.weight': array(embData, [300, 32])
      }, { disposeOld: true })

      const audio = makeSpeechBurst(0.35)
      const resWithTs = await transcribe(audio, {
        modelInstance: detModel,
        vad: false,
        timestamps: true,
        wordTimestamps: true,
        medfiltWidth: 3,
        temperatures: 0,
        noSpeechThreshold: null,
        logprobThreshold: null,
        compressionRatioThreshold: null
      })
      assert.ok(resWithTs.segments.length >= 1)
      assert.ok(resWithTs.segments[0].words.length >= 1)
      assert.ok(resWithTs.segments.some(s => s.words.some(w => w.word.includes('hi'))))

      // timestamps=false prompt has length 4 ([sot, en, transcribe, notimestamps]) -> pos 3 -> ' ', then hiIds via maxTokens=5
      const resNoTs = await transcribe(audio, {
        modelInstance: detModel,
        vad: false,
        timestamps: false,
        wordTimestamps: true,
        temperatures: 0,
        noSpeechThreshold: null,
        logprobThreshold: null,
        compressionRatioThreshold: null,
        maxTokens: 5
      })
      assert.equal(resNoTs.segments.length, 1)
      assert.ok(resNoTs.segments[0].words.some(w => w.word === 'hi'))
    }

    // 3. Subtitle formatting (SRT karaoke underline + wordLevel, VTT inline tags + wordLevel, JSON, opt-out)
    const richResult = {
      text: 'Hello pipeline',
      language: 'en',
      duration: 1.0,
      segments: [
        {
          id: 0,
          start: 0.0,
          end: 0.8,
          text: 'Hello pipeline',
          tokens: [1, 2],
          avgLogprob: -0.1,
          noSpeechProb: 0.01,
          words: [
            { word: undefined, start: 0.0, end: 0.05, probability: 0.5 },
            { word: 'Hello', start: 0.05, end: 0.35, probability: 0.92 },
            { word: 'pipeline', start: 0.35, end: 0.8, probability: 0.88 }
          ]
        },
        {
          id: 1,
          start: 0.8,
          end: 1.0,
          text: 'Fallback',
          tokens: [3],
          avgLogprob: -0.1,
          noSpeechProb: 0.01,
          words: [{ word: undefined, start: 0.8, end: 1.0, probability: 0.5 }]
        }
      ]
    }

    const srtHighlight = formatSrt(richResult)
    assert.ok(srtHighlight.includes('<u>Hello</u> pipeline'))
    assert.ok(srtHighlight.includes('Hello <u>pipeline</u>'))

    const srtWordLevel = formatSrt(richResult, { wordLevel: true })
    assert.ok(srtWordLevel.includes('00:00:00,050 --> 00:00:00,350\nHello'))
    assert.ok(srtWordLevel.includes('00:00:00,350 --> 00:00:00,800\npipeline'))

    const srtSegmentOnly = formatSrt(richResult, { wordTimestamps: false })
    assert.ok(srtSegmentOnly.includes('00:00:00,000 --> 00:00:00,800\nHello pipeline'))

    const vttInline = formatVtt(richResult)
    assert.ok(vttInline.includes('<00:00:00.050>Hello <00:00:00.350>pipeline'))
    // Segment 1 had only whitespace word entries -> falls back cleanly to segment cue
    assert.ok(vttInline.includes('00:00:00.800 --> 00:00:01.000\nFallback'))

    const vttWordLevel = formatVtt(richResult, { wordLevel: true })
    assert.ok(vttWordLevel.includes('00:00:00.050 --> 00:00:00.350\nHello'))

    const vttSegmentOnly = formatTranscription(richResult, 'vtt', { wordTimestamps: false })
    assert.ok(!vttSegmentOnly.includes('<00:00:00.050>'))

    const jsonStr = formatJson(richResult)
    const parsedJson = JSON.parse(jsonStr)
    assert.equal(parsedJson.segments[0].words[1].word, 'Hello')

    assert.throws(() => formatSrt(richResult, null), MLXError)
    assert.throws(() => formatVtt(richResult, null), MLXError)

    // 4. CLI --word-timestamps flag forwarding
    let capturedOpts = null
    let cliOut = ''
    const code = await runCli(
      ['sample.wav', '--word-timestamps', '-f', 'vtt'],
      { stdout: s => { cliOut += s }, stderr: () => {} },
      {
        transcribeImpl: async (_p, opts) => {
          capturedOpts = opts
          return richResult
        }
      }
    )
    assert.equal(code, 0)
    assert.equal(capturedOpts.wordTimestamps, true)
    assert.ok(cliOut.includes('<00:00:00.050>Hello'))
  })
})
