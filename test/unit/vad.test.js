import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { describe, it, before, after } from 'node:test'
import { MLXError, array, clearCache, evalSync, memorySnapshot, tidy } from 'mlx-core'
import {
  VADStream,
  chunkAudioForStt,
  detectSpeechSegments,
  version
} from 'mlx-vad'

function synthesizeSpeechFixture (sampleRate, blocks) {
  let totalLen = 0
  for (const b of blocks) {
    totalLen += Math.round(b.sec * sampleRate)
  }
  const out = new Float32Array(totalLen)
  let offset = 0
  for (const b of blocks) {
    const n = Math.round(b.sec * sampleRate)
    if (b.kind === 'speech') {
      const amp = b.amp ?? 0.35
      for (let i = 0; i < n; i++) {
        // Multi-harmonic speech-band signal (250 Hz + 750 Hz + 1600 Hz)
        const t = i / sampleRate
        out[offset + i] = amp * (
          0.5 * Math.sin(2 * Math.PI * 250 * t) +
          0.3 * Math.sin(2 * Math.PI * 750 * t) +
          0.2 * Math.sin(2 * Math.PI * 1600 * t)
        )
      }
    } else if (b.kind === 'hiss') {
      // High-frequency 6500 Hz tone outside 100-4000 Hz speech band
      const amp = b.amp ?? 0.35
      for (let i = 0; i < n; i++) {
        out[offset + i] = amp * Math.sin((2 * Math.PI * 6500 * i) / sampleRate)
      }
    }
    offset += n
  }
  return out
}

describe('mlx-vad Metal spectral + RMS voice activity detection & streaming chunker', () => {
  let baselineMemory = 0

  before(() => {
    tidy(() => evalSync(array([1.0])))
    clearCache()
    baselineMemory = memorySnapshot().active
  })

  after(() => {
    clearCache()
    assert.equal(
      memorySnapshot().active - baselineMemory,
      0,
      'Expected 0 B active Unified Memory leak in mlx-vad suite'
    )
  })

  it('validates all option and sample input guards cleanly', () => {
    const expectedVersion = createRequire(import.meta.url)('../../packages/vad/package.json').version
    assert.equal(version, expectedVersion)
    assert.throws(() => detectSpeechSegments([1, 2]), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), 'bad'), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), null), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), []), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), new Date()), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), { sampleRate: 500 }), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), { frameMs: 0 }), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), { energyThresholdDb: NaN }), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), { speechBandRatio: 1.5 }), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), { minSpeechMs: -1 }), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), { minSilenceMs: -1 }), MLXError)
    assert.throws(() => detectSpeechSegments(new Float32Array(10), { speechPadMs: -1 }), MLXError)

    assert.throws(() => chunkAudioForStt(new Float32Array(10), { maxChunkSec: 0 }), MLXError)
    assert.throws(() => chunkAudioForStt(new Float32Array(10), { maxChunkSec: 5, minChunkSec: 6 }), MLXError)
  })

  it('detects speech islands, bridges short pauses, rejects transient clicks & out-of-band hiss, and handles trailing speech', () => {
    assert.deepEqual(detectSpeechSegments(new Float32Array(0)), [])
    assert.deepEqual(detectSpeechSegments(new Float32Array(8000)), [])

    const sr = 16000
    // Layout:
    // 0.00-0.40s silence
    // 0.40-0.48s 80ms transient click (< minSpeechMs 200ms -> rejected!)
    // 0.48-0.90s silence
    // 0.90-1.40s 500ms out-of-band 6.5 kHz hiss (high energy, low speechBandRatio -> rejected!)
    // 1.40-1.80s silence
    // 1.80-2.30s speech + 0.10s brief pause (< 250ms -> bridged!) + 2.40-2.80s speech (quieter 0.12 sustain amp)
    // 2.80-3.15s 350ms silence (closes segment 1, close enough that padding overlap test can also run)
    // 3.15-3.65s trailing speech right to EOF + 77 extra samples (non-frame-aligned tail!)
    const base = synthesizeSpeechFixture(sr, [
      { kind: 'silence', sec: 0.40 },
      { kind: 'speech', sec: 0.08, amp: 0.4 },
      { kind: 'silence', sec: 0.42 },
      { kind: 'hiss', sec: 0.50, amp: 0.4 },
      { kind: 'silence', sec: 0.40 },
      { kind: 'speech', sec: 0.50, amp: 0.4 },
      { kind: 'silence', sec: 0.10 },
      { kind: 'speech', sec: 0.40, amp: 0.12 },
      { kind: 'silence', sec: 0.45 },
      { kind: 'speech', sec: 0.50, amp: 0.4 }
    ])
    const nonAligned = new Float32Array(base.length + 77)
    nonAligned.set(base, 0)
    // Fill tail 77 samples with speech
    for (let i = 0; i < 77; i++) {
      nonAligned[base.length + i] = 0.35 * Math.sin((2 * Math.PI * 300 * i) / sr)
    }

    const segs = detectSpeechSegments(nonAligned, {
      sampleRate: sr,
      speechPadMs: 100
    })
    assert.equal(segs.length, 2)
    assert.ok(segs[0].startSec >= 1.65 && segs[0].startSec <= 1.82)
    assert.ok(segs[0].endSec >= 2.78 && segs[0].endSec <= 2.95)
    assert.ok(segs[1].startSec >= 3.10 && segs[1].startSec <= 3.30)
    assert.equal(segs[1].endSample, nonAligned.length)

    // Large speechPadMs merges adjacent padded segments cleanly (including when second segment doesn't extend end or does extend)
    const mergedSegs = detectSpeechSegments(nonAligned, {
      sampleRate: sr,
      speechPadMs: 300
    })
    assert.equal(mergedSegs.length, 1)

    // Trailing sub-minSpeech burst at EOF is rejected cleanly
    const trailingClick = synthesizeSpeechFixture(sr, [
      { kind: 'silence', sec: 0.5 },
      { kind: 'speech', sec: 0.06, amp: 0.4 }
    ])
    assert.deepEqual(detectSpeechSegments(trailingClick), [])
  })

  it('coalesces short speech islands and splits >maxChunkSec continuous speech at minimum-energy valleys', () => {
    assert.deepEqual(chunkAudioForStt(new Float32Array(4000)), [])

    const sr = 16000
    // Continuous 6.4s speech with a quiet 80ms energy dip around 3.55s, followed by silence, then two 1.1s islands
    const audio = synthesizeSpeechFixture(sr, [
      { kind: 'speech', sec: 3.55, amp: 0.4 },
      { kind: 'speech', sec: 0.08, amp: 0.02 },
      { kind: 'speech', sec: 2.80, amp: 0.4 },
      { kind: 'silence', sec: 0.60 },
      { kind: 'speech', sec: 1.10, amp: 0.35 },
      { kind: 'silence', sec: 0.40 },
      { kind: 'speech', sec: 1.10, amp: 0.35 }
    ])

    const chunks = chunkAudioForStt(audio, {
      sampleRate: sr,
      maxChunkSec: 4.0,
      minChunkSec: 0.8
    })
    assert.equal(chunks.length, 3)
    for (const c of chunks) {
      assert.ok(c.durationSec <= 4.05)
      assert.equal(c.samples.length, c.endSample - c.startSample)
    }
    // First split lands right inside the 3.55..3.63s low-energy valley!
    assert.ok(chunks[0].endSec >= 3.50 && chunks[0].endSec <= 3.70)
    // Last two 1.1s islands + 0.4s gap (~2.8s total) coalesce into a single chunk!
    assert.ok(chunks[2].durationSec >= 2.4)
  })

  it('streams arbitrary push chunks through VADStream with flush, reset, and Symbol.dispose', async () => {
    const sr = 16000
    const baseAudio = synthesizeSpeechFixture(sr, [
      { kind: 'silence', sec: 0.30 },
      { kind: 'speech', sec: 0.45, amp: 0.4 },
      { kind: 'silence', sec: 0.10 },
      { kind: 'speech', sec: 0.30, amp: 0.15 },
      { kind: 'silence', sec: 0.45 },
      { kind: 'speech', sec: 0.06, amp: 0.4 }, // short click mid-stream (< minSpeechMs)
      { kind: 'silence', sec: 0.40 },
      { kind: 'speech', sec: 0.40, amp: 0.4 } // active at EOF -> emitted on flush()
    ])
    // Add 45 extra speech samples so total length is not divisible by frameSamples (320), exercising carry flush
    const audio = new Float32Array(baseAudio.length + 45)
    audio.set(baseAudio, 0)
    for (let i = 0; i < 45; i++) {
      audio[baseAudio.length + i] = 0.35 * Math.sin((2 * Math.PI * 300 * i) / sr)
    }

    const stream = new VADStream({ sampleRate: sr })
    assert.equal(stream.sampleRate, sr)
    assert.equal(stream.frameSamples, 320)
    assert.equal(stream.disposed, false)

    // Empty chunk is a clean no-op
    assert.deepEqual(stream.process(new Float32Array(0)), [])

    // Feed odd 137-sample micro-chunks (exercising carry-only sub-frame buffering & multi-frame steps)
    const collected = []
    for (let pos = 0; pos < audio.length; pos += 137) {
      const slice = audio.subarray(pos, Math.min(audio.length, pos + 137))
      collected.push(...stream.process(slice))
    }
    assert.equal(stream.totalSamplesProcessed, audio.length)
    collected.push(...stream.flush())
    // Second flush with carryLen === 0 and !inSpeech returns []
    assert.deepEqual(stream.flush(), [])

    assert.equal(collected.length, 2)
    assert.ok(collected[0].startSec >= 0.15 && collected[0].endSec <= 1.35)
    assert.ok(collected[1].startSec >= 1.90 && collected[1].endSample === audio.length)

    // Reset and verify sub-minSpeech active speech at flush() is dropped cleanly
    assert.equal(stream.reset(), stream)
    assert.equal(stream.totalSamplesProcessed, 0)
    const shortTail = synthesizeSpeechFixture(sr, [{ kind: 'speech', sec: 0.08, amp: 0.4 }])
    stream.process(shortTail)
    assert.deepEqual(stream.flush(), [])

    // Symbol.dispose, Symbol.asyncDispose & idempotent dispose()
    {
      using scoped = new VADStream()
      assert.equal(scoped.disposed, false)
    }
    {
      await using asyncScoped = new VADStream()
      assert.equal(asyncScoped.disposed, false)
    }
    assert.equal(stream.dispose(), true)
    assert.equal(stream.dispose(), false)
    assert.equal(stream.disposed, true)
    assert.throws(() => stream.process(new Float32Array(10)), MLXError)
    assert.throws(() => stream.flush(), MLXError)
    assert.throws(() => stream.reset(), MLXError)
  })
})
