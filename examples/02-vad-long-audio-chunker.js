import assert from 'node:assert/strict'
import { array, clearCache, evalSync, memorySnapshot, tidy } from 'mlx-core'
import { VADStream, chunkAudioForStt, detectSpeechSegments } from 'mlx-vad'

tidy(() => evalSync(array([1.0])))
clearCache()
const baselineActive = memorySnapshot().active

// Synthesize a 2-minute (120s @ 16 kHz) audio stream containing:
// - dead air & high-frequency out-of-band hiss
// - a continuous 42-second monologue with an energy valley around 27.5s
// - two short conversational replies coalesced into one <= 30s Whisper window
const sr = 16000
const schedule = [
  { kind: 'silence', sec: 4.0 },
  { kind: 'hiss', sec: 3.0 },
  { kind: 'silence', sec: 2.0 },
  { kind: 'speech', sec: 27.4, amp: 0.35 },
  { kind: 'speech', sec: 0.12, amp: 0.015 }, // breath valley around 27.5s
  { kind: 'speech', sec: 14.5, amp: 0.35 },
  { kind: 'silence', sec: 8.0 },
  { kind: 'speech', sec: 6.5, amp: 0.30 },
  { kind: 'silence', sec: 1.5 },
  { kind: 'speech', sec: 8.0, amp: 0.32 },
  { kind: 'silence', sec: 45.0 }
]

const totalSamples = schedule.reduce((acc, b) => acc + Math.round(b.sec * sr), 0)
const recording = new Float32Array(totalSamples)
let cursor = 0
for (const block of schedule) {
  const len = Math.round(block.sec * sr)
  if (block.kind === 'speech') {
    for (let i = 0; i < len; i++) {
      const t = i / sr
      recording[cursor + i] = block.amp * (
        0.55 * Math.sin(2 * Math.PI * 220 * t) +
        0.30 * Math.sin(2 * Math.PI * 660 * t) +
        0.15 * Math.sin(2 * Math.PI * 1500 * t)
      )
    }
  } else if (block.kind === 'hiss') {
    for (let i = 0; i < len; i++) {
      recording[cursor + i] = 0.25 * Math.sin((2 * Math.PI * 6800 * i) / sr)
    }
  }
  cursor += len
}

// 1. Offline speech segment detection & 30s Whisper window chunking
const segments = detectSpeechSegments(recording, { sampleRate: sr })
assert.equal(segments.length, 3)

const sttWindows = chunkAudioForStt(recording, { sampleRate: sr, maxChunkSec: 30 })
assert.equal(sttWindows.length, 3)
for (const win of sttWindows) {
  assert.ok(win.durationSec <= 30.05)
}

// 2. Streaming push-chunk VADStream verification
const streamedSegments = []
{
  using stream = new VADStream({ sampleRate: sr })
  const chunkSize = 4096
  for (let pos = 0; pos < recording.length; pos += chunkSize) {
    streamedSegments.push(...stream.process(recording.subarray(pos, Math.min(recording.length, pos + chunkSize))))
  }
  streamedSegments.push(...stream.flush())
}
assert.equal(streamedSegments.length, 3)

clearCache()
const activeDelta = memorySnapshot().active - baselineActive
assert.equal(activeDelta, 0, `Expected 0 B active memory delta, got ${activeDelta} B`)
console.log(`[02-vad-long-audio-chunker] totalSec=${(totalSamples / sr).toFixed(1)}s -> segments=${segments.length} -> sttWindows=${sttWindows.length} | activeDelta=${activeDelta} B`)
