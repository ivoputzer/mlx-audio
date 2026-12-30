import assert from 'node:assert/strict'
import { array, clearCache, evalSync, isfinite, memorySnapshot, min, tidy } from 'mlx-core'
import {
  clearMelFilterCache,
  decodeWav,
  encodeWav,
  logMelSpectrogram,
  peakNormalize,
  resample,
  rmsDb,
  toMono
} from 'mlx-audio'

// Warm up Metal allocator before capturing baseline active memory
tidy(() => evalSync(array([1.0])))
clearCache()
const baselineActive = memorySnapshot().active

// 1. Synthesize a 1.5s 48 kHz stereo multi-tone waveform (440 Hz left + 880 Hz right + 14 kHz alias probe)
const srcRate = 48000
const numFrames = Math.round(1.5 * srcRate)
const stereo = new Float32Array(numFrames * 2)
for (let i = 0; i < numFrames; i++) {
  const t = i / srcRate
  stereo[i * 2] = 0.35 * Math.sin(2 * Math.PI * 440 * t) + 0.1 * Math.sin(2 * Math.PI * 14000 * t)
  stereo[i * 2 + 1] = 0.35 * Math.sin(2 * Math.PI * 880 * t) - 0.1 * Math.sin(2 * Math.PI * 14000 * t)
}

// 2. Encode to 16-bit stereo RIFF/WAVE -> decode -> downmix -> anti-aliased sinc resample to 16 kHz -> normalize
const wavBytes = encodeWav(stereo, { sampleRate: srcRate, channels: 2, bitDepth: 16 })
const decoded = decodeWav(wavBytes)
const mono48k = toMono(decoded.samples, decoded.channels)
const mono16k = peakNormalize(resample(mono48k, srcRate, 16000, { taps: 32 }), { targetDb: -1.0 })

assert.equal(mono16k.length, 24000)
assert.ok(rmsDb(mono16k) > -10)

// 3. Compute 80-bin (Whisper v1/v2) and 128-bin (Whisper large-v3 / turbo) log-Mel spectrograms on Metal GPU
{
  using mel80 = logMelSpectrogram(mono16k, { nMels: 80 })
  using mel128 = logMelSpectrogram(mono16k, { nMels: 128 })
  evalSync(mel80, mel128)

  assert.deepEqual(mel80.shape, [150, 80])
  assert.deepEqual(mel128.shape, [150, 128])
  assert.equal(tidy(() => Boolean(min(isfinite(mel80)).item())), true)
  assert.equal(tidy(() => Boolean(min(isfinite(mel128)).item())), true)
}

clearMelFilterCache()
clearCache()
const activeDelta = memorySnapshot().active - baselineActive
assert.equal(activeDelta, 0, `Expected 0 B active memory delta, got ${activeDelta} B`)
console.log(`[01-wav-resample-mel-dsp] stereo48k=${decoded.samples.length} -> mono16k=${mono16k.length} | mel80=[150,80] mel128=[150,128] | activeDelta=${activeDelta} B`)
