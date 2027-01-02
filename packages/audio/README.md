# `mlx-audio`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-1-blue.svg?style=flat-square&colorB=44CC11)](https://github.com/ivoputzer/mlx-audio/blob/main/packages/audio/package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-audio.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-audio)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Zero-dependency RIFF/WAVE audio codec, Kaiser-windowed sinc anti-aliased resampler, `AbortSignal`-hardened macOS `afconvert`/`afplay` media I/O bridge, and configurable Apple Silicon Metal log-Mel spectrogram filterbanks (`80` & `128` bins, `whisper`/`ln`/`log10`, Slaney or unnormalized, `float32`/`float16`/`bfloat16`, `Float32Array` & `Float16Array`), built directly on **[`mlx-core`](https://www.npmjs.com/package/mlx-core)**.

`mlx-audio` is the foundational audio DSP substrate of the **[`ivoputzer/mlx-audio`](https://github.com/ivoputzer/mlx-audio)** Apple Silicon speech & voice ecosystem.

## Installation & Quick Start

```bash
npm install mlx-core mlx-audio
```

```js
import { loadAudio, logMelSpectrogram, playAudio } from 'mlx-audio'

const { samples, sampleRate } = await loadAudio('./clip.m4a', { sampleRate: 16000, mono: true })

// Whisper 80-bin log10 Mel or Vocos/F5-TTS 100-bin natural-log Mel in native FP16
using whisperMel = logMelSpectrogram(samples, { nMels: 80, dtype: 'float16' })
using vocoderMel = logMelSpectrogram(samples, {
  nMels: 100,
  logScale: 'ln',
  norm: null,
  dropLastFrame: false
})

await playAudio(samples, { sampleRate })
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-audio` | Unified barrel export + `version` |
| `mlx-audio/wav` | `decodeWav`, `encodeWav`, `loadWav`, `saveWav` |
| `mlx-audio/dsp` | `toMono`, `padOrTrim`, `rmsDb`, `peakNormalize`, `resample` |
| `mlx-audio/macos` | `loadAudio` (`{ sampleRate, mono, signal }`), `playAudio` (`{ sampleRate, signal }`) |
| `mlx-audio/mel` | `melFilters`, `logMelSpectrogram` (`{ logScale, floor, norm, dropLastFrame, dtype }`), `clearMelFilterCache` |

## `mlx-audio` Ecosystem Directory

All 12 packages in **[`ivoputzer/mlx-audio`](https://github.com/ivoputzer/mlx-audio)** ship pure ES2026 `.js` + `.d.ts` with zero external runtime dependencies, `0 B` Unified Memory leaks, and `100.00%` test coverage:

| Package (npm) | Source Directory | Description |
| :--- | :--- | :--- |
| [`mlx-audio`](https://www.npmjs.com/package/mlx-audio) | [`packages/audio`](https://github.com/ivoputzer/mlx-audio/tree/main/packages/audio) | Zero-dep RIFF/WAVE PCM & float codec, Kaiser-windowed sinc resampler, macOS `afconvert`/`afplay` media I/O, and configurable Metal log-Mel filterbanks. |
| [`mlx-vad`](https://www.npmjs.com/package/mlx-vad) | [`packages/vad`](https://github.com/ivoputzer/mlx-audio/tree/main/packages/vad) | Sub-millisecond Metal spectral + RMS energy VAD, optional stateful neural `SileroVAD` (`16 kHz`/`8 kHz`), 30 s valley chunker, and streaming `VADStream`. |
| [`mlx-stt`](https://www.npmjs.com/package/mlx-stt) | [`packages/stt`](https://github.com/ivoputzer/mlx-audio/tree/main/packages/stt) | Apple Silicon Moonshine & Whisper speech-to-text engine (`SttPipeline`, `transcribe`, `transcribeStream`, DTW word timestamps, SRT/VTT/JSON) & `mlx-stt` CLI. |
| [`mlx-whisper`](https://www.npmjs.com/package/mlx-whisper) | [`seo/whisper`](https://github.com/ivoputzer/mlx-audio/tree/main/seo/whisper) | Whisper-focused speech-to-text & DTW alignment facade + `npx mlx-whisper` CLI over `mlx-stt`. |
| [`mlx-moonshine`](https://www.npmjs.com/package/mlx-moonshine) | [`seo/moonshine`](https://github.com/ivoputzer/mlx-audio/tree/main/seo/moonshine) | Moonshine variable-length RoPE STT facade + `npx mlx-moonshine` CLI over `mlx-stt`. |
| [`mlx-transcribe`](https://www.npmjs.com/package/mlx-transcribe) | [`seo/transcribe`](https://github.com/ivoputzer/mlx-audio/tree/main/seo/transcribe) | Ergonomic transcription & streaming facade + `npx mlx-transcribe` CLI over `mlx-stt`. |
| [`metal-stt`](https://www.npmjs.com/package/metal-stt) | [`seo/metal-stt`](https://github.com/ivoputzer/mlx-audio/tree/main/seo/metal-stt) | Hardware-branded Apple Metal STT alias + `npx metal-stt` CLI over `mlx-stt`. |
| [`mlx-tts`](https://www.npmjs.com/package/mlx-tts) | [`packages/tts`](https://github.com/ivoputzer/mlx-audio/tree/main/packages/tts) | Model-dispatched neural TTS (`Kokoro-82M` `24 kHz`, `VoicePrompt`, pure-JS G2P, `AsyncIterable` `synthesizeStream` prefetch) & `mlx-tts` CLI. |
| [`mlx-kokoro`](https://www.npmjs.com/package/mlx-kokoro) | [`seo/kokoro`](https://github.com/ivoputzer/mlx-audio/tree/main/seo/kokoro) | `Kokoro-82M` neural TTS facade + `npx mlx-kokoro` CLI over `mlx-tts`. |
| [`mlx-say`](https://www.npmjs.com/package/mlx-say) | [`seo/say`](https://github.com/ivoputzer/mlx-audio/tree/main/seo/say) | Drop-in neural macOS `/usr/bin/say` facade + `npx mlx-say` CLI over `mlx-tts`. |
| [`metal-tts`](https://www.npmjs.com/package/metal-tts) | [`seo/metal-tts`](https://github.com/ivoputzer/mlx-audio/tree/main/seo/metal-tts) | Hardware-branded Apple Metal TTS alias + `npx metal-tts` CLI over `mlx-tts`. |
| [`mlx-voice`](https://www.npmjs.com/package/mlx-voice) | [`packages/voice`](https://github.com/ivoputzer/mlx-audio/tree/main/packages/voice) | Full-duplex conversational `VoiceSession` (`mlx-vad` + `mlx-stt` + `mlx-tts`) with 1-clause GPU TTS prefetch, barge-in cancellation & `mlx-voice` CLI. |

## License

[MIT](./LICENSE)
