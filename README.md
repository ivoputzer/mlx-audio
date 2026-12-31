# `mlx-audio`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-zero%20external-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-audio.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-audio)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Pure-JavaScript Apple Silicon audio DSP, voice activity detection (spectral & stateful neural Silero), Moonshine & Whisper speech-to-text, Kokoro neural text-to-speech, and full-duplex voice monorepo for Node.js (`>= 24.0.0`), powered by **`mlx-core`** and **`mlx-nn`** on Metal Unified Memory.

* **Zero External Runtime Dependencies**: Pure ES2026 `.js` + hand-authored `.d.ts` declarations across every package — zero C/C++ addons, zero `ffmpeg` install requirement, zero build steps.
* **Apple Silicon Metal Accelerated**: Slaney log-Mel spectrograms (`80` & `128` bins), spectral & neural Silero voice activity detection, Moonshine variable-length RoPE STT, Whisper (`tiny` through `large-v3-turbo`, FP16 / 8-bit / 4-bit quantized + cross-attention DTW word timestamps), and Kokoro-82M `24 kHz` neural TTS execute directly on Apple Silicon GPU via `mlx-core` and `mlx-nn`.
* **Deterministic Unified Memory (`0 B` Leak)**: Explicit `tidy()` / `asyncTidy()` graph scoping and `using` (`[Symbol.dispose]()`) model lifecycles across every encoder, cross-attention cache, vocoder, and duplex voice turn.
* **100.00% Test Coverage**: Every workspace maintains `100.00%` line, branch, and function coverage alongside seeded `yieldx` fuzzers and Python `mlx` differential parity checks.

## Architecture & Dependency Graph

All internal dependencies form a strict 4-layer acyclic DAG across all 12 live `v0.1.0` workspaces:

```mermaid
flowchart LR
  classDef base fill:#161b22,stroke:#6e7681,stroke-width:1.5px,color:#f0f6fc
  classDef live fill:#0d2b2a,stroke:#43a9a3,stroke-width:2px,color:#e6fffa

  core(["mlx-core"]):::base
  nn(["mlx-nn"]):::base
  audio["mlx-audio"]:::live
  vad["mlx-vad"]:::live

  stt["mlx-stt"]:::live
  tts["mlx-tts"]:::live
  voice["mlx-voice"]:::live

  whisper["mlx-whisper"]:::live
  moonshine["mlx-moonshine"]:::live
  transcribe["mlx-transcribe"]:::live
  metalStt["metal-stt"]:::live

  kokoro["mlx-kokoro"]:::live
  say["mlx-say"]:::live
  metalTts["metal-tts"]:::live

  core --> nn
  core --> audio
  audio --> vad

  nn & vad --> stt
  nn & audio --> tts

  vad & stt & tts --> voice

  stt --> whisper & moonshine & transcribe & metalStt
  tts --> kokoro & say & metalTts
```

## Packages

| Package | Path | Version | Description |
| :--- | :--- | :---: | :--- |
| [`mlx-audio`](./packages/audio) | `packages/audio` | `0.1.0` | Zero-dep RIFF/WAVE PCM & float codec, windowed-sinc resampler, macOS `afconvert`/`afplay` media I/O, and Metal log-Mel filterbanks (`80` & `128` bins). |
| [`mlx-vad`](./packages/vad) | `packages/vad` | `0.1.0` | Sub-millisecond Metal spectral + RMS energy VAD, optional stateful neural `SileroVAD` (`16 kHz`/`8 kHz`), 30 s valley chunker, and streaming `VADStream`. |
| [`mlx-stt`](./packages/stt) | `packages/stt` | `0.1.0` | Apple Silicon Moonshine & Whisper speech-to-text engine (FP16 / 8-bit / 4-bit, cross-attention DTW word timestamps, SRT/VTT/JSON) & `mlx-stt` CLI. |
| [`mlx-whisper`](./seo/whisper) | `seo/whisper` | `0.1.0` | Whisper-focused facade & `npx mlx-whisper` CLI over `mlx-stt`. |
| [`mlx-moonshine`](./seo/moonshine) | `seo/moonshine` | `0.1.0` | Moonshine variable-length RoPE STT facade & `npx mlx-moonshine` CLI over `mlx-stt`. |
| [`mlx-transcribe`](./seo/transcribe) | `seo/transcribe` | `0.1.0` | Ergonomic transcription facade & `npx mlx-transcribe` CLI over `mlx-stt`. |
| [`metal-stt`](./seo/metal-stt) | `seo/metal-stt` | `0.1.0` | Hardware-branded Apple Metal STT alias & `npx metal-stt` CLI over `mlx-stt`. |
| [`mlx-tts`](./packages/tts) | `packages/tts` | `0.1.0` | Apple Silicon neural text-to-speech (`Kokoro-82M` StyleTTS2 + ISTFTNet at `24 kHz`, zero-dep English G2P, streaming `AsyncGenerator`) & `mlx-tts` CLI. |
| [`mlx-kokoro`](./seo/kokoro) | `seo/kokoro` | `0.1.0` | `Kokoro-82M` neural TTS facade & `npx mlx-kokoro` CLI over `mlx-tts`. |
| [`mlx-say`](./seo/say) | `seo/say` | `0.1.0` | Drop-in neural macOS `/usr/bin/say` facade & `npx mlx-say` CLI over `mlx-tts`. |
| [`metal-tts`](./seo/metal-tts) | `seo/metal-tts` | `0.1.0` | Hardware-branded Apple Metal TTS alias & `npx metal-tts` CLI over `mlx-tts`. |
| [`mlx-voice`](./packages/voice) | `packages/voice` | `0.1.0` | Full-duplex conversational voice session orchestrator (`mlx-vad` + `mlx-stt` + `mlx-tts`) with streaming TTS & barge-in cancellation + `mlx-voice` CLI. |

## Quick Start

```bash
npm install mlx-core mlx-nn mlx-stt
```

```js
import { transcribe, loadWhisper } from 'mlx-stt'

// High-level one-shot transcription (auto-disposes temporary model handles)
const result = await transcribe('./interview.m4a', {
  model: 'mlx-community/whisper-large-v3-turbo',
  vad: true,
  timestamps: true
})
console.log(result.language, result.text)

// Reusable model lifecycle with Node.js `using` (Symbol.dispose)
using whisper = await loadWhisper('mlx-community/whisper-tiny-mlx-4bit')
const srt = await transcribe('./clip.wav', { modelInstance: whisper, format: 'srt' })
console.log(srt)
```

### CLI Usage

```bash
npx mlx-stt recording.m4a --model mlx-community/whisper-large-v3-turbo --format srt -o recording.srt
npx mlx-whisper lecture.wav --language en --format vtt -o lecture.vtt
npx mlx-moonshine clip.wav --format txt
npx metal-stt memo.caf --no-vad
npx mlx-tts -v af_heart -o welcome.wav "Welcome to Apple Silicon neural speech!"
echo "Build succeeded." | npx mlx-say -v af_heart
```

## Verification

```bash
npm run lint          # neostandard ES2026 lint check
npm test              # 100.00% line, branch & function coverage gate across all 12 workspaces
npm run test:examples # end-to-end audio DSP, VAD & 4-bit Whisper examples (0 B leak)
npm run fuzz          # seeded yieldx codec, DSP, BPE & VAD fuzz suite (0 B leak)
npm run test:parity   # differential numerical parity vs Python mlx & NumPy
npm run pack:check    # tarball payload audit across all 12 workspaces
```

## License

[MIT](./LICENSE)
