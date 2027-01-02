# `mlx-audio`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-zero%20external-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-audio.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-audio)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Pure-JavaScript Apple Silicon audio DSP, voice activity detection (spectral & stateful neural Silero), Moonshine & Whisper speech-to-text, extensible neural text-to-speech (`Kokoro-82M`), and full-duplex voice monorepo for Node.js (`>= 24.0.0`), powered by **[`mlx-core`](https://www.npmjs.com/package/mlx-core)** and **[`mlx-nn`](https://www.npmjs.com/package/mlx-nn)** on Metal Unified Memory.

* **Zero External Runtime Dependencies**: Pure ES2026 `.js` + hand-authored `.d.ts` declarations across every package — zero C/C++ addons, zero `ffmpeg` install requirement, zero build steps.
* **Apple Silicon Metal Accelerated**: Configurable log-Mel spectrograms (`whisper` / `ln` / `log10`, Slaney or unnormalized, `float32`/`float16`/`bfloat16`), spectral & neural Silero VAD, Moonshine variable-length RoPE STT, Whisper (`tiny` through `large-v3-turbo`, FP16 / 8-bit / 4-bit + cross-attention DTW word timestamps), and `Kokoro-82M` `24 kHz` neural TTS execute directly on Apple Silicon GPU.
* **Non-Blocking ES2026 Streaming & Resource Lifecycles (`0 B` Leak)**: Non-blocking `evalAsync(tensor, { signal })` readbacks, progressive `transcribeStream()` over live PCM chunks, `AsyncIterable<string>` LLM token-delta `synthesizeStream()` with 1-clause GPU lookahead prefetch, and universal `using` / `await using` (`[Symbol.dispose]()` + `[Symbol.asyncDispose]()`) cleanup.
* **100.00% Test Coverage**: Every workspace maintains `100.00%` line, branch, and function coverage (`0` coverage-ignore pragmas) alongside seeded `yieldx` fuzzers and Python `mlx` differential parity checks.

## Architecture & Dependency Graph

All internal dependencies form a strict 4-layer acyclic DAG across all 12 workspaces:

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

## Ecosystem Packages

| Package (npm) | Source Directory | Description |
| :--- | :--- | :--- |
| [`mlx-audio`](https://www.npmjs.com/package/mlx-audio) | [`packages/audio`](https://github.com/ivoputzer/mlx-audio/tree/main/packages/audio) | Zero-dep RIFF/WAVE PCM & float codec, Kaiser-windowed sinc resampler, macOS `afconvert`/`afplay` media I/O, and configurable Metal log-Mel filterbanks (`80` & `128` bins, `Float32`/`Float16`/`BFloat16`). |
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

## Quick Start (ES2026 Streaming & `await using`)

```bash
npm install mlx-core mlx-nn mlx-stt mlx-tts
```

```js
import { loadSttModel } from 'mlx-stt'
import { loadTtsModel } from 'mlx-tts'

// Deterministic disposal via ES2026 `await using` (Symbol.asyncDispose)
await using stt = await loadSttModel('mlx-community/whisper-large-v3-turbo')
for await (const segment of stt.transcribeStream('./interview.m4a', { wordTimestamps: true })) {
  console.log(`[${segment.start.toFixed(2)}s -> ${segment.end.toFixed(2)}s] ${segment.text}`)
}

// Stream an LLM AsyncIterable<string> directly into 24 kHz Metal neural TTS with 1-clause GPU prefetch
await using tts = await loadTtsModel('mlx-community/Kokoro-82M-bf16', { voice: 'af_heart' })
async function * llmDeltas () {
  yield 'Node.js streams directly '
  yield 'into Apple Silicon Metal. '
  yield 'Zero external dependencies!'
}
for await (const chunk of tts.stream(llmDeltas())) {
  console.log(chunk.index, chunk.duration.toFixed(2), chunk.text)
}
```

### CLI Usage

```bash
npx mlx-stt recording.m4a --stream --format srt
cat clip.wav | npx mlx-whisper - --language en --word-timestamps --format vtt
npx mlx-moonshine clip.wav --stream
npx mlx-tts -v af_heart -o welcome.wav "Welcome to Apple Silicon neural speech!"
echo "Build succeeded." | npx mlx-say -v af_heart
cat utterance.wav | npx mlx-voice -i - --input-format wav
```

## Verification & Release Sync

```bash
npm run lint                   # neostandard ES2026 lint check
npm test                       # fast unit & contract suite across all 12 workspaces
npm run test:coverage          # 100.00% line, branch & function LCOV coverage gate
npm run test:examples          # end-to-end DSP, VAD, STT, TTS & duplex voice examples (0 B leak)
npm run fuzz                   # seeded yieldx codec, DSP, BPE, G2P & VAD fuzz suite (0 B leak)
npm run test:parity            # differential numerical parity vs Python mlx & NumPy
npm run pack:check             # tarball payload audit across all 12 workspaces
node scripts/version.js --check # lockstep version, topological DAG & canonical metadata audit
```

## License

[MIT](./LICENSE)
