# `mlx-stt`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-4-blue.svg?style=flat-square&colorB=44CC11)](https://github.com/ivoputzer/mlx-audio/blob/main/packages/stt/package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-stt.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-stt)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Apple Silicon Moonshine & Whisper speech-to-text engine (`whisper-tiny` through `whisper-large-v3-turbo`, `moonshine-tiny` / `moonshine-base`, FP16 / 8-bit / 4-bit quantized), progressive `transcribeStream()` `AsyncGenerator`, cross-attention DTW word timestamps, non-blocking `evalAsync(..., { signal })` cancellation, SRT/VTT/JSON formatters, and `mlx-stt` CLI.

Part of the **[`mlx-audio`](https://www.npmjs.com/package/mlx-audio)** ecosystem — see **[`ivoputzer/mlx-audio`](https://github.com/ivoputzer/mlx-audio)** for the full 12-package monorepo documentation.

## Installation & Quick Start

```bash
npm install mlx-core mlx-nn mlx-stt
```

```js
import { loadSttModel } from 'mlx-stt'

await using stt = await loadSttModel('mlx-community/whisper-large-v3-turbo')

// Stream progressive segments from a file, WAV buffer, or live AsyncIterable<Float32Array>
for await (const seg of stt.transcribeStream('./meeting.m4a', { wordTimestamps: true })) {
  console.log(`[${seg.start.toFixed(2)}s] ${seg.text}`)
}
```

```bash
npx mlx-stt meeting.m4a --stream --format srt
cat clip.wav | npx mlx-stt - --word-timestamps --format vtt
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-stt` | `SttPipeline`, `loadSttModel`, `loadModel`, `transcribe`, `transcribeStream`, `detectLanguage`, `Whisper`, `Moonshine`, formatters, `runCli`, `version` |
| `mlx-stt/whisper` | `Whisper`, `WhisperDecoderCache`, `AudioEncoder`, `TextDecoder`, `loadWhisper`, `transcribeStream` |
| `mlx-stt/moonshine` | `Moonshine`, `MoonshineTokenizer`, `loadMoonshine`, `transcribeMoonshine`, `transcribeMoonshineStream`, `transcribeStream` |
| `mlx-stt/align` | `dtw`, `medianFilter`, `alignCrossAttentionWords`, `extractWhisperWordTimestamps` |
| `mlx-stt/tokenizer` | `WhisperTokenizer`, `clearWhisperTokenizerCache`, `WHISPER_LANGUAGES`, `resolveLanguageCode`, `bytesToUnicode` |
| `mlx-stt/format` | `formatTxt`, `formatSrt`, `formatVtt`, `formatJson`, `formatTimestamp`, `formatTranscription` |

## License

[MIT](./LICENSE)
