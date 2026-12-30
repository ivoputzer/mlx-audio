# `mlx-stt`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-4-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-stt.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-stt)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Apple Silicon Whisper speech-to-text engine (`whisper-tiny` through `whisper-large-v3-turbo`, FP16, 8-bit, and 4-bit quantized), byte-level BPE & timestamp tokenizer, language detector, SRT/VTT/JSON formatters, and `mlx-stt` CLI.

## Installation

```bash
npm install mlx-core mlx-nn mlx-stt
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-stt` | `transcribe`, `detectLanguage`, `loadWhisper`, `loadModel`, `Whisper`, `WhisperTokenizer`, formatters, `runCli`, `version` |
| `mlx-stt/whisper` | `Whisper`, `AudioEncoder`, `TextDecoder`, `ResidualAttentionBlock`, `MultiHeadCrossAttention`, `normalizeWhisperConfig`, `sanitizeWhisperWeights`, `loadWhisper` |
| `mlx-stt/tokenizer` | `WhisperTokenizer`, `WHISPER_LANGUAGES`, `resolveLanguageCode`, `bytesToUnicode` |
| `mlx-stt/format` | `formatTxt`, `formatSrt`, `formatVtt`, `formatJson`, `formatTimestamp` |

## License

[MIT](./LICENSE)
