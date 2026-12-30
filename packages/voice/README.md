# `mlx-voice`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-4-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-voice.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-voice)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Apple Silicon duplex voice session orchestrator combining **`mlx-vad`** (`VADStream`), **`mlx-stt`** (`Whisper`), **`mlx-tts`** (`Kokoro-82M`), and **`mlx-audio`** DSP/playback.

> **Status**: Phase 3 (`0.0.0-draft.0`) workspace scaffold.

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-voice` | `createVoiceSession`, `VoiceSession`, `DEFAULT_VOICE_STT_MODEL`, `ERR_MLX_VOICE_NOT_IMPLEMENTED`, `runVoiceCli`, `version` |
| `mlx-voice/cli` | `runVoiceCli` |

## License

[MIT](./LICENSE)
