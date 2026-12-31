# `mlx-voice`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-5-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-voice.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-voice)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Apple Silicon full-duplex conversational voice orchestrator combining **`mlx-vad`** (spectral & stateful neural `SileroVAD`), **`mlx-stt`** (`Moonshine` & `Whisper`), **`mlx-tts`** (`Kokoro-82M` `24 kHz`), and **`mlx-audio`** DSP/playback with streaming sentence buffering and deterministic `AbortController` barge-in cancellation.

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-voice` | `createVoiceSession`, `VoiceSession`, `runDuplexStream`, `extractSpeakableClauses`, `DEFAULT_VOICE_STT_MODEL`, `runVoiceCli`, `version` |
| `mlx-voice/session` | `createVoiceSession`, `VoiceSession`, `runDuplexStream`, `extractSpeakableClauses`, `DEFAULT_VOICE_STT_MODEL` |
| `mlx-voice/cli` | `runVoiceCli` |

## License

[MIT](./LICENSE)
