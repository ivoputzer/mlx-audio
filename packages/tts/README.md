# `mlx-tts`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-3-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-tts.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-tts)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Apple Silicon neural text-to-speech (`Kokoro-82M` StyleTTS2 + ISTFTNet harmonic vocoder at `24 kHz`) and `mlx-tts` CLI for Node.js (`>= 24.0.0`), built on **`mlx-core`**, **`mlx-nn`**, and **`mlx-audio`**.

> **Status**: Phase 2 (`0.0.0-draft.1`) workspace scaffold. Full `Kokoro-82M` inference lands alongside `mlx-nn@0.2.0` (`WeightNorm`, `AdaIN1d`, `BiLSTM`).

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-tts` | `synthesize`, `synthesizeKokoro`, `loadKokoro`, `DEFAULT_KOKORO_MODEL`, `DEFAULT_KOKORO_VOICE`, `KOKORO_SAMPLE_RATE`, `runTtsCli`, `version` |
| `mlx-tts/kokoro` | `synthesize`, `synthesizeKokoro`, `loadKokoro`, `DEFAULT_KOKORO_MODEL`, `DEFAULT_KOKORO_VOICE`, `KOKORO_SAMPLE_RATE`, `ERR_MLX_TTS_NOT_IMPLEMENTED` |
| `mlx-tts/cli` | `runTtsCli` |

## License

[MIT](./LICENSE)
