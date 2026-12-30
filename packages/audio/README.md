# `mlx-audio`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-1-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-audio.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-audio)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Zero-dependency RIFF/WAVE audio codec, windowed-sinc anti-aliased resampler, macOS `afconvert`/`afplay` media I/O bridge, and Apple Silicon Metal log-Mel spectrogram filterbanks (`80` & `128` bins), built directly on **`mlx-core`**.

## Installation

```bash
npm install mlx-core mlx-audio
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-audio` | Unified barrel export + `version` |
| `mlx-audio/wav` | `decodeWav`, `encodeWav`, `loadWav`, `saveWav` |
| `mlx-audio/dsp` | `toMono`, `padOrTrim`, `rmsDb`, `peakNormalize`, `resample` |
| `mlx-audio/macos` | `loadAudio`, `playAudio` |
| `mlx-audio/mel` | `melFilters`, `logMelSpectrogram`, `clearMelFilterCache` |

## License

[MIT](./LICENSE)
