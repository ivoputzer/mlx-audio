# `mlx-whisper`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-1-blue.svg?style=flat-square&colorB=44CC11)](https://github.com/ivoputzer/mlx-audio/blob/main/seo/whisper/package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-whisper.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-whisper)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Whisper-focused speech-to-text, cross-attention DTW word-timestamp alignment, progressive `transcribeStream()`, and `npx mlx-whisper` CLI facade over **[`mlx-stt`](https://www.npmjs.com/package/mlx-stt)** for Apple Silicon Node.js (`>= 24.0.0`).

Part of the **[`mlx-audio`](https://www.npmjs.com/package/mlx-audio)** ecosystem — see **[`ivoputzer/mlx-audio`](https://github.com/ivoputzer/mlx-audio)** for the full 12-package monorepo documentation.

```bash
npm install mlx-core mlx-nn mlx-whisper
npx mlx-whisper audio.m4a --model mlx-community/whisper-large-v3-turbo --stream --format srt
```

## License

[MIT](./LICENSE)
