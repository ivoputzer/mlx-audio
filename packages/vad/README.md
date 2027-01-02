# `mlx-vad`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-3-blue.svg?style=flat-square&colorB=44CC11)](https://github.com/ivoputzer/mlx-audio/blob/main/packages/vad/package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-vad.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-vad)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Sub-millisecond Apple Silicon Metal spectral (`100–4000 Hz`) + RMS energy voice activity detector (`detectSpeechSegments`), optional stateful neural `SileroVAD` (`16 kHz` & `8 kHz`), 30-second minimum-energy valley chunker (`chunkAudioForStt`), and push-based streaming `VADStream` (`using` / `await using`).

Part of the **[`mlx-audio`](https://www.npmjs.com/package/mlx-audio)** ecosystem — see **[`ivoputzer/mlx-audio`](https://github.com/ivoputzer/mlx-audio)** for the full 12-package monorepo documentation.

## Installation & Quick Start

```bash
npm install mlx-core mlx-nn mlx-audio mlx-vad
```

```js
import { VADStream, loadSileroVad } from 'mlx-vad'

await using silero = await loadSileroVad('~/models/silero_vad.safetensors')
await using vad = new VADStream({ model: silero, minSpeechMs: 150, minSilenceMs: 250 })

for (const seg of vad.process(pcmChunk16k)) {
  console.log(`Speech: ${seg.startSec.toFixed(2)}s -> ${seg.endSec.toFixed(2)}s`)
}
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-vad` | `detectSpeechSegments`, `chunkAudioForStt`, `VADStream`, `SileroVAD`, `loadSileroVad`, `version` |
| `mlx-vad/silero` | `SILERO_SUPPORTED_SAMPLE_RATES`, `normalizeSileroConfig`, `sanitizeSileroWeights`, `SileroVAD`, `loadSileroVad` |

## License

[MIT](./LICENSE)
