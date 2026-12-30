# `mlx-tts`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-3-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-tts.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-tts)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Apple Silicon neural text-to-speech (`Kokoro-82M` StyleTTS2 + ISTFTNet harmonic vocoder at `24 kHz`), zero-dependency English G2P phonemizer, streaming `AsyncGenerator`, and `mlx-tts` CLI for Node.js (`>= 24.0.0`), built on **`mlx-core`**, **`mlx-nn`**, and **`mlx-audio`**.

## Quick Start

```js
import { loadTtsModel, synthesize, synthesizeStream } from 'mlx-tts'

// One-shot 24 kHz synthesis + WAV export
const res = await synthesize('Welcome to Apple Silicon neural speech!', {
  model: 'mlx-community/Kokoro-82M-bf16',
  voice: 'af_heart',
  outputPath: './welcome.wav'
})
console.log(res.duration, res.phonemes)

// Sentence-by-sentence low-latency streaming with Symbol.dispose
using tts = await loadTtsModel('mlx-community/Kokoro-82M-bf16', { voice: 'af_heart' })
for await (const chunk of tts.stream('First sentence plays immediately. Second sentence follows.')) {
  console.log(chunk.index, chunk.text, chunk.audio.length)
}
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-tts` | `synthesize`, `synthesizeStream`, `loadTtsModel`, `TtsPipeline`, `KokoroModel`, `loadKokoro`, `loadVoice`, `blendVoices`, `phonemize`, `KokoroTokenizer`, `runTtsCli` |
| `mlx-tts/kokoro` | `KokoroModel`, `loadKokoro`, `loadVoice`, `blendVoices`, `stftTransform`, `istftSynthesis`, `synthesize`, `synthesizeStream`, `loadTtsModel` |
| `mlx-tts/synthesize` | `TtsPipeline`, `loadTtsModel`, `synthesizeStream`, `synthesizeKokoro`, `synthesize` |
| `mlx-tts/phonemize` | `ENGLISH_LEXICON`, `numberToWords`, `normalizeText`, `phonemizeWordByRules`, `phonemize`, `splitTextIntoChunks` |
| `mlx-tts/tokenizer` | `KokoroTokenizer`, `KOKORO_DEFAULT_VOCAB`, `KOKORO_DEFAULT_N_TOKEN`, `MAX_KOKORO_PHONEMES` |
| `mlx-tts/layers` | `WeightNormConv1d`, `WeightNormConvTranspose1d`, `AdaIN1d`, `AdaLayerNorm`, `Snake1d`, `AdaINResBlock1d`, `LSTM`, `BiLSTM` |
| `mlx-tts/cli` | `runTtsCli` |

## License

[MIT](./LICENSE)
