# `mlx-tts`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-3-blue.svg?style=flat-square&colorB=44CC11)](https://github.com/ivoputzer/mlx-audio/blob/main/packages/tts/package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-tts.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-tts)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Model-dispatched Apple Silicon neural text-to-speech (`Kokoro-82M` StyleTTS2 + ISTFTNet harmonic vocoder at `24 kHz`), disposable `VoicePrompt` conditioning handles, zero-dependency English G2P phonemizer, `AsyncIterable<string>` streaming `synthesizeStream()` with 1-clause GPU lookahead prefetch, and `mlx-tts` CLI.

Part of the **[`mlx-audio`](https://www.npmjs.com/package/mlx-audio)** ecosystem — see **[`ivoputzer/mlx-audio`](https://github.com/ivoputzer/mlx-audio)** for the full 12-package monorepo documentation.

## Quick Start

```bash
npm install mlx-core mlx-nn mlx-tts
```

```js
import { loadTtsModel, synthesize } from 'mlx-tts'

// One-shot 24 kHz synthesis + WAV export
const res = await synthesize('Welcome to Apple Silicon neural speech!', {
  model: 'mlx-community/Kokoro-82M-bf16',
  voice: 'af_heart',
  outputPath: './welcome.wav'
})
console.log(res.duration, res.phonemes)

// Stream an LLM AsyncIterable<string> with `await using` + 1-clause GPU lookahead prefetch
await using tts = await loadTtsModel('mlx-community/Kokoro-82M-bf16', { voice: 'af_heart' })
await using prompt = await tts.encodeVoicePrompt('af_heart')

async function * llmTokenStream () {
  yield 'Node.js and C++ '
  yield 'synthesize smoothly on Metal. '
  yield 'Next clause is prefetched!'
}

for await (const chunk of tts.stream(llmTokenStream(), {
  voice: prompt,
  lexicon: { 'Node.js': 'nˈoʊd ʤˈeɪˈɛs', 'C++': 'sˈi plˈʌs plˈʌs' }
})) {
  console.log(chunk.index, chunk.text, chunk.audio.length)
}
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-tts` | `synthesize`, `synthesizeStream`, `loadTtsModel`, `TtsPipeline`, `VoicePrompt`, `registerTtsModel`, `KokoroModel`, `loadKokoro`, `loadVoice`, `blendVoices`, `phonemize`, `runTtsCli` |
| `mlx-tts/kokoro` | `KokoroModel`, `loadKokoro`, `loadVoice`, `blendVoices`, `stftTransform`, `istftSynthesis`, `VoicePrompt`, `TtsPipeline` |
| `mlx-tts/synthesize` | `TtsPipeline`, `VoicePrompt`, `isTtsModel`, `registerTtsModel`, `unregisterTtsModel`, `listTtsModelTypes`, `resolveTtsModelType`, `loadTtsModel`, `synthesizeStream`, `synthesize` |
| `mlx-tts/phonemize` | `ENGLISH_LEXICON`, `numberToWords`, `normalizeText`, `phonemizeWordByRules`, `phonemize`, `splitTextIntoChunks` |
| `mlx-tts/tokenizer` | `KokoroTokenizer`, `KOKORO_DEFAULT_VOCAB`, `KOKORO_DEFAULT_N_TOKEN`, `MAX_KOKORO_PHONEMES` |
| `mlx-tts/layers` | `WeightNormConv1d`, `WeightNormConvTranspose1d`, `AdaIN1d`, `AdaLayerNorm`, `Snake1d`, `AdaINResBlock1d`, `LSTM`, `BiLSTM` |
| `mlx-tts/cli` | `runTtsCli` |

## License

[MIT](./LICENSE)
