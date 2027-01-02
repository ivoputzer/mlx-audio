# `mlx-voice`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-audio/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-audio/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-5-blue.svg?style=flat-square&colorB=44CC11)](https://github.com/ivoputzer/mlx-audio/blob/main/packages/voice/package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-audio?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-audio?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-voice.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-voice)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Apple Silicon full-duplex conversational voice orchestrator combining **[`mlx-vad`](https://www.npmjs.com/package/mlx-vad)**, **[`mlx-stt`](https://www.npmjs.com/package/mlx-stt)**, **[`mlx-tts`](https://www.npmjs.com/package/mlx-tts)**, and **[`mlx-audio`](https://www.npmjs.com/package/mlx-audio)** with 1-clause GPU synthesis lookahead prefetch, `await using` (`[Symbol.asyncDispose]()`) turn draining, streaming `f32le | s16le | wav` duplex input, and deterministic `AbortController` barge-in cancellation.

Part of the **[`mlx-audio`](https://www.npmjs.com/package/mlx-audio)** ecosystem — see **[`ivoputzer/mlx-audio`](https://github.com/ivoputzer/mlx-audio)** for the full 12-package monorepo documentation.

## Quick Start

```bash
npm install mlx-core mlx-nn mlx-voice
```

```js
import { createVoiceSession } from 'mlx-voice'

await using session = createVoiceSession({
  sttModel: 'moonshine-ai/moonshine-tiny',
  ttsModel: 'mlx-community/Kokoro-82M-bf16',
  voice: 'af_heart',
  play: true,
  onTurn: async function * (transcript) {
    yield `You asked: ${transcript}. `
    yield 'Next clause is synthesized on Metal while the first clause plays!'
  }
})

await session.pushAudio(micFloat32Chunk)
await session.flush()
```

```bash
cat utterance.wav | npx mlx-voice -i - --input-format wav
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-voice` | `createVoiceSession`, `VoiceSession`, `runDuplexStream`, `extractSpeakableClauses`, `DEFAULT_VOICE_STT_MODEL`, `runVoiceCli`, `version` |
| `mlx-voice/session` | `createVoiceSession`, `VoiceSession`, `runDuplexStream`, `extractSpeakableClauses`, `DEFAULT_VOICE_STT_MODEL` |
| `mlx-voice/cli` | `runVoiceCli` |

## License

[MIT](./LICENSE)
