#!/usr/bin/env node
import { runTtsCli } from 'mlx-tts/cli'
import { DEFAULT_KOKORO_MODEL } from 'mlx-tts/kokoro'

const code = await runTtsCli(process.argv.slice(2), {}, {
  binName: 'mlx-kokoro',
  defaultModel: DEFAULT_KOKORO_MODEL
})
if (code !== 0) process.exitCode = code
