#!/usr/bin/env node
import { createRequire } from 'node:module'
import { runTtsCli } from 'mlx-tts/cli'
import { DEFAULT_KOKORO_MODEL } from 'mlx-tts/kokoro'

const { version } = createRequire(import.meta.url)('../package.json')
const code = await runTtsCli(process.argv.slice(2), {}, {
  binName: 'mlx-kokoro',
  version,
  defaultModel: DEFAULT_KOKORO_MODEL
})
if (code !== 0) process.exitCode = code
