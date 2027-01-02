#!/usr/bin/env node
import { createRequire } from 'node:module'
import { runCli } from 'mlx-stt'
import { DEFAULT_MOONSHINE_MODEL } from 'mlx-stt/moonshine'

const { version } = createRequire(import.meta.url)('../package.json')
const code = await runCli(process.argv.slice(2), {}, {
  binName: 'mlx-moonshine',
  version,
  defaultModel: DEFAULT_MOONSHINE_MODEL
})
if (code !== 0) process.exitCode = code
