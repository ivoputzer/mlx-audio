#!/usr/bin/env node
import { runCli } from 'mlx-stt'
import { DEFAULT_MOONSHINE_MODEL } from 'mlx-stt/moonshine'

const code = await runCli(process.argv.slice(2), {}, {
  binName: 'mlx-moonshine',
  defaultModel: DEFAULT_MOONSHINE_MODEL
})
if (code !== 0) process.exitCode = code
