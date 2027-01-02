#!/usr/bin/env node
import { createRequire } from 'node:module'
import { runTtsCli } from 'mlx-tts/cli'

const { version } = createRequire(import.meta.url)('../package.json')
const code = await runTtsCli(process.argv.slice(2), {}, { binName: 'mlx-say', version })
if (code !== 0) process.exitCode = code
