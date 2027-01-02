#!/usr/bin/env node
import { createRequire } from 'node:module'
import { runCli } from 'mlx-stt'

const { version } = createRequire(import.meta.url)('../package.json')
const code = await runCli(process.argv.slice(2), {}, { binName: 'mlx-transcribe', version })
if (code !== 0) process.exitCode = code
