#!/usr/bin/env node
import { runTtsCli } from 'mlx-tts/cli'

const code = await runTtsCli(process.argv.slice(2), {}, { binName: 'mlx-say' })
if (code !== 0) process.exitCode = code
