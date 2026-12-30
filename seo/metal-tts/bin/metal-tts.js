#!/usr/bin/env node
import { runTtsCli } from 'mlx-tts/cli'

const code = await runTtsCli(process.argv.slice(2), {}, { binName: 'metal-tts' })
if (code !== 0) process.exitCode = code
