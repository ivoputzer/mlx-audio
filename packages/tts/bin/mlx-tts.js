#!/usr/bin/env node
import { runTtsCli } from '../lib/cli.js'

const code = await runTtsCli(process.argv.slice(2), {}, { binName: 'mlx-tts' })
if (code !== 0) process.exitCode = code
