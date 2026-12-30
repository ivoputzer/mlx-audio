#!/usr/bin/env node
import { runVoiceCli } from '../lib/cli.js'

const code = await runVoiceCli(process.argv.slice(2), {}, { binName: 'mlx-voice' })
if (code !== 0) process.exitCode = code
