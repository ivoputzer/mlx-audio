#!/usr/bin/env node
import { runCli } from 'mlx-stt'

const code = await runCli(process.argv.slice(2), {}, { binName: 'mlx-transcribe' })
if (code !== 0) process.exitCode = code
