#!/usr/bin/env node
import { runCli } from 'mlx-stt'

const code = await runCli(process.argv.slice(2), {}, { binName: 'metal-stt' })
if (code !== 0) process.exitCode = code
