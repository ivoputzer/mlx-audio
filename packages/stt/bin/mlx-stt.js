#!/usr/bin/env node
import { runCli } from '../lib/cli.js'

const code = await runCli(process.argv.slice(2), {}, { binName: 'mlx-stt' })
if (code !== 0) process.exitCode = code
