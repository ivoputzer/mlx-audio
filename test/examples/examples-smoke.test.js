import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import path from 'node:path'
import { describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const EXAMPLES_DIR = path.resolve(__dirname, '../../examples')

const EXAMPLES = [
  '01-wav-resample-mel-dsp.js',
  '02-vad-long-audio-chunker.js',
  '03-whisper-tiny-synthetic-e2e.js',
  '04-kokoro-tts-synthetic-e2e.js',
  '05-duplex-voice-bargein-e2e.js',
  '06-es2026-streaming-stt-tts-e2e.js'
]

describe('End-to-End Domain Examples Smoke Suite (0 B Unified Memory Leak)', () => {
  for (const script of EXAMPLES) {
    it(`executes examples/${script} with 0 B active memory delta`, () => {
      const fullPath = path.join(EXAMPLES_DIR, script)
      const stdout = execFileSync(process.execPath, [fullPath], { encoding: 'utf8' })
      assert.ok(stdout.includes('activeDelta=0 B'), `Expected activeDelta=0 B in output: ${stdout}`)
    })
  }
})
