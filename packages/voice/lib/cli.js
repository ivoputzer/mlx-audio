import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import { parseArgs } from 'node:util'
import { MLXError } from 'mlx-core'
import { loadAudio, saveWav } from 'mlx-audio'
import { DEFAULT_KOKORO_MODEL, DEFAULT_KOKORO_VOICE } from 'mlx-tts'
import {
  DEFAULT_VOICE_STT_MODEL,
  createVoiceSession,
  runDuplexStream
} from './session.js'

const { version: VERSION } = createRequire(import.meta.url)('../package.json')
const CHUNK_SAMPLES = 1600

function buildHelpText (binName, cliVersion) {
  return `Usage: ${binName} [input-file] [options]

Apple Silicon Metal full-duplex voice pipeline CLI (${binName} v${cliVersion})

Options:
  -i, --input <file-or-->         Input WAV/audio file or "-" for stdin stream
  -f, --input-format <fmt>        Stdin stream format: f32le, s16le, or wav (default: f32le)
  -o, --output-dir <dir>          Save synthesized assistant turn WAV files to directory
      --stt-model <repo-or-path>  Moonshine or Whisper STT model (default: ${DEFAULT_VOICE_STT_MODEL})
      --tts-model <repo-or-path>  Kokoro TTS model (default: ${DEFAULT_KOKORO_MODEL})
      --voice <voice>             TTS voice preset (default: ${DEFAULT_KOKORO_VOICE})
  -s, --speed <factor>            TTS speech speed multiplier > 0 (default: 1.0)
      --play                      Play synthesized responses via /usr/bin/afplay
      --no-play                   Disable speaker playback
      --echo                      Use built-in conversational echo responder (default: true)
  -v, --version                   Print version and exit
  -h, --help                      Show this help message and exit
`
}

function * sliceSamplesIntoChunks (samples, chunkSize) {
  for (let offset = 0; offset < samples.length; offset += chunkSize) {
    yield samples.subarray(offset, Math.min(samples.length, offset + chunkSize))
  }
}

export async function runVoiceCli (argv = process.argv.slice(2), io = {}, config = {}) {
  const binName = config.binName ?? 'mlx-voice'
  const cliVersion = config.version ?? VERSION
  const stdout = io.stdout ?? (msg => process.stdout.write(msg))
  const stderr = io.stderr ?? (msg => process.stderr.write(msg))
  const stdin = io.stdin ?? process.stdin
  const loadAudioFn = config.loadAudioImpl ?? loadAudio
  const saveWavFn = config.saveWavImpl ?? saveWav
  const createSessionFn = config.createSessionImpl ?? createVoiceSession
  const runStreamFn = config.runDuplexStreamImpl ?? runDuplexStream

  let parsed
  try {
    parsed = parseArgs({
      args: argv,
      allowPositionals: true,
      allowNegative: true,
      strict: true,
      options: {
        input: { type: 'string', short: 'i' },
        'input-format': { type: 'string', short: 'f' },
        'output-dir': { type: 'string', short: 'o' },
        'stt-model': { type: 'string' },
        'tts-model': { type: 'string' },
        voice: { type: 'string' },
        speed: { type: 'string', short: 's' },
        play: { type: 'boolean' },
        echo: { type: 'boolean', default: true },
        help: { type: 'boolean', short: 'h', default: false },
        version: { type: 'boolean', short: 'v', default: false }
      }
    })
  } catch (err) {
    stderr(`${binName}: ${err.message}\n\n${buildHelpText(binName, cliVersion)}`)
    return 1
  }

  const { values, positionals } = parsed

  if (values.help) {
    stdout(buildHelpText(binName, cliVersion))
    return 0
  }

  if (values.version) {
    stdout(`${binName} v${cliVersion}\n`)
    return 0
  }

  if (positionals.length > 1) {
    stderr(`${binName}: expected at most 1 [input-file] positional argument, received ${positionals.length}\n`)
    return 1
  }

  const speed = values.speed === undefined ? 1.0 : Number(values.speed)
  if (!Number.isFinite(speed) || speed <= 0) {
    stderr(`${binName}: --speed must be a positive finite number, received "${values.speed}"\n`)
    return 1
  }

  const inputFormat = (values['input-format'] ?? 'f32le').toLowerCase()
  if (inputFormat !== 'f32le' && inputFormat !== 's16le' && inputFormat !== 'wav') {
    stderr(`${binName}: unsupported --input-format "${values['input-format']}" (expected f32le, s16le, or wav)\n`)
    return 1
  }

  const inputSource = values.input ?? positionals[0] ?? null
  if (inputSource !== null && (inputSource.length === 0 || inputSource.includes('\0'))) {
    stderr(`${binName}: invalid --input path\n`)
    return 1
  }

  const outputDir = values['output-dir'] ?? null
  if (outputDir !== null && (outputDir.length === 0 || outputDir.includes('\0'))) {
    stderr(`${binName}: invalid --output-dir path\n`)
    return 1
  }

  const useStdinPipe = inputSource === '-' || (inputSource === null && stdin && stdin.isTTY === false)
  if (inputSource === null && !useStdinPipe) {
    stderr(`${binName}: provide --input <file> or pipe 16 kHz float32le PCM on stdin\n\n${buildHelpText(binName, cliVersion)}`)
    return 1
  }

  const shouldPlay = values.play !== undefined ? values.play : (outputDir === null)
  const onTurn = config.onTurn ?? (values.echo ? text => text : () => '')

  try {
    if (outputDir !== null) {
      fs.mkdirSync(outputDir, { recursive: true })
    }

    const session = createSessionFn({
      sttModel: values['stt-model'] ?? DEFAULT_VOICE_STT_MODEL,
      ttsModel: values['tts-model'] ?? DEFAULT_KOKORO_MODEL,
      voice: values.voice ?? DEFAULT_KOKORO_VOICE,
      speed,
      play: shouldPlay,
      bargeInOnSpeechStart: useStdinPipe,
      onTurn,
      ...(config.sessionOptions ?? {})
    })

    let wavCounter = 0
    const pendingWrites = []

    try {
      session.on('transcript', ev => {
        stdout(`[user #${ev.turnId}] ${ev.text}\n`)
      })

      session.on('audio', ev => {
        if (outputDir !== null && ev.audio.length > 0) {
          const idx = String(++wavCounter).padStart(3, '0')
          const outPath = path.join(path.resolve(outputDir), `turn-${idx}.wav`)
          pendingWrites.push(saveWavFn(outPath, ev.audio, { sampleRate: ev.sampleRate }))
        }
      })

      session.on('bargein', ev => {
        stdout(`[barge-in #${ev.turnId}] (${ev.reason})\n`)
      })

      let chunkIterable
      if (useStdinPipe) {
        chunkIterable = stdin
      } else {
        const decoded = await loadAudioFn(inputSource, { sampleRate: session.sampleRate, mono: true })
        chunkIterable = sliceSamplesIntoChunks(decoded.samples, CHUNK_SAMPLES)
      }

      const summary = await runStreamFn(chunkIterable, {
        session,
        inputFormat: useStdinPipe ? inputFormat : 'f32le'
      })
      await Promise.all(pendingWrites)

      for (let i = 0; i < summary.responses.length; i++) {
        const r = summary.responses[i]
        stdout(`[assistant #${r.turnId}] ${r.text}\n`)
      }
      return 0
    } finally {
      session.close()
    }
  } catch (err) {
    const codeSuffix = err instanceof MLXError && err.code ? ` [${err.code}]` : ''
    stderr(`${binName} error${codeSuffix}: ${err.message}\n`)
    return 1
  }
}
