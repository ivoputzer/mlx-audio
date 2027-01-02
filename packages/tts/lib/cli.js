import { createRequire } from 'node:module'
import { parseArgs } from 'node:util'
import { DEFAULT_KOKORO_MODEL, DEFAULT_KOKORO_VOICE } from './kokoro.js'
import { synthesize } from './synthesize.js'

const { version: VERSION } = createRequire(import.meta.url)('../package.json')

function buildHelpText (binName, defaultModel, cliVersion) {
  return `Usage: ${binName} [options] "<text>"
       echo "<text>" | ${binName} [options]

Apple Silicon Metal neural text-to-speech CLI (${binName} v${cliVersion})

Options:
  -m, --model <repo-or-path>  TTS model ID or local path (default: ${defaultModel})
  -v, --voice <voice>         Voice preset name (default: ${DEFAULT_KOKORO_VOICE})
  -s, --speed <multiplier>    Speech speed multiplier > 0 (default: 1.0)
  -o, --output <file.wav>     Write synthesized 24 kHz WAV file
      --phonemes              Treat input text as raw Kokoro IPA phonemes
      --play                  Play synthesized audio via macOS afplay
      --no-play               Disable default macOS afplay audio playback
  -V, --version               Print version and exit
  -h, --help                  Show this help message and exit
`
}

async function readStdinText (stdinSource) {
  if (typeof stdinSource === 'string') {
    return stdinSource
  }
  const decoder = new TextDecoder('utf-8')
  let out = ''
  for await (const chunk of stdinSource) {
    out += typeof chunk === 'string'
      ? chunk
      : decoder.decode(chunk, { stream: true })
  }
  out += decoder.decode()
  return out
}

export async function runTtsCli (argv = process.argv.slice(2), io = {}, config = {}) {
  const binName = config.binName ?? 'mlx-tts'
  const cliVersion = config.version ?? VERSION
  const defaultModel = config.defaultModel ?? DEFAULT_KOKORO_MODEL
  const stdout = io.stdout ?? (msg => process.stdout.write(msg))
  const stderr = io.stderr ?? (msg => process.stderr.write(msg))

  let parsed
  try {
    parsed = parseArgs({
      args: argv,
      allowPositionals: true,
      allowNegative: true,
      strict: true,
      options: {
        model: { type: 'string', short: 'm' },
        voice: { type: 'string', short: 'v' },
        speed: { type: 'string', short: 's' },
        output: { type: 'string', short: 'o' },
        phonemes: { type: 'boolean', default: false },
        play: { type: 'boolean' },
        help: { type: 'boolean', short: 'h', default: false },
        version: { type: 'boolean', short: 'V', default: false }
      }
    })
  } catch (err) {
    stderr(`${binName}: ${err.message}\n\n${buildHelpText(binName, defaultModel, cliVersion)}`)
    return 1
  }

  const { values, positionals } = parsed

  if (values.help) {
    stdout(buildHelpText(binName, defaultModel, cliVersion))
    return 0
  }

  if (values.version) {
    stdout(`${binName} v${cliVersion}\n`)
    return 0
  }

  let speed = 1.0
  if (values.speed !== undefined) {
    speed = Number(values.speed)
    if (!Number.isFinite(speed) || speed <= 0) {
      stderr(`${binName}: --speed must be a finite number > 0, received "${values.speed}"\n`)
      return 1
    }
  }

  let inputText = ''
  const useStdinFlag = positionals.length === 1 && positionals[0] === '-'
  if (positionals.length > 0 && !useStdinFlag) {
    inputText = positionals.join(' ')
  } else {
    const stdinSource = io.stdin !== undefined
      ? io.stdin
      : (process.stdin.isTTY ? null : process.stdin)
    if (stdinSource !== null) {
      inputText = await readStdinText(stdinSource)
    }
  }

  if (inputText.trim().length === 0) {
    stderr(`${binName}: missing input text (pass "<text>" or pipe stdin)\n\n${buildHelpText(binName, defaultModel, cliVersion)}`)
    return 1
  }

  const outputPath = values.output ?? null
  const shouldPlay = values.play !== undefined ? values.play : (outputPath === null)

  try {
    const synthOpts = {
      model: values.model ?? defaultModel,
      modelInstance: config.modelInstance ?? null,
      voice: values.voice ?? DEFAULT_KOKORO_VOICE,
      speed,
      phonemes: values.phonemes,
      outputPath,
      play: shouldPlay
    }
    if (io.playAudio !== undefined) {
      synthOpts.playAudioImpl = io.playAudio
    }

    const res = await synthesize(inputText, synthOpts)
    if (outputPath !== null) {
      stdout(`${outputPath} (${res.duration.toFixed(2)}s @ ${res.sampleRate} Hz, voice=${res.voice})\n`)
    } else if (!shouldPlay) {
      stdout(`Synthesized ${res.duration.toFixed(2)}s @ ${res.sampleRate} Hz (voice=${res.voice})\n`)
    }
    return 0
  } catch (err) {
    stderr(`${binName}: ${err.message}\n`)
    return 1
  }
}
