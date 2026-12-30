import { parseArgs } from 'node:util'
import { DEFAULT_KOKORO_MODEL, DEFAULT_KOKORO_VOICE } from './kokoro.js'

const VERSION = '0.0.0-draft.0'

function buildHelpText (binName, defaultModel) {
  return `Usage: ${binName} "<text>" [options]

Apple Silicon Metal neural text-to-speech CLI (${binName} v${VERSION})

Options:
  -m, --model <repo-or-path>  TTS model ID or local path (default: ${defaultModel})
      --voice <voice>         Voice preset name (default: ${DEFAULT_KOKORO_VOICE})
  -o, --output <file>         Write synthesized WAV to file
      --play                  Play synthesized audio via macOS afplay
  -v, --version               Print version and exit
  -h, --help                  Show this help message and exit
`
}

export async function runTtsCli (argv = process.argv.slice(2), io = {}, config = {}) {
  const binName = config.binName ?? 'mlx-tts'
  const defaultModel = config.defaultModel ?? DEFAULT_KOKORO_MODEL
  const stdout = io.stdout ?? (msg => process.stdout.write(msg))
  const stderr = io.stderr ?? (msg => process.stderr.write(msg))

  let parsed
  try {
    parsed = parseArgs({
      args: argv,
      allowPositionals: true,
      strict: true,
      options: {
        model: { type: 'string', short: 'm' },
        voice: { type: 'string' },
        output: { type: 'string', short: 'o' },
        play: { type: 'boolean', default: false },
        help: { type: 'boolean', short: 'h', default: false },
        version: { type: 'boolean', short: 'v', default: false }
      }
    })
  } catch (err) {
    stderr(`${binName}: ${err.message}\n\n${buildHelpText(binName, defaultModel)}`)
    return 1
  }

  const { values } = parsed

  if (values.help) {
    stdout(buildHelpText(binName, defaultModel))
    return 0
  }

  if (values.version) {
    stdout(`${binName} v${VERSION}\n`)
    return 0
  }

  stderr(`${binName}: Kokoro-82M neural synthesis lands in v0.1.0 (Phase 2)\n`)
  return 1
}
