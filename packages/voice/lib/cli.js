import { parseArgs } from 'node:util'
import { DEFAULT_KOKORO_MODEL, DEFAULT_KOKORO_VOICE } from 'mlx-tts'
import { DEFAULT_VOICE_STT_MODEL } from './session.js'

const VERSION = '0.0.0-draft.1'

function buildHelpText (binName) {
  return `Usage: ${binName} [options]

Apple Silicon Metal duplex voice pipeline CLI (${binName} v${VERSION})

Options:
      --stt-model <repo-or-path>  Whisper STT model (default: ${DEFAULT_VOICE_STT_MODEL})
      --tts-model <repo-or-path>  Kokoro TTS model (default: ${DEFAULT_KOKORO_MODEL})
      --voice <voice>             TTS voice preset (default: ${DEFAULT_KOKORO_VOICE})
  -v, --version                   Print version and exit
  -h, --help                      Show this help message and exit
`
}

export async function runVoiceCli (argv = process.argv.slice(2), io = {}, config = {}) {
  const binName = config.binName ?? 'mlx-voice'
  const stdout = io.stdout ?? (msg => process.stdout.write(msg))
  const stderr = io.stderr ?? (msg => process.stderr.write(msg))

  let parsed
  try {
    parsed = parseArgs({
      args: argv,
      allowPositionals: true,
      strict: true,
      options: {
        'stt-model': { type: 'string' },
        'tts-model': { type: 'string' },
        voice: { type: 'string' },
        help: { type: 'boolean', short: 'h', default: false },
        version: { type: 'boolean', short: 'v', default: false }
      }
    })
  } catch (err) {
    stderr(`${binName}: ${err.message}\n\n${buildHelpText(binName)}`)
    return 1
  }

  const { values } = parsed

  if (values.help) {
    stdout(buildHelpText(binName))
    return 0
  }

  if (values.version) {
    stdout(`${binName} v${VERSION}\n`)
    return 0
  }

  stderr(`${binName}: duplex voice pipeline lands in v0.1.0 (Phase 3)\n`)
  return 1
}
