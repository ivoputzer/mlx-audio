import fs from 'node:fs/promises'
import { createRequire } from 'node:module'
import path from 'node:path'
import { parseArgs } from 'node:util'
import { MLXError } from 'mlx-core'
import { formatTranscription } from './format.js'
import { transcribe } from './transcribe.js'

const { version: VERSION } = createRequire(import.meta.url)('../package.json')
const DEFAULT_MODEL = 'mlx-community/whisper-large-v3-turbo'

function buildHelpText (binName, defaultModel, cliVersion) {
  return `Usage: ${binName} <audio-file-or--> [options]
       cat clip.wav | ${binName} [options]

Apple Silicon Metal speech-to-text CLI (${binName} v${cliVersion})

Options:
  -m, --model <repo-or-path>  STT model ID or local path (default: ${defaultModel})
  -l, --language <lang>       Spoken language code or name (auto-detected when omitted)
      --task <task>           "transcribe" or "translate" (default: transcribe)
  -f, --format <fmt>          Output format: txt, srt, vtt, json (default: txt)
  -o, --output <file>         Write output to file instead of stdout
      --no-vad                Disable mlx-vad pre-segmentation
      --no-timestamps         Disable timestamp token generation
      --word-timestamps       Compute cross-attention DTW word-level timestamps
  -v, --version               Print version and exit
  -h, --help                  Show this help message and exit
`
}

async function readStdinBytes (stdinSource) {
  const chunks = []
  let total = 0
  for await (const chunk of stdinSource) {
    const u8 = typeof chunk === 'string'
      ? Buffer.from(chunk, 'utf8')
      : new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength)
    chunks.push(u8)
    total += u8.byteLength
  }
  const merged = new Uint8Array(total)
  let offset = 0
  for (let i = 0; i < chunks.length; i++) {
    merged.set(chunks[i], offset)
    offset += chunks[i].byteLength
  }
  return merged
}

export async function runCli (argv = process.argv.slice(2), io = {}, config = {}) {
  const binName = config.binName ?? 'mlx-stt'
  const cliVersion = config.version ?? VERSION
  const defaultModel = config.defaultModel ?? DEFAULT_MODEL
  const transcribeFn = config.transcribeImpl ?? transcribe
  const stdout = io.stdout ?? (msg => process.stdout.write(msg))
  const stderr = io.stderr ?? (msg => process.stderr.write(msg))
  const writeFile = io.writeFile ?? ((p, data) => fs.writeFile(p, data, 'utf8'))

  let parsed
  try {
    parsed = parseArgs({
      args: argv,
      allowPositionals: true,
      allowNegative: true,
      strict: true,
      options: {
        model: { type: 'string', short: 'm' },
        language: { type: 'string', short: 'l' },
        task: { type: 'string' },
        format: { type: 'string', short: 'f' },
        output: { type: 'string', short: 'o' },
        vad: { type: 'boolean', default: true },
        timestamps: { type: 'boolean', default: true },
        'word-timestamps': { type: 'boolean', default: false },
        help: { type: 'boolean', short: 'h', default: false },
        version: { type: 'boolean', short: 'v', default: false }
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

  if (positionals.length > 1) {
    stderr(`${binName}: expected at most 1 <audio-file> argument, received ${positionals.length}\n\n${buildHelpText(binName, defaultModel, cliVersion)}`)
    return 1
  }

  const stdinSource = io.stdin !== undefined
    ? io.stdin
    : (process.stdin.isTTY ? null : process.stdin)
  const rawInputArg = positionals[0] ?? null
  const useStdin = rawInputArg === '-' || (rawInputArg === null && stdinSource !== null)

  if (!useStdin && rawInputArg === null) {
    stderr(`${binName}: expected exactly 1 <audio-file> argument or piped stdin\n\n${buildHelpText(binName, defaultModel, cliVersion)}`)
    return 1
  }
  if (useStdin && stdinSource === null) {
    stderr(`${binName}: "-" requires piped audio on stdin\n`)
    return 1
  }

  if (!useStdin && (rawInputArg.length === 0 || rawInputArg.includes('\0'))) {
    stderr(`${binName}: invalid audio file path\n`)
    return 1
  }

  const outputPath = values.output
  if (outputPath !== undefined && (outputPath.length === 0 || outputPath.includes('\0'))) {
    stderr(`${binName}: invalid --output file path\n`)
    return 1
  }

  const format = (values.format ?? 'txt').toLowerCase()
  if (format !== 'txt' && format !== 'srt' && format !== 'vtt' && format !== 'json') {
    stderr(`${binName}: unsupported --format "${values.format}" (expected txt, srt, vtt, or json)\n`)
    return 1
  }

  try {
    const audioInput = useStdin ? await readStdinBytes(stdinSource) : rawInputArg
    const res = await transcribeFn(audioInput, {
      model: values.model ?? defaultModel,
      language: values.language ?? null,
      task: values.task ?? 'transcribe',
      vad: values.vad,
      timestamps: values.timestamps,
      wordTimestamps: values['word-timestamps']
    })

    const formatted = typeof res === 'string'
      ? res
      : formatTranscription(res, format)

    if (outputPath !== undefined) {
      const resolvedOut = path.resolve(outputPath)
      await writeFile(resolvedOut, formatted)
    } else {
      stdout(formatted)
    }
    return 0
  } catch (err) {
    const codeSuffix = err instanceof MLXError && err.code ? ` [${err.code}]` : ''
    stderr(`${binName} error${codeSuffix}: ${err.message}\n`)
    return 1
  }
}
