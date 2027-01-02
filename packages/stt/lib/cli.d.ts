import type { TranscribeOptions } from './transcribe.js'
import type { TranscriptionResult, TranscriptionSegment } from './format.js'

export interface CliIo {
  stdout?: (chunk: string) => void
  stderr?: (chunk: string) => void
  stdin?: AsyncIterable<Uint8Array | string> | null
  writeFile?: (filePath: string, content: string) => Promise<void>
}

export interface RunCliConfig {
  binName?: string
  version?: string
  defaultModel?: string
  transcribeImpl?: (
    audioOrPath: string | Uint8Array,
    options?: TranscribeOptions
  ) => Promise<TranscriptionResult | string>
  transcribeStreamImpl?: (
    audioOrPath: string | Uint8Array,
    options?: TranscribeOptions
  ) => AsyncIterable<TranscriptionSegment>
}

/** Executes the `mlx-stt` / `mlx-whisper` / `mlx-moonshine` / `mlx-transcribe` / `metal-stt` CLI and returns the POSIX exit code. */
export declare function runCli (
  argv?: readonly string[],
  io?: CliIo,
  config?: RunCliConfig
): Promise<number>
