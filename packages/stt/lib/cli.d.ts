import type { TranscribeOptions } from './transcribe.js'
import type { TranscriptionResult } from './format.js'

export interface CliIo {
  stdout?: (chunk: string) => void
  stderr?: (chunk: string) => void
  writeFile?: (filePath: string, content: string) => Promise<void>
}

export interface RunCliConfig {
  binName?: string
  defaultModel?: string
  transcribeImpl?: (
    audioOrPath: string,
    options?: TranscribeOptions
  ) => Promise<TranscriptionResult | string>
}

/** Executes the `mlx-stt` / `mlx-whisper` / `mlx-moonshine` / `mlx-transcribe` / `metal-stt` CLI and returns the POSIX exit code. */
export declare function runCli (
  argv?: readonly string[],
  io?: CliIo,
  config?: RunCliConfig
): Promise<number>
