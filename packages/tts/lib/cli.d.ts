import type { KokoroModel } from './kokoro.js'
import type { TtsPipeline } from './synthesize.js'

export interface TtsCliIo {
  stdout?: (chunk: string) => void
  stderr?: (chunk: string) => void
  stdin?: string | AsyncIterable<string | Uint8Array> | null
  playAudio?: (samples: Float32Array, options?: Record<string, unknown>) => Promise<void>
}

export interface RunTtsCliConfig {
  binName?: string
  version?: string
  defaultModel?: string
  modelInstance?: KokoroModel | TtsPipeline | null
}

/** Executes the `mlx-tts` / `mlx-kokoro` / `mlx-say` / `metal-tts` CLI and returns the POSIX exit code. */
export declare function runTtsCli (
  argv?: readonly string[],
  io?: TtsCliIo,
  config?: RunTtsCliConfig
): Promise<number>
