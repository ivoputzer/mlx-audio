export interface TtsCliIo {
  stdout?: (chunk: string) => void
  stderr?: (chunk: string) => void
}

export interface RunTtsCliConfig {
  binName?: string
  defaultModel?: string
}

/** Executes the `mlx-tts` / `mlx-kokoro` / `mlx-say` / `metal-tts` CLI and returns the POSIX exit code. */
export declare function runTtsCli (
  argv?: readonly string[],
  io?: TtsCliIo,
  config?: RunTtsCliConfig
): Promise<number>
