export interface VoiceCliIo {
  stdout?: (chunk: string) => void
  stderr?: (chunk: string) => void
}

export interface RunVoiceCliConfig {
  binName?: string
}

/** Executes the `mlx-voice` CLI and returns the POSIX exit code. */
export declare function runVoiceCli (
  argv?: readonly string[],
  io?: VoiceCliIo,
  config?: RunVoiceCliConfig
): Promise<number>
