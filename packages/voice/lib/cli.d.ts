import type { LoadAudioResult, SaveWavOptions } from 'mlx-audio'
import type {
  DuplexStreamResult,
  RunDuplexStreamOptions,
  VoiceOnTurnHandler,
  VoiceSession,
  VoiceSessionOptions
} from './session.js'

export interface VoiceCliIo {
  stdout?: (chunk: string) => void
  stderr?: (chunk: string) => void
  stdin?: (AsyncIterable<Uint8Array | Float32Array> & { isTTY?: boolean }) | null
}

export interface RunVoiceCliConfig {
  binName?: string
  version?: string
  onTurn?: VoiceOnTurnHandler
  sessionOptions?: Partial<VoiceSessionOptions>
  loadAudioImpl?: (input: string, options?: { sampleRate?: number; mono?: boolean }) => Promise<LoadAudioResult>
  saveWavImpl?: (filePath: string, samples: Float32Array, options?: SaveWavOptions) => Promise<void>
  createSessionImpl?: (options?: VoiceSessionOptions) => VoiceSession
  runDuplexStreamImpl?: (
    iterable: AsyncIterable<Float32Array | Uint8Array> | Iterable<Float32Array | Uint8Array>,
    options?: RunDuplexStreamOptions
  ) => Promise<DuplexStreamResult>
}

/** Executes the `mlx-voice` CLI and returns the POSIX exit code. */
export declare function runVoiceCli (
  argv?: readonly string[],
  io?: VoiceCliIo,
  config?: RunVoiceCliConfig
): Promise<number>
