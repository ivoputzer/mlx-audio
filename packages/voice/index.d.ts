import type { SpeechSegment, VADStream } from 'mlx-vad'
import type { SynthesizeOptions, SynthesizeResult } from 'mlx-tts'

export declare const version: string
export declare const DEFAULT_VOICE_STT_MODEL: 'mlx-community/whisper-large-v3-turbo'
export declare const ERR_MLX_VOICE_NOT_IMPLEMENTED: 'ERR_MLX_VOICE_NOT_IMPLEMENTED'

export interface VoiceSessionOptions {
  sampleRate?: number
  sttModel?: string
  ttsModel?: string
  voice?: string
}

export declare class VoiceSession {
  readonly vad: VADStream
  readonly sampleRate: number
  readonly sttModel: string
  readonly ttsModel: string
  readonly voice: string
  readonly disposed: boolean
  constructor (options?: VoiceSessionOptions)
  pushAudio (chunk: Float32Array): SpeechSegment[]
  speak (text: string, options?: SynthesizeOptions): Promise<SynthesizeResult>
  dispose (): boolean
  [Symbol.dispose] (): void
}

/** Creates a disposable Apple Silicon duplex voice session backed by `mlx-vad`, `mlx-stt`, and `mlx-tts`. */
export declare function createVoiceSession (options?: VoiceSessionOptions): VoiceSession

export {
  runVoiceCli
} from './lib/cli.js'

export type {
  VoiceCliIo,
  RunVoiceCliConfig
} from './lib/cli.js'
