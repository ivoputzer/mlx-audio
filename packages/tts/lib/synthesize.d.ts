import type { ChildProcess } from 'node:child_process'
import type { FloatingDTypeName } from 'mlx-core'
import type { KokoroModel, LoadKokoroOptions, VoiceInput } from './kokoro.js'

export interface SynthesizeChunkMeta {
  index: number
  text: string
  phonemes: string
  samples: number
  duration: number
}

export interface SynthesizeStreamChunk {
  index: number
  text: string
  phonemes: string
  audio: Float32Array
  samples: Float32Array
  sampleRate: number
  duration: number
}

export interface SynthesizeOptions {
  model?: string
  modelInstance?: KokoroModel | TtsPipeline | null
  voice?: VoiceInput
  speed?: number
  seed?: number
  phonemes?: boolean
  lexicon?: Record<string, string> | null
  maxPhonemes?: number
  outputPath?: string | null
  play?: boolean
  signal?: AbortSignal
  playAudioImpl?: (samples: Float32Array, options?: Record<string, unknown>) => Promise<void>
  spawnImpl?: (...args: unknown[]) => ChildProcess
  revision?: string
  cacheDir?: string | null
  voiceDir?: string | null
  voicePath?: string | null
  dtype?: FloatingDTypeName
}

export interface SynthesizeResult {
  audio: Float32Array
  samples: Float32Array
  sampleRate: number
  duration: number
  phonemes: string
  voice: string
  chunks: SynthesizeChunkMeta[]
}

export interface LoadTtsModelOptions extends LoadKokoroOptions {
  voice?: string
}

export declare class TtsPipeline {
  readonly model: KokoroModel
  readonly sampleRate: number
  readonly defaultVoice: string
  readonly disposed: boolean
  constructor (model: KokoroModel, options?: { defaultVoice?: string })
  synthesize (text: string, options?: Omit<SynthesizeOptions, 'model' | 'modelInstance'>): Promise<SynthesizeResult>
  stream (
    text: string,
    options?: Omit<SynthesizeOptions, 'model' | 'modelInstance' | 'outputPath' | 'play'>
  ): AsyncGenerator<SynthesizeStreamChunk, void, unknown>
  dispose (): boolean
  [Symbol.dispose] (): void
}

export declare function loadTtsModel (
  modelPathOrId?: string,
  options?: LoadTtsModelOptions
): Promise<TtsPipeline>

export declare function synthesizeStream (
  text: string,
  options?: SynthesizeOptions
): AsyncGenerator<SynthesizeStreamChunk, void, unknown>

export declare function synthesizeKokoro (
  text: string,
  options?: SynthesizeOptions
): Promise<SynthesizeResult>

export declare function synthesize (
  text: string,
  options?: SynthesizeOptions
): Promise<SynthesizeResult>
