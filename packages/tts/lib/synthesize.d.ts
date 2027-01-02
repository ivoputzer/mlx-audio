import type { ChildProcess } from 'node:child_process'
import type { FloatingDTypeName, MLXArray } from 'mlx-core'

export type VoiceEmbeddingTree =
  | MLXArray
  | readonly MLXArray[]
  | Record<string, MLXArray>
  | null

export interface VoicePromptInit {
  modelType?: string
  voice?: string
  refText?: string | null
  sampleRate?: number | null
  embedding?: VoiceEmbeddingTree
  metadata?: Record<string, unknown> | null
}

export declare class VoicePrompt {
  readonly modelType: string
  readonly voice: string
  readonly refText: string | null
  readonly sampleRate: number | null
  readonly metadata: Readonly<Record<string, unknown>>
  readonly embedding: VoiceEmbeddingTree
  readonly disposed: boolean
  constructor (init?: VoicePromptInit)
  dispose (): boolean
  [Symbol.dispose] (): void
  [Symbol.asyncDispose] (): Promise<void>
}

export type TtsVoiceSpec =
  | string
  | Float32Array
  | Float16Array
  | MLXArray
  | Record<string, number>
  | VoicePrompt

export interface TtsTextChunk {
  text: string
  phonemes?: string
}

export type TtsTextInput = string | Iterable<string> | AsyncIterable<string>

export interface TtsModelLike {
  readonly sampleRate: number
  readonly defaultVoice?: string
  readonly disposed?: boolean
  splitText?: (text: string, options?: Record<string, unknown>) => TtsTextChunk[]
  synthesizeChunk?: (
    chunk: TtsTextChunk,
    options?: Record<string, unknown>
  ) => Promise<{ audio: Float32Array; phonemes?: string }>
  synthesizePhonemes?: (phonemes: string, options?: Record<string, unknown>) => Promise<Float32Array>
  encodeVoicePrompt?: (voiceOrOptions?: unknown, options?: Record<string, unknown>) => Promise<VoicePrompt> | VoicePrompt
  dispose?: () => boolean | void
}

export type TtsModelLoader = (
  repoOrPath: string,
  options?: Record<string, unknown>
) => Promise<TtsModelLike> | TtsModelLike

export declare function isTtsModel (candidate: unknown): candidate is TtsModelLike
export declare function registerTtsModel (modelType: string, loader: TtsModelLoader): void
export declare function unregisterTtsModel (modelType: string): boolean
export declare function listTtsModelTypes (): string[]
export declare function resolveTtsModelType (
  repoOrPath: string,
  options?: { modelType?: string | null; revision?: string; cacheDir?: string | null }
): string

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
  modelType?: string | null
  modelInstance?: TtsModelLike | TtsPipeline | null
  voice?: TtsVoiceSpec
  refAudio?: string | Float32Array | Float16Array | Uint8Array | null
  refText?: string | null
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

export interface LoadTtsModelOptions {
  modelType?: string | null
  voice?: string | VoicePrompt
  revision?: string
  cacheDir?: string | null
  voiceDir?: string | null
  voicePath?: string | null
  dtype?: FloatingDTypeName
  strict?: boolean
  quantization?: Record<string, unknown> | ((modulePath: string, target: unknown) => Record<string, unknown> | null | undefined) | null
  foldWeightNorm?: boolean
}

export declare class TtsPipeline<M extends TtsModelLike = TtsModelLike> {
  readonly model: M
  readonly sampleRate: number
  readonly defaultVoice: string | VoicePrompt
  readonly disposed: boolean
  constructor (model: M, options?: { defaultVoice?: string | VoicePrompt })
  encodeVoicePrompt (voiceOrOptions?: unknown, options?: Record<string, unknown>): Promise<VoicePrompt>
  synthesize (text: string, options?: Omit<SynthesizeOptions, 'model' | 'modelInstance'>): Promise<SynthesizeResult>
  stream (
    input: TtsTextInput,
    options?: Omit<SynthesizeOptions, 'model' | 'modelInstance' | 'outputPath' | 'play'>
  ): AsyncGenerator<SynthesizeStreamChunk, void, unknown>
  dispose (): boolean
  [Symbol.dispose] (): void
  [Symbol.asyncDispose] (): Promise<void>
}

export declare function loadTtsModel (
  modelPathOrId?: string,
  options?: LoadTtsModelOptions
): Promise<TtsPipeline>

export declare function synthesizeStream (
  input: TtsTextInput,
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
