import type { MLXArray } from 'mlx-core'
import type { ExecFileImpl } from 'mlx-audio'
import type { VadOptions } from 'mlx-vad'
import type { TranscriptionOutputFormat, TranscriptionResult, TranscriptionSegment } from './format.js'
import type { LoadMoonshineOptions, Moonshine } from './moonshine.js'
import type { WhisperTokenizer } from './tokenizer.js'
import type { LoadWhisperOptions, Whisper } from './whisper.js'

export interface LanguageDetectionResult {
  language: string
  probability: number
  scores: Record<string, number>
}

export interface TranscribeOptions {
  /** Local directory or Hugging Face repo ID (`'mlx-community/whisper-large-v3-turbo'` default). */
  model?: string
  /** Pre-loaded reusable `Whisper`, `Moonshine`, or `SttPipeline` instance (caller retains ownership and disposal when supplied). */
  modelInstance?: Whisper | Moonshine | SttPipeline | null
  /** Options forwarded to `loadModel()` (`loadWhisper()` / `loadMoonshine()`) when `modelInstance` is not provided. */
  loadOptions?: LoadWhisperOptions & LoadMoonshineOptions
  /** Explicit language code or name (`'en'`, `'german'`, etc.), or `null` for automatic detection. */
  language?: string | null
  /** Whisper task: `'transcribe'` (default) or `'translate'` (to English). */
  task?: 'transcribe' | 'translate'
  /** Emit segment timestamps (`true` default). */
  timestamps?: boolean
  /** Populate `segment.words = [{ word, start, end, probability }]` via cross-attention DTW (`false` default). */
  wordTimestamps?: boolean
  /** Odd sliding median filter width for cross-attention DTW smoothing (`7` default). */
  medfiltWidth?: number
  /** Pre-segment speech and skip silence via `mlx-vad` (`true` default). */
  vad?: boolean
  /** Custom `mlx-vad` thresholds forwarded to `chunkAudioForStt()`. */
  vadOptions?: VadOptions
  /** Decoding temperature schedule (`[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]` default) or single temperature. */
  temperatures?: number | readonly number[]
  /** Maximum zlib UTF-8 compression ratio before retrying higher temperature (`2.4` default, or `null` to disable). */
  compressionRatioThreshold?: number | null
  /** Minimum mean token log-probability before retrying higher temperature (`-1.0` default, or `null` to disable). */
  logprobThreshold?: number | null
  /** Silence early-exit `no_speech_prob` threshold (`0.6` default, or `null` to disable). */
  noSpeechThreshold?: number | null
  /** Maximum generated tokens per window (`224` default). */
  maxTokens?: number
  /** Moonshine hallucination-safe token budget per second of audio (`7` default). */
  maxTokensPerSec?: number
  /** Optional conditioning prompt text prepended via `<|startofprev|>`. */
  initialPrompt?: string | null
  /** Optional formatted string output (`'txt' | 'srt' | 'vtt' | 'json'`), or `null` for structured object. */
  format?: TranscriptionOutputFormat | null
  /** Optional `AbortSignal` cancelling `loadAudio()` and active GPU `evalAsync()` decoding. */
  signal?: AbortSignal | null
  /** Injectable `execFile` override forwarded to `mlx-audio` `loadAudio()`. */
  execFileImpl?: ExecFileImpl
}

export declare class SttPipeline<M extends Whisper | Moonshine = Whisper | Moonshine> {
  readonly model: M
  readonly modelType: 'whisper' | 'moonshine'
  readonly disposed: boolean
  constructor (model: M)
  transcribe (
    audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
    options: Omit<TranscribeOptions, 'model' | 'modelInstance'> & { format: TranscriptionOutputFormat }
  ): Promise<string>
  transcribe (
    audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
    options?: Omit<TranscribeOptions, 'model' | 'modelInstance'>
  ): Promise<TranscriptionResult>
  transcribeStream (
    audioOrIterable:
      | string
      | Float32Array
      | Uint8Array
      | ArrayBuffer
      | ArrayBufferView
      | AsyncIterable<Float32Array | Uint8Array>
      | Iterable<Float32Array | Uint8Array>,
    options?: Omit<TranscribeOptions, 'model' | 'modelInstance' | 'format'>
  ): AsyncGenerator<TranscriptionSegment, void, unknown>
  dispose (): boolean
  [Symbol.dispose] (): void
  [Symbol.asyncDispose] (): Promise<void>
}

/** Auto-dispatches `config.json` `model_type` (`"moonshine"` -> `loadMoonshine`, default `"whisper"` -> `loadWhisper`). */
export declare function loadModel (
  repoOrPath: string,
  options?: LoadWhisperOptions & LoadMoonshineOptions
): Promise<Whisper | Moonshine>

/** Loads a reusable `SttPipeline` (`using` / `await using` compatible) wrapping Whisper or Moonshine. */
export declare function loadSttModel (
  repoOrPath?: string,
  options?: LoadWhisperOptions & LoadMoonshineOptions
): Promise<SttPipeline>

/** Computes the UTF-8 zlib compression ratio (`rawBytes / deflatedBytes`) used by Whisper hallucination guards. */
export declare function compressionRatio (text: string): number

/** Detects spoken language probabilities from the first 30 s of audio or Mel features. */
export declare function detectLanguage (
  model: Whisper,
  melOrAudio: Float32Array | MLXArray,
  tokenizer?: WhisperTokenizer
): LanguageDetectionResult

/** Transcribes an audio file path, WAV buffer, or `Float32Array` waveform on Apple Silicon Metal GPU. */
export declare function transcribe (
  audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
  options: TranscribeOptions & { format: TranscriptionOutputFormat }
): Promise<string>
export declare function transcribe (
  audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: TranscribeOptions
): Promise<TranscriptionResult>
export declare function transcribe (
  audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: TranscribeOptions
): Promise<TranscriptionResult | string>

/** Streams progressive `TranscriptionSegment`s from a file, audio buffer, or live `AsyncIterable` of PCM chunks. */
export declare function transcribeStream (
  audioOrIterable:
    | string
    | Float32Array
    | Uint8Array
    | ArrayBuffer
    | ArrayBufferView
    | AsyncIterable<Float32Array | Uint8Array>
    | Iterable<Float32Array | Uint8Array>,
  options?: TranscribeOptions
): AsyncGenerator<TranscriptionSegment, void, unknown>
