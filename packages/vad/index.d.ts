import type { SileroVAD } from './lib/silero.js'

export declare const version: string

export {
  SILERO_SUPPORTED_SAMPLE_RATES,
  normalizeSileroConfig,
  sanitizeSileroWeights,
  SileroStftFrontend,
  SileroEncoderBlock,
  SileroLSTMCell,
  SileroVAD,
  loadSileroVad
} from './lib/silero.js'

export type {
  SileroSampleRate,
  SileroConfigInput,
  SileroConfig,
  SileroLstmState,
  SileroPredictBatchOptions,
  SanitizeSileroWeightsOptions,
  LoadSileroVadOptions
} from './lib/silero.js'

export interface VadOptions {
  /** Optional stateful neural `SileroVAD` model instance (`null` default uses zero-weight Metal spectral + RMS VAD). */
  model?: SileroVAD | null
  /** Neural speech onset probability threshold in `(0, 1)` when `model` is supplied (`0.5` default). */
  threshold?: number
  /** Neural speech sustain/offset probability threshold in `[0, threshold]` when `model` is supplied (`threshold - 0.15` default). */
  negThreshold?: number
  /** Audio sample rate in Hz (`16000` default; must match `model.sampleRate` when `model` is supplied). */
  sampleRate?: number
  /** Analysis frame duration in milliseconds (`20` default). */
  frameMs?: number
  /** Speech onset RMS energy threshold in dBFS (`-42` default). */
  energyThresholdDb?: number
  /** Minimum fraction `[0, 1]` of non-DC spectral power within `100–4000 Hz` (`0.35` default). */
  speechBandRatio?: number
  /** Minimum active speech duration in milliseconds to retain (`200` default). */
  minSpeechMs?: number
  /** Minimum trailing silence in milliseconds required to close a speech segment (`250` default). */
  minSilenceMs?: number
  /** Symmetric pre/post boundary padding in milliseconds (`120` default). */
  speechPadMs?: number
}

export interface SpeechSegment {
  /** Inclusive start sample index. */
  startSample: number
  /** Exclusive end sample index. */
  endSample: number
  /** Segment start timestamp in seconds. */
  startSec: number
  /** Segment end timestamp in seconds. */
  endSec: number
}

export interface ChunkAudioForSttOptions extends VadOptions {
  /** Maximum STT window duration in seconds (`30` default — Whisper context window). */
  maxChunkSec?: number
  /** Minimum target split chunk duration in seconds (`1.0` default). */
  minChunkSec?: number
}

export interface SttAudioChunk extends SpeechSegment {
  /** Sliced `Float32Array` waveform for this STT window. */
  samples: Float32Array
  /** Window duration in seconds (`endSec - startSec`). */
  durationSec: number
}

/**
 * Detects voiced speech spans on Apple Silicon Metal GPU by combining frame RMS energy (dBFS),
 * `100–4000 Hz` speech-band spectral energy ratio (`rfftMagnitude`), hysteresis, silence bridging, and padding.
 */
export declare function detectSpeechSegments (
  samples: Float32Array,
  options?: VadOptions
): SpeechSegment[]

/**
 * Segments long audio into bounded Whisper-ready windows (`<= maxChunkSec`, default `30 s`),
 * coalescing adjacent speech islands and splitting continuous speech at local minimum-energy valleys.
 */
export declare function chunkAudioForStt (
  samples: Float32Array,
  options?: ChunkAudioForSttOptions
): SttAudioChunk[]

/**
 * Push-based streaming Voice Activity Detector emitting completed `SpeechSegment`s with global sample/time offsets.
 */
export declare class VADStream {
  readonly model: SileroVAD | null
  readonly isSpeaking: boolean
  readonly sampleRate: number
  readonly frameSamples: number
  readonly totalSamplesProcessed: number
  readonly disposed: boolean
  constructor (options?: VadOptions)
  process (chunk: Float32Array): SpeechSegment[]
  flush (): SpeechSegment[]
  reset (): this
  dispose (): boolean
  [Symbol.dispose] (): void
  [Symbol.asyncDispose] (): Promise<void>
}
