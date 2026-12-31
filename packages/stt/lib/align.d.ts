import type { MLXArray } from 'mlx-core'
import type { MoonshineTokenizer } from './moonshine.js'
import type { WhisperTokenizer } from './tokenizer.js'
import type { Whisper, WhisperConfigInput } from './whisper.js'

export declare const SECONDS_PER_WHISPER_FRAME: 0.02

export interface FlatMatrix2D {
  data: Float32Array | Float64Array
  rows: number
  cols: number
}

export interface DtwPath {
  textIndices: Int32Array
  timeIndices: Int32Array
}

export interface WordTimestamp {
  word: string
  start: number
  end: number
  probability: number
}

export interface TokenWordGroup {
  word: string
  tokens: number[]
  tokenIndices: number[]
  probability: number
}

export interface AlignCrossAttentionOptions {
  headWeights: Float32Array | Float64Array
  numHeads: number
  numTokens: number
  numFrames: number
  tokenizer: WhisperTokenizer | MoonshineTokenizer | { decode (ids: readonly number[]): string; isSpecialToken?: (id: number) => boolean }
  tokenIds: readonly number[]
  tokenProbs?: readonly number[] | null
  medfiltWidth?: number
  timeOffsetSec?: number
  frameDurationSec?: number
  maxDurationSec?: number | null
}

export interface ExtractWhisperWordsOptions {
  timeOffsetSec?: number
  startFrameOffset?: number
  numFrames?: number
  medfiltWidth?: number
  maxDurationSec?: number
}

/** Monotonic Dynamic Time Warping (DTW) path alignment over a `[numTokens, numFrames]` cost matrix. */
export declare function dtw (
  costMatrix: ReadonlyArray<readonly number[] | Float32Array | Float64Array> | FlatMatrix2D
): DtwPath

/** Reflect-padded 1D sliding median filter along the last (time-frame) axis. */
export declare function medianFilter (matrix: Float32Array | Float64Array, filterWidth?: number): Float32Array
export declare function medianFilter (
  matrix: FlatMatrix2D,
  filterWidth?: number
): { data: Float32Array; rows: number; cols: number }
export declare function medianFilter (
  matrix: ReadonlyArray<readonly number[] | Float32Array | Float64Array>,
  filterWidth?: number
): Float32Array[]

/** Resolves explicit `config.alignment_heads` or defaults to top-half decoder cross-attention heads. */
export declare function resolveAlignmentHeads (
  config: WhisperConfigInput
): ReadonlyArray<readonly [number, number]>

/** Groups subword BPE token IDs into whitespace-delimited words without splitting multi-byte UTF-8 sequences. */
export declare function splitTokensIntoWords (
  tokenizer: WhisperTokenizer | MoonshineTokenizer | { decode (ids: readonly number[]): string; isSpecialToken?: (id: number) => boolean },
  tokenIds: readonly number[],
  tokenProbs?: readonly number[] | null
): TokenWordGroup[]

/** Z-score normalizes, median-filters, and DTW-aligns cross-attention head weights into word timestamps. */
export declare function alignCrossAttentionWords (
  options: AlignCrossAttentionOptions
): WordTimestamp[]

/** Runs a teacher-forced cross-attention pass on `Whisper` and extracts DTW word-level timestamps. */
export declare function extractWhisperWordTimestamps (
  model: Whisper,
  xa: MLXArray,
  tokenizer: WhisperTokenizer,
  promptTokens: readonly number[],
  textTokens: readonly number[],
  tokenProbs?: readonly number[] | null,
  options?: ExtractWhisperWordsOptions
): WordTimestamp[]
