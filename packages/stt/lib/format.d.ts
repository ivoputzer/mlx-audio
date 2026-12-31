import type { WordTimestamp } from './align.js'

export interface TranscriptionSegment {
  id: number
  start: number
  end: number
  text: string
  tokens: number[]
  avgLogprob: number
  noSpeechProb: number
  words?: WordTimestamp[]
}

export interface TranscriptionResult {
  text: string
  language: string
  duration: number
  segments: TranscriptionSegment[]
}

export type TranscriptionOutputFormat = 'txt' | 'srt' | 'vtt' | 'json'

export interface FormatTimestampOptions {
  /** Millisecond separator (`','` default for SRT; `'.'` for WebVTT). */
  separator?: string
}

export interface FormatSubtitleOptions {
  /** Include word-level timestamps/highlights when `segment.words` is present (`true` default). */
  wordTimestamps?: boolean
  /** Emit one subtitle cue per individual word instead of inline karaoke highlights (`false` default). */
  wordLevel?: boolean
}

export interface FormatJsonOptions {
  /** JSON indentation spaces (`2` default). */
  indent?: number
}

/** Formats a timestamp in seconds into `HH:MM:SS,mmm` (SRT) or `HH:MM:SS.mmm` (WebVTT). */
export declare function formatTimestamp (seconds: number, options?: FormatTimestampOptions): string

/** Formats a `TranscriptionResult` into plain newline-delimited text. */
export declare function formatTxt (result: TranscriptionResult): string

/** Formats a `TranscriptionResult` into SubRip (`.srt`) subtitle cues (with optional word highlights). */
export declare function formatSrt (result: TranscriptionResult, options?: FormatSubtitleOptions): string

/** Formats a `TranscriptionResult` into WebVTT (`.vtt`) subtitle cues (with optional word timestamps). */
export declare function formatVtt (result: TranscriptionResult, options?: FormatSubtitleOptions): string

/** Formats a `TranscriptionResult` into pretty-printed JSON. */
export declare function formatJson (result: TranscriptionResult, options?: FormatJsonOptions): string

/** Dispatches a `TranscriptionResult` to `'txt'`, `'srt'`, `'vtt'`, or `'json'`. */
export declare function formatTranscription (
  result: TranscriptionResult,
  format: TranscriptionOutputFormat,
  options?: FormatSubtitleOptions & FormatJsonOptions
): string
