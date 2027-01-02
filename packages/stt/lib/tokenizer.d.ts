export declare const WHISPER_LANGUAGES: Readonly<Record<string, string>>

export interface BytesToUnicodeMap {
  byteToChar: string[]
  charToByte: Map<string, number>
}

export interface WhisperTokenizerConfig {
  n_vocab?: number
  vocab_size?: number
  isMultilingual?: boolean
  [key: string]: unknown
}

export interface AddedTokenSpec {
  id: number
  content: string
  special?: boolean
}

export interface WhisperTokenizerInit {
  vocab?: Record<string, number> | null
  merges?: ReadonlyArray<string | readonly [string, string]> | null
  addedTokens?: readonly AddedTokenSpec[] | null
  config?: WhisperTokenizerConfig
}

export interface SotSequenceOptions {
  language?: string | null
  task?: 'transcribe' | 'translate'
  timestamps?: boolean
}

export interface TokenizerEncodeOptions {
  allowSpecial?: boolean
}

export interface TokenizerDecodeOptions {
  skipSpecialTokens?: boolean
}

export interface TimestampSpan {
  start: number
  end: number
  text: string
  tokens: number[]
}

export interface DecodedTimestampResult {
  text: string
  segments: TimestampSpan[]
}

export interface DecodeWithTimestampsOptions {
  timeOffset?: number
  windowDuration?: number
}

/** Normalizes a language code (`'en'`) or English language name (`'english'`) to its canonical Whisper code. */
export declare function resolveLanguageCode (language: string): string

/** Returns the bijective GPT-2 byte (`0..255`) <-> Unicode character lookup tables. */
export declare function bytesToUnicode (): BytesToUnicodeMap

/** Releases cached built-in GPT-2 / multilingual Whisper BPE merge tables from memory. */
export declare function clearWhisperTokenizerCache (): void

/**
 * Zero-dependency Whisper GPT-2 byte-level BPE & timestamp tokenizer supporting Hugging Face `tokenizer.json`,
 * `vocab.json` + `merges.txt`, and `mlx-community/whisper-*` fallback checkpoints.
 */
export declare class WhisperTokenizer {
  readonly eot: number
  readonly sot: number
  readonly translate: number
  readonly transcribe: number
  readonly sotLm: number
  readonly sotPrev: number
  readonly noSpeech: number
  readonly noTimestamps: number
  readonly timestampBegin: number
  readonly timestampEnd: number
  readonly languageTokens: Map<string, number>
  readonly isMultilingual: boolean
  readonly vocabSize: number

  constructor (init?: WhisperTokenizerInit)
  static fromPretrained (modelDir?: string | null, config?: WhisperTokenizerConfig): WhisperTokenizer

  getLanguageToken (language: string): number
  isTimestampToken (tokenId: number): boolean
  isSpecialToken (tokenId: number): boolean
  tokenToTimestamp (tokenId: number): number
  timestampToToken (seconds: number): number
  sotSequence (options?: SotSequenceOptions): number[]
  encode (text: string, options?: TokenizerEncodeOptions): number[]
  decode (tokenIds: readonly number[] | Int32Array | Uint32Array, options?: TokenizerDecodeOptions): string
  decodeWithTimestamps (
    tokenIds: readonly number[] | Int32Array | Uint32Array,
    options?: DecodeWithTimestampsOptions
  ): DecodedTimestampResult
}
