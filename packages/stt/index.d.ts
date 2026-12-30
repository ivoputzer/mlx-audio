export declare const version: string

export {
  WHISPER_LANGUAGES,
  resolveLanguageCode,
  bytesToUnicode,
  WhisperTokenizer
} from './lib/tokenizer.js'

export type {
  BytesToUnicodeMap,
  WhisperTokenizerConfig,
  AddedTokenSpec,
  WhisperTokenizerInit,
  SotSequenceOptions,
  TokenizerEncodeOptions,
  TokenizerDecodeOptions,
  TimestampSpan,
  DecodedTimestampResult,
  DecodeWithTimestampsOptions
} from './lib/tokenizer.js'
