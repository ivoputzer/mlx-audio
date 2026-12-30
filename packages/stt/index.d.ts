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

export {
  sinusoids,
  normalizeWhisperConfig,
  sanitizeWhisperWeights,
  WhisperDecoderCache,
  MultiHeadCrossAttention,
  ResidualAttentionBlock,
  AudioEncoder,
  TextDecoder,
  Whisper,
  loadWhisper
} from './lib/whisper.js'

export type {
  WhisperConfigInput,
  WhisperConfig,
  CrossCacheSlot,
  WhisperAttentionOptions,
  TextDecoderForwardOptions,
  WhisperInitOptions,
  LoadWhisperOptions
} from './lib/whisper.js'
