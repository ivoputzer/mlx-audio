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

export {
  formatTimestamp,
  formatTxt,
  formatSrt,
  formatVtt,
  formatJson,
  formatTranscription
} from './lib/format.js'

export type {
  TranscriptionSegment,
  TranscriptionResult,
  TranscriptionOutputFormat,
  FormatTimestampOptions,
  FormatJsonOptions
} from './lib/format.js'

export {
  loadModel,
  compressionRatio,
  detectLanguage,
  transcribe
} from './lib/transcribe.js'

export type {
  LanguageDetectionResult,
  TranscribeOptions
} from './lib/transcribe.js'

export {
  runCli
} from './lib/cli.js'

export type {
  CliIo,
  RunCliConfig
} from './lib/cli.js'
