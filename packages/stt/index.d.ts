export declare const version: string

export {
  WHISPER_LANGUAGES,
  resolveLanguageCode,
  bytesToUnicode,
  clearWhisperTokenizerCache,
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
  TextDecoderCrossAttentionResult,
  WhisperInitOptions,
  LoadWhisperOptions
} from './lib/whisper.js'

export {
  MOONSHINE_SAMPLE_RATE,
  MIN_MOONSHINE_SAMPLES,
  DEFAULT_MOONSHINE_MODEL,
  normalizeMoonshineConfig,
  sanitizeMoonshineWeights,
  MoonshineTokenizer,
  MoonshineDecoderCache,
  AudioPreprocessor,
  MoonshineAttention,
  MoonshineMLP,
  MoonshineEncoderLayer,
  MoonshineDecoderLayer,
  MoonshineEncoder,
  MoonshineDecoder,
  Moonshine,
  loadMoonshine,
  isAudioChunkStream,
  streamSpeechWindowsFromChunks,
  transcribeMoonshineStream,
  transcribeMoonshine
} from './lib/moonshine.js'

export type {
  MoonshineActivation,
  MoonshineNormType,
  MoonshineConfigInput,
  MoonshineConfig,
  MoonshineTokenizerInit,
  MoonshineTokenizerEncodeOptions,
  MoonshineTokenizerDecodeOptions,
  AudioPreprocessorOptions,
  MoonshineAttentionInitOptions,
  MoonshineAttentionCallOptions,
  MoonshineMLPInitOptions,
  MoonshineDecoderForwardOptions,
  MoonshineInitOptions,
  LoadMoonshineOptions,
  TranscribeMoonshineOptions
} from './lib/moonshine.js'

export {
  SECONDS_PER_WHISPER_FRAME,
  dtw,
  medianFilter,
  resolveAlignmentHeads,
  splitTokensIntoWords,
  alignCrossAttentionWords,
  extractWhisperWordTimestamps
} from './lib/align.js'

export type {
  FlatMatrix2D,
  DtwPath,
  WordTimestamp,
  TokenWordGroup,
  AlignCrossAttentionOptions,
  ExtractWhisperWordsOptions
} from './lib/align.js'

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
  FormatSubtitleOptions,
  FormatJsonOptions
} from './lib/format.js'

export {
  SttPipeline,
  loadModel,
  loadSttModel,
  compressionRatio,
  detectLanguage,
  transcribe,
  transcribeStream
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
