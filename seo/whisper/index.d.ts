export declare const version: string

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
} from 'mlx-stt/whisper'

export type {
  WhisperConfigInput,
  WhisperConfig,
  CrossCacheSlot,
  WhisperAttentionOptions,
  TextDecoderForwardOptions,
  WhisperInitOptions,
  LoadWhisperOptions
} from 'mlx-stt/whisper'

export {
  SECONDS_PER_WHISPER_FRAME,
  dtw,
  medianFilter,
  resolveAlignmentHeads,
  splitTokensIntoWords,
  alignCrossAttentionWords,
  extractWhisperWordTimestamps
} from 'mlx-stt/align'

export type {
  FlatMatrix2D,
  DtwPath,
  WordTimestamp,
  TokenWordGroup,
  AlignCrossAttentionOptions,
  ExtractWhisperWordsOptions
} from 'mlx-stt/align'

export {
  WHISPER_LANGUAGES,
  resolveLanguageCode,
  bytesToUnicode,
  clearWhisperTokenizerCache,
  WhisperTokenizer,
  formatTimestamp,
  formatTxt,
  formatSrt,
  formatVtt,
  formatJson,
  formatTranscription,
  SttPipeline,
  loadModel,
  loadSttModel,
  compressionRatio,
  detectLanguage,
  transcribe,
  transcribeStream,
  runCli
} from 'mlx-stt'

export type {
  TranscriptionSegment,
  TranscriptionResult,
  TranscriptionOutputFormat,
  FormatTimestampOptions,
  FormatJsonOptions,
  LanguageDetectionResult,
  TranscribeOptions,
  CliIo,
  RunCliConfig
} from 'mlx-stt'
