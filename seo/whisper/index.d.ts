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
  WHISPER_LANGUAGES,
  resolveLanguageCode,
  bytesToUnicode,
  WhisperTokenizer,
  formatTimestamp,
  formatTxt,
  formatSrt,
  formatVtt,
  formatJson,
  formatTranscription,
  loadModel,
  compressionRatio,
  detectLanguage,
  transcribe,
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
