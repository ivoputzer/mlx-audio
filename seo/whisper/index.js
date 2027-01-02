import { createRequire } from 'node:module'

export const { version } = createRequire(import.meta.url)('./package.json')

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

export {
  SECONDS_PER_WHISPER_FRAME,
  dtw,
  medianFilter,
  resolveAlignmentHeads,
  splitTokensIntoWords,
  alignCrossAttentionWords,
  extractWhisperWordTimestamps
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
