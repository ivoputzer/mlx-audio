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
