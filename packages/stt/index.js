export const version = '0.1.0'

export {
  WHISPER_LANGUAGES,
  resolveLanguageCode,
  bytesToUnicode,
  WhisperTokenizer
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

export {
  formatTimestamp,
  formatTxt,
  formatSrt,
  formatVtt,
  formatJson,
  formatTranscription
} from './lib/format.js'

export {
  loadModel,
  compressionRatio,
  detectLanguage,
  transcribe
} from './lib/transcribe.js'

export {
  runCli
} from './lib/cli.js'
