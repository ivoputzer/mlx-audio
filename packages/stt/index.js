import { createRequire } from 'node:module'

export const { version } = createRequire(import.meta.url)('./package.json')

export {
  WHISPER_LANGUAGES,
  resolveLanguageCode,
  bytesToUnicode,
  clearWhisperTokenizerCache,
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

export {
  SECONDS_PER_WHISPER_FRAME,
  dtw,
  medianFilter,
  resolveAlignmentHeads,
  splitTokensIntoWords,
  alignCrossAttentionWords,
  extractWhisperWordTimestamps
} from './lib/align.js'

export {
  formatTimestamp,
  formatTxt,
  formatSrt,
  formatVtt,
  formatJson,
  formatTranscription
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

export {
  runCli
} from './lib/cli.js'
