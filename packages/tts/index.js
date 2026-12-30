export const version = '0.0.0-draft.1'

export {
  WeightNormConv1d,
  WeightNormConvTranspose1d,
  AdaIN1d,
  AdaLayerNorm,
  Snake1d,
  AdaINResBlock1d,
  LSTM,
  BiLSTM
} from './lib/layers.js'

export {
  KOKORO_PAD_TOKEN_ID,
  MAX_KOKORO_PHONEMES,
  KOKORO_DEFAULT_VOCAB,
  KOKORO_DEFAULT_N_TOKEN,
  KokoroTokenizer
} from './lib/tokenizer.js'

export {
  ENGLISH_LEXICON,
  numberToWords,
  normalizeText,
  phonemizeWordByRules,
  phonemize,
  splitTextIntoChunks
} from './lib/phonemize.js'

export {
  DEFAULT_KOKORO_MODEL,
  DEFAULT_KOKORO_VOICE,
  KOKORO_SAMPLE_RATE,
  ERR_MLX_TTS_NOT_IMPLEMENTED,
  loadKokoro,
  synthesizeKokoro,
  synthesize
} from './lib/kokoro.js'

export {
  runTtsCli
} from './lib/cli.js'
