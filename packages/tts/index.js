import { createRequire } from 'node:module'

export const { version } = createRequire(import.meta.url)('./package.json')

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
  clearPhonemizerCache,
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
  KOKORO_VOICES,
  stftTransform,
  istftSynthesis,
  normalizeKokoroConfig,
  CustomAlbert,
  KokoroTextEncoder,
  StyleAdaINResBlock,
  ProsodyPredictor,
  SineGen,
  SourceModuleHnNSF,
  ISTFTGenerator,
  KokoroDecoder,
  sanitizeKokoroWeights,
  loadVoice,
  blendVoices,
  KokoroModel,
  loadKokoro
} from './lib/kokoro.js'

export {
  VoicePrompt,
  TtsPipeline,
  isTtsModel,
  registerTtsModel,
  unregisterTtsModel,
  listTtsModelTypes,
  resolveTtsModelType,
  loadTtsModel,
  synthesizeStream,
  synthesizeKokoro,
  synthesize
} from './lib/synthesize.js'

export {
  runTtsCli
} from './lib/cli.js'
