export declare const version: string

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

export type {
  ResBlockActivation,
  LayoutCallOptions,
  WeightNormConv1dOptions,
  WeightNormConvTranspose1dOptions,
  AdaIN1dOptions,
  AdaLayerNormOptions,
  Snake1dOptions,
  AdaINResBlock1dOptions,
  LSTMOptions,
  LSTMStateResult,
  LSTMCallOptions,
  BiLSTMOptions,
  BiLSTMStateResult,
  BiLSTMCallOptions
} from './lib/layers.js'

export {
  KOKORO_PAD_TOKEN_ID,
  MAX_KOKORO_PHONEMES,
  KOKORO_DEFAULT_VOCAB,
  KOKORO_DEFAULT_N_TOKEN,
  KokoroTokenizer
} from './lib/tokenizer.js'

export type {
  KokoroTokenizerOptions,
  KokoroEncodeOptions,
  KokoroDecodeOptions,
  KokoroPretrainedConfig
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

export type {
  PhonemizeOptions,
  SplitTextOptions,
  PhonemeTextChunk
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

export type {
  StftOptions,
  StftPolarPair,
  KokoroPlbertConfig,
  KokoroIstftNetConfig,
  NormalizedKokoroConfig,
  LoadVoiceOptions,
  VoiceInput,
  KokoroModelOptions,
  KokoroForwardOptions,
  SynthesizePhonemesOptions,
  LoadKokoroOptions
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

export type {
  VoiceEmbeddingTree,
  VoicePromptInit,
  TtsVoiceSpec,
  TtsTextChunk,
  TtsTextInput,
  TtsModelLike,
  TtsModelLoader,
  SynthesizeChunkMeta,
  SynthesizeStreamChunk,
  SynthesizeOptions,
  SynthesizeResult,
  LoadTtsModelOptions
} from './lib/synthesize.js'

export {
  runTtsCli
} from './lib/cli.js'

export type {
  TtsCliIo,
  RunTtsCliConfig
} from './lib/cli.js'
