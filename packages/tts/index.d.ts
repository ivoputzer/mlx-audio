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
  DEFAULT_KOKORO_MODEL,
  DEFAULT_KOKORO_VOICE,
  KOKORO_SAMPLE_RATE,
  ERR_MLX_TTS_NOT_IMPLEMENTED,
  loadKokoro,
  synthesizeKokoro,
  synthesize
} from './lib/kokoro.js'

export type {
  LoadKokoroOptions,
  KokoroModel,
  SynthesizeOptions,
  SynthesizeResult
} from './lib/kokoro.js'

export {
  runTtsCli
} from './lib/cli.js'

export type {
  TtsCliIo,
  RunTtsCliConfig
} from './lib/cli.js'
