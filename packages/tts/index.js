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
