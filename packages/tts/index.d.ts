export declare const version: string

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
