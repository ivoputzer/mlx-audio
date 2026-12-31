import { createRequire } from 'node:module'

export const { version } = createRequire(import.meta.url)('./package.json')

export {
  detectSpeechSegments,
  chunkAudioForStt,
  VADStream
} from './lib/vad.js'

export {
  SILERO_SUPPORTED_SAMPLE_RATES,
  normalizeSileroConfig,
  sanitizeSileroWeights,
  SileroStftFrontend,
  SileroEncoderBlock,
  SileroLSTMCell,
  SileroVAD,
  loadSileroVad
} from './lib/silero.js'
