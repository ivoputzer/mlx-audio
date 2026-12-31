export const version = '0.1.0'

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
