export const version = '0.1.0'

export {
  decodeWav,
  loadWav,
  encodeWav,
  saveWav
} from './lib/wav.js'

export {
  toMono,
  padOrTrim,
  rmsDb,
  peakNormalize,
  resample
} from './lib/dsp.js'

export {
  melFilters,
  logMelSpectrogram,
  clearMelFilterCache
} from './lib/mel.js'

export {
  loadAudio,
  playAudio
} from './lib/macos.js'
