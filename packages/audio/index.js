import { createRequire } from 'node:module'

export const { version } = createRequire(import.meta.url)('./package.json')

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
