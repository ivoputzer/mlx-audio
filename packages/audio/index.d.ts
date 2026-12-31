export declare const version: string

export {
  decodeWav,
  loadWav,
  encodeWav,
  saveWav
} from './lib/wav.js'

export type {
  DecodeWavOptions,
  DecodedWav,
  EncodeWavOptions
} from './lib/wav.js'

export {
  toMono,
  padOrTrim,
  rmsDb,
  peakNormalize,
  resample
} from './lib/dsp.js'

export type {
  PeakNormalizeOptions,
  ResampleOptions
} from './lib/dsp.js'

export {
  melFilters,
  logMelSpectrogram,
  clearMelFilterCache
} from './lib/mel.js'

export type {
  MelNormMode,
  MelLogScale,
  MelFiltersOptions,
  LogMelSpectrogramOptions
} from './lib/mel.js'

export {
  loadAudio,
  playAudio
} from './lib/macos.js'

export type {
  ExecFileImpl,
  SpawnImpl,
  LoadAudioOptions,
  PlayAudioOptions
} from './lib/macos.js'
