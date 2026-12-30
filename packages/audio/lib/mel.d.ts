import type { MLXArray } from 'mlx-core'

export interface MelFiltersOptions {
  /** Minimum frequency in Hz (`0` default). */
  fMin?: number
  /** Maximum frequency in Hz (`sampleRate / 2` default, i.e. `8000` at `16000` Hz). */
  fMax?: number
}

export interface LogMelSpectrogramOptions extends MelFiltersOptions {
  /** Number of Mel filterbank bins (`80` default; use `128` for Whisper `large-v3` / `large-v3-turbo`). */
  nMels?: number
  /** STFT FFT window size in samples (`400` default — 25 ms @ 16 kHz). */
  nFft?: number
  /** STFT frame stride in samples (`160` default — 10 ms @ 16 kHz). */
  hopLength?: number
  /** Optional trailing zero-padding samples appended prior to STFT (`0` default). */
  padding?: number
  /** Audio sample rate in Hz (`16000` default). */
  sampleRate?: number
}

/** Clears the cached Slaney Mel filterbank lookup table. */
export declare function clearMelFilterCache (): void

/**
 * Generates a Slaney-normalized (`librosa.filters.mel(..., norm='slaney', htk=False)`) Mel filterbank matrix
 * as a `float32` `MLXArray` of shape `[Math.floor(nFft / 2) + 1, nMels]`.
 */
export declare function melFilters (
  sampleRate?: number,
  nFft?: number,
  nMels?: number,
  options?: MelFiltersOptions
): MLXArray

/**
 * Computes an OpenAI Whisper-compatible log-Mel spectrogram on Apple Silicon Metal GPU:
 * center-reflect STFT (`[:-1]` frame trim) -> power spectrum -> Slaney Mel projection -> `log10` dynamic-range
 * clamp (`max - 8.0`) -> `(x + 4.0) / 4.0`, returning an `MLXArray` of shape `[nFrames, nMels]`.
 */
export declare function logMelSpectrogram (
  audio: Float32Array | MLXArray,
  options?: LogMelSpectrogramOptions
): MLXArray
