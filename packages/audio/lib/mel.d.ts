import type { FloatingDTypeName, MLXArray } from 'mlx-core'

export type MelNormMode = 'slaney' | null
export type MelLogScale = 'whisper' | 'ln' | 'log10'

export interface MelFiltersOptions {
  /** Minimum frequency in Hz (`0` default). */
  fMin?: number
  /** Maximum frequency in Hz (`sampleRate / 2` default, i.e. `8000` at `16000` Hz). */
  fMax?: number
  /** Filter area normalization (`'slaney'` default, or `null` for unnormalized unit-peak triangular filters). */
  norm?: MelNormMode
  /** Output floating-point tensor dtype (`'float32'` default). */
  dtype?: FloatingDTypeName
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
  /** Log compression mode (`'whisper'` dynamic-range clamped default, `'ln'` for neural vocoders/TTS, or `'log10'`). */
  logScale?: MelLogScale
  /** Positive magnitude clamp floor before `log` (`1e-10` default for `'whisper'`/`'log10'`, `1e-5` for `'ln'`). */
  floor?: number
  /** Drop the trailing center-STFT frame (`true` default to match OpenAI Whisper `stft[..., :-1]`). */
  dropLastFrame?: boolean
}

/** Clears the cached Slaney Mel filterbank lookup table. */
export declare function clearMelFilterCache (): void

/**
 * Generates a Slaney-scale Mel filterbank matrix as an `MLXArray` of shape `[Math.floor(nFft / 2) + 1, nMels]`.
 */
export declare function melFilters (
  sampleRate?: number,
  nFft?: number,
  nMels?: number,
  options?: MelFiltersOptions
): MLXArray

/**
 * Computes a log-Mel spectrogram on Apple Silicon Metal GPU (`'whisper'` dynamic-range clamped default,
 * or `'ln'` / `'log10'` for Vocos / BigVGAN / zero-shot TTS conditioning), returning shape `[nFrames, nMels]`.
 */
export declare function logMelSpectrogram (
  audio: Float32Array | Float16Array | MLXArray,
  options?: LogMelSpectrogramOptions
): MLXArray
