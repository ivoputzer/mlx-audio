export interface PeakNormalizeOptions {
  /** Target peak level in dBFS (`-1.0` default). */
  targetDb?: number
}

export interface ResampleOptions {
  /** Total Kaiser-windowed sinc filter taps (`32` default; must be `>= 2`). */
  taps?: number
}

/** Averages `channels`-interleaved audio frames down to a 1-channel mono `Float32Array`. */
export declare function toMono (samples: Float32Array, channels?: number): Float32Array

/** Zero-pads at the tail or trims `samples` to exact `length` samples. */
export declare function padOrTrim (samples: Float32Array, length: number): Float32Array

/** Computes Root-Mean-Square (RMS) signal energy in dBFS (`-Infinity` for silent/empty buffers). */
export declare function rmsDb (samples: Float32Array): number

/** Scales `samples` so its maximum absolute peak reaches `targetDb` dBFS (`-1.0` default). */
export declare function peakNormalize (
  samples: Float32Array,
  options?: PeakNormalizeOptions
): Float32Array

/** Anti-aliased Kaiser-windowed sinc sample-rate converter (`fromRate` Hz -> `toRate` Hz). */
export declare function resample (
  samples: Float32Array,
  fromRate: number,
  toRate: number,
  options?: ResampleOptions
): Float32Array
