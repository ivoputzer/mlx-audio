export interface DecodeWavOptions {
  /** Mix multi-channel interleaved audio down to 1-channel mono (`false` default). */
  mono?: boolean
}

export interface DecodedWav {
  /** Normalized `Float32Array` audio samples (`[-1.0, 1.0]` for PCM; interleaved when `channels > 1`). */
  samples: Float32Array
  /** Sample rate in Hz (e.g. `16000`, `24000`, `44100`, `48000`). */
  sampleRate: number
  /** Output channel count (`1` when `mono: true`, otherwise header channel count). */
  channels: number
  /** Source sample bit depth (`8`, `16`, `24`, or `32`). */
  bitDepth: number
  /** Audio duration in seconds (`numFrames / sampleRate`). */
  duration: number
}

export interface EncodeWavOptions {
  /** Sample rate in Hz (`16000` default). */
  sampleRate?: number
  /** Interleaved channel count (`1` default). */
  channels?: number
  /** Output encoding bit depth: `16` (signed PCM, default) or `32` (IEEE 754 float). */
  bitDepth?: 16 | 32
}

/**
 * Decodes a RIFF/WAVE buffer (`8`/`16`/`24`/`32`-bit PCM, `32`-bit IEEE float, and `WAVE_FORMAT_EXTENSIBLE`)
 * into normalized `Float32Array` samples.
 */
export declare function decodeWav (
  bytes: Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: DecodeWavOptions
): DecodedWav

/** Asynchronously reads and decodes a `.wav` file from disk (`~/...` supported). */
export declare function loadWav (
  filePath: string,
  options?: DecodeWavOptions
): Promise<DecodedWav>

/** Encodes `Float32Array` audio samples into a canonical 44-byte-header RIFF/WAVE `Uint8Array`. */
export declare function encodeWav (
  samples: Float32Array,
  options?: EncodeWavOptions
): Uint8Array

/** Atomically writes `Float32Array` audio samples to disk as a `.wav` file via temporary file + rename. */
export declare function saveWav (
  filePath: string,
  samples: Float32Array,
  options?: EncodeWavOptions
): Promise<void>
