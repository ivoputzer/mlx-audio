import type { FloatingDTypeName } from 'mlx-core'

export declare const DEFAULT_KOKORO_MODEL: 'mlx-community/Kokoro-82M-bf16'
export declare const DEFAULT_KOKORO_VOICE: 'af_heart'
export declare const KOKORO_SAMPLE_RATE: 24000
export declare const ERR_MLX_TTS_NOT_IMPLEMENTED: 'ERR_MLX_TTS_NOT_IMPLEMENTED'

export interface LoadKokoroOptions {
  revision?: string
  cacheDir?: string | null
  dtype?: FloatingDTypeName | null
}

export interface KokoroModel {
  readonly sampleRate: number
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface SynthesizeOptions {
  model?: string
  modelInstance?: KokoroModel | null
  voice?: string
  speed?: number
  sampleRate?: number
}

export interface SynthesizeResult {
  samples: Float32Array
  sampleRate: number
  duration: number
  voice: string
}

/** Loads a local or cached Hugging Face `Kokoro-82M` neural TTS checkpoint (Phase 2 contract). */
export declare function loadKokoro (
  modelPathOrId?: string,
  options?: LoadKokoroOptions
): Promise<KokoroModel>

/** Synthesizes speech waveform from `text` at `24000 Hz` via `Kokoro-82M` on Apple Silicon Metal (Phase 2 contract). */
export declare function synthesizeKokoro (
  text: string,
  options?: SynthesizeOptions
): Promise<SynthesizeResult>

/** Canonical TTS synthesis entrypoint delegating to `synthesizeKokoro()` (Phase 2 contract). */
export declare function synthesize (
  text: string,
  options?: SynthesizeOptions
): Promise<SynthesizeResult>
