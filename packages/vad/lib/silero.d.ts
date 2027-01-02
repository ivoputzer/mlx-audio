import type { FloatingDTypeName, MLXArray } from 'mlx-core'
import type { Conv1d, Module, ModuleList } from 'mlx-nn'

export declare const SILERO_SUPPORTED_SAMPLE_RATES: readonly [8000, 16000]

export type SileroSampleRate = 8000 | 16000

export interface SileroConfigInput {
  sample_rate?: SileroSampleRate
  sampleRate?: SileroSampleRate
  hidden_size?: number
  hiddenSize?: number
  encoder_channels?: readonly [number, number, number, number]
  encoderChannels?: readonly [number, number, number, number]
}

export interface SileroConfig {
  readonly model_type: 'silero_vad'
  readonly sample_rate: SileroSampleRate
  readonly window_samples: 512 | 256
  readonly context_samples: 64 | 32
  readonly n_fft: 256 | 128
  readonly hop_length: 128 | 64
  readonly freq_bins: 129 | 65
  readonly hidden_size: number
  readonly encoder_channels: readonly [number, number, number, number]
  readonly encoder_strides: readonly [1, 2, 2, 1]
}

export declare class SileroStftFrontend extends Module<(x: MLXArray) => MLXArray> {
  conv: Conv1d
  readonly nFft: number
  readonly hopLength: number
  readonly freqBins: number
  readonly rightPad: number
  constructor (nFft: number, hopLength: number, options?: { dtype?: FloatingDTypeName })
  forward (x: MLXArray): MLXArray
}

export declare class SileroEncoderBlock extends Module<(x: MLXArray) => MLXArray> {
  conv: Conv1d
  constructor (inChannels: number, outChannels: number, stride: number, options?: { dtype?: FloatingDTypeName })
  forward (x: MLXArray): MLXArray
}

export interface SileroLstmState {
  h: MLXArray | null
  c: MLXArray | null
}

export declare class SileroLSTMCell extends Module<(x2d: MLXArray, state?: SileroLstmState | null) => [MLXArray, MLXArray]> {
  weight_ih: MLXArray
  weight_hh: MLXArray
  bias_ih: MLXArray
  bias_hh: MLXArray
  readonly inputSize: number
  readonly hiddenSize: number
  constructor (inputSize: number, hiddenSize: number, options?: { dtype?: FloatingDTypeName })
  forward (x2d: MLXArray, state?: SileroLstmState | null): [MLXArray, MLXArray]
}

export interface SileroPredictBatchOptions {
  resetBefore?: boolean
}

export declare class SileroVAD extends Module<(chunk: Float32Array | MLXArray) => MLXArray> {
  stft: SileroStftFrontend
  encoder: ModuleList<SileroEncoderBlock>
  rnn: SileroLSTMCell
  head: Conv1d
  readonly config: SileroConfig
  readonly sampleRate: SileroSampleRate
  readonly windowSamples: 512 | 256
  readonly contextSamples: 64 | 32
  readonly hiddenSize: number
  readonly disposed: boolean
  readonly hasState: boolean
  constructor (config?: SileroConfigInput, options?: { dtype?: FloatingDTypeName })
  resetState (): this
  forward (chunk: Float32Array | MLXArray): MLXArray
  predict (chunk: Float32Array): number
  predictBatch (samples: Float32Array, options?: SileroPredictBatchOptions): Float32Array
  dispose (): boolean
  [Symbol.dispose] (): void
  [Symbol.asyncDispose] (): Promise<void>
}

export interface SanitizeSileroWeightsOptions {
  sampleRate?: SileroSampleRate
}

export interface LoadSileroVadOptions {
  sampleRate?: SileroSampleRate
  dtype?: FloatingDTypeName
  strict?: boolean
  revision?: string
  cacheDir?: string | null
}

export declare function normalizeSileroConfig (rawConfig?: SileroConfigInput): SileroConfig

export declare function sanitizeSileroWeights (
  weights: Record<string, MLXArray>,
  options?: SanitizeSileroWeightsOptions
): Record<string, MLXArray>

export declare function loadSileroVad (
  repoOrPath: string,
  options?: LoadSileroVadOptions
): Promise<SileroVAD>
