import type { Conv1dLayout, FloatingDTypeName, MLXArray } from 'mlx-core'
import type { InstanceNorm, LayerNorm, Linear, Module, ModuleList } from 'mlx-nn'

export type ResBlockActivation = 'snake' | 'leaky_relu'

export interface LayoutCallOptions {
  layout?: Conv1dLayout
}

export interface WeightNormConv1dOptions {
  stride?: number
  padding?: number
  dilation?: number
  groups?: number
  bias?: boolean
  eps?: number
  layout?: Conv1dLayout
  dtype?: FloatingDTypeName
}

export declare class WeightNormConv1d extends Module<(x: MLXArray, options?: LayoutCallOptions) => MLXArray> {
  weightG?: MLXArray
  weightV?: MLXArray
  weight?: MLXArray
  bias?: MLXArray
  readonly inChannels: number
  readonly outChannels: number
  readonly kernelSize: number
  readonly stride: number
  readonly padding: number
  readonly dilation: number
  readonly groups: number
  readonly eps: number
  readonly layout: Conv1dLayout
  readonly isFolded: boolean
  constructor (
    inChannels: number,
    outChannels: number,
    kernelSize: number,
    options?: WeightNormConv1dOptions
  )
  computeWeight (): MLXArray
  foldWeightNorm (): this
  forward (x: MLXArray, options?: LayoutCallOptions): MLXArray
}

export interface WeightNormConvTranspose1dOptions extends WeightNormConv1dOptions {
  outputPadding?: number
}

export declare class WeightNormConvTranspose1d extends Module<(x: MLXArray, options?: LayoutCallOptions) => MLXArray> {
  weightG?: MLXArray
  weightV?: MLXArray
  weight?: MLXArray
  bias?: MLXArray
  readonly inChannels: number
  readonly outChannels: number
  readonly kernelSize: number
  readonly stride: number
  readonly padding: number
  readonly dilation: number
  readonly outputPadding: number
  readonly groups: number
  readonly eps: number
  readonly layout: Conv1dLayout
  readonly isFolded: boolean
  constructor (
    inChannels: number,
    outChannels: number,
    kernelSize: number,
    options?: WeightNormConvTranspose1dOptions
  )
  computeWeight (): MLXArray
  foldWeightNorm (): this
  forward (x: MLXArray, options?: LayoutCallOptions): MLXArray
}

export interface AdaIN1dOptions {
  eps?: number
  affine?: boolean
  layout?: Conv1dLayout
  dtype?: FloatingDTypeName
}

export declare class AdaIN1d extends Module<(x: MLXArray, style: MLXArray, options?: LayoutCallOptions) => MLXArray> {
  norm: InstanceNorm
  fc: Linear
  readonly styleDim: number
  readonly numFeatures: number
  readonly eps: number
  readonly affine: boolean
  readonly layout: Conv1dLayout
  constructor (styleDim: number, numFeatures: number, options?: AdaIN1dOptions)
  forward (x: MLXArray, style: MLXArray, options?: LayoutCallOptions): MLXArray
}

export interface AdaLayerNormOptions {
  eps?: number
  dtype?: FloatingDTypeName
}

export declare class AdaLayerNorm extends Module<(x: MLXArray, style: MLXArray) => MLXArray> {
  norm: LayerNorm
  fc: Linear
  readonly styleDim: number
  readonly dims: number
  readonly eps: number
  constructor (styleDim: number, dims: number, options?: AdaLayerNormOptions)
  forward (x: MLXArray, style: MLXArray): MLXArray
}

export interface Snake1dOptions {
  alphaInit?: number
  eps?: number
  layout?: Conv1dLayout
  dtype?: FloatingDTypeName
}

export declare class Snake1d extends Module<(x: MLXArray, options?: LayoutCallOptions) => MLXArray> {
  alpha: MLXArray
  readonly channels: number
  readonly eps: number
  readonly layout: Conv1dLayout
  constructor (channels: number, options?: Snake1dOptions)
  forward (x: MLXArray, options?: LayoutCallOptions): MLXArray
}

export interface AdaINResBlock1dOptions {
  kernelSize?: number
  dilations?: readonly number[]
  activation?: ResBlockActivation
  negativeSlope?: number
  layout?: Conv1dLayout
  dtype?: FloatingDTypeName
}

export declare class AdaINResBlock1d extends Module<(x: MLXArray, style: MLXArray, options?: LayoutCallOptions) => MLXArray> {
  convs1: ModuleList<WeightNormConv1d>
  convs2: ModuleList<WeightNormConv1d>
  adain1: ModuleList<AdaIN1d>
  adain2: ModuleList<AdaIN1d>
  acts1?: ModuleList<Snake1d>
  acts2?: ModuleList<Snake1d>
  readonly channels: number
  readonly styleDim: number
  readonly kernelSize: number
  readonly dilations: readonly number[]
  readonly activation: ResBlockActivation
  readonly negativeSlope: number
  readonly layout: Conv1dLayout
  constructor (channels: number, styleDim: number, options?: AdaINResBlock1dOptions)
  foldWeightNorm (): this
  forward (x: MLXArray, style: MLXArray, options?: LayoutCallOptions): MLXArray
}

export interface LSTMOptions {
  bias?: boolean
  reverse?: boolean
  dtype?: FloatingDTypeName
}

export interface LSTMStateResult {
  output: MLXArray
  hidden: MLXArray
  cell: MLXArray
}

export interface LSTMCallOptions {
  hidden?: MLXArray | null
  cell?: MLXArray | null
  returnState?: boolean
}

export interface LSTM {
  (x: MLXArray, options: LSTMCallOptions & { returnState: true }): LSTMStateResult
  (x: MLXArray, options?: LSTMCallOptions): MLXArray
}

export declare class LSTM extends Module {
  Wx: MLXArray
  Wh: MLXArray
  bias?: MLXArray
  readonly inputSize: number
  readonly hiddenSize: number
  readonly hasBias: boolean
  readonly reverse: boolean
  constructor (inputSize: number, hiddenSize: number, options?: LSTMOptions)
  forward (x: MLXArray, options: LSTMCallOptions & { returnState: true }): LSTMStateResult
  forward (x: MLXArray, options?: LSTMCallOptions): MLXArray
}

export interface BiLSTMOptions {
  bias?: boolean
  dtype?: FloatingDTypeName
}

export interface BiLSTMStateResult {
  output: MLXArray
  forwardHidden: MLXArray
  forwardCell: MLXArray
  backwardHidden: MLXArray
  backwardCell: MLXArray
}

export interface BiLSTMCallOptions {
  forwardHidden?: MLXArray | null
  forwardCell?: MLXArray | null
  backwardHidden?: MLXArray | null
  backwardCell?: MLXArray | null
  returnState?: boolean
}

export interface BiLSTM {
  (x: MLXArray, options: BiLSTMCallOptions & { returnState: true }): BiLSTMStateResult
  (x: MLXArray, options?: BiLSTMCallOptions): MLXArray
}

export declare class BiLSTM extends Module {
  forwardLstm: LSTM
  backwardLstm: LSTM
  readonly inputSize: number
  readonly hiddenSize: number
  readonly outDims: number
  readonly hasBias: boolean
  constructor (inputSize: number, hiddenSize: number, options?: BiLSTMOptions)
  forward (x: MLXArray, options: BiLSTMCallOptions & { returnState: true }): BiLSTMStateResult
  forward (x: MLXArray, options?: BiLSTMCallOptions): MLXArray
}
