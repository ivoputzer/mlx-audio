import type { FloatingDTypeName, MLXArray } from 'mlx-core'
import type { Conv1d, Embedding, Linear, Module, ModuleList } from 'mlx-nn'
import type { QuantizationConfigInput } from 'mlx-nn'
import type { AdaIN1d, AdaINResBlock1d, BiLSTM, WeightNormConv1d, WeightNormConvTranspose1d } from './layers.js'
import type { KokoroTokenizer } from './tokenizer.js'

export declare const DEFAULT_KOKORO_MODEL: 'mlx-community/Kokoro-82M-bf16'
export declare const DEFAULT_KOKORO_VOICE: 'af_heart'
export declare const KOKORO_SAMPLE_RATE: 24000
export declare const KOKORO_VOICES: readonly string[]

export interface StftOptions {
  nFft?: number
  hopLength?: number
}

export interface StftPolarPair {
  magnitude: MLXArray
  phase: MLXArray
}

export declare function stftTransform (signal: MLXArray, options?: StftOptions): StftPolarPair
export declare function istftSynthesis (magnitude: MLXArray, phase: MLXArray, options?: StftOptions): MLXArray

export interface KokoroPlbertConfig {
  readonly embedding_size: number
  readonly hidden_size: number
  readonly num_attention_heads: number
  readonly intermediate_size: number
  readonly max_position_embeddings: number
  readonly num_hidden_layers: number
  readonly type_vocab_size: number
}

export interface KokoroIstftNetConfig {
  readonly upsample_rates: readonly number[]
  readonly upsample_kernel_sizes: readonly number[]
  readonly upsample_initial_channel: number
  readonly resblock_kernel_sizes: readonly number[]
  readonly resblock_dilation_sizes: ReadonlyArray<readonly number[]>
  readonly gen_istft_n_fft: number
  readonly gen_istft_hop_size: number
  readonly num_harmonics: number
}

export interface NormalizedKokoroConfig {
  readonly n_token: number
  readonly hidden_dim: number
  readonly style_dim: number
  readonly dim_in: number
  readonly n_layer: number
  readonly max_conv_dim: number
  readonly max_dur: number
  readonly text_encoder_kernel_size: number
  readonly sample_rate: number
  readonly plbert: KokoroPlbertConfig
  readonly istftnet: KokoroIstftNetConfig
  readonly quantization: Record<string, unknown> | null
  readonly vocab: Record<string, number> | null
}

export declare function normalizeKokoroConfig (rawConfig?: Record<string, unknown>): NormalizedKokoroConfig

export declare class CustomAlbert extends Module<(inputIds: MLXArray) => MLXArray> {
  readonly maxPositionEmbeddings: number
  constructor (nToken: number, plbertCfg: KokoroPlbertConfig, options?: { dtype?: FloatingDTypeName })
  forward (inputIds: MLXArray): MLXArray
}

export declare class KokoroTextEncoder extends Module<(inputIds: MLXArray) => MLXArray> {
  embedding: Embedding
  cnn: ModuleList
  lstm: BiLSTM
  constructor (
    nToken: number,
    hiddenDim: number,
    kernelSize: number,
    nLayer: number,
    options?: { dtype?: FloatingDTypeName }
  )
  forward (inputIds: MLXArray): MLXArray
}

export declare class StyleAdaINResBlock extends Module<(x: MLXArray, style: MLXArray) => MLXArray> {
  norm1: AdaIN1d
  norm2: AdaIN1d
  conv1: WeightNormConv1d
  conv2: WeightNormConv1d
  conv1x1?: WeightNormConv1d
  pool?: WeightNormConvTranspose1d
  readonly upsample: boolean
  readonly hasShortcutProj: boolean
  constructor (
    dimIn: number,
    dimOut: number,
    styleDim: number,
    options?: { upsample?: boolean; dtype?: FloatingDTypeName }
  )
  forward (x: MLXArray, style: MLXArray): MLXArray
}

export declare class ProsodyPredictor extends Module {
  text_encoder: Module
  lstm: BiLSTM
  duration_proj: Linear
  shared: BiLSTM
  F0: ModuleList<StyleAdaINResBlock>
  N: ModuleList<StyleAdaINResBlock>
  F0_proj: Conv1d
  N_proj: Conv1d
  constructor (
    hiddenDim: number,
    styleDim: number,
    nLayer: number,
    maxDur: number,
    options?: { dtype?: FloatingDTypeName }
  )
  predictDurations (
    dEn: MLXArray,
    style: MLXArray,
    speed?: number
  ): { en: MLXArray; alignMatrix: MLXArray; durations: Int32Array; totalFrames: number }
  predictF0AndN (en: MLXArray, style: MLXArray): { f0: MLXArray; n: MLXArray }
}

export declare class SineGen extends Module<(f0: MLXArray, seed?: number) => MLXArray> {
  readonly sampleRate: number
  readonly upsampleScale: number
  readonly harmonicCount: number
  constructor (
    sampleRate: number,
    upsampleScale: number,
    options?: { numHarmonics?: number; sineAmp?: number; noiseStd?: number; voicedThreshold?: number }
  )
  forward (f0: MLXArray, seed?: number): MLXArray
}

export declare class SourceModuleHnNSF extends Module<(f0: MLXArray, seed?: number) => MLXArray> {
  l_sin_gen: SineGen
  l_linear: Linear
  constructor (sampleRate: number, upsampleScale: number, numHarmonics: number, dtype?: FloatingDTypeName)
  forward (f0: MLXArray, seed?: number): MLXArray
}

export declare class ISTFTGenerator extends Module<(x: MLXArray, style: MLXArray, f0: MLXArray, seed?: number) => MLXArray> {
  m_source: SourceModuleHnNSF
  ups: ModuleList<WeightNormConvTranspose1d>
  noise_convs: ModuleList<Conv1d>
  noise_res: ModuleList<AdaINResBlock1d>
  resblocks: ModuleList<AdaINResBlock1d>
  conv_post: WeightNormConv1d
  constructor (styleDim: number, sampleRate: number, istftCfg: KokoroIstftNetConfig, dtype?: FloatingDTypeName)
  forward (x: MLXArray, style: MLXArray, f0: MLXArray, seed?: number): MLXArray
}

export declare class KokoroDecoder extends Module<(asr: MLXArray, f0Curve: MLXArray, nCurve: MLXArray, style: MLXArray, seed?: number) => MLXArray> {
  F0_conv: WeightNormConv1d
  N_conv: WeightNormConv1d
  asr_res: WeightNormConv1d
  encode: StyleAdaINResBlock
  decode: ModuleList<StyleAdaINResBlock>
  generator: ISTFTGenerator
  constructor (cfg: NormalizedKokoroConfig, dtype?: FloatingDTypeName)
  forward (asr: MLXArray, f0Curve: MLXArray, nCurve: MLXArray, style: MLXArray, seed?: number): MLXArray
}

export declare function sanitizeKokoroWeights (
  weights: Record<string, MLXArray>,
  model?: Module | null
): Record<string, MLXArray>

export interface LoadVoiceOptions {
  styleDim?: number
  revision?: string
  cacheDir?: string | null
}

export type VoiceInput = string | Float32Array | MLXArray | Record<string, number>

export declare function loadVoice (
  modelDirOrSource: string | Float32Array | MLXArray,
  voiceName?: string,
  options?: LoadVoiceOptions
): Promise<MLXArray>

export declare function blendVoices (
  weightsMap: Record<string, number>,
  voicesMap: Record<string, Float32Array | MLXArray>,
  options?: { styleDim?: number }
): MLXArray

export interface KokoroModelOptions {
  dtype?: FloatingDTypeName
  tokenizer?: KokoroTokenizer | null
  modelDir?: string | null
}

export interface KokoroForwardOptions {
  speed?: number
  seed?: number
}

export interface SynthesizePhonemesOptions extends KokoroForwardOptions {
  voice?: VoiceInput
}

export declare class KokoroModel extends Module<(inputIds: MLXArray, refStyle: MLXArray, options?: KokoroForwardOptions) => MLXArray> {
  bert: CustomAlbert
  bert_encoder: Linear
  predictor: ProsodyPredictor
  text_encoder: KokoroTextEncoder
  decoder: KokoroDecoder
  tokenizer: KokoroTokenizer
  readonly config: NormalizedKokoroConfig
  readonly sampleRate: number
  readonly dtype: FloatingDTypeName
  constructor (rawConfig?: Record<string, unknown>, options?: KokoroModelOptions)
  getVoice (voice?: VoiceInput): Promise<MLXArray>
  selectStyleVector (voicePackTensor: MLXArray, phonemeCount: number): MLXArray
  forwardFromIds (tokenIds: readonly number[] | Int32Array, refStyle: MLXArray, options?: KokoroForwardOptions): MLXArray
  forward (inputIds: MLXArray, refStyle: MLXArray, options?: KokoroForwardOptions): MLXArray
  synthesizePhonemes (phonemeStr: string, options?: SynthesizePhonemesOptions): Promise<Float32Array>
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface LoadKokoroOptions {
  revision?: string
  cacheDir?: string | null
  dtype?: FloatingDTypeName
  strict?: boolean
  quantization?: QuantizationConfigInput | null
  foldWeightNorm?: boolean
}

export interface SynthesizeChunkMeta {
  index: number
  text: string
  phonemes: string
  samples: number
  duration: number
}

export interface SynthesizeOptions {
  model?: string
  modelInstance?: KokoroModel | null
  voice?: VoiceInput
  speed?: number
  seed?: number
  phonemes?: boolean
  lexicon?: Record<string, string> | null
  maxPhonemes?: number
  revision?: string
  cacheDir?: string | null
  dtype?: FloatingDTypeName
}

export interface SynthesizeResult {
  audio: Float32Array
  samples: Float32Array
  sampleRate: number
  duration: number
  phonemes: string
  voice: string
  chunks: SynthesizeChunkMeta[]
}

export declare function loadKokoro (
  modelPathOrId?: string,
  options?: LoadKokoroOptions
): Promise<KokoroModel>

export declare function synthesizeKokoro (
  text: string,
  options?: SynthesizeOptions
): Promise<SynthesizeResult>

export declare function synthesize (
  text: string,
  options?: SynthesizeOptions
): Promise<SynthesizeResult>
