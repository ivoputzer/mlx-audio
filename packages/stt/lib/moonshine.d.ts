import type { FloatingDTypeName, MLXArray, QuantizeOptions } from 'mlx-core'
import type { ExecFileImpl } from 'mlx-audio'
import type { VadOptions } from 'mlx-vad'
import type {
  Conv1d,
  Embedding,
  GroupNorm,
  LayerNorm,
  Linear,
  Module,
  ModuleList,
  QuantizationConfigInput,
  QuantizedEmbedding,
  QuantizedLinear,
  RMSNorm,
  RoPE
} from 'mlx-nn'
import type { TranscriptionOutputFormat, TranscriptionResult, TranscriptionSegment } from './format.js'
import type { CrossCacheSlot, WhisperDecoderCache } from './whisper.js'

export declare const MOONSHINE_SAMPLE_RATE: 16000
export declare const MIN_MOONSHINE_SAMPLES: 895
export declare const DEFAULT_MOONSHINE_MODEL: 'moonshine-ai/moonshine-tiny'

export type MoonshineActivation = 'gelu' | 'silu' | 'swiglu' | 'geglu'
export type MoonshineNormType = 'layernorm' | 'rmsnorm'

export interface MoonshineConfigInput {
  model_type?: string
  vocab_size?: number
  hidden_size?: number
  encoder_hidden_size?: number
  decoder_hidden_size?: number
  intermediate_size?: number
  encoder_num_hidden_layers?: number
  encoder_layers?: number
  decoder_num_hidden_layers?: number
  decoder_layers?: number
  num_hidden_layers?: number
  encoder_num_attention_heads?: number
  encoder_attention_heads?: number
  decoder_num_attention_heads?: number
  decoder_attention_heads?: number
  num_attention_heads?: number
  encoder_num_key_value_heads?: number
  decoder_num_key_value_heads?: number
  num_key_value_heads?: number
  partial_rotary_factor?: number
  rope_theta?: number
  rope_traditional?: boolean
  encoder_hidden_act?: MoonshineActivation
  decoder_hidden_act?: MoonshineActivation
  hidden_act?: MoonshineActivation
  encoder_gated_mlp?: boolean
  decoder_gated_mlp?: boolean
  norm_type?: MoonshineNormType
  use_rms_norm?: boolean
  rms_norm_eps?: number
  layer_norm_eps?: number
  norm_bias?: boolean
  layer_norm_bias?: boolean
  attention_bias?: boolean
  mlp_bias?: boolean
  conv_bias?: boolean
  tie_word_embeddings?: boolean
  max_position_embeddings?: number
  bos_token_id?: number
  decoder_start_token_id?: number
  eos_token_id?: number
  pad_token_id?: number
  max_tokens_per_second?: number
  quantization?: QuantizeOptions | Record<string, unknown> | null
  quantization_config?: QuantizeOptions | Record<string, unknown> | null
}

export interface MoonshineConfig {
  readonly model_type: 'moonshine'
  readonly vocab_size: number
  readonly hidden_size: number
  readonly encoder_hidden_size: number
  readonly decoder_hidden_size: number
  readonly intermediate_size: number
  readonly encoder_num_hidden_layers: number
  readonly decoder_num_hidden_layers: number
  readonly encoder_num_attention_heads: number
  readonly decoder_num_attention_heads: number
  readonly encoder_num_key_value_heads: number
  readonly decoder_num_key_value_heads: number
  readonly encoder_head_dim: number
  readonly decoder_head_dim: number
  readonly encoder_rotary_dim: number
  readonly decoder_rotary_dim: number
  readonly partial_rotary_factor: number
  readonly rope_theta: number
  readonly rope_traditional: boolean
  readonly encoder_hidden_act: MoonshineActivation
  readonly decoder_hidden_act: MoonshineActivation
  readonly encoder_gated_mlp: boolean
  readonly decoder_gated_mlp: boolean
  readonly norm_type: MoonshineNormType
  readonly norm_eps: number
  readonly norm_bias: boolean
  readonly attention_bias: boolean
  readonly mlp_bias: boolean
  readonly conv_bias: boolean
  readonly tie_word_embeddings: boolean
  readonly max_position_embeddings: number
  readonly bos_token_id: number
  readonly eos_token_id: number
  readonly pad_token_id: number
  readonly max_tokens_per_second: number
  readonly quantization: Record<string, unknown> | null
}

export interface MoonshineTokenizerInit {
  vocab?: Record<string, number> | null
  merges?: ReadonlyArray<string | readonly [string, string]>
  vocabSize?: number
  bosTokenId?: number
  eosTokenId?: number
  padTokenId?: number
  unkTokenId?: number
  specialTokenIds?: readonly number[]
}

export interface MoonshineTokenizerEncodeOptions {
  addBos?: boolean
  addEos?: boolean
}

export interface MoonshineTokenizerDecodeOptions {
  skipSpecialTokens?: boolean
}

export declare class MoonshineTokenizer {
  readonly vocabSize: number
  readonly bosTokenId: number
  readonly eosTokenId: number
  readonly padTokenId: number
  readonly unkTokenId: number
  constructor (options?: MoonshineTokenizerInit)
  isSpecialToken (id: number): boolean
  encode (text: string, options?: MoonshineTokenizerEncodeOptions): number[]
  decode (tokenIds: readonly number[] | Int32Array | Uint32Array, options?: MoonshineTokenizerDecodeOptions): string
  static fromPretrained (modelDir?: string | null, config?: MoonshineConfigInput | null): MoonshineTokenizer
}

export declare class MoonshineDecoderCache extends WhisperDecoderCache {}

export interface AudioPreprocessorOptions {
  encoderHiddenSize?: number
  convBias?: boolean
  dtype?: FloatingDTypeName
}

export declare class AudioPreprocessor extends Module<(waveform: Float32Array | MLXArray) => MLXArray> {
  conv1: Conv1d
  groupnorm: GroupNorm
  conv2: Conv1d
  conv3: Conv1d
  proj?: Linear | QuantizedLinear
  readonly hiddenSize: number
  readonly encoderHiddenSize: number
  readonly hasProj: boolean
  constructor (hiddenSize: number, options?: AudioPreprocessorOptions)
  forward (waveform: Float32Array | MLXArray): MLXArray
}

export interface MoonshineAttentionInitOptions {
  numKvHeads?: number
  kvDims?: number
  bias?: boolean
  useRope?: boolean
  rotaryDim?: number
  ropeTheta?: number
  ropeTraditional?: boolean
  dtype?: FloatingDTypeName
}

export interface MoonshineAttentionCallOptions {
  mask?: MLXArray | 'causal' | null
  selfCache?: import('mlx-nn').KVCache | null
  crossCache?: CrossCacheSlot | null
}

export declare class MoonshineAttention extends Module {
  q_proj: Linear | QuantizedLinear
  k_proj: Linear | QuantizedLinear
  v_proj: Linear | QuantizedLinear
  o_proj: Linear | QuantizedLinear
  rope?: RoPE
  readonly dims: number
  readonly kvDims: number
  readonly numHeads: number
  readonly numKvHeads: number
  readonly headDim: number
  readonly scale: number
  readonly useRope: boolean
  constructor (dims: number, numHeads: number, options?: MoonshineAttentionInitOptions)
  forward (x: MLXArray, xa?: MLXArray | null, options?: MoonshineAttentionCallOptions): MLXArray
}

export interface MoonshineMLPInitOptions {
  hiddenAct?: MoonshineActivation
  gated?: boolean
  bias?: boolean
  dtype?: FloatingDTypeName
}

export declare class MoonshineMLP extends Module<(x: MLXArray) => MLXArray> {
  gate_proj?: Linear | QuantizedLinear
  up_proj?: Linear | QuantizedLinear
  down_proj?: Linear | QuantizedLinear
  fc1?: Linear | QuantizedLinear
  fc2?: Linear | QuantizedLinear
  readonly dims: number
  readonly intermediateSize: number
  readonly gated: boolean
  readonly useSilu: boolean
  constructor (dims: number, intermediateSize: number, options?: MoonshineMLPInitOptions)
  forward (x: MLXArray): MLXArray
}

export declare class MoonshineEncoderLayer extends Module<(x: MLXArray) => MLXArray> {
  input_layernorm: LayerNorm | RMSNorm
  self_attn: MoonshineAttention
  post_attention_layernorm: LayerNorm | RMSNorm
  mlp: MoonshineMLP
  constructor (config: MoonshineConfig, options?: { dtype?: FloatingDTypeName })
  forward (x: MLXArray): MLXArray
}

export declare class MoonshineDecoderLayer extends Module {
  input_layernorm: LayerNorm | RMSNorm
  self_attn: MoonshineAttention
  post_attention_layernorm: LayerNorm | RMSNorm
  encoder_attn: MoonshineAttention
  final_layernorm: LayerNorm | RMSNorm
  mlp: MoonshineMLP
  constructor (config: MoonshineConfig, options?: { dtype?: FloatingDTypeName })
  forward (x: MLXArray, xa: MLXArray, options?: MoonshineAttentionCallOptions): MLXArray
}

export declare class MoonshineEncoder extends Module<(waveform: Float32Array | MLXArray) => MLXArray> {
  preprocessor: AudioPreprocessor
  layers: ModuleList<MoonshineEncoderLayer>
  layer_norm: LayerNorm | RMSNorm
  constructor (config: MoonshineConfig, options?: { dtype?: FloatingDTypeName })
  forward (waveform: Float32Array | MLXArray): MLXArray
}

export interface MoonshineDecoderForwardOptions {
  cache?: MoonshineDecoderCache | null
}

export declare class MoonshineDecoder extends Module {
  embed_tokens: Embedding | QuantizedEmbedding
  layers: ModuleList<MoonshineDecoderLayer>
  norm: LayerNorm | RMSNorm
  proj_out?: Linear | QuantizedLinear
  readonly numLayers: number
  readonly maxPositions: number
  readonly tieWordEmbeddings: boolean
  constructor (config: MoonshineConfig, options?: { dtype?: FloatingDTypeName })
  forward (tokens: MLXArray, xa: MLXArray, options?: MoonshineDecoderForwardOptions): MLXArray
}

export interface MoonshineInitOptions {
  dtype?: FloatingDTypeName
  tokenizer?: MoonshineTokenizer | null
  modelDir?: string | null
}

export declare class Moonshine extends Module<(waveform: Float32Array | MLXArray, tokens: MLXArray) => MLXArray> {
  encoder: MoonshineEncoder
  decoder: MoonshineDecoder
  readonly config: MoonshineConfig
  readonly modelType: 'moonshine'
  readonly isMultilingual: false
  tokenizer: MoonshineTokenizer
  constructor (config?: MoonshineConfigInput, options?: MoonshineInitOptions)
  createCache (): MoonshineDecoderCache
  encode (waveform: Float32Array | MLXArray): MLXArray
  decode (tokens: MLXArray, audioFeatures: MLXArray, options?: MoonshineDecoderForwardOptions): MLXArray
  forward (waveform: Float32Array | MLXArray, tokens: MLXArray): MLXArray
  [Symbol.asyncDispose] (): Promise<void>
}

export interface LoadMoonshineOptions {
  dtype?: FloatingDTypeName
  strict?: boolean
  quantization?: QuantizationConfigInput | null
  revision?: string
  cacheDir?: string | null
}

export interface TranscribeMoonshineOptions {
  model?: string
  modelInstance?: Moonshine | null
  loadOptions?: LoadMoonshineOptions
  language?: string | null
  vad?: boolean
  vadOptions?: VadOptions
  maxTokens?: number
  maxTokensPerSec?: number
  maxChunkSec?: number
  signal?: AbortSignal | null
  format?: TranscriptionOutputFormat | null
  execFileImpl?: ExecFileImpl
}

export declare function normalizeMoonshineConfig (rawConfig?: MoonshineConfigInput): MoonshineConfig

export declare function sanitizeMoonshineWeights (
  weights: Record<string, MLXArray>,
  model?: Moonshine | null
): Record<string, MLXArray>

export declare function loadMoonshine (
  repoOrPath: string,
  options?: LoadMoonshineOptions
): Promise<Moonshine>

export declare function isAudioChunkStream (
  input: unknown
): input is AsyncIterable<Float32Array | Uint8Array> | Iterable<Float32Array | Uint8Array>

export declare function streamSpeechWindowsFromChunks (
  chunkIterable: AsyncIterable<Float32Array | Uint8Array> | Iterable<Float32Array | Uint8Array>,
  sampleRate: number,
  vadOpts: VadOptions,
  maxChunkSec: number,
  signal: AbortSignal | null,
  fnName: string
): AsyncGenerator<{ samples: Float32Array; startSec: number; durationSec: number }, void, unknown>

export declare function transcribeMoonshineStream (
  audioOrIterable:
    | string
    | Float32Array
    | Uint8Array
    | ArrayBuffer
    | ArrayBufferView
    | AsyncIterable<Float32Array | Uint8Array>
    | Iterable<Float32Array | Uint8Array>,
  options?: TranscribeMoonshineOptions
): AsyncGenerator<TranscriptionSegment, void, unknown>

export { transcribeMoonshineStream as transcribeStream }

export declare function transcribeMoonshine (
  audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
  options: TranscribeMoonshineOptions & { format: TranscriptionOutputFormat }
): Promise<string>
export declare function transcribeMoonshine (
  audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: TranscribeMoonshineOptions
): Promise<TranscriptionResult>
export declare function transcribeMoonshine (
  audioOrPath: string | Float32Array | Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: TranscribeMoonshineOptions
): Promise<TranscriptionResult | string>
