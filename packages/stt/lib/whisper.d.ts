import type { FloatingDTypeName, MLXArray, QuantizeOptions } from 'mlx-core'
import type {
  Conv1d,
  Embedding,
  KVCache,
  LayerNorm,
  Linear,
  Module,
  ModuleList,
  QuantizedEmbedding,
  QuantizedLinear,
  QuantizationConfigInput
} from 'mlx-nn'
import type { TranscriptionSegment } from './format.js'
import type { WhisperTokenizer } from './tokenizer.js'
import type { TranscribeOptions } from './transcribe.js'

export interface WhisperConfigInput {
  // MLX schema
  n_mels?: number
  n_audio_ctx?: number
  n_audio_state?: number
  n_audio_head?: number
  n_audio_layer?: number
  n_vocab?: number
  n_text_ctx?: number
  n_text_state?: number
  n_text_head?: number
  n_text_layer?: number
  // Hugging Face Transformers schema
  num_mel_bins?: number
  max_source_positions?: number
  d_model?: number
  encoder_attention_heads?: number
  encoder_layers?: number
  vocab_size?: number
  max_target_positions?: number
  decoder_attention_heads?: number
  decoder_layers?: number
  // Optional cross-attention DTW alignment heads [[layerIndex, headIndex], ...]
  alignment_heads?: ReadonlyArray<readonly [number, number]> | null
  alignmentHeads?: ReadonlyArray<readonly [number, number]> | null
  // Optional quantization metadata
  quantization?: QuantizeOptions | Record<string, unknown> | null
  quantization_config?: QuantizeOptions | Record<string, unknown> | null
  [key: string]: unknown
}

export interface WhisperConfig {
  readonly n_mels: number
  readonly n_audio_ctx: number
  readonly n_audio_state: number
  readonly n_audio_head: number
  readonly n_audio_layer: number
  readonly n_vocab: number
  readonly n_text_ctx: number
  readonly n_text_state: number
  readonly n_text_head: number
  readonly n_text_layer: number
  readonly alignment_heads: ReadonlyArray<readonly [number, number]> | null
  readonly quantization: Record<string, unknown> | null
}

export interface CrossCacheSlot {
  keys: MLXArray | null
  values: MLXArray | null
}

export declare class WhisperDecoderCache {
  readonly numLayers: number
  readonly selfCaches: KVCache[]
  readonly crossCaches: CrossCacheSlot[]
  readonly offset: number
  readonly disposed: boolean
  constructor (numLayers: number)
  reset (): this
  dispose (): boolean
  [Symbol.dispose] (): void
  [Symbol.asyncDispose] (): Promise<void>
}

export interface WhisperAttentionOptions {
  mask?: MLXArray | 'causal' | null
  selfCache?: KVCache | null
  crossCache?: CrossCacheSlot | null
  returnAttentionWeights?: boolean
  returnCrossAttentionWeights?: boolean
}

export declare class MultiHeadCrossAttention extends Module {
  query: Linear | QuantizedLinear
  key: Linear | QuantizedLinear
  value: Linear | QuantizedLinear
  out: Linear | QuantizedLinear
  readonly nState: number
  readonly nHead: number
  readonly headDim: number
  readonly scale: number
  constructor (nState: number, nHead: number, options?: { dtype?: FloatingDTypeName })
  forward (x: MLXArray, xa: MLXArray | null, options: WhisperAttentionOptions & { returnAttentionWeights: true }): [MLXArray, MLXArray]
  forward (x: MLXArray, xa?: MLXArray | null, options?: WhisperAttentionOptions): MLXArray | [MLXArray, MLXArray]
}

export declare class ResidualAttentionBlock extends Module {
  attn: MultiHeadCrossAttention
  attn_ln: LayerNorm
  cross_attn?: MultiHeadCrossAttention
  cross_attn_ln?: LayerNorm
  mlp1: Linear | QuantizedLinear
  mlp2: Linear | QuantizedLinear
  mlp_ln: LayerNorm
  readonly hasCrossAttention: boolean
  constructor (
    nState: number,
    nHead: number,
    options?: { crossAttention?: boolean; dtype?: FloatingDTypeName }
  )
  forward (x: MLXArray, xa: MLXArray | null, options: WhisperAttentionOptions & { returnCrossAttentionWeights: true }): [MLXArray, MLXArray | null]
  forward (x: MLXArray, xa?: MLXArray | null, options?: WhisperAttentionOptions): MLXArray | [MLXArray, MLXArray | null]
}

export declare class AudioEncoder extends Module<(x: MLXArray) => MLXArray> {
  conv1: Conv1d
  conv2: Conv1d
  positional_embedding: MLXArray
  blocks: ModuleList<ResidualAttentionBlock>
  ln_post: LayerNorm
  readonly nMels: number
  readonly nCtx: number
  readonly nState: number
  readonly nHead: number
  readonly nLayer: number
  constructor (
    nMels: number,
    nCtx: number,
    nState: number,
    nHead: number,
    nLayer: number,
    options?: { dtype?: FloatingDTypeName }
  )
  forward (x: MLXArray): MLXArray
}

export interface TextDecoderForwardOptions {
  cache?: WhisperDecoderCache | null
  returnCrossAttentions?: boolean
}

export interface TextDecoderCrossAttentionResult {
  logits: MLXArray
  crossAttentions: MLXArray[]
}

export declare class TextDecoder extends Module {
  token_embedding: Embedding | QuantizedEmbedding
  positional_embedding: MLXArray
  blocks: ModuleList<ResidualAttentionBlock>
  ln: LayerNorm
  readonly nVocab: number
  readonly nCtx: number
  readonly nState: number
  readonly nHead: number
  readonly nLayer: number
  constructor (
    nVocab: number,
    nCtx: number,
    nState: number,
    nHead: number,
    nLayer: number,
    options?: { dtype?: FloatingDTypeName }
  )
  forward (x: MLXArray, xa: MLXArray, options: TextDecoderForwardOptions & { returnCrossAttentions: true }): TextDecoderCrossAttentionResult
  forward (x: MLXArray, xa: MLXArray, options?: TextDecoderForwardOptions): MLXArray | TextDecoderCrossAttentionResult
}

export interface WhisperInitOptions {
  dtype?: FloatingDTypeName
  tokenizer?: WhisperTokenizer | null
  modelDir?: string | null
}

export declare class Whisper extends Module<(mel: MLXArray, tokens: MLXArray) => MLXArray> {
  encoder: AudioEncoder
  decoder: TextDecoder
  readonly config: WhisperConfig
  readonly alignmentHeads: ReadonlyArray<readonly [number, number]> | null
  tokenizer: WhisperTokenizer
  readonly isMultilingual: boolean
  constructor (config: WhisperConfigInput, options?: WhisperInitOptions)
  createCache (): WhisperDecoderCache
  encode (mel: MLXArray): MLXArray
  decode (tokens: MLXArray, audioFeatures: MLXArray, options: TextDecoderForwardOptions & { returnCrossAttentions: true }): TextDecoderCrossAttentionResult
  decode (tokens: MLXArray, audioFeatures: MLXArray, options?: TextDecoderForwardOptions): MLXArray | TextDecoderCrossAttentionResult
  forward (mel: MLXArray, tokens: MLXArray): MLXArray
  [Symbol.asyncDispose] (): Promise<void>
}

export interface LoadWhisperOptions {
  revision?: string
  cacheDir?: string | null
  dtype?: FloatingDTypeName | null
  strict?: boolean
  quantization?: QuantizationConfigInput | null
}

/** Generates OpenAI Whisper sinusoidal positional embeddings of shape `[length, channels]`. */
export declare function sinusoids (length: number, channels: number, maxTimescale?: number): MLXArray

/** Normalizes either an MLX or Hugging Face Transformers Whisper `config.json` into a frozen `WhisperConfig`. */
export declare function normalizeWhisperConfig (rawConfig: WhisperConfigInput): WhisperConfig

/** Maps MLX, OpenAI PyTorch, and Hugging Face Transformers Whisper `.safetensors` weight keys to `Whisper` module paths. */
export declare function sanitizeWhisperWeights (
  weights: Record<string, MLXArray>,
  model?: Whisper | null
): Record<string, MLXArray>

/**
 * Loads a local or cached Hugging Face Whisper checkpoint (`mlx-community/whisper-*` FP16/8-bit/4-bit or `openai/whisper-*`),
 * auto-promoting quantized layers and attaching its `WhisperTokenizer`.
 */
export declare function loadWhisper (
  repoOrPath: string,
  options?: LoadWhisperOptions
): Promise<Whisper>

export declare function transcribeStream (
  audioOrIterable:
    | string
    | Float32Array
    | Uint8Array
    | ArrayBuffer
    | ArrayBufferView
    | AsyncIterable<Float32Array | Uint8Array>
    | Iterable<Float32Array | Uint8Array>,
  options?: TranscribeOptions
): AsyncGenerator<TranscriptionSegment, void, unknown>
