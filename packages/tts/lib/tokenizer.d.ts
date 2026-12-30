export declare const KOKORO_PAD_TOKEN_ID: 0
export declare const MAX_KOKORO_PHONEMES: 510
export declare const KOKORO_DEFAULT_VOCAB: Readonly<Record<string, number>>
export declare const KOKORO_DEFAULT_N_TOKEN: 178

export interface KokoroTokenizerOptions {
  vocab?: Record<string, number> | null
  vocabSize?: number
  maxPhonemes?: number
}

export interface KokoroEncodeOptions {
  addSpecialTokens?: boolean
  truncate?: boolean
}

export interface KokoroDecodeOptions {
  skipSpecialTokens?: boolean
}

export interface KokoroPretrainedConfig {
  vocab?: Record<string, number> | null
  n_token?: number
  plbert?: {
    max_position_embeddings?: number
  }
}

export declare class KokoroTokenizer {
  readonly vocab: Readonly<Record<string, number>>
  readonly vocabSize: number
  readonly padTokenId: 0
  readonly maxPhonemes: number
  constructor (options?: KokoroTokenizerOptions)
  hasSymbol (symbol: string): boolean
  encode (phonemes: string, options?: KokoroEncodeOptions): number[]
  decode (tokenIds: readonly number[] | Int32Array | Uint32Array, options?: KokoroDecodeOptions): string
  static fromPretrained (
    modelDirOrConfig?: string | KokoroPretrainedConfig | null,
    config?: KokoroPretrainedConfig | null
  ): KokoroTokenizer
}
