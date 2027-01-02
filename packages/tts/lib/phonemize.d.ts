export declare const ENGLISH_LEXICON: Readonly<Record<string, string>>

export interface PhonemizeOptions {
  /** Treat `text` as raw pre-phonemized Kokoro IPA symbols without running English G2P (`false` default). */
  phonemes?: boolean
  /** Optional custom word-to-IPA dictionary checked before the built-in English lexicon. */
  lexicon?: Record<string, string> | null
  /** Run number, currency, abbreviation, version, unit, and alphanumeric text normalization (`true` default). */
  normalize?: boolean
}

export interface SplitTextOptions {
  /** Maximum Kokoro IPA symbol count per chunk (`450` default, must be in `[8, 510]`). */
  maxPhonemes?: number
  /** Treat `text` as raw pre-phonemized IPA symbols (`false` default). */
  phonemes?: boolean
  /** Optional custom word-to-IPA dictionary. */
  lexicon?: Record<string, string> | null
  /** Coalesce adjacent short sentences up to `maxPhonemes` (`false` default — yields sentence-level chunks for low TTFA). */
  coalesce?: boolean
}

export interface PhonemeTextChunk {
  text: string
  phonemes: string
}

/** Releases the lazily unpacked in-memory English pronunciation lexicon and lookup cache. */
export declare function clearPhonemizerCache (): void

/** Converts a finite JS integer into spoken English cardinal words (`42` -> `'forty two'`). */
export declare function numberToWords (num: number): string

/** Normalizes numbers, currency, percentages, ordinals, 4-digit years, versions, units, and alphanumeric boundaries for TTS. */
export declare function normalizeText (text: string): string

/** Deterministic English grapheme-to-IPA fallback rule engine for out-of-vocabulary words. */
export declare function phonemizeWordByRules (rawWord: string): string

/** Converts English prose (with optional `[text](/ipa/)` or `/.../` inline IPA overrides and custom `{ lexicon }`) into Kokoro IPA phonemes. */
export declare function phonemize (text: string, options?: PhonemizeOptions): string

/** Splits arbitrary multi-paragraph text on sentence/clause/word boundaries into bounded `<= maxPhonemes` TTS chunks. */
export declare function splitTextIntoChunks (
  text: string,
  options?: SplitTextOptions
): PhonemeTextChunk[]
