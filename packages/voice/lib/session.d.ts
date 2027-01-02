import { EventEmitter } from 'node:events'
import type { SpawnImpl } from 'mlx-audio'
import type { SpeechSegment, VADStream, VadOptions } from 'mlx-vad'
import type { LoadMoonshineOptions, LoadWhisperOptions, Moonshine, Whisper } from 'mlx-stt'
import type { LoadKokoroOptions, SynthesizeStreamChunk, TtsModelLike, TtsPipeline, TtsVoiceSpec } from 'mlx-tts'

export declare const DEFAULT_VOICE_STT_MODEL: 'mlx-community/whisper-large-v3-turbo'

export type VoiceSessionState = 'idle' | 'listening' | 'thinking' | 'speaking' | 'closed'

export interface VoiceHistoryEntry {
  role: 'user' | 'assistant'
  text: string
  turnId: number
}

export interface VoiceTurnContext {
  turnId: number
  segment: SpeechSegment
  signal: AbortSignal
  history: readonly VoiceHistoryEntry[]
  session: VoiceSession
}

export type VoiceTurnReply =
  | string
  | Iterable<string>
  | AsyncIterable<string>
  | Promise<string | Iterable<string> | AsyncIterable<string>>

export type VoiceOnTurnHandler = (
  transcript: string,
  context: VoiceTurnContext
) => VoiceTurnReply

export interface VoiceSpeakerContext {
  turnId: number
  text: string
  sampleRate: number
  signal: AbortSignal
}

export type VoiceSpeakerSink = (
  audio: Float32Array,
  context: VoiceSpeakerContext
) => void | Promise<void>

export interface VoiceAudioOutputEvent {
  turnId: number
  text: string
  phonemes: string
  audio: Float32Array
  sampleRate: number
  duration: number
}

export interface VoiceTranscriptEvent {
  turnId: number
  text: string
  segment: SpeechSegment
}

export interface VoiceResponseChunkEvent {
  turnId: number
  delta: string
}

export interface VoiceBargeInEvent {
  turnId: number
  reason: string
  previousState: VoiceSessionState
}

export interface VoiceStateChangeEvent {
  state: VoiceSessionState
  previousState: VoiceSessionState
}

export interface VoiceSpeechStartEvent {
  sampleOffset: number
}

export type VoiceSttAdapter =
  | Whisper
  | Moonshine
  | { encode (...args: unknown[]): unknown; decode (...args: unknown[]): unknown }
  | ((samples: Float32Array, options: { sampleRate: number; signal: AbortSignal }) => Promise<string | { text: string }> | string | { text: string })
  | { transcribe (samples: Float32Array, options: { sampleRate: number; signal: AbortSignal }): Promise<string | { text: string }> | string | { text: string } }

export type VoiceTtsAdapter =
  | TtsPipeline
  | TtsModelLike
  | ((text: string, options: { voice: TtsVoiceSpec; speed: number; signal: AbortSignal }) => AsyncIterable<Partial<SynthesizeStreamChunk> & { audio?: Float32Array; samples?: Float32Array }>)
  | { synthesizeStream?: (text: string, options: { voice: TtsVoiceSpec; speed: number; signal: AbortSignal }) => AsyncIterable<Partial<SynthesizeStreamChunk> & { audio?: Float32Array; samples?: Float32Array }>; stream?: (text: string, options: { voice: TtsVoiceSpec; speed: number; signal: AbortSignal }) => AsyncIterable<Partial<SynthesizeStreamChunk> & { audio?: Float32Array; samples?: Float32Array }> }

export interface VoiceSessionOptions {
  sampleRate?: number
  vad?: VADStream | null
  vadOptions?: VadOptions
  sttModel?: string
  stt?: VoiceSttAdapter | null
  sttLoadOptions?: LoadWhisperOptions & LoadMoonshineOptions
  ttsModel?: string
  tts?: VoiceTtsAdapter | null
  ttsLoadOptions?: LoadKokoroOptions
  voice?: string
  speed?: number
  onTurn?: VoiceOnTurnHandler
  speaker?: VoiceSpeakerSink | null
  play?: boolean
  spawnImpl?: SpawnImpl
  bargeInOnSpeechStart?: boolean
  onSpeechStart?: (event: VoiceSpeechStartEvent) => void
  onTranscript?: (event: VoiceTranscriptEvent) => void
  onResponseChunk?: (event: VoiceResponseChunkEvent) => void
  onAudioOutput?: (event: VoiceAudioOutputEvent) => void
  onBargeIn?: (event: VoiceBargeInEvent) => void
  onStateChange?: (event: VoiceStateChangeEvent) => void
  onError?: (error: Error, context: { turnId: number; phase: string }) => void
}

export interface PushAudioResult {
  segments: SpeechSegment[]
  bargedIn: boolean
  activeTurnId: number | null
}

export interface VoiceSayOptions {
  voice?: string
  speed?: number
}

export interface VoiceTurnResult {
  turnId: number
  transcript: string
  responseText: string
  interrupted: boolean
  audioChunks: VoiceAudioOutputEvent[]
}

export type DuplexInputFormat = 'f32le' | 's16le' | 'wav'

export interface RunDuplexStreamOptions extends VoiceSessionOptions {
  session?: VoiceSession | null
  inputFormat?: DuplexInputFormat
  yieldBetweenChunks?: boolean
}

export interface DuplexStreamResult {
  history: VoiceHistoryEntry[]
  transcripts: VoiceTranscriptEvent[]
  responses: VoiceHistoryEntry[]
  audioOutputs: VoiceAudioOutputEvent[]
  bargeIns: VoiceBargeInEvent[]
}

export declare function extractSpeakableClauses (
  buffer: string,
  flush?: boolean
): { clauses: string[]; remaining: string }

export declare class VoiceSession extends EventEmitter {
  readonly vad: VADStream
  readonly sampleRate: number
  readonly sttModel: string
  readonly ttsModel: string
  readonly voice: string
  readonly speed: number
  readonly history: VoiceHistoryEntry[]
  readonly state: VoiceSessionState
  readonly disposed: boolean
  readonly activeTurnId: number | null
  constructor (options?: VoiceSessionOptions)
  pushAudio (chunk: Float32Array): Promise<PushAudioResult>
  say (text: string, options?: VoiceSayOptions): Promise<VoiceTurnResult>
  speak (text: string, options?: VoiceSayOptions): Promise<VoiceTurnResult>
  interrupt (reason?: string): boolean
  waitForIdle (): Promise<void>
  flush (): Promise<SpeechSegment[]>
  close (): boolean
  closeAsync (): Promise<boolean>
  dispose (): boolean
  [Symbol.dispose] (): void
  [Symbol.asyncDispose] (): Promise<void>
}

export declare function createVoiceSession (options?: VoiceSessionOptions): VoiceSession

export declare function runDuplexStream (
  audioIterable: AsyncIterable<Float32Array | Uint8Array> | Iterable<Float32Array | Uint8Array>,
  options?: RunDuplexStreamOptions
): Promise<DuplexStreamResult>
