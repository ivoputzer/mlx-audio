export declare const version: string

export {
  DEFAULT_VOICE_STT_MODEL,
  extractSpeakableClauses,
  VoiceSession,
  createVoiceSession,
  runDuplexStream
} from './lib/session.js'

export type {
  VoiceSessionState,
  VoiceHistoryEntry,
  VoiceTurnContext,
  VoiceTurnReply,
  VoiceOnTurnHandler,
  VoiceSpeakerContext,
  VoiceSpeakerSink,
  VoiceAudioOutputEvent,
  VoiceTranscriptEvent,
  VoiceResponseChunkEvent,
  VoiceBargeInEvent,
  VoiceStateChangeEvent,
  VoiceSpeechStartEvent,
  VoiceSttAdapter,
  VoiceTtsAdapter,
  VoiceSessionOptions,
  PushAudioResult,
  VoiceSayOptions,
  VoiceTurnResult,
  DuplexInputFormat,
  RunDuplexStreamOptions,
  DuplexStreamResult
} from './lib/session.js'

export {
  runVoiceCli
} from './lib/cli.js'

export type {
  VoiceCliIo,
  RunVoiceCliConfig
} from './lib/cli.js'
