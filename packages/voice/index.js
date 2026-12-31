export const version = '0.1.0'

export {
  DEFAULT_VOICE_STT_MODEL,
  extractSpeakableClauses,
  VoiceSession,
  createVoiceSession,
  runDuplexStream
} from './lib/session.js'

export {
  runVoiceCli
} from './lib/cli.js'
