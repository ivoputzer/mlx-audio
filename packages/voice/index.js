import { createRequire } from 'node:module'

export const { version } = createRequire(import.meta.url)('./package.json')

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
