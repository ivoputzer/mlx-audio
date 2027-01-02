import { createRequire } from 'node:module'

export const { version } = createRequire(import.meta.url)('./package.json')

export * from 'mlx-stt/moonshine'

export {
  formatTimestamp,
  formatTxt,
  formatSrt,
  formatVtt,
  formatJson,
  formatTranscription,
  SttPipeline,
  loadModel,
  loadSttModel,
  transcribe,
  runCli
} from 'mlx-stt'
