import { ERR_CODES, MLXError } from 'mlx-core'

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function assertResultObject (result, fnName) {
  if (!isPlainObject(result)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() result must be a plain transcription result object`)
  }
}

export function formatTimestamp (seconds, options = {}) {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `formatTimestamp() seconds must be a finite number, received ${String(seconds)}`
    )
  }
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'formatTimestamp() options must be a plain object')
  }
  const separator = options.separator === undefined ? ',' : String(options.separator)

  const totalMs = Math.round(Math.max(0, seconds) * 1000)
  const ms = totalMs % 1000
  const totalSec = Math.floor(totalMs / 1000)
  const sec = totalSec % 60
  const totalMin = Math.floor(totalSec / 60)
  const min = totalMin % 60
  const hours = Math.floor(totalMin / 60)

  const hh = String(hours).padStart(2, '0')
  const mm = String(min).padStart(2, '0')
  const ss = String(sec).padStart(2, '0')
  const mmm = String(ms).padStart(3, '0')
  return `${hh}:${mm}:${ss}${separator}${mmm}`
}

export function formatTxt (result) {
  assertResultObject(result, 'formatTxt')
  if (Array.isArray(result.segments) && result.segments.length > 0) {
    const lines = result.segments
      .map(s => String(s.text ?? '').trim())
      .filter(l => l.length > 0)
    if (lines.length > 0) {
      return `${lines.join('\n')}\n`
    }
  }
  const text = String(result.text ?? '').trim()
  return text.length > 0 ? `${text}\n` : ''
}

export function formatSrt (result, options = {}) {
  assertResultObject(result, 'formatSrt')
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'formatSrt() options must be a plain object')
  }
  const useWordTimestamps = options.wordTimestamps !== false
  const wordLevel = Boolean(options.wordLevel ?? false)
  const segments = Array.isArray(result.segments) ? result.segments : []
  const cues = []
  let cueIndex = 1

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i]
    const text = String(seg.text ?? '').trim()
    if (text.length === 0) continue

    if (useWordTimestamps && Array.isArray(seg.words) && seg.words.length > 0) {
      const cleanWords = seg.words
        .map(w => ({ word: String(w.word ?? '').trim(), start: w.start, end: w.end }))
        .filter(w => w.word.length > 0)

      if (cleanWords.length > 0) {
        if (wordLevel) {
          for (let w = 0; w < cleanWords.length; w++) {
            const item = cleanWords[w]
            const startStr = formatTimestamp(item.start, { separator: ',' })
            const endStr = formatTimestamp(Math.max(item.start, item.end), { separator: ',' })
            cues.push(`${cueIndex++}\n${startStr} --> ${endStr}\n${item.word}`)
          }
        } else {
          for (let w = 0; w < cleanWords.length; w++) {
            const item = cleanWords[w]
            const startStr = formatTimestamp(item.start, { separator: ',' })
            const endStr = formatTimestamp(Math.max(item.start, item.end), { separator: ',' })
            const highlighted = cleanWords
              .map((cw, idx) => (idx === w ? `<u>${cw.word}</u>` : cw.word))
              .join(' ')
            cues.push(`${cueIndex++}\n${startStr} --> ${endStr}\n${highlighted}`)
          }
        }
        continue
      }
    }

    const startStr = formatTimestamp(seg.start, { separator: ',' })
    const endStr = formatTimestamp(Math.max(seg.start, seg.end), { separator: ',' })
    cues.push(`${cueIndex++}\n${startStr} --> ${endStr}\n${text}`)
  }

  return cues.length > 0 ? `${cues.join('\n\n')}\n` : ''
}

export function formatVtt (result, options = {}) {
  assertResultObject(result, 'formatVtt')
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'formatVtt() options must be a plain object')
  }
  const useWordTimestamps = options.wordTimestamps !== false
  const wordLevel = Boolean(options.wordLevel ?? false)
  const segments = Array.isArray(result.segments) ? result.segments : []
  const cues = []

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i]
    const text = String(seg.text ?? '').trim()
    if (text.length === 0) continue

    if (useWordTimestamps && Array.isArray(seg.words) && seg.words.length > 0) {
      const cleanWords = seg.words
        .map(w => ({ word: String(w.word ?? '').trim(), start: w.start, end: w.end }))
        .filter(w => w.word.length > 0)

      if (cleanWords.length > 0) {
        if (wordLevel) {
          for (let w = 0; w < cleanWords.length; w++) {
            const item = cleanWords[w]
            const startStr = formatTimestamp(item.start, { separator: '.' })
            const endStr = formatTimestamp(Math.max(item.start, item.end), { separator: '.' })
            cues.push(`${startStr} --> ${endStr}\n${item.word}`)
          }
        } else {
          const startStr = formatTimestamp(seg.start, { separator: '.' })
          const endStr = formatTimestamp(Math.max(seg.start, seg.end), { separator: '.' })
          const inlineTagged = cleanWords
            .map(w => `<${formatTimestamp(w.start, { separator: '.' })}>${w.word}`)
            .join(' ')
          cues.push(`${startStr} --> ${endStr}\n${inlineTagged}`)
        }
        continue
      }
    }

    const startStr = formatTimestamp(seg.start, { separator: '.' })
    const endStr = formatTimestamp(Math.max(seg.start, seg.end), { separator: '.' })
    cues.push(`${startStr} --> ${endStr}\n${text}`)
  }

  return cues.length > 0 ? `WEBVTT\n\n${cues.join('\n\n')}\n` : 'WEBVTT\n'
}

export function formatJson (result, options = {}) {
  assertResultObject(result, 'formatJson')
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'formatJson() options must be a plain object')
  }
  const indent = options.indent === undefined ? 2 : options.indent
  const payload = {
    text: String(result.text ?? ''),
    language: String(result.language ?? 'en'),
    duration: Number(result.duration ?? 0),
    segments: Array.isArray(result.segments) ? result.segments : []
  }
  return `${JSON.stringify(payload, null, indent)}\n`
}

export function formatTranscription (result, format, options = {}) {
  switch (format) {
    case 'txt':
      return formatTxt(result)
    case 'srt':
      return formatSrt(result, options)
    case 'vtt':
      return formatVtt(result, options)
    case 'json':
      return formatJson(result, options)
    default:
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Unsupported output format "${String(format)}"; expected "txt", "srt", "vtt", or "json"`
      )
  }
}
