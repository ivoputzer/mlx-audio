import crypto from 'node:crypto'
import fs from 'node:fs/promises'
import path from 'node:path'
import { ERR_CODES, MLXError } from 'mlx-core'
import {
  assertBoolean,
  assertFloat32Samples,
  assertPositiveInt,
  assertSafePath,
  ensurePlainOptions
} from './_internal.js'

const WAVE_FORMAT_PCM = 0x0001
const WAVE_FORMAT_IEEE_FLOAT = 0x0003
const WAVE_FORMAT_EXTENSIBLE = 0xFFFE

const EXTENSIBLE_GUID_TAIL = new Uint8Array([
  0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00,
  0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
])

function toUint8View (bytes) {
  if (bytes instanceof Uint8Array) {
    return bytes
  }
  if (bytes instanceof ArrayBuffer) {
    return new Uint8Array(bytes)
  }
  if (ArrayBuffer.isView(bytes)) {
    return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'decodeWav() expects a Uint8Array, ArrayBuffer, or ArrayBufferView'
  )
}

function readFourCC (u8, offset) {
  return String.fromCharCode(
    u8[offset],
    u8[offset + 1],
    u8[offset + 2],
    u8[offset + 3]
  )
}

function writeFourCC (u8, offset, tag) {
  u8[offset] = tag.charCodeAt(0)
  u8[offset + 1] = tag.charCodeAt(1)
  u8[offset + 2] = tag.charCodeAt(2)
  u8[offset + 3] = tag.charCodeAt(3)
}

function matchesExtensibleTail (u8, guidOffset) {
  for (let i = 0; i < 14; i++) {
    if (u8[guidOffset + 2 + i] !== EXTENSIBLE_GUID_TAIL[i]) {
      return false
    }
  }
  return true
}

export function decodeWav (bytes, options = {}) {
  const u8 = toUint8View(bytes)
  const opts = ensurePlainOptions(options, 'decodeWav')
  const mono = opts.mono === undefined ? false : assertBoolean(opts.mono, 'decodeWav', 'mono')

  if (u8.byteLength < 12) {
    throw new MLXError(ERR_CODES.IO, `decodeWav() truncated RIFF header (${u8.byteLength} bytes)`)
  }

  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength)
  if (readFourCC(u8, 0) !== 'RIFF' || readFourCC(u8, 8) !== 'WAVE') {
    throw new MLXError(ERR_CODES.IO, 'decodeWav() invalid RIFF/WAVE magic signature')
  }

  let fmt = null
  let dataOffset = -1
  let dataLength = -1
  let cursor = 12

  while (cursor < u8.byteLength) {
    if (cursor + 8 > u8.byteLength) {
      throw new MLXError(ERR_CODES.IO, 'decodeWav() truncated RIFF chunk header')
    }
    const chunkId = readFourCC(u8, cursor)
    const chunkSize = view.getUint32(cursor + 4, true)
    const payloadStart = cursor + 8
    const payloadEnd = payloadStart + chunkSize
    if (payloadEnd > u8.byteLength) {
      throw new MLXError(
        ERR_CODES.IO,
        `decodeWav() chunk "${chunkId}" length (${chunkSize}) exceeds buffer bounds`
      )
    }

    if (chunkId === 'fmt ') {
      if (chunkSize < 16) {
        throw new MLXError(ERR_CODES.IO, `decodeWav() invalid "fmt " chunk size (${chunkSize})`)
      }
      let formatTag = view.getUint16(payloadStart, true)
      const channels = view.getUint16(payloadStart + 2, true)
      const sampleRate = view.getUint32(payloadStart + 4, true)
      const bitsPerSample = view.getUint16(payloadStart + 14, true)

      if (channels < 1 || sampleRate < 1) {
        throw new MLXError(
          ERR_CODES.IO,
          `decodeWav() invalid channels (${channels}) or sampleRate (${sampleRate})`
        )
      }

      if (formatTag === WAVE_FORMAT_EXTENSIBLE) {
        if (chunkSize < 40) {
          throw new MLXError(
            ERR_CODES.IO,
            `decodeWav() truncated WAVE_FORMAT_EXTENSIBLE "fmt " chunk (${chunkSize} bytes)`
          )
        }
        const guidOffset = payloadStart + 24
        if (!matchesExtensibleTail(u8, guidOffset)) {
          throw new MLXError(
            ERR_CODES.INVALID_DTYPE,
            'decodeWav() unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID'
          )
        }
        formatTag = view.getUint16(guidOffset, true)
      }

      if (formatTag === WAVE_FORMAT_PCM) {
        if (bitsPerSample !== 8 && bitsPerSample !== 16 && bitsPerSample !== 24 && bitsPerSample !== 32) {
          throw new MLXError(
            ERR_CODES.INVALID_DTYPE,
            `decodeWav() unsupported PCM bit depth (${bitsPerSample}); expected 8, 16, 24, or 32`
          )
        }
      } else if (formatTag === WAVE_FORMAT_IEEE_FLOAT) {
        if (bitsPerSample !== 32) {
          throw new MLXError(
            ERR_CODES.INVALID_DTYPE,
            `decodeWav() unsupported IEEE float bit depth (${bitsPerSample}); expected 32`
          )
        }
      } else {
        throw new MLXError(
          ERR_CODES.INVALID_DTYPE,
          `decodeWav() unsupported WAV compression format tag (0x${formatTag.toString(16).padStart(4, '0')})`
        )
      }

      fmt = { formatTag, channels, sampleRate, bitsPerSample }
    } else if (chunkId === 'data') {
      if (fmt === null) {
        throw new MLXError(ERR_CODES.IO, 'decodeWav() encountered "data" chunk before "fmt " chunk')
      }
      dataOffset = payloadStart
      dataLength = chunkSize
      break
    }

    const pad = (chunkSize & 1) === 1 && payloadEnd < u8.byteLength ? 1 : 0
    cursor = payloadEnd + pad
  }

  if (fmt === null || dataOffset < 0) {
    throw new MLXError(ERR_CODES.IO, 'decodeWav() missing required "fmt " or "data" chunk')
  }

  const bytesPerSample = fmt.bitsPerSample >>> 3
  const frameBytes = fmt.channels * bytesPerSample
  if (dataLength % frameBytes !== 0) {
    throw new MLXError(
      ERR_CODES.IO,
      `decodeWav() "data" byte length (${dataLength}) is not aligned to frame size (${frameBytes})`
    )
  }

  const numFrames = dataLength / frameBytes
  const totalSamples = numFrames * fmt.channels
  const interleaved = new Float32Array(totalSamples)
  let p = dataOffset

  if (fmt.formatTag === WAVE_FORMAT_IEEE_FLOAT) {
    for (let i = 0; i < totalSamples; i++, p += 4) {
      interleaved[i] = view.getFloat32(p, true)
    }
  } else if (fmt.bitsPerSample === 8) {
    for (let i = 0; i < totalSamples; i++, p += 1) {
      interleaved[i] = (u8[p] - 128) / 128
    }
  } else if (fmt.bitsPerSample === 16) {
    for (let i = 0; i < totalSamples; i++, p += 2) {
      interleaved[i] = view.getInt16(p, true) / 32768
    }
  } else if (fmt.bitsPerSample === 24) {
    for (let i = 0; i < totalSamples; i++, p += 3) {
      const raw = u8[p] | (u8[p + 1] << 8) | (u8[p + 2] << 16)
      const signed = (raw & 0x800000) !== 0 ? (raw | ~0xFFFFFF) : raw
      interleaved[i] = signed / 8388608
    }
  } else {
    for (let i = 0; i < totalSamples; i++, p += 4) {
      interleaved[i] = view.getInt32(p, true) / 2147483648
    }
  }

  let outSamples = interleaved
  let outChannels = fmt.channels
  if (mono && fmt.channels > 1) {
    outSamples = new Float32Array(numFrames)
    const invCh = 1 / fmt.channels
    for (let f = 0; f < numFrames; f++) {
      let acc = 0
      const base = f * fmt.channels
      for (let c = 0; c < fmt.channels; c++) {
        acc += interleaved[base + c]
      }
      outSamples[f] = acc * invCh
    }
    outChannels = 1
  }

  return {
    samples: outSamples,
    sampleRate: fmt.sampleRate,
    channels: outChannels,
    bitDepth: fmt.bitsPerSample,
    duration: numFrames / fmt.sampleRate
  }
}

export async function loadWav (filePath, options = {}) {
  const resolved = assertSafePath(filePath, 'loadWav')
  let buf
  try {
    buf = await fs.readFile(resolved)
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `loadWav() failed to read "${resolved}": ${err.message}`,
      { cause: err }
    )
  }
  return decodeWav(buf, options)
}

export function encodeWav (samples, options = {}) {
  assertFloat32Samples(samples, 'encodeWav')
  const opts = ensurePlainOptions(options, 'encodeWav')
  const sampleRate = opts.sampleRate === undefined
    ? 16000
    : assertPositiveInt(opts.sampleRate, 'encodeWav', 'sampleRate')
  const channels = opts.channels === undefined
    ? 1
    : assertPositiveInt(opts.channels, 'encodeWav', 'channels')
  const bitDepth = opts.bitDepth === undefined ? 16 : opts.bitDepth

  if (bitDepth !== 16 && bitDepth !== 32) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `encodeWav() bitDepth must be 16 (PCM) or 32 (IEEE float), received ${String(bitDepth)}`
    )
  }
  if (samples.length % channels !== 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `encodeWav() samples.length (${samples.length}) must be divisible by channels (${channels})`
    )
  }

  const bytesPerSample = bitDepth >>> 3
  const blockAlign = channels * bytesPerSample
  const byteRate = sampleRate * blockAlign
  const dataByteLength = samples.length * bytesPerSample
  const totalBytes = 44 + dataByteLength

  const out = new Uint8Array(totalBytes)
  const view = new DataView(out.buffer)

  writeFourCC(out, 0, 'RIFF')
  view.setUint32(4, 36 + dataByteLength, true)
  writeFourCC(out, 8, 'WAVE')
  writeFourCC(out, 12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, bitDepth === 32 ? WAVE_FORMAT_IEEE_FLOAT : WAVE_FORMAT_PCM, true)
  view.setUint16(22, channels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, byteRate, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, bitDepth, true)
  writeFourCC(out, 36, 'data')
  view.setUint32(40, dataByteLength, true)

  let offset = 44
  if (bitDepth === 32) {
    for (let i = 0; i < samples.length; i++, offset += 4) {
      view.setFloat32(offset, samples[i], true)
    }
  } else {
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const clamped = samples[i] < -1 ? -1 : (samples[i] > 1 ? 1 : samples[i])
      const pcm16 = clamped < 0
        ? Math.round(clamped * 32768)
        : Math.round(clamped * 32767)
      view.setInt16(offset, pcm16, true)
    }
  }

  return out
}

export async function saveWav (filePath, samples, options = {}) {
  const resolved = assertSafePath(filePath, 'saveWav')
  const encoded = encodeWav(samples, options)
  const dir = path.dirname(resolved)
  const base = path.basename(resolved)
  const nonce = crypto.randomBytes(6).toString('hex')
  const tmpPath = path.join(dir, `.${base}.${process.pid}.${nonce}.tmp`)

  try {
    await fs.writeFile(tmpPath, encoded)
    await fs.rename(tmpPath, resolved)
  } catch (err) {
    await fs.rm(tmpPath, { force: true })
    throw new MLXError(
      ERR_CODES.IO,
      `saveWav() failed to write "${resolved}": ${err.message}`,
      { cause: err }
    )
  }
}
