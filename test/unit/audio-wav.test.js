import assert from 'node:assert/strict'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { describe, it } from 'node:test'
import { MLXError } from 'mlx-core'
import {
  version,
  decodeWav,
  encodeWav,
  loadWav,
  saveWav
} from 'mlx-audio'
import * as wavSubpath from 'mlx-audio/wav'
import {
  assertBoolean,
  assertFiniteNumber,
  assertFloat32Samples,
  assertNonNegativeInt,
  assertPositiveInt,
  assertSafePath,
  ensurePlainOptions,
  isPlainObject
} from '../../packages/audio/lib/_internal.js'

function writeFourCC (u8, offset, tag) {
  u8[offset] = tag.charCodeAt(0)
  u8[offset + 1] = tag.charCodeAt(1)
  u8[offset + 2] = tag.charCodeAt(2)
  u8[offset + 3] = tag.charCodeAt(3)
}

function buildCustomWav ({
  formatTag = 1,
  channels = 1,
  sampleRate = 16000,
  bitsPerSample = 16,
  extensibleSubFormat = null,
  extensibleBadGuid = false,
  fmtSizeOverride = null,
  prependJunkOdd = false,
  trailingOddBeforeEof = false,
  dataBytes = new Uint8Array(4)
}) {
  const isExt = formatTag === 0xFFFE
  const fmtSize = fmtSizeOverride !== null ? fmtSizeOverride : (isExt ? 40 : 16)
  const junkChunkLen = prependJunkOdd ? (8 + 3 + 1) : 0
  const dataChunkLen = 8 + dataBytes.byteLength + ((dataBytes.byteLength & 1) === 1 && trailingOddBeforeEof ? 0 : 0)
  const total = 12 + junkChunkLen + 8 + fmtSize + dataChunkLen
  const out = new Uint8Array(total)
  const view = new DataView(out.buffer)

  writeFourCC(out, 0, 'RIFF')
  view.setUint32(4, total - 8, true)
  writeFourCC(out, 8, 'WAVE')

  let cursor = 12
  if (prependJunkOdd) {
    writeFourCC(out, cursor, 'JUNK')
    view.setUint32(cursor + 4, 3, true)
    out[cursor + 8] = 1
    out[cursor + 9] = 2
    out[cursor + 10] = 3
    cursor += 12
  }

  writeFourCC(out, cursor, 'fmt ')
  view.setUint32(cursor + 4, fmtSize, true)
  if (fmtSize >= 16) {
    view.setUint16(cursor + 8, formatTag, true)
    view.setUint16(cursor + 10, channels, true)
    view.setUint32(cursor + 12, sampleRate, true)
    const blockAlign = channels * Math.max(1, bitsPerSample >>> 3)
    view.setUint32(cursor + 16, sampleRate * blockAlign, true)
    view.setUint16(cursor + 20, blockAlign, true)
    view.setUint16(cursor + 22, bitsPerSample, true)
  }
  if (isExt && fmtSize >= 40) {
    view.setUint16(cursor + 24, 22, true)
    view.setUint16(cursor + 26, bitsPerSample, true)
    view.setUint32(cursor + 28, 0x3, true)
    view.setUint16(cursor + 32, extensibleSubFormat ?? 1, true)
    const tail = extensibleBadGuid
      ? [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E]
      : [0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]
    for (let i = 0; i < 14; i++) {
      out[cursor + 34 + i] = tail[i]
    }
  }
  cursor += 8 + fmtSize

  writeFourCC(out, cursor, 'data')
  view.setUint32(cursor + 4, dataBytes.byteLength, true)
  out.set(dataBytes, cursor + 8)
  return out
}

describe('mlx-audio RIFF/WAVE codec & internal validators', () => {
  it('exposes matching barrel and subpath exports', () => {
    const expectedVersion = createRequire(import.meta.url)('../../packages/audio/package.json').version
    assert.equal(version, expectedVersion)
    assert.equal(wavSubpath.decodeWav, decodeWav)
    assert.equal(wavSubpath.encodeWav, encodeWav)
    assert.equal(wavSubpath.loadWav, loadWav)
    assert.equal(wavSubpath.saveWav, saveWav)
  })

  it('validates internal option, path, numeric, boolean, and Float32Array guards', () => {
    assert.equal(isPlainObject({}), true)
    assert.equal(isPlainObject(Object.create(null)), true)
    assert.equal(isPlainObject(null), false)
    assert.equal(isPlainObject([]), false)
    assert.equal(isPlainObject(new Date()), false)

    assert.deepEqual(ensurePlainOptions(undefined, 'fn'), {})
    assert.throws(() => ensurePlainOptions('bad', 'fn'), MLXError)

    assert.equal(assertSafePath('~', 'fn'), os.homedir())
    assert.equal(assertSafePath('~/clip.wav', 'fn'), path.join(os.homedir(), 'clip.wav'))
    assert.equal(assertSafePath('relative.wav', 'fn'), path.resolve('relative.wav'))
    assert.throws(() => assertSafePath('', 'fn'), MLXError)
    assert.throws(() => assertSafePath('bad\0.wav', 'fn'), MLXError)
    assert.throws(() => assertSafePath(123, 'fn'), MLXError)

    assert.equal(assertPositiveInt(16000, 'fn', 'sr'), 16000)
    assert.throws(() => assertPositiveInt(0, 'fn', 'sr'), MLXError)
    assert.throws(() => assertPositiveInt(1.5, 'fn', 'sr'), MLXError)

    assert.equal(assertNonNegativeInt(0, 'fn', 'pad'), 0)
    assert.throws(() => assertNonNegativeInt(-1, 'fn', 'pad'), MLXError)

    assert.equal(assertFiniteNumber(-1.5, 'fn', 'db'), -1.5)
    assert.throws(() => assertFiniteNumber(NaN, 'fn', 'db'), MLXError)
    assert.throws(() => assertFiniteNumber('1', 'fn', 'db'), MLXError)

    assert.equal(assertBoolean(true, 'fn', 'mono'), true)
    assert.throws(() => assertBoolean(1, 'fn', 'mono'), MLXError)

    const s = new Float32Array([0.1, -0.1])
    assert.equal(assertFloat32Samples(s, 'fn'), s)
    assert.throws(() => assertFloat32Samples([0.1], 'fn'), MLXError)
  })

  it('roundtrips 16-bit PCM and 32-bit IEEE float stereo/mono WAV with clamping & ArrayBuffer/DataView inputs', () => {
    const src = new Float32Array([-1.5, -0.5, 0.0, 0.5, 1.5, 0.25])
    const wav16 = encodeWav(src, { sampleRate: 24000, channels: 2, bitDepth: 16 })
    const dec16 = decodeWav(wav16.buffer)
    assert.equal(dec16.sampleRate, 24000)
    assert.equal(dec16.channels, 2)
    assert.equal(dec16.bitDepth, 16)
    assert.equal(dec16.duration, 3 / 24000)
    assert.ok(Math.abs(dec16.samples[0] - (-1.0)) < 1e-4)
    assert.ok(Math.abs(dec16.samples[4] - (32767 / 32768)) < 1e-4)

    // Decode with DataView (ArrayBufferView branch) and mono downmix
    const dv = new DataView(wav16.buffer, wav16.byteOffset, wav16.byteLength)
    const decMono = decodeWav(dv, { mono: true })
    assert.equal(decMono.channels, 1)
    assert.equal(decMono.samples.length, 3)
    assert.ok(Math.abs(decMono.samples[0] - (-0.75)) < 1e-3)

    // Mono=true on already-mono WAV preserves 1 channel
    const monoWav = encodeWav(new Float32Array([0.125, -0.25]))
    const monoDec = decodeWav(monoWav, { mono: true })
    assert.equal(monoDec.channels, 1)
    assert.equal(monoDec.sampleRate, 16000)

    // 32-bit float exact roundtrip
    const wav32 = encodeWav(src, { sampleRate: 48000, channels: 2, bitDepth: 32 })
    const dec32 = decodeWav(wav32)
    assert.equal(dec32.bitDepth, 32)
    assert.deepEqual(Array.from(dec32.samples), Array.from(src))
  })

  it('decodes 8-bit, 24-bit, and 32-bit signed PCM + WAVE_FORMAT_EXTENSIBLE + odd JUNK chunks', () => {
    // 8-bit unsigned PCM: 0 -> -1.0, 128 -> 0.0, 255 -> 127/128
    const u8Wav = buildCustomWav({
      formatTag: 1,
      bitsPerSample: 8,
      prependJunkOdd: true,
      dataBytes: new Uint8Array([0, 128, 255])
    })
    const d8 = decodeWav(u8Wav)
    assert.equal(d8.bitDepth, 8)
    assert.equal(d8.samples[0], -1)
    assert.equal(d8.samples[1], 0)
    assert.equal(d8.samples[2], 127 / 128)

    // 24-bit signed PCM: -8388608 (0x800000) and +4194304 (0x400000)
    const pcm24Bytes = new Uint8Array([
      0x00, 0x00, 0x80,
      0x00, 0x00, 0x40
    ])
    const wav24 = buildCustomWav({
      formatTag: 0xFFFE,
      extensibleSubFormat: 1,
      bitsPerSample: 24,
      dataBytes: pcm24Bytes
    })
    const d24 = decodeWav(wav24)
    assert.equal(d24.bitDepth, 24)
    assert.equal(d24.samples[0], -1.0)
    assert.equal(d24.samples[1], 0.5)

    // 32-bit signed PCM
    const pcm32Buf = new Uint8Array(8)
    const pcm32View = new DataView(pcm32Buf.buffer)
    pcm32View.setInt32(0, -2147483648, true)
    pcm32View.setInt32(4, 1073741824, true)
    const wav32Pcm = buildCustomWav({
      formatTag: 1,
      bitsPerSample: 32,
      dataBytes: pcm32Buf
    })
    const d32Pcm = decodeWav(wav32Pcm)
    assert.equal(d32Pcm.samples[0], -1.0)
    assert.equal(d32Pcm.samples[1], 0.5)

    // WAVE_FORMAT_EXTENSIBLE IEEE float
    const f32Buf = new Uint8Array(4)
    new DataView(f32Buf.buffer).setFloat32(0, 0.375, true)
    const wavExtFloat = buildCustomWav({
      formatTag: 0xFFFE,
      extensibleSubFormat: 3,
      bitsPerSample: 32,
      dataBytes: f32Buf
    })
    const dExtFloat = decodeWav(wavExtFloat)
    assert.equal(dExtFloat.samples[0], 0.375)
  })

  it('rejects malformed RIFF headers, truncated chunks, unsupported formats, and invalid encodeWav arguments', () => {
    assert.throws(() => decodeWav('not-bytes'), MLXError)
    assert.throws(() => decodeWav(new Uint8Array(8)), MLXError)

    const badMagic = encodeWav(new Float32Array([0]))
    badMagic[0] = 0x00
    assert.throws(() => decodeWav(badMagic), MLXError)

    const badWave = encodeWav(new Float32Array([0]))
    badWave[8] = 0x00
    assert.throws(() => decodeWav(badWave), MLXError)

    // Truncated chunk header (< 8 trailing bytes)
    const truncChunkHdr = new Uint8Array(16)
    writeFourCC(truncChunkHdr, 0, 'RIFF')
    writeFourCC(truncChunkHdr, 8, 'WAVE')
    assert.throws(() => decodeWav(truncChunkHdr), MLXError)

    // Chunk size exceeds buffer bounds
    const overChunk = new Uint8Array(20)
    writeFourCC(overChunk, 0, 'RIFF')
    writeFourCC(overChunk, 8, 'WAVE')
    writeFourCC(overChunk, 12, 'fmt ')
    new DataView(overChunk.buffer).setUint32(16, 100, true)
    assert.throws(() => decodeWav(overChunk), MLXError)

    // fmt chunk < 16 bytes
    assert.throws(() => decodeWav(buildCustomWav({ fmtSizeOverride: 12 })), MLXError)

    // channels = 0 or sampleRate = 0
    assert.throws(() => decodeWav(buildCustomWav({ channels: 0 })), MLXError)
    assert.throws(() => decodeWav(buildCustomWav({ sampleRate: 0 })), MLXError)

    // Truncated WAVE_FORMAT_EXTENSIBLE (< 40 bytes) & bad GUID
    assert.throws(
      () => decodeWav(buildCustomWav({ formatTag: 0xFFFE, fmtSizeOverride: 20 })),
      MLXError
    )
    assert.throws(
      () => decodeWav(buildCustomWav({ formatTag: 0xFFFE, extensibleBadGuid: true })),
      MLXError
    )

    // Unsupported PCM bit depth, float bit depth, and compressed format tag (mu-law 0x0007)
    assert.throws(() => decodeWav(buildCustomWav({ formatTag: 1, bitsPerSample: 12 })), MLXError)
    assert.throws(() => decodeWav(buildCustomWav({ formatTag: 3, bitsPerSample: 64 })), MLXError)
    assert.throws(() => decodeWav(buildCustomWav({ formatTag: 7, bitsPerSample: 8 })), MLXError)

    // data chunk before fmt chunk
    const dataFirst = new Uint8Array(24)
    writeFourCC(dataFirst, 0, 'RIFF')
    writeFourCC(dataFirst, 8, 'WAVE')
    writeFourCC(dataFirst, 12, 'data')
    new DataView(dataFirst.buffer).setUint32(16, 4, true)
    assert.throws(() => decodeWav(dataFirst), MLXError)

    // Missing data chunk (and trailing odd-length chunk at exact EOF without pad byte)
    const noDataOddEof = new Uint8Array(12 + 8 + 3)
    writeFourCC(noDataOddEof, 0, 'RIFF')
    writeFourCC(noDataOddEof, 8, 'WAVE')
    writeFourCC(noDataOddEof, 12, 'JUNK')
    new DataView(noDataOddEof.buffer).setUint32(16, 3, true)
    assert.throws(() => decodeWav(noDataOddEof), MLXError)

    // Unaligned data chunk byte length (3 bytes for 16-bit mono)
    assert.throws(
      () => decodeWav(buildCustomWav({ bitsPerSample: 16, dataBytes: new Uint8Array(3) })),
      MLXError
    )

    // encodeWav errors
    assert.throws(() => encodeWav(new Float32Array([0]), { bitDepth: 24 }), MLXError)
    assert.throws(() => encodeWav(new Float32Array([0, 1, 2]), { channels: 2 }), MLXError)
  })

  it('saves and loads WAV files atomically and wraps I/O failures in MLXError', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-audio-wav-'))
    try {
      const outPath = path.join(tmpDir, 'tone.wav')
      const samples = new Float32Array([0.25, -0.5, 0.75, -0.25])
      await saveWav(outPath, samples, { sampleRate: 16000, channels: 1, bitDepth: 32 })

      const loaded = await loadWav(outPath)
      assert.equal(loaded.sampleRate, 16000)
      assert.deepEqual(Array.from(loaded.samples), Array.from(samples))

      // Missing file on loadWav
      await assert.rejects(
        () => loadWav(path.join(tmpDir, 'missing.wav')),
        err => err instanceof MLXError && err.code === 'MLX_ERR_IO'
      )

      // Non-existent parent directory on saveWav triggers atomic temp cleanup & MLXError
      await assert.rejects(
        () => saveWav(path.join(tmpDir, 'no-such-dir', 'out.wav'), samples),
        err => err instanceof MLXError && err.code === 'MLX_ERR_IO'
      )
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})
