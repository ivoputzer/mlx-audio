import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { array, clearCache, evalSync, memorySnapshot, tidy, zeros } from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import { QuantizedEmbedding, quantize, saveWeights } from 'mlx-nn'
import { clearMelFilterCache, saveWav } from 'mlx-audio'
import { Whisper, bytesToUnicode, loadWhisper, transcribe as transcribeStt } from 'mlx-stt'
import { transcribe as transcribeWhisper } from 'mlx-whisper'
import { transcribe as transcribeMetal } from 'metal-stt'

randomSeed(2026)
tidy(() => evalSync(randomNormal([1])))
clearCache()
const baselineActive = memorySnapshot().active

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-whisper-e2e-'))

try {
  // 1. Build a miniature 4-bit quantized Whisper checkpoint + config.json + tokenizer.json in os.tmpdir()
  const config = {
    n_mels: 32,
    n_audio_ctx: 16,
    n_audio_state: 64,
    n_audio_head: 4,
    n_audio_layer: 1,
    n_vocab: 320,
    n_text_ctx: 24,
    n_text_state: 64,
    n_text_head: 4,
    n_text_layer: 1,
    quantization: { group_size: 32, bits: 4 }
  }

  const { byteToChar } = bytesToUnicode()
  const vocab = {}
  for (let b = 0; b < 256; b++) {
    vocab[byteToChar[b]] = b
  }

  fs.writeFileSync(path.join(tmpDir, 'config.json'), JSON.stringify(config, null, 2))
  fs.writeFileSync(
    path.join(tmpDir, 'tokenizer.json'),
    JSON.stringify({ model: { vocab, merges: [] }, added_tokens: [] })
  )

  {
    using builder = new Whisper(config)
    const tok = builder.tokenizer
    const nState = config.n_text_state
    const nCtx = config.n_text_ctx
    const nVocab = config.n_vocab

    for (const block of builder.decoder.blocks) {
      block.attn.out.update({ weight: zeros([nState, nState]), bias: zeros([nState]) }, { disposeOld: true })
      block.cross_attn.out.update({ weight: zeros([nState, nState]), bias: zeros([nState]) }, { disposeOld: true })
      block.mlp2.update({ weight: zeros([nState, nState * 4]), bias: zeros([nState]) }, { disposeOld: true })
    }

    const posData = new Float32Array(nCtx * nState)
    const embData = new Float32Array(nVocab * nState)
    for (let pos = 0; pos < Math.min(nCtx, nState / 2); pos++) {
      posData[pos * nState + (2 * pos)] = 50.0
      posData[pos * nState + (2 * pos + 1)] = -50.0
    }

    // Sculpt deterministic emission: <|0.00|> -> 'M' -> 'L' -> 'X' -> <|0.30|> -> <|endoftext|>
    const [mId, lId, xId] = tok.encode('MLX')
    const planned = [
      [0, tok.getLanguageToken('en')],
      [2, tok.timestampToToken(0.0)],
      [3, mId],
      [4, lId],
      [5, xId],
      [6, tok.timestampToToken(0.30)],
      [7, tok.eot]
    ]
    for (const [pos, id] of planned) {
      embData[id * nState + (2 * pos)] = 4.0
      embData[id * nState + (2 * pos + 1)] = -4.0
    }

    builder.decoder.update({
      positional_embedding: array(posData, [nCtx, nState]),
      'token_embedding.weight': array(embData, [nVocab, nState])
    }, { disposeOld: true })

    quantize(builder, { groupSize: 32, bits: 4, mode: 'affine' })
    await saveWeights(builder, path.join(tmpDir, 'model.safetensors'))
  }

  // Write a synthetic voiced WAV clip
  const wavPath = path.join(tmpDir, 'sample.wav')
  const pcm = new Float32Array(5120)
  for (let i = 0; i < pcm.length; i++) {
    pcm[i] = 0.4 * Math.sin((2 * Math.PI * 320 * i) / 16000)
  }
  await saveWav(wavPath, pcm, { sampleRate: 16000 })

  // 2. Load 4-bit quantized checkpoint and transcribe through mlx-stt, mlx-whisper, and metal-stt
  {
    using model = await loadWhisper(tmpDir)
    assert.ok(model.decoder.token_embedding instanceof QuantizedEmbedding)

    const result = await transcribeStt(wavPath, {
      modelInstance: model,
      noSpeechThreshold: null,
      logprobThreshold: null
    })
    assert.equal(result.language, 'en')
    assert.equal(result.text, 'MLX')
    assert.equal(result.segments.length, 1)

    const srt = await transcribeWhisper(wavPath, {
      modelInstance: model,
      format: 'srt',
      noSpeechThreshold: null,
      logprobThreshold: null
    })
    assert.ok(srt.includes('00:00:00,000 --> 00:00:00,300'))
    assert.ok(srt.includes('MLX'))

    const vtt = await transcribeMetal(wavPath, {
      modelInstance: model,
      format: 'vtt',
      noSpeechThreshold: null,
      logprobThreshold: null
    })
    assert.ok(vtt.startsWith('WEBVTT'))
    assert.ok(vtt.includes('MLX'))
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true })
}

clearMelFilterCache()
clearCache()
const activeDelta = memorySnapshot().active - baselineActive
assert.equal(activeDelta, 0, `Expected 0 B active memory delta, got ${activeDelta} B`)
console.log(`[03-whisper-tiny-synthetic-e2e] 4-bit Whisper loaded & transcribed "MLX" (SRT + VTT) | activeDelta=${activeDelta} B`)
