import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  concat,
  contiguous,
  evalSync,
  max,
  memorySnapshot,
  sub,
  tidy,
  transpose
} from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomNormal, randomSeed } from 'mlx-core/random'
import { QuantizedEmbedding, QuantizedLinear, quantize, saveWeights } from 'mlx-nn'
import { resolveModelDir } from 'mlx-nn/io'
import {
  AudioEncoder,
  MultiHeadCrossAttention,
  ResidualAttentionBlock,
  TextDecoder,
  Whisper,
  WhisperDecoderCache,
  WhisperTokenizer,
  loadWhisper,
  normalizeWhisperConfig,
  sanitizeWhisperWeights,
  sinusoids,
  transcribe
} from 'mlx-stt'
import * as whisperSubpath from 'mlx-stt/whisper'

const MINI_CFG = Object.freeze({
  n_mels: 16,
  n_audio_ctx: 12,
  n_audio_state: 32,
  n_audio_head: 4,
  n_audio_layer: 1,
  n_vocab: 320,
  n_text_ctx: 16,
  n_text_state: 32,
  n_text_head: 4,
  n_text_layer: 1
})

describe('mlx-stt Whisper mlx-nn architecture, cross-attention cache & weight loader', () => {
  let baselineMemory = 0

  before(() => {
    randomSeed(42)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    baselineMemory = memorySnapshot().active
  })

  after(() => {
    clearCache()
    assert.equal(
      memorySnapshot().active - baselineMemory,
      0,
      'Expected 0 B active Unified Memory leak in stt-whisper suite'
    )
  })

  it('exposes matching barrel and subpath exports and normalizes MLX & Hugging Face configs', () => {
    assert.equal(whisperSubpath.Whisper, Whisper)
    assert.equal(whisperSubpath.AudioEncoder, AudioEncoder)
    assert.equal(whisperSubpath.TextDecoder, TextDecoder)
    assert.equal(whisperSubpath.ResidualAttentionBlock, ResidualAttentionBlock)
    assert.equal(whisperSubpath.MultiHeadCrossAttention, MultiHeadCrossAttention)
    assert.equal(whisperSubpath.WhisperDecoderCache, WhisperDecoderCache)
    assert.equal(whisperSubpath.normalizeWhisperConfig, normalizeWhisperConfig)
    assert.equal(whisperSubpath.sanitizeWhisperWeights, sanitizeWhisperWeights)
    assert.equal(whisperSubpath.sinusoids, sinusoids)
    assert.equal(whisperSubpath.loadWhisper, loadWhisper)

    const defCfg = normalizeWhisperConfig({})
    assert.equal(defCfg.n_mels, 80)
    assert.equal(defCfg.n_vocab, 51865)
    assert.equal(defCfg.quantization, null)

    const hfCfg = normalizeWhisperConfig({
      num_mel_bins: 128,
      max_source_positions: 1500,
      d_model: 64,
      encoder_attention_heads: 4,
      encoder_layers: 2,
      vocab_size: 51866,
      max_target_positions: 448,
      decoder_attention_heads: 4,
      decoder_layers: 2,
      quantization_config: { group_size: 32, bits: 4 }
    })
    assert.equal(hfCfg.n_mels, 128)
    assert.equal(hfCfg.n_audio_state, 64)
    assert.equal(hfCfg.n_text_state, 64)
    assert.equal(hfCfg.n_vocab, 51866)
    assert.deepEqual(hfCfg.quantization, { group_size: 32, bits: 4 })

    const mlxQuantCfg = normalizeWhisperConfig({ quantization: { group_size: 64, bits: 8 } })
    assert.deepEqual(mlxQuantCfg.quantization, { group_size: 64, bits: 8 })

    // Validation errors
    assert.throws(() => normalizeWhisperConfig(null), MLXError)
    assert.throws(() => normalizeWhisperConfig([]), MLXError)
    assert.throws(() => normalizeWhisperConfig(new Date()), MLXError)
    assert.throws(() => normalizeWhisperConfig({ n_mels: 0 }), MLXError)
    assert.throws(() => normalizeWhisperConfig({ n_audio_state: 30, n_audio_head: 4 }), MLXError)
    assert.throws(() => normalizeWhisperConfig({ n_text_state: 30, n_text_head: 4 }), MLXError)
    assert.throws(() => sinusoids(10, 3), MLXError)
    assert.throws(() => new MultiHeadCrossAttention(30, 4), MLXError)

    using sin2 = sinusoids(4, 2)
    assert.deepEqual(sin2.shape, [4, 2])
    using standaloneAttn = new MultiHeadCrossAttention(16, 2)
    using standaloneEnc = new AudioEncoder(16, 8, 16, 2, 1)
    using standaloneDec = new TextDecoder(300, 8, 16, 2, 1)
    assert.equal(standaloneAttn.nState, 16)
    assert.equal(standaloneEnc.nState, 16)
    assert.equal(standaloneDec.nState, 16)
  })

  it('matches full forward pass vs step-by-step & multi-token cached decoding with static cross-attention cache', () => {
    using model = new Whisper(MINI_CFG, { dtype: 'float16' })
    assert.equal(model.isMultilingual, true)
    assert.ok(model.tokenizer instanceof WhisperTokenizer)

    const customTok = new WhisperTokenizer({ config: MINI_CFG })
    model.tokenizer = customTok
    assert.equal(model.tokenizer, customTok)

    // 24 mel frames -> conv2 stride 2 -> 12 audio frames (exact n_audio_ctx)
    using mel2d = randomNormal([24, 16], { dtype: 'float16' })
    using xaExact = model.encode(mel2d)
    assert.deepEqual(xaExact.shape, [1, 12, 32])

    // Shorter 16 mel frames -> 8 audio frames (< n_audio_ctx, exercises positional_embedding slice)
    using melShort3d = randomNormal([1, 16, 16], { dtype: 'float16' })
    using xa = model.encode(melShort3d)
    assert.deepEqual(xa.shape, [1, 8, 32])

    // Full 6-token sequence forward pass (both model(mel, tokens) and 1D tokens decode)
    const tokenArr = [257, 258, 260, 10, 20, 30]
    using tokens2d = array([tokenArr], { dtype: 'int32' })
    using tokens1d = array(tokenArr, { dtype: 'int32' })

    using fullLogits = model(melShort3d, tokens2d)
    using fullLogits1d = model.decode(tokens1d, xa)
    assert.deepEqual(fullLogits.shape, [1, 6, 320])
    assert.deepEqual(fullLogits1d.shape, [6, 320])

    // Cached incremental decoding:
    // Step 1: 3-token prompt prefill (offset=0, seqLen=3 -> 'causal')
    // Step 2: 2-token chunk (offset=3, seqLen=2 -> buildOffsetCausalMask)
    // Step 3: 1-token step (offset=5, seqLen=1 -> unmasked single token, reusing crossCache)
    using cache = model.createCache()
    assert.equal(cache.disposed, false)

    using p0 = array([tokenArr.slice(0, 3)], { dtype: 'int32' })
    using p1 = array([tokenArr.slice(3, 5)], { dtype: 'int32' })
    using p2 = array([tokenArr.slice(5, 6)], { dtype: 'int32' })

    using out0 = model.decode(p0, xa, { cache })
    const cachedCrossK = cache.crossCaches[0].keys
    assert.ok(cachedCrossK !== null)

    using out1 = model.decode(p1, xa, { cache })
    // Verify cross-attention keys were reused without recomputing!
    assert.equal(cache.crossCaches[0].keys, cachedCrossK)

    using out2 = model.decode(p2, xa, { cache })
    assert.equal(cache.offset, 6)

    const maxDiff = tidy(() => {
      const cat = concat([out0, out1, out2], { axis: 1 })
      return Number(max(sub(fullLogits, cat).abs()).item())
    })
    assert.ok(maxDiff < 5e-3, `Expected cached fp16 Whisper decode parity < 5e-3, got ${maxDiff}`)

    // Float32 offset causal mask branch + reset() + idempotent dispose()
    using modelFp32 = new Whisper({ ...MINI_CFG, n_vocab: 300, isMultilingual: false })
    using melFp32 = randomNormal([1, 16, 16])
    using xaFp32 = modelFp32.encode(melFp32)
    using cacheFp32 = modelFp32.createCache()
    using tokA = array([[1, 2]], { dtype: 'int32' })
    using tokB = array([[3, 4]], { dtype: 'int32' })
    using stepA = modelFp32.decode(tokA, xaFp32, { cache: cacheFp32 })
    using stepB = modelFp32.decode(tokB, xaFp32, { cache: cacheFp32 })
    evalSync(stepA, stepB)

    // Test cache.dispose() while populated with live keys/values (before reset)
    using cachePopulated = modelFp32.createCache()
    using stepPop = modelFp32.decode(tokA, xaFp32, { cache: cachePopulated })
    evalSync(stepPop)
    cachePopulated[Symbol.dispose]()
    assert.equal(cachePopulated.disposed, true)

    assert.equal(cacheFp32.reset(), cacheFp32)
    assert.equal(cacheFp32.offset, 0)
    assert.equal(cacheFp32.crossCaches[0].keys, null)
    assert.equal(cacheFp32.dispose(), true)
    assert.equal(cacheFp32.dispose(), false)
    assert.equal(cacheFp32.disposed, true)

    // Shape & bounds validation errors
    assert.throws(() => model.encode('bad'), MLXError)
    using wrongMels = randomNormal([1, 16, 10])
    assert.throws(() => model.encode(wrongMels), MLXError)
    using tooLongMel = randomNormal([1, 40, 16])
    assert.throws(() => model.encode(tooLongMel), MLXError)

    assert.throws(() => model.decode('bad', xa), MLXError)
    assert.throws(() => model.decode(tokens2d, mel2d), MLXError)
    using tooManyTokens = array([new Array(20).fill(1)], { dtype: 'int32' })
    assert.throws(() => model.decode(tooManyTokens, xa), MLXError)
  })

  it('sanitizes Hugging Face & OpenAI PyTorch weight keys and loads FP32, 4-bit quantized, and weights.safetensors checkpoints', async () => {
    assert.throws(() => sanitizeWhisperWeights('bad'), MLXError)
    const polluted = Object.create(null)
    Object.defineProperty(polluted, '__proto__.weight', { value: array([1]), enumerable: true })
    try {
      assert.throws(() => sanitizeWhisperWeights(polluted), MLXError)
    } finally {
      polluted['__proto__.weight'].dispose()
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-stt-whisper-'))
    try {
      // 1. Build a 4-bit quantized MLX Whisper checkpoint (groupSize=32) with alignment_heads & omitted encoder.positional_embedding
      const qCfg = {
        ...MINI_CFG,
        n_mels: 32,
        n_audio_state: 32,
        n_text_state: 32,
        quantization: { group_size: 32, bits: 4 }
      }
      const dirQuant = path.join(tmpDir, 'mlx-4bit')
      fs.mkdirSync(dirQuant)
      fs.writeFileSync(path.join(dirQuant, 'config.json'), JSON.stringify(qCfg))

      using srcModel = new Whisper(qCfg)
      quantize(srcModel, { groupSize: 32, bits: 4, mode: 'affine' })
      assert.ok(srcModel.decoder.token_embedding instanceof QuantizedEmbedding)
      assert.ok(srcModel.encoder.blocks[0].mlp1 instanceof QuantizedLinear)

      const rawParams = { ...srcModel.flattenedParameters({ trainableOnly: false }) }
      delete rawParams['encoder.positional_embedding']
      using alignHeads = array([[0, 1]], { dtype: 'int32' })
      rawParams.alignment_heads = alignHeads
      // Also rename mlp1/mlp2 to legacy Sequential mlp.0 / mlp.2 to test legacy MLX key mapping!
      for (const k of Object.keys(rawParams)) {
        if (k.includes('.mlp1.')) {
          rawParams[k.replace('.mlp1.', '.mlp.0.')] = rawParams[k]
          delete rawParams[k]
        } else if (k.includes('.mlp2.')) {
          rawParams[k.replace('.mlp2.', '.mlp.2.')] = rawParams[k]
          delete rawParams[k]
        }
      }
      await saveSafetensors(path.join(dirQuant, 'weights.safetensors'), rawParams)

      using loadedQuant = await loadWhisper(dirQuant, { revision: 'main', cacheDir: tmpDir })
      assert.ok(loadedQuant.decoder.token_embedding instanceof QuantizedEmbedding)
      assert.ok(loadedQuant.encoder.blocks[0].mlp1 instanceof QuantizedLinear)
      assert.deepEqual(loadedQuant.alignmentHeads, [[0, 1]])

      using testMel = randomNormal([1, 16, 32])
      using testToks = array([[1, 2, 3]], { dtype: 'int32' })
      using refOut = srcModel(testMel, testToks)
      using gotOut = loadedQuant(testMel, testToks)
      const qErr = tidy(() => Number(max(sub(refOut, gotOut).abs()).item()))
      assert.equal(qErr, 0)

      // 2. Build a Hugging Face Transformers-style checkpoint (`model.encoder.layers.0...`, PyTorch Conv1d [Out, In, K=3], proj_out)
      const dirHf = path.join(tmpDir, 'hf-whisper')
      fs.mkdirSync(dirHf)
      fs.writeFileSync(
        path.join(dirHf, 'config.json'),
        JSON.stringify({
          num_mel_bins: 16,
          max_source_positions: 12,
          d_model: 32,
          encoder_attention_heads: 4,
          encoder_layers: 1,
          vocab_size: 320,
          max_target_positions: 16,
          decoder_attention_heads: 4,
          decoder_layers: 1
        })
      )

      using hfRef = new Whisper(MINI_CFG)
      const mlxFlat = hfRef.flattenedParameters({ trainableOnly: false })
      const hfTensors = {}
      const ownedTransposed = []

      const toHfKey = k => {
        if (k === 'encoder.positional_embedding') return 'model.encoder.embed_positions.weight'
        if (k === 'decoder.positional_embedding') return 'model.decoder.embed_positions.weight'
        if (k.startsWith('decoder.token_embedding.')) {
          return `model.decoder.embed_tokens.${k.slice('decoder.token_embedding.'.length)}`
        }
        if (k.startsWith('encoder.ln_post.')) {
          return `model.encoder.layer_norm.${k.slice('encoder.ln_post.'.length)}`
        }
        if (k.startsWith('decoder.ln.')) {
          return `model.decoder.layer_norm.${k.slice('decoder.ln.'.length)}`
        }
        return `model.${k}`
          .replace('.blocks.0.attn.query.', '.layers.0.self_attn.q_proj.')
          .replace('.blocks.0.attn.key.', '.layers.0.self_attn.k_proj.')
          .replace('.blocks.0.attn.value.', '.layers.0.self_attn.v_proj.')
          .replace('.blocks.0.attn.out.', '.layers.0.self_attn.out_proj.')
          .replace('.blocks.0.attn_ln.', '.layers.0.self_attn_layer_norm.')
          .replace('.blocks.0.cross_attn.query.', '.layers.0.encoder_attn.q_proj.')
          .replace('.blocks.0.cross_attn.key.', '.layers.0.encoder_attn.k_proj.')
          .replace('.blocks.0.cross_attn.value.', '.layers.0.encoder_attn.v_proj.')
          .replace('.blocks.0.cross_attn.out.', '.layers.0.encoder_attn.out_proj.')
          .replace('.blocks.0.cross_attn_ln.', '.layers.0.encoder_attn_layer_norm.')
          .replace('.blocks.0.mlp1.', '.layers.0.fc1.')
          .replace('.blocks.0.mlp2.', '.layers.0.fc2.')
          .replace('.blocks.0.mlp_ln.', '.layers.0.final_layer_norm.')
      }

      try {
        for (const [k, v] of Object.entries(mlxFlat)) {
          const hk = toHfKey(k)
          if (k === 'encoder.conv1.weight' || k === 'encoder.conv2.weight') {
            // Transpose MLX [Out, K, In] -> PyTorch [Out, In, K]
            const ptW = tidy(() => contiguous(transpose(v, [0, 2, 1])))
            ownedTransposed.push(ptW)
            hfTensors[hk] = ptW
          } else {
            hfTensors[hk] = v
          }
        }
        // Include tied proj_out.weight and test proj_out fallback + non-HF PyTorch conv1 transpose + _positional_embedding
        hfTensors['proj_out.weight'] = mlxFlat['decoder.token_embedding.weight']
        await saveSafetensors(path.join(dirHf, 'model.safetensors'), hfTensors)

        using ptConv = randomNormal([32, 16, 3])
        using rawAlign = array([[0, 1], [99, 0]], { dtype: 'int32' })
        using badAlign = array([[99, 0]], { dtype: 'int32' })
        const fallbackSanitized = sanitizeWhisperWeights({
          alignment_heads: rawAlign,
          'proj_out.weight': mlxFlat['decoder.token_embedding.weight'],
          'encoder._positional_embedding': mlxFlat['encoder.positional_embedding'],
          'encoder.embed_positions.weights': mlxFlat['encoder.positional_embedding'],
          'encoder.conv1.weight': ptConv
        })
        assert.ok(Object.hasOwn(fallbackSanitized, 'decoder.token_embedding.weight'))
        assert.deepEqual(fallbackSanitized['encoder.conv1.weight'].shape, [32, 3, 16])
        fallbackSanitized['encoder.conv1.weight'].dispose()

        // Verify FP16 conv1.weight auto-casts synthesized encoder.positional_embedding & alignment_heads extraction
        using fp16Probe = new Whisper(MINI_CFG)
        using fp16Conv = tidy(() => mlxFlat['encoder.conv1.weight'].astype('float16'))
        const fp16Sanitized = sanitizeWhisperWeights({
          alignment_heads: rawAlign,
          'encoder.conv1.weight': fp16Conv
        }, fp16Probe)
        assert.deepEqual(fp16Probe.alignmentHeads, [[0, 1]])
        assert.equal(fp16Sanitized['encoder.positional_embedding'].dtype, 'float16')
        fp16Sanitized['encoder.positional_embedding'].dispose()

        using unchangedProbe = new Whisper(MINI_CFG)
        sanitizeWhisperWeights({ alignment_heads: badAlign }, unchangedProbe)
        assert.equal(unchangedProbe.alignmentHeads, null)

        // Verify FP16 AudioEncoder accepts FP32 Mel input seamlessly
        using fp16Enc = new AudioEncoder(16, 12, 32, 4, 1, { dtype: 'float16' })
        using fp32Mel = randomNormal([1, 16, 16])
        using fp16EncOut = fp16Enc(fp32Mel)
        assert.equal(fp16EncOut.dtype, 'float16')
      } finally {
        for (const t of ownedTransposed) t.dispose()
      }

      using loadedHf = await loadWhisper(dirHf)
      {
        await using asyncWhisper = new Whisper(MINI_CFG)
        await using asyncCache = asyncWhisper.createCache()
        assert.equal(asyncCache.offset, 0)
      }
      const whisperSubpath = await import('mlx-stt/whisper')
      const emptyStreamSegs = []
      for await (const seg of whisperSubpath.transcribeStream(new Float32Array(0), { modelInstance: loadedHf })) {
        emptyStreamSegs.push(seg)
      }
      assert.equal(emptyStreamSegs.length, 0)
      using melHf = randomNormal([1, 16, 16])
      using tokHf = array([[1, 2]], { dtype: 'int32' })
      using outRefHf = hfRef(melHf, tokHf)
      using outGotHf = loadedHf(melHf, tokHf)
      const hfErr = tidy(() => Number(max(sub(outRefHf, outGotHf).abs()).item()))
      assert.ok(hfErr < 1e-5, `Expected HF->MLX sanitized checkpoint parity < 1e-5, got ${hfErr}`)

      // 3. Error paths in loadWhisper (invalid options, missing config, corrupt config, missing weights, mismatched weights)
      await assert.rejects(() => loadWhisper(dirHf, 'bad'), MLXError)

      const dirNoCfg = path.join(tmpDir, 'no-cfg')
      fs.mkdirSync(dirNoCfg)
      await assert.rejects(() => loadWhisper(dirNoCfg), MLXError)

      const dirBadCfg = path.join(tmpDir, 'bad-cfg')
      fs.mkdirSync(dirBadCfg)
      fs.writeFileSync(path.join(dirBadCfg, 'config.json'), '{broken')
      await assert.rejects(() => loadWhisper(dirBadCfg), MLXError)

      const dirNoWeights = path.join(tmpDir, 'no-weights')
      fs.mkdirSync(dirNoWeights)
      fs.writeFileSync(path.join(dirNoWeights, 'config.json'), JSON.stringify(MINI_CFG))
      await assert.rejects(() => loadWhisper(dirNoWeights), MLXError)

      const dirWrongShape = path.join(tmpDir, 'wrong-shape')
      fs.mkdirSync(dirWrongShape)
      fs.writeFileSync(path.join(dirWrongShape, 'config.json'), JSON.stringify({ ...MINI_CFG, n_vocab: 330 }))
      await saveWeights(hfRef, path.join(dirWrongShape, 'model.safetensors'))
      // Failed loadWeights disposes partially constructed Whisper cleanly (0 B leak!)
      await assert.rejects(() => loadWhisper(dirWrongShape), MLXError)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }
  })

  const HAS_CACHED_WHISPER_AND_KOKORO = (() => {
    try {
      resolveModelDir('mlx-community/whisper-large-v3-turbo')
      resolveModelDir('mlx-community/Kokoro-82M-bf16')
      return true
    } catch {
      return false
    }
  })()

  it(
    'transcribes Kokoro-synthesized speech with word timestamps using locally cached whisper-large-v3-turbo',
    { skip: !HAS_CACHED_WHISPER_AND_KOKORO ? 'Cached whisper-large-v3-turbo / Kokoro-82M-bf16 not present' : false },
    async () => {
      const { synthesize } = await import('mlx-tts')
      const { resample } = await import('mlx-audio')
      const synth = await synthesize('Testing our Apple Silicon pipeline.', {
        model: 'mlx-community/Kokoro-82M-bf16',
        voice: 'af_heart',
        play: false
      })
      const pcm16k = resample(synth.audio, synth.sampleRate, 16000)

      using whisper = await loadWhisper('mlx-community/whisper-large-v3-turbo')
      assert.ok(Array.isArray(whisper.alignmentHeads) && whisper.alignmentHeads.length === 6)
      const res = await transcribe(pcm16k, {
        modelInstance: whisper,
        wordTimestamps: true
      })
      const lower = res.text.toLowerCase()
      assert.ok(lower.includes('apple') && lower.includes('silicon') && lower.includes('pipeline'), `Unexpected Whisper transcript: "${res.text}"`)
      assert.ok(res.segments.length >= 1 && Array.isArray(res.segments[0].words) && res.segments[0].words.length >= 4)
    }
  )
})
