import assert from 'node:assert/strict'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { describe, it } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  concat,
  evalSync,
  max,
  memorySnapshot,
  ones,
  slice,
  sub,
  tidy,
  zeros
} from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import { QuantizedEmbedding, QuantizedLinear, quantize } from 'mlx-nn'
import { resolveModelDir, saveWeights } from 'mlx-nn/io'
import { encodeWav, resample } from 'mlx-audio'
import * as sttRoot from 'mlx-stt'
import * as moonshineFacade from 'mlx-moonshine'
import {
  AudioPreprocessor,
  DEFAULT_MOONSHINE_MODEL,
  MIN_MOONSHINE_SAMPLES,
  MOONSHINE_SAMPLE_RATE,
  Moonshine,
  MoonshineAttention,
  MoonshineDecoder,
  MoonshineDecoderCache,
  MoonshineDecoderLayer,
  MoonshineEncoder,
  MoonshineEncoderLayer,
  MoonshineMLP,
  MoonshineTokenizer,
  loadMoonshine,
  normalizeMoonshineConfig,
  sanitizeMoonshineWeights,
  transcribeMoonshine
} from 'mlx-stt/moonshine'

const TINY_SYNTH_CFG = Object.freeze({
  model_type: 'moonshine',
  vocab_size: 128,
  hidden_size: 32,
  intermediate_size: 64,
  encoder_num_hidden_layers: 2,
  decoder_num_hidden_layers: 2,
  encoder_num_attention_heads: 4,
  decoder_num_attention_heads: 4,
  partial_rotary_factor: 0.5,
  encoder_hidden_act: 'gelu',
  decoder_hidden_act: 'silu',
  max_position_embeddings: 64,
  bos_token_id: 1,
  eos_token_id: 2,
  pad_token_id: 0
})

function maxAbsDiff (a, b) {
  return tidy(() => Number(max(sub(a, b).abs()).item()))
}

function makeSpeechLikeWaveform (durationSec = 0.6, freq = 240) {
  const n = Math.round(durationSec * MOONSHINE_SAMPLE_RATE)
  const pcm = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const t = i / MOONSHINE_SAMPLE_RATE
    pcm[i] = 0.35 * Math.sin(2 * Math.PI * freq * t) + 0.15 * Math.sin(2 * Math.PI * freq * 2.5 * t)
  }
  return pcm
}

describe('mlx-stt Moonshine Variable-Length RoPE STT & Unified Auto-Dispatch', () => {
  it('normalizes Moonshine configs and validates architectural invariants', () => {
    assert.equal(sttRoot.Moonshine, Moonshine)
    assert.equal(sttRoot.loadMoonshine, loadMoonshine)
    assert.equal(sttRoot.transcribeMoonshine, transcribeMoonshine)
    assert.equal(sttRoot.sanitizeMoonshineWeights, sanitizeMoonshineWeights)
    assert.equal(MOONSHINE_SAMPLE_RATE, 16000)
    assert.equal(MIN_MOONSHINE_SAMPLES, 895)

    const def = normalizeMoonshineConfig()
    assert.equal(def.model_type, 'moonshine')
    assert.equal(def.hidden_size, 288)
    assert.equal(def.encoder_head_dim, 36)
    assert.equal(def.encoder_rotary_dim, 32)
    assert.equal(def.encoder_gated_mlp, false)
    assert.equal(def.decoder_gated_mlp, true)
    assert.equal(def.norm_type, 'layernorm')
    assert.equal(def.rope_traditional, true)
    assert.equal(def.tie_word_embeddings, true)
    assert.equal(def.quantization, null)

    const rmsCustom = normalizeMoonshineConfig({
      vocab_size: 256,
      hidden_size: 32,
      encoder_hidden_size: 48,
      decoder_hidden_size: 32,
      intermediate_size: 96,
      encoder_layers: 1,
      decoder_layers: 1,
      encoder_attention_heads: 3,
      decoder_attention_heads: 4,
      num_key_value_heads: 1,
      partial_rotary_factor: 0.75,
      rope_theta: 5000,
      rope_traditional: false,
      hidden_act: 'swiglu',
      decoder_hidden_act: 'geglu',
      encoder_gated_mlp: true,
      decoder_gated_mlp: false,
      use_rms_norm: true,
      rms_norm_eps: 1e-6,
      norm_bias: true,
      attention_bias: true,
      mlp_bias: false,
      conv_bias: false,
      tie_word_embeddings: false,
      decoder_start_token_id: 3,
      max_tokens_per_second: 6.5,
      quantization_config: { bits: 4, group_size: 32 }
    })
    assert.equal(rmsCustom.norm_type, 'rmsnorm')
    assert.equal(rmsCustom.rope_traditional, false)
    assert.equal(rmsCustom.norm_bias, true)
    assert.equal(rmsCustom.encoder_gated_mlp, true)
    assert.equal(rmsCustom.decoder_gated_mlp, false)
    assert.equal(rmsCustom.bos_token_id, 3)
    assert.deepEqual(rmsCustom.quantization, { bits: 4, group_size: 32 })

    const qDirect = normalizeMoonshineConfig({
      num_hidden_layers: 2,
      num_attention_heads: 4,
      hidden_size: 32,
      norm_type: 'rmsnorm',
      layer_norm_bias: true,
      encoder_hidden_act: 'geglu',
      decoder_hidden_act: 'swiglu',
      quantization: { bits: 8, group_size: 64 }
    })
    assert.equal(qDirect.encoder_gated_mlp, true)
    assert.equal(qDirect.decoder_gated_mlp, true)
    assert.equal(normalizeMoonshineConfig({ decoder_hidden_act: 'geglu' }).decoder_gated_mlp, true)
    assert.equal(normalizeMoonshineConfig({ decoder_hidden_act: 'gelu' }).decoder_gated_mlp, false)
    assert.equal(qDirect.norm_bias, true)
    assert.deepEqual(qDirect.quantization, { bits: 8, group_size: 64 })

    assert.throws(() => normalizeMoonshineConfig(null), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ vocab_size: 0 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ bos_token_id: -1 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ hidden_size: 30, encoder_num_attention_heads: 4 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ hidden_size: 32, decoder_num_attention_heads: 3 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ partial_rotary_factor: 0 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ partial_rotary_factor: 1.5 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ hidden_size: 8, num_attention_heads: 4, partial_rotary_factor: 0.4 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ rope_theta: -1 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ encoder_hidden_act: 'relu' }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ rms_norm_eps: 0 }), MLXError)
    assert.throws(() => normalizeMoonshineConfig({ max_tokens_per_second: 0 }), MLXError)
  })

  it('encodes and decodes SentencePiece metaspace BPE & byte-fallback tokens and loads HF tokenizer.json', () => {
    assert.equal(new MoonshineTokenizer().vocabSize, 320)
    const synthTok = new MoonshineTokenizer({ vocabSize: 320, padTokenId: 3, specialTokenIds: [4] })
    assert.equal(synthTok.isSpecialToken(1), true)
    assert.equal(synthTok.isSpecialToken(3), true)
    assert.equal(synthTok.isSpecialToken(4), true)
    assert.equal(synthTok.isSpecialToken(20), false)

    const tinySynth = new MoonshineTokenizer({ vocabSize: 4 })
    assert.equal(tinySynth.vocabSize, 4)

    const encoded = synthTok.encode('Hi 🚀!', { addBos: true, addEos: true })
    assert.equal(encoded[0], 1)
    assert.equal(encoded[encoded.length - 1], 2)
    assert.equal(synthTok.decode(encoded), 'Hi 🚀!')
    assert.equal(synthTok.decode(new Int32Array(encoded)), 'Hi 🚀!')
    assert.equal(synthTok.decode(new Uint32Array(encoded), { skipSpecialTokens: false }), '<s>Hi 🚀!</s>')
    assert.deepEqual(synthTok.encode(''), [])

    // Trailing byte-fallback token & custom BPE merge table (string + tuple merges + unk fallback)
    const customTok = new MoonshineTokenizer({
      vocab: {
        '<unk>': 0,
        '<s>': 1,
        '</s>': 2,
        '\u2581': 3,
        h: 4,
        i: 5,
        '\u2581h': 6,
        '\u2581hi': 7,
        w: 8,
        o: 9,
        '\u2581w': 10,
        '\u2581wo': 11,
        '<0xF0>': 12,
        '<0x9F>': 13,
        '<0x9A>': 14,
        '<0x80>': 15
      },
      merges: [
        ['\u2581', 'h'],
        '\u2581h i',
        '\u2581 w',
        ['\u2581w', 'o'],
        'malformed_no_space',
        42
      ]
    })
    assert.deepEqual(customTok.encode('hi'), [7])
    assert.deepEqual(customTok.encode('hi wo z'), [7, 11, 3, 0])
    assert.equal(customTok.decode([7, 12, 13, 14, 15]), 'hi🚀')
    assert.equal(customTok.decode([4, 5]), 'hi')

    // Pretrained HF tokenizer.json loading
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-moonshine-tok-'))
    try {
      // Missing tokenizer.json falls back cleanly
      const fb = MoonshineTokenizer.fromPretrained(tmpDir, { vocab_size: 64 })
      assert.equal(fb.vocabSize, 64)
      assert.equal(MoonshineTokenizer.fromPretrained().vocabSize, 320)

      const tokPath = path.join(tmpDir, 'tokenizer.json')
      fs.writeFileSync(tokPath, JSON.stringify({
        model: {
          vocab: {
            '<unk>': 0,
            '<s>': 1,
            '</s>': 2,
            '\u2581hello': 3,
            '\u2581world': 4,
            constructor: 99
          },
          merges: [['\u2581h', 'ello']]
        },
        added_tokens: [
          { id: 1, content: '<s>', special: true },
          { id: 2, content: '</s>', special: true },
          { id: 5, content: '<pad>', special: true },
          { id: 6, content: '\u2581mlx', special: false },
          { id: 7, content: '__proto__', special: true },
          'ignored'
        ]
      }))
      const hfTok = MoonshineTokenizer.fromPretrained(tmpDir, { vocab_size: 16 })
      assert.equal(hfTok.bosTokenId, 1)
      assert.equal(hfTok.eosTokenId, 2)
      assert.equal(hfTok.padTokenId, 5)
      assert.equal(hfTok.decode([1, 3, 4, 6, 2]), 'hello world mlx')

      // Minimal tokenizer.json with missing optional fields
      fs.writeFileSync(tokPath, JSON.stringify({ model: {} }))
      const minTok = MoonshineTokenizer.fromPretrained(tmpDir, { bos_token_id: 1, eos_token_id: 2, vocab_size: 8 })
      assert.equal(minTok.vocabSize, 8)

      // Malformed tokenizer.json throws MLXError(IO)
      fs.writeFileSync(tokPath, '{broken')
      assert.throws(() => MoonshineTokenizer.fromPretrained(tmpDir), MLXError)
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true })
    }

    assert.throws(() => new MoonshineTokenizer(null), MLXError)
    assert.throws(() => new MoonshineTokenizer({ vocab: 'bad' }), MLXError)
    assert.throws(() => new MoonshineTokenizer({ vocab: { constructor: 1 } }), MLXError)
    assert.throws(() => customTok.encode(123), MLXError)
    assert.throws(() => customTok.encode('a\0b'), MLXError)
    assert.throws(() => customTok.encode('hi', null), MLXError)
    assert.throws(() => customTok.decode('bad'), MLXError)
    assert.throws(() => customTok.decode([1], null), MLXError)
    assert.throws(() => customTok.decode([-1]), MLXError)
    assert.throws(() => customTok.decode([999]), MLXError)
    assert.throws(() => MoonshineTokenizer.fromPretrained(''), MLXError)
    assert.throws(() => MoonshineTokenizer.fromPretrained('a\0b'), MLXError)
    assert.throws(() => MoonshineTokenizer.fromPretrained(123), MLXError)
  })

  it('runs variable-length Conv1d stem, RoPE encoder/decoder, KV caching, quantization & weight sanitization with 0 B leak', () => {
    randomSeed(7)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    const baseMem = memorySnapshot().active

    {
      // 1. AudioPreprocessor across Float32Array, 1D, 2D, 3D, short (<895), projected & FP16 inputs
      using stem = new AudioPreprocessor(16)
      using stemProjFp16 = new AudioPreprocessor(16, { encoderHiddenSize: 24, convBias: false, dtype: 'float16' })

      const shortPcm = new Float32Array(200)
      using outShort = stem(shortPcm)
      assert.deepEqual(outShort.shape, [1, 1, 16])

      using wav1d = randomNormal([16000])
      using wav2d = randomNormal([2, 8000])
      using wav3d = randomNormal([1, 4000, 1])

      using f1 = stem(wav1d)
      using f2 = stem(wav2d)
      using f3 = stemProjFp16(wav3d)
      using f3SameDtype = tidy(() => stemProjFp16(wav3d.astype('float16')))

      assert.equal(f1.shape[0], 1)
      assert.equal(f1.shape[1] > f2.shape[1], true)
      assert.deepEqual(f3.shape, [1, f3SameDtype.shape[1], 24])
      assert.equal(f3.dtype, 'float16')

      using bad3d = zeros([1, 1000, 2])
      assert.throws(() => stem('bad'), MLXError)
      assert.throws(() => stem(bad3d), MLXError)

      // Standalone layer validation & default options constructors
      assert.throws(() => new MoonshineAttention(30, 4), MLXError)
      const normCfg = normalizeMoonshineConfig(TINY_SYNTH_CFG)
      using defEncLayer = new MoonshineEncoderLayer(normCfg)
      using defDecLayer = new MoonshineDecoderLayer(normCfg)
      using defEnc = new MoonshineEncoder(normCfg)
      using defDec = new MoonshineDecoder(normCfg)
      assert.ok(defEncLayer instanceof MoonshineEncoderLayer)
      assert.ok(defDecLayer instanceof MoonshineDecoderLayer)
      assert.ok(defEnc instanceof MoonshineEncoder)
      assert.ok(defDec instanceof MoonshineDecoder)
      using defaultAttn = new MoonshineAttention(16, 4)
      using defaultMlp = new MoonshineMLP(16, 32)
      using xDummy = randomNormal([1, 4, 16])
      using aDummy = defaultAttn(xDummy)
      using mDummy = defaultMlp(xDummy)
      assert.deepEqual(aDummy.shape, [1, 4, 16])
      assert.deepEqual(mDummy.shape, [1, 4, 16])

      // 2. Full Moonshine FP32 forward vs multi-step KV-cached decode parity
      using model = new Moonshine(TINY_SYNTH_CFG)
      assert.equal(model.isMultilingual, false)
      assert.ok(model.tokenizer instanceof MoonshineTokenizer)
      const customTok = new MoonshineTokenizer({ vocabSize: 128 })
      model.tokenizer = customTok
      assert.equal(model.tokenizer, customTok)

      using rawWave = randomNormal([1, 3200])
      using tok2d = array([[1, 5, 9, 12, 18, 21]], { dtype: 'int32' })
      using tok1d = array([1, 5, 9], { dtype: 'int32' })

      using fullLogits = model(rawWave, tok2d)
      using xa = model.encode(rawWave)
      using logits1d = model.decode(tok1d, xa)
      assert.deepEqual(logits1d.shape, [3, 128])

      using cache = model.createCache()
      assert.ok(cache instanceof MoonshineDecoderCache)
      const pieces = []
      try {
        // Prefill 2 tokens -> multi-token cached step of 2 tokens (exercises offset > 0 causal mask) -> 1-token steps
        using p0 = slice(tok2d, [0, 0], [1, 2])
        using p1 = slice(tok2d, [0, 2], [1, 4])
        using p2 = slice(tok2d, [0, 4], [1, 5])
        using p3 = slice(tok2d, [0, 5], [1, 6])
        pieces.push(model.decode(p0, xa, { cache }))
        pieces.push(model.decode(p1, xa, { cache }))
        pieces.push(model.decode(p2, xa, { cache }))
        pieces.push(model.decode(p3, xa, { cache }))
        using cachedCat = concat(pieces, { axis: 1 })
        assert.ok(maxAbsDiff(fullLogits, cachedCat) <= 1e-4)
      } finally {
        for (const p of pieces) p.dispose()
      }
      cache.reset()
      assert.equal(cache.offset, 0)

      // Decoder validation & FP16 offset causal mask + untied RMSNorm variant
      using untiedFp16 = new Moonshine({
        ...TINY_SYNTH_CFG,
        norm_type: 'rmsnorm',
        tie_word_embeddings: false,
        decoder_hidden_act: 'gelu',
        decoder_gated_mlp: false,
        max_position_embeddings: 8
      }, { dtype: 'float16' })
      using xaFp16 = untiedFp16.encode(rawWave)
      using cFp16 = untiedFp16.createCache()
      using s0 = slice(tok2d, [0, 0], [1, 2])
      using s1 = slice(tok2d, [0, 2], [1, 4])
      using o0 = untiedFp16.decode(s0, xaFp16, { cache: cFp16 })
      using o1 = untiedFp16.decode(s1, xaFp16, { cache: cFp16 })
      assert.equal(o0.dtype, 'float16')
      assert.equal(o1.dtype, 'float16')

      using badTok3d = zeros([1, 2, 2], { dtype: 'int32' })
      using badXa2d = zeros([4, 32])
      using tooLongTok = zeros([1, 10], { dtype: 'int32' })
      assert.throws(() => untiedFp16.decode(badTok3d, xaFp16), MLXError)
      assert.throws(() => untiedFp16.decode(s0, badXa2d), MLXError)
      assert.throws(() => untiedFp16.decode(tooLongTok, xaFp16), MLXError)

      // Encoder & decoder constructors
      assert.ok(model.encoder instanceof MoonshineEncoder)
      assert.ok(model.decoder instanceof MoonshineDecoder)

      // 3. 4-bit in-memory quantization
      quantize(model, { groupSize: 32, bits: 4 })
      assert.ok(model.decoder.embed_tokens instanceof QuantizedEmbedding)
      assert.ok(model.encoder.layers[0].self_attn.q_proj instanceof QuantizedLinear)
      using qLogits = model(rawWave, tok2d)
      assert.deepEqual(qLogits.shape, [1, 6, 128])

      // 4. sanitizeMoonshineWeights (HF & MLX layouts, fused fc1 split, Conv1d transpose, tied/untied proj_out, zero bias fill)
      using targetTied = new Moonshine({
        ...TINY_SYNTH_CFG,
        encoder_num_hidden_layers: 1,
        decoder_num_hidden_layers: 1
      })
      using targetUntied = new Moonshine({
        ...TINY_SYNTH_CFG,
        encoder_num_hidden_layers: 1,
        decoder_num_hidden_layers: 1,
        tie_word_embeddings: false
      })

      using ptConv1 = ones([32, 1, 127])
      using mlxConv2 = ones([64, 7, 32])
      using ptConv3NoPrefix = ones([32, 64, 3])
      using fusedFc1W = ones([128, 32])
      using fusedFc1B = ones([128])
      using fc2W = ones([32, 64])
      using embW = ones([128, 32])
      using invFreq = ones([8])
      using projW = ones([32, 32])

      const sanitizedStandalone = sanitizeMoonshineWeights({
        'encoder.conv1.weight': ptConv1,
        'encoder.conv2.weight': mlxConv2,
        'encoder.conv3.weight': ptConv3NoPrefix,
        'model.encoder.embed_proj.weight': projW,
        'model.encoder.norm.weight': fc2W,
        'model.decoder.layer_norm.weight': fc2W,
        'model.encoder.layers.0.self_attn.rotary_emb.inv_freq': invFreq,
        'model.decoder.layers.0.cross_attn.out_proj.weight': projW,
        'model.decoder.layers.0.cross_attn_layernorm.weight': fc2W,
        'model.decoder.layers.0.mlp_layernorm.weight': fc2W,
        'proj_out.weight': embW
      })
      try {
        assert.deepEqual(sanitizedStandalone['encoder.preprocessor.conv1.weight'].shape, [32, 127, 1])
        assert.deepEqual(sanitizedStandalone['encoder.preprocessor.conv2.weight'].shape, [64, 7, 32])
        assert.deepEqual(sanitizedStandalone['encoder.preprocessor.conv3.weight'].shape, [32, 3, 64])
        assert.equal(Object.hasOwn(sanitizedStandalone, 'encoder.preprocessor.proj.weight'), true)
        assert.equal(Object.hasOwn(sanitizedStandalone, 'encoder.layer_norm.weight'), true)
        assert.equal(Object.hasOwn(sanitizedStandalone, 'decoder.norm.weight'), true)
        assert.equal(Object.hasOwn(sanitizedStandalone, 'decoder.layers.0.encoder_attn.o_proj.weight'), true)
        assert.equal(Object.hasOwn(sanitizedStandalone, 'decoder.layers.0.post_attention_layernorm.weight'), true)
        assert.equal(Object.hasOwn(sanitizedStandalone, 'decoder.layers.0.final_layernorm.weight'), true)
        assert.equal(Object.hasOwn(sanitizedStandalone, 'decoder.embed_tokens.weight'), true)
      } finally {
        for (const t of Object.values(sanitizedStandalone)) {
          if (t !== ptConv1 && t !== mlxConv2 && t !== ptConv3NoPrefix && t !== fc2W && t !== embW && t !== projW && t.available) {
            t.dispose()
          }
        }
      }

      const sanitizedGated = sanitizeMoonshineWeights({
        'model.encoder.layers.0.mlp.fc1.weight': fc2W,
        'model.decoder.layers.0.mlp.fc1.weight': fusedFc1W,
        'model.decoder.layers.0.mlp.fc1.bias': fusedFc1B,
        'model.decoder.layers.0.mlp.fc2.weight': fc2W,
        'model.decoder.embed_tokens.weight': embW,
        'proj_out.weight': embW
      }, targetTied)
      try {
        assert.deepEqual(sanitizedGated['decoder.layers.0.mlp.up_proj.weight'].shape, [64, 32])
        assert.deepEqual(sanitizedGated['decoder.layers.0.mlp.gate_proj.weight'].shape, [64, 32])
        assert.deepEqual(sanitizedGated['decoder.layers.0.mlp.up_proj.bias'].shape, [64])
        assert.deepEqual(sanitizedGated['decoder.layers.0.mlp.gate_proj.bias'].shape, [64])
        assert.equal(Object.hasOwn(sanitizedGated, 'decoder.layers.0.mlp.down_proj.weight'), true)
        // Missing biases auto-filled
        assert.equal(Object.hasOwn(sanitizedGated, 'decoder.layers.0.mlp.down_proj.bias'), true)
      } finally {
        for (const t of Object.values(sanitizedGated)) {
          if (t !== fc2W && t !== fusedFc1W && t !== fusedFc1B && t !== embW && t.available) {
            t.dispose()
          }
        }
      }

      const sanitizedUntied = sanitizeMoonshineWeights({
        'proj_out.weight': embW
      }, targetUntied)
      try {
        assert.equal(Object.hasOwn(sanitizedUntied, 'decoder.proj_out.weight'), true)
      } finally {
        for (const t of Object.values(sanitizedUntied)) {
          if (t !== embW && t.available) t.dispose()
        }
      }

      // Verify FP16 bias-free checkpoint synthesizes float16 zero biases (matching sibling & fallback float dtype)
      using fp16Emb = tidy(() => embW.astype('float16'))
      const sanitizedFp16Bias = sanitizeMoonshineWeights({
        'model.decoder.embed_tokens.weight': fp16Emb
      }, targetTied)
      try {
        assert.equal(sanitizedFp16Bias['decoder.layers.0.mlp.down_proj.bias'].dtype, 'float16')
      } finally {
        for (const t of Object.values(sanitizedFp16Bias)) {
          if (t !== fp16Emb && t.available) t.dispose()
        }
      }

      // Empty weight map falls back to model parameter dtype cleanly
      const sanitizedEmptyBias = sanitizeMoonshineWeights({}, targetTied)
      try {
        assert.equal(sanitizedEmptyBias['decoder.layers.0.mlp.down_proj.bias'].dtype, 'float32')
      } finally {
        for (const t of Object.values(sanitizedEmptyBias)) {
          if (t.available) t.dispose()
        }
      }

      assert.throws(() => sanitizeMoonshineWeights(null), MLXError)
      assert.throws(() => sanitizeMoonshineWeights({ 'encoder.__proto__.weight': embW }), MLXError)
      assert.throws(() => sanitizeMoonshineWeights({ 'encoder..weight': embW }), MLXError)
    }

    clearCache()
    const delta = memorySnapshot().active - baseMem
    assert.equal(delta, 0, `Expected 0 B active memory delta, got ${delta} B`)
  })

  it('loads local FP32 & 4-bit Moonshine checkpoints and auto-dispatches via loadModel() and transcribe()', async () => {
    randomSeed(19)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    const baseMem = memorySnapshot().active

    const fp32Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-moonshine-fp32-'))
    const q4Dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-moonshine-q4-'))
    const whisperDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-whisper-dispatch-'))
    const badDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-moonshine-bad-'))

    try {
      // Build & save synthetic FP32 Moonshine checkpoint (using weights.safetensors) + tokenizer.json
      const tokJson = {
        model: {
          vocab: {
            '<unk>': 0,
            '<s>': 1,
            '</s>': 2,
            '\u2581moon': 3,
            shine: 4,
            '\u2581ready': 5
          },
          merges: []
        },
        added_tokens: [
          { id: 1, content: '<s>', special: true },
          { id: 2, content: '</s>', special: true }
        ]
      }
      const tinyCfg = {
        ...TINY_SYNTH_CFG,
        vocab_size: 8,
        encoder_num_hidden_layers: 1,
        decoder_num_hidden_layers: 1
      }

      {
        using srcModel = new Moonshine(tinyCfg)
        // Zero decoder residual projections so h entering norm equals embed_tokens(input), then align token 1 (BOS) -> token 3 ('▁moon') -> token 2 (EOS)
        for (const [, mod] of srcModel.decoder.layers.namedModules()) {
          if (mod instanceof sttRoot.MoonshineAttention || mod instanceof sttRoot.MoonshineMLP) {
            for (const [k, p] of Object.entries(mod.parameters())) {
              if (p?.shape) {
                using z = zeros(p.shape)
                mod.update({ [k]: z }, { strict: false, disposeOld: true })
              }
            }
          }
        }
        const embData = new Float32Array(8 * 32)
        for (let d = 0; d < 16; d++) {
          // BOS (1) aligns positively with token 3 ('▁moon'), and token 3 aligns positively with EOS (2) on second half!
          embData[1 * 32 + d] = d < 8 ? 2.0 : -2.0
          embData[3 * 32 + d] = d < 8 ? 4.0 : -4.0
        }
        for (let d = 16; d < 32; d++) {
          embData[3 * 32 + d] = d < 24 ? 4.0 : -4.0
          embData[2 * 32 + d] = d < 24 ? 6.0 : -6.0
        }
        using customEmb = array(embData, [8, 32])
        srcModel.decoder.embed_tokens.update({ weight: customEmb }, { strict: true, disposeOld: true })

        fs.writeFileSync(path.join(fp32Dir, 'config.json'), JSON.stringify(tinyCfg))
        fs.writeFileSync(path.join(fp32Dir, 'tokenizer.json'), JSON.stringify(tokJson))
        await saveWeights(srcModel, path.join(fp32Dir, 'weights.safetensors'))

        // Also save a 4-bit quantized Moonshine checkpoint (using model.safetensors + architectures field)
        quantize(srcModel, { groupSize: 32, bits: 4 })
        fs.writeFileSync(path.join(q4Dir, 'config.json'), JSON.stringify({
          ...tinyCfg,
          model_type: undefined,
          architectures: ['MoonshineForConditionalGeneration'],
          quantization: { group_size: 32, bits: 4 }
        }))
        fs.writeFileSync(path.join(q4Dir, 'tokenizer.json'), JSON.stringify(tokJson))
        await saveWeights(srcModel, path.join(q4Dir, 'model.safetensors'))
      }

      // Build minimal Whisper checkpoint for loadModel() default whisper branch verification
      {
        const wCfg = {
          model_type: 'whisper',
          n_mels: 80,
          n_audio_ctx: 8,
          n_audio_state: 32,
          n_audio_head: 4,
          n_audio_layer: 1,
          n_vocab: 51865,
          n_text_ctx: 16,
          n_text_state: 32,
          n_text_head: 4,
          n_text_layer: 1
        }
        using wModel = new sttRoot.Whisper(wCfg)
        fs.writeFileSync(path.join(whisperDir, 'config.json'), JSON.stringify(wCfg))
        await saveWeights(wModel, path.join(whisperDir, 'model.safetensors'))
      }

      // 1. Auto-dispatch via loadModel()
      {
        using loadedFp32 = await sttRoot.loadModel(fp32Dir, { revision: 'main', cacheDir: os.tmpdir() })
        using loadedQ4 = await sttRoot.loadModel(q4Dir)
        using loadedWhisper = await sttRoot.loadModel(whisperDir)
        assert.ok(loadedFp32 instanceof Moonshine)
        assert.ok(loadedQ4 instanceof Moonshine)
        assert.ok(loadedQ4.decoder.embed_tokens instanceof QuantizedEmbedding)
        assert.ok(loadedWhisper instanceof sttRoot.Whisper)

        // Pre-loaded modelInstance transcription (VAD on + VAD off + SRT format + empty audio + budget cap)
        const speech = makeSpeechLikeWaveform(0.5)
        const wavBytes = encodeWav(speech, { sampleRate: 16000 })

        const resVad = await sttRoot.transcribe(wavBytes, {
          modelInstance: loadedFp32,
          vad: true,
          vadOptions: { minSpeechMs: 100 },
          language: 'EN',
          maxTokens: 2
        })
        assert.equal(resVad.language, 'en')
        assert.ok(resVad.text.includes('moon'))
        assert.equal(resVad.segments.length, 1)

        const resNoVadSrt = await transcribeMoonshine(speech, {
          modelInstance: loadedQ4,
          vad: false,
          maxChunkSec: 0.3,
          maxTokensPerSec: 8,
          format: 'srt',
          execFileImpl: () => {}
        })
        assert.equal(typeof resNoVadSrt, 'string')

        // EOS immediate exit -> 0 tokens -> empty segment skipped cleanly
        {
          using eosModel = new Moonshine(tinyCfg, { modelDir: fp32Dir })
          using zeroNorm = zeros([32])
          eosModel.decoder.norm.update({ weight: zeroNorm }, { strict: false, disposeOld: true })
          const embEos = new Float32Array(8 * 32)
          embEos[2 * 32] = 5.0
          using eosEmb = array(embEos, [8, 32])
          eosModel.decoder.embed_tokens.update({ weight: eosEmb }, { strict: true, disposeOld: true })
          // Give decoder norm unit weight on dim 0 and embed_tokens constant positive on dim 0 so argmax === 2 (EOS)
          const normOne = new Float32Array(32)
          normOne[0] = 1.0
          using n1 = array(normOne, [32])
          eosModel.decoder.norm.update({ weight: n1 }, { strict: false, disposeOld: true })
          // Zero out residual layers so h entering norm is embed_tokens(BOS=1) = [+1, 0, ...]
          embEos[1 * 32] = 1.0
          using eosEmb2 = array(embEos, [8, 32])
          eosModel.decoder.embed_tokens.update({ weight: eosEmb2 }, { strict: true, disposeOld: true })
          for (const [, mod] of eosModel.decoder.layers.namedModules()) {
            if (mod instanceof sttRoot.MoonshineAttention || mod instanceof sttRoot.MoonshineMLP) {
              for (const [k, p] of Object.entries(mod.parameters())) {
                if (p?.shape) {
                  using z = zeros(p.shape)
                  mod.update({ [k]: z }, { strict: false, disposeOld: true })
                }
              }
            }
          }
          const eosRes = await transcribeMoonshine(speech, { modelInstance: eosModel, vad: false })
          assert.equal(eosRes.text, '')
          assert.equal(eosRes.segments.length, 0)
        }

        // Empty, pure-silence, and short non-silent VAD fallback handling
        const emptyObj = await transcribeMoonshine(new Float32Array(0), { modelInstance: loadedFp32 })
        assert.deepEqual(emptyObj, { text: '', language: 'en', duration: 0, segments: [] })
        const emptyTxt = await transcribeMoonshine(new Float32Array(0), { modelInstance: loadedFp32, format: 'txt' })
        assert.equal(emptyTxt, '')
        const silentVad = await transcribeMoonshine(new Float32Array(1600), { modelInstance: loadedFp32, vad: true })
        assert.equal(silentVad.segments.length, 0)
        const shortFallback = await transcribeMoonshine(makeSpeechLikeWaveform(0.06), {
          modelInstance: loadedFp32,
          vad: true,
          maxTokens: 2
        })
        assert.ok(shortFallback.segments.length >= 1)
      }

      // 2. Owned-model auto-load & auto-dispose path via transcribe(), transcribeMoonshine(), and streaming transcribeMoonshineStream()
      {
        await using asyncMoon = new Moonshine(tinyCfg)
        assert.equal(asyncMoon.modelType, 'moonshine')
      }
      assert.equal(sttRoot.isAudioChunkStream(null), false)
      assert.equal(sttRoot.isAudioChunkStream(new Float32Array(4)), false)
      assert.equal(sttRoot.isAudioChunkStream(new Uint8Array(4)), false)
      assert.equal(sttRoot.isAudioChunkStream(new ArrayBuffer(4)), false)
      assert.equal(sttRoot.isAudioChunkStream(new Int16Array(4)), false)
      assert.equal(sttRoot.isAudioChunkStream([new Float32Array(4)]), true)

      // Streaming chunks (Float32Array + odd-split Uint8Array f32le + empty chunk + trailing flush + long >maxChunkSec split)
      const speechA = makeSpeechLikeWaveform(0.35)
      const speechABytes = new Uint8Array(speechA.buffer, speechA.byteOffset, speechA.byteLength)
      async function * mixedMicStream () {
        yield new Float32Array(0)
        yield new Float32Array(2400)
        yield speechABytes.subarray(0, 101) // unaligned byte split!
        yield speechABytes.subarray(101)
        yield new Float32Array(4800)
        yield makeSpeechLikeWaveform(0.45) // active at EOF -> flushed by vad.flush() and split across maxChunkSec=0.25!
      }
      const streamedMoon = []
      for await (const seg of sttRoot.transcribeMoonshineStream(mixedMicStream(), {
        model: fp32Dir,
        maxChunkSec: 0.25,
        maxTokens: 2,
        vadOptions: { minSpeechMs: 100, minSilenceMs: 150 }
      })) {
        streamedMoon.push(seg)
      }
      assert.ok(streamedMoon.length >= 2)
      assert.ok(streamedMoon[0].text.includes('moon'))

      // Early break from auto-loaded transcribeMoonshineStream disposes owned Moonshine cleanly (0 B leak)
      let moonBreakCount = 0
      for await (const seg of sttRoot.transcribeMoonshineStream(makeSpeechLikeWaveform(0.5), {
        model: fp32Dir,
        vad: false,
        maxChunkSec: 0.2,
        maxTokens: 2
      })) {
        assert.ok(seg.text.length > 0)
        if (++moonBreakCount === 1) break
      }

      // Empty Float32Array on transcribeMoonshineStream returns 0 segments
      const emptyMoonStream = []
      for await (const seg of sttRoot.transcribeMoonshineStream(new Float32Array(0), { model: fp32Dir })) {
        emptyMoonStream.push(seg)
      }
      assert.equal(emptyMoonStream.length, 0)

      // Stream error & AbortSignal cancellation guards
      await assert.rejects(
        async () => {
          for await (const _s of sttRoot.transcribeMoonshineStream(new Float32Array(100), null)) {
            assert.fail(String(_s))
          }
        },
        MLXError
      )
      await assert.rejects(
        async () => {
          for await (const _s of sttRoot.transcribeMoonshineStream(new Float32Array(100), { modelInstance: {} })) {
            assert.fail(String(_s))
          }
        },
        MLXError
      )
      await assert.rejects(
        async () => {
          for await (const _s of sttRoot.transcribeMoonshineStream(new Float32Array(100), { signal: 'bad' })) {
            assert.fail(String(_s))
          }
        },
        MLXError
      )
      const preAborted = new AbortController()
      preAborted.abort()
      await assert.rejects(
        async () => {
          for await (const _s of sttRoot.transcribeMoonshineStream(new Float32Array(100), { signal: preAborted.signal })) {
            assert.fail(String(_s))
          }
        },
        MLXError
      )
      await assert.rejects(
        async () => {
          for await (const _s of sttRoot.transcribeMoonshineStream(['bad-chunk'], { model: fp32Dir })) {
            assert.fail(String(_s))
          }
        },
        MLXError
      )
      // Mid-stream abort during chunk iteration & mid-decode abort during evalAsync
      const midStreamCtrl = new AbortController()
      async function * abortingStream () {
        yield makeSpeechLikeWaveform(0.25)
        midStreamCtrl.abort()
        yield new Float32Array(4000)
      }
      await assert.rejects(
        async () => {
          for await (const _s of sttRoot.transcribeMoonshineStream(abortingStream(), {
            model: fp32Dir,
            signal: midStreamCtrl.signal
          })) {
            assert.fail(String(_s))
          }
        },
        MLXError
      )
      {
        using mAbort = await loadMoonshine(fp32Dir)
        const evalAbortCtrl = new AbortController()
        const p = transcribeMoonshine(makeSpeechLikeWaveform(0.35), {
          modelInstance: mAbort,
          vad: false,
          maxTokens: 4,
          signal: evalAbortCtrl.signal
        })
        setImmediate(() => evalAbortCtrl.abort())
        await assert.rejects(() => p, MLXError)
      }

      const ownedRes1 = await sttRoot.transcribe(makeSpeechLikeWaveform(0.45), { model: fp32Dir, vad: true, maxTokens: 2 })
      assert.ok(ownedRes1.text.length > 0)
      const ownedRes2 = await transcribeMoonshine(makeSpeechLikeWaveform(0.45), { model: q4Dir, vad: false, maxTokens: 2 })
      assert.equal(typeof ownedRes2.text, 'string')

      // 3. Error & cleanup guards in loadMoonshine / loadModel / transcribeMoonshine / transcribe
      await assert.rejects(() => loadMoonshine(fp32Dir, null), MLXError)
      await assert.rejects(() => sttRoot.loadModel(fp32Dir, null), MLXError)
      await assert.rejects(() => loadMoonshine(badDir), MLXError)
      await assert.rejects(() => sttRoot.loadModel(badDir), MLXError)

      fs.writeFileSync(path.join(badDir, 'config.json'), '{bad')
      await assert.rejects(() => loadMoonshine(badDir), MLXError)
      await assert.rejects(() => sttRoot.loadModel(badDir), MLXError)

      fs.writeFileSync(path.join(badDir, 'config.json'), JSON.stringify(tinyCfg))
      await assert.rejects(() => loadMoonshine(badDir), MLXError)

      // Mismatched strict weights triggers catch -> model.dispose() without leaking
      fs.copyFileSync(path.join(whisperDir, 'model.safetensors'), path.join(badDir, 'model.safetensors'))
      await assert.rejects(() => loadMoonshine(badDir, { revision: 'main', cacheDir: os.tmpdir() }), MLXError)

      await assert.rejects(() => transcribeMoonshine(new Float32Array(100), null), MLXError)
      await assert.rejects(() => transcribeMoonshine(new Float32Array(100), { format: 'bad' }), MLXError)
      await assert.rejects(() => transcribeMoonshine(new Float32Array(100), { maxTokens: 0 }), MLXError)
      await assert.rejects(() => transcribeMoonshine(new Float32Array(100), { modelInstance: {} }), MLXError)
      await assert.rejects(() => sttRoot.transcribe(new Float32Array(100), { modelInstance: {} }), MLXError)
      {
        using m = await loadMoonshine(fp32Dir)
        await assert.rejects(() => transcribeMoonshine(new Float32Array(1000), { modelInstance: m, maxTokensPerSec: 0 }), MLXError)
      }
    } finally {
      fs.rmSync(fp32Dir, { recursive: true, force: true })
      fs.rmSync(q4Dir, { recursive: true, force: true })
      fs.rmSync(whisperDir, { recursive: true, force: true })
      fs.rmSync(badDir, { recursive: true, force: true })
    }

    clearCache()
    const delta = memorySnapshot().active - baseMem
    assert.equal(delta, 0, `Expected 0 B active memory delta after Moonshine loader & pipeline tests, got ${delta} B`)
  })

  it('exposes mlx-moonshine facade exports and defaults CLI --model to DEFAULT_MOONSHINE_MODEL', async () => {
    const expectedVersion = createRequire(import.meta.url)('../../seo/moonshine/package.json').version
    assert.equal(DEFAULT_MOONSHINE_MODEL, 'moonshine-ai/moonshine-tiny')
    assert.equal(moonshineFacade.version, expectedVersion)
    assert.equal(moonshineFacade.DEFAULT_MOONSHINE_MODEL, DEFAULT_MOONSHINE_MODEL)
    assert.equal(moonshineFacade.Moonshine, Moonshine)
    assert.equal(moonshineFacade.loadMoonshine, loadMoonshine)
    assert.equal(moonshineFacade.transcribeMoonshine, transcribeMoonshine)
    assert.equal(moonshineFacade.transcribe, sttRoot.transcribe)
    assert.equal(moonshineFacade.formatSrt, sttRoot.formatSrt)
    assert.equal(moonshineFacade.runCli, sttRoot.runCli)

    let helpOut = ''
    const helpCode = await moonshineFacade.runCli(
      ['--help'],
      { stdout: chunk => { helpOut += chunk } },
      { binName: 'mlx-moonshine', defaultModel: DEFAULT_MOONSHINE_MODEL }
    )
    assert.equal(helpCode, 0)
    assert.ok(helpOut.includes('Usage: mlx-moonshine'))
    assert.ok(helpOut.includes(DEFAULT_MOONSHINE_MODEL))

    let receivedOpts = null
    let cliOut = ''
    const runCode = await moonshineFacade.runCli(
      ['clip.wav'],
      { stdout: chunk => { cliOut += chunk } },
      {
        binName: 'mlx-moonshine',
        defaultModel: DEFAULT_MOONSHINE_MODEL,
        transcribeImpl: async (_audio, opts) => {
          receivedOpts = opts
          return 'Moonshine CLI ok\n'
        }
      }
    )
    assert.equal(runCode, 0)
    assert.equal(receivedOpts.model, DEFAULT_MOONSHINE_MODEL)
    assert.equal(cliOut, 'Moonshine CLI ok\n')
  })

  const CACHED_MOONSHINE_REPOS = [
    'moonshine-ai/moonshine-tiny',
    'moonshine-ai/moonshine-base'
  ].filter(repo => {
    try {
      resolveModelDir(repo)
      resolveModelDir('mlx-community/Kokoro-82M-bf16')
      return true
    } catch {
      return false
    }
  })

  it(
    'transcribes Kokoro-synthesized speech across locally cached Moonshine checkpoints with 0 B leak',
    { skip: CACHED_MOONSHINE_REPOS.length === 0 ? 'Cached Moonshine / Kokoro-82M-bf16 not present' : false },
    async () => {
      const { synthesize } = await import('mlx-tts')
      const synth = await synthesize('Testing our Apple Silicon pipeline.', {
        model: 'mlx-community/Kokoro-82M-bf16',
        voice: 'af_heart',
        play: false
      })
      const pcm16k = resample(synth.audio, synth.sampleRate, MOONSHINE_SAMPLE_RATE)

      clearCache()
      const baseMem = memorySnapshot().active

      for (const repo of CACHED_MOONSHINE_REPOS) {
        using realMoon = await loadMoonshine(repo)
        const res = await transcribeMoonshine(pcm16k, { modelInstance: realMoon })
        const lower = res.text.toLowerCase()
        assert.ok(
          lower.includes('apple') && lower.includes('silicon') && lower.includes('pipeline'),
          `Unexpected ${repo} transcript: "${res.text}"`
        )
      }

      clearCache()
      assert.equal(memorySnapshot().active - baseMem, 0)
    }
  )
})
