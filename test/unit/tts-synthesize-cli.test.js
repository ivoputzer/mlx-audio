import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { Readable } from 'node:stream'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  memorySnapshot
} from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomSeed } from 'mlx-core/random'
import { saveWeights } from 'mlx-nn'
import { loadWav } from 'mlx-audio'
import {
  KokoroModel,
  TtsPipeline,
  VoicePrompt,
  isTtsModel,
  listTtsModelTypes,
  loadKokoro,
  loadTtsModel,
  registerTtsModel,
  resolveTtsModelType,
  runTtsCli,
  synthesize,
  synthesizeStream,
  unregisterTtsModel
} from 'mlx-tts'
import * as synthSubpath from 'mlx-tts/synthesize'

const MINI_CFG = Object.freeze({
  n_token: 178,
  hidden_dim: 32,
  style_dim: 32,
  dim_in: 16,
  n_layer: 1,
  max_conv_dim: 32,
  max_dur: 4,
  text_encoder_kernel_size: 3,
  sample_rate: 24000,
  plbert: {
    embedding_size: 32,
    hidden_size: 32,
    num_attention_heads: 4,
    intermediate_size: 64,
    max_position_embeddings: 64,
    num_hidden_layers: 1,
    type_vocab_size: 2
  },
  istftnet: {
    upsample_rates: [2, 2],
    upsample_kernel_sizes: [4, 4],
    upsample_initial_channel: 32,
    resblock_kernel_sizes: [3],
    resblock_dilation_sizes: [[1, 3]],
    gen_istft_n_fft: 8,
    gen_istft_hop_size: 2,
    num_harmonics: 2
  }
})

function createCaptureIo (extra = {}) {
  let out = ''
  let err = ''
  return {
    io: {
      stdout: s => { out += s },
      stderr: s => { err += s },
      ...extra
    },
    getOut: () => out,
    getErr: () => err
  }
}

describe('mlx-tts TtsPipeline, synthesizeStream, WAV/afplay Integration & Full CLI', () => {
  let baselineMemory = 0
  let tmpDir = null

  before(async () => {
    randomSeed(202604)
    clearCache()
    baselineMemory = memorySnapshot().active

    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-tts-pipeline-'))
    fs.mkdirSync(path.join(tmpDir, 'voices'))
    fs.writeFileSync(path.join(tmpDir, 'config.json'), JSON.stringify(MINI_CFG))

    using builder = new KokoroModel(MINI_CFG)
    await saveWeights(builder, path.join(tmpDir, 'model.safetensors'))

    using vHeart = array(new Float32Array(64).fill(0.2), [1, 1, 64])
    using vBella = array(new Float32Array(64).fill(0.35), [1, 1, 64])
    await saveSafetensors(path.join(tmpDir, 'voices', 'af_heart.safetensors'), { voice: vHeart })
    await saveSafetensors(path.join(tmpDir, 'voices', 'af_bella.safetensors'), { voice: vBella })
  })

  after(() => {
    if (tmpDir) fs.rmSync(tmpDir, { recursive: true, force: true })
    randomSeed(202604)
    clearCache()
    const delta = memorySnapshot().active - baselineMemory
    assert.equal(delta, 0, `Expected 0 B active Unified Memory leak in tts-synthesize-cli suite, got ${delta} B`)
  })

  it('manages TtsPipeline lifecycle, loadTtsModel(), and streaming AsyncGenerator cancellation cleanly', async () => {
    assert.equal(synthSubpath.TtsPipeline, TtsPipeline)
    assert.equal(synthSubpath.loadTtsModel, loadTtsModel)
    assert.equal(synthSubpath.synthesizeStream, synthesizeStream)

    assert.throws(() => new TtsPipeline({}), MLXError)
    const prevHfCache = process.env.HF_HUB_CACHE
    process.env.HF_HUB_CACHE = tmpDir
    try {
      await assert.rejects(() => loadTtsModel(), MLXError)
    } finally {
      if (prevHfCache === undefined) delete process.env.HF_HUB_CACHE
      else process.env.HF_HUB_CACHE = prevHfCache
    }
    await assert.rejects(() => loadTtsModel(''), MLXError)
    await assert.rejects(() => loadTtsModel(tmpDir, null), MLXError)

    // Default options on TtsPipeline & loadTtsModel
    {
      const rawModel = await loadKokoro(tmpDir)
      using directPipe = new TtsPipeline(rawModel)
      assert.equal(directPipe.defaultVoice, 'af_heart')
    }
    {
      using defaultPipe = await loadTtsModel(tmpDir)
      assert.equal(defaultPipe.defaultVoice, 'af_heart')
      assert.equal(defaultPipe.sampleRate, 24000)
      const nullProto = Object.create(null)
      const res = await defaultPipe.synthesize('Hi.', nullProto)
      assert.equal(res.voice, 'af_heart')
      assert.ok(res.audio.length > 0)
    }

    const pipe = await loadTtsModel(tmpDir, { voice: 'af_bella' })
    assert.equal(pipe.defaultVoice, 'af_bella')
    assert.equal(pipe.disposed, false)

    // Stream sentence-by-sentence via pipe.stream() and synthesize(..., { modelInstance: pipe })
    const streamed = []
    for await (const chunk of pipe.stream('First sentence. Second sentence!')) {
      streamed.push(chunk)
    }
    assert.equal(streamed.length, 2)
    assert.equal(streamed[0].index, 0)
    assert.equal(streamed[0].samples, streamed[0].audio)
    assert.equal(streamed[1].index, 1)

    const viaPipeInst = await synthesize('Hello pipeline.', { modelInstance: pipe })
    assert.ok(viaPipeInst.audio.length > 0)

    // await using TtsPipeline + AsyncIterable<string> & Iterable<string> streaming input + 1-chunk prefetch
    {
      await using asyncPipe = await loadTtsModel(tmpDir, { voice: 'af_heart' })
      async function * llmDeltas () {
        yield ''
        yield 'First streamed '
        yield 'sentence. Second clause! '
        yield 'Trailing tail'
      }
      const deltaChunks = []
      for await (const chunk of asyncPipe.stream(llmDeltas())) {
        deltaChunks.push(chunk)
      }
      assert.equal(deltaChunks.length, 3)
      assert.equal(deltaChunks[0].index, 0)
      assert.equal(deltaChunks[1].index, 1)
      assert.equal(deltaChunks[2].index, 2)

      const syncIterChunks = []
      for await (const chunk of synthesizeStream(['Hello sync. ', 'World!'], { modelInstance: asyncPipe })) {
        syncIterChunks.push(chunk)
      }
      assert.equal(syncIterChunks.length, 2)
    }

    // Early break while 1-chunk prefetch is in-flight awaits prefetched GPU work before disposing owned model
    let ttsBreakCount = 0
    for await (const chunk of synthesizeStream('One sentence. Two sentence. Three sentence.', {
      model: tmpDir
    })) {
      assert.equal(chunk.index, 0)
      if (++ttsBreakCount === 1) break
    }

    // Invalid synthesizeStream inputs & NUL delta & mid-delta abort
    await assert.rejects(
      async () => {
        for await (const _c of synthesizeStream(123, { modelInstance: pipe })) assert.fail(String(_c))
      },
      MLXError
    )
    await assert.rejects(
      async () => {
        for await (const chunk of synthesizeStream(['ok. ', 'bad\0delta'], { modelInstance: pipe })) {
          assert.ok(chunk.audio.length > 0)
        }
      },
      MLXError
    )
    const streamAbortCtrl = new AbortController()
    async function * abortingTextStream () {
      yield 'First sentence. '
      streamAbortCtrl.abort()
      yield 'Never spoken.'
    }
    await assert.rejects(
      async () => {
        for await (const chunk of synthesizeStream(abortingTextStream(), {
          modelInstance: pipe,
          signal: streamAbortCtrl.signal
        })) {
          assert.ok(chunk.audio.length > 0)
        }
      },
      MLXError
    )

    // Early break from auto-owned synthesizeStream disposes temporary model with 0 B leak
    let seen = 0
    for await (const chunk of synthesizeStream('One sentence. Two sentence.', { model: tmpDir })) {
      seen++
      if (chunk.index === 0) break
    }
    assert.equal(seen, 1)

    // AbortSignal cancellation (pre-aborted, mid-loop between chunks, and mid-chunk during synthesizePhonemes)
    const preAborted = new AbortController()
    preAborted.abort()
    await assert.rejects(
      () => synthesizeStream('Hello.', { modelInstance: pipe, signal: preAborted.signal }).next(),
      MLXError
    )

    const betweenChunks = new AbortController()
    await assert.rejects(
      async () => {
        for await (const c of synthesizeStream('First. Second.', { modelInstance: pipe, signal: betweenChunks.signal })) {
          if (c.index === 0) betweenChunks.abort()
        }
      },
      MLXError
    )

    {
      using hookModel = await loadKokoro(tmpDir)
      const duringSynth = new AbortController()
      const origSynth = hookModel.synthesizePhonemes.bind(hookModel)
      hookModel.synthesizePhonemes = async (...args) => {
        const res = await origSynth(...args)
        duringSynth.abort()
        return res
      }
      await assert.rejects(
        () => synthesizeStream('Hello.', { modelInstance: hookModel, signal: duringSynth.signal }).next(),
        MLXError
      )
    }

    // Invalid signal / speed / options guards on synthesizeStream
    await assert.rejects(() => synthesizeStream('Hi', null).next(), MLXError)
    await assert.rejects(() => synthesizeStream('Hi', { speed: -1 }).next(), MLXError)
    await assert.rejects(() => synthesizeStream('Hi', { signal: {} }).next(), MLXError)
    await assert.rejects(() => synthesizeStream('Hi', { modelInstance: {} }).next(), MLXError)

    // Dispose idempotence & post-dispose guards
    assert.equal(pipe.dispose(), true)
    assert.equal(pipe.dispose(), false)
    assert.equal(pipe.disposed, true)
    await assert.rejects(() => pipe.synthesize('after dispose'), MLXError)
    assert.throws(() => pipe.stream('after dispose'), MLXError)
    await assert.rejects(() => pipe.encodeVoicePrompt('af_heart'), MLXError)
    await assert.rejects(() => synthesize('after dispose', { modelInstance: pipe }), MLXError)

    // Disposed raw modelInstance guard
    const dispRaw = new KokoroModel(MINI_CFG)
    dispRaw.dispose()
    assert.equal(dispRaw.dispose(), false)
    assert.equal(dispRaw.disposed, true)
    await assert.rejects(() => synthesize('after model dispose', { modelInstance: dispRaw }), MLXError)

    // VoicePrompt array/object embedding tree disposal + post-dispose getter guard
    const arrA = array([1.0, 2.0])
    const arrB = array([3.0])
    const arrC = array([4.0])
    const vpTree = new VoicePrompt({
      embedding: [arrA, { nested: arrB, ignored: 42 }]
    })
    assert.ok(Array.isArray(vpTree.embedding))
    assert.equal(vpTree.dispose(), true)
    assert.equal(vpTree.dispose(), false)
    assert.equal(vpTree.disposed, true)
    assert.equal(arrA.available, false)
    assert.equal(arrB.available, false)
    assert.throws(() => vpTree.embedding, MLXError)

    const vpObj = new VoicePrompt({ embedding: { ref: arrC } })
    arrC.dispose() // already-disposed leaf is skipped safely
    await vpObj[Symbol.asyncDispose]()
    assert.equal(vpObj.disposed, true)

    // Multi-model TTS registry, custom structural zero-shot model, defaultSplitText & resolveTtsModelType
    assert.equal(isTtsModel(null), false)
    assert.equal(listTtsModelTypes().includes('kokoro'), true)
    assert.throws(() => registerTtsModel('mock', 'not-fn'), MLXError)
    assert.equal(resolveTtsModelType(tmpDir), 'kokoro')
    assert.equal(resolveTtsModelType(tmpDir, { modelType: 'MOCK_CLONE' }), 'mock_clone')

    const noCfgDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-tts-nocfg-'))
    const badCfgDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-tts-badcfg-'))
    const customCfgDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-tts-customcfg-'))
    try {
      assert.equal(resolveTtsModelType(noCfgDir, { revision: 'main', cacheDir: os.tmpdir() }), 'kokoro')
      fs.writeFileSync(path.join(badCfgDir, 'config.json'), '{bad')
      assert.throws(() => resolveTtsModelType(badCfgDir), MLXError)

      fs.writeFileSync(path.join(customCfgDir, 'config.json'), JSON.stringify({ model_type: 'mock_zero_shot' }))
      await assert.rejects(() => loadTtsModel(customCfgDir), MLXError)

      // Register a minimal structural zero-shot cloning model (no splitText, no synthesizeChunk, no dispose)
      registerTtsModel('mock_zero_shot', () => ({
        sampleRate: 24000,
        async synthesizePhonemes (textChunk) {
          return new Float32Array(textChunk.length * 10).fill(0.05)
        }
      }))

      using customPrompt = new VoicePrompt({ modelType: 'mock_zero_shot', voice: 'ref_speaker' })
      const customPipe = await loadTtsModel(customCfgDir, { voice: customPrompt })
      assert.equal(customPipe.defaultVoice, customPrompt)
      await assert.rejects(() => customPipe.encodeVoicePrompt(), MLXError)

      const customRes = await customPipe.synthesize('Hello zero shot! Second clause')
      assert.equal(customRes.voice, 'ref_speaker')
      assert.equal(customRes.chunks.length, 2)

      // Auto-owned custom model without dispose() method exercises ownsModel non-disposable cleanup branch
      const ownedCustomRes = await synthesize('Owned custom.', { model: customCfgDir })
      assert.equal(ownedCustomRes.chunks.length, 1)

      // Model with synthesizeChunk lacking phonemes & custom splitText returning []
      const minChunkModel = {
        sampleRate: 16000,
        defaultVoice: 'clone_default',
        splitText: t => (t === '@@@' ? [] : [{ text: t }]),
        synthesizeChunk: async () => ({ audio: new Float32Array(80) })
      }
      using minPipe = new TtsPipeline(minChunkModel, { defaultVoice: customPrompt })
      assert.equal(minPipe.defaultVoice, customPrompt)
      const minRes = await synthesize('Hi', { modelInstance: minChunkModel })
      assert.equal(minRes.voice, 'clone_default')
      const emptyCustomSplit = await synthesize('@@@', {
        modelInstance: minChunkModel,
        voice: { customObj: 1 }
      })
      assert.equal(emptyCustomSplit.voice, 'custom')
      assert.equal(emptyCustomSplit.audio.length, 0)

      // Minimal model using synthesizePhonemes without phonemes property on chunk
      const trailingEndModel = {
        sampleRate: 16000,
        synthesizePhonemes: async () => new Float32Array(16)
      }
      using defFallbackPipe = new TtsPipeline(trailingEndModel)
      assert.equal(defFallbackPipe.defaultVoice, 'af_heart')
      const trailingRes = await synthesize('Sentence ending with dot.', { modelInstance: trailingEndModel })
      assert.equal(trailingRes.chunks.length, 1)

      customPipe.dispose()
      assert.equal(unregisterTtsModel('mock_zero_shot'), true)

      // Verify lazy re-registration of 'kokoro' when registry was cleared
      assert.equal(unregisterTtsModel('kokoro'), true)
      using reRegPipe = await loadTtsModel(tmpDir)
      using pipePrompt = await reRegPipe.encodeVoicePrompt('af_heart')
      assert.equal(pipePrompt.voice, 'af_heart')
    } finally {
      fs.rmSync(noCfgDir, { recursive: true, force: true })
      fs.rmSync(badCfgDir, { recursive: true, force: true })
      fs.rmSync(customCfgDir, { recursive: true, force: true })
    }
  })

  it('writes 24 kHz WAV files and invokes playAudio cleanly from synthesize() and runTtsCli()', async () => {
    using model = await loadKokoro(tmpDir)
    const wavOut = path.join(tmpDir, 'out.wav')

    let playedSamples = null
    let playedOpts = null
    const mockPlay = async (samples, opts) => {
      playedSamples = samples
      playedOpts = opts
    }
    const controller = new AbortController()
    const dummySpawn = () => {}

    const res = await synthesize('Hello WAV export!', {
      modelInstance: model,
      outputPath: wavOut,
      play: true,
      playAudioImpl: mockPlay,
      signal: controller.signal,
      spawnImpl: dummySpawn
    })
    assert.equal(fs.existsSync(wavOut), true)
    const decoded = await loadWav(wavOut)
    assert.equal(decoded.sampleRate, 24000)
    assert.equal(decoded.samples.length, res.audio.length)
    assert.equal(playedSamples.length, res.audio.length)
    assert.equal(playedOpts.sampleRate, 24000)
    assert.equal(playedOpts.signal, controller.signal)
    assert.equal(playedOpts.spawnImpl, dummySpawn)

    // play: true on empty-phoneme output does not invoke playAudio
    playedSamples = null
    await synthesize('@@@', { modelInstance: model, play: true, playAudioImpl: mockPlay })
    assert.equal(playedSamples, null)

    await assert.rejects(() => synthesize('Hi', { modelInstance: model, playAudioImpl: 'bad' }), MLXError)

    // CLI 1: -o <file.wav> defaults to no-play
    const cliWav = path.join(tmpDir, 'cli.wav')
    let cliPlayCount = 0
    const cap1 = createCaptureIo({
      playAudio: async () => { cliPlayCount++ }
    })
    const code1 = await runTtsCli(
      ['-v', 'af_bella', '-s', '1.1', '-o', cliWav, 'Hello', 'CLI'],
      cap1.io,
      { binName: 'mlx-say', modelInstance: model }
    )
    assert.equal(code1, 0)
    assert.equal(cliPlayCount, 0)
    assert.equal(fs.existsSync(cliWav), true)
    assert.ok(cap1.getOut().includes(cliWav))

    // CLI 2: stdin string + default playback when -o is omitted
    const cap2 = createCaptureIo({
      stdin: 'Piped build complete!',
      playAudio: async () => { cliPlayCount++ }
    })
    const code2 = await runTtsCli([], cap2.io, { binName: 'mlx-say', modelInstance: model })
    assert.equal(code2, 0)
    assert.equal(cliPlayCount, 1)
    assert.equal(cap2.getOut(), '')

    // CLI 3: stdin AsyncIterable with multi-byte UTF-8 split mid-codepoint + "-" positional + custom config.version
    const splitIpaBytes = Buffer.from('həlˈoʊ', 'utf8')
    const idxStress = splitIpaBytes.indexOf(0xcb) // 2-byte UTF-8 'ˈ' = 0xCB 0x88 split across chunks!
    async function * streamChunks () {
      yield splitIpaBytes.subarray(0, idxStress + 1)
      yield splitIpaBytes.subarray(idxStress + 1)
      yield ' '
    }
    const cap3 = createCaptureIo({ stdin: streamChunks() })
    const code3 = await runTtsCli(['--phonemes', '--no-play', '-'], cap3.io, {
      modelInstance: model,
      version: '0.3.9'
    })
    assert.equal(code3, 0)
    assert.ok(cap3.getOut().includes('Synthesized'))

    const capVer = createCaptureIo()
    assert.equal(await runTtsCli(['-V'], capVer.io, { binName: 'mlx-kokoro', version: '0.3.9' }), 0)
    assert.equal(capVer.getOut(), 'mlx-kokoro v0.3.9\n')

    // CLI 4: non-TTY process.stdin fallback & TTY missing-input error & invalid --speed
    const origIsTty = process.stdin.isTTY
    try {
      Object.defineProperty(process.stdin, 'isTTY', { value: true, configurable: true })
      const capNoInput = createCaptureIo()
      assert.equal(await runTtsCli([], capNoInput.io, { modelInstance: model }), 1)
      assert.ok(capNoInput.getErr().includes('missing input text'))

      const capBadSpeed = createCaptureIo()
      assert.equal(await runTtsCli(['-s', '0', 'Hello'], capBadSpeed.io, { modelInstance: model }), 1)
      assert.ok(capBadSpeed.getErr().includes('--speed'))

      // Simulate non-TTY process.stdin pipe by temporarily swapping process.stdin getter
      const fakeStdin = Readable.from([Buffer.from('   \n', 'utf8')])
      fakeStdin.isTTY = false
      const origStdinDesc = Object.getOwnPropertyDescriptor(process, 'stdin')
      Object.defineProperty(process, 'stdin', { value: fakeStdin, configurable: true })
      try {
        const capEmptyPipe = createCaptureIo()
        assert.equal(await runTtsCli([], capEmptyPipe.io, { modelInstance: model }), 1)
        assert.ok(capEmptyPipe.getErr().includes('missing input text'))
      } finally {
        if (origStdinDesc) Object.defineProperty(process, 'stdin', origStdinDesc)
      }
    } finally {
      Object.defineProperty(process.stdin, 'isTTY', { value: origIsTty, configurable: true })
    }
  })
})
