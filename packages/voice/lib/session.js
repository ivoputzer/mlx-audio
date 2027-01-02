import { EventEmitter } from 'node:events'
import { ERR_CODES, MLXError } from 'mlx-core'
import { playAudio, resample } from 'mlx-audio'
import { VADStream } from 'mlx-vad'
import { loadModel as loadSttModel, transcribe } from 'mlx-stt'
import {
  DEFAULT_KOKORO_MODEL,
  DEFAULT_KOKORO_VOICE,
  isTtsModel,
  loadTtsModel,
  synthesizeStream
} from 'mlx-tts'

export const DEFAULT_VOICE_STT_MODEL = 'mlx-community/whisper-large-v3-turbo'

const STREAM_CLAUSE_RE = /([.?!;]+\s+|\n+)/
const FINAL_CLAUSE_RE = /([.?!;]+(?=\s|$)|\n+)/

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function assertPlainOptions (value, fnName) {
  if (!isPlainObject(value)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  return value
}

function assertCleanString (value, fnName, label) {
  if (typeof value !== 'string' || value.trim().length === 0 || value.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-empty string without NUL bytes`
    )
  }
  return value
}

function assertPositiveFinite (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a finite number > 0, received ${String(value)}`
    )
  }
  return value
}

function isAbortLikeError (err, signal) {
  if (signal.aborted) {
    return true
  }
  if (!Error.isError(err)) {
    return false
  }
  return err.name === 'AbortError' || /abort/i.test(String(err.message))
}

export function extractSpeakableClauses (buffer, flush = false) {
  if (typeof buffer !== 'string') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'extractSpeakableClauses() buffer must be a string')
  }

  const boundaryRe = flush ? FINAL_CLAUSE_RE : STREAM_CLAUSE_RE
  const clauses = []
  let rest = buffer

  while (rest.length > 0) {
    const match = boundaryRe.exec(rest)
    if (match === null) {
      break
    }
    const splitEnd = match.index + match[0].length
    const piece = rest.slice(0, splitEnd).trim()
    if (piece.length > 0) {
      clauses.push(piece)
    }
    rest = rest.slice(splitEnd)
  }

  if (flush) {
    const tail = rest.trim()
    if (tail.length > 0) {
      clauses.push(tail)
    }
    return { clauses, remaining: '' }
  }

  return { clauses, remaining: rest }
}

function isSttEncoderDecoderModel (candidate) {
  return (
    candidate !== null &&
    (typeof candidate === 'object' || typeof candidate === 'function') &&
    typeof candidate.encode === 'function' &&
    typeof candidate.decode === 'function'
  )
}

function isAsyncOrSyncIterable (val) {
  return (
    val !== null &&
    typeof val === 'object' &&
    (typeof val[Symbol.asyncIterator] === 'function' || typeof val[Symbol.iterator] === 'function')
  )
}

export class VoiceSession extends EventEmitter {
  #state = 'idle'
  #disposed = false
  #ownsVad = false
  #sttSource
  #sttLoadOptions
  #loadedSttModel = null
  #ownsSttModel = false
  #ttsSource
  #ttsLoadOptions
  #loadedTtsPipeline = null
  #ownsTtsPipeline = false
  #onTurn
  #speaker
  #shouldPlay
  #spawnImpl
  #bargeInOnSpeechStart
  #pcmChunks = []
  #pcmBaseSample = 0
  #pcmTotalSamples = 0
  #turnCounter = 0
  #activeTurn = null
  #turnChain = Promise.resolve()

  constructor (options = {}) {
    super()
    const opts = assertPlainOptions(options, 'createVoiceSession')

    const sttModel = opts.sttModel === undefined
      ? DEFAULT_VOICE_STT_MODEL
      : assertCleanString(opts.sttModel, 'createVoiceSession', 'sttModel')
    const ttsModel = opts.ttsModel === undefined
      ? DEFAULT_KOKORO_MODEL
      : assertCleanString(opts.ttsModel, 'createVoiceSession', 'ttsModel')
    const voice = opts.voice === undefined
      ? DEFAULT_KOKORO_VOICE
      : assertCleanString(opts.voice, 'createVoiceSession', 'voice')
    const speed = opts.speed === undefined
      ? 1.0
      : assertPositiveFinite(opts.speed, 'createVoiceSession', 'speed')

    if (opts.onTurn !== undefined && typeof opts.onTurn !== 'function') {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'createVoiceSession() onTurn must be a function')
    }
    if (opts.speaker !== undefined && opts.speaker !== null && typeof opts.speaker !== 'function') {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'createVoiceSession() speaker must be a function or null')
    }

    let vad
    if (opts.vad !== undefined && opts.vad !== null) {
      if (!(opts.vad instanceof VADStream)) {
        throw new MLXError(ERR_CODES.INVALID_ARG, 'createVoiceSession() vad must be a VADStream instance')
      }
      vad = opts.vad
      this.#ownsVad = false
    } else {
      const vadOpts = isPlainObject(opts.vadOptions) ? { ...opts.vadOptions } : {}
      if (opts.sampleRate !== undefined) {
        vadOpts.sampleRate = opts.sampleRate
      }
      vad = new VADStream(vadOpts)
      this.#ownsVad = true
    }

    this.vad = vad
    this.sampleRate = vad.sampleRate
    this.sttModel = sttModel
    this.ttsModel = ttsModel
    this.voice = voice
    this.speed = speed
    this.history = []

    this.#sttSource = opts.stt ?? null
    this.#sttLoadOptions = isPlainObject(opts.sttLoadOptions) ? opts.sttLoadOptions : {}
    this.#ttsSource = opts.tts ?? null
    this.#ttsLoadOptions = isPlainObject(opts.ttsLoadOptions) ? opts.ttsLoadOptions : {}
    this.#onTurn = opts.onTurn ?? (transcript => transcript)
    this.#speaker = opts.speaker ?? null
    this.#shouldPlay = Boolean(opts.play ?? false)
    this.#spawnImpl = opts.spawnImpl
    this.#bargeInOnSpeechStart = opts.bargeInOnSpeechStart === undefined
      ? true
      : Boolean(opts.bargeInOnSpeechStart)

    const hookPairs = [
      ['speechstart', opts.onSpeechStart],
      ['transcript', opts.onTranscript],
      ['responsechunk', opts.onResponseChunk],
      ['audio', opts.onAudioOutput],
      ['bargein', opts.onBargeIn],
      ['statechange', opts.onStateChange],
      ['error', opts.onError]
    ]
    for (let i = 0; i < hookPairs.length; i++) {
      const [evt, fn] = hookPairs[i]
      if (typeof fn === 'function') {
        this.on(evt, fn)
      }
    }
  }

  get state () {
    return this.#state
  }

  get disposed () {
    return this.#disposed
  }

  get activeTurnId () {
    return this.#activeTurn !== null ? this.#activeTurn.turnId : null
  }

  #setState (nextState) {
    if (this.#state === 'closed' || this.#state === nextState) {
      return
    }
    const previousState = this.#state
    this.#state = nextState
    this.emit('statechange', { state: nextState, previousState })
  }

  #assertLive (methodName) {
    if (this.#disposed) {
      throw new MLXError(ERR_CODES.DISPOSED, `VoiceSession.${methodName}() called on a closed session`)
    }
  }

  #emitError (err, context) {
    if (this.listenerCount('error') > 0) {
      this.emit('error', err, context)
    }
  }

  #appendPcmHistory (chunk) {
    if (chunk.length === 0) return
    this.#pcmChunks.push(new Float32Array(chunk))
    this.#pcmTotalSamples += chunk.length
  }

  #slicePcmSpan (startSample, endSample) {
    const clampedStart = Math.max(this.#pcmBaseSample, startSample)
    const clampedEnd = Math.min(this.#pcmTotalSamples, Math.max(clampedStart, endSample))
    const outLen = clampedEnd - clampedStart
    const out = new Float32Array(outLen)

    let cursor = this.#pcmBaseSample
    let writePos = 0
    for (let i = 0; i < this.#pcmChunks.length; i++) {
      const buf = this.#pcmChunks[i]
      const bufStart = cursor
      cursor += buf.length
      const subStart = Math.min(buf.length, Math.max(0, clampedStart - bufStart))
      const subEnd = Math.max(subStart, Math.min(buf.length, clampedEnd - bufStart))
      const sliceView = buf.subarray(subStart, subEnd)
      out.set(sliceView, writePos)
      writePos += sliceView.length
    }
    return out
  }

  #prunePcmBefore (sampleIndex) {
    while (this.#pcmChunks.length > 0) {
      const first = this.#pcmChunks[0]
      if (this.#pcmBaseSample + first.length <= sampleIndex) {
        this.#pcmBaseSample += first.length
        this.#pcmChunks.shift()
      } else {
        break
      }
    }
  }

  async #transcribeSamples (samples, signal) {
    if (this.#sttSource !== null && (typeof this.#sttSource === 'object' || typeof this.#sttSource === 'function')) {
      if (typeof this.#sttSource.transcribe === 'function') {
        const res = await this.#sttSource.transcribe(samples, {
          sampleRate: this.sampleRate,
          signal
        })
        return typeof res === 'string' ? res : String(res?.text ?? '')
      }
      if (isSttEncoderDecoderModel(this.#sttSource)) {
        const res = await transcribe(samples, {
          modelInstance: this.#sttSource,
          vad: false,
          timestamps: false,
          signal
        })
        return res.text
      }
      if (typeof this.#sttSource === 'function') {
        const customRes = await this.#sttSource(samples, {
          sampleRate: this.sampleRate,
          signal
        })
        return typeof customRes === 'string' ? customRes : String(customRes?.text ?? '')
      }
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'VoiceSession stt option must be a transcribe function, { transcribe }, or STT encoder-decoder model'
      )
    }

    if (this.#loadedSttModel === null) {
      this.#loadedSttModel = await loadSttModel(this.sttModel, this.#sttLoadOptions)
      this.#ownsSttModel = true
    }
    const res = await transcribe(samples, {
      modelInstance: this.#loadedSttModel,
      vad: false,
      timestamps: false,
      signal
    })
    return res.text
  }

  async * #synthesizeClauseStream (clauseText, options, signal) {
    const voice = options.voice ?? this.voice
    const speed = options.speed ?? this.speed

    if (this.#ttsSource !== null && (typeof this.#ttsSource === 'object' || typeof this.#ttsSource === 'function')) {
      if (typeof this.#ttsSource.synthesizeStream === 'function') {
        yield * this.#ttsSource.synthesizeStream(clauseText, { voice, speed, signal })
        return
      }
      if (typeof this.#ttsSource.stream === 'function') {
        yield * this.#ttsSource.stream(clauseText, { voice, speed, signal })
        return
      }
      if (isTtsModel(this.#ttsSource)) {
        yield * synthesizeStream(clauseText, {
          modelInstance: this.#ttsSource,
          voice,
          speed,
          signal
        })
        return
      }
      if (typeof this.#ttsSource === 'function') {
        yield * this.#ttsSource(clauseText, { voice, speed, signal })
        return
      }
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'VoiceSession tts option must be a synthesizeStream function, TtsPipeline, TTS model, or { stream }'
      )
    }

    if (this.#loadedTtsPipeline === null) {
      this.#loadedTtsPipeline = await loadTtsModel(this.ttsModel, {
        voice: this.voice,
        ...this.#ttsLoadOptions
      })
      this.#ownsTtsPipeline = true
    }
    yield * this.#loadedTtsPipeline.stream(clauseText, { voice, speed, signal })
  }

  async #deliverAudioChunk (turnId, step, signal) {
    const audio = step.audio ?? step.samples
    const sampleRate = step.sampleRate ?? 24000
    const payload = {
      turnId,
      text: step.text ?? '',
      phonemes: step.phonemes ?? '',
      audio,
      sampleRate,
      duration: step.duration ?? (audio.length / sampleRate)
    }
    this.emit('audio', payload)

    if (signal.aborted) {
      return payload
    }

    if (this.#speaker !== null) {
      await this.#speaker(audio, {
        turnId,
        text: payload.text,
        sampleRate,
        signal
      })
    } else if (this.#shouldPlay && audio.length > 0) {
      const playOpts = { sampleRate, signal }
      if (this.#spawnImpl !== undefined) {
        playOpts.spawnImpl = this.#spawnImpl
      }
      await playAudio(audio, playOpts)
    }
    return payload
  }

  async * #iterateSynthesizedClauses (clauseSource, ttsOptions, signal) {
    for await (const clause of clauseSource) {
      if (signal.aborted) return
      yield * this.#synthesizeClauseStream(clause, ttsOptions, signal)
    }
  }

  async #speakClauses (turnId, clauseSource, ttsOptions, signal, collectedChunks) {
    const iterator = this.#iterateSynthesizedClauses(clauseSource, ttsOptions, signal)[Symbol.asyncIterator]()
    let nextPromise = null
    try {
      let current = await iterator.next()
      while (!current.done) {
        this.#setState('speaking')
        nextPromise = iterator.next()
        nextPromise.catch(Boolean)
        const delivered = await this.#deliverAudioChunk(turnId, current.value, signal)
        collectedChunks.push(delivered)
        if (signal.aborted) break
        const pending = nextPromise
        nextPromise = null
        current = await pending
      }
    } finally {
      if (nextPromise !== null) {
        await nextPromise.catch(Boolean)
      }
      await iterator.return()
    }
  }

  async * #clausesFromTurnStream (turnId, turnReply, signal, acc) {
    let pendingBuf = ''
    for await (const rawDelta of turnReply) {
      if (signal.aborted) {
        break
      }
      const delta = String(rawDelta ?? '')
      if (delta.length === 0) continue
      acc.responseText += delta
      pendingBuf += delta
      this.emit('responsechunk', { turnId, delta })

      const { clauses, remaining } = extractSpeakableClauses(pendingBuf, false)
      pendingBuf = remaining
      for (let i = 0; i < clauses.length; i++) {
        yield clauses[i]
      }
    }
    if (!signal.aborted) {
      const { clauses } = extractSpeakableClauses(pendingBuf, true)
      for (let i = 0; i < clauses.length; i++) {
        yield clauses[i]
      }
    }
  }

  #abortActiveTurn (reason) {
    if (this.#activeTurn === null) {
      return false
    }
    const active = this.#activeTurn
    if (active.aborted) {
      return false
    }
    active.aborted = true
    const previousState = this.#state
    active.controller.abort()
    this.emit('bargein', {
      turnId: active.turnId,
      reason,
      previousState
    })
    return true
  }

  interrupt (reason = 'manual') {
    this.#assertLive('interrupt')
    const interrupted = this.#abortActiveTurn(String(reason))
    if (interrupted) {
      this.#setState(this.vad.isSpeaking ? 'listening' : 'idle')
    }
    return interrupted
  }

  #launchTurn (runnerFn) {
    const turnId = ++this.#turnCounter
    const controller = new AbortController()
    const record = {
      turnId,
      controller,
      aborted: false,
      promise: null
    }
    this.#activeTurn = record

    const taskPromise = this.#turnChain.then(async () => {
      if (record.aborted || this.#disposed) {
        return {
          turnId,
          transcript: '',
          responseText: '',
          interrupted: true,
          audioChunks: []
        }
      }
      return runnerFn(turnId, controller.signal)
    }).finally(() => {
      if (this.#activeTurn === record) {
        this.#activeTurn = null
        if (!this.#disposed) {
          this.#setState(this.vad.isSpeaking ? 'listening' : 'idle')
        }
      }
    })

    record.promise = taskPromise
    this.#turnChain = taskPromise.catch(() => {})
    return record
  }

  async #executeAudioTurn (samples, segment, turnId, signal) {
    const audioChunks = []
    let transcript = ''
    let responseText = ''

    try {
      this.#setState('thinking')
      transcript = (await this.#transcribeSamples(samples, signal)).trim()
      if (signal.aborted) {
        return { turnId, transcript, responseText: '', interrupted: true, audioChunks }
      }
      if (transcript.length === 0) {
        return { turnId, transcript: '', responseText: '', interrupted: false, audioChunks }
      }

      this.emit('transcript', { turnId, text: transcript, segment })
      this.history.push({ role: 'user', text: transcript, turnId })

      const turnReply = await this.#onTurn(transcript, {
        turnId,
        segment,
        signal,
        history: this.history,
        session: this
      })
      if (signal.aborted) {
        return { turnId, transcript, responseText: '', interrupted: true, audioChunks }
      }

      if (typeof turnReply === 'string') {
        responseText = turnReply.trim()
        if (responseText.length > 0) {
          this.emit('responsechunk', { turnId, delta: turnReply })
          const { clauses } = extractSpeakableClauses(responseText, true)
          await this.#speakClauses(turnId, clauses, {}, signal, audioChunks)
        }
      } else if (isAsyncOrSyncIterable(turnReply)) {
        const streamAcc = { responseText: '' }
        await this.#speakClauses(
          turnId,
          this.#clausesFromTurnStream(turnId, turnReply, signal, streamAcc),
          {},
          signal,
          audioChunks
        )
        responseText = streamAcc.responseText.trim()
      }

      const interrupted = signal.aborted
      if (!interrupted && responseText.length > 0) {
        this.history.push({ role: 'assistant', text: responseText, turnId })
      }
      return { turnId, transcript, responseText, interrupted, audioChunks }
    } catch (err) {
      if (isAbortLikeError(err, signal)) {
        return { turnId, transcript, responseText: responseText.trim(), interrupted: true, audioChunks }
      }
      this.#emitError(err, { turnId, phase: 'turn' })
      throw err
    }
  }

  async pushAudio (chunk) {
    this.#assertLive('pushAudio')
    if (!(chunk instanceof Float32Array)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'VoiceSession.pushAudio() chunk must be a Float32Array')
    }

    const offsetBefore = this.vad.totalSamplesProcessed
    const wasSpeaking = this.vad.isSpeaking
    this.#appendPcmHistory(chunk)

    const segments = this.vad.process(chunk)
    const nowSpeaking = this.vad.isSpeaking
    const speechStarted = !wasSpeaking && (nowSpeaking || segments.length > 0)

    let bargedIn = false
    if (speechStarted) {
      this.emit('speechstart', { sampleOffset: offsetBefore })
      if (this.#bargeInOnSpeechStart && this.#activeTurn !== null) {
        bargedIn = this.#abortActiveTurn('speech_onset')
      }
    }

    if (nowSpeaking && this.#activeTurn === null) {
      this.#setState('listening')
    }

    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i]
      const segSamples = this.#slicePcmSpan(seg.startSample, seg.endSample)
      this.#prunePcmBefore(seg.endSample)
      this.#launchTurn((turnId, signal) =>
        this.#executeAudioTurn(segSamples, seg, turnId, signal)
      )
    }

    if (!nowSpeaking && this.#activeTurn === null) {
      this.#prunePcmBefore(Math.max(0, this.#pcmTotalSamples - this.sampleRate))
      this.#setState('idle')
    }

    return {
      segments,
      bargedIn,
      activeTurnId: this.activeTurnId
    }
  }

  async say (text, options = {}) {
    this.#assertLive('say')
    assertCleanString(text, 'VoiceSession.say', 'text')
    const opts = assertPlainOptions(options, 'VoiceSession.say')

    if (this.#activeTurn !== null) {
      this.#abortActiveTurn('say_preempt')
    }

    const record = this.#launchTurn(async (turnId, signal) => {
      const audioChunks = []
      try {
        const { clauses } = extractSpeakableClauses(text, true)
        await this.#speakClauses(turnId, clauses, opts, signal, audioChunks)
        const interrupted = signal.aborted
        if (!interrupted) {
          this.history.push({ role: 'assistant', text: text.trim(), turnId })
        }
        return {
          turnId,
          transcript: '',
          responseText: text.trim(),
          interrupted,
          audioChunks
        }
      } catch (err) {
        if (isAbortLikeError(err, signal)) {
          return {
            turnId,
            transcript: '',
            responseText: text.trim(),
            interrupted: true,
            audioChunks
          }
        }
        this.#emitError(err, { turnId, phase: 'say' })
        throw err
      }
    })

    return record.promise
  }

  async speak (text, options = {}) {
    return this.say(text, options)
  }

  async waitForIdle () {
    await this.#turnChain
  }

  async flush () {
    this.#assertLive('flush')
    const tailSegments = this.vad.flush()
    for (let i = 0; i < tailSegments.length; i++) {
      const seg = tailSegments[i]
      const segSamples = this.#slicePcmSpan(seg.startSample, seg.endSample)
      this.#prunePcmBefore(seg.endSample)
      this.#launchTurn((turnId, signal) =>
        this.#executeAudioTurn(segSamples, seg, turnId, signal)
      )
    }
    await this.#turnChain
    this.#pcmChunks = []
    this.#pcmBaseSample = this.#pcmTotalSamples
    if (!this.#disposed) {
      this.#setState('idle')
    }
    return tailSegments
  }

  close () {
    if (this.#disposed) {
      return false
    }
    this.#abortActiveTurn('close')
    this.#disposed = true
    this.#state = 'closed'
    this.#pcmChunks = []

    if (this.#ownsVad) {
      this.vad.dispose()
    }
    if (this.#ownsSttModel && this.#loadedSttModel !== null) {
      this.#loadedSttModel.dispose()
      this.#loadedSttModel = null
    }
    if (this.#ownsTtsPipeline && this.#loadedTtsPipeline !== null) {
      this.#loadedTtsPipeline.dispose()
      this.#loadedTtsPipeline = null
    }
    return true
  }

  dispose () {
    return this.close()
  }

  async closeAsync () {
    if (this.#disposed) {
      return false
    }
    this.#abortActiveTurn('close')
    await this.#turnChain
    return this.close()
  }

  [Symbol.dispose] () {
    this.close()
  }

  async [Symbol.asyncDispose] () {
    await this.closeAsync()
  }
}

export function createVoiceSession (options = {}) {
  return new VoiceSession(options)
}

function concatUint8 (a, b) {
  if (a.length === 0) return b
  const out = new Uint8Array(a.length + b.length)
  out.set(a, 0)
  out.set(b, a.length)
  return out
}

function decodeWavStreamChunk (rawChunk, wavState, targetSampleRate) {
  if (rawChunk instanceof Float32Array) {
    return rawChunk
  }
  if (!(rawChunk instanceof Uint8Array || ArrayBuffer.isView(rawChunk))) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'runDuplexStream() iterable chunks must be Float32Array or Uint8Array/Buffer'
    )
  }

  let bytes = new Uint8Array(rawChunk.buffer, rawChunk.byteOffset, rawChunk.byteLength)

  if (!wavState.headerDone) {
    wavState.headerBuf = concatUint8(wavState.headerBuf, bytes)
    const h = wavState.headerBuf
    if (h.length < 12) {
      return new Float32Array(0)
    }
    const riff = String.fromCharCode(h[0], h[1], h[2], h[3])
    const wave = String.fromCharCode(h[8], h[9], h[10], h[11])
    if (riff !== 'RIFF' || wave !== 'WAVE') {
      throw new MLXError(ERR_CODES.IO, 'runDuplexStream() invalid RIFF/WAVE header on wav stream')
    }

    const view = new DataView(h.buffer, h.byteOffset, h.byteLength)
    let cursor = 12
    let fmt = null

    while (cursor + 8 <= h.length) {
      const tag = String.fromCharCode(h[cursor], h[cursor + 1], h[cursor + 2], h[cursor + 3])
      const size = view.getUint32(cursor + 4, true)
      if (tag === 'data') {
        if (fmt === null) {
          throw new MLXError(ERR_CODES.IO, 'runDuplexStream() encountered WAV "data" chunk before "fmt "')
        }
        wavState.fmt = fmt
        wavState.dataRemaining = size
        wavState.headerDone = true
        bytes = h.subarray(cursor + 8)
        wavState.headerBuf = new Uint8Array(0)
        break
      }

      const nextCursor = cursor + 8 + size + (size & 1)
      if (nextCursor > h.length) {
        return new Float32Array(0)
      }

      if (tag === 'fmt ') {
        const formatTag = size >= 16 ? view.getUint16(cursor + 8, true) : 0
        const channels = size >= 16 ? view.getUint16(cursor + 10, true) : 0
        const sampleRate = size >= 16 ? view.getUint32(cursor + 12, true) : 0
        const bitsPerSample = size >= 16 ? view.getUint16(cursor + 22, true) : 0
        const validEncoding =
          (formatTag === 1 && bitsPerSample === 16) ||
          (formatTag === 3 && bitsPerSample === 32)
        if (channels < 1 || sampleRate < 1 || !validEncoding) {
          throw new MLXError(
            ERR_CODES.INVALID_DTYPE,
            'runDuplexStream() wav stream requires 16-bit PCM or 32-bit IEEE float RIFF/WAVE'
          )
        }
        fmt = { formatTag, channels, sampleRate, bitsPerSample }
      }
      cursor = nextCursor
    }

    if (!wavState.headerDone) {
      return new Float32Array(0)
    }
  }

  const merged = concatUint8(wavState.carry, bytes)
  const cappedLen = Math.min(merged.length, wavState.dataRemaining)
  const { fmt } = wavState
  const bytesPerSample = fmt.bitsPerSample >>> 3
  const frameBytes = fmt.channels * bytesPerSample
  const usable = cappedLen - (cappedLen % frameBytes)
  wavState.carry = merged.slice(usable, cappedLen)
  wavState.dataRemaining -= usable

  const numFrames = usable / frameBytes
  if (numFrames === 0) {
    return new Float32Array(0)
  }

  const dv = new DataView(merged.buffer, merged.byteOffset, usable)
  const mono = new Float32Array(numFrames)
  const invCh = 1 / fmt.channels
  let p = 0
  for (let f = 0; f < numFrames; f++) {
    let acc = 0
    for (let c = 0; c < fmt.channels; c++, p += bytesPerSample) {
      acc += fmt.formatTag === 3 ? dv.getFloat32(p, true) : (dv.getInt16(p, true) / 32768)
    }
    mono[f] = acc * invCh
  }
  return fmt.sampleRate === targetSampleRate
    ? mono
    : resample(mono, fmt.sampleRate, targetSampleRate)
}

function coerceAudioChunkToFloat32 (rawChunk, inputFormat, carryRef) {
  if (rawChunk instanceof Float32Array) {
    return rawChunk
  }
  if (!(rawChunk instanceof Uint8Array || ArrayBuffer.isView(rawChunk))) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'runDuplexStream() iterable chunks must be Float32Array or Uint8Array/Buffer'
    )
  }

  const bytes = new Uint8Array(rawChunk.buffer, rawChunk.byteOffset, rawChunk.byteLength)
  const merged = concatUint8(carryRef.bytes, bytes)

  const bytesPerSample = inputFormat === 's16le' ? 2 : 4
  const usableBytes = merged.length - (merged.length % bytesPerSample)
  carryRef.bytes = merged.slice(usableBytes)

  const numSamples = usableBytes / bytesPerSample
  if (numSamples === 0) {
    return new Float32Array(0)
  }

  const view = new DataView(merged.buffer, merged.byteOffset, usableBytes)
  const out = new Float32Array(numSamples)
  if (inputFormat === 's16le') {
    for (let i = 0; i < numSamples; i++) {
      out[i] = view.getInt16(i * 2, true) / 32768
    }
  } else {
    for (let i = 0; i < numSamples; i++) {
      out[i] = view.getFloat32(i * 4, true)
    }
  }
  return out
}

export async function runDuplexStream (audioIterable, options = {}) {
  if (!isAsyncOrSyncIterable(audioIterable)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'runDuplexStream() first argument must be an AsyncIterable or Iterable of audio chunks'
    )
  }
  const opts = assertPlainOptions(options, 'runDuplexStream')
  const inputFormat = opts.inputFormat === undefined ? 'f32le' : opts.inputFormat
  if (inputFormat !== 'f32le' && inputFormat !== 's16le' && inputFormat !== 'wav') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `runDuplexStream() inputFormat must be "f32le", "s16le", or "wav", received "${String(inputFormat)}"`
    )
  }

  const ownsSession = !(opts.session instanceof VoiceSession)
  const session = ownsSession ? createVoiceSession(opts) : opts.session

  const transcripts = []
  const responses = []
  const audioOutputs = []
  const bargeIns = []

  const onTranscript = ev => transcripts.push(ev)
  const onAudio = ev => audioOutputs.push(ev)
  const onBarge = ev => bargeIns.push(ev)

  session.on('transcript', onTranscript)
  session.on('audio', onAudio)
  session.on('bargein', onBarge)

  const carryRef = { bytes: new Uint8Array(0) }
  const wavState = {
    headerDone: false,
    headerBuf: new Uint8Array(0),
    carry: new Uint8Array(0),
    fmt: null,
    dataRemaining: 0
  }

  try {
    for await (const rawChunk of audioIterable) {
      const pcm = inputFormat === 'wav'
        ? decodeWavStreamChunk(rawChunk, wavState, session.sampleRate)
        : coerceAudioChunkToFloat32(rawChunk, inputFormat, carryRef)
      if (pcm.length > 0) {
        await session.pushAudio(pcm)
      }
      // Yield a macrotask turn so background synthesis/speaker tasks advance naturally between live chunks
      if (opts.yieldBetweenChunks === true) {
        await new Promise(resolve => setImmediate(resolve))
      }
    }

    if (inputFormat === 'wav' && !wavState.headerDone && wavState.headerBuf.length > 0) {
      throw new MLXError(ERR_CODES.IO, 'runDuplexStream() truncated WAV stream header')
    }

    await session.flush()

    for (let i = 0; i < session.history.length; i++) {
      if (session.history[i].role === 'assistant') {
        responses.push(session.history[i])
      }
    }

    return {
      history: [...session.history],
      transcripts,
      responses,
      audioOutputs,
      bargeIns
    }
  } finally {
    session.off('transcript', onTranscript)
    session.off('audio', onAudio)
    session.off('bargein', onBarge)
    if (ownsSession) {
      session.close()
    }
  }
}
