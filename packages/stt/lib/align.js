import {
  ERR_CODES,
  MLXError,
  array,
  slice,
  tidy
} from 'mlx-core'

export const SECONDS_PER_WHISPER_FRAME = 0.02

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function round3 (val) {
  return Math.round(val * 1000) / 1000
}

function round4 (val) {
  return Math.round(val * 10000) / 10000
}

function normalize2dMatrix (input, fnName) {
  if (isPlainObject(input)) {
    const { data, rows, cols } = input
    if (
      !(data instanceof Float32Array || data instanceof Float64Array) ||
      !Number.isInteger(rows) ||
      !Number.isInteger(cols) ||
      rows < 1 ||
      cols < 1 ||
      data.length !== rows * cols
    ) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() flat matrix object must provide { data: Float32Array|Float64Array, rows >= 1, cols >= 1 }`
      )
    }
    return { flat: data, rows, cols, kind: 'object' }
  }

  if (input instanceof Float32Array || input instanceof Float64Array) {
    if (input.length < 1) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() 1D TypedArray must be non-empty`)
    }
    return { flat: input, rows: 1, cols: input.length, kind: '1d' }
  }

  if (!Array.isArray(input) || input.length < 1) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() expects a non-empty 2D matrix or flat matrix object`)
  }

  const rows = input.length
  const firstRow = input[0]
  const isRowLike = r => Array.isArray(r) || r instanceof Float32Array || r instanceof Float64Array
  if (!isRowLike(firstRow) || firstRow.length < 1) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() matrix rows must be non-empty arrays`)
  }
  const cols = firstRow.length
  const flat = new Float64Array(rows * cols)
  for (let r = 0; r < rows; r++) {
    const row = input[r]
    if (!isRowLike(row) || row.length !== cols) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() inconsistent row length at row ${r}; expected ${cols}`
      )
    }
    const base = r * cols
    for (let c = 0; c < cols; c++) {
      const v = row[c]
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `${fnName}() matrix entry [${r}, ${c}] must be a finite number`
        )
      }
      flat[base + c] = v
    }
  }
  return { flat, rows, cols, kind: '2d' }
}

export function dtw (costMatrix) {
  const { flat, rows: N, cols: M } = normalize2dMatrix(costMatrix, 'dtw')
  for (let i = 0; i < flat.length; i++) {
    if (!Number.isFinite(flat[i])) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'dtw() costMatrix entries must be finite numbers')
    }
  }

  const stride = M + 1
  const total = (N + 1) * stride
  const cost = new Float64Array(total)
  cost.fill(Infinity)
  cost[0] = 0

  // trace directions: 0 = diagonal (i-1, j-1), 1 = vertical (i-1, j), 2 = horizontal (i, j-1)
  const trace = new Uint8Array(total)

  for (let i = 1; i <= N; i++) {
    const rowOff = i * stride
    const prevRowOff = (i - 1) * stride
    const matRowOff = (i - 1) * M
    for (let j = 1; j <= M; j++) {
      const c0 = cost[prevRowOff + (j - 1)]
      const c1 = cost[prevRowOff + j]
      const c2 = cost[rowOff + (j - 1)]

      let minCost = c0
      let dir = 0
      if (c1 < minCost) {
        minCost = c1
        dir = 1
      }
      if (c2 < minCost) {
        minCost = c2
        dir = 2
      }

      cost[rowOff + j] = flat[matRowOff + (j - 1)] + minCost
      trace[rowOff + j] = dir
    }
  }

  // OpenAI Whisper boundary trace conditions: allow speech onset after frame 0 & early termination
  for (let j = 1; j <= M; j++) {
    trace[j] = 2
  }
  for (let i = 1; i <= N; i++) {
    trace[i * stride] = 1
  }

  const revText = []
  const revTime = []
  let i = N
  let j = M
  while (i > 0 || j > 0) {
    revText.push(Math.max(0, i - 1))
    revTime.push(Math.max(0, j - 1))
    const dir = trace[i * stride + j]
    if (dir === 0) {
      i--
      j--
    } else if (dir === 1) {
      i--
    } else {
      j--
    }
  }

  const len = revText.length
  const textIndices = new Int32Array(len)
  const timeIndices = new Int32Array(len)
  for (let k = 0; k < len; k++) {
    textIndices[k] = revText[len - 1 - k]
    timeIndices[k] = revTime[len - 1 - k]
  }
  return { textIndices, timeIndices }
}

function reflectIndex (idx, length) {
  let k = idx
  while (k < 0 || k >= length) {
    if (k < 0) {
      k = -k - 1
    }
    if (k >= length) {
      k = 2 * length - k - 1
    }
  }
  return k
}

export function medianFilter (matrix, filterWidth = 7) {
  if (
    typeof filterWidth !== 'number' ||
    !Number.isInteger(filterWidth) ||
    filterWidth < 1 ||
    filterWidth % 2 === 0
  ) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `medianFilter() filterWidth must be a positive odd integer, received ${String(filterWidth)}`
    )
  }

  const { flat, rows, cols, kind } = normalize2dMatrix(matrix, 'medianFilter')
  const out = new Float32Array(rows * cols)

  if (filterWidth === 1) {
    for (let i = 0; i < flat.length; i++) out[i] = flat[i]
  } else {
    const half = (filterWidth - 1) >> 1
    const windowBuf = new Float64Array(filterWidth)

    for (let r = 0; r < rows; r++) {
      const rowBase = r * cols
      for (let c = 0; c < cols; c++) {
        for (let w = 0; w < filterWidth; w++) {
          const srcCol = reflectIndex(c + w - half, cols)
          windowBuf[w] = flat[rowBase + srcCol]
        }
        windowBuf.sort()
        out[rowBase + c] = windowBuf[half]
      }
    }
  }

  if (kind === '1d') {
    return out
  }
  if (kind === 'object') {
    return { data: out, rows, cols }
  }
  const rowsOut = new Array(rows)
  for (let r = 0; r < rows; r++) {
    rowsOut[r] = out.slice(r * cols, (r + 1) * cols)
  }
  return rowsOut
}

export function resolveAlignmentHeads (config) {
  if (!isPlainObject(config)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'resolveAlignmentHeads() config must be a plain object')
  }
  const raw = config.alignment_heads ?? config.alignmentHeads
  if (Array.isArray(raw) && raw.length > 0) {
    return raw
  }
  const nLayer = config.n_text_layer ?? config.decoder_layers ?? 4
  const nHead = config.n_text_head ?? config.decoder_attention_heads ?? 6
  const startLayer = Math.floor(nLayer / 2)
  const heads = []
  for (let l = startLayer; l < nLayer; l++) {
    for (let h = 0; h < nHead; h++) {
      heads.push(Object.freeze([l, h]))
    }
  }
  return Object.freeze(heads)
}

export function splitTokensIntoWords (tokenizer, tokenIds, tokenProbs = null) {
  if (tokenizer === null || typeof tokenizer !== 'object' || typeof tokenizer.decode !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'splitTokensIntoWords() tokenizer must expose decode(ids)')
  }
  if (!Array.isArray(tokenIds)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'splitTokensIntoWords() tokenIds must be an Array')
  }
  if (tokenProbs !== null && (!Array.isArray(tokenProbs) || tokenProbs.length !== tokenIds.length)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'splitTokensIntoWords() tokenProbs length must match tokenIds length'
    )
  }

  const isSpecial = typeof tokenizer.isSpecialToken === 'function'
    ? id => tokenizer.isSpecialToken(id)
    : () => false

  const filteredIds = []
  const filteredOrigIdx = []
  const filteredProbs = []
  for (let i = 0; i < tokenIds.length; i++) {
    const id = tokenIds[i]
    if (!isSpecial(id)) {
      filteredIds.push(id)
      filteredOrigIdx.push(i)
      filteredProbs.push(tokenProbs !== null ? tokenProbs[i] : 1.0)
    }
  }

  if (filteredIds.length === 0) {
    return []
  }

  // Group multi-byte UTF-8 spans first so split byte-BPE tokens never emit U+FFFD
  const unicodeUnits = []
  let cursor = 0
  while (cursor < filteredIds.length) {
    let end = cursor + 1
    let piece = tokenizer.decode(filteredIds.slice(cursor, end))
    while (piece.includes('\uFFFD') && end < filteredIds.length && end - cursor < 4) {
      end++
      piece = tokenizer.decode(filteredIds.slice(cursor, end))
    }
    unicodeUnits.push({
      piece,
      ids: filteredIds.slice(cursor, end),
      indices: filteredOrigIdx.slice(cursor, end),
      probs: filteredProbs.slice(cursor, end)
    })
    cursor = end
  }

  const rawGroups = []
  for (let u = 0; u < unicodeUnits.length; u++) {
    const unit = unicodeUnits[u]
    if (unit.piece.length === 0) continue
    const startsNewWord = /^\s/.test(unit.piece)
    if (rawGroups.length === 0 || startsNewWord) {
      rawGroups.push({
        text: unit.piece,
        tokens: [...unit.ids],
        tokenIndices: [...unit.indices],
        probs: [...unit.probs]
      })
    } else {
      const prev = rawGroups[rawGroups.length - 1]
      prev.text += unit.piece
      prev.tokens.push(...unit.ids)
      prev.tokenIndices.push(...unit.indices)
      prev.probs.push(...unit.probs)
    }
  }

  const words = []
  for (let g = 0; g < rawGroups.length; g++) {
    const grp = rawGroups[g]
    const trimmed = grp.text.trim()
    if (trimmed.length === 0) continue
    let sumP = 0
    for (let k = 0; k < grp.probs.length; k++) {
      sumP += grp.probs[k]
    }
    words.push({
      word: trimmed,
      tokens: grp.tokens,
      tokenIndices: grp.tokenIndices,
      probability: round4(sumP / grp.probs.length)
    })
  }
  return words
}

function normalizeAndAverageHeads (headMatrices, numHeads, numTokens, numFrames, medfiltWidth) {
  const work = new Float64Array(numHeads * numTokens * numFrames)
  for (let i = 0; i < work.length; i++) {
    work[i] = headMatrices[i]
  }

  // 1. Z-score normalize across tokens (columns) per (head, frame) and across frames (rows) per (head, token)
  const eps = 1e-7
  for (let h = 0; h < numHeads; h++) {
    const headOff = h * numTokens * numFrames

    if (numTokens > 1) {
      for (let f = 0; f < numFrames; f++) {
        let sum = 0
        for (let t = 0; t < numTokens; t++) {
          sum += work[headOff + t * numFrames + f]
        }
        const mean = sum / numTokens
        let sq = 0
        for (let t = 0; t < numTokens; t++) {
          const d = work[headOff + t * numFrames + f] - mean
          sq += d * d
        }
        const invStd = 1 / (Math.sqrt(sq / numTokens) + eps)
        for (let t = 0; t < numTokens; t++) {
          const idx = headOff + t * numFrames + f
          work[idx] = (work[idx] - mean) * invStd
        }
      }
    }

    if (numFrames > 1) {
      for (let t = 0; t < numTokens; t++) {
        const rowOff = headOff + t * numFrames
        let sum = 0
        for (let f = 0; f < numFrames; f++) {
          sum += work[rowOff + f]
        }
        const mean = sum / numFrames
        let sq = 0
        for (let f = 0; f < numFrames; f++) {
          const d = work[rowOff + f] - mean
          sq += d * d
        }
        const invStd = 1 / (Math.sqrt(sq / numFrames) + eps)
        for (let f = 0; f < numFrames; f++) {
          work[rowOff + f] = (work[rowOff + f] - mean) * invStd
        }
      }
    }
  }

  // 2. Median filter along time frames per (head, token)
  const filtered = medianFilter(
    { data: work, rows: numHeads * numTokens, cols: numFrames },
    medfiltWidth
  ).data

  // 3. Mean across alignment heads and negate to build DTW cost matrix [numTokens, numFrames]
  const costData = new Float32Array(numTokens * numFrames)
  const invHeads = 1 / numHeads
  for (let t = 0; t < numTokens; t++) {
    const outRow = t * numFrames
    for (let f = 0; f < numFrames; f++) {
      let acc = 0
      for (let h = 0; h < numHeads; h++) {
        acc += filtered[(h * numTokens + t) * numFrames + f]
      }
      costData[outRow + f] = -(acc * invHeads)
    }
  }

  return { data: costData, rows: numTokens, cols: numFrames }
}

export function alignCrossAttentionWords (options) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'alignCrossAttentionWords() options must be a plain object')
  }
  const {
    headWeights,
    numHeads,
    numTokens,
    numFrames,
    tokenizer,
    tokenIds,
    tokenProbs = null,
    medfiltWidth = 7,
    timeOffsetSec = 0,
    frameDurationSec = SECONDS_PER_WHISPER_FRAME,
    maxDurationSec = null
  } = options

  if (
    !(headWeights instanceof Float32Array || headWeights instanceof Float64Array) ||
    !Number.isInteger(numHeads) ||
    !Number.isInteger(numTokens) ||
    !Number.isInteger(numFrames) ||
    numHeads < 1 ||
    numTokens < 1 ||
    numFrames < 1 ||
    headWeights.length !== numHeads * numTokens * numFrames
  ) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'alignCrossAttentionWords() headWeights must be a TypedArray of length numHeads * numTokens * numFrames (>= 1)'
    )
  }
  if (!Array.isArray(tokenIds) || tokenIds.length !== numTokens) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'alignCrossAttentionWords() tokenIds length must equal numTokens'
    )
  }

  const wordGroups = splitTokensIntoWords(tokenizer, tokenIds, tokenProbs)
  if (wordGroups.length === 0) {
    return []
  }

  const effectiveWidth = numFrames >= medfiltWidth
    ? medfiltWidth
    : Math.max(1, (numFrames % 2 === 1 ? numFrames : numFrames - 1))

  const costMatrix = normalizeAndAverageHeads(
    headWeights,
    numHeads,
    numTokens,
    numFrames,
    effectiveWidth
  )
  const { textIndices, timeIndices } = dtw(costMatrix)

  const tokenMinFrame = new Int32Array(numTokens).fill(numFrames - 1)
  const tokenMaxFrame = new Int32Array(numTokens).fill(0)
  for (let k = 0; k < textIndices.length; k++) {
    const ti = textIndices[k]
    const fi = timeIndices[k]
    if (fi < tokenMinFrame[ti]) tokenMinFrame[ti] = fi
    if (fi > tokenMaxFrame[ti]) tokenMaxFrame[ti] = fi
  }

  const ceilingSec = maxDurationSec !== null
    ? timeOffsetSec + maxDurationSec
    : timeOffsetSec + numFrames * frameDurationSec

  const aligned = []
  let prevEnd = timeOffsetSec
  for (let w = 0; w < wordGroups.length; w++) {
    const grp = wordGroups[w]
    const firstTok = grp.tokenIndices[0]
    const lastTok = grp.tokenIndices[grp.tokenIndices.length - 1]

    const rawStart = timeOffsetSec + tokenMinFrame[firstTok] * frameDurationSec
    const rawEnd = timeOffsetSec + (tokenMaxFrame[lastTok] + 1) * frameDurationSec

    const start = round3(Math.min(ceilingSec, Math.max(prevEnd, rawStart)))
    const end = round3(Math.min(ceilingSec, Math.max(start, rawEnd)))
    prevEnd = end

    aligned.push({
      word: grp.word,
      start,
      end,
      probability: grp.probability
    })
  }

  return aligned
}

export function extractWhisperWordTimestamps (
  model,
  xa,
  tokenizer,
  promptTokens,
  textTokens,
  tokenProbs = null,
  options = {}
) {
  if (!Array.isArray(textTokens) || textTokens.length === 0) {
    return []
  }

  const timeOffsetSec = options.timeOffsetSec ?? 0
  const startFrameOffset = options.startFrameOffset ?? 0
  const maxFrames = xa.shape[1]
  const requestedFrames = options.numFrames === undefined
    ? maxFrames - startFrameOffset
    : options.numFrames
  const numFrames = Math.max(1, Math.min(maxFrames - startFrameOffset, requestedFrames))
  const medfiltWidth = options.medfiltWidth ?? 7
  const maxDurationSec = options.maxDurationSec ?? (numFrames * SECONDS_PER_WHISPER_FRAME)

  const heads = resolveAlignmentHeads(
    model.alignmentHeads !== null
      ? { ...model.config, alignment_heads: model.alignmentHeads }
      : model.config
  )
  const numHeads = heads.length
  const numTokens = textTokens.length
  const fullSeq = [...promptTokens, ...textTokens]

  const headWeights = tidy(() => {
    const activeXa = (startFrameOffset === 0 && numFrames === maxFrames)
      ? xa
      : slice(xa, [0, startFrameOffset, 0], [1, startFrameOffset + numFrames, xa.shape[2]])
    const seqTensor = array([fullSeq], { dtype: 'int32' })
    const { crossAttentions } = model.decode(seqTensor, activeXa, {
      returnCrossAttentions: true
    })

    const flat = new Float32Array(numHeads * numTokens * numFrames)
    const tokenRowStart = promptTokens.length
    for (let h = 0; h < numHeads; h++) {
      const [layerIdx, headIdx] = heads[h]
      const layerAttn = crossAttentions[layerIdx]
      const headSlice = slice(
        layerAttn,
        [0, headIdx, tokenRowStart, 0],
        [1, headIdx + 1, tokenRowStart + numTokens, numFrames]
      )
      flat.set(headSlice.toFloat32Array(), h * numTokens * numFrames)
    }
    return flat
  })

  return alignCrossAttentionWords({
    headWeights,
    numHeads,
    numTokens,
    numFrames,
    tokenizer,
    tokenIds: textTokens,
    tokenProbs,
    medfiltWidth,
    timeOffsetSec: timeOffsetSec + startFrameOffset * SECONDS_PER_WHISPER_FRAME,
    frameDurationSec: SECONDS_PER_WHISPER_FRAME,
    maxDurationSec
  })
}
