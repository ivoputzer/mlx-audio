import assert from 'node:assert/strict'
import { describe, it, before, after } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  isfinite,
  max,
  memorySnapshot,
  min,
  sub,
  tidy,
  transpose
} from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import { quantize } from 'mlx-nn'
import * as ttsRoot from 'mlx-tts'
import {
  AdaIN1d,
  AdaINResBlock1d,
  AdaLayerNorm,
  BiLSTM,
  LSTM,
  Snake1d,
  WeightNormConv1d,
  WeightNormConvTranspose1d
} from 'mlx-tts/layers'

function maxDiff (a, b) {
  return tidy(() => Number(max(sub(a, b).abs()).item()))
}

describe('mlx-tts/layers Isolated Vocoder & Recurrent Layers (WeightNorm, AdaIN, Snake1d, BiLSTM)', () => {
  let baselineMemory = 0

  before(() => {
    randomSeed(202602)
    clearCache()
    baselineMemory = memorySnapshot().active
  })

  after(() => {
    randomSeed(202602)
    clearCache()
    const delta = memorySnapshot().active - baselineMemory
    assert.equal(delta, 0, `Expected 0 B active Unified Memory leak in tts-layers suite, got ${delta} B`)
  })

  it('re-exports all 8 vocoder and recurrent layers cleanly from mlx-tts and mlx-tts/layers', () => {
    assert.equal(ttsRoot.WeightNormConv1d, WeightNormConv1d)
    assert.equal(ttsRoot.WeightNormConvTranspose1d, WeightNormConvTranspose1d)
    assert.equal(ttsRoot.AdaIN1d, AdaIN1d)
    assert.equal(ttsRoot.AdaLayerNorm, AdaLayerNorm)
    assert.equal(ttsRoot.Snake1d, Snake1d)
    assert.equal(ttsRoot.AdaINResBlock1d, AdaINResBlock1d)
    assert.equal(ttsRoot.LSTM, LSTM)
    assert.equal(ttsRoot.BiLSTM, BiLSTM)
  })

  it('validates constructor options across all vocoder & recurrent layers', () => {
    assert.throws(() => new WeightNormConv1d(0, 4, 3), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, null), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, []), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, new Date()), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, { padding: -1 }), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, { bias: 'yes' }), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, { eps: 0 }), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, { layout: 'NHWC' }), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 4, 3, { dtype: 'int32' }), MLXError)
    assert.throws(() => new WeightNormConv1d(5, 4, 3, { groups: 2 }), MLXError)
    assert.throws(() => new WeightNormConv1d(4, 5, 3, { groups: 2 }), MLXError)

    assert.throws(() => new WeightNormConvTranspose1d(5, 4, 4, { groups: 2 }), MLXError)
    assert.throws(() => new WeightNormConvTranspose1d(4, 5, 4, { groups: 2 }), MLXError)

    assert.throws(() => new AdaINResBlock1d(4, 8, { dilations: [] }), MLXError)
    assert.throws(() => new AdaINResBlock1d(4, 8, { dilations: 'bad' }), MLXError)
    assert.throws(() => new AdaINResBlock1d(4, 8, { activation: 'gelu' }), MLXError)

    const nullProtoOpts = Object.create(null)
    nullProtoOpts.bias = false
    using convNullProto = new WeightNormConv1d(4, 4, 3, nullProtoOpts)
    assert.equal(convNullProto.bias, undefined)
    assert.ok(convNullProto.extraRepr().includes('bias=false'))
  })

  it('executes WeightNormConv1d & WeightNormConvTranspose1d across NLC/NCL, groups, float16 & foldWeightNorm()', () => {
    // 1. WeightNormConv1d (NLC + NCL + foldWeightNorm idempotence)
    {
      using conv = new WeightNormConv1d(4, 6, 3, { stride: 1, padding: 1, dilation: 1, groups: 2 })
      assert.ok(conv.extraRepr().includes('isFolded=false'))
      using xNlc = randomNormal([2, 10, 4])
      using xNcl = tidy(() => transpose(xNlc, [0, 2, 1]))

      using yUnfolded = conv(xNlc)
      using yUnfoldedNcl = conv(xNcl, { layout: 'NCL' })
      using yUnfoldedNclT = tidy(() => transpose(yUnfoldedNcl, [0, 2, 1]))
      assert.deepEqual(yUnfolded.shape, [2, 10, 6])
      assert.ok(maxDiff(yUnfolded, yUnfoldedNclT) < 1e-5)

      assert.equal(conv.foldWeightNorm(), conv)
      assert.equal(conv.foldWeightNorm(), conv)
      assert.equal(conv.isFolded, true)
      assert.equal(conv.weightG, undefined)
      assert.equal(conv.weightV, undefined)
      assert.ok(conv.extraRepr().includes('isFolded=true'))

      using yFolded = conv(xNlc)
      assert.ok(maxDiff(yUnfolded, yFolded) < 1e-6)
    }

    // 2. WeightNormConv1d in float16 & NCL default layout
    {
      using convFp16 = new WeightNormConv1d(4, 4, 3, {
        stride: 2,
        padding: 1,
        dilation: 2,
        groups: 1,
        bias: false,
        eps: 1e-12,
        layout: 'NCL',
        dtype: 'float16'
      })
      using xFp16 = tidy(() => randomNormal([1, 4, 12]).astype('float16'))
      using yFp16 = convFp16(xFp16)
      assert.equal(yFp16.dtype, 'float16')
      assert.equal(yFp16.shape[1], 4)

      // Direct pre-folded weight update transitions unfolded WeightNormConv1d cleanly
      using preFolded = randomNormal([4, 3, 4], { dtype: 'float16' })
      convFp16.update({ weight: preFolded }, { strict: true, disposeOld: true })
      assert.equal(convFp16.isFolded, true)
    }

    // 3. WeightNormConvTranspose1d (groups=1 & groups=2 + foldWeightNorm parity + float16)
    for (const groups of [1, 2]) {
      using deconv = new WeightNormConvTranspose1d(4, 6, 4, {
        stride: 2,
        padding: 1,
        dilation: 1,
        outputPadding: 0,
        groups
      })
      assert.deepEqual(deconv.weightG.shape, [4, 1, 1])
      assert.deepEqual(deconv.weightV.shape, [4, 6 / groups, 4])
      assert.ok(deconv.extraRepr().includes(`groups=${groups}`))

      using xNlc = randomNormal([2, 8, 4])
      using xNcl = tidy(() => transpose(xNlc, [0, 2, 1]))
      using yBefore = deconv(xNlc)
      using yBeforeNcl = deconv(xNcl, { layout: 'NCL' })
      using yBeforeNclT = tidy(() => transpose(yBeforeNcl, [0, 2, 1]))
      assert.deepEqual(yBefore.shape, [2, 16, 6])
      assert.ok(maxDiff(yBefore, yBeforeNclT) < 1e-5)

      assert.equal(deconv.foldWeightNorm(), deconv)
      assert.equal(deconv.foldWeightNorm(), deconv)
      assert.equal(deconv.isFolded, true)
      using yAfter = deconv(xNlc)
      assert.ok(maxDiff(yBefore, yAfter) < 1e-5)
    }

    {
      using deconvFp16 = new WeightNormConvTranspose1d(4, 4, 4, {
        stride: 2,
        padding: 1,
        outputPadding: 1,
        bias: false,
        eps: 1e-12,
        layout: 'NCL',
        dtype: 'float16'
      })
      using xFp16 = tidy(() => randomNormal([1, 4, 6]).astype('float16'))
      using yFp16 = deconvFp16(xFp16)
      assert.equal(yFp16.dtype, 'float16')
      assert.deepEqual(yFp16.shape, [1, 4, 13])

      using preFoldedT = randomNormal([4, 4, 4], { dtype: 'float16' })
      deconvFp16.update({ weight: preFoldedT }, { strict: true, disposeOld: true })
      assert.equal(deconvFp16.isFolded, true)
    }
  })

  it('executes AdaIN1d, AdaLayerNorm, Snake1d & AdaINResBlock1d across NLC/NCL, 1D/2D style & activations', () => {
    // 1. AdaIN1d (NLC vs NCL + 1D style + broadcast [1, S] style + error guards)
    {
      using adain = new AdaIN1d(8, 4)
      assert.ok(adain.extraRepr().includes('styleDim=8, numFeatures=4'))

      using xNlc = randomNormal([2, 12, 4])
      using xNcl = tidy(() => transpose(xNlc, [0, 2, 1]))
      using style2d = randomNormal([2, 8])
      using style1d = randomNormal([8])

      using outNlc = adain(xNlc, style2d)
      using outNcl = adain(xNcl, style2d, { layout: 'NCL' })
      using outNclT = tidy(() => transpose(outNcl, [0, 2, 1]))
      assert.ok(maxDiff(outNlc, outNclT) < 1e-5)

      using outBroadcast = adain(xNlc, style1d)
      assert.deepEqual(outBroadcast.shape, [2, 12, 4])

      using bad2d = randomNormal([4, 4])
      using badCh = randomNormal([2, 12, 6])
      using badStyle3d = randomNormal([2, 1, 8])
      using badStyleDim = randomNormal([2, 5])
      using badStyleBatch = randomNormal([3, 8])
      assert.throws(() => adain(bad2d, style2d), MLXError)
      assert.throws(() => adain(badCh, style2d), MLXError)
      assert.throws(() => adain(xNlc, badStyle3d), MLXError)
      assert.throws(() => adain(xNlc, badStyleDim), MLXError)
      assert.throws(() => adain(xNlc, badStyleBatch), MLXError)

      using adainFp16 = new AdaIN1d(8, 4, { eps: 1e-4, affine: true, layout: 'NCL', dtype: 'float16' })
      using xFp16 = tidy(() => xNcl.astype('float16'))
      // Pass float32 style2d into float16 & quantized AdaIN1d without promoting activations to float32
      using yFp16 = adainFp16(xFp16, style2d)
      assert.equal(yFp16.dtype, 'float16')

      using adainQ4 = new AdaIN1d(32, 4, { dtype: 'bfloat16' })
      quantize(adainQ4, { groupSize: 32, bits: 4 })
      using xBf16 = tidy(() => xNlc.astype('bfloat16'))
      using s32 = randomNormal([2, 32])
      using yQ4 = adainQ4(xBf16, s32)
      assert.equal(yQ4.dtype, 'bfloat16')
    }

    // 2. AdaLayerNorm
    {
      using adaln = new AdaLayerNorm(8, 6)
      assert.ok(adaln.extraRepr().includes('styleDim=8, dims=6'))
      using x = randomNormal([2, 9, 6])
      using s = randomNormal([2, 8])
      using y = adaln(x, s)
      assert.deepEqual(y.shape, [2, 9, 6])

      using badX = randomNormal([2, 9, 4])
      assert.throws(() => adaln(badX, s), MLXError)

      using adalnFp16 = new AdaLayerNorm(8, 6, { eps: 1e-4, dtype: 'float16' })
      using x16 = tidy(() => x.astype('float16'))
      using s16 = tidy(() => s.astype('float16'))
      using y16 = adalnFp16(x16, s16)
      assert.equal(y16.dtype, 'float16')
    }

    // 3. Snake1d (including near-zero positive & negative alpha safety)
    {
      using snake = new Snake1d(4)
      assert.ok(snake.extraRepr().includes('channels=4'))
      snake.update({
        alpha: array([[[1.5, 0.0, -1e-12, -2.0]]])
      }, { disposeOld: true })

      using xNlc = randomNormal([2, 10, 4])
      using xNcl = tidy(() => transpose(xNlc, [0, 2, 1]))
      using yNlc = snake(xNlc)
      using yNcl = snake(xNcl, { layout: 'NCL' })
      using yNclT = tidy(() => transpose(yNcl, [0, 2, 1]))
      assert.equal(tidy(() => Boolean(min(isfinite(yNlc)).item())), true)
      assert.ok(maxDiff(yNlc, yNclT) < 1e-6)

      using badCh = randomNormal([2, 10, 3])
      assert.throws(() => snake(badCh), MLXError)

      using snakeFp16 = new Snake1d(4, { alphaInit: 2.0, eps: 1e-6, layout: 'NCL', dtype: 'float16' })
      using x16 = tidy(() => xNcl.astype('float16'))
      using y16 = snakeFp16(x16)
      assert.equal(y16.dtype, 'float16')
    }

    // 4. AdaINResBlock1d (snake & leaky_relu + foldWeightNorm)
    {
      using resSnake = new AdaINResBlock1d(4, 8)
      assert.ok(resSnake.extraRepr().includes('activation=snake'))
      using x = randomNormal([2, 14, 4])
      using s = randomNormal([2, 8])
      using yBefore = resSnake(x, s)
      assert.equal(resSnake.foldWeightNorm(), resSnake)
      using yAfter = resSnake(x, s)
      assert.ok(maxDiff(yBefore, yAfter) < 1e-5)

      using resLrelu = new AdaINResBlock1d(4, 8, {
        kernelSize: 5,
        dilations: [1, 2],
        activation: 'leaky_relu',
        negativeSlope: 0.1,
        layout: 'NCL',
        dtype: 'float16'
      })
      assert.equal(resLrelu.acts1, undefined)
      using xNcl16 = tidy(() => transpose(x, [0, 2, 1]).astype('float16'))
      using s16 = tidy(() => s.astype('float16'))
      using yLrelu = resLrelu(xNcl16, s16)
      assert.equal(yLrelu.dtype, 'float16')
      assert.deepEqual(yLrelu.shape, [2, 4, 14])
      using xNlc16 = tidy(() => x.astype('float16'))
      using yLreluNlc = resLrelu(xNlc16, s16, { layout: 'NLC' })
      assert.deepEqual(yLreluNlc.shape, [2, 14, 4])
    }
  })

  it('executes LSTM & BiLSTM over 2D & 3D sequences with initial states, reverse mode, and 0 B leaks', () => {
    // 1. Unidirectional forward & reverse LSTM (2D and 3D + returnState + bias=false)
    {
      using lstm = new LSTM(5, 6)
      assert.ok(lstm.extraRepr().includes('inputSize=5, hiddenSize=6, bias=true, reverse=false'))

      using x3d = randomNormal([2, 7, 5])
      using out3d = lstm(x3d)
      assert.deepEqual(out3d.shape, [2, 7, 6])

      using h0 = randomNormal([2, 6])
      using c0 = randomNormal([2, 6])
      const state3d = lstm(x3d, { hidden: h0, cell: c0, returnState: true })
      try {
        assert.deepEqual(state3d.output.shape, [2, 7, 6])
        assert.deepEqual(state3d.hidden.shape, [2, 6])
        assert.deepEqual(state3d.cell.shape, [2, 6])
      } finally {
        state3d.output.dispose()
        state3d.hidden.dispose()
        state3d.cell.dispose()
      }

      // 2D input [seqLen, inputSize]
      using x2d = randomNormal([7, 5])
      using out2d = lstm(x2d)
      assert.deepEqual(out2d.shape, [7, 6])

      using h02d = randomNormal([6])
      using c02d = randomNormal([6])
      const state2d = lstm(x2d, { hidden: h02d, cell: c02d, returnState: true })
      try {
        assert.deepEqual(state2d.output.shape, [7, 6])
        assert.deepEqual(state2d.hidden.shape, [6])
        assert.deepEqual(state2d.cell.shape, [6])
      } finally {
        state2d.output.dispose()
        state2d.hidden.dispose()
        state2d.cell.dispose()
      }

      // Validation errors
      using badRank = randomNormal([5])
      using badFeat = randomNormal([2, 7, 4])
      using badH3d = randomNormal([3, 6])
      using badC3d = randomNormal([2, 4])
      using badH2d = randomNormal([4])
      using badC2d = randomNormal([2, 6])
      assert.throws(() => lstm(badRank), MLXError)
      assert.throws(() => lstm(badFeat), MLXError)
      assert.throws(() => lstm(x3d, { hidden: 'bad' }), MLXError)
      assert.throws(() => lstm(x3d, { hidden: badH3d }), MLXError)
      assert.throws(() => lstm(x3d, { cell: 'bad' }), MLXError)
      assert.throws(() => lstm(x3d, { cell: badC3d }), MLXError)
      assert.throws(() => lstm(x2d, { hidden: badH2d }), MLXError)
      assert.throws(() => lstm(x2d, { hidden: badC2d }), MLXError)
      assert.throws(() => lstm(x2d, { cell: badH2d }), MLXError)
      assert.throws(() => lstm(x2d, { cell: badC2d }), MLXError)

      // Reverse + bias: false + float16
      using revLstm = new LSTM(5, 6, { bias: false, reverse: true, dtype: 'float16' })
      using x16 = tidy(() => x3d.astype('float16'))
      using revOut = revLstm(x16)
      assert.equal(revOut.dtype, 'float16')
      assert.deepEqual(revOut.shape, [2, 7, 6])
    }

    // 2. BiLSTM (default & returnState + bias=false)
    {
      using bilstm = new BiLSTM(5, 6)
      assert.ok(bilstm.extraRepr().includes('outDims=12, bias=true'))

      using x = randomNormal([2, 8, 5])
      using y = bilstm(x)
      assert.deepEqual(y.shape, [2, 8, 12])

      const st = bilstm(x, { returnState: true })
      try {
        assert.deepEqual(st.output.shape, [2, 8, 12])
        assert.deepEqual(st.forwardHidden.shape, [2, 6])
        assert.deepEqual(st.forwardCell.shape, [2, 6])
        assert.deepEqual(st.backwardHidden.shape, [2, 6])
        assert.deepEqual(st.backwardCell.shape, [2, 6])
        assert.ok(maxDiff(y, st.output) < 1e-6)
      } finally {
        st.output.dispose()
        st.forwardHidden.dispose()
        st.forwardCell.dispose()
        st.backwardHidden.dispose()
        st.backwardCell.dispose()
      }

      using bilstmNoBias = new BiLSTM(5, 4, { bias: false, dtype: 'float16' })
      using x16 = tidy(() => x.astype('float16'))
      using y16 = bilstmNoBias(x16)
      assert.equal(y16.dtype, 'float16')
      assert.deepEqual(y16.shape, [2, 8, 8])
    }
  })
})
