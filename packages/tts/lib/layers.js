import {
  ERR_CODES,
  MLXError,
  abs,
  add,
  concat,
  contiguous,
  div,
  expandDims,
  full,
  greaterEqual,
  isMLXArray,
  matmul,
  maximum,
  mul,
  norm,
  reshape,
  sin,
  slice,
  split,
  square,
  squeeze,
  stack,
  tidy,
  transpose,
  where,
  zeros
} from 'mlx-core'
import { conv1d, convTranspose1d } from 'mlx-core/conv'
import { sigmoid, tanh } from 'mlx-core/fast'
import { randomUniform } from 'mlx-core/random'
import { InstanceNorm, LayerNorm, Linear, Module, ModuleList, leakyRelu } from 'mlx-nn'

const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])
const LAYOUTS_1D = new Set(['NLC', 'NCL'])
const RESBLOCK_ACTIVATIONS = new Set(['snake', 'leaky_relu'])

function isPlainObject (value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function ensurePlainOptions (options, fnName) {
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  return options
}

function assertPositiveInt (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a positive integer, received ${String(value)}`
    )
  }
  return value
}

function assertNonNegativeInt (value, fnName, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-negative integer, received ${String(value)}`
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

function assertBoolean (value, fnName, label) {
  if (typeof value !== 'boolean') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a boolean, received ${typeof value}`
    )
  }
  return value
}

function assertFloatDType (value, fnName) {
  if (!FLOAT_DTYPES.has(value)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() dtype must be one of [float16, bfloat16, float32], received "${String(value)}"`
    )
  }
  return value
}

function assertLayout1d (value, fnName) {
  if (!LAYOUTS_1D.has(value)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() layout must be "NLC" or "NCL", received "${String(value)}"`
    )
  }
  return value
}

function assertLive3dTensor (x, fnName, label) {
  if (!isMLXArray(x) || !x.available || x.ndim !== 3) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() ${label} must be a live 3D MLXArray`
    )
  }
}

function normalizeStyle2d (style, batch, styleDim, fnName) {
  if (!isMLXArray(style) || !style.available || (style.ndim !== 1 && style.ndim !== 2)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() style must be a live 1D [styleDim] or 2D [batch, styleDim] MLXArray`
    )
  }
  const s2d = style.ndim === 1 ? expandDims(style, 0) : style
  if (s2d.shape[1] !== styleDim || (s2d.shape[0] !== batch && s2d.shape[0] !== 1)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() expected style shape [${batch}, ${styleDim}], got [${style.shape.join(', ')}]`
    )
  }
  return s2d
}

function defineMetaProps (target, props) {
  const descriptors = {}
  const keys = Object.keys(props)
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]
    descriptors[k] = {
      value: props[k],
      writable: true,
      enumerable: false,
      configurable: true
    }
  }
  Object.defineProperties(target, descriptors)
}

function matchDtype (tensor, targetDtype) {
  return tensor.dtype === targetDtype ? tensor : tensor.astype(targetDtype)
}

function linearComputeDtype (linearMod) {
  return linearMod.scales ? linearMod.scales.dtype : linearMod.weight.dtype
}

export class WeightNormConv1d extends Module {
  constructor (inChannels, outChannels, kernelSize, options = {}) {
    super()
    assertPositiveInt(inChannels, 'WeightNormConv1d', 'inChannels')
    assertPositiveInt(outChannels, 'WeightNormConv1d', 'outChannels')
    assertPositiveInt(kernelSize, 'WeightNormConv1d', 'kernelSize')
    const opts = ensurePlainOptions(options, 'WeightNormConv1d')
    const stride = opts.stride === undefined ? 1 : assertPositiveInt(opts.stride, 'WeightNormConv1d', 'stride')
    const padding = opts.padding === undefined ? 0 : assertNonNegativeInt(opts.padding, 'WeightNormConv1d', 'padding')
    const dilation = opts.dilation === undefined ? 1 : assertPositiveInt(opts.dilation, 'WeightNormConv1d', 'dilation')
    const groups = opts.groups === undefined ? 1 : assertPositiveInt(opts.groups, 'WeightNormConv1d', 'groups')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'WeightNormConv1d', 'bias')
    const eps = opts.eps === undefined ? 1e-7 : assertPositiveFinite(opts.eps, 'WeightNormConv1d', 'eps')
    const layout = opts.layout === undefined ? 'NLC' : assertLayout1d(opts.layout, 'WeightNormConv1d')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'WeightNormConv1d')

    if (inChannels % groups !== 0 || outChannels % groups !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `WeightNormConv1d() inChannels (${inChannels}) and outChannels (${outChannels}) must be divisible by groups (${groups})`
      )
    }

    const inPerGroup = inChannels / groups
    const scale = Math.sqrt(1 / (inPerGroup * kernelSize))
    this.weightV = randomUniform([outChannels, kernelSize, inPerGroup], { low: -scale, high: scale, dtype })
    this.weightG = tidy(() => matchDtype(norm(this.weightV, { axis: [1, 2], keepDims: true }), dtype))
    if (hasBias) {
      this.bias = zeros([outChannels], { dtype })
    }

    defineMetaProps(this, {
      inChannels,
      outChannels,
      kernelSize,
      stride,
      padding,
      dilation,
      groups,
      eps,
      layout,
      isFolded: false
    })
  }

  extraRepr () {
    return `inChannels=${this.inChannels}, outChannels=${this.outChannels}, kernelSize=${this.kernelSize}, stride=${this.stride}, padding=${this.padding}, dilation=${this.dilation}, groups=${this.groups}, bias=${this.bias !== undefined}, isFolded=${this.isFolded}`
  }

  computeWeight () {
    if (this.isFolded) {
      return this.weight
    }
    return tidy(() => {
      const safeEps = this.weightV.dtype === 'float16' ? Math.max(this.eps, 1e-6) : this.eps
      const vNorm = maximum(norm(this.weightV, { axis: [1, 2], keepDims: true }), safeEps)
      const normalized = mul(this.weightG, div(this.weightV, vNorm))
      return matchDtype(normalized, this.weightV.dtype)
    })
  }

  update (parameters, options) {
    if (
      !this.isFolded &&
      isPlainObject(parameters) &&
      Object.hasOwn(parameters, 'weight') &&
      !Object.hasOwn(parameters, 'weightV')
    ) {
      this.foldWeightNorm()
    }
    return super.update(parameters, options)
  }

  foldWeightNorm () {
    if (this.isFolded) {
      return this
    }
    const folded = tidy(() => contiguous(this.computeWeight()))
    const oldG = this.weightG
    const oldV = this.weightV
    delete this.weightG
    delete this.weightV
    this.weight = folded
    this.isFolded = true
    oldG.dispose()
    oldV.dispose()
    return this
  }

  forward (x, options = {}) {
    const opts = ensurePlainOptions(options, 'WeightNormConv1d.forward')
    const layout = opts.layout === undefined ? this.layout : assertLayout1d(opts.layout, 'WeightNormConv1d.forward')
    return tidy(() => {
      const w = this.computeWeight()
      return conv1d(x, w, {
        stride: this.stride,
        padding: this.padding,
        dilation: this.dilation,
        groups: this.groups,
        bias: this.bias ?? null,
        layout
      })
    })
  }
}

export class WeightNormConvTranspose1d extends Module {
  constructor (inChannels, outChannels, kernelSize, options = {}) {
    super()
    assertPositiveInt(inChannels, 'WeightNormConvTranspose1d', 'inChannels')
    assertPositiveInt(outChannels, 'WeightNormConvTranspose1d', 'outChannels')
    assertPositiveInt(kernelSize, 'WeightNormConvTranspose1d', 'kernelSize')
    const opts = ensurePlainOptions(options, 'WeightNormConvTranspose1d')
    const stride = opts.stride === undefined ? 1 : assertPositiveInt(opts.stride, 'WeightNormConvTranspose1d', 'stride')
    const padding = opts.padding === undefined ? 0 : assertNonNegativeInt(opts.padding, 'WeightNormConvTranspose1d', 'padding')
    const dilation = opts.dilation === undefined ? 1 : assertPositiveInt(opts.dilation, 'WeightNormConvTranspose1d', 'dilation')
    const outputPadding = opts.outputPadding === undefined
      ? 0
      : assertNonNegativeInt(opts.outputPadding, 'WeightNormConvTranspose1d', 'outputPadding')
    const groups = opts.groups === undefined ? 1 : assertPositiveInt(opts.groups, 'WeightNormConvTranspose1d', 'groups')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'WeightNormConvTranspose1d', 'bias')
    const eps = opts.eps === undefined ? 1e-7 : assertPositiveFinite(opts.eps, 'WeightNormConvTranspose1d', 'eps')
    const layout = opts.layout === undefined ? 'NLC' : assertLayout1d(opts.layout, 'WeightNormConvTranspose1d')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'WeightNormConvTranspose1d')

    if (inChannels % groups !== 0 || outChannels % groups !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `WeightNormConvTranspose1d() inChannels (${inChannels}) and outChannels (${outChannels}) must be divisible by groups (${groups})`
      )
    }

    const outPerGroup = outChannels / groups
    const scale = Math.sqrt(1 / (outPerGroup * kernelSize))
    // Stored in PyTorch/Kokoro IOK layout [inChannels, outChannels / groups, kernelSize] so dim=0 norm matches weight_g [inChannels, 1, 1]
    this.weightV = randomUniform([inChannels, outPerGroup, kernelSize], { low: -scale, high: scale, dtype })
    this.weightG = tidy(() => matchDtype(norm(this.weightV, { axis: [1, 2], keepDims: true }), dtype))
    if (hasBias) {
      this.bias = zeros([outChannels], { dtype })
    }

    defineMetaProps(this, {
      inChannels,
      outChannels,
      kernelSize,
      stride,
      padding,
      dilation,
      outputPadding,
      groups,
      eps,
      layout,
      isFolded: false
    })
  }

  extraRepr () {
    return `inChannels=${this.inChannels}, outChannels=${this.outChannels}, kernelSize=${this.kernelSize}, stride=${this.stride}, padding=${this.padding}, outputPadding=${this.outputPadding}, groups=${this.groups}, bias=${this.bias !== undefined}, isFolded=${this.isFolded}`
  }

  computeWeight () {
    if (this.isFolded) {
      return this.weight
    }
    return tidy(() => {
      const safeEps = this.weightV.dtype === 'float16' ? Math.max(this.eps, 1e-6) : this.eps
      const vNorm = maximum(norm(this.weightV, { axis: [1, 2], keepDims: true }), safeEps)
      const normalized = mul(this.weightG, div(this.weightV, vNorm))
      return matchDtype(normalized, this.weightV.dtype)
    })
  }

  update (parameters, options) {
    if (
      !this.isFolded &&
      isPlainObject(parameters) &&
      Object.hasOwn(parameters, 'weight') &&
      !Object.hasOwn(parameters, 'weightV')
    ) {
      this.foldWeightNorm()
    }
    return super.update(parameters, options)
  }

  foldWeightNorm () {
    if (this.isFolded) {
      return this
    }
    const inPerGroup = this.inChannels / this.groups
    const outPerGroup = this.outChannels / this.groups
    const foldedOki = tidy(() => {
      const wIok = this.computeWeight()
      if (this.groups === 1) {
        return contiguous(transpose(wIok, [1, 2, 0]))
      }
      const grouped = reshape(wIok, [this.groups, inPerGroup, outPerGroup, this.kernelSize])
      return reshape(contiguous(transpose(grouped, [0, 2, 3, 1])), [this.outChannels, this.kernelSize, inPerGroup])
    })
    const oldG = this.weightG
    const oldV = this.weightV
    delete this.weightG
    delete this.weightV
    this.weight = foldedOki
    this.isFolded = true
    oldG.dispose()
    oldV.dispose()
    return this
  }

  forward (x, options = {}) {
    const opts = ensurePlainOptions(options, 'WeightNormConvTranspose1d.forward')
    const layout = opts.layout === undefined
      ? this.layout
      : assertLayout1d(opts.layout, 'WeightNormConvTranspose1d.forward')
    return tidy(() => {
      const w = this.computeWeight()
      return convTranspose1d(x, w, {
        stride: this.stride,
        padding: this.padding,
        dilation: this.dilation,
        outputPadding: this.outputPadding,
        groups: this.groups,
        bias: this.bias ?? null,
        layout,
        weightLayout: this.isFolded ? 'OKI' : 'IOK'
      })
    })
  }
}

export class AdaIN1d extends Module {
  constructor (styleDim, numFeatures, options = {}) {
    super()
    assertPositiveInt(styleDim, 'AdaIN1d', 'styleDim')
    assertPositiveInt(numFeatures, 'AdaIN1d', 'numFeatures')
    const opts = ensurePlainOptions(options, 'AdaIN1d')
    const eps = opts.eps === undefined ? 1e-5 : assertPositiveFinite(opts.eps, 'AdaIN1d', 'eps')
    const affine = opts.affine === undefined ? false : assertBoolean(opts.affine, 'AdaIN1d', 'affine')
    const layout = opts.layout === undefined ? 'NLC' : assertLayout1d(opts.layout, 'AdaIN1d')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'AdaIN1d')

    this.norm = new InstanceNorm(numFeatures, { eps, affine, dtype })
    this.fc = new Linear(styleDim, numFeatures * 2, { bias: true, dtype })

    defineMetaProps(this, { styleDim, numFeatures, eps, affine, layout })
  }

  extraRepr () {
    return `styleDim=${this.styleDim}, numFeatures=${this.numFeatures}, eps=${this.eps}, affine=${this.affine}, layout=${this.layout}`
  }

  forward (x, style, options = {}) {
    assertLive3dTensor(x, 'AdaIN1d.forward', 'input')
    const opts = ensurePlainOptions(options, 'AdaIN1d.forward')
    const layout = opts.layout === undefined ? this.layout : assertLayout1d(opts.layout, 'AdaIN1d.forward')
    const isNcl = layout === 'NCL'
    const batch = x.shape[0]
    const channels = isNcl ? x.shape[1] : x.shape[2]

    if (channels !== this.numFeatures) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `AdaIN1d.forward() expected ${this.numFeatures} channels (${layout}), got ${channels}`
      )
    }

    return tidy(() => {
      const s2d = matchDtype(
        normalizeStyle2d(style, batch, this.styleDim, 'AdaIN1d.forward'),
        linearComputeDtype(this.fc)
      )
      const xNlc = isNcl ? transpose(x, [0, 2, 1]) : x
      const normed = this.norm(xNlc)
      const [gamma, beta] = split(expandDims(this.fc(s2d), 1), 2, { axis: -1 })
      const modulated = matchDtype(add(mul(add(gamma, 1), normed), beta), x.dtype)
      return isNcl ? transpose(modulated, [0, 2, 1]) : modulated
    })
  }
}

export class AdaLayerNorm extends Module {
  constructor (styleDim, dims, options = {}) {
    super()
    assertPositiveInt(styleDim, 'AdaLayerNorm', 'styleDim')
    assertPositiveInt(dims, 'AdaLayerNorm', 'dims')
    const opts = ensurePlainOptions(options, 'AdaLayerNorm')
    const eps = opts.eps === undefined ? 1e-5 : assertPositiveFinite(opts.eps, 'AdaLayerNorm', 'eps')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'AdaLayerNorm')

    this.norm = new LayerNorm(dims, { eps, affine: false, dtype })
    this.fc = new Linear(styleDim, dims * 2, { bias: true, dtype })

    defineMetaProps(this, { styleDim, dims, eps })
  }

  extraRepr () {
    return `styleDim=${this.styleDim}, dims=${this.dims}, eps=${this.eps}`
  }

  forward (x, style) {
    assertLive3dTensor(x, 'AdaLayerNorm.forward', 'input')
    const [batch, , channels] = x.shape
    if (channels !== this.dims) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `AdaLayerNorm.forward() expected last dim ${this.dims}, got ${channels}`
      )
    }

    return tidy(() => {
      const s2d = matchDtype(
        normalizeStyle2d(style, batch, this.styleDim, 'AdaLayerNorm.forward'),
        linearComputeDtype(this.fc)
      )
      const normed = this.norm(x)
      const [gamma, beta] = split(expandDims(this.fc(s2d), 1), 2, { axis: -1 })
      return matchDtype(add(mul(add(gamma, 1), normed), beta), x.dtype)
    })
  }
}

export class Snake1d extends Module {
  constructor (channels, options = {}) {
    super()
    assertPositiveInt(channels, 'Snake1d', 'channels')
    const opts = ensurePlainOptions(options, 'Snake1d')
    const alphaInit = opts.alphaInit === undefined
      ? 1.0
      : assertPositiveFinite(opts.alphaInit, 'Snake1d', 'alphaInit')
    const eps = opts.eps === undefined ? 1e-9 : assertPositiveFinite(opts.eps, 'Snake1d', 'eps')
    const layout = opts.layout === undefined ? 'NLC' : assertLayout1d(opts.layout, 'Snake1d')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'Snake1d')

    this.alpha = full([1, 1, channels], alphaInit, { dtype })
    defineMetaProps(this, { channels, eps, layout })
  }

  extraRepr () {
    return `channels=${this.channels}, eps=${this.eps}, layout=${this.layout}`
  }

  forward (x, options = {}) {
    assertLive3dTensor(x, 'Snake1d.forward', 'input')
    const opts = ensurePlainOptions(options, 'Snake1d.forward')
    const layout = opts.layout === undefined ? this.layout : assertLayout1d(opts.layout, 'Snake1d.forward')
    const isNcl = layout === 'NCL'
    const ch = isNcl ? x.shape[1] : x.shape[2]
    if (ch !== this.channels) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `Snake1d.forward() expected ${this.channels} channels (${layout}), got ${ch}`
      )
    }

    return tidy(() => {
      const a = isNcl
        ? reshape(this.alpha, [1, this.channels, 1])
        : reshape(this.alpha, [1, 1, this.channels])
      const signedEps = where(greaterEqual(a, 0), this.eps, -this.eps)
      const safeAlpha = where(greaterEqual(abs(a), this.eps), a, signedEps)
      const periodic = div(square(sin(mul(a, x))), safeAlpha)
      return matchDtype(add(x, periodic), x.dtype)
    })
  }
}

export class AdaINResBlock1d extends Module {
  constructor (channels, styleDim, options = {}) {
    super()
    assertPositiveInt(channels, 'AdaINResBlock1d', 'channels')
    assertPositiveInt(styleDim, 'AdaINResBlock1d', 'styleDim')
    const opts = ensurePlainOptions(options, 'AdaINResBlock1d')
    const kernelSize = opts.kernelSize === undefined
      ? 3
      : assertPositiveInt(opts.kernelSize, 'AdaINResBlock1d', 'kernelSize')
    const rawDilations = opts.dilations === undefined ? [1, 3, 5] : opts.dilations
    if (!Array.isArray(rawDilations) || rawDilations.length === 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'AdaINResBlock1d() dilations must be a non-empty integer array')
    }
    const dilations = rawDilations.map((d, i) =>
      assertPositiveInt(d, 'AdaINResBlock1d', `dilations[${i}]`)
    )
    const activation = opts.activation === undefined ? 'snake' : opts.activation
    if (!RESBLOCK_ACTIVATIONS.has(activation)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `AdaINResBlock1d() activation must be "snake" or "leaky_relu", received "${String(activation)}"`
      )
    }
    const negativeSlope = opts.negativeSlope === undefined
      ? 0.2
      : assertPositiveFinite(opts.negativeSlope, 'AdaINResBlock1d', 'negativeSlope')
    const layout = opts.layout === undefined ? 'NLC' : assertLayout1d(opts.layout, 'AdaINResBlock1d')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'AdaINResBlock1d')

    const convs1 = []
    const convs2 = []
    const adain1 = []
    const adain2 = []
    const acts1 = []
    const acts2 = []

    const padBase = Math.floor((kernelSize - 1) / 2)
    for (let i = 0; i < dilations.length; i++) {
      const d = dilations[i]
      const padDilated = Math.floor((kernelSize * d - d) / 2)
      adain1.push(new AdaIN1d(styleDim, channels, { layout, dtype }))
      convs1.push(new WeightNormConv1d(channels, channels, kernelSize, {
        dilation: d,
        padding: padDilated,
        layout,
        dtype
      }))
      adain2.push(new AdaIN1d(styleDim, channels, { layout, dtype }))
      convs2.push(new WeightNormConv1d(channels, channels, kernelSize, {
        dilation: 1,
        padding: padBase,
        layout,
        dtype
      }))
      if (activation === 'snake') {
        acts1.push(new Snake1d(channels, { layout, dtype }))
        acts2.push(new Snake1d(channels, { layout, dtype }))
      }
    }

    this.convs1 = new ModuleList(convs1)
    this.convs2 = new ModuleList(convs2)
    this.adain1 = new ModuleList(adain1)
    this.adain2 = new ModuleList(adain2)
    if (activation === 'snake') {
      this.acts1 = new ModuleList(acts1)
      this.acts2 = new ModuleList(acts2)
    }

    defineMetaProps(this, {
      channels,
      styleDim,
      kernelSize,
      dilations: Object.freeze(dilations),
      activation,
      negativeSlope,
      layout
    })
  }

  extraRepr () {
    return `channels=${this.channels}, styleDim=${this.styleDim}, kernelSize=${this.kernelSize}, dilations=[${this.dilations.join(', ')}], activation=${this.activation}`
  }

  foldWeightNorm () {
    for (let i = 0; i < this.convs1.length; i++) {
      this.convs1[i].foldWeightNorm()
      this.convs2[i].foldWeightNorm()
    }
    return this
  }

  forward (x, style, options = {}) {
    const opts = ensurePlainOptions(options, 'AdaINResBlock1d.forward')
    const layout = opts.layout === undefined ? this.layout : assertLayout1d(opts.layout, 'AdaINResBlock1d.forward')

    return tidy(() => {
      let cur = x
      const useSnake = this.activation === 'snake'
      for (let i = 0; i < this.convs1.length; i++) {
        let xt = this.adain1[i](cur, style, { layout })
        xt = useSnake ? this.acts1[i](xt, { layout }) : leakyRelu(xt, this.negativeSlope)
        xt = this.convs1[i](xt, { layout })
        xt = this.adain2[i](xt, style, { layout })
        xt = useSnake ? this.acts2[i](xt, { layout }) : leakyRelu(xt, this.negativeSlope)
        xt = this.convs2[i](xt, { layout })
        cur = add(xt, cur)
      }
      return cur
    })
  }
}

export class LSTM extends Module {
  constructor (inputSize, hiddenSize, options = {}) {
    super()
    assertPositiveInt(inputSize, 'LSTM', 'inputSize')
    assertPositiveInt(hiddenSize, 'LSTM', 'hiddenSize')
    const opts = ensurePlainOptions(options, 'LSTM')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'LSTM', 'bias')
    const reverse = opts.reverse === undefined ? false : assertBoolean(opts.reverse, 'LSTM', 'reverse')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'LSTM')

    const scale = 1 / Math.sqrt(hiddenSize)
    const gateDims = 4 * hiddenSize
    this.Wx = randomUniform([gateDims, inputSize], { low: -scale, high: scale, dtype })
    this.Wh = randomUniform([gateDims, hiddenSize], { low: -scale, high: scale, dtype })
    if (hasBias) {
      this.bias = randomUniform([gateDims], { low: -scale, high: scale, dtype })
    }

    defineMetaProps(this, { inputSize, hiddenSize, hasBias, reverse })
  }

  extraRepr () {
    return `inputSize=${this.inputSize}, hiddenSize=${this.hiddenSize}, bias=${this.bias !== undefined}, reverse=${this.reverse}`
  }

  forward (x, options = {}) {
    if (!isMLXArray(x) || !x.available || (x.ndim !== 2 && x.ndim !== 3)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'LSTM.forward() input must be a live 2D [seqLen, inputSize] or 3D [batch, seqLen, inputSize] MLXArray'
      )
    }
    const featDim = x.shape[x.ndim - 1]
    if (featDim !== this.inputSize) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `LSTM.forward() expected inputSize=${this.inputSize}, got ${featDim}`
      )
    }

    const opts = ensurePlainOptions(options, 'LSTM.forward')
    const returnState = opts.returnState === undefined
      ? false
      : assertBoolean(opts.returnState, 'LSTM.forward', 'returnState')
    const initHidden = opts.hidden ?? null
    const initCell = opts.cell ?? null

    const was2d = x.ndim === 2
    const seqLen = was2d ? x.shape[0] : x.shape[1]
    const batch = was2d ? 1 : x.shape[0]
    const gateDims = 4 * this.hiddenSize

    if (initHidden !== null) {
      if (
        !isMLXArray(initHidden) ||
        !initHidden.available ||
        (was2d ? (initHidden.ndim !== 1 || initHidden.shape[0] !== this.hiddenSize) : (initHidden.ndim !== 2 || initHidden.shape[0] !== batch || initHidden.shape[1] !== this.hiddenSize))
      ) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `LSTM.forward() invalid initial hidden state shape [${initHidden?.shape?.join(', ') ?? 'null'}]`
        )
      }
    }
    if (initCell !== null) {
      if (
        !isMLXArray(initCell) ||
        !initCell.available ||
        (was2d ? (initCell.ndim !== 1 || initCell.shape[0] !== this.hiddenSize) : (initCell.ndim !== 2 || initCell.shape[0] !== batch || initCell.shape[1] !== this.hiddenSize))
      ) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `LSTM.forward() invalid initial cell state shape [${initCell?.shape?.join(', ') ?? 'null'}]`
        )
      }
    }

    return tidy(() => {
      const x3d = was2d ? expandDims(x, 0) : x
      let xProj = matmul(x3d, this.Wx.T)
      if (this.bias !== undefined) {
        xProj = add(xProj, this.bias)
      }

      const whT = this.Wh.T
      let h = initHidden !== null ? (was2d ? expandDims(initHidden, 0) : initHidden) : null
      let c = initCell !== null ? (was2d ? expandDims(initCell, 0) : initCell) : null

      const allHidden = new Array(seqLen)
      for (let step = 0; step < seqLen; step++) {
        const t = this.reverse ? (seqLen - 1 - step) : step
        const [nextH, nextC] = tidy(() => {
          let gates = squeeze(slice(xProj, [0, t, 0], [batch, t + 1, gateDims]), 1)
          if (h !== null) {
            gates = add(gates, matmul(h, whT))
          }
          const [iGate, fGate, gGate, oGate] = split(gates, 4, { axis: -1 })
          const iAct = sigmoid(iGate)
          const gAct = tanh(gGate)
          const oAct = sigmoid(oGate)

          const cNext = c !== null
            ? add(mul(sigmoid(fGate), c), mul(iAct, gAct))
            : mul(iAct, gAct)
          const hNext = mul(oAct, tanh(cNext))
          return [hNext, cNext]
        })

        if (c !== null && step > 0) {
          c.dispose()
        }
        allHidden[t] = nextH
        h = nextH
        c = nextC
      }

      const stacked = stack(allHidden, { axis: 1 })
      const output = was2d ? squeeze(stacked, 0) : stacked
      if (!returnState) {
        return output
      }

      const finalH = was2d ? squeeze(h, 0) : h
      const finalC = was2d ? squeeze(c, 0) : c
      return { output, hidden: finalH, cell: finalC }
    })
  }
}

export class BiLSTM extends Module {
  constructor (inputSize, hiddenSize, options = {}) {
    super()
    assertPositiveInt(inputSize, 'BiLSTM', 'inputSize')
    assertPositiveInt(hiddenSize, 'BiLSTM', 'hiddenSize')
    const opts = ensurePlainOptions(options, 'BiLSTM')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'BiLSTM', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'BiLSTM')

    this.forwardLstm = new LSTM(inputSize, hiddenSize, { bias: hasBias, reverse: false, dtype })
    this.backwardLstm = new LSTM(inputSize, hiddenSize, { bias: hasBias, reverse: true, dtype })

    defineMetaProps(this, {
      inputSize,
      hiddenSize,
      outDims: hiddenSize * 2,
      hasBias
    })
  }

  extraRepr () {
    return `inputSize=${this.inputSize}, hiddenSize=${this.hiddenSize}, outDims=${this.outDims}, bias=${this.hasBias}`
  }

  forward (x, options = {}) {
    const opts = ensurePlainOptions(options, 'BiLSTM.forward')
    const returnState = opts.returnState === undefined
      ? false
      : assertBoolean(opts.returnState, 'BiLSTM.forward', 'returnState')

    return tidy(() => {
      if (!returnState) {
        const fwd = this.forwardLstm(x)
        const bwd = this.backwardLstm(x)
        return concat([fwd, bwd], { axis: -1 })
      }

      const fwdRes = this.forwardLstm(x, {
        hidden: opts.forwardHidden ?? null,
        cell: opts.forwardCell ?? null,
        returnState: true
      })
      const bwdRes = this.backwardLstm(x, {
        hidden: opts.backwardHidden ?? null,
        cell: opts.backwardCell ?? null,
        returnState: true
      })
      return {
        output: concat([fwdRes.output, bwdRes.output], { axis: -1 }),
        forwardHidden: fwdRes.hidden,
        forwardCell: fwdRes.cell,
        backwardHidden: bwdRes.hidden,
        backwardCell: bwdRes.cell
      }
    })
  }
}
