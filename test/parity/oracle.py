import json
import math
import sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from misaki import en as misaki_en


def slaney_mel_filters(sample_rate=16000, n_fft=400, n_mels=80, f_min=0.0, f_max=None):
    if f_max is None:
        f_max = sample_rate * 0.5
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz):
        if hz < min_log_hz:
            return hz / f_sp
        return min_log_mel + math.log(hz / min_log_hz) / logstep

    def mel_to_hz(mel):
        if mel < min_log_mel:
            return f_sp * mel
        return min_log_hz * math.exp(logstep * (mel - min_log_mel))

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate * 0.5, n_freqs, dtype=np.float64)
    min_mel = hz_to_mel(f_min)
    max_mel = hz_to_mel(f_max)
    mels = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    mel_hz = np.array([mel_to_hz(m) for m in mels], dtype=np.float64)
    fdiff = np.diff(mel_hz)

    weights = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        lower = (fft_freqs - mel_hz[m]) / fdiff[m]
        upper = (mel_hz[m + 2] - fft_freqs) / fdiff[m + 1]
        enorm = 2.0 / (mel_hz[m + 2] - mel_hz[m])
        weights[:, m] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return mx.array(weights)


def whisper_log_mel_spectrogram(audio_np, filters_mx, n_fft=400, hop_length=160):
    pad_width = n_fft // 2
    padded = np.pad(audio_np, pad_width, mode="reflect")
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    num_frames = (len(padded) - n_fft) // hop_length + 1
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(num_frames, n_fft),
        strides=(padded.strides[0] * hop_length, padded.strides[0]),
    )
    spectrum = mx.fft.rfft(mx.array(np.ascontiguousarray(frames)) * mx.array(window), n=n_fft, axis=-1)
    power = mx.abs(spectrum[:-1]) ** 2
    mel_spec = power @ filters_mx
    log_spec = mx.maximum(mel_spec, 1e-10).log10()
    log_spec = mx.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


def sinusoids(length, channels, max_timescale=10000):
    half = channels // 2
    log_inc = math.log(max_timescale) / (half - 1)
    inv_timescales = mx.exp(-log_inc * mx.arange(half, dtype=mx.float32))
    scaled = mx.arange(length, dtype=mx.float32)[:, None] * inv_timescales[None, :]
    return mx.concatenate([mx.sin(scaled), mx.cos(scaled)], axis=1)


class RefMultiHeadAttention(nn.Module):
    def __init__(self, n_state, n_head):
        super().__init__()
        self.n_head = n_head
        self.query = nn.Linear(n_state, n_state, bias=True)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state, bias=True)
        self.out = nn.Linear(n_state, n_state, bias=True)

    def __call__(self, x, xa=None, mask=None, kv_cache=None):
        q = self.query(x)
        if xa is None:
            k = self.key(x)
            v = self.value(x)
            if kv_cache is not None:
                k = mx.concatenate([kv_cache[0], k], axis=1)
                v = mx.concatenate([kv_cache[1], v], axis=1)
            next_cache = (k, v)
        else:
            if kv_cache is not None:
                k, v = kv_cache
            else:
                k = self.key(xa)
                v = self.value(xa)
            next_cache = (k, v)

        B, Lq, D = q.shape
        Lk = k.shape[1]
        hd = D // self.n_head
        scale = hd ** -0.5

        qh = q.reshape(B, Lq, self.n_head, hd).transpose(0, 2, 1, 3)
        kh = k.reshape(B, Lk, self.n_head, hd).transpose(0, 2, 1, 3)
        vh = v.reshape(B, Lk, self.n_head, hd).transpose(0, 2, 1, 3)

        attn = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=scale, mask=mask)
        out = attn.transpose(0, 2, 1, 3).reshape(B, Lq, D)
        return self.out(out), next_cache


class RefResidualAttentionBlock(nn.Module):
    def __init__(self, n_state, n_head, cross_attention=False):
        super().__init__()
        self.attn = RefMultiHeadAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)
        self.cross_attn = RefMultiHeadAttention(n_state, n_head) if cross_attention else None
        self.cross_attn_ln = nn.LayerNorm(n_state) if cross_attention else None
        n_mlp = n_state * 4
        self.mlp1 = nn.Linear(n_state, n_mlp, bias=True)
        self.mlp2 = nn.Linear(n_mlp, n_state, bias=True)
        self.mlp_ln = nn.LayerNorm(n_state)

    def __call__(self, x, xa=None, mask=None, self_kv=None, cross_kv=None):
        a_out, next_self = self.attn(self.attn_ln(x), mask=mask, kv_cache=self_kv)
        x = x + a_out
        next_cross = cross_kv
        if self.cross_attn is not None:
            c_out, next_cross = self.cross_attn(self.cross_attn_ln(x), xa=xa, kv_cache=cross_kv)
            x = x + c_out
        x = x + self.mlp2(nn.gelu(self.mlp1(self.mlp_ln(x))))
        return x, next_self, next_cross


class RefAudioEncoder(nn.Module):
    def __init__(self, n_mels, n_ctx, n_state, n_head, n_layer):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.positional_embedding = sinusoids(n_ctx, n_state)
        self.blocks = [RefResidualAttentionBlock(n_state, n_head, False) for _ in range(n_layer)]
        self.ln_post = nn.LayerNorm(n_state)

    def __call__(self, x):
        x = nn.gelu(self.conv1(x))
        x = nn.gelu(self.conv2(x))
        x = x + self.positional_embedding[: x.shape[1]]
        for block in self.blocks:
            x, _, _ = block(x)
        return self.ln_post(x)


class RefTextDecoder(nn.Module):
    def __init__(self, n_vocab, n_ctx, n_state, n_head, n_layer):
        super().__init__()
        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = mx.random.normal((n_ctx, n_state)) * 0.02
        self.blocks = [RefResidualAttentionBlock(n_state, n_head, True) for _ in range(n_layer)]
        self.ln = nn.LayerNorm(n_state)

    def __call__(self, x, xa, self_kvs=None, cross_kvs=None):
        offset = self_kvs[0][0].shape[1] if self_kvs is not None and self_kvs[0] is not None else 0
        seq_len = x.shape[1]
        h = self.token_embedding(x) + self.positional_embedding[offset : offset + seq_len]
        mask = "causal" if (seq_len > 1 and offset == 0) else None
        next_self = []
        next_cross = []
        for i, block in enumerate(self.blocks):
            skv = self_kvs[i] if self_kvs is not None else None
            ckv = cross_kvs[i] if cross_kvs is not None else None
            h, ns, nc = block(h, xa=xa, mask=mask, self_kv=skv, cross_kv=ckv)
            next_self.append(ns)
            next_cross.append(nc)
        h = self.ln(h)
        return self.token_embedding.as_linear(h), next_self, next_cross


class RefWhisper(nn.Module):
    def __init__(self, n_mels=80, n_audio_ctx=16, n_state=64, n_head=4, n_layer=2, n_vocab=320, n_text_ctx=16):
        super().__init__()
        self.encoder = RefAudioEncoder(n_mels, n_audio_ctx, n_state, n_head, n_layer)
        self.decoder = RefTextDecoder(n_vocab, n_text_ctx, n_state, n_head, n_layer)


class RefMoonshineAudioPreprocessor(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden_size, kernel_size=127, stride=64, bias=False)
        self.groupnorm = nn.GroupNorm(1, hidden_size, eps=1e-5, pytorch_compatible=True)
        self.conv2 = nn.Conv1d(hidden_size, 2 * hidden_size, kernel_size=7, stride=3, bias=True)
        self.conv3 = nn.Conv1d(2 * hidden_size, hidden_size, kernel_size=3, stride=2, bias=True)

    def __call__(self, x):
        h = mx.tanh(self.conv1(x))
        h = self.groupnorm(h)
        h = nn.gelu(self.conv2(h))
        return nn.gelu(self.conv3(h))


class RefMoonshineAttention(nn.Module):
    def __init__(self, dims, num_heads, rotary_dim=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dims // num_heads
        self.q_proj = nn.Linear(dims, dims, bias=False)
        self.k_proj = nn.Linear(dims, dims, bias=False)
        self.v_proj = nn.Linear(dims, dims, bias=False)
        self.o_proj = nn.Linear(dims, dims, bias=False)
        self.rope = nn.RoPE(rotary_dim, traditional=True, base=10000.0) if rotary_dim is not None else None

    def __call__(self, x, xa=None, mask=None, kv_cache=None):
        B, Lq, D = x.shape
        offset = kv_cache[0].shape[2] if (xa is None and kv_cache is not None) else 0
        q = self.q_proj(x).reshape(B, Lq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        if xa is None:
            if self.rope is not None:
                q = self.rope(q, offset=offset)
            k = self.k_proj(x).reshape(B, Lq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, Lq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            if self.rope is not None:
                k = self.rope(k, offset=offset)
            if kv_cache is not None:
                k = mx.concatenate([kv_cache[0], k], axis=2)
                v = mx.concatenate([kv_cache[1], v], axis=2)
            next_cache = (k, v)
        else:
            if kv_cache is not None:
                k, v = kv_cache
            else:
                Lk = xa.shape[1]
                k = self.k_proj(xa).reshape(B, Lk, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
                v = self.v_proj(xa).reshape(B, Lk, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            next_cache = (k, v)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=mask)
        out = attn.transpose(0, 2, 1, 3).reshape(B, Lq, D)
        return self.o_proj(out), next_cache


class RefMoonshineMLP(nn.Module):
    def __init__(self, dims, intermediate_size, gated=False):
        super().__init__()
        self.gated = gated
        if gated:
            self.gate_proj = nn.Linear(dims, intermediate_size, bias=True)
            self.up_proj = nn.Linear(dims, intermediate_size, bias=True)
            self.down_proj = nn.Linear(intermediate_size, dims, bias=True)
        else:
            self.fc1 = nn.Linear(dims, intermediate_size, bias=True)
            self.fc2 = nn.Linear(intermediate_size, dims, bias=True)

    def __call__(self, x):
        if self.gated:
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.fc2(nn.gelu(self.fc1(x)))


class RefMoonshineEncoderLayer(nn.Module):
    def __init__(self, dims, num_heads, intermediate_size, rotary_dim):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(dims, eps=1e-5, affine=True, bias=False)
        self.self_attn = RefMoonshineAttention(dims, num_heads, rotary_dim=rotary_dim)
        self.post_attention_layernorm = nn.LayerNorm(dims, eps=1e-5, affine=True, bias=False)
        self.mlp = RefMoonshineMLP(dims, intermediate_size, gated=False)

    def __call__(self, x):
        a_out, _ = self.self_attn(self.input_layernorm(x))
        h = x + a_out
        return h + self.mlp(self.post_attention_layernorm(h))


class RefMoonshineDecoderLayer(nn.Module):
    def __init__(self, dims, num_heads, intermediate_size, rotary_dim):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(dims, eps=1e-5, affine=True, bias=False)
        self.self_attn = RefMoonshineAttention(dims, num_heads, rotary_dim=rotary_dim)
        self.post_attention_layernorm = nn.LayerNorm(dims, eps=1e-5, affine=True, bias=False)
        self.encoder_attn = RefMoonshineAttention(dims, num_heads, rotary_dim=None)
        self.final_layernorm = nn.LayerNorm(dims, eps=1e-5, affine=True, bias=False)
        self.mlp = RefMoonshineMLP(dims, intermediate_size, gated=True)

    def __call__(self, x, xa, mask=None, self_kv=None, cross_kv=None):
        s_out, next_self = self.self_attn(self.input_layernorm(x), mask=mask, kv_cache=self_kv)
        h = x + s_out
        c_out, next_cross = self.encoder_attn(self.post_attention_layernorm(h), xa=xa, kv_cache=cross_kv)
        h = h + c_out
        return h + self.mlp(self.final_layernorm(h)), next_self, next_cross


class RefMoonshineEncoder(nn.Module):
    def __init__(self, hidden_size, num_heads, intermediate_size, num_layers, rotary_dim):
        super().__init__()
        self.preprocessor = RefMoonshineAudioPreprocessor(hidden_size)
        self.layers = [
            RefMoonshineEncoderLayer(hidden_size, num_heads, intermediate_size, rotary_dim)
            for _ in range(num_layers)
        ]
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-5, affine=True, bias=False)

    def __call__(self, x):
        h = self.preprocessor(x)
        for layer in self.layers:
            h = layer(h)
        return self.layer_norm(h)


class RefMoonshineDecoder(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_heads, intermediate_size, num_layers, rotary_dim):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            RefMoonshineDecoderLayer(hidden_size, num_heads, intermediate_size, rotary_dim)
            for _ in range(num_layers)
        ]
        self.norm = nn.LayerNorm(hidden_size, eps=1e-5, affine=True, bias=False)

    def __call__(self, tokens, xa, self_kvs=None, cross_kvs=None):
        offset = self_kvs[0][0].shape[2] if self_kvs is not None and self_kvs[0] is not None else 0
        seq_len = tokens.shape[1]
        h = self.embed_tokens(tokens)
        mask = "causal" if (seq_len > 1 and offset == 0) else None
        next_self = []
        next_cross = []
        for idx, layer in enumerate(self.layers):
            skv = self_kvs[idx] if self_kvs is not None else None
            ckv = cross_kvs[idx] if cross_kvs is not None else None
            h, ns, nc = layer(h, xa, mask=mask, self_kv=skv, cross_kv=ckv)
            next_self.append(ns)
            next_cross.append(nc)
        h = self.norm(h)
        return self.embed_tokens.as_linear(h), next_self, next_cross


class RefMoonshine(nn.Module):
    def __init__(self, vocab_size=320, hidden_size=64, num_heads=4, intermediate_size=128, num_layers=2, rotary_dim=12):
        super().__init__()
        self.encoder = RefMoonshineEncoder(hidden_size, num_heads, intermediate_size, num_layers, rotary_dim)
        self.decoder = RefMoonshineDecoder(vocab_size, hidden_size, num_heads, intermediate_size, num_layers, rotary_dim)


def flatten_tree(prefix, obj, out):
    if isinstance(obj, mx.array):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            nxt = f"{prefix}.{k}" if prefix else k
            flatten_tree(nxt, v, out)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            nxt = f"{prefix}.{idx}" if prefix else str(idx)
            flatten_tree(nxt, v, out)


def run_cached_steps(model, xa, tokens):
    # Prefill 3 tokens, then decode 3 tokens one-by-one reusing cross-attention & growing self KV cache
    out0, skv, ckv = model.decoder(tokens[:, :3], xa)
    pieces = [out0]
    for step in range(3, tokens.shape[1]):
        step_out, skv, ckv = model.decoder(tokens[:, step : step + 1], xa, self_kvs=skv, cross_kvs=ckv)
        pieces.append(step_out)
    return mx.concatenate(pieces, axis=1)


def ref_istft_synthesis_np(mag_np, phase_np, n_fft=20, hop_length=5):
    spec = mag_np * (np.cos(phase_np) + 1j * np.sin(phase_np))
    frames = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float64)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)
    win_sq = win * win

    batch, num_frames, _ = frames.shape
    total_len = (num_frames - 1) * hop_length + n_fft
    ola = np.zeros((batch, total_len), dtype=np.float64)
    env = np.zeros((1, total_len), dtype=np.float64)

    for idx in range(num_frames):
        start = idx * hop_length
        ola[:, start : start + n_fft] += frames[:, idx, :] * win[None, :]
        env[:, start : start + n_fft] += win_sq[None, :]

    trim = n_fft // 2
    out = ola[:, trim : total_len - trim] / np.maximum(env[:, trim : total_len - trim], 1e-8)
    return mx.array(out.astype(np.float32))


def build_tts_parity_fixtures():
    tts = {}

    # 1. WeightNormConv1d (NLC: [2, 16, 8] -> [2, 16, 12], K=3, dilation=2, padding=2)
    wn_x = mx.random.normal((2, 16, 8))
    wn_v = mx.random.normal((12, 3, 8)) * 0.25
    wn_g = mx.abs(mx.random.normal((12, 1, 1))) + 0.5
    wn_b = mx.random.normal((12,)) * 0.1
    wn_norm = mx.maximum(mx.linalg.norm(wn_v, axis=(1, 2), keepdims=True), 1e-12)
    wn_w = wn_g * (wn_v / wn_norm)
    wn_out = mx.conv1d(wn_x, wn_w, stride=1, padding=2, dilation=2) + wn_b

    tts["tts_io.wn_conv.x"] = wn_x
    tts["tts_io.wn_conv.out"] = wn_out
    tts["tts_weights.wn_conv.weightV"] = wn_v
    tts["tts_weights.wn_conv.weightG"] = wn_g
    tts["tts_weights.wn_conv.bias"] = wn_b

    # 2. WeightNormConvTranspose1d (NLC: [2, 10, 8] -> [2, 20, 6], IOK weightV=[8, 6, 4], weightG=[8, 1, 1], stride=2, pad=1)
    wnt_x = mx.random.normal((2, 10, 8))
    wnt_v = mx.random.normal((8, 6, 4)) * 0.25
    wnt_g = mx.abs(mx.random.normal((8, 1, 1))) + 0.5
    wnt_b = mx.random.normal((6,)) * 0.1
    wnt_norm = mx.maximum(mx.linalg.norm(wnt_v, axis=(1, 2), keepdims=True), 1e-12)
    wnt_w_iok = wnt_g * (wnt_v / wnt_norm)
    wnt_w_oki = mx.transpose(wnt_w_iok, (1, 2, 0))
    wnt_out = mx.conv_transpose1d(wnt_x, wnt_w_oki, stride=2, padding=1) + wnt_b

    tts["tts_io.wn_tconv.x"] = wnt_x
    tts["tts_io.wn_tconv.out"] = wnt_out
    tts["tts_weights.wn_tconv.weightV"] = wnt_v
    tts["tts_weights.wn_tconv.weightG"] = wnt_g
    tts["tts_weights.wn_tconv.bias"] = wnt_b

    # 3. AdaIN1d (NLC: x=[2, 14, 8], style=[2, 16])
    adain_x = mx.random.normal((2, 14, 8))
    adain_s = mx.random.normal((2, 16))
    adain_fc = nn.Linear(16, 16, bias=True)
    adain_mean = mx.mean(adain_x, axis=1, keepdims=True)
    adain_var = mx.var(adain_x, axis=1, keepdims=True)
    adain_normed = (adain_x - adain_mean) * mx.rsqrt(adain_var + 1e-5)
    gamma, beta = mx.split(adain_fc(adain_s)[:, None, :], 2, axis=-1)
    adain_out = (1.0 + gamma) * adain_normed + beta

    tts["tts_io.adain.x"] = adain_x
    tts["tts_io.adain.style"] = adain_s
    tts["tts_io.adain.out"] = adain_out
    tts["tts_weights.adain.fc.weight"] = adain_fc.weight
    tts["tts_weights.adain.fc.bias"] = adain_fc.bias

    # 4. Snake1d (NLC: x=[2, 14, 8], alpha=[1, 1, 8])
    snake_x = mx.random.normal((2, 14, 8))
    snake_alpha = mx.array([[[0.75, 1.25, 2.0, -1.5, 0.5, 3.0, -0.8, 1.1]]], dtype=mx.float32)
    snake_out = snake_x + (mx.sin(snake_alpha * snake_x) ** 2) / snake_alpha

    tts["tts_io.snake.x"] = snake_x
    tts["tts_io.snake.out"] = snake_out
    tts["tts_weights.snake.alpha"] = snake_alpha

    # 5. BiLSTM (x=[2, 9, 8] -> [2, 9, 20] using mlx.nn.LSTM forward + reversed backward)
    bilstm_x = mx.random.normal((2, 9, 8))
    fwd_lstm = nn.LSTM(8, 10, bias=True)
    bwd_lstm = nn.LSTM(8, 10, bias=True)
    rev_idx = mx.array(list(range(8, -1, -1)), dtype=mx.int32)
    h_fwd, _ = fwd_lstm(bilstm_x)
    h_bwd_rev, _ = bwd_lstm(mx.take(bilstm_x, rev_idx, axis=1))
    h_bwd = mx.take(h_bwd_rev, rev_idx, axis=1)
    bilstm_out = mx.concatenate([h_fwd, h_bwd], axis=-1)

    tts["tts_io.bilstm.x"] = bilstm_x
    tts["tts_io.bilstm.out"] = bilstm_out
    tts["tts_weights.bilstm.forwardLstm.Wx"] = fwd_lstm.Wx
    tts["tts_weights.bilstm.forwardLstm.Wh"] = fwd_lstm.Wh
    tts["tts_weights.bilstm.forwardLstm.bias"] = fwd_lstm.bias
    tts["tts_weights.bilstm.backwardLstm.Wx"] = bwd_lstm.Wx
    tts["tts_weights.bilstm.backwardLstm.Wh"] = bwd_lstm.Wh
    tts["tts_weights.bilstm.backwardLstm.bias"] = bwd_lstm.bias

    # 6. ISTFTNet irfft + Hann synthesis window + overlap-add (n_fft=20, hop_length=5, frames=25 -> 120 samples)
    mag_np = np.exp(np.random.uniform(-1.5, 0.8, size=(2, 25, 11))).astype(np.float32)
    phase_np = np.sin(np.random.uniform(-3.0, 3.0, size=(2, 25, 11))).astype(np.float32)
    istft_out = ref_istft_synthesis_np(mag_np, phase_np, n_fft=20, hop_length=5)

    tts["tts_io.istft.mag"] = mx.array(mag_np)
    tts["tts_io.istft.phase"] = mx.array(phase_np)
    tts["tts_io.istft.out"] = istft_out
    return tts


G2P_PARITY_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "The apple is on the table, and the hour has come.",
    "A dog and an elephant went to the park to eat.",
    "Streaming audio on Apple Silicon Metal.",
    "Second clause prefetched cleanly.",
    "clause through though thought tough queue colonel archive cache subtle island schedule",
    "clauses prefetched streaming cleanly waiting getting wanted",
    "Run the API and CLI on CPU or GPU with JSON and LLM!",
    "Testing FP16, BF16, and ARM64 in 1991, 2000, 2005, and 2026.",
    "[Kokoro](/kˈOkəɹO/) runs fast on Metal.",
]


def build_g2p_parity_fixtures():
    g2p = misaki_en.G2P(trf=False)
    return [{"text": text, "phonemes": g2p(text)[0]} for text in G2P_PARITY_CORPUS]


def main():
    out_path = sys.argv[1]
    g2p_json_path = sys.argv[2] if len(sys.argv) > 2 else None
    mx.random.seed(1234)
    np.random.seed(1234)

    # 1. Mel filterbanks & log-Mel spectrogram fixtures (1.0s @ 16 kHz composite waveform)
    t = np.arange(16000, dtype=np.float32) / 16000.0
    audio_np = (
        0.40 * np.sin(2.0 * np.pi * 260.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1100.0 * t)
        + 0.15 * np.cos(2.0 * np.pi * 3400.0 * t)
    ).astype(np.float32)

    filters_80 = slaney_mel_filters(16000, 400, 80)
    filters_128 = slaney_mel_filters(16000, 400, 128)
    log_mel_80 = whisper_log_mel_spectrogram(audio_np, filters_80)
    log_mel_128 = whisper_log_mel_spectrogram(audio_np, filters_128)

    # 2. Whisper FP32 forward + KV-cached decode
    whisper_fp32 = RefWhisper(
        n_mels=80,
        n_audio_ctx=16,
        n_state=64,
        n_head=4,
        n_layer=2,
        n_vocab=320,
        n_text_ctx=16,
    )
    whisper_fp32.eval()

    mel_input = mx.random.normal((1, 32, 80))
    tokens_input = mx.array([[257, 258, 260, 12, 45, 78]], dtype=mx.int32)

    xa_fp32 = whisper_fp32.encoder(mel_input)
    logits_fp32, _, _ = whisper_fp32.decoder(tokens_input, xa_fp32)
    cached_fp32 = run_cached_steps(whisper_fp32, xa_fp32, tokens_input)

    tensors = {
        "audio_pcm": mx.array(audio_np),
        "mel_filters_80": filters_80,
        "mel_filters_128": filters_128,
        "log_mel_80": log_mel_80,
        "log_mel_128": log_mel_128,
        "whisper.mel_input": mel_input,
        "whisper.tokens_input": tokens_input,
        "whisper_fp32.xa": xa_fp32,
        "whisper_fp32.logits": logits_fp32,
        "whisper_fp32.cached_logits": cached_fp32,
    }

    fp32_params = {}
    flatten_tree("fp32_weights", whisper_fp32.parameters(), fp32_params)
    tensors.update(fp32_params)

    # 3. Whisper 4-bit affine quantized (group_size=32, bits=4) forward + KV-cached decode
    whisper_q4 = RefWhisper(
        n_mels=80,
        n_audio_ctx=16,
        n_state=64,
        n_head=4,
        n_layer=2,
        n_vocab=320,
        n_text_ctx=16,
    )
    whisper_q4.update(whisper_fp32.parameters())
    nn.quantize(whisper_q4, group_size=32, bits=4)
    whisper_q4.eval()

    xa_q4 = whisper_q4.encoder(mel_input)
    logits_q4, _, _ = whisper_q4.decoder(tokens_input, xa_q4)
    cached_q4 = run_cached_steps(whisper_q4, xa_q4, tokens_input)

    tensors["whisper_q4.xa"] = xa_q4
    tensors["whisper_q4.logits"] = logits_q4
    tensors["whisper_q4.cached_logits"] = cached_q4

    q4_params = {}
    flatten_tree("q4_weights", whisper_q4.parameters(), q4_params)
    tensors.update(q4_params)

    # 4. Kokoro-82M / ISTFTNet vocoder & recurrent layer parity fixtures
    tensors.update(build_tts_parity_fixtures())

    # 5. Moonshine raw-waveform Conv1d stem + partial RoPE encoder/decoder (FP32 & 4-bit quantized)
    moon_wave = mx.random.normal((1, 4096, 1))
    moon_tokens = mx.array([[1, 14, 27, 63, 102, 2]], dtype=mx.int32)

    moon_fp32 = RefMoonshine(
        vocab_size=320,
        hidden_size=64,
        num_heads=4,
        intermediate_size=128,
        num_layers=2,
        rotary_dim=12,
    )
    moon_fp32.eval()

    moon_xa_fp32 = moon_fp32.encoder(moon_wave)
    moon_logits_fp32, _, _ = moon_fp32.decoder(moon_tokens, moon_xa_fp32)
    moon_cached_fp32 = run_cached_steps(moon_fp32, moon_xa_fp32, moon_tokens)

    tensors["moonshine.wave_input"] = moon_wave
    tensors["moonshine.tokens_input"] = moon_tokens
    tensors["moonshine_fp32.xa"] = moon_xa_fp32
    tensors["moonshine_fp32.logits"] = moon_logits_fp32
    tensors["moonshine_fp32.cached_logits"] = moon_cached_fp32

    moon_fp32_params = {}
    flatten_tree("moon_fp32_weights", moon_fp32.parameters(), moon_fp32_params)
    tensors.update(moon_fp32_params)

    moon_q4 = RefMoonshine(
        vocab_size=320,
        hidden_size=64,
        num_heads=4,
        intermediate_size=128,
        num_layers=2,
        rotary_dim=12,
    )
    moon_q4.update(moon_fp32.parameters())
    nn.quantize(moon_q4, group_size=32, bits=4)
    moon_q4.eval()

    moon_xa_q4 = moon_q4.encoder(moon_wave)
    moon_logits_q4, _, _ = moon_q4.decoder(moon_tokens, moon_xa_q4)
    moon_cached_q4 = run_cached_steps(moon_q4, moon_xa_q4, moon_tokens)

    tensors["moonshine_q4.xa"] = moon_xa_q4
    tensors["moonshine_q4.logits"] = moon_logits_q4
    tensors["moonshine_q4.cached_logits"] = moon_cached_q4

    moon_q4_params = {}
    flatten_tree("moon_q4_weights", moon_q4.parameters(), moon_q4_params)
    tensors.update(moon_q4_params)

    mx.eval(*tensors.values())
    mx.save_safetensors(out_path, tensors)
    if g2p_json_path is not None:
        with open(g2p_json_path, "w", encoding="utf-8") as f:
            json.dump({"cases": build_g2p_parity_fixtures()}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
