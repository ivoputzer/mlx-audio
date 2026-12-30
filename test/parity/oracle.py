import math
import sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn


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


def main():
    out_path = sys.argv[1]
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

    mx.eval(*tensors.values())
    mx.save_safetensors(out_path, tensors)


if __name__ == "__main__":
    main()
