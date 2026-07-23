from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn


def require_exact_architecture(actual: Mapping[str, object], expected: Mapping[str, object], name: str) -> None:
    if dict(actual) != dict(expected):
        raise ValueError(f"unsupported {name} architecture: expected {dict(expected)!r}, got {dict(actual)!r}")


class ExplicitConv1d(nn.Conv1d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, *, dilation: int = 1, causal: bool = False):
        super().__init__(in_channels, out_channels, kernel_size, padding=0, dilation=dilation)
        self._kernel_size = kernel_size
        self._causal = causal

    def __call__(self, x: mx.array) -> mx.array:
        total = self.dilation * (self._kernel_size - 1)
        left = total if self._causal else total // 2
        right = 0 if self._causal else total - left
        if total:
            x = mx.pad(x, [(0, 0), (left, right), (0, 0)])
        return super().__call__(x)


class ConvWrapper(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, *, dilation: int = 1, causal: bool = False):
        super().__init__()
        self.conv = ExplicitConv1d(in_channels, out_channels, kernel_size, dilation=dilation, causal=causal)

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, inner_channels: int, kernel_size: int, *, dilation: int, layers: int, causal: bool):
        super().__init__()
        self._norm_index, self._conv_index, self._out_index = (0, 2, 5) if causal else (0, 1, 4)
        self._scale = kernel_size ** -0.5
        self.blocks = []
        for _ in range(layers):
            block = [None] * (self._out_index + 1)
            block[self._norm_index] = nn.LayerNorm(channels, eps=1e-5)
            block[self._conv_index] = ExplicitConv1d(channels, inner_channels, kernel_size, dilation=dilation, causal=causal)
            block[self._out_index] = ExplicitConv1d(inner_channels, channels, 1, causal=False)
            self.blocks.append(block)

    def __call__(self, x: mx.array) -> mx.array:
        nonpadding = (mx.sum(mx.abs(x), axis=-1, keepdims=True) > 0).astype(x.dtype)
        for block in self.blocks:
            y = block[self._norm_index](x)
            y = block[self._conv_index](y) * self._scale
            y = nn.gelu(y)
            x = (x + block[self._out_index](y)) * nonpadding
        return x


class ConvBlocks(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        *,
        layers: int,
        layers_per_block: int,
        kernel_size: int,
        inner_channels: int,
        post_kernel: int,
        causal: bool,
        indexed_post_net: bool = False,
    ):
        super().__init__()
        self.res_blocks = [ResidualBlock(channels, inner_channels, kernel_size, dilation=1, layers=layers_per_block, causal=causal) for _ in range(layers)]
        self.last_norm = nn.LayerNorm(channels, eps=1e-5)
        self.post_net1 = [None, ExplicitConv1d(channels, out_channels, post_kernel, causal=True)] if indexed_post_net else ExplicitConv1d(channels, out_channels, post_kernel, causal=causal)

    def __call__(self, x: mx.array, nonpadding: mx.array | None = None) -> mx.array:
        if nonpadding is None:
            nonpadding = (mx.sum(mx.abs(x), axis=-1, keepdims=True) > 0).astype(x.dtype)
        for block in self.res_blocks:
            x = block(x)
        x = x * nonpadding
        x = self.last_norm(x) * nonpadding
        post_net = self.post_net1[1] if isinstance(self.post_net1, list) else self.post_net1
        return post_net(x) * nonpadding


class WaveNet(nn.Module):
    def __init__(self, channels: int, layers: int, kernel_size: int, dilations: Sequence[int]):
        super().__init__()
        self.in_layers = [ExplicitConv1d(channels, channels * 2, kernel_size, dilation=dilations[index]) for index in range(layers)]
        self.res_skip_layers = [ExplicitConv1d(channels, channels * 2 if index < layers - 1 else channels, 1) for index in range(layers)]
        self._channels = channels

    def __call__(self, x: mx.array, nonpadding: mx.array) -> mx.array:
        output = mx.zeros_like(x)
        for index, (in_layer, res_skip) in enumerate(zip(self.in_layers, self.res_skip_layers)):
            gated = in_layer(x)
            acts = mx.tanh(gated[..., : self._channels]) * mx.sigmoid(gated[..., self._channels :])
            res_skip_acts = res_skip(acts)
            if index < len(self.in_layers) - 1:
                x = (x + res_skip_acts[..., : self._channels]) * nonpadding
                output = output + res_skip_acts[..., self._channels :]
            else:
                output = output + res_skip_acts
        return output * nonpadding


def grouped_mean_four(x: mx.array) -> mx.array:
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] == 0:
        raise ValueError(f"grouped_mean_four expects [1,T,C] with T>0, got {x.shape}")
    groups = (x.shape[1] + 3) // 4
    values = []
    for index in range(groups):
        values.append(mx.mean(x[:, index * 4 : min((index + 1) * 4, x.shape[1]), :], axis=1, keepdims=True))
    return mx.concatenate(values, axis=1)


def pixel_shuffle_1d(x: mx.array, rate: int) -> mx.array:
    if x.ndim != 3 or rate < 1 or x.shape[-1] % rate:
        raise ValueError(f"pixel shuffle expects [B,T,C*rate], got shape={x.shape}, rate={rate}")
    batch, length, expanded_channels = x.shape
    channels = expanded_channels // rate
    x = mx.reshape(x, (batch, length, channels, rate))
    x = mx.transpose(x, (0, 1, 3, 2))
    return mx.reshape(x, (batch, length * rate, channels))


class VectorQuantizer(nn.Module):
    def __init__(self, codes: int, dimensions: int):
        super().__init__()
        self.embedding = mx.zeros((codes, dimensions), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        flat = mx.reshape(x, (-1, x.shape[-1]))
        distances = mx.sum(self.embedding * self.embedding, axis=1)[None, :] + mx.sum(flat * flat, axis=1, keepdims=True) - 2.0 * (flat @ self.embedding.T)
        indices = mx.argmin(distances.astype(mx.float32), axis=-1)
        return mx.reshape(self.embedding[indices], x.shape)


def sinusoidal_positions(input_values: mx.array, dimensions: int, padding_idx: int = 0) -> mx.array:
    if input_values.ndim != 2:
        raise ValueError(f"sinusoidal positions expect [B,T], got {input_values.shape}")
    mask = (input_values != padding_idx).astype(mx.int32)
    positions = mx.cumsum(mask, axis=1) * mask + padding_idx
    half = dimensions // 2
    frequencies = mx.exp(mx.arange(half, dtype=mx.float32) * (-math.log(10000.0) / (half - 1)))
    angles = positions.astype(mx.float32)[..., None] * frequencies
    embedding = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
    if dimensions % 2:
        embedding = mx.concatenate([embedding, mx.zeros((*embedding.shape[:-1], 1), dtype=embedding.dtype)], axis=-1)
    return mx.where(mask[..., None].astype(mx.bool_), embedding, mx.zeros_like(embedding))


class ExplicitMultiheadAttention(nn.Module):
    def __init__(self, dimensions: int, heads: int):
        super().__init__()
        self.q_proj = nn.Linear(dimensions, dimensions)
        self.k_proj = nn.Linear(dimensions, dimensions)
        self.v_proj = nn.Linear(dimensions, dimensions)
        self.out_proj = nn.Linear(dimensions, dimensions)
        self._heads = heads
        self._head_dim = dimensions // heads
        self._scale = self._head_dim ** -0.5

    def __call__(self, query: mx.array, key: mx.array, value: mx.array, key_padding_mask: mx.array | None = None) -> tuple[mx.array, mx.array]:
        batch, query_length, dimensions = query.shape
        key_length = key.shape[1]
        q = mx.transpose(mx.reshape(self.q_proj(query), (batch, query_length, self._heads, self._head_dim)), (0, 2, 1, 3))
        k = mx.transpose(mx.reshape(self.k_proj(key), (batch, key_length, self._heads, self._head_dim)), (0, 2, 1, 3))
        v = mx.transpose(mx.reshape(self.v_proj(value), (batch, key_length, self._heads, self._head_dim)), (0, 2, 1, 3))
        scores = (q * self._scale) @ mx.transpose(k, (0, 1, 3, 2))
        if key_padding_mask is not None:
            scores = mx.where(key_padding_mask[:, None, None, :], mx.full(scores.shape, -1e8, dtype=scores.dtype), scores)
        probabilities = mx.softmax(scores.astype(mx.float32), axis=-1).astype(scores.dtype)
        attended = probabilities @ v
        attended = mx.reshape(mx.transpose(attended, (0, 2, 1, 3)), (batch, query_length, dimensions))
        return self.out_proj(attended), mx.mean(probabilities, axis=1)


class CrossAttentionLayer(nn.Module):
    def __init__(self, dimensions: int, heads: int, ffn: int):
        super().__init__()
        self.multihead_attn = ExplicitMultiheadAttention(dimensions, heads)
        self.linear1 = nn.Linear(dimensions, ffn)
        self.norm1 = nn.LayerNorm(dimensions, eps=1e-5)
        self.linear2 = nn.Linear(ffn, dimensions)
        self.norm2 = nn.LayerNorm(dimensions, eps=1e-5)

    def __call__(self, source: mx.array, local: mx.array, key_padding_mask: mx.array | None) -> tuple[mx.array, mx.array]:
        attended, weights = self.multihead_attn(source, local, local, key_padding_mask)
        source = self.norm1(source + attended)
        source = self.norm2(source + self.linear2(nn.relu(self.linear1(source))))
        return source, weights


class ProsodyAligner(nn.Module):
    def __init__(self, layers: int, dimensions: int, heads: int, ffn: int):
        super().__init__()
        self.layers = [CrossAttentionLayer(dimensions, heads, ffn) for _ in range(layers)]

    def __call__(self, source: mx.array, local: mx.array, key_padding_mask: mx.array | None) -> mx.array:
        for layer in self.layers:
            source, _ = layer(source, local, key_padding_mask)
        return source



class PitchPredictor(nn.Module):
    def __init__(self, dimensions: int, channels: int, layers: int, kernel_size: int, outputs: int):
        super().__init__()
        self.conv = [[ConvWrapper(dimensions if index == 0 else channels, channels, kernel_size, causal=True)] for index in range(layers)]
        self.post_ln = nn.LayerNorm(channels, eps=1e-5)
        self.linear = nn.Linear(channels, outputs)

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.conv:
            x = nn.relu(layer[0](x))
        return self.linear(self.post_ln(x))


def pitch_to_coarse(f0: mx.array, *, bins: int = 256, minimum: float = 50.0, maximum: float = 900.0) -> mx.array:
    mel_min = 1127.0 * math.log(1.0 + minimum / 700.0)
    mel_max = 1127.0 * math.log(1.0 + maximum / 700.0)
    mel = 1127.0 * mx.log1p(f0 / 700.0)
    scaled = (mel - mel_min) * (bins - 2) / (mel_max - mel_min) + 1.0
    mel = mx.where(mel > 0, scaled, mel)
    mel = mx.where(mel <= 1, mx.ones_like(mel), mel)
    mel = mx.where(mel > bins - 1, mx.full(mel.shape, bins - 1, dtype=mel.dtype), mel)
    return mx.floor(mel + 0.5).astype(mx.int32)
