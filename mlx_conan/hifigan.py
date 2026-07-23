from __future__ import annotations

from collections.abc import Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn

from .layers import ConvWrapper, pixel_shuffle_1d, require_exact_architecture

EXPECTED_HIFIGAN = {
    "upsample": "shuffle",
    "initial_channels": 512,
    "rates": [8, 5, 4, 2],
    "kernels": [16, 10, 8, 4],
    "resblock": "1",
    "resblock_kernels": [3, 7, 11],
    "resblock_dilations": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    "pre_kernel": 7,
    "post_kernel": 7,
    "leaky_relu_slope": 0.1,
}


class CausalShuffleUpsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, rate: int, kernel_size: int):
        super().__init__()
        self.conv = ConvWrapper(in_channels, out_channels * rate, kernel_size, causal=True)
        self._out_channels = out_channels
        self._rate = rate

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)
        if x.shape[-1] != self._out_channels * self._rate:
            raise RuntimeError(f"invalid shuffle channels: {x.shape[-1]}")
        return pixel_shuffle_1d(x, self._rate)


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: Sequence[int]):
        super().__init__()
        self.convs1 = [ConvWrapper(channels, channels, kernel_size, dilation=int(dilation), causal=True) for dilation in dilations]
        self.convs2 = [ConvWrapper(channels, channels, kernel_size, causal=True) for _ in dilations]

    def __call__(self, x: mx.array) -> mx.array:
        for first, second in zip(self.convs1, self.convs2):
            residual = first(nn.leaky_relu(x, 0.1))
            residual = second(nn.leaky_relu(residual, 0.1))
            x = x + residual
        return x


class MLXHifiGAN(nn.Module):
    def __init__(self, architecture: Mapping[str, object]):
        super().__init__()
        require_exact_architecture(architecture, EXPECTED_HIFIGAN, "HiFi-GAN")
        rates = architecture["rates"]
        kernels = architecture["kernels"]
        residual_kernels = architecture["resblock_kernels"]
        residual_dilations = architecture["resblock_dilations"]
        assert all(isinstance(value, Sequence) for value in (rates, kernels, residual_kernels, residual_dilations))
        initial = int(architecture["initial_channels"])
        self.conv_pre = ConvWrapper(80, initial, int(architecture["pre_kernel"]), causal=True)
        self.ups = []
        self.resblocks = []
        channels = initial
        for rate, kernel in zip(rates, kernels):
            output_channels = channels // 2
            self.ups.append(CausalShuffleUpsample(channels, output_channels, int(rate), int(kernel)))
            for residual_kernel, dilations in zip(residual_kernels, residual_dilations):
                self.resblocks.append(ResBlock1(output_channels, int(residual_kernel), dilations))
            channels = output_channels
        self.conv_post = ConvWrapper(channels, 1, int(architecture["post_kernel"]), causal=True)
        self._slope = float(architecture["leaky_relu_slope"])
        self._scale = 1
        for rate in rates:
            self._scale *= int(rate)

    def __call__(self, mel: mx.array) -> mx.array:
        if mel.ndim != 2 or mel.shape[0] == 0 or mel.shape[1] != 80 or mel.dtype != mx.float32:
            raise ValueError(f"HiFi-GAN expects float32 [T,80], got shape={mel.shape}, dtype={mel.dtype}")
        expected = mel.shape[0] * self._scale
        x = self.conv_pre(mel[None, ...])
        residual_index = 0
        for upsample in self.ups:
            x = upsample(nn.leaky_relu(x, self._slope))
            outputs = []
            for _ in range(3):
                outputs.append(self.resblocks[residual_index](x))
                residual_index += 1
            x = (outputs[0] + outputs[1] + outputs[2]) / 3.0
        x = self.conv_post(nn.leaky_relu(x, self._slope))
        waveform = mx.reshape(mx.tanh(x), (-1,))
        if waveform.shape != (expected,):
            raise RuntimeError(f"unexpected HiFi-GAN output shape: expected {(expected,)}, got {waveform.shape}")
        return waveform
