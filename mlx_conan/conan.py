from __future__ import annotations

from collections.abc import Mapping

import mlx.core as mx
import mlx.nn as nn

from .layers import (
    ConvBlocks,
    ConvWrapper,
    ExplicitConv1d,
    PitchPredictor,
    ProsodyAligner,
    VectorQuantizer,
    WaveNet,
    grouped_mean_four,
    pitch_to_coarse,
    require_exact_architecture,
    sinusoidal_positions,
)

EXPECTED_CONAN = {
    "hidden_size": 256,
    "content_codes": 102,
    "content_kernel": 3,
    "global_encoder": {"layers": 5, "layers_per_block": 2, "kernel": 31, "inner_channels": 512, "post_kernel": 3, "norm": "ln"},
    "prosody_wavenet": {"channels": 80, "layers": 4, "kernel": 3, "dilations": [1, 1, 1, 1]},
    "prosody_encoder": {"layers": 5, "layers_per_block": 2, "kernel": 5, "inner_channels": 160, "post_kernel": 3, "norm": "ln"},
    "nvq": 512,
    "aligner": {"layers": 2, "heads": 2, "ffn": 2048},
    "predictor": {"layers": 5, "channels": 128, "kernel": 5, "dropout": 0.1, "out": 2},
    "decoder": {"layers": 4, "dilations": [1, 1, 1, 1], "layers_per_block": 2, "kernel": 5, "inner_channels": 512, "norm": "ln", "post_kernel": 3},
    "pitch": {"embedding_size": 300, "coarse_bins": 256, "min_hz": 50, "max_hz": 900},
    "style": True,
    "f0_gen": "orig",
    "decoder_type": "conv",
    "silent_token": 57,
}




class LocalStyleAdaptor(nn.Module):
    def __init__(self, architecture: Mapping[str, object], hidden_size: int, codes: int):
        super().__init__()
        wave = architecture["prosody_wavenet"]
        encoder = architecture["prosody_encoder"]
        assert isinstance(wave, Mapping) and isinstance(encoder, Mapping)
        self.encoder = ConvBlocks(
            int(wave["channels"]), hidden_size,
            layers=int(encoder["layers"]), layers_per_block=int(encoder["layers_per_block"]),
            kernel_size=int(encoder["kernel"]), inner_channels=int(encoder["inner_channels"]),
            post_kernel=int(encoder["post_kernel"]), causal=False,
        )
        self.vqvae = VectorQuantizer(codes, hidden_size)
        self.wavenet = WaveNet(int(wave["channels"]), int(wave["layers"]), int(wave["kernel"]), wave["dilations"])

    def __call__(self, ref: mx.array) -> mx.array:
        nonpadding = (ref[..., :1] != 0).astype(ref.dtype)
        encoded = self.wavenet(ref, nonpadding)
        grouped = grouped_mean_four(encoded)
        prosody = self.encoder(grouped)
        return self.vqvae(prosody)


class MLXConan(nn.Module):
    def __init__(self, architecture: Mapping[str, object]):
        super().__init__()
        require_exact_architecture(architecture, EXPECTED_CONAN, "Conan")
        hidden = int(architecture["hidden_size"])
        global_arch = architecture["global_encoder"]
        decoder_arch = architecture["decoder"]
        aligner_arch = architecture["aligner"]
        predictor_arch = architecture["predictor"]
        pitch_arch = architecture["pitch"]
        assert all(isinstance(value, Mapping) for value in (global_arch, decoder_arch, aligner_arch, predictor_arch, pitch_arch))

        self.decoder = ConvBlocks(
            hidden, hidden,
            layers=int(decoder_arch["layers"]), layers_per_block=int(decoder_arch["layers_per_block"]),
            kernel_size=int(decoder_arch["kernel"]), inner_channels=int(decoder_arch["inner_channels"]),
            post_kernel=int(decoder_arch["post_kernel"]), causal=True, indexed_post_net=True,
        )
        self.mel_out = nn.Linear(hidden, 80)
        self.pitch_embed = nn.Embedding(int(pitch_arch["embedding_size"]), hidden)
        self.content_embedding = nn.Embedding(int(architecture["content_codes"]), hidden)
        self.content_proj = [ConvWrapper(hidden, hidden, int(architecture["content_kernel"]), causal=True)]
        self.global_conv_in = ExplicitConv1d(80, hidden, 1)
        self.global_encoder = ConvBlocks(
            hidden, hidden,
            layers=int(global_arch["layers"]), layers_per_block=int(global_arch["layers_per_block"]),
            kernel_size=int(global_arch["kernel"]), inner_channels=int(global_arch["inner_channels"]),
            post_kernel=int(global_arch["post_kernel"]), causal=False,
        )
        self.prosody_extractor = LocalStyleAdaptor(architecture, hidden, int(architecture["nvq"]))
        self.l1 = nn.Linear(hidden * 2, hidden)
        self.align = ProsodyAligner(int(aligner_arch["layers"]), hidden, int(aligner_arch["heads"]), int(aligner_arch["ffn"]))
        self.uv_predictor = PitchPredictor(hidden, int(predictor_arch["channels"]), int(predictor_arch["layers"]), int(predictor_arch["kernel"]), int(predictor_arch["out"]))
        self._silent_token = int(architecture["silent_token"])
        self._pitch_bins = int(pitch_arch["coarse_bins"])
        self._pitch_min = float(pitch_arch["min_hz"])
        self._pitch_max = float(pitch_arch["max_hz"])

    def _style_embedding(self, ref: mx.array) -> mx.array:
        nonpadding = (mx.sum(mx.abs(ref), axis=-1, keepdims=True) > 0).astype(ref.dtype)
        encoded = self.global_conv_in(ref) * nonpadding
        encoded = self.global_encoder(encoded, nonpadding) * nonpadding
        count = mx.sum(nonpadding, axis=1, keepdims=True)
        if float(count[0, 0, 0].item()) == 0.0:
            raise ValueError("reference mel contains no non-padding frames")
        return mx.sum(mx.where(nonpadding.astype(mx.bool_), encoded, mx.zeros_like(encoded)), axis=1, keepdims=True) / count

    def __call__(self, content: mx.array, ref: mx.array, *, capture_intermediates: bool = False) -> dict[str, mx.array]:
        if content.ndim != 2 or content.shape[0] != 1 or content.shape[1] == 0:
            raise ValueError(f"Conan expects nonempty content [1,T], got {content.shape}")
        if ref.ndim != 3 or ref.shape[0] != 1 or ref.shape[1] == 0 or ref.shape[2] != 80 or ref.dtype != mx.float32:
            raise ValueError(f"Conan expects float32 reference mel [1,T,80], got shape={ref.shape}, dtype={ref.dtype}")
        minimum = int(mx.min(content).item())
        maximum = int(mx.max(content).item())
        if minimum < 0 or maximum >= 102:
            raise ValueError(f"content code outside [0,101]: min={minimum}, max={maximum}")

        content_embed = nn.leaky_relu(self.content_proj[0](self.content_embedding(content)), 0.01)
        style_embed = self._style_embedding(ref)
        pitch_input = content_embed + style_embed
        prosody_vq = self.prosody_extractor(ref)
        positions = sinusoidal_positions(prosody_vq[..., 0], 256)
        prosody_positioned = self.l1(mx.concatenate([prosody_vq, positions], axis=-1))
        prosody_padding = prosody_positioned[..., 0] == 0
        prosody_aligned = self.align(pitch_input, prosody_positioned, prosody_padding)
        pitch_input = pitch_input + prosody_aligned

        uv_pred = self.uv_predictor(pitch_input)
        uv = (uv_pred[..., 0] > 0) | (content == self._silent_token)
        f0 = mx.power(mx.array(2.0, dtype=mx.float32), uv_pred[..., 1])
        f0 = mx.clip(f0, self._pitch_min, self._pitch_max)
        f0 = mx.where(uv, mx.zeros_like(f0), f0)
        pitch_coarse = pitch_to_coarse(f0, bins=self._pitch_bins, minimum=self._pitch_min, maximum=self._pitch_max)
        decoder_input = pitch_input + self.pitch_embed(pitch_coarse)
        mel = self.mel_out(self.decoder(decoder_input))

        result = {"mel_out": mel, "f0": f0, "uv": uv}
        if capture_intermediates:
            result.update({
                "content_embed_proj": content_embed,
                "style_embed": style_embed,
                "prosody_vq": prosody_vq,
                "prosody_aligned": prosody_aligned,
                "uv_pred": uv_pred,
                "pitch_coarse": pitch_coarse,
                "decoder_inp": decoder_input,
            })
        return result
