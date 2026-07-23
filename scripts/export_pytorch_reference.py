from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from mlx_conan.bundle import resolve_generation
from mlx_conan.trace import CONAN_CAPTURE_FIELDS, InferenceTrace, write_array_bundle
from modules.Conan.Conan import Conan
from modules.Emformer.emformer import EmformerDistillModel
from modules.vocoder.hifigan.hifigan_causal import HifiGanGenerator
from utils.audio import librosa_wav2spec
from utils.audio.pitch.utils import f0_to_coarse
from utils.commons.hparams import hparams


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().cpu().numpy())


def _load_models(manifest: dict[str, object], device: torch.device) -> tuple[Conan, EmformerDistillModel, HifiGanGenerator]:
    configs = {name: manifest["configs"][name]["contents"] for name in ("conan", "emformer", "hifigan")}
    hparams.clear()
    hparams.update(configs["conan"])
    conan = Conan(0, configs["conan"]).eval()
    emformer = EmformerDistillModel(configs["emformer"], output_dim=100).eval()
    hifigan = HifiGanGenerator(configs["hifigan"]).eval()
    models = {"conan": conan, "emformer": emformer, "hifigan": hifigan}
    payloads = {"conan": "model", "emformer": "model", "hifigan": "model_gen"}
    for name, model in models.items():
        source = manifest["sources"][name]
        path = Path(source["path"])
        if not path.is_file() or _sha256(path) != source["sha256"]:
            raise ValueError(f"pinned {name} checkpoint hash mismatch: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"][payloads[name]]
        model.load_state_dict(state, strict=True)
        model.to(device)
    return conan, emformer, hifigan


def _wav_to_mel(path: Path, audio: dict[str, object]) -> np.ndarray:
    result = librosa_wav2spec(
        str(path),
        fft_size=int(audio["fft_size"]),
        hop_size=int(audio["hop_size"]),
        win_length=int(audio["win_size"]),
        num_mels=int(audio["mel_bins"]),
        fmin=float(audio["fmin"]),
        fmax=float(audio["fmax"]),
        sample_rate=int(audio["sample_rate"]),
        loud_norm=bool(audio["loud_norm"]),
    )["mel"]
    return np.ascontiguousarray(np.clip(result, float(audio["mel_vmin"]), float(audio["mel_vmax"])), dtype=np.float32)


def _primitive_vectors(conan_state: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    generator = torch.Generator().manual_seed(20260723)
    arrays: dict[str, np.ndarray] = {}
    x = torch.randn((1, 2, 9), generator=generator)
    weight = torch.randn((3, 2, 3), generator=generator)
    bias = torch.randn((3,), generator=generator)
    arrays["primitive.conv.input_nlc"] = _numpy(x.transpose(1, 2))
    arrays["primitive.conv.weight_oik"] = _numpy(weight)
    arrays["primitive.conv.bias"] = _numpy(bias)
    arrays["primitive.conv.centered_d5"] = _numpy(F.conv1d(F.pad(x, (5, 5)), weight, bias, dilation=5).transpose(1, 2))
    arrays["primitive.conv.causal_d5"] = _numpy(F.conv1d(F.pad(x, (10, 0)), weight, bias, dilation=5).transpose(1, 2))
    for rate in (8, 5, 4, 2):
        shuffle_input = torch.randn((1, 3, 2 * rate), generator=generator)
        expected = shuffle_input.reshape(1, 3, 2, rate).permute(0, 1, 3, 2).reshape(1, 3 * rate, 2)
        arrays[f"primitive.shuffle.{rate}.input"] = _numpy(shuffle_input)
        arrays[f"primitive.shuffle.{rate}.output"] = _numpy(expected)
    grouped = torch.randn((1, 10, 7), generator=generator)
    grouped_output = torch.cat([grouped[:, start : start + 4].mean(dim=1, keepdim=True) for start in range(0, 10, 4)], dim=1)
    arrays["primitive.group.input"] = _numpy(grouped)
    arrays["primitive.group.output"] = _numpy(grouped_output)
    vq_input = torch.randn((1, 5, 256), generator=generator)
    embedding = conan_state["prosody_extractor.vqvae.embedding"].detach().cpu()
    distances = embedding.square().sum(1)[None, :] + vq_input.reshape(-1, 256).square().sum(1, keepdim=True) - 2 * vq_input.reshape(-1, 256) @ embedding.T
    indices = distances.float().argmin(-1)
    arrays["primitive.vq.input"] = _numpy(vq_input)
    arrays["primitive.vq.embedding"] = _numpy(embedding)
    arrays["primitive.vq.indices"] = _numpy(indices.reshape(1, 5))
    arrays["primitive.vq.output"] = _numpy(F.embedding(indices, embedding).reshape_as(vq_input))
    packed_weight = conan_state["align.layers.0.multihead_attn.in_proj_weight"]
    packed_bias = conan_state["align.layers.0.multihead_attn.in_proj_bias"]
    arrays["primitive.qkv.weight"] = _numpy(packed_weight)
    arrays["primitive.qkv.bias"] = _numpy(packed_bias)
    for index, name in enumerate(("q", "k", "v")):
        arrays[f"primitive.qkv.{name}_weight"] = _numpy(packed_weight[index * 256 : (index + 1) * 256])
        arrays[f"primitive.qkv.{name}_bias"] = _numpy(packed_bias[index * 256 : (index + 1) * 256])
    pitch = torch.tensor([0.0, 49.999, 50.0, 50.001, 100.0, 899.999, 900.0, 901.0], dtype=torch.float32)
    arrays["primitive.pitch.input"] = _numpy(pitch)
    arrays["primitive.pitch.coarse"] = _numpy(f0_to_coarse(pitch))
    return arrays


@torch.inference_mode()
def _emformer_vectors(emformer: EmformerDistillModel, device: torch.device) -> dict[str, np.ndarray]:
    generator = torch.Generator().manual_seed(1701)
    inputs = torch.randn((15, 1, 6, 80), generator=generator)
    arrays = {"primitive.emformer.inputs": _numpy(inputs)}
    state = None
    for chunk_index in range(15):
        chunk = inputs[chunk_index].to(device)
        output, _, state = emformer.emformer.infer(chunk, torch.tensor([6], dtype=torch.long, device=device), state)
        logits = emformer.proj(output)
        arrays[f"primitive.emformer.logits.{chunk_index:04d}"] = _numpy(logits)
        for layer_index, layer in enumerate(state):
            arrays[f"primitive.emformer.state_key.{chunk_index:04d}.{layer_index}"] = _numpy(layer[1])
            arrays[f"primitive.emformer.state_value.{chunk_index:04d}.{layer_index}"] = _numpy(layer[2])
            arrays[f"primitive.emformer.state_past.{chunk_index:04d}.{layer_index}"] = _numpy(layer[3][0, 0])
    return arrays


@torch.inference_mode()
def _full_trace(
    conan: Conan,
    emformer: EmformerDistillModel,
    hifigan: HifiGanGenerator,
    ref_mel_np: np.ndarray,
    src_mel_np: np.ndarray,
    device: torch.device,
) -> InferenceTrace:
    ref_mel = torch.from_numpy(ref_mel_np).unsqueeze(0).to(device)
    src_mel = torch.from_numpy(src_mel_np).unsqueeze(0).to(device)
    content_parts: list[torch.Tensor] = []
    mel_parts: list[torch.Tensor] = []
    waveform_parts: list[torch.Tensor] = []
    logits_trace: list[np.ndarray] = []
    key_trace: list[tuple[np.ndarray, ...]] = []
    value_trace: list[tuple[np.ndarray, ...]] = []
    past_trace: list[tuple[np.ndarray, ...]] = []
    hooks: dict[str, torch.Tensor] = {}

    def capture_vq(_module, _inputs, output):
        hooks["prosody_vq"] = output[0]

    def capture_align(_module, _inputs, output):
        hooks["prosody_aligned"] = output[0].transpose(0, 1)

    vq_handle = conan.prosody_extractor.register_forward_hook(capture_vq)
    align_handle = conan.align.register_forward_hook(capture_align)
    state = None
    previous_length = 0
    position = 0
    final_output = None
    try:
        while position < src_mel.shape[1]:
            emit = min(4, src_mel.shape[1] - position)
            look = min(2, src_mel.shape[1] - (position + emit))
            chunk = src_mel[:, position : position + emit + look]
            pad = 6 - chunk.shape[1]
            if pad:
                chunk = torch.cat([chunk, chunk[:, -1:].expand(1, pad, 80)], dim=1)
            encoded, _, state = emformer.emformer.infer(chunk, torch.tensor([6], dtype=torch.long, device=device), state)
            logits = emformer.proj(encoded)
            codes = logits[:, :emit].argmax(dim=-1)
            content_parts.append(codes.squeeze(0))
            content = torch.cat(content_parts).unsqueeze(0)
            final_output = conan(content=content, ref=ref_mel, infer=True, global_steps=200000)
            mel_prefix = final_output["mel_out"][0]
            mel_parts.append(mel_prefix[previous_length:])
            previous_length = mel_prefix.shape[0]
            position += emit
            accumulated_mel = torch.cat(mel_parts)
            full_waveform = hifigan(accumulated_mel.T.unsqueeze(0))[0, 0]
            waveform_parts.append(full_waveform[(position - emit) * 320 : position * 320])
            logits_trace.append(_numpy(logits[:, :emit]))
            key_trace.append(tuple(_numpy(layer[1]) for layer in state))
            value_trace.append(tuple(_numpy(layer[2]) for layer in state))
            past_trace.append(tuple(_numpy(layer[3][0, 0]) for layer in state))
    finally:
        vq_handle.remove()
        align_handle.remove()
    if final_output is None:
        raise RuntimeError("source mel produced no inference chunks")
    content = torch.cat(content_parts).unsqueeze(0)
    mel = torch.cat(mel_parts)
    waveform = torch.cat(waveform_parts)
    uv_pred = final_output["uv_pred"]
    uv = (uv_pred[..., 0] > 0) | (content == 57)
    f0 = final_output["f0_denorm_pred"]
    capture = {
        "content_embed_proj": _numpy(final_output["content_embed_proj"]),
        "style_embed": _numpy(final_output["style_embed"]),
        "prosody_vq": _numpy(hooks["prosody_vq"]),
        "prosody_aligned": _numpy(hooks["prosody_aligned"]),
        "uv_pred": _numpy(uv_pred),
        "pitch_coarse": _numpy(f0_to_coarse(f0)),
        "decoder_inp": _numpy(final_output["decoder_inp"]),
        "mel_out": _numpy(final_output["mel_out"]),
        "f0": _numpy(f0),
        "uv": _numpy(uv),
    }
    if set(capture) != set(CONAN_CAPTURE_FIELDS):
        raise AssertionError("Conan capture schema mismatch")
    return InferenceTrace(
        emformer_logits=tuple(logits_trace),
        emformer_tokens=_numpy(content),
        state_key=tuple(key_trace),
        state_value=tuple(value_trace),
        state_past=tuple(past_trace),
        conan=capture,
        mel=_numpy(mel),
        waveform=_numpy(waveform),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export a pinned PyTorch oracle for MLX parity.")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--ref-wav", type=Path, required=True)
    parser.add_argument("--src-wav", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch reference export requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for path in (args.ref_wav, args.src_wav):
        if not path.is_file():
            raise ValueError(f"reference input is missing: {path}")
    generation, manifest = resolve_generation(args.weights_dir)
    device = torch.device("cuda")
    conan, emformer, hifigan = _load_models(manifest, device)
    audio = manifest["architecture"]["audio"]
    ref_mel = _wav_to_mel(args.ref_wav, audio)
    src_mel = _wav_to_mel(args.src_wav, audio)
    trace = _full_trace(conan, emformer, hifigan, ref_mel, src_mel, device)
    arrays = trace.to_arrays()
    arrays.update(_primitive_vectors(conan.state_dict()))
    arrays.update(_emformer_vectors(emformer, device))
    random = np.random.default_rng(314159).standard_normal((17, 80), dtype=np.float32)
    random_output = hifigan(torch.from_numpy(random).T.unsqueeze(0).to(device))[0, 0]
    arrays["primitive.hifigan.random_mel"] = random
    arrays["primitive.hifigan.random_waveform"] = _numpy(random_output)
    arrays["primitive.hifigan.real_mel"] = trace.mel
    arrays["primitive.hifigan.real_waveform"] = trace.waveform
    arrays["audio.reference_mel"] = ref_mel
    arrays["audio.source_mel"] = src_mel
    metadata = {
        "bundle_id": manifest["bundle_id"],
        "generation": str(generation),
        "sources": manifest["sources"],
        "configs": {name: {"path": value["path"], "sha256": value["sha256"]} for name, value in manifest["configs"].items()},
        "pytorch_version": torch.__version__,
        "torchaudio_version": torchaudio.__version__,
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "ref_wav": {"path": str(args.ref_wav.resolve()), "sha256": _sha256(args.ref_wav)},
        "src_wav": {"path": str(args.src_wav.resolve()), "sha256": _sha256(args.src_wav)},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_array_bundle(args.output_dir / "reference.npz", args.output_dir / "reference.json", arrays, metadata=metadata)
    print(f"wrote {len(arrays)} arrays to {args.output_dir}")


if __name__ == "__main__":
    main()
