from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .bundle import MODEL_NAMES, SCHEMA_VERSION, canonical_json, sha256_array, sha256_file, verify_generation

CONVERTER_VERSION = 1
MLX_VERSION = "0.32.0"

ARCHITECTURE: dict[str, object] = {
    "audio": {
        "sample_rate": 16000,
        "hop_size": 320,
        "fft_size": 1024,
        "win_size": 1024,
        "mel_bins": 80,
        "fmin": 80,
        "fmax": 7600,
        "mel_vmin": -6.0,
        "mel_vmax": 1.5,
        "loud_norm": False,
    },
    "conan": {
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
    },
    "emformer": {
        "input_dim": 80,
        "output_dim": 100,
        "layers": 6,
        "heads": 8,
        "ffn_dim": 2048,
        "segment_length": 4,
        "left_context": 50,
        "right_context": 2,
        "max_memory": 0,
        "dropout": 0.0,
        "activation": "relu",
    },
    "hifigan": {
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
    },
}

CONAN_IGNORED = {
    *(f"pitch_predictor.conv.{index}.0.conv.{field}" for index in range(5) for field in ("weight", "bias")),
    "pitch_predictor.post_ln.weight",
    "pitch_predictor.post_ln.bias",
    "pitch_predictor.linear.weight",
    "pitch_predictor.linear.bias",
    "prosody_extractor.vqvae.data_initialized",
    "prosody_extractor.vqvae.ema_count",
    "prosody_extractor.vqvae.ema_weight",
    "embed_positions._float_tensor",
}


def _add(spec: dict[str, tuple[int, ...]], key: str, shape: tuple[int, ...]) -> None:
    if key in spec:
        raise AssertionError(f"duplicate expected key: {key}")
    spec[key] = shape


def _add_pair(spec: dict[str, tuple[int, ...]], stem: str, weight: tuple[int, ...], bias: tuple[int, ...]) -> None:
    _add(spec, f"{stem}.weight", weight)
    _add(spec, f"{stem}.bias", bias)


def _expected_conan() -> dict[str, tuple[int, ...]]:
    spec: dict[str, tuple[int, ...]] = {}
    for block in range(4):
        for layer in range(2):
            stem = f"decoder.res_blocks.{block}.blocks.{layer}"
            _add_pair(spec, f"{stem}.0", (256,), (256,))
            _add_pair(spec, f"{stem}.2", (512, 256, 5), (512,))
            _add_pair(spec, f"{stem}.5", (256, 512, 1), (256,))
    _add_pair(spec, "decoder.last_norm", (256,), (256,))
    _add_pair(spec, "decoder.post_net1.1", (256, 256, 3), (256,))
    _add_pair(spec, "mel_out", (80, 256), (80,))
    _add(spec, "pitch_embed.weight", (300, 256))
    for index in range(5):
        _add_pair(spec, f"pitch_predictor.conv.{index}.0.conv", (256, 256, 5), (256,))
    _add_pair(spec, "pitch_predictor.post_ln", (256,), (256,))
    _add_pair(spec, "pitch_predictor.linear", (2, 256), (2,))
    _add(spec, "content_embedding.weight", (102, 256))
    _add_pair(spec, "content_proj.0.conv", (256, 256, 3), (256,))
    _add_pair(spec, "global_conv_in", (256, 80, 1), (256,))
    for block in range(5):
        for layer in range(2):
            stem = f"global_encoder.res_blocks.{block}.blocks.{layer}"
            _add_pair(spec, f"{stem}.0", (256,), (256,))
            _add_pair(spec, f"{stem}.1", (512, 256, 31), (512,))
            _add_pair(spec, f"{stem}.4", (256, 512, 1), (256,))
    _add_pair(spec, "global_encoder.last_norm", (256,), (256,))
    _add_pair(spec, "global_encoder.post_net1", (256, 256, 3), (256,))
    for block in range(5):
        for layer in range(2):
            stem = f"prosody_extractor.encoder.res_blocks.{block}.blocks.{layer}"
            _add_pair(spec, f"{stem}.0", (80,), (80,))
            _add_pair(spec, f"{stem}.1", (160, 80, 5), (160,))
            _add_pair(spec, f"{stem}.4", (80, 160, 1), (80,))
    _add_pair(spec, "prosody_extractor.encoder.last_norm", (80,), (80,))
    _add_pair(spec, "prosody_extractor.encoder.post_net1", (256, 80, 3), (256,))
    _add(spec, "prosody_extractor.vqvae.data_initialized", (1,))
    _add(spec, "prosody_extractor.vqvae.embedding", (512, 256))
    _add(spec, "prosody_extractor.vqvae.ema_count", (512,))
    _add(spec, "prosody_extractor.vqvae.ema_weight", (512, 256))
    for index in range(4):
        for kind, out_channels, kernel in (("in_layers", 160, 3), ("res_skip_layers", 160 if index < 3 else 80, 1)):
            stem = f"prosody_extractor.wavenet.{kind}.{index}"
            _add(spec, f"{stem}.bias", (out_channels,))
            _add(spec, f"{stem}.weight_g", (out_channels, 1, 1))
            _add(spec, f"{stem}.weight_v", (out_channels, 80, kernel))
    _add_pair(spec, "l1", (256, 512), (256,))
    for layer in range(2):
        stem = f"align.layers.{layer}"
        _add(spec, f"{stem}.multihead_attn.in_proj_weight", (768, 256))
        _add(spec, f"{stem}.multihead_attn.in_proj_bias", (768,))
        _add_pair(spec, f"{stem}.multihead_attn.out_proj", (256, 256), (256,))
        _add_pair(spec, f"{stem}.linear1", (2048, 256), (2048,))
        _add_pair(spec, f"{stem}.norm1", (256,), (256,))
        _add_pair(spec, f"{stem}.linear2", (256, 2048), (256,))
        _add_pair(spec, f"{stem}.norm2", (256,), (256,))
    _add(spec, "embed_positions._float_tensor", (1,))
    for index in range(5):
        in_channels = 256 if index == 0 else 128
        _add_pair(spec, f"uv_predictor.conv.{index}.0.conv", (128, in_channels, 5), (128,))
    _add_pair(spec, "uv_predictor.post_ln", (128,), (128,))
    _add_pair(spec, "uv_predictor.linear", (2, 128), (2,))
    assert len(spec) == 271
    return spec


def _expected_emformer() -> dict[str, tuple[int, ...]]:
    spec: dict[str, tuple[int, ...]] = {}
    for layer in range(6):
        stem = f"emformer.emformer_layers.{layer}"
        _add_pair(spec, f"{stem}.attention.emb_to_key_value", (160, 80), (160,))
        _add_pair(spec, f"{stem}.attention.emb_to_query", (80, 80), (80,))
        _add_pair(spec, f"{stem}.attention.out_proj", (80, 80), (80,))
        _add_pair(spec, f"{stem}.pos_ff.0", (80,), (80,))
        _add_pair(spec, f"{stem}.pos_ff.1", (2048, 80), (2048,))
        _add_pair(spec, f"{stem}.pos_ff.4", (80, 2048), (80,))
        _add_pair(spec, f"{stem}.layer_norm_input", (80,), (80,))
        _add_pair(spec, f"{stem}.layer_norm_output", (80,), (80,))
    _add_pair(spec, "proj", (100, 80), (100,))
    assert len(spec) == 98
    return spec


def _expected_hifigan() -> dict[str, tuple[int, ...]]:
    spec: dict[str, tuple[int, ...]] = {}

    def add_wn(stem: str, out_channels: int, in_channels: int, kernel: int) -> None:
        _add(spec, f"{stem}.bias", (out_channels,))
        _add(spec, f"{stem}.weight_g", (out_channels, 1, 1))
        _add(spec, f"{stem}.weight_v", (out_channels, in_channels, kernel))

    add_wn("conv_pre.conv", 512, 80, 7)
    stage_channels = (256, 128, 64, 32)
    in_channels = 512
    for stage, (channels, rate, kernel) in enumerate(zip(stage_channels, (8, 5, 4, 2), (16, 10, 8, 4))):
        add_wn(f"ups.{stage}.conv.conv", channels * rate, in_channels, kernel)
        for kernel_index, res_kernel in enumerate((3, 7, 11)):
            block = stage * 3 + kernel_index
            for family in ("convs1", "convs2"):
                for layer in range(3):
                    add_wn(f"resblocks.{block}.{family}.{layer}.conv", channels, channels, res_kernel)
        in_channels = channels
    add_wn("conv_post.conv", 1, 32, 7)
    assert len(spec) == 234
    return spec


EXPECTED = {"conan": _expected_conan(), "emformer": _expected_emformer(), "hifigan": _expected_hifigan()}


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required sibling config is missing: {path}")
    try:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"cannot parse config {path}: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    return parsed


def _validate_configs(configs: Mapping[str, Mapping[str, Any]]) -> None:
    required = {
        "conan": {
            "audio_num_mel_bins": 80, "audio_sample_rate": 16000, "fft_size": 1024, "hop_size": 320,
            "fmin": 80, "fmax": 7600, "mel_vmin": -6, "mel_vmax": 1.5, "loud_norm": False,
            "hidden_size": 256, "kernel_size": 3, "nVQ": 512, "num_heads": 2,
            "predictor_kernel": 5, "predictor_layers": 5, "dec_kernel_size": 5, "dec_layers": 4,
            "dec_post_net_kernel": 3, "layers_in_block": 2, "enc_dec_norm": "ln", "style": True,
            "f0_gen": "orig", "decoder_type": "conv", "silent_token": 57,
        },
        "emformer": {
            "audio_num_mel_bins": 80, "emformer_input_dim": 80, "emformer_output_dim": 100,
            "emformer_layers": 6, "chunk_size": 80, "right_context": 2,
        },
        "hifigan": {
            "audio_num_mel_bins": 80, "audio_sample_rate": 16000, "fft_size": 1024, "win_size": 1024,
            "hop_size": 320, "fmin": 80, "fmax": 7600, "mel_vmin": -6, "mel_vmax": 1.5,
            "loud_norm": False, "upsample": "shuffle", "upsample_initial_channel": 512,
            "upsample_rates": [8, 5, 4, 2], "upsample_kernel_sizes": [16, 10, 8, 4],
            "resblock": "1", "resblock_kernel_sizes": [3, 7, 11],
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        },
    }
    for name, values in required.items():
        for key, expected in values.items():
            actual = configs[name].get(key)
            if actual != expected:
                raise ValueError(f"unsupported {name} config {key}: expected {expected!r}, got {actual!r}")


def _load_states(paths: Mapping[str, Path]) -> dict[str, Mapping[str, object]]:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("checkpoint conversion requires the root PyTorch environment") from error
    states: dict[str, Mapping[str, object]] = {}
    payload_keys = {"conan": "model", "emformer": "model", "hifigan": "model_gen"}
    for name in MODEL_NAMES:
        path = paths[name]
        if not path.is_file():
            raise ValueError(f"checkpoint is missing: {path}")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            state = checkpoint["state_dict"][payload_keys[name]]
        except (OSError, KeyError, TypeError, RuntimeError) as error:
            raise ValueError(f"cannot load expected payload from {path}: {error}") from error
        if not isinstance(state, Mapping):
            raise ValueError(f"checkpoint payload is not a mapping: {path}")
        keys = list(state.keys())
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate inference keys in {path}")
        states[name] = state
    return states


def _validate_state(name: str, state: Mapping[str, object]) -> None:
    expected = EXPECTED[name]
    actual_keys = set(state)
    if actual_keys != set(expected):
        missing = sorted(set(expected) - actual_keys)
        extra = sorted(actual_keys - set(expected))
        raise ValueError(f"{name} inference inventory mismatch: missing={missing}, unexpected={extra}")
    for key, shape in expected.items():
        tensor = state[key]
        if getattr(tensor, "dtype", None).__str__() != "torch.float32":
            raise ValueError(f"unsupported dtype for {name}:{key}: {getattr(tensor, 'dtype', None)}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"wrong shape for {name}:{key}: expected {shape}, got {tuple(tensor.shape)}")
        array = tensor.detach().cpu().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"non-finite value in {name}:{key}")


def _fold_weight_norm(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    norm = np.sqrt(np.sum(v * v, axis=tuple(range(1, v.ndim)), keepdims=True))
    if np.any(norm == 0):
        raise ValueError("cannot fold weight normalization with a zero norm")
    return np.asarray(g * v / norm, dtype=np.float32)


def _record(target: dict[str, np.ndarray], records: list[dict[str, object]], key: str, array: np.ndarray, sources: list[str], transform: str) -> None:
    if key in target:
        raise ValueError(f"duplicate converted target key: {key}")
    array = np.ascontiguousarray(array)
    if array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError(f"invalid converted tensor: {key}")
    target[key] = array
    records.append({
        "source_keys": sources,
        "target_key": key,
        "shape": list(array.shape),
        "dtype": array.dtype.name,
        "sha256": sha256_array(array),
        "transform": transform,
    })


def _convert_state(name: str, state: Mapping[str, object]) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    arrays: dict[str, np.ndarray] = {}
    records: list[dict[str, object]] = []
    consumed: set[str] = set()
    ignored = CONAN_IGNORED if name == "conan" else set()
    consumed.update(ignored)

    for key in sorted(state):
        if key in consumed:
            continue
        if key.endswith(".weight_g"):
            stem = key[:-9]
            v_key = f"{stem}.weight_v"
            if v_key not in state:
                raise ValueError(f"weight normalization pair is incomplete: {key}")
            g = state[key].detach().cpu().numpy()
            v = state[v_key].detach().cpu().numpy()
            folded = _fold_weight_norm(g, v).transpose(0, 2, 1)
            _record(arrays, records, f"{stem}.weight", folded, [key, v_key], "fold_weight_norm+conv1d_out_in_kernel_to_out_kernel_in")
            consumed.update((key, v_key))
            continue
        if key.endswith(".weight_v"):
            if key not in consumed:
                raise ValueError(f"weight normalization pair is incomplete: {key}")
            continue
        if name == "conan" and (key.endswith(".multihead_attn.in_proj_weight") or key.endswith(".multihead_attn.in_proj_bias")):
            array = state[key].detach().cpu().numpy()
            stem, field = key.rsplit(".in_proj_", 1)
            chunks = np.split(array, 3, axis=0)
            for projection, chunk in zip(("q_proj", "k_proj", "v_proj"), chunks):
                _record(arrays, records, f"{stem}.{projection}.{field}", chunk, [key], f"split_qkv_{projection[0]}")
            consumed.add(key)
            continue
        array = state[key].detach().cpu().numpy()
        transform = "identity"
        if array.ndim == 3 and key.endswith(".weight"):
            array = array.transpose(0, 2, 1)
            transform = "conv1d_out_in_kernel_to_out_kernel_in"
        _record(arrays, records, key, array, [key], transform)
        consumed.add(key)

    if consumed != set(state):
        raise ValueError(f"unconverted {name} keys: {sorted(set(state) - consumed)}")
    expected_count = {"conan": 253, "emformer": 98, "hifigan": 156}[name]
    if len(arrays) != expected_count:
        raise ValueError(f"wrong {name} target inventory: expected {expected_count}, got {len(arrays)}")
    return arrays, sorted(records, key=lambda item: str(item["target_key"]))


def _write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for key in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, arrays[key], allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())


def _bundle_id(source_hashes: Mapping[str, str], config_hashes: Mapping[str, str]) -> str:
    import hashlib

    components = [str(SCHEMA_VERSION).encode("utf-8"), canonical_json(ARCHITECTURE)]
    components.extend(source_hashes[name].encode("ascii") for name in MODEL_NAMES)
    components.extend(config_hashes[name].encode("ascii") for name in MODEL_NAMES)
    return hashlib.sha256(b"\0".join(components)).hexdigest()


def convert_bundle(conan_checkpoint: Path, emformer_checkpoint: Path, hifigan_checkpoint: Path, output_dir: Path) -> Path:
    paths = {
        "conan": Path(conan_checkpoint).resolve(),
        "emformer": Path(emformer_checkpoint).resolve(),
        "hifigan": Path(hifigan_checkpoint).resolve(),
    }
    configs_paths = {name: path.parent / "config.yaml" for name, path in paths.items()}
    configs = {name: _load_config(configs_paths[name]) for name in MODEL_NAMES}
    _validate_configs(configs)
    states = _load_states(paths)
    for name in MODEL_NAMES:
        _validate_state(name, states[name])
    converted = {name: _convert_state(name, states[name]) for name in MODEL_NAMES}

    source_hashes = {name: sha256_file(paths[name]) for name in MODEL_NAMES}
    config_hashes = {name: sha256_file(configs_paths[name]) for name in MODEL_NAMES}
    bundle_id = _bundle_id(source_hashes, config_hashes)
    output_dir = Path(output_dir).resolve()
    generations = output_dir / "generations"
    generation = generations / bundle_id
    temporary = generations / f"{bundle_id}.tmp"
    generations.mkdir(parents=True, exist_ok=True)
    if temporary.exists():
        shutil.rmtree(temporary)

    manifest: dict[str, object]
    try:
        if generation.exists():
            manifest = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
            verify_generation(generation, manifest)
        else:
            temporary.mkdir()
            output_meta: dict[str, dict[str, object]] = {}
            tensor_meta: dict[str, list[dict[str, object]]] = {}
            for name in MODEL_NAMES:
                arrays, records = converted[name]
                npz_path = temporary / f"{name}.npz"
                _write_npz(npz_path, arrays)
                output_meta[name] = {"file": npz_path.name, "sha256": sha256_file(npz_path)}
                tensor_meta[name] = records
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "bundle_id": bundle_id,
                "converter_version": CONVERTER_VERSION,
                "mlx_version": MLX_VERSION,
                "architecture": ARCHITECTURE,
                "sources": {name: {"path": str(paths[name]), "sha256": source_hashes[name], "payload": "state_dict.model_gen" if name == "hifigan" else "state_dict.model", "tensor_count": len(states[name])} for name in MODEL_NAMES},
                "configs": {name: {"path": str(configs_paths[name]), "sha256": config_hashes[name], "contents": configs[name]} for name in MODEL_NAMES},
                "outputs": output_meta,
                "tensors": tensor_meta,
                "ignored": {"conan": sorted(CONAN_IGNORED), "emformer": [], "hifigan": []},
            }
            (temporary / "manifest.json").write_bytes(canonical_json(manifest) + b"\n")
            verify_generation(temporary, manifest)
            temporary.rename(generation)
        if os.environ.get("CONAN_MLX_FAIL_BEFORE_POINTER") == "1":
            raise RuntimeError("injected failure before CURRENT replacement")
        current_tmp = output_dir / "CURRENT.tmp"
        current_tmp.write_text(bundle_id + "\n", encoding="utf-8")
        os.replace(current_tmp, output_dir / "CURRENT")
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        current_tmp = output_dir / "CURRENT.tmp"
        if current_tmp.exists():
            current_tmp.unlink()
        raise

    print(f"bundle_id={bundle_id}")
    print("conan: source=271 ignored=18 target=253 wn_folds=8 attention_splits=2")
    print("emformer: source=98 ignored=0 target=98")
    print("hifigan: source=234 ignored=0 target=156 wn_folds=78")
    return generation
