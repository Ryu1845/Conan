from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TRACE_SCHEMA_VERSION = 1
CONAN_CAPTURE_FIELDS = (
    "content_embed_proj",
    "style_embed",
    "prosody_vq",
    "prosody_aligned",
    "uv_pred",
    "pitch_coarse",
    "decoder_inp",
    "mel_out",
    "f0",
    "uv",
)


def _array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def describe_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, dict[str, object]]:
    return {
        key: {"shape": list(value.shape), "dtype": value.dtype.name, "sha256": _array_hash(value)}
        for key, value in sorted(arrays.items())
    }


def write_array_bundle(
    npz_path: Path,
    json_path: Path,
    arrays: Mapping[str, np.ndarray],
    *,
    metadata: Mapping[str, object] | None = None,
) -> None:
    normalized: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        if key in normalized:
            raise ValueError(f"duplicate array key: {key}")
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject or not np.isfinite(array).all():
            raise ValueError(f"invalid trace array: {key}")
        normalized[key] = array
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **{key: normalized[key] for key in sorted(normalized)})
    document = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "npz_file": npz_path.name,
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "arrays": describe_arrays(normalized),
        "metadata": dict(metadata or {}),
    }
    json_path.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def read_array_bundle(npz_path: Path, json_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    try:
        document = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read trace metadata {json_path}: {error}") from error
    if not isinstance(document, dict) or document.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise ValueError(f"unsupported trace schema: {json_path}")
    if document.get("npz_file") != npz_path.name:
        raise ValueError("trace NPZ filename mismatch")
    if hashlib.sha256(npz_path.read_bytes()).hexdigest() != document.get("npz_sha256"):
        raise ValueError("trace NPZ hash mismatch")
    specifications = document.get("arrays")
    if not isinstance(specifications, dict):
        raise ValueError("trace metadata has no array inventory")
    arrays: dict[str, np.ndarray] = {}
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            if set(archive.files) != set(specifications):
                raise ValueError("trace array inventory mismatch")
            for key in sorted(archive.files):
                value = np.ascontiguousarray(archive[key])
                specification = specifications[key]
                if list(value.shape) != specification.get("shape") or value.dtype.name != specification.get("dtype"):
                    raise ValueError(f"trace array schema mismatch: {key}")
                if not np.isfinite(value).all() or _array_hash(value) != specification.get("sha256"):
                    raise ValueError(f"trace array hash/value mismatch: {key}")
                arrays[key] = value
    except OSError as error:
        raise ValueError(f"cannot read trace NPZ {npz_path}: {error}") from error
    return arrays, document


@dataclass(frozen=True)
class InferenceTrace:
    emformer_logits: tuple[np.ndarray, ...]
    emformer_tokens: np.ndarray
    state_key: tuple[tuple[np.ndarray, ...], ...]
    state_value: tuple[tuple[np.ndarray, ...], ...]
    state_past: tuple[tuple[np.ndarray, ...], ...]
    conan: Mapping[str, np.ndarray]
    mel: np.ndarray
    waveform: np.ndarray

    def __post_init__(self) -> None:
        chunks = len(self.emformer_logits)
        if chunks == 0 or len(self.state_key) != chunks or len(self.state_value) != chunks or len(self.state_past) != chunks:
            raise ValueError("trace chunk inventories disagree")
        for chunk in range(chunks):
            if len(self.state_key[chunk]) != 6 or len(self.state_value[chunk]) != 6 or len(self.state_past[chunk]) != 6:
                raise ValueError(f"trace chunk {chunk} does not contain six Emformer layer states")
        if self.emformer_tokens.ndim != 2 or self.emformer_tokens.shape[0] != 1:
            raise ValueError("trace tokens must have shape [1,T]")
        if set(self.conan) != set(CONAN_CAPTURE_FIELDS):
            raise ValueError(f"Conan capture inventory mismatch: {sorted(self.conan)}")
        if self.mel.ndim != 2 or self.mel.shape[1] != 80:
            raise ValueError("trace mel must have shape [T,80]")
        if self.waveform.shape != (self.mel.shape[0] * 320,):
            raise ValueError("trace waveform length must equal 320 times mel frames")

    def to_arrays(self, prefix: str = "trace") -> dict[str, np.ndarray]:
        arrays = {
            f"{prefix}.emformer_tokens": np.ascontiguousarray(self.emformer_tokens),
            f"{prefix}.mel": np.ascontiguousarray(self.mel),
            f"{prefix}.waveform": np.ascontiguousarray(self.waveform),
        }
        for chunk, logits in enumerate(self.emformer_logits):
            arrays[f"{prefix}.emformer_logits.{chunk:04d}"] = np.ascontiguousarray(logits)
            for layer in range(6):
                arrays[f"{prefix}.state_key.{chunk:04d}.{layer}"] = np.ascontiguousarray(self.state_key[chunk][layer])
                arrays[f"{prefix}.state_value.{chunk:04d}.{layer}"] = np.ascontiguousarray(self.state_value[chunk][layer])
                arrays[f"{prefix}.state_past.{chunk:04d}.{layer}"] = np.ascontiguousarray(self.state_past[chunk][layer])
        for field in CONAN_CAPTURE_FIELDS:
            arrays[f"{prefix}.conan.{field}"] = np.ascontiguousarray(self.conan[field])
        return arrays

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray], prefix: str = "trace") -> "InferenceTrace":
        logits_keys = sorted(key for key in arrays if key.startswith(f"{prefix}.emformer_logits."))
        chunk_count = len(logits_keys)
        logits = tuple(arrays[f"{prefix}.emformer_logits.{chunk:04d}"] for chunk in range(chunk_count))
        state_key = tuple(tuple(arrays[f"{prefix}.state_key.{chunk:04d}.{layer}"] for layer in range(6)) for chunk in range(chunk_count))
        state_value = tuple(tuple(arrays[f"{prefix}.state_value.{chunk:04d}.{layer}"] for layer in range(6)) for chunk in range(chunk_count))
        state_past = tuple(tuple(arrays[f"{prefix}.state_past.{chunk:04d}.{layer}"] for layer in range(6)) for chunk in range(chunk_count))
        conan = {field: arrays[f"{prefix}.conan.{field}"] for field in CONAN_CAPTURE_FIELDS}
        return cls(
            emformer_logits=logits,
            emformer_tokens=arrays[f"{prefix}.emformer_tokens"],
            state_key=state_key,
            state_value=state_value,
            state_past=state_past,
            conan=conan,
            mel=arrays[f"{prefix}.mel"],
            waveform=arrays[f"{prefix}.waveform"],
        )

    def save(self, npz_path: Path, json_path: Path, *, metadata: Mapping[str, object] | None = None) -> None:
        write_array_bundle(npz_path, json_path, self.to_arrays(), metadata=metadata)

    @classmethod
    def load(cls, npz_path: Path, json_path: Path) -> tuple["InferenceTrace", dict[str, Any]]:
        arrays, document = read_array_bundle(npz_path, json_path)
        return cls.from_arrays(arrays), document
