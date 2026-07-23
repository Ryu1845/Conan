from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA_VERSION = 1
MODEL_NAMES = ("conan", "emformer", "hifigan")


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def read_manifest(generation: Path) -> dict[str, Any]:
    manifest_path = generation / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read bundle manifest {manifest_path}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported manifest schema in {manifest_path}")
    return manifest


def resolve_generation(weights_dir: Path) -> tuple[Path, dict[str, Any]]:
    weights_dir = Path(weights_dir)
    current_path = weights_dir / "CURRENT"
    try:
        bundle_id = current_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"cannot read bundle pointer {current_path}: {error}") from error
    if len(bundle_id) != 64 or any(char not in "0123456789abcdef" for char in bundle_id):
        raise ValueError(f"invalid bundle id in {current_path}")
    generation = weights_dir / "generations" / bundle_id
    if not generation.is_dir():
        raise ValueError(f"active bundle generation is missing: {generation}")
    manifest = read_manifest(generation)
    if manifest.get("bundle_id") != bundle_id:
        raise ValueError("manifest bundle id does not match CURRENT")
    verify_generation(generation, manifest)
    return generation, manifest


def verify_npz(path: Path, tensors: list[Mapping[str, object]], expected_file_hash: str) -> None:
    if sha256_file(path) != expected_file_hash:
        raise ValueError(f"output hash mismatch: {path}")
    expected = {str(item["target_key"]): item for item in tensors}
    if len(expected) != len(tensors):
        raise ValueError(f"duplicate target keys in manifest for {path.name}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(expected):
                missing = sorted(set(expected) - set(archive.files))
                extra = sorted(set(archive.files) - set(expected))
                raise ValueError(f"NPZ inventory mismatch for {path.name}: missing={missing}, extra={extra}")
            for key in sorted(expected):
                array = archive[key]
                spec = expected[key]
                if list(array.shape) != spec["shape"]:
                    raise ValueError(f"shape mismatch for {path.name}:{key}")
                if array.dtype.name != spec["dtype"]:
                    raise ValueError(f"dtype mismatch for {path.name}:{key}")
                if not np.isfinite(array).all():
                    raise ValueError(f"non-finite tensor in {path.name}:{key}")
                if sha256_array(array) != spec["sha256"]:
                    raise ValueError(f"tensor hash mismatch for {path.name}:{key}")
    except OSError as error:
        raise ValueError(f"cannot read NPZ {path}: {error}") from error


def verify_generation(generation: Path, manifest: Mapping[str, Any]) -> None:
    sources = manifest.get("sources")
    outputs = manifest.get("outputs")
    tensors = manifest.get("tensors")
    configs = manifest.get("configs")
    architecture = manifest.get("architecture")
    if not all(isinstance(value, dict) for value in (sources, outputs, tensors, configs, architecture)):
        raise ValueError("manifest is missing bundle dictionaries")
    for name in MODEL_NAMES:
        if name not in sources or name not in outputs or name not in tensors or name not in configs:
            raise ValueError(f"manifest is missing {name} metadata")
        source_path = Path(sources[name]["path"])
        config_path = Path(configs[name]["path"])
        if not source_path.is_file() or sha256_file(source_path) != sources[name]["sha256"]:
            raise ValueError(f"source checkpoint hash mismatch: {source_path}")
        if not config_path.is_file() or sha256_file(config_path) != configs[name]["sha256"]:
            raise ValueError(f"source config hash mismatch: {config_path}")
        verify_npz(generation / outputs[name]["file"], tensors[name], outputs[name]["sha256"])
