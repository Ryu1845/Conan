from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from mlx_conan.bundle import resolve_generation
from mlx_conan.metrics import cosine, lag, rel_l2, snr_db
from mlx_conan.pipeline import MLXStreamingVoiceConversion
from mlx_conan.trace import InferenceTrace, read_array_bundle


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _max_abs(actual: np.ndarray, expected: np.ndarray) -> float:
    if actual.shape != expected.shape:
        raise ValueError(f"parity shape mismatch: actual={actual.shape}, expected={expected.shape}")
    if actual.dtype.kind in "biu" or expected.dtype.kind in "biu":
        if not np.array_equal(actual, expected):
            raise ValueError("integer/bool parity mismatch")
        return 0.0
    return float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MLX CUDA inference against a pinned PyTorch reference.")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    arrays, reference_json = read_array_bundle(args.reference_dir / "reference.npz", args.reference_dir / "reference.json")
    expected = InferenceTrace.from_arrays(arrays)
    metadata = reference_json["metadata"]
    _, manifest = resolve_generation(args.weights_dir)
    if metadata["bundle_id"] != manifest["bundle_id"]:
        raise ValueError("reference bundle id does not match active MLX bundle")
    for name in ("conan", "emformer", "hifigan"):
        if metadata["sources"][name]["sha256"] != manifest["sources"][name]["sha256"]:
            raise ValueError(f"reference source hash mismatch: {name}")
        if metadata["configs"][name]["sha256"] != manifest["configs"][name]["sha256"]:
            raise ValueError(f"reference config hash mismatch: {name}")
    ref_wav = Path(metadata["ref_wav"]["path"])
    src_wav = Path(metadata["src_wav"]["path"])
    for key, path in (("ref_wav", ref_wav), ("src_wav", src_wav)):
        if not path.is_file() or _sha256(path) != metadata[key]["sha256"]:
            raise ValueError(f"recorded WAV hash mismatch: {path}")

    engine = MLXStreamingVoiceConversion(args.weights_dir)
    actual = engine.infer_trace(ref_wav, src_wav)
    if len(actual.emformer_logits) != len(expected.emformer_logits):
        raise ValueError("Emformer chunk count mismatch")
    logits_errors = []
    state_key_errors = []
    state_value_errors = []
    for chunk, (actual_logits, expected_logits) in enumerate(zip(actual.emformer_logits, expected.emformer_logits)):
        logits_errors.append(_max_abs(actual_logits, expected_logits))
        for layer in range(6):
            actual_past = int(actual.state_past[chunk][layer])
            expected_past = int(expected.state_past[chunk][layer])
            if actual_past != expected_past or actual_past != (chunk + 1) * 4:
                raise ValueError(f"Emformer past mismatch at chunk={chunk}, layer={layer}")
            active = min(50, actual_past)
            state_key_errors.append(_max_abs(actual.state_key[chunk][layer][-active:], expected.state_key[chunk][layer][-active:]))
            state_value_errors.append(_max_abs(actual.state_value[chunk][layer][-active:], expected.state_value[chunk][layer][-active:]))
    if not np.array_equal(actual.emformer_tokens, expected.emformer_tokens):
        raise ValueError("Emformer token ids differ")
    if max(logits_errors) > 2e-3 or max(state_key_errors) > 2e-3 or max(state_value_errors) > 2e-3:
        raise ValueError("Emformer numerical parity exceeded 2e-3")

    conan_errors = {field: _max_abs(actual.conan[field], expected.conan[field]) for field in expected.conan}
    if max(conan_errors.values()) > 5e-3:
        raise ValueError(f"Conan capture parity exceeded 5e-3: {conan_errors}")
    mel_mae = float(np.mean(np.abs(actual.mel.astype(np.float64) - expected.mel.astype(np.float64))))
    mel_rel_l2 = rel_l2(actual.mel, expected.mel)
    if mel_mae > 1e-4 or mel_rel_l2 > 1e-3:
        raise ValueError(f"mel parity failed: mae={mel_mae}, rel_l2={mel_rel_l2}")
    waveform_mae = float(np.mean(np.abs(actual.waveform.astype(np.float64) - expected.waveform.astype(np.float64))))
    waveform_cosine = cosine(actual.waveform, expected.waveform)
    waveform_snr = snr_db(actual.waveform, expected.waveform)
    waveform_lag = lag(actual.waveform, expected.waveform)
    if actual.waveform.shape != (actual.mel.shape[0] * 320,) or not np.isfinite(actual.waveform).all():
        raise ValueError("MLX waveform accounting or finiteness failed")
    if waveform_lag != 0 or waveform_cosine < 0.9999 or waveform_snr < 40.0 or waveform_mae > 5e-4:
        raise ValueError(f"waveform parity failed: lag={waveform_lag}, cosine={waveform_cosine}, snr={waveform_snr}, mae={waveform_mae}")

    report = {
        "schema_version": 1,
        "bundle_id": manifest["bundle_id"],
        "chunks": len(actual.emformer_logits),
        "frames": int(actual.mel.shape[0]),
        "samples": int(actual.waveform.shape[0]),
        "emformer": {
            "logits_max_abs": max(logits_errors),
            "state_key_max_abs": max(state_key_errors),
            "state_value_max_abs": max(state_value_errors),
            "tokens_exact": True,
            "past": [int(chunk[0]) for chunk in actual.state_past],
        },
        "conan_max_abs": conan_errors,
        "mel": {"mae": mel_mae, "rel_l2": mel_rel_l2},
        "waveform": {"mae": waveform_mae, "cosine": waveform_cosine, "snr_db": waveform_snr, "lag": waveform_lag},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
