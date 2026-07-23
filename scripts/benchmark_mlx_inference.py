from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from mlx_conan.audio import load_audio
from mlx_conan.metrics import p50_ratio, percentiles, rtf
from mlx_conan.pipeline import MLXStreamingVoiceConversion


def _driver_version() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Conan inference on MLX CUDA.")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--ref-wav", type=Path, required=True)
    parser.add_argument("--src-wav", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--pytorch-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.runs != 5:
        raise ValueError("the benchmark contract requires exactly five measured runs")
    try:
        pytorch_report = json.loads(args.pytorch_report.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read PyTorch benchmark report: {error}") from error
    if pytorch_report.get("schema_version") != 1 or pytorch_report.get("backend") != "pytorch":
        raise ValueError("invalid PyTorch benchmark report")

    source_samples = int(load_audio(args.src_wav, 16000).shape[0])
    engine = MLXStreamingVoiceConversion(args.weights_dir)
    if pytorch_report.get("bundle_id") != engine.manifest["bundle_id"]:
        raise ValueError("PyTorch benchmark bundle id does not match MLX bundle")
    source_hash = hashlib.sha256(args.src_wav.read_bytes()).hexdigest()
    if pytorch_report.get("src_wav_sha256") != source_hash:
        raise ValueError("PyTorch benchmark source WAV does not match")

    engine.infer_once(args.ref_wav, args.src_wav)
    engine.synchronize()
    samples = []
    for _ in range(args.runs):
        engine.synchronize()
        start = time.perf_counter()
        waveform, mel = engine.infer_once(args.ref_wav, args.src_wav)
        engine.synchronize()
        samples.append(time.perf_counter() - start)
    if waveform.shape != (mel.shape[0] * 320,) or not np.isfinite(waveform).all():
        raise RuntimeError("benchmark inference output is invalid")
    p50, p95 = percentiles(samples)
    ratio = p50_ratio(p50, float(pytorch_report["p50_seconds"]))
    report = {
        "schema_version": 1,
        "backend": "mlx-cuda",
        "bundle_id": engine.manifest["bundle_id"],
        "runs": args.runs,
        "warmups": 1,
        "samples_seconds": samples,
        "p50_seconds": p50,
        "p95_seconds": p95,
        "p50_rtf": rtf(p50, source_samples),
        "p95_rtf": rtf(p95, source_samples),
        "source_samples": source_samples,
        "source_duration_seconds": source_samples / 16000.0,
        "src_wav_sha256": source_hash,
        "pytorch_p50_seconds": pytorch_report["p50_seconds"],
        "mlx_to_pytorch_p50_ratio": ratio,
        "comparison": "slowdown" if ratio >= 1.0 else "speedup",
        "device": engine.device_info(),
        "driver_version": _driver_version(),
        "framework_version": importlib.metadata.version("mlx"),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.report)
    print(json.dumps(report, sort_keys=True))
    if report["p95_rtf"] >= 1.0:
        raise RuntimeError(f"MLX p95 RTF must be below 1.0, got {report['p95_rtf']}")


if __name__ == "__main__":
    main()
