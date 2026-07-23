from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from mlx_conan.bundle import resolve_generation
from mlx_conan.metrics import percentiles, rtf
from scripts.export_pytorch_reference import _load_models, _wav_to_mel


@torch.inference_mode()
def _infer_once(conan, emformer, hifigan, ref_mel_np: np.ndarray, src_mel_np: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    ref_mel = torch.from_numpy(ref_mel_np).unsqueeze(0).to(device)
    src_mel = torch.from_numpy(src_mel_np).unsqueeze(0).to(device)
    state = None
    codes = []
    mel_chunks = []
    waveform_chunks = []
    previous_length = 0
    position = 0
    while position < src_mel.shape[1]:
        emit = min(4, src_mel.shape[1] - position)
        look = min(2, src_mel.shape[1] - (position + emit))
        chunk = src_mel[:, position : position + emit + look]
        pad = 6 - chunk.shape[1]
        if pad:
            chunk = torch.cat([chunk, chunk[:, -1:].expand(1, pad, 80)], dim=1)
        encoded, _, state = emformer.emformer.infer(chunk, torch.tensor([6], dtype=torch.long, device=device), state)
        logits = emformer.proj(encoded)
        codes.append(logits[:, :emit].argmax(dim=-1).squeeze(0))
        content = torch.cat(codes).unsqueeze(0)
        output = conan(content=content, ref=ref_mel, infer=True, global_steps=200000)
        mel_prefix = output["mel_out"][0]
        mel_chunks.append(mel_prefix[previous_length:])
        previous_length = mel_prefix.shape[0]
        position += emit
        mel = torch.cat(mel_chunks)
        full_waveform = hifigan(mel.T.unsqueeze(0))[0, 0]
        waveform_chunks.append(full_waveform[(position - emit) * 320 : position * 320])
    mel = torch.cat(mel_chunks)
    waveform = torch.cat(waveform_chunks)
    return waveform.cpu().numpy(), mel.cpu().numpy()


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
    parser = argparse.ArgumentParser(description="Benchmark pinned PyTorch Conan inference.")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--ref-wav", type=Path, required=True)
    parser.add_argument("--src-wav", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.runs != 5:
        raise ValueError("the benchmark contract requires exactly five measured runs")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch benchmark requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, manifest = resolve_generation(args.weights_dir)
    device = torch.device("cuda")
    conan, emformer, hifigan = _load_models(manifest, device)
    audio = manifest["architecture"]["audio"]
    ref_mel = _wav_to_mel(args.ref_wav, audio)
    src_mel = _wav_to_mel(args.src_wav, audio)
    source_rate, source_wav = wavfile.read(args.src_wav)
    source_samples = int(round(source_wav.shape[0] * 16000 / source_rate))

    _infer_once(conan, emformer, hifigan, ref_mel, src_mel, device)
    torch.cuda.synchronize()
    samples = []
    for _ in range(args.runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        waveform, mel = _infer_once(conan, emformer, hifigan, ref_mel, src_mel, device)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    if waveform.shape != (mel.shape[0] * 320,) or not np.isfinite(waveform).all():
        raise RuntimeError("benchmark inference output is invalid")
    p50, p95 = percentiles(samples)
    report = {
        "schema_version": 1,
        "backend": "pytorch",
        "bundle_id": manifest["bundle_id"],
        "runs": args.runs,
        "warmups": 1,
        "samples_seconds": samples,
        "p50_seconds": p50,
        "p95_seconds": p95,
        "p50_rtf": rtf(p50, source_samples),
        "p95_rtf": rtf(p95, source_samples),
        "source_samples": source_samples,
        "source_duration_seconds": source_samples / 16000.0,
        "src_wav_sha256": hashlib.sha256(args.src_wav.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "driver_version": _driver_version(),
        "framework_version": torch.__version__,
        "framework_cuda_version": torch.version.cuda,
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
