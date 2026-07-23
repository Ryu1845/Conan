from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from mlx_conan.audio import save_wav_int16
from mlx_conan.pipeline import MLXStreamingVoiceConversion


def _wav_path(value: str) -> Path:
    path = Path(value)
    if path.suffix.lower() != ".wav":
        raise argparse.ArgumentTypeError(f"expected a .wav path, got {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Conan voice conversion on the MLX CUDA backend.")
    parser.add_argument("--weights-dir", type=Path, default=Path("checkpoints/mlx"))
    parser.add_argument("--ref-wav", type=_wav_path, required=True)
    parser.add_argument("--src-wav", type=_wav_path, required=True)
    parser.add_argument("--output", type=_wav_path, required=True)
    args = parser.parse_args()

    output = args.output
    temporary = output.with_name(f"{output.stem}.tmp.wav")
    try:
        for path in (args.ref_wav, args.src_wav):
            if not path.is_file():
                raise ValueError(f"input WAV is missing: {path}")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary.unlink(missing_ok=True)
        engine = MLXStreamingVoiceConversion(args.weights_dir)
        waveform, mel = engine.infer_once(args.ref_wav, args.src_wav)
        if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
            raise ValueError("inference returned an empty or non-finite waveform")
        if mel.ndim != 2 or mel.shape[0] == 0 or mel.shape[1] != 80 or not np.isfinite(mel).all():
            raise ValueError("inference returned an invalid mel spectrogram")
        if waveform.shape[0] != mel.shape[0] * 320:
            raise ValueError("inference waveform/mel accounting mismatch")
        save_wav_int16(temporary, waveform, 16000)
        sample_rate, written = wavfile.read(temporary)
        if sample_rate != 16000 or written.ndim != 1 or written.dtype != np.int16 or written.shape[0] != waveform.shape[0]:
            raise ValueError("temporary WAV validation failed")
        os.replace(temporary, output)
        return 0
    except Exception as error:
        temporary.unlink(missing_ok=True)
        print(f"Conan MLX inference failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
