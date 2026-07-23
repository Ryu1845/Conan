from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.signal import correlate, correlation_lags


def rel_l2(mlx_value: np.ndarray, pytorch_value: np.ndarray) -> float:
    difference = np.asarray(mlx_value, dtype=np.float64) - np.asarray(pytorch_value, dtype=np.float64)
    denominator = max(float(np.linalg.norm(np.asarray(pytorch_value, dtype=np.float64))), 1e-12)
    return float(np.linalg.norm(difference)) / denominator


def cosine(mlx_value: np.ndarray, pytorch_value: np.ndarray) -> float:
    mlx_flat = np.asarray(mlx_value, dtype=np.float64).reshape(-1)
    pytorch_flat = np.asarray(pytorch_value, dtype=np.float64).reshape(-1)
    denominator = max(float(np.linalg.norm(mlx_flat) * np.linalg.norm(pytorch_flat)), 1e-12)
    return float(np.dot(mlx_flat, pytorch_flat)) / denominator


def snr_db(mlx_value: np.ndarray, pytorch_value: np.ndarray) -> float:
    reference_norm = max(float(np.linalg.norm(np.asarray(pytorch_value, dtype=np.float64))), 1e-12)
    error_norm = max(float(np.linalg.norm(np.asarray(mlx_value, dtype=np.float64) - np.asarray(pytorch_value, dtype=np.float64))), 1e-12)
    return 20.0 * math.log10(reference_norm / error_norm)


def lag(mlx_value: np.ndarray, pytorch_value: np.ndarray) -> int:
    mlx_flat = np.asarray(mlx_value, dtype=np.float64).reshape(-1)
    pytorch_flat = np.asarray(pytorch_value, dtype=np.float64).reshape(-1)
    values = correlate(mlx_flat, pytorch_flat, mode="full", method="fft")
    lags = correlation_lags(mlx_flat.size, pytorch_flat.size, mode="full")
    maximum = float(np.max(values))
    candidates = lags[np.isclose(values, maximum, rtol=0.0, atol=1e-12)]
    if candidates.size == 0:
        raise RuntimeError("correlation produced no maximum candidate")
    return int(sorted((int(value) for value in candidates), key=lambda value: (abs(value), value))[0])


def percentiles(samples: Sequence[float]) -> tuple[float, float]:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("benchmark samples must be a nonempty finite sequence")
    p50, p95 = np.percentile(values, [50, 95], method="linear")
    return float(p50), float(p95)


def rtf(wall_seconds: float, source_sample_count: int) -> float:
    if wall_seconds < 0 or source_sample_count <= 0:
        raise ValueError("RTF inputs must be positive")
    return float(wall_seconds) / (float(source_sample_count) / 16000.0)


def p50_ratio(mlx_p50: float, pytorch_p50: float) -> float:
    if mlx_p50 < 0 or pytorch_p50 <= 0:
        raise ValueError("p50 ratio inputs must be positive")
    return float(mlx_p50) / float(pytorch_p50)
