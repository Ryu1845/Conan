from __future__ import annotations

from pathlib import Path

import numpy as np
import soxr
from scipy import fft, signal
from scipy.io import wavfile


def load_audio(path: Path, sample_rate: int = 16000) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"audio input is missing: {path}")
    try:
        source_rate, raw = wavfile.read(path)
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot decode audio input {path}: {error}") from error
    if np.issubdtype(raw.dtype, np.signedinteger):
        waveform = raw.astype(np.float32) / float(max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max))
    elif raw.dtype == np.uint8:
        waveform = (raw.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(raw.dtype, np.floating):
        waveform = raw.astype(np.float32)
    else:
        raise ValueError(f"unsupported WAV dtype for {path}: {raw.dtype}")
    if waveform.ndim == 2:
        waveform = np.mean(waveform, axis=1, dtype=np.float32)
    if source_rate != sample_rate:
        waveform = soxr.resample(waveform, source_rate, sample_rate, quality="HQ")
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError(f"audio input is empty or non-finite: {path}")
    return waveform


def _hz_to_mel(frequency: np.ndarray) -> np.ndarray:
    frequency = np.asarray(frequency, dtype=np.float64)
    mels = frequency / (200.0 / 3.0)
    logarithmic = frequency >= 1000.0
    mels[logarithmic] = 15.0 + np.log(frequency[logarithmic] / 1000.0) / (np.log(6.4) / 27.0)
    return mels


def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
    mels = np.asarray(mels, dtype=np.float64)
    frequencies = (200.0 / 3.0) * mels
    logarithmic = mels >= 15.0
    frequencies[logarithmic] = 1000.0 * np.exp((np.log(6.4) / 27.0) * (mels[logarithmic] - 15.0))
    return frequencies


def _mel_basis(sample_rate: int, fft_size: int, mel_bins: int, fmin: float, fmax: float) -> np.ndarray:
    fft_frequencies = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
    mel_points = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], mel_bins + 2)
    mel_frequencies = _mel_to_hz(mel_points)
    differences = np.diff(mel_frequencies)
    ramps = np.subtract.outer(mel_frequencies, fft_frequencies)
    weights = np.zeros((mel_bins, 1 + fft_size // 2), dtype=np.float32)
    for index in range(mel_bins):
        lower = -ramps[index] / differences[index]
        upper = ramps[index + 2] / differences[index + 1]
        weights[index] = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_frequencies[2:] - mel_frequencies[:-2]))[:, None]
    return weights


def waveform_to_mel(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    fft_size: int = 1024,
    hop_size: int = 320,
    win_size: int = 1024,
    mel_bins: int = 80,
    fmin: float = 80.0,
    fmax: float = 7600.0,
    mel_vmin: float = -6.0,
    mel_vmax: float = 1.5,
) -> np.ndarray:
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("waveform must be a nonempty finite float32 vector")
    window = signal.get_window("hann", win_size, fftbins=True).astype(np.float32)
    if win_size < fft_size:
        left = (fft_size - win_size) // 2
        window = np.pad(window, (left, fft_size - win_size - left))
    elif win_size != fft_size:
        raise ValueError("win_size cannot exceed fft_size")
    padded = np.pad(waveform, (fft_size // 2, fft_size // 2), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, fft_size)[::hop_size]
    spectrum = fft.rfft(frames * window[None, :], n=fft_size, axis=-1).T
    magnitude = np.abs(spectrum)
    mel_basis = _mel_basis(sample_rate, fft_size, mel_bins, fmin, fmax)
    mel = np.log10(np.maximum(1e-6, mel_basis @ magnitude)).T
    mel = np.ascontiguousarray(np.clip(mel, mel_vmin, mel_vmax), dtype=np.float32)
    if mel.ndim != 2 or mel.shape[0] == 0 or mel.shape[1] != mel_bins or not np.isfinite(mel).all():
        raise ValueError("frontend produced an invalid mel spectrogram")
    return mel


def wav_to_mel(path: Path, architecture: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    sample_rate = int(architecture["sample_rate"])
    waveform = load_audio(path, sample_rate)
    mel = waveform_to_mel(
        waveform,
        sample_rate=sample_rate,
        fft_size=int(architecture["fft_size"]),
        hop_size=int(architecture["hop_size"]),
        win_size=int(architecture["win_size"]),
        mel_bins=int(architecture["mel_bins"]),
        fmin=float(architecture["fmin"]),
        fmax=float(architecture["fmax"]),
        mel_vmin=float(architecture["mel_vmin"]),
        mel_vmax=float(architecture["mel_vmax"]),
    )
    return waveform, mel


def save_wav_int16(path: Path, waveform: np.ndarray, sample_rate: int = 16000) -> None:
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("output waveform must be a nonempty finite vector")
    path = Path(path)
    wavfile.write(path, sample_rate, (waveform * 32767.0).astype(np.int16))
