from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .audio import wav_to_mel
from .bundle import resolve_generation
from .conan import MLXConan
from .emformer import EmformerState, MLXEmformer
from .hifigan import MLXHifiGAN
from .trace import CONAN_CAPTURE_FIELDS, InferenceTrace


class MLXStreamingVoiceConversion:
    tokens_per_chunk = 4

    def __init__(self, weights_dir: Path):
        if mx.device_count(mx.DeviceType.gpu) <= 0:
            raise RuntimeError("MLX CUDA inference requires at least one visible GPU")
        mx.set_default_device(mx.gpu)
        probe = mx.ones((1,), dtype=mx.float32) + 1
        mx.eval(probe)
        mx.synchronize(mx.gpu)
        if probe.item() != 2:
            raise RuntimeError("MLX CUDA device probe returned an invalid result")

        self.generation, self.manifest = resolve_generation(Path(weights_dir))
        architecture = self.manifest["architecture"]
        self.audio_architecture = dict(architecture["audio"])
        self.emformer = MLXEmformer(architecture["emformer"])
        self.emformer.load_weights(str(self.generation / "emformer.npz"), strict=True)
        self.emformer.eval()
        mx.eval(self.emformer.parameters())
        mx.clear_cache()
        self.conan = MLXConan(architecture["conan"])
        self.conan.load_weights(str(self.generation / "conan.npz"), strict=True)
        self.conan.eval()
        mx.eval(self.conan.parameters())
        mx.clear_cache()
        self.hifigan = MLXHifiGAN(architecture["hifigan"])
        self.hifigan.load_weights(str(self.generation / "hifigan.npz"), strict=True)
        self.hifigan.eval()
        mx.eval(self.hifigan.parameters())
        mx.clear_cache()
        warm = self.hifigan(mx.zeros((4, 80), dtype=mx.float32))
        mx.eval(warm)
        mx.synchronize(mx.gpu)

    @staticmethod
    def _state_arrays(state: EmformerState) -> list[mx.array]:
        return [value for layer in state for value in layer]

    @staticmethod
    def _to_numpy(value: mx.array) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(value))

    def _run(self, ref_wav: Path, src_wav: Path, *, collect_trace: bool) -> tuple[np.ndarray, np.ndarray, InferenceTrace | None]:
        _, ref_mel_np = wav_to_mel(Path(ref_wav), self.audio_architecture)
        _, src_mel_np = wav_to_mel(Path(src_wav), self.audio_architecture)
        if src_mel_np.shape[0] == 0:
            raise ValueError("source audio produced no mel frames")
        ref_mel = mx.array(ref_mel_np[None, ...], dtype=mx.float32)
        src_mel = mx.array(src_mel_np[None, ...], dtype=mx.float32)

        state: EmformerState | None = None
        content: mx.array | None = None
        mel_chunks: list[mx.array] = []
        waveform_chunks: list[mx.array] = []
        trace_logits: list[np.ndarray] = []
        trace_keys: list[tuple[np.ndarray, ...]] = []
        trace_values: list[tuple[np.ndarray, ...]] = []
        trace_past: list[tuple[np.ndarray, ...]] = []
        final_capture: dict[str, mx.array] | None = None
        position = 0
        total_frames = src_mel.shape[1]

        while position < total_frames:
            emit = min(4, total_frames - position)
            look = min(2, total_frames - (position + emit))
            real_length = emit + look
            chunk = src_mel[:, position : position + real_length]
            pad = 6 - real_length
            if pad:
                chunk = mx.concatenate([chunk, mx.repeat(chunk[:, -1:], pad, axis=1)], axis=1)
            logits, state = self.emformer(chunk, state)
            mx.eval(logits, *self._state_arrays(state))
            mx.synchronize(mx.gpu)

            new_codes = mx.argmax(logits[:, :emit], axis=-1).astype(mx.int32)
            content = new_codes if content is None else mx.concatenate([content, new_codes], axis=1)
            prefix_end = position + emit
            is_final = prefix_end == total_frames
            bucket_size = next(size for size in sorted({min(64, total_frames), total_frames}) if size >= prefix_end)
            content_padding = mx.full((1, bucket_size - content.shape[1]), 57, dtype=mx.int32)
            conan_content = mx.concatenate([content, content_padding], axis=1)
            conan_output = self.conan(conan_content, ref_mel, capture_intermediates=collect_trace and is_final)
            mel_bucket = conan_output["mel_out"][0]
            mx.eval(*conan_output.values())
            mx.synchronize(mx.gpu)
            mel_chunks.append(mel_bucket[position:prefix_end])
            position = prefix_end

            accumulated_mel = mx.concatenate(mel_chunks, axis=0)
            vocoder_padding = mx.zeros((bucket_size - position, 80), dtype=mx.float32)
            vocoder_input = mx.concatenate([accumulated_mel, vocoder_padding], axis=0)
            full_waveform = self.hifigan(vocoder_input)
            start_sample = (position - emit) * 320
            end_sample = position * 320
            waveform_chunk = full_waveform[start_sample:end_sample]
            mx.eval(accumulated_mel, vocoder_input, full_waveform, waveform_chunk)
            mx.synchronize(mx.gpu)
            if waveform_chunk.shape != (emit * 320,):
                raise RuntimeError(f"vocoder chunk accounting mismatch: expected {emit * 320}, got {waveform_chunk.shape}")
            waveform_chunks.append(waveform_chunk)

            if collect_trace:
                trace_logits.append(self._to_numpy(logits[:, :emit]))
                trace_keys.append(tuple(self._to_numpy(layer.key) for layer in state))
                trace_values.append(tuple(self._to_numpy(layer.value) for layer in state))
                trace_past.append(tuple(self._to_numpy(layer.past[0, 0]) for layer in state))
                if is_final:
                    final_capture = conan_output

        assert content is not None
        mel = mx.concatenate(mel_chunks, axis=0)
        waveform = mx.concatenate(waveform_chunks, axis=0)
        mx.eval(content, mel, waveform)
        mx.synchronize(mx.gpu)
        mel_np = self._to_numpy(mel).astype(np.float32, copy=False)
        waveform_np = self._to_numpy(waveform).astype(np.float32, copy=False)
        if mel_np.shape != (total_frames, 80) or waveform_np.shape != (total_frames * 320,):
            raise RuntimeError(f"final frame/sample accounting mismatch: mel={mel_np.shape}, waveform={waveform_np.shape}")
        if not np.isfinite(mel_np).all() or not np.isfinite(waveform_np).all():
            raise RuntimeError("inference produced non-finite output")

        trace = None
        if collect_trace:
            if final_capture is None:
                raise RuntimeError("trace collection did not capture final Conan outputs")
            capture = {field: self._to_numpy(final_capture[field]) for field in CONAN_CAPTURE_FIELDS}
            trace = InferenceTrace(
                emformer_logits=tuple(trace_logits),
                emformer_tokens=self._to_numpy(content),
                state_key=tuple(trace_keys),
                state_value=tuple(trace_values),
                state_past=tuple(trace_past),
                conan=capture,
                mel=mel_np,
                waveform=waveform_np,
            )
        return waveform_np, mel_np, trace

    def infer_once(self, ref_wav: Path, src_wav: Path) -> tuple[np.ndarray, np.ndarray]:
        waveform, mel, _ = self._run(ref_wav, src_wav, collect_trace=False)
        return waveform, mel

    def infer_trace(self, ref_wav: Path, src_wav: Path) -> InferenceTrace:
        _, _, trace = self._run(ref_wav, src_wav, collect_trace=True)
        assert trace is not None
        return trace

    def synchronize(self) -> None:
        mx.synchronize(mx.gpu)

    def device_info(self) -> dict[str, Any]:
        return dict(mx.device_info(mx.gpu))
