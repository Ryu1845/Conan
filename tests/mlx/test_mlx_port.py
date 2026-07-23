from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path

import mlx_conan
import mlx.core as mx
import numpy as np

from mlx_conan.audio import wav_to_mel
from mlx_conan.bundle import read_manifest, verify_generation
from mlx_conan.conan import MLXConan
from mlx_conan.emformer import MLXEmformer
from mlx_conan.hifigan import MLXHifiGAN
from mlx_conan.layers import ExplicitConv1d, VectorQuantizer, grouped_mean_four, pitch_to_coarse, pixel_shuffle_1d
from mlx_conan.metrics import cosine, lag, rel_l2, snr_db
from mlx_conan.trace import InferenceTrace, read_array_bundle


class MLXPortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        reference_value = os.environ.get("CONAN_MLX_REFERENCE")
        if not reference_value:
            raise RuntimeError("CONAN_MLX_REFERENCE is required")
        cls.reference_dir = Path(reference_value)
        cls.arrays, cls.reference_json = read_array_bundle(cls.reference_dir / "reference.npz", cls.reference_dir / "reference.json")
        cls.metadata = cls.reference_json["metadata"]
        cls.trace = InferenceTrace.from_arrays(cls.arrays)
        cls.generation = Path(cls.metadata["generation"])
        cls.manifest = read_manifest(cls.generation)
        verify_generation(cls.generation, cls.manifest)
        if mx.device_count(mx.DeviceType.gpu) <= 0:
            raise RuntimeError("MLX CUDA tests require a visible GPU")
        mx.set_default_device(mx.gpu)

    def test_runtime_is_torch_free(self) -> None:
        self.assertIsNone(importlib.util.find_spec("torch"))
        self.assertIsNone(importlib.util.find_spec("torchaudio"))
        probe = mx.ones((1,), dtype=mx.float32) + 1
        mx.eval(probe)
        mx.synchronize(mx.gpu)
        self.assertEqual(probe.item(), 2)

    def test_conversion_inventory_and_transforms(self) -> None:
        expected = {"conan": (271, 253), "emformer": (98, 98), "hifigan": (234, 156)}
        for name, (source_count, target_count) in expected.items():
            self.assertEqual(self.manifest["sources"][name]["tensor_count"], source_count)
            self.assertEqual(len(self.manifest["tensors"][name]), target_count)
        self.assertEqual(len(self.manifest["ignored"]["conan"]), 18)
        self.assertIn("embed_positions._float_tensor", self.manifest["ignored"]["conan"])
        conan_records = self.manifest["tensors"]["conan"]
        folds = [record for record in conan_records if str(record["transform"]).startswith("fold_weight_norm")]
        self.assertEqual(len(folds), 8)
        self.assertEqual(sum(record["target_key"].endswith(".q_proj.weight") for record in conan_records), 2)
        with np.load(self.generation / "conan.npz", allow_pickle=False) as weights:
            np.testing.assert_array_equal(weights["align.layers.0.multihead_attn.q_proj.weight"], self.arrays["primitive.qkv.q_weight"])
            np.testing.assert_array_equal(weights["align.layers.0.multihead_attn.k_proj.weight"], self.arrays["primitive.qkv.k_weight"])
            np.testing.assert_array_equal(weights["align.layers.0.multihead_attn.v_proj.weight"], self.arrays["primitive.qkv.v_weight"])

    def test_centered_and_causal_convolution_dilation_five(self) -> None:
        source_weight = self.arrays["primitive.conv.weight_oik"]
        inputs = mx.array(self.arrays["primitive.conv.input_nlc"])
        for causal, expected_key in ((False, "primitive.conv.centered_d5"), (True, "primitive.conv.causal_d5")):
            layer = ExplicitConv1d(2, 3, 3, dilation=5, causal=causal)
            layer.weight = mx.array(source_weight.transpose(0, 2, 1))
            layer.bias = mx.array(self.arrays["primitive.conv.bias"])
            output = layer(inputs)
            mx.eval(output)
            np.testing.assert_allclose(np.asarray(output), self.arrays[expected_key], rtol=0, atol=1e-4)

    def test_shuffle_group_vq_and_pitch_primitives(self) -> None:
        for rate in (8, 5, 4, 2):
            output = pixel_shuffle_1d(mx.array(self.arrays[f"primitive.shuffle.{rate}.input"]), rate)
            mx.eval(output)
            np.testing.assert_array_equal(np.asarray(output), self.arrays[f"primitive.shuffle.{rate}.output"])
        grouped = grouped_mean_four(mx.array(self.arrays["primitive.group.input"]))
        mx.eval(grouped)
        np.testing.assert_allclose(np.asarray(grouped), self.arrays["primitive.group.output"], rtol=0, atol=1e-6)
        quantizer = VectorQuantizer(512, 256)
        quantizer.embedding = mx.array(self.arrays["primitive.vq.embedding"])
        quantized = quantizer(mx.array(self.arrays["primitive.vq.input"]))
        mx.eval(quantized)
        np.testing.assert_allclose(np.asarray(quantized), self.arrays["primitive.vq.output"], rtol=0, atol=1e-5)
        coarse = pitch_to_coarse(mx.array(self.arrays["primitive.pitch.input"]))
        mx.eval(coarse)
        np.testing.assert_array_equal(np.asarray(coarse), self.arrays["primitive.pitch.coarse"].astype(np.int32))

    def test_emformer_growth_reset_and_right_context(self) -> None:
        model = MLXEmformer(self.manifest["architecture"]["emformer"])
        model.load_weights(str(self.generation / "emformer.npz"), strict=True)
        inputs = self.arrays["primitive.emformer.inputs"]
        state = None
        for chunk in range(15):
            logits, state = model(mx.array(inputs[chunk]), state)
            mx.eval(logits, *[value for layer in state for value in layer])
            error = np.max(np.abs(np.asarray(logits) - self.arrays[f"primitive.emformer.logits.{chunk:04d}"]))
            self.assertLessEqual(error, 2e-3)
            for layer in range(6):
                self.assertEqual(int(state[layer].past.item()), (chunk + 1) * 4)
                self.assertEqual(min(50, int(state[layer].past.item())), min(50, (chunk + 1) * 4))
        reset_logits, _ = model(mx.array(inputs[0]), None)
        mx.eval(reset_logits)
        np.testing.assert_allclose(np.asarray(reset_logits), self.arrays["primitive.emformer.logits.0000"], rtol=0, atol=2e-3)
        changed = inputs[0].copy()
        changed[:, 4:] += 1.0
        changed_logits, _ = model(mx.array(changed), None)
        mx.eval(changed_logits)
        self.assertGreater(float(np.max(np.abs(np.asarray(changed_logits) - np.asarray(reset_logits)))), 1e-6)

    def test_conan_capture_parity(self) -> None:
        model = MLXConan(self.manifest["architecture"]["conan"])
        model.load_weights(str(self.generation / "conan.npz"), strict=True)
        output = model(mx.array(self.trace.emformer_tokens.astype(np.int32)), mx.array(self.arrays["audio.reference_mel"][None, ...]), capture_intermediates=True)
        mx.eval(*output.values())
        for key, expected in self.trace.conan.items():
            actual = np.asarray(output[key])
            tolerance = 0 if expected.dtype.kind in "biu" else 5e-3
            if tolerance == 0:
                np.testing.assert_array_equal(actual, expected)
            else:
                self.assertLessEqual(float(np.max(np.abs(actual - expected))), tolerance, key)

    def test_hifigan_parity_causality_and_accounting(self) -> None:
        model = MLXHifiGAN(self.manifest["architecture"]["hifigan"])
        model.load_weights(str(self.generation / "hifigan.npz"), strict=True)
        mel = self.arrays["primitive.hifigan.random_mel"]
        waveform = model(mx.array(mel))
        mx.eval(waveform)
        actual = np.asarray(waveform)
        expected = self.arrays["primitive.hifigan.random_waveform"]
        self.assertEqual(actual.shape, (320 * mel.shape[0],))
        self.assertTrue(np.isfinite(actual).all())
        self.assertEqual(lag(actual, expected), 0)
        self.assertGreaterEqual(cosine(actual, expected), 0.9999)
        self.assertGreaterEqual(snr_db(actual, expected), 40.0)
        self.assertLessEqual(float(np.mean(np.abs(actual - expected))), 5e-4)
        pivot = 8
        changed = mel.copy()
        changed[pivot:] += 0.25
        changed_waveform = model(mx.array(changed))
        mx.eval(changed_waveform)
        np.testing.assert_allclose(np.asarray(changed_waveform)[: pivot * 320], actual[: pivot * 320], rtol=0, atol=1e-4)
        prefix = model(mx.array(mel[:pivot]))
        mx.eval(prefix)
        np.testing.assert_allclose(np.asarray(prefix), actual[: pivot * 320], rtol=0, atol=1e-4)

    def test_frontend_and_full_trace_accounting(self) -> None:
        source = Path(self.metadata["src_wav"]["path"])
        _, mel = wav_to_mel(source, self.manifest["architecture"]["audio"])
        self.assertEqual(mel.shape, self.arrays["audio.source_mel"].shape)
        np.testing.assert_allclose(mel, self.arrays["audio.source_mel"], rtol=0, atol=1e-5)
        self.assertEqual(self.trace.mel.shape, (115, 80))
        self.assertEqual(self.trace.waveform.shape, (36800,))
        self.assertEqual(self.trace.waveform.shape[0], self.trace.mel.shape[0] * 320)
        self.assertLessEqual(rel_l2(self.trace.mel, self.trace.conan["mel_out"][0]), 1e-3)


if __name__ == "__main__":
    unittest.main()
