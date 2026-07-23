from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn

from .layers import require_exact_architecture

EXPECTED_EMFORMER = {
    "input_dim": 80,
    "output_dim": 100,
    "layers": 6,
    "heads": 8,
    "ffn_dim": 2048,
    "segment_length": 4,
    "left_context": 50,
    "right_context": 2,
    "max_memory": 0,
    "dropout": 0.0,
    "activation": "relu",
}


class EmformerLayerState(NamedTuple):
    memory: mx.array
    key: mx.array
    value: mx.array
    past: mx.array


EmformerState = tuple[EmformerLayerState, EmformerLayerState, EmformerLayerState, EmformerLayerState, EmformerLayerState, EmformerLayerState]


class EmformerAttention(nn.Module):
    def __init__(self, dimensions: int, heads: int):
        super().__init__()
        self.emb_to_key_value = nn.Linear(dimensions, dimensions * 2)
        self.emb_to_query = nn.Linear(dimensions, dimensions)
        self.out_proj = nn.Linear(dimensions, dimensions)
        self._dimensions = dimensions
        self._heads = heads
        self._head_dim = dimensions // heads
        self._scale = self._head_dim ** -0.5

    def __call__(
        self,
        utterance: mx.array,
        right_context: mx.array,
        previous_key: mx.array,
        previous_value: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        batch = utterance.shape[0]
        query_input = mx.concatenate([right_context, utterance], axis=1)
        query = self.emb_to_query(query_input)
        current_kv = self.emb_to_key_value(query_input)
        current_key = current_kv[..., : self._dimensions]
        current_value = current_kv[..., self._dimensions :]
        key = mx.concatenate([current_key[:, :2], previous_key, current_key[:, 2:]], axis=1)
        value = mx.concatenate([current_value[:, :2], previous_value, current_value[:, 2:]], axis=1)

        query_length = query.shape[1]
        key_length = key.shape[1]
        query = mx.transpose(mx.reshape(query, (batch, query_length, self._heads, self._head_dim)), (0, 2, 1, 3))
        key_heads = mx.transpose(mx.reshape(key, (batch, key_length, self._heads, self._head_dim)), (0, 2, 1, 3))
        value_heads = mx.transpose(mx.reshape(value, (batch, key_length, self._heads, self._head_dim)), (0, 2, 1, 3))
        weights = (query * self._scale) @ mx.transpose(key_heads, (0, 1, 3, 2))
        probabilities = mx.softmax(weights.astype(mx.float32), axis=-1).astype(weights.dtype)
        output = probabilities @ value_heads
        output = mx.reshape(mx.transpose(output, (0, 2, 1, 3)), (batch, query_length, self._dimensions))
        return self.out_proj(output), current_key[:, 2:], current_value[:, 2:]




class EmformerLayer(nn.Module):
    def __init__(self, dimensions: int, heads: int, ffn: int, left_context: int):
        super().__init__()
        self.attention = EmformerAttention(dimensions, heads)
        self.pos_ff = [nn.LayerNorm(dimensions, eps=1e-5), nn.Linear(dimensions, ffn), None, None, nn.Linear(ffn, dimensions)]
        self.layer_norm_input = nn.LayerNorm(dimensions, eps=1e-5)
        self.layer_norm_output = nn.LayerNorm(dimensions, eps=1e-5)
        self._dimensions = dimensions
        self._left_context = left_context

    def initial_state(self) -> EmformerLayerState:
        return EmformerLayerState(
            memory=mx.zeros((0, 1, self._dimensions), dtype=mx.float32),
            key=mx.zeros((self._left_context, 1, self._dimensions), dtype=mx.float32),
            value=mx.zeros((self._left_context, 1, self._dimensions), dtype=mx.float32),
            past=mx.zeros((1, 1), dtype=mx.int32),
        )

    def __call__(self, utterance: mx.array, right_context: mx.array, state: EmformerLayerState) -> tuple[mx.array, mx.array, EmformerLayerState]:
        past = min(self._left_context, int(state.past[0, 0].item()))
        previous_key = mx.transpose(state.key[self._left_context - past :], (1, 0, 2))
        previous_value = mx.transpose(state.value[self._left_context - past :], (1, 0, 2))
        normalized = self.layer_norm_input(mx.concatenate([right_context, utterance], axis=1))
        normalized_right = normalized[:, : right_context.shape[1]]
        normalized_utterance = normalized[:, right_context.shape[1] :]
        attended, next_key, next_value = self.attention(normalized_utterance, normalized_right, previous_key, previous_value)
        residual = mx.concatenate([right_context, utterance], axis=1)
        output = attended + residual
        feed_forward = self.pos_ff[4](nn.relu(self.pos_ff[1](self.pos_ff[0](output))))
        output = self.layer_norm_output(output + feed_forward)
        next_right = output[:, : right_context.shape[1]]
        next_utterance = output[:, right_context.shape[1] :]
        packed_key = mx.concatenate([state.key, mx.transpose(next_key, (1, 0, 2))], axis=0)[-self._left_context :]
        packed_value = mx.concatenate([state.value, mx.transpose(next_value, (1, 0, 2))], axis=0)[-self._left_context :]
        next_state = EmformerLayerState(state.memory, packed_key, packed_value, state.past + mx.array([[4]], dtype=mx.int32))
        return next_utterance, next_right, next_state


class EmformerCore(nn.Module):
    def __init__(self, architecture: Mapping[str, object]):
        super().__init__()
        self.emformer_layers = [
            EmformerLayer(
                int(architecture["input_dim"]),
                int(architecture["heads"]),
                int(architecture["ffn_dim"]),
                int(architecture["left_context"]),
            )
            for _ in range(int(architecture["layers"]))
        ]


class MLXEmformer(nn.Module):
    def __init__(self, architecture: Mapping[str, object]):
        super().__init__()
        require_exact_architecture(architecture, EXPECTED_EMFORMER, "Emformer")
        self.emformer = EmformerCore(architecture)
        self.proj = nn.Linear(int(architecture["input_dim"]), int(architecture["output_dim"]))

    @staticmethod
    def _validate_state(state: EmformerState) -> None:
        if len(state) != 6:
            raise ValueError(f"Emformer state must contain six layers, got {len(state)}")
        for index, layer in enumerate(state):
            expected = ((0, 1, 80), (50, 1, 80), (50, 1, 80), (1, 1))
            actual = (layer.memory.shape, layer.key.shape, layer.value.shape, layer.past.shape)
            if actual != expected or layer.past.dtype != mx.int32:
                raise ValueError(f"invalid Emformer state at layer {index}: shapes={actual}, past_dtype={layer.past.dtype}")

    def initial_state(self) -> EmformerState:
        states = tuple(layer.initial_state() for layer in self.emformer.emformer_layers)
        return states  # type: ignore[return-value]

    def __call__(self, chunk: mx.array, state: EmformerState | None = None) -> tuple[mx.array, EmformerState]:
        if chunk.shape != (1, 6, 80) or chunk.dtype != mx.float32:
            raise ValueError(f"Emformer expects float32 [1,6,80], got shape={chunk.shape}, dtype={chunk.dtype}")
        if state is None:
            state = self.initial_state()
        self._validate_state(state)
        utterance = chunk[:, :4]
        right_context = chunk[:, 4:]
        output_states = []
        for layer, layer_state in zip(self.emformer.emformer_layers, state):
            utterance, right_context, next_state = layer(utterance, right_context, layer_state)
            output_states.append(next_state)
        logits = self.proj(utterance)
        if logits.shape != (1, 4, 100):
            raise RuntimeError(f"unexpected Emformer output shape: {logits.shape}")
        return logits, tuple(output_states)  # type: ignore[return-value]
