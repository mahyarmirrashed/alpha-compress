# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
from typing import final

import numpy as np
import numpy.typing as npt
import torch

from alphacompress.models.transformer import Transformer

Floats = npt.NDArray[np.float32]
Tokens = npt.NDArray[np.int64]


@final
class CachedForward:
    """The model's forward pass one token at a time, with NumPy.

    A one-token pass is about 100 tiny operations, and NumPy costs far less per
    operation than torch. Keys and values are kept between calls.
    """

    def __init__(self, model: Transformer) -> None:
        self.config = model.config

        # Weight matrices are transposed once, so each product is vector times matrix
        self.weights: dict[str, Floats] = {}
        for name, tensor in model.state_dict().items():
            array: Floats = tensor.detach().numpy().copy()
            is_matrix = array.ndim == 2 and "embedding" not in name
            self.weights[name] = np.ascontiguousarray(array.T) if is_matrix else array

        head_size = self.config.d_model // self.config.head_count
        shape = (
            self.config.layer_count,
            self.config.head_count,
            self.config.context_length,
            head_size,
        )
        self.keys: Floats = np.zeros(shape, dtype=np.float32)
        self.values: Floats = np.zeros(shape, dtype=np.float32)

        # The tokens whose keys and values are stored, and how many slots are in use
        self.tokens: Tokens = np.zeros(self.config.context_length, dtype=np.int64)
        self.length = 0

    def last_logits(self, tokens: Tokens) -> Floats:
        """Logits after the last of `tokens`, feeding only what is not stored yet."""
        # Keep the stored tokens that match the start of the new ones
        shared = self._shared_length(tokens)

        # The last token is always fed again, because its logits are the result
        first_position = min(shared, len(tokens) - 1)

        # One token at a time, so a hit and a rebuild match bit for bit
        for position in range(first_position, len(tokens) - 1):
            _ = self._feed(tokens, position)
        logits = self._feed(tokens, len(tokens) - 1)

        self.length = len(tokens)
        return logits

    def _feed(self, tokens: Tokens, position: int) -> Floats:
        weights = self.weights
        self.tokens[position] = tokens[position]
        d_model = self.config.d_model
        head_count = self.config.head_count
        head_size = d_model // head_count

        x = (
            weights["token_embedding.weight"][tokens[position]]
            + weights["position_embedding.weight"][position]
        )
        for layer in range(self.config.layer_count):
            block = f"blocks.{layer}."

            # Attention over every position so far, including this one
            packed = self._linear(
                self._layer_norm(x, block + "attention_norm"),
                block + "attention.packed_projection",
            )
            query = packed[:d_model].reshape(head_count, head_size)
            self.keys[layer][:, position] = packed[d_model : 2 * d_model].reshape(
                head_count, head_size
            )
            self.values[layer][:, position] = packed[2 * d_model :].reshape(
                head_count, head_size
            )
            keys = self.keys[layer][:, : position + 1]
            values = self.values[layer][:, : position + 1]
            scores = np.einsum("hd,hpd->hp", query, keys) / np.float32(
                np.sqrt(head_size)
            )
            scores = np.exp(scores - scores.max(axis=1, keepdims=True))
            scores /= scores.sum(axis=1, keepdims=True)
            attended = np.einsum("hp,hpd->hd", scores, values).reshape(d_model)
            x = x + self._linear(attended, block + "attention.output_projection")

            # Feed forward, with the exact gelu that torch uses (erf from torch)
            hidden = self._linear(
                self._layer_norm(x, block + "feed_forward_norm"),
                block + "feed_forward_up",
            )
            scaled = hidden * np.float32(1 / np.sqrt(2))
            erf: Floats = torch.erf(torch.from_numpy(scaled)).numpy()
            activated = hidden * (erf + 1) * 0.5
            x = x + self._linear(activated, block + "feed_forward_down")

        return self._linear(self._layer_norm(x, "output_norm"), "output_projection")

    def _layer_norm(self, x: Floats, name: str) -> Floats:
        centered = x - x.mean()
        scale = np.float32(1) / np.sqrt((centered * centered).mean() + np.float32(1e-5))
        return (
            centered * scale * self.weights[name + ".weight"]
            + self.weights[name + ".bias"]
        )

    def _linear(self, x: Floats, name: str) -> Floats:
        return x @ self.weights[name + ".weight"] + self.weights[name + ".bias"]

    def _shared_length(self, tokens: Tokens) -> int:
        comparable = min(self.length, len(tokens))
        different = np.nonzero(self.tokens[:comparable] != tokens[:comparable])[0]
        if len(different) == 0:
            return comparable
        return int(different[0])
