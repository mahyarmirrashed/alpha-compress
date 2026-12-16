# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import hashlib
from dataclasses import dataclass
from typing import final, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Token that stands for "nothing before this". Bytes are tokens 0 to 255.
START_TOKEN = 256


@dataclass(frozen=True)
class TransformerConfig:
    context_length: int = 256
    d_model: int = 128
    head_count: int = 4
    layer_count: int = 2


@final
class _Attention(nn.Module):
    def __init__(self, d_model: int, head_count: int) -> None:
        super().__init__()
        self.head_count: int = head_count

        self.packed_projection: nn.Linear = nn.Linear(d_model, 3 * d_model)
        self.output_projection: nn.Linear = nn.Linear(d_model, d_model)

    @override
    def forward(self, x: Tensor) -> Tensor:
        batch_size, length, d_model = x.shape

        packed: Tensor = self.packed_projection(x)
        query, key, value = packed.chunk(3, dim=-1)

        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)

        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        merged = attended.transpose(1, 2).reshape(batch_size, length, d_model)

        output: Tensor = self.output_projection(merged)
        return output

    def _split_heads(self, x: Tensor) -> Tensor:
        batch_size, length, d_model = x.shape
        head_size = d_model // self.head_count
        heads = x.reshape(batch_size, length, self.head_count, head_size)
        return heads.transpose(1, 2)


@final
class _Block(nn.Module):
    def __init__(self, d_model: int, head_count: int) -> None:
        super().__init__()
        self.attention_norm: nn.LayerNorm = nn.LayerNorm(d_model)
        self.attention: _Attention = _Attention(d_model, head_count)
        self.feed_forward_norm: nn.LayerNorm = nn.LayerNorm(d_model)
        self.feed_forward_up: nn.Linear = nn.Linear(d_model, 4 * d_model)
        self.feed_forward_down: nn.Linear = nn.Linear(4 * d_model, d_model)

    @override
    def forward(self, x: Tensor) -> Tensor:
        normed_for_attention: Tensor = self.attention_norm(x)
        attended: Tensor = self.attention(normed_for_attention)
        x = x + attended

        normed_for_feed_forward: Tensor = self.feed_forward_norm(x)
        hidden: Tensor = self.feed_forward_up(normed_for_feed_forward)
        activated = F.gelu(hidden)
        fed_forward: Tensor = self.feed_forward_down(activated)
        return x + fed_forward


@final
class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config: TransformerConfig = config

        d_model = config.d_model
        self.token_embedding: nn.Embedding = nn.Embedding(START_TOKEN + 1, d_model)
        self.position_embedding: nn.Embedding = nn.Embedding(
            config.context_length, d_model
        )
        self.blocks: nn.ModuleList = nn.ModuleList(
            [_Block(d_model, config.head_count) for _ in range(config.layer_count)]
        )
        self.output_norm: nn.LayerNorm = nn.LayerNorm(d_model)
        self.output_projection: nn.Linear = nn.Linear(d_model, START_TOKEN)

    def digest(self) -> bytes:
        digest = hashlib.sha256()

        # The head count is in no tensor shape, so hash the config too
        digest.update(repr(self.config).encode())

        state = self.state_dict()
        for name in sorted(state):
            value = state[name].detach().cpu().contiguous()

            digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}|".encode())
            digest.update(value.numpy().tobytes())
        return digest.digest()

    @override
    def forward(self, tokens: Tensor) -> Tensor:
        """Maps (batch, length) tokens to (batch, length, 256) next-byte logits."""
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)

        token_vectors: Tensor = self.token_embedding(tokens)
        position_vectors: Tensor = self.position_embedding(positions)
        x = token_vectors + position_vectors

        for block in self.blocks:
            x = block(x)

        normed: Tensor = self.output_norm(x)
        logits: Tensor = self.output_projection(normed)
        return logits
