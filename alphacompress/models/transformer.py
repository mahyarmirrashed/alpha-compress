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


@dataclass
class KeyValueCache:
    """Keys and values of the tokens fed so far, one slot per position."""

    # Both have shape (layer_count, head_count, context_length, head_size)
    keys: Tensor
    values: Tensor

    # The tokens whose keys and values are stored, and how many slots are in use
    tokens: Tensor
    length: int = 0

    @staticmethod
    def empty(config: TransformerConfig) -> "KeyValueCache":
        head_size = config.d_model // config.head_count
        shape = (
            config.layer_count,
            config.head_count,
            config.context_length,
            head_size,
        )
        return KeyValueCache(
            keys=torch.zeros(shape),
            values=torch.zeros(shape),
            tokens=torch.zeros(config.context_length, dtype=torch.int64),
        )

    def shared_length(self, tokens: Tensor) -> int:
        """How many tokens at the start of `tokens` are already stored."""
        comparable = min(self.length, len(tokens))
        different = (self.tokens[:comparable] != tokens[:comparable]).nonzero()
        if len(different) == 0:
            return comparable
        return int(different[0].item())


@dataclass(frozen=True)
class _LayerCache:
    """One layer's keys and values, and the position being written."""

    keys: Tensor
    values: Tensor
    position: int


@final
class _Attention(nn.Module):
    def __init__(self, d_model: int, head_count: int) -> None:
        super().__init__()
        self.head_count: int = head_count

        self.packed_projection: nn.Linear = nn.Linear(d_model, 3 * d_model)
        self.output_projection: nn.Linear = nn.Linear(d_model, d_model)

    @override
    def forward(self, x: Tensor, cache: _LayerCache | None = None) -> Tensor:
        batch_size, length, d_model = x.shape

        packed: Tensor = self.packed_projection(x)
        query, key, value = packed.chunk(3, dim=-1)

        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)

        if cache is None:
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        else:
            # One new token: store its key and value, then see every position so far
            seen = cache.position + 1
            cache.keys[:, cache.position] = key[0, :, 0]
            cache.values[:, cache.position] = value[0, :, 0]
            attended = F.scaled_dot_product_attention(
                query, cache.keys[None, :, :seen], cache.values[None, :, :seen]
            )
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
    def forward(self, x: Tensor, cache: _LayerCache | None = None) -> Tensor:
        normed_for_attention: Tensor = self.attention_norm(x)
        attended: Tensor = self.attention(normed_for_attention, cache)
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
    def forward(
        self,
        tokens: Tensor,
        cache: KeyValueCache | None = None,
        position: int = 0,
    ) -> Tensor:
        """Maps (batch, length) tokens to (batch, length, 256) next-byte logits."""
        if cache is not None and tokens.shape != (1, 1):
            raise ValueError(
                f"a cache takes one token, got shape {tuple(tokens.shape)}"
            )

        length = tokens.shape[1]
        positions = torch.arange(position, position + length, device=tokens.device)

        token_vectors: Tensor = self.token_embedding(tokens)
        position_vectors: Tensor = self.position_embedding(positions)
        x = token_vectors + position_vectors

        for layer, block in enumerate(self.blocks):
            layer_cache = None
            if cache is not None:
                layer_cache = _LayerCache(
                    cache.keys[layer], cache.values[layer], position
                )
            x = block(x, layer_cache)

        normed: Tensor = self.output_norm(x)
        logits: Tensor = self.output_projection(normed)
        return logits

    def last_logits_with_cache(self, tokens: Tensor, cache: KeyValueCache) -> Tensor:
        """Logits after the last of `tokens`, feeding only what the cache lacks."""
        # Keep the cached tokens that match the start of the new ones
        shared = cache.shared_length(tokens)

        # The last token is always fed again, because its logits are the result
        first_position = min(shared, len(tokens) - 1)

        # One token at a time, so a cache hit and a rebuild match bit for bit
        for position in range(first_position, len(tokens) - 1):
            _ = self._feed(tokens, cache, position)
        logits = self._feed(tokens, cache, len(tokens) - 1)

        cache.length = len(tokens)
        last_logits: Tensor = logits[0, -1]
        return last_logits

    def _feed(self, tokens: Tensor, cache: KeyValueCache, position: int) -> Tensor:
        cache.tokens[position] = tokens[position]
        logits: Tensor = self(tokens[position].reshape(1, 1), cache, position)
        return logits
