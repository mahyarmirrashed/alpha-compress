# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import numpy as np
import torch
from torch import Tensor

from alphacompress.models.cached_forward import CachedForward
from alphacompress.models.transformer import START_TOKEN, Transformer, TransformerConfig


def test_logits_match_a_full_pass(
    tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    tokens = torch.randint(0, START_TOKEN + 1, (tiny_config.context_length,))
    cached_forward = CachedForward(tiny_model)

    with torch.inference_mode():
        full: Tensor = tiny_model(tokens.unsqueeze(0))
    for position in range(len(tokens)):
        cached = cached_forward.last_logits(tokens.numpy()[: position + 1])

        torch.testing.assert_close(torch.from_numpy(cached), full[0, position])


def test_reusing_stored_tokens_matches_a_cold_start(
    tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    tokens = torch.randint(0, START_TOKEN + 1, (tiny_config.context_length,)).numpy()
    warm = CachedForward(tiny_model)
    _ = warm.last_logits(tokens)

    for length in (3, 9, len(tokens), 5):
        cold = CachedForward(tiny_model)

        assert np.array_equal(
            warm.last_logits(tokens[:length]), cold.last_logits(tokens[:length])
        )
