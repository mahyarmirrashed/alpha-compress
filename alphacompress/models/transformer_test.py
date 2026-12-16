# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import dataclasses
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from alphacompress.models.transformer import (
    START_TOKEN,
    KeyValueCache,
    Transformer,
    TransformerConfig,
)


def test_model_is_causal(
    tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    token_count = START_TOKEN + 1
    length = tiny_config.context_length
    changed_position = length // 2
    tokens = torch.randint(0, token_count, (2, length))
    changed = tokens.clone()
    changed[:, changed_position] = (changed[:, changed_position] + 1) % token_count

    with torch.inference_mode():
        before: Tensor = tiny_model(tokens)
        after: Tensor = tiny_model(changed)

    assert torch.equal(before[:, :changed_position], after[:, :changed_position])
    for position in range(changed_position, length):
        unchanged = torch.equal(before[:, position], after[:, position])
        assert not unchanged


def test_cache_matches_a_full_pass(
    tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    tokens = torch.randint(0, START_TOKEN + 1, (tiny_config.context_length,))
    cache = KeyValueCache.empty(tiny_config)

    with torch.inference_mode():
        full: Tensor = tiny_model(tokens.unsqueeze(0))
        for position in range(len(tokens)):
            one_token = tokens[position].reshape(1, 1)
            cached: Tensor = tiny_model(one_token, cache, position)

            torch.testing.assert_close(cached[0, 0], full[0, position])


@pytest.mark.parametrize("shape", [(1, 2), (2, 1)], ids=["two_tokens", "two_rows"])
def test_cache_takes_one_token_at_a_time(
    shape: tuple[int, int], tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    cache = KeyValueCache.empty(tiny_config)

    with pytest.raises(ValueError, match="one token"):
        _ = tiny_model(torch.zeros(shape, dtype=torch.int64), cache, 0)


def test_cache_keeps_the_shared_start_of_new_tokens(
    tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    cache = KeyValueCache.empty(tiny_config)
    tokens = torch.tensor([START_TOKEN, 1, 2, 3, 4])

    assert cache.shared_length(tokens) == 0

    with torch.inference_mode():
        _ = tiny_model.last_logits_with_cache(tokens, cache)

    assert cache.shared_length(tokens) == 5
    assert cache.shared_length(torch.tensor([START_TOKEN, 1, 2, 9, 4])) == 3
    assert cache.shared_length(torch.tensor([START_TOKEN, 1])) == 2
    assert cache.shared_length(torch.tensor([START_TOKEN, 1, 2, 3, 4, 5])) == 5


def test_digest_is_the_same_for_the_same_seed(
    make_tiny_model: Callable[[int], Transformer],
) -> None:
    assert make_tiny_model(0).digest() == make_tiny_model(0).digest()


def test_digest_differs_between_seeds(
    make_tiny_model: Callable[[int], Transformer],
) -> None:
    assert make_tiny_model(0).digest() != make_tiny_model(1).digest()


def test_digest_changes_with_one_weight(tiny_model: Transformer) -> None:
    before = tiny_model.digest()

    with torch.no_grad():
        tiny_model.output_projection.bias[0] += 1.0

    assert tiny_model.digest() != before


def test_digest_changes_with_the_head_count_alone(
    tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    four_heads = Transformer(dataclasses.replace(tiny_config, head_count=4))
    _ = four_heads.load_state_dict(tiny_model.state_dict())

    assert tiny_model.digest() != four_heads.digest()
