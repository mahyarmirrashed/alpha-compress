# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import dataclasses
from collections.abc import Callable

import torch
from torch import Tensor

from alphacompress.models.transformer import START_TOKEN, Transformer, TransformerConfig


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
