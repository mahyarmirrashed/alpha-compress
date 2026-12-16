# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import dataclasses

import torch
from torch import Tensor

from alphacompress.models.transformer import (
    START_TOKEN,
    Transformer,
    TransformerConfig,
)

_TINY = TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=2)


def test_changing_a_token_only_changes_outputs_from_that_position() -> None:
    _ = torch.manual_seed(0)
    model = Transformer(_TINY)
    tokens = torch.randint(0, START_TOKEN + 1, (2, 16))
    changed = tokens.clone()
    changed[:, 8] = (changed[:, 8] + 1) % (START_TOKEN + 1)

    with torch.inference_mode():
        before: Tensor = model(tokens)
        after: Tensor = model(changed)

    assert torch.equal(before[:, :8], after[:, :8])
    for position in range(8, 16):
        unchanged = torch.equal(before[:, position], after[:, position])
        assert not unchanged


def test_digest_changes_with_one_weight() -> None:
    model = _model(seed=0)
    before = model.digest()

    with torch.no_grad():
        model.output_projection.bias[0] += 1.0

    assert model.digest() != before


def test_digest_changes_with_the_head_count_alone() -> None:
    two_heads = _model(seed=0)
    four_heads = Transformer(dataclasses.replace(_TINY, head_count=4))
    _ = four_heads.load_state_dict(two_heads.state_dict())

    assert two_heads.digest() != four_heads.digest()


def test_digest_differs_between_seeds() -> None:
    assert _model(seed=0).digest() != _model(seed=1).digest()


def test_digest_is_the_same_for_the_same_seed() -> None:
    assert _model(seed=0).digest() == _model(seed=0).digest()


def test_digest_is_thirty_two_bytes() -> None:
    assert len(_model(seed=0).digest()) == 32


def _model(*, seed: int) -> Transformer:
    _ = torch.manual_seed(seed)
    return Transformer(_TINY).eval()
