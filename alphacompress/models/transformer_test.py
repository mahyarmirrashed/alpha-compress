# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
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
