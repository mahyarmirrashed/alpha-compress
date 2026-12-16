# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
from pathlib import Path

import torch

from alphacompress.models import checkpoint
from alphacompress.models.transformer import Transformer, TransformerConfig

_TINY = TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=2)


def test_saving_twice_gives_the_same_id_after_loading(tmp_path: Path) -> None:
    model = _model(seed=0)

    checkpoint.save(model, tmp_path / "first.pt")
    checkpoint.save(model, tmp_path / "second.pt")

    first = checkpoint.load(tmp_path / "first.pt")
    second = checkpoint.load(tmp_path / "second.pt")
    assert first.digest() == model.digest()
    assert second.digest() == model.digest()


def test_loaded_model_gives_identical_outputs(tmp_path: Path) -> None:
    model = _model(seed=0)
    tokens = torch.randint(0, 257, (2, 16))
    checkpoint.save(model, tmp_path / "model.pt")

    loaded = checkpoint.load(tmp_path / "model.pt")

    with torch.inference_mode():
        assert torch.equal(model(tokens), loaded(tokens))
    assert loaded.config == _TINY
    assert not loaded.training


def _model(*, seed: int) -> Transformer:
    _ = torch.manual_seed(seed)
    return Transformer(_TINY).eval()
