# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import pickle
from pathlib import Path

import pytest
import torch

from alphacompress.models import checkpoint
from alphacompress.models.transformer import START_TOKEN, Transformer, TransformerConfig


def test_load_restores_the_saved_model(
    tmp_path: Path, tiny_model: Transformer, tiny_config: TransformerConfig
) -> None:
    tokens = torch.randint(0, START_TOKEN + 1, (2, tiny_config.context_length))
    checkpoint.save(tiny_model, tmp_path / "model.pt")

    loaded = checkpoint.load(tmp_path / "model.pt")

    with torch.inference_mode():
        assert torch.equal(tiny_model(tokens), loaded(tokens))
    assert loaded.digest() == tiny_model.digest()
    assert loaded.config == tiny_config
    assert not loaded.training


def test_save_creates_missing_directories(
    tmp_path: Path, tiny_model: Transformer
) -> None:
    path = tmp_path / "missing" / "deeper" / "model.pt"

    checkpoint.save(tiny_model, path)

    assert path.exists()


def test_load_refuses_unsafe_files(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.pt"
    torch.save(print, path)  # a function that is not on torch's allowed list

    with pytest.raises(pickle.UnpicklingError):
        _ = checkpoint.load(path)
