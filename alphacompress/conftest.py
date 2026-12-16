# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from alphacompress.models import checkpoint
from alphacompress.models.context import SCHEMES, ContextScheme
from alphacompress.models.transformer import Transformer, TransformerConfig


@pytest.fixture
def input_path(tmp_path: Path) -> Path:
    path = tmp_path / "input.txt"
    _ = path.write_bytes(b"hello hello hello world" * 5)
    return path


@pytest.fixture
def make_tiny_model(tiny_config: TransformerConfig) -> Callable[[int], Transformer]:
    def make(seed: int) -> Transformer:
        _ = torch.manual_seed(seed)
        return Transformer(tiny_config).eval()

    return make


@pytest.fixture
def model_path(tmp_path: Path, tiny_model: Transformer) -> Path:
    path = tmp_path / "model.pt"
    checkpoint.save(tiny_model, path)
    return path


@pytest.fixture
def random_bytes() -> Callable[[int], bytes]:
    def make(count: int) -> bytes:
        generator = np.random.default_rng(0)
        return generator.integers(0, 256, count, dtype=np.uint8).tobytes()

    return make


@pytest.fixture(params=list(SCHEMES.values()), ids=list(SCHEMES))
def scheme(request: pytest.FixtureRequest) -> type[ContextScheme]:
    return request.param


@pytest.fixture
def tiny_config() -> TransformerConfig:
    # A window of 16 tokens, so a few hundred bytes slide the context many times
    return TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=2)


@pytest.fixture
def tiny_model(make_tiny_model: Callable[[int], Transformer]) -> Transformer:
    return make_tiny_model(0)
