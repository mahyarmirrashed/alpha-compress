import dataclasses

import numpy as np
import numpy.typing as npt

from alphacompress.models.train import TrainConfig, train
from alphacompress.models.transformer import TransformerConfig

_TINY = TrainConfig(
    validation_bytes=500,
    model=TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=1),
    steps=6,
    batch_size=4,
    evaluation_interval=3,
)


def test_different_seed_gives_different_losses() -> None:
    data = _random_data()

    first = train(_TINY, data)
    second = train(dataclasses.replace(_TINY, seed=1), data)

    assert first.training_bits_per_byte != second.training_bits_per_byte


def test_same_seed_gives_same_losses() -> None:
    data = _random_data()

    first = train(_TINY, data)
    second = train(_TINY, data)

    assert first.training_bits_per_byte == second.training_bits_per_byte
    assert first.validation_bits_per_byte == second.validation_bits_per_byte


def _random_data() -> npt.NDArray[np.uint8]:
    generator = np.random.default_rng(0)
    return generator.integers(0, 256, 2_000, dtype=np.uint8)
