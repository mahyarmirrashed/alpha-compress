import numpy as np
import numpy.typing as npt
import pytest

from alphacompress.codec.quantize import (
    TOTAL_FREQUENCY,
    quantize,
    to_coder_probabilities,
)


def test_coder_probabilities_are_exact() -> None:
    frequencies = quantize(_random_table())

    coder_probabilities = to_coder_probabilities(frequencies)

    assert coder_probabilities.sum() == 1.0
    assert np.array_equal(coder_probabilities * TOTAL_FREQUENCY, frequencies)


@pytest.mark.parametrize("concentration", [0.05, 0.1, 0.5, 1.0, 10.0])
def test_random_tables_sum_to_total_with_no_zero(concentration: float) -> None:
    generator = np.random.default_rng(0)

    for _ in range(300):
        probabilities = generator.dirichlet(np.full(256, concentration))

        frequencies = quantize(probabilities)

        assert frequencies.sum() == TOTAL_FREQUENCY
        assert frequencies.min() >= 1


@pytest.mark.parametrize("name", ["one_hot", "two_symbols", "uniform"])
def test_sums_to_total_with_no_zero(name: str) -> None:
    probabilities = _tables()[name]

    frequencies = quantize(probabilities)

    assert frequencies.sum() == TOTAL_FREQUENCY
    assert frequencies.min() >= 1


def test_uniform_stays_uniform() -> None:
    frequencies = quantize(np.full(256, 1 / 256))

    assert frequencies.tolist() == [TOTAL_FREQUENCY // 256] * 256


def _random_table() -> npt.NDArray[np.float64]:
    generator = np.random.default_rng(0)
    return generator.dirichlet(np.full(256, 0.1))


def _tables() -> dict[str, npt.NDArray[np.float64]]:
    one_hot = np.zeros(256)
    one_hot[42] = 1.0
    return {
        "one_hot": one_hot,
        "two_symbols": np.array([0.999999, 0.000001]),
        "uniform": np.full(256, 1 / 256),
    }
