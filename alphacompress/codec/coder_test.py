import hashlib

import numpy as np
import numpy.typing as npt
import pytest

from alphacompress.codec.coder import ProbabilityFunction, decode, encode
from alphacompress.codec import probability_functions


def test_all_byte_values() -> None:
    data = bytes(range(256))

    _ = _round_trip(data, probability_functions.uniform)
    _ = _round_trip(data, probability_functions.fit_histogram(_as_array(data)))


def test_compressing_twice_gives_identical_bytes() -> None:
    data = _random_bytes(2_000)
    prob_fn = probability_functions.fit_histogram(_as_array(data))

    first = encode(_as_array(data), prob_fn)
    second = encode(_as_array(data), prob_fn)

    assert first == second


def test_empty_input() -> None:
    compressed = _round_trip(b"", probability_functions.uniform)

    assert compressed == b""


def test_histogram_is_near_empirical_entropy() -> None:
    generator = np.random.default_rng(0)
    weights = np.arange(1, 257, dtype=np.float64) ** -1.1
    probabilities = weights / np.sum(weights)
    sample = generator.choice(256, size=20_000, p=probabilities)
    data = sample.astype(np.uint8).tobytes()

    compressed = _round_trip(data, probability_functions.fit_histogram(_as_array(data)))

    assert len(compressed) <= _empirical_entropy_bytes(data) * 1.01


def test_random_input() -> None:
    data = _random_bytes(10_000)

    _ = _round_trip(data, probability_functions.uniform)
    _ = _round_trip(data, probability_functions.fit_histogram(_as_array(data)))


def test_repetitive_input() -> None:
    short = b"a" * 2_000

    _ = _round_trip(b"a" * 100_000, probability_functions.uniform)
    _ = _round_trip(short, probability_functions.fit_histogram(_as_array(short)))


def test_single_byte() -> None:
    _ = _round_trip(b"x", probability_functions.uniform)
    _ = _round_trip(b"x", probability_functions.fit_histogram(_as_array(b"x")))


def test_uniform_costs_one_byte_per_byte() -> None:
    data = _random_bytes(10_000)

    compressed = _round_trip(data, probability_functions.uniform)

    assert len(compressed) <= len(data) + 4


@pytest.mark.slow
def test_uniform_one_megabyte() -> None:
    data = _random_bytes(1_000_000)

    _ = _round_trip(data, probability_functions.uniform)


def _as_array(data: bytes) -> npt.NDArray[np.uint8]:
    return np.frombuffer(data, dtype=np.uint8)


def _empirical_entropy_bytes(data: bytes) -> float:
    counts = np.bincount(_as_array(data), minlength=256)
    seen = counts[counts > 0].astype(np.float64)
    bits = -float(np.sum(seen * np.log2(seen / np.sum(seen))))
    return bits / 8


def _random_bytes(count: int) -> bytes:
    generator = np.random.default_rng(0)
    return generator.integers(0, 256, count, dtype=np.uint8).tobytes()


def _round_trip(data: bytes, prob_fn: ProbabilityFunction) -> bytes:
    compressed = encode(_as_array(data), prob_fn)

    decoded = decode(compressed, len(data), prob_fn)

    assert hashlib.sha256(decoded.tobytes()).digest() == hashlib.sha256(data).digest()
    return compressed
