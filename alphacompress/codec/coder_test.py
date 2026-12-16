# pyright: reportAny=false
import hashlib

import numpy as np
import numpy.typing as npt
import pytest

from alphacompress.codec import probability_functions
from alphacompress.codec.coder import AnsCoder, Coder, RangeCoder
from alphacompress.codec.probability_functions import ProbabilityFunction

CODERS: list[type[Coder]] = [AnsCoder, RangeCoder]


@pytest.fixture(params=CODERS, ids=[coder.name for coder in CODERS])
def coder(request: pytest.FixtureRequest) -> type[Coder]:
    return request.param


def test_all_byte_values(coder: type[Coder]) -> None:
    data = bytes(range(256))

    _ = _round_trip(coder, data, probability_functions.uniform)
    _ = _round_trip(coder, data, probability_functions.fit_histogram(_as_array(data)))


def test_coders_see_the_same_contexts() -> None:
    data = _random_bytes(50)
    seen: list[frozenset[bytes]] = []

    for coder in CODERS:
        contexts: set[bytes] = set()

        def prob_fn(context: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
            contexts.add(context.tobytes())  # noqa: B023
            return probability_functions.uniform(context)

        _ = coder.encode(_as_array(data), prob_fn)
        seen.append(frozenset(contexts))

    assert len(set(seen)) == 1


def test_compressing_twice_gives_identical_bytes(coder: type[Coder]) -> None:
    data = _random_bytes(2_000)
    prob_fn = probability_functions.fit_histogram(_as_array(data))

    first = coder.encode(_as_array(data), prob_fn)
    second = coder.encode(_as_array(data), prob_fn)

    assert first == second


def test_empty_input(coder: type[Coder]) -> None:
    compressed = _round_trip(coder, b"", probability_functions.uniform)

    assert compressed == b""


@pytest.mark.slow
def test_histogram_is_near_empirical_entropy(coder: type[Coder]) -> None:
    generator = np.random.default_rng(0)
    weights = np.arange(1, 257, dtype=np.float64) ** -1.1
    probabilities = weights / np.sum(weights)
    sample = generator.choice(256, size=20_000, p=probabilities)
    data = sample.astype(np.uint8).tobytes()
    prob_fn = probability_functions.fit_histogram(_as_array(data))

    compressed = _round_trip(coder, data, prob_fn)

    assert len(compressed) <= _empirical_entropy_bytes(data) * 1.01


def test_random_input(coder: type[Coder]) -> None:
    data = _random_bytes(10_000)

    _ = _round_trip(coder, data, probability_functions.uniform)
    _ = _round_trip(coder, data, probability_functions.fit_histogram(_as_array(data)))


def test_repetitive_input(coder: type[Coder]) -> None:
    short = b"a" * 2_000

    _ = _round_trip(coder, short, probability_functions.fit_histogram(_as_array(short)))


@pytest.mark.slow
def test_repetitive_input_one_hundred_thousand_bytes(coder: type[Coder]) -> None:
    _ = _round_trip(coder, b"a" * 100_000, probability_functions.uniform)


def test_single_byte(coder: type[Coder]) -> None:
    _ = _round_trip(coder, b"x", probability_functions.uniform)
    _ = _round_trip(coder, b"x", probability_functions.fit_histogram(_as_array(b"x")))


def test_uniform_costs_one_byte_per_byte(coder: type[Coder]) -> None:
    data = _random_bytes(10_000)

    compressed = _round_trip(coder, data, probability_functions.uniform)

    assert len(compressed) <= len(data) + 4


@pytest.mark.slow
def test_uniform_one_megabyte(coder: type[Coder]) -> None:
    data = _random_bytes(1_000_000)

    _ = _round_trip(coder, data, probability_functions.uniform)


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


def _round_trip(coder: type[Coder], data: bytes, prob_fn: ProbabilityFunction) -> bytes:
    compressed = coder.encode(_as_array(data), prob_fn)

    decoded = coder.decode(compressed, len(data), prob_fn)

    assert hashlib.sha256(decoded.tobytes()).digest() == hashlib.sha256(data).digest()
    return compressed
