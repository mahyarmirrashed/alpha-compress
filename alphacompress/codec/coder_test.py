# pyright: reportAny=false, reportUnknownMemberType=false
import hashlib
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

from alphacompress.codec import probability_functions
from alphacompress.codec.coder import CODERS, Coder
from alphacompress.codec.probability_functions import ProbabilityFunction


@pytest.fixture(params=list(CODERS.values()), ids=list(CODERS))
def coder(request: pytest.FixtureRequest) -> type[Coder]:
    return request.param


@pytest.fixture(params=["uniform", "histogram"])
def make_prob_fn(
    request: pytest.FixtureRequest,
) -> Callable[[bytes], ProbabilityFunction]:
    def make(data: bytes) -> ProbabilityFunction:
        if request.param == "uniform":
            return probability_functions.uniform
        return probability_functions.fit_histogram(np.frombuffer(data, dtype=np.uint8))

    return make


def test_empty_input(coder: type[Coder]) -> None:
    compressed = _round_trip(coder, b"", probability_functions.uniform)

    assert compressed == b""


def test_single_byte(
    coder: type[Coder], make_prob_fn: Callable[[bytes], ProbabilityFunction]
) -> None:
    _ = _round_trip(coder, b"x", make_prob_fn(b"x"))


def test_all_byte_values(
    coder: type[Coder], make_prob_fn: Callable[[bytes], ProbabilityFunction]
) -> None:
    data = bytes(range(256))

    _ = _round_trip(coder, data, make_prob_fn(data))


def test_repetitive_input(
    coder: type[Coder], make_prob_fn: Callable[[bytes], ProbabilityFunction]
) -> None:
    data = b"a" * 2_000

    _ = _round_trip(coder, data, make_prob_fn(data))


def test_random_input(
    coder: type[Coder],
    make_prob_fn: Callable[[bytes], ProbabilityFunction],
    random_bytes: Callable[[int], bytes],
) -> None:
    data = random_bytes(10_000)

    _ = _round_trip(coder, data, make_prob_fn(data))


def test_compressing_twice_gives_identical_bytes(
    coder: type[Coder], random_bytes: Callable[[int], bytes]
) -> None:
    symbols = np.frombuffer(random_bytes(2_000), dtype=np.uint8)
    prob_fn = probability_functions.fit_histogram(symbols)

    first = coder.encode(symbols, prob_fn)
    second = coder.encode(symbols, prob_fn)

    assert first == second


def test_coders_see_the_same_contexts(random_bytes: Callable[[int], bytes]) -> None:
    data = np.frombuffer(random_bytes(50), dtype=np.uint8)

    def contexts_seen(coder: type[Coder]) -> frozenset[bytes]:
        seen: set[bytes] = set()

        def prob_fn(context: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
            seen.add(context.tobytes())
            return probability_functions.uniform(context)

        _ = coder.encode(data, prob_fn)
        return frozenset(seen)

    assert len({contexts_seen(coder) for coder in CODERS.values()}) == 1


def test_uniform_costs_one_byte_per_byte(
    coder: type[Coder], random_bytes: Callable[[int], bytes]
) -> None:
    data = random_bytes(10_000)

    compressed = _round_trip(coder, data, probability_functions.uniform)

    assert len(compressed) <= len(data) + 4


@pytest.mark.slow
def test_histogram_is_near_empirical_entropy(coder: type[Coder]) -> None:
    generator = np.random.default_rng(0)
    weights = np.arange(1, 257, dtype=np.float64) ** -1.1
    probabilities = weights / np.sum(weights)
    sample = generator.choice(256, size=20_000, p=probabilities)
    data = sample.astype(np.uint8).tobytes()
    prob_fn = probability_functions.fit_histogram(np.frombuffer(data, dtype=np.uint8))

    compressed = _round_trip(coder, data, prob_fn)

    # The empirical entropy is the best size an order-0 code can reach
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)

    # Bytes that never occur are left out, because log2(0) is undefined
    seen_counts = counts[counts > 0].astype(np.float64)
    seen_fractions = seen_counts / np.sum(seen_counts)

    entropy_bits = -float(np.sum(seen_counts * np.log2(seen_fractions)))
    entropy_bytes = entropy_bits / 8
    assert len(compressed) == pytest.approx(entropy_bytes, rel=0.01)


@pytest.mark.slow
def test_repetitive_input_100_kb(coder: type[Coder]) -> None:
    _ = _round_trip(coder, b"a" * 100_000, probability_functions.uniform)


@pytest.mark.slow
def test_random_input_1_mb(
    coder: type[Coder], random_bytes: Callable[[int], bytes]
) -> None:
    data = random_bytes(1_000_000)

    _ = _round_trip(coder, data, probability_functions.uniform)


def _round_trip(coder: type[Coder], data: bytes, prob_fn: ProbabilityFunction) -> bytes:
    compressed = coder.encode(np.frombuffer(data, dtype=np.uint8), prob_fn)

    decoded = coder.decode(compressed, len(data), prob_fn)

    assert hashlib.sha256(decoded.tobytes()).digest() == hashlib.sha256(data).digest()
    return compressed
