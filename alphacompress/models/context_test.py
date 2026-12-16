# pyright: reportAny=false
import numpy as np
import numpy.typing as npt
import pytest

from alphacompress.codec import container
from alphacompress.models.context import (
    SCHEMES,
    ContextScheme,
    FixedBlocksScheme,
    OverlappingBlocksScheme,
    SlidingWindowScheme,
)

# Eight bytes of context fit in a window, so the schemes slide quickly
_CONTEXT_LENGTH = 9


@pytest.fixture(params=list(SCHEMES.values()), ids=list(SCHEMES))
def scheme(request: pytest.FixtureRequest) -> type[ContextScheme]:
    return request.param


def test_blocks_reset_at_each_block_boundary() -> None:
    assert _context(FixedBlocksScheme, 7) == list(range(7))
    assert _context(FixedBlocksScheme, 8) == []
    assert _context(FixedBlocksScheme, 9) == [8]
    assert _context(FixedBlocksScheme, 17) == [16]


def test_names_match_registry() -> None:
    for name, scheme in SCHEMES.items():
        assert scheme.name == name


def test_names_fit_the_container_header() -> None:
    for name in SCHEMES:
        assert len(name.encode("ascii")) <= container.IDENTIFIER_SIZE


def test_overlapping_keeps_between_one_and_two_steps_of_context() -> None:
    step = (_CONTEXT_LENGTH - 1) // 2

    for length in range(2 * step, 200):
        context_bytes = len(_context(OverlappingBlocksScheme, length))
        assert step <= context_bytes < 2 * step


def test_overlapping_first_window_grows_from_the_start() -> None:
    assert _context(OverlappingBlocksScheme, 0) == []
    assert _context(OverlappingBlocksScheme, 5) == list(range(5))


def test_sliding_keeps_the_last_bytes() -> None:
    assert _context(SlidingWindowScheme, 3) == [0, 1, 2]
    assert _context(SlidingWindowScheme, 8) == list(range(8))
    assert _context(SlidingWindowScheme, 20) == list(range(12, 20))


def test_context_fits_the_window_with_the_start_token(
    scheme: type[ContextScheme],
) -> None:
    for length in range(200):
        assert len(_context(scheme, length)) <= _CONTEXT_LENGTH - 1


def test_context_ends_with_the_latest_bytes(scheme: type[ContextScheme]) -> None:
    for length in range(1, 200):
        context = _context(scheme, length)

        assert context == _prefix(length)[length - len(context) :]


def _prefix(length: int) -> list[int]:
    return [byte % 256 for byte in range(length)]


def _context(scheme: type[ContextScheme], length: int) -> list[int]:
    prefix: npt.NDArray[np.uint8] = np.array(_prefix(length), dtype=np.uint8)
    context = scheme.context(prefix, context_length=_CONTEXT_LENGTH)
    return [int(byte) for byte in context]
