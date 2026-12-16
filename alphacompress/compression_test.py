# pyright: reportUnknownMemberType=false
import dataclasses
import hashlib

import numpy as np
import pytest
import torch

from alphacompress import compression
from alphacompress.codec import container
from alphacompress.codec.coder import CODERS
from alphacompress.codec.container import ContainerError
from alphacompress.models.context import SCHEMES
from alphacompress.models.transformer import Transformer, TransformerConfig

# A window of 16 tokens, so a few hundred bytes slide the context many times
_TINY = TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=2)


def test_all_byte_values() -> None:
    _round_trip(bytes(range(256)))


def test_compressing_twice_gives_identical_bytes() -> None:
    data = _random_bytes(300)

    first = _compress(data)
    second = _compress(data)

    assert first == second


def test_different_model_is_rejected() -> None:
    compressed = _compress(b"hello world")

    with pytest.raises(ContainerError, match="model id mismatch"):
        _ = compression.decompress(compressed, _model(seed=1))


def test_empty_input() -> None:
    _round_trip(b"")


def test_every_coder_and_scheme_round_trips() -> None:
    data = _random_bytes(100)

    for coder_name in ("range", "ans"):
        for scheme_name in ("sliding", "blocks", "overlap"):
            compressed = _compress(data, coder_name=coder_name, scheme_name=scheme_name)

            assert compression.decompress(compressed, _model(seed=0)) == data


def test_flipping_any_payload_bit_never_gives_wrong_output() -> None:
    data = _random_bytes(60)

    for coder_name in ("range", "ans"):
        compressed = _compress(data, coder_name=coder_name)
        header_size = len(compressed) - len(_payload(compressed))

        for index in range(header_size, len(compressed)):
            corrupted = bytearray(compressed)
            corrupted[index] ^= 0x01

            # A flip in the coder's final slack bits can leave the output unchanged
            try:
                decoded = compression.decompress(bytes(corrupted), _model(seed=0))
            except ContainerError:
                continue
            assert decoded == data


def test_one_byte() -> None:
    _round_trip(b"x")


def test_random_bytes() -> None:
    _round_trip(_random_bytes(500))


def test_repetitive_input() -> None:
    _round_trip(b"a" * 500)


def test_stored_scheme_name_is_used_to_decode() -> None:
    data = _random_bytes(100)
    compressed = _compress(data, scheme_name="blocks")

    unpacked = container.unpack(compressed, model_id=_model_id())
    wrong = dataclasses.replace(unpacked, scheme_name="sliding")

    with pytest.raises(ContainerError, match="sha256 mismatch"):
        _ = compression.decompress(container.pack(wrong), _model(seed=0))


def test_unknown_scheme_in_a_file() -> None:
    compressed = _compress(b"hello world")
    unpacked = container.unpack(compressed, model_id=_model_id())
    bogus = dataclasses.replace(unpacked, scheme_name="bogus")

    with pytest.raises(ContainerError, match="unknown scheme"):
        _ = compression.decompress(container.pack(bogus), _model(seed=0))


def _compress(
    data: bytes, *, coder_name: str = "range", scheme_name: str = "sliding"
) -> bytes:
    return compression.compress(
        data,
        _model(seed=0),
        coder=CODERS[coder_name],
        scheme=SCHEMES[scheme_name],
    )


def _model(*, seed: int) -> Transformer:
    _ = torch.manual_seed(seed)
    return Transformer(_TINY).eval()


def _model_id() -> bytes:
    return _model(seed=0).digest()[: container.IDENTIFIER_SIZE]


def _payload(compressed: bytes) -> bytes:
    return container.unpack(compressed, model_id=_model_id()).payload


def _random_bytes(count: int) -> bytes:
    generator = np.random.default_rng(0)
    return generator.integers(0, 256, count, dtype=np.uint8).tobytes()


def _round_trip(data: bytes) -> None:
    compressed = _compress(data)

    decoded = compression.decompress(compressed, _model(seed=0))

    assert hashlib.sha256(decoded).digest() == hashlib.sha256(data).digest()
