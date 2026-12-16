import dataclasses
import hashlib
from collections.abc import Callable

import pytest

from alphacompress import compression
from alphacompress.codec import container
from alphacompress.codec.coder import CODERS
from alphacompress.codec.container import Container, ContainerError
from alphacompress.models.context import SCHEMES
from alphacompress.models.transformer import Transformer


@pytest.mark.parametrize(
    "data",
    [b"", b"x", bytes(range(256)), b"a" * 500],
    ids=["empty", "one_byte", "all_byte_values", "repetitive"],
)
def test_round_trip(tiny_model: Transformer, data: bytes) -> None:
    compressed = _compress(tiny_model, data)

    decoded = compression.decompress(compressed, tiny_model)

    assert hashlib.sha256(decoded).digest() == hashlib.sha256(data).digest()


@pytest.mark.parametrize("scheme_name", list(SCHEMES))
@pytest.mark.parametrize("coder_name", list(CODERS))
def test_round_trip_with_each_coder_and_scheme(
    coder_name: str,
    scheme_name: str,
    tiny_model: Transformer,
    random_bytes: Callable[[int], bytes],
) -> None:
    data = random_bytes(100)

    compressed = _compress(
        tiny_model, data, coder_name=coder_name, scheme_name=scheme_name
    )

    assert compression.decompress(compressed, tiny_model) == data


def test_compressing_twice_gives_identical_bytes(
    tiny_model: Transformer, random_bytes: Callable[[int], bytes]
) -> None:
    data = random_bytes(300)

    first = _compress(tiny_model, data)
    second = _compress(tiny_model, data)

    assert first == second


def test_stored_scheme_name_is_used_to_decode(
    tiny_model: Transformer, random_bytes: Callable[[int], bytes]
) -> None:
    compressed = _compress(tiny_model, random_bytes(100), scheme_name="blocks")
    wrong = dataclasses.replace(_unpack(compressed, tiny_model), scheme_name="sliding")

    with pytest.raises(ContainerError, match="sha256 mismatch"):
        _ = compression.decompress(container.pack(wrong), tiny_model)


def test_unknown_scheme_in_a_file(tiny_model: Transformer) -> None:
    compressed = _compress(tiny_model, b"hello world")
    bogus = dataclasses.replace(_unpack(compressed, tiny_model), scheme_name="bogus")

    with pytest.raises(ContainerError, match="unknown scheme"):
        _ = compression.decompress(container.pack(bogus), tiny_model)


def test_wrong_model_is_rejected(
    tiny_model: Transformer, make_tiny_model: Callable[[int], Transformer]
) -> None:
    compressed = _compress(tiny_model, b"hello world")

    with pytest.raises(ContainerError, match="model id mismatch"):
        _ = compression.decompress(compressed, make_tiny_model(1))


@pytest.mark.parametrize("coder_name", list(CODERS))
def test_corrupted_payload_never_gives_wrong_output(
    coder_name: str, tiny_model: Transformer, random_bytes: Callable[[int], bytes]
) -> None:
    data = random_bytes(60)
    compressed = _compress(tiny_model, data, coder_name=coder_name)
    payload_size = len(_unpack(compressed, tiny_model).payload)

    for index in range(len(compressed) - payload_size, len(compressed)):
        corrupted = bytearray(compressed)
        corrupted[index] ^= 0x01

        # A flip in the coder's final slack bits can leave the output unchanged
        try:
            decoded = compression.decompress(bytes(corrupted), tiny_model)
        except ContainerError:
            continue
        assert decoded == data


def _compress(
    model: Transformer,
    data: bytes,
    *,
    coder_name: str = "range",
    scheme_name: str = "sliding",
) -> bytes:
    return compression.compress(
        data, model, coder=CODERS[coder_name], scheme=SCHEMES[scheme_name]
    )


def _unpack(compressed: bytes, model: Transformer) -> Container:
    model_id = model.digest()[: container.IDENTIFIER_SIZE]
    return container.unpack(compressed, model_id=model_id)
