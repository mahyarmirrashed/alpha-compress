import dataclasses
import hashlib

import pytest

from alphacompress.codec import container
from alphacompress.codec.container import Container, ContainerError

MODEL_ID = bytes(range(container.IDENTIFIER_SIZE))
ORIGINAL = b"hello world"


def test_pack_then_unpack() -> None:
    original = _container()

    unpacked = container.unpack(container.pack(original), model_id=MODEL_ID)

    assert unpacked == original
    container.verify(unpacked, ORIGINAL)


def test_header_size() -> None:
    packed = container.pack(_container(payload=b""))

    assert len(packed) == container.HEADER_SIZE


def test_coder_name_too_long() -> None:
    with pytest.raises(
        ContainerError, match=f"coder name .* over {container.IDENTIFIER_SIZE} bytes"
    ):
        _ = container.pack(_container(coder_name="toolongname"))


def test_scheme_name_too_long() -> None:
    with pytest.raises(
        ContainerError, match=f"scheme name .* over {container.IDENTIFIER_SIZE} bytes"
    ):
        _ = container.pack(_container(scheme_name="toolongname"))


@pytest.mark.parametrize("size", [container.IDENTIFIER_SIZE - 1, 32])
def test_wrong_model_id_size_is_rejected(size: int) -> None:
    packed = container.pack(_container())
    message = f"model id is {size} bytes, expected {container.IDENTIFIER_SIZE}"

    with pytest.raises(ContainerError, match=message):
        _ = container.pack(dataclasses.replace(_container(), model_id=bytes(size)))
    with pytest.raises(ContainerError, match=message):
        _ = container.unpack(packed, model_id=bytes(size))


def test_truncated_header() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="truncated header"):
        _ = container.unpack(packed[: container.HEADER_SIZE - 1], model_id=MODEL_ID)


def test_wrong_magic() -> None:
    packed = container.pack(_container())
    wrong = b"X" * len(container.MAGIC) + packed[len(container.MAGIC) :]

    with pytest.raises(ContainerError, match="wrong magic"):
        _ = container.unpack(wrong, model_id=MODEL_ID)


def test_unknown_version() -> None:
    packed = bytearray(container.pack(_container()))
    packed[len(container.MAGIC)] = 99  # the version follows the magic

    with pytest.raises(ContainerError, match="unknown version"):
        _ = container.unpack(bytes(packed), model_id=MODEL_ID)


def test_every_header_byte_is_checked() -> None:
    packed = container.pack(_container())

    for index in range(container.HEADER_SIZE):
        corrupted = bytearray(packed)
        corrupted[index] ^= 0x01

        with pytest.raises(ContainerError):
            unpacked = container.unpack(bytes(corrupted), model_id=MODEL_ID)
            container.verify(unpacked, ORIGINAL)


def test_corrupted_length_is_rejected() -> None:
    packed = container.pack(_container())
    empty = container.pack(dataclasses.replace(_container(), original_length=0))
    # The length is the first field that differs between these two files
    length_offset = next(i for i in range(len(packed)) if packed[i] != empty[i])

    corrupted = bytearray(packed)
    corrupted[length_offset + 7] = 0xFF  # most significant byte, so a huge length

    with pytest.raises(ContainerError, match="header checksum mismatch"):
        _ = container.unpack(bytes(corrupted), model_id=MODEL_ID)


def test_unknown_coder() -> None:
    packed = container.pack(_container(coder_name="huffman"))

    with pytest.raises(ContainerError, match="unknown coder"):
        _ = container.unpack(packed, model_id=MODEL_ID)


def test_scheme_name_is_not_checked_here() -> None:
    packed = container.pack(_container(scheme_name="anything"))

    unpacked = container.unpack(packed, model_id=MODEL_ID)

    assert unpacked.scheme_name == "anything"


def test_model_id_mismatch() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="model id mismatch"):
        _ = container.unpack(packed, model_id=bytes(container.IDENTIFIER_SIZE))


def test_truncated_payload() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="truncated payload"):
        _ = container.unpack(packed[:-1], model_id=MODEL_ID)


def test_trailing_bytes() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="trailing"):
        _ = container.unpack(packed + b"x", model_id=MODEL_ID)


def test_sha256_mismatch() -> None:
    unpacked = container.unpack(container.pack(_container()), model_id=MODEL_ID)

    with pytest.raises(ContainerError, match="sha256 mismatch"):
        container.verify(unpacked, b"hello worle")


def _container(
    *,
    coder_name: str = "range",
    scheme_name: str = "sliding",
    payload: bytes = b"payload",
) -> Container:
    sha256 = hashlib.sha256(ORIGINAL).digest()
    return Container(coder_name, scheme_name, MODEL_ID, len(ORIGINAL), sha256, payload)
