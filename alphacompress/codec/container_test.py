import hashlib

import pytest

from alphacompress.codec import container
from alphacompress.codec.container import Container, ContainerError

MODEL_ID = bytes(range(8))
ORIGINAL = b"hello world"


def test_every_header_byte_is_checked() -> None:
    packed = container.pack(_container())
    header_size = len(container.pack(_container(payload=b"")))

    for index in range(header_size):
        corrupted = bytearray(packed)
        corrupted[index] ^= 0x01

        with pytest.raises(ContainerError):
            _unpack_and_verify(bytes(corrupted))


def test_header_size() -> None:
    packed = container.pack(_container(payload=b""))

    assert len(packed) == 69


def test_model_id_mismatch() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="model id mismatch"):
        _ = container.unpack(packed, model_id=bytes(8))


def test_name_too_long() -> None:
    with pytest.raises(ContainerError, match="over 8 bytes"):
        _ = container.pack(_container(coder_name="toolongname"))


def test_pack_then_unpack() -> None:
    original = _container()

    unpacked = container.unpack(container.pack(original), model_id=MODEL_ID)

    assert unpacked == original
    container.verify(unpacked, ORIGINAL)


def test_sha256_mismatch() -> None:
    unpacked = container.unpack(container.pack(_container()), model_id=MODEL_ID)

    with pytest.raises(ContainerError, match="sha256 mismatch"):
        container.verify(unpacked, b"hello worle")


def test_trailing_bytes() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="trailing"):
        _ = container.unpack(packed + b"x", model_id=MODEL_ID)


def test_truncated_header() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="truncated header"):
        _ = container.unpack(packed[:10], model_id=MODEL_ID)


def test_truncated_payload() -> None:
    packed = container.pack(_container())

    with pytest.raises(ContainerError, match="truncated payload"):
        _ = container.unpack(packed[:-1], model_id=MODEL_ID)


def test_unknown_coder() -> None:
    packed = container.pack(_container(coder_name="huffman"))

    with pytest.raises(ContainerError, match="unknown coder"):
        _ = container.unpack(packed, model_id=MODEL_ID)


def test_unknown_version() -> None:
    packed = bytearray(container.pack(_container()))
    packed[4] = 99

    with pytest.raises(ContainerError, match="unknown version"):
        _ = container.unpack(bytes(packed), model_id=MODEL_ID)


def test_wrong_magic() -> None:
    packed = b"XXXX" + container.pack(_container())[4:]

    with pytest.raises(ContainerError, match="wrong magic"):
        _ = container.unpack(packed, model_id=MODEL_ID)


def _container(*, coder_name: str = "range", payload: bytes = b"payload") -> Container:
    sha256 = hashlib.sha256(ORIGINAL).digest()
    return Container(coder_name, MODEL_ID, len(ORIGINAL), sha256, payload)


def _unpack_and_verify(data: bytes) -> None:
    unpacked = container.unpack(data, model_id=MODEL_ID)
    container.verify(unpacked, ORIGINAL)
