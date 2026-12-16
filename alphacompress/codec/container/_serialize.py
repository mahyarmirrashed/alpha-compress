# pyright: reportAny=false
from dataclasses import dataclass

from alphacompress.codec.coder import CODERS
from alphacompress.codec.container._container import Container, ContainerError
from alphacompress.codec.container._format import (
    HEADER,
    IDENTIFIER_SIZE,
    MAGIC,
    VERSION,
)


@dataclass(frozen=True)
class NameField:
    label: str

    def decode(self, raw: bytes) -> str:
        try:
            return raw.rstrip(b"\0").decode("ascii")
        except UnicodeDecodeError as error:
            raise ContainerError(f"{self.label} name is not ascii") from error

    def encode(self, name: str) -> bytes:
        encoded = name.encode("ascii")
        if len(encoded) > IDENTIFIER_SIZE:
            raise ContainerError(
                f"{self.label} name {name!r} is over {IDENTIFIER_SIZE} bytes"
            )
        return encoded


CODER_NAME = NameField("coder")
SCHEME_NAME = NameField("scheme")


def pack(container: Container) -> bytes:
    coder_name = CODER_NAME.encode(container.coder_name)
    scheme_name = SCHEME_NAME.encode(container.scheme_name)
    if len(container.model_id) != IDENTIFIER_SIZE:
        raise ContainerError(
            f"model id is {len(container.model_id)} bytes, expected {IDENTIFIER_SIZE}"
        )

    header = HEADER.pack(
        MAGIC,
        VERSION,
        coder_name,
        scheme_name,
        container.model_id,
        container.original_length,
        len(container.payload),
        container.original_sha256,
    )
    return header + container.payload


def unpack(data: bytes, *, model_id: bytes) -> Container:
    if len(model_id) != IDENTIFIER_SIZE:
        raise ContainerError(
            f"model id is {len(model_id)} bytes, expected {IDENTIFIER_SIZE}"
        )
    if len(data) < HEADER.size:
        raise ContainerError(f"truncated header: {len(data)} of {HEADER.size} bytes")

    (
        magic,
        version,
        raw_coder_name,
        raw_scheme_name,
        file_model_id,
        length,
        payload_size,
        sha256,
    ) = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ContainerError(f"wrong magic {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ContainerError(f"unknown version {version}, expected {VERSION}")

    coder_name = CODER_NAME.decode(raw_coder_name)
    if coder_name not in CODERS:
        known = ", ".join(sorted(CODERS))
        raise ContainerError(f"unknown coder {coder_name!r}, known coders: {known}")

    # The scheme names live in models, which codec does not import
    scheme_name = SCHEME_NAME.decode(raw_scheme_name)
    if file_model_id != model_id:
        raise ContainerError(
            f"model id mismatch: file {file_model_id.hex()}, model {model_id.hex()}"
        )

    payload = data[HEADER.size :]
    if len(payload) < payload_size:
        raise ContainerError(
            f"truncated payload: {len(payload)} of {payload_size} bytes"
        )
    if len(payload) > payload_size:
        raise ContainerError(f"{len(payload) - payload_size} unexpected trailing bytes")

    return Container(coder_name, scheme_name, file_model_id, length, sha256, payload)
