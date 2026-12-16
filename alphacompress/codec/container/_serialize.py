# pyright: reportAny=false
from alphacompress.codec.coder import CODERS
from alphacompress.codec.container._container import Container, ContainerError
from alphacompress.codec.container._format import HEADER, MAGIC, VERSION


def pack(container: Container) -> bytes:
    name = container.coder_name.encode("ascii")
    if len(name) > 8:
        raise ContainerError(f"coder name {container.coder_name!r} is over 8 bytes")

    header = HEADER.pack(
        MAGIC,
        VERSION,
        name,
        container.model_id,
        container.original_length,
        len(container.payload),
        container.original_sha256,
    )
    return header + container.payload


def unpack(data: bytes, *, model_id: bytes) -> Container:
    if len(data) < HEADER.size:
        raise ContainerError(f"truncated header: {len(data)} of {HEADER.size} bytes")

    magic, version, raw_name, file_model_id, length, payload_size, sha256 = (
        HEADER.unpack_from(data)
    )
    if magic != MAGIC:
        raise ContainerError(f"wrong magic {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ContainerError(f"unknown version {version}, expected {VERSION}")

    coder_name = _decode_name(raw_name)
    if coder_name not in CODERS:
        known = ", ".join(sorted(CODERS))
        raise ContainerError(f"unknown coder {coder_name!r}, known coders: {known}")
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

    return Container(coder_name, file_model_id, length, sha256, payload)


def _decode_name(raw_name: bytes) -> str:
    try:
        return raw_name.rstrip(b"\0").decode("ascii")
    except UnicodeDecodeError as error:
        raise ContainerError("coder name is not ascii") from error
