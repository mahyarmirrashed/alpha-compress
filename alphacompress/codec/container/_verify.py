import hashlib

from alphacompress.codec.container._container import Container, ContainerError


def verify(container: Container, decoded: bytes) -> None:
    if len(decoded) != container.original_length:
        raise ContainerError(
            f"decoded {len(decoded)} bytes, header says {container.original_length}"
        )

    actual = hashlib.sha256(decoded).digest()
    if actual != container.original_sha256:
        raise ContainerError("sha256 mismatch: decoded bytes differ from the original")
