from dataclasses import dataclass


class ContainerError(ValueError):
    pass


@dataclass(frozen=True)
class Container:
    coder_name: str
    scheme_name: str
    model_id: bytes
    original_length: int
    original_sha256: bytes
    payload: bytes
