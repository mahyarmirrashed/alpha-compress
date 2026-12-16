import hashlib

import numpy as np

from alphacompress.codec import container
from alphacompress.codec.coder import CODERS, Coder
from alphacompress.codec.container import Container, ContainerError
from alphacompress.models.context import SCHEMES, ContextScheme
from alphacompress.models.predict import make_probability_function
from alphacompress.models.transformer import Transformer


def compress(
    data: bytes,
    model: Transformer,
    *,
    coder: type[Coder],
    scheme: type[ContextScheme],
) -> bytes:
    prob_fn = make_probability_function(model, scheme)

    symbols = np.frombuffer(data, dtype=np.uint8)
    payload = coder.encode(symbols, prob_fn)

    return container.pack(
        Container(
            coder_name=coder.name,
            scheme_name=scheme.name,
            model_id=model.digest()[: container.IDENTIFIER_SIZE],
            original_length=len(data),
            original_sha256=hashlib.sha256(data).digest(),
            payload=payload,
        )
    )


def decompress(data: bytes, model: Transformer) -> bytes:
    unpacked = container.unpack(
        data, model_id=model.digest()[: container.IDENTIFIER_SIZE]
    )
    coder = CODERS[unpacked.coder_name]

    # unpack cannot check this, because codec does not import models
    if unpacked.scheme_name not in SCHEMES:
        known = ", ".join(sorted(SCHEMES))
        raise ContainerError(
            f"unknown scheme {unpacked.scheme_name!r}, known schemes: {known}"
        )
    scheme = SCHEMES[unpacked.scheme_name]
    prob_fn = make_probability_function(model, scheme)

    symbols = coder.decode(unpacked.payload, unpacked.original_length, prob_fn)
    decoded = symbols.tobytes()

    container.verify(unpacked, decoded)
    return decoded
