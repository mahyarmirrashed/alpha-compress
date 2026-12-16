# pyright: reportUnknownMemberType=false
import hashlib

import numpy as np
import pytest
import torch

from alphacompress.codec.coder import CODERS, Coder
from alphacompress.models.context import SCHEMES, ContextScheme
from alphacompress.models.predict import make_probability_function
from alphacompress.models.transformer import Transformer, TransformerConfig

# A window of 16 tokens, so 200 bytes slide the context many times
_TINY = TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=2)


@pytest.mark.parametrize("scheme", list(SCHEMES.values()), ids=list(SCHEMES))
@pytest.mark.parametrize("coder", list(CODERS.values()), ids=list(CODERS))
def test_round_trip_with_the_model(
    coder: type[Coder], scheme: type[ContextScheme]
) -> None:
    prob_fn = make_probability_function(_model(), scheme)
    generator = np.random.default_rng(0)
    data = generator.integers(0, 256, 200, dtype=np.uint8).tobytes()
    symbols = np.frombuffer(data, dtype=np.uint8)

    compressed = coder.encode(symbols, prob_fn)
    decoded = coder.decode(compressed, len(data), prob_fn)

    assert hashlib.sha256(decoded.tobytes()).digest() == hashlib.sha256(data).digest()


def _model() -> Transformer:
    _ = torch.manual_seed(0)
    return Transformer(_TINY).eval()
