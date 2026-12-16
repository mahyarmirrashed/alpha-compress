# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import numpy as np
import numpy.typing as npt
import pytest
import torch
from torch import Tensor

from alphacompress.models.context import SCHEMES, ContextScheme
from alphacompress.models.predict import make_probability_function
from alphacompress.models.transformer import START_TOKEN, Transformer, TransformerConfig

_TINY = TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=2)


@pytest.fixture(params=list(SCHEMES.values()), ids=list(SCHEMES))
def scheme(request: pytest.FixtureRequest) -> type[ContextScheme]:
    return request.param


def test_calling_twice_gives_identical_probabilities(
    scheme: type[ContextScheme],
) -> None:
    prob_fn = make_probability_function(_model(), scheme)
    prefix = _prefix(40)

    first = prob_fn(prefix)
    second = prob_fn(prefix)

    assert np.array_equal(first, second)


def test_probabilities_are_a_float64_table_over_256_bytes(
    scheme: type[ContextScheme],
) -> None:
    prob_fn = make_probability_function(_model(), scheme)

    probabilities = prob_fn(_prefix(40))

    assert probabilities.dtype == np.float64
    assert probabilities.shape == (256,)
    assert np.all(probabilities > 0)
    assert abs(float(np.sum(probabilities)) - 1.0) < 1e-6


def test_the_model_sees_the_start_token_then_the_context(
    scheme: type[ContextScheme],
) -> None:
    model = _model()
    prob_fn = make_probability_function(model, scheme)
    prefix = _prefix(40)

    context = scheme.context(prefix, context_length=_TINY.context_length)
    tokens = [START_TOKEN, *[int(byte) for byte in context]]
    with torch.inference_mode():
        logits: Tensor = model(torch.tensor([tokens]))
    expected = torch.softmax(logits[0, -1], dim=-1).numpy().astype(np.float64)

    assert np.array_equal(prob_fn(prefix), expected)


def test_the_empty_prefix_works(scheme: type[ContextScheme]) -> None:
    prob_fn = make_probability_function(_model(), scheme)

    probabilities = prob_fn(_prefix(0))

    assert probabilities.shape == (256,)


def test_the_next_byte_depends_on_the_context() -> None:
    scheme = SCHEMES["sliding"]
    prob_fn = make_probability_function(_model(), scheme)

    first = prob_fn(_prefix(10))
    second = prob_fn(_prefix(10)[::-1].copy())

    assert not np.array_equal(first, second)


def _model() -> Transformer:
    _ = torch.manual_seed(0)
    return Transformer(_TINY).eval()


def _prefix(length: int) -> npt.NDArray[np.uint8]:
    return np.array([(7 * index + 3) % 256 for index in range(length)], dtype=np.uint8)
