# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import copy
from collections.abc import Callable

import numpy as np
import pytest
import torch
from torch import Tensor

from alphacompress.models.context import ContextScheme
from alphacompress.models.predict import make_probability_function
from alphacompress.models.transformer import START_TOKEN, Transformer, TransformerConfig


@pytest.mark.parametrize("length", [0, 40])
def test_probabilities_are_a_float64_table(
    length: int,
    scheme: type[ContextScheme],
    tiny_model: Transformer,
    random_bytes: Callable[[int], bytes],
) -> None:
    prob_fn = make_probability_function(tiny_model, scheme)
    prefix = np.frombuffer(random_bytes(length), dtype=np.uint8)

    probabilities = prob_fn(prefix)

    assert probabilities.dtype == np.float64
    assert probabilities.shape == (256,)
    assert np.all(probabilities > 0)
    assert abs(float(np.sum(probabilities)) - 1.0) < 1e-6


def test_model_sees_the_start_token_then_the_context(
    scheme: type[ContextScheme],
    tiny_model: Transformer,
    tiny_config: TransformerConfig,
    random_bytes: Callable[[int], bytes],
) -> None:
    prob_fn = make_probability_function(tiny_model, scheme)
    prefix = np.frombuffer(random_bytes(40), dtype=np.uint8)

    context = scheme.context(prefix, context_length=tiny_config.context_length)
    tokens = [START_TOKEN, *[int(byte) for byte in context]]
    with torch.inference_mode():
        logits: Tensor = tiny_model(torch.tensor([tokens]))
    expected = torch.softmax(logits[0, -1], dim=-1).numpy().astype(np.float64)

    # The cached path feeds one token at a time, so it differs by float32 noise
    noise = float(np.finfo(np.float32).eps) if scheme.cacheable else 0.0
    assert np.allclose(prob_fn(prefix), expected, rtol=0, atol=noise)


@pytest.mark.parametrize("backwards", [False, True])
def test_reused_cache_matches_a_cold_start(
    backwards: bool,
    scheme: type[ContextScheme],
    tiny_model: Transformer,
    random_bytes: Callable[[int], bytes],
) -> None:
    data = np.frombuffer(random_bytes(60), dtype=np.uint8)
    positions = list(range(len(data)))
    if backwards:
        positions.reverse()
    warm_prob_fn = make_probability_function(tiny_model, scheme)

    for position in positions:
        cold_prob_fn = make_probability_function(tiny_model, scheme)
        warm = warm_prob_fn(data[:position])
        cold = cold_prob_fn(data[:position])
        assert np.array_equal(warm, cold)


def test_calling_twice_gives_identical_probabilities(
    scheme: type[ContextScheme],
    tiny_model: Transformer,
    random_bytes: Callable[[int], bytes],
) -> None:
    prob_fn = make_probability_function(tiny_model, scheme)
    prefix = np.frombuffer(random_bytes(40), dtype=np.uint8)

    first = prob_fn(prefix)
    second = prob_fn(prefix)

    assert np.array_equal(first, second)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_probabilities_are_close_to_cpu(
    scheme: type[ContextScheme],
    tiny_model: Transformer,
    random_bytes: Callable[[int], bytes],
) -> None:
    cpu_prob_fn = make_probability_function(tiny_model, scheme)
    gpu_model = copy.deepcopy(tiny_model).to("cuda")
    gpu_prob_fn = make_probability_function(gpu_model, scheme)
    data = np.frombuffer(random_bytes(60), dtype=np.uint8)

    for position in range(len(data)):
        cpu = cpu_prob_fn(data[:position])
        gpu = gpu_prob_fn(data[:position])

        # Different devices round differently, by less than float32 epsilon
        assert np.allclose(cpu, gpu, rtol=0, atol=float(np.finfo(np.float32).eps))
