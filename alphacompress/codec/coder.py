from collections.abc import Callable

import constriction
import numpy as np
import numpy.typing as npt

from alphacompress.codec.quantize import quantize, to_coder_probabilities

# Maps the symbols so far to a probability table over the next symbol.
ProbabilityFunction = Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.float64]]


def decode(
    data: bytes, count: int, prob_fn: ProbabilityFunction
) -> npt.NDArray[np.uint8]:
    words = np.frombuffer(data, dtype="<u4").astype(np.uint32)
    decoder = constriction.stream.queue.RangeDecoder(words)

    symbols = np.zeros(count, dtype=np.uint8)
    for position in range(count):
        model = _model(prob_fn, symbols[:position])
        symbols[position] = decoder.decode(model)
    return symbols


def encode(symbols: npt.NDArray[np.uint8], prob_fn: ProbabilityFunction) -> bytes:
    encoder = constriction.stream.queue.RangeEncoder()

    for position in range(len(symbols)):
        model = _model(prob_fn, symbols[:position])
        encoder.encode(symbols.item(position), model)

    words = encoder.get_compressed()
    return words.astype("<u4").tobytes()


def _model(
    prob_fn: ProbabilityFunction, context: npt.NDArray[np.uint8]
) -> constriction.stream.model.Categorical:
    probabilities = prob_fn(context)
    frequencies = quantize(probabilities)
    coder_probabilities = to_coder_probabilities(frequencies)
    return constriction.stream.model.Categorical(coder_probabilities, perfect=True)
