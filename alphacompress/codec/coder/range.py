from typing import final, override

import constriction
import numpy as np
import numpy.typing as npt

from alphacompress.codec.coder._base import Coder, build_model
from alphacompress.codec.probability_functions import ProbabilityFunction


@final
class RangeCoder(Coder):
    name = "range"

    @staticmethod
    @override
    def decode(
        data: bytes, count: int, prob_fn: ProbabilityFunction
    ) -> npt.NDArray[np.uint8]:
        words = np.frombuffer(data, dtype="<u4").astype(np.uint32)
        decoder = constriction.stream.queue.RangeDecoder(words)

        symbols = np.zeros(count, dtype=np.uint8)
        for position in range(count):
            model = build_model(prob_fn, symbols[:position])
            symbols[position] = decoder.decode(model)
        return symbols

    @staticmethod
    @override
    def encode(symbols: npt.NDArray[np.uint8], prob_fn: ProbabilityFunction) -> bytes:
        encoder = constriction.stream.queue.RangeEncoder()

        for position in range(len(symbols)):
            model = build_model(prob_fn, symbols[:position])
            encoder.encode(symbols.item(position), model)

        words = encoder.get_compressed()
        return words.astype("<u4").tobytes()
