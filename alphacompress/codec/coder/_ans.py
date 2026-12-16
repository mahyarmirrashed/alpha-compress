from typing import final, override

import constriction
import numpy as np
import numpy.typing as npt

from alphacompress.codec.coder._base import Coder, build_model
from alphacompress.codec.probability_functions import ProbabilityFunction


@final
class AnsCoder(Coder):
    name = "ans"

    @staticmethod
    @override
    def decode(
        data: bytes, count: int, prob_fn: ProbabilityFunction
    ) -> npt.NDArray[np.uint8]:
        words = np.frombuffer(data, dtype="<u4").astype(np.uint32)
        decoder = constriction.stream.stack.AnsCoder(words)

        symbols = np.zeros(count, dtype=np.uint8)
        for position in range(count):
            model = build_model(prob_fn, symbols[:position])
            symbols[position] = decoder.decode(model)
        return symbols

    @staticmethod
    @override
    def encode(symbols: npt.NDArray[np.uint8], prob_fn: ProbabilityFunction) -> bytes:
        encoder = constriction.stream.stack.AnsCoder()

        # Last in, first out: push the last symbol first so decoding runs forward
        for position in reversed(range(len(symbols))):
            model = build_model(prob_fn, symbols[:position])
            encoder.encode_reverse(symbols.item(position), model)

        words = encoder.get_compressed()
        return words.astype("<u4").tobytes()
