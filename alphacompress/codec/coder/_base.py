from abc import ABC, abstractmethod
from typing import ClassVar

import constriction
import numpy as np
import numpy.typing as npt

from alphacompress.codec.probability_functions import ProbabilityFunction
from alphacompress.codec.quantize import quantize, to_coder_probabilities


class Coder(ABC):
    # Stored in the container header, so never change it for an existing coder.
    name: ClassVar[str]

    @staticmethod
    @abstractmethod
    def decode(
        data: bytes, count: int, prob_fn: ProbabilityFunction
    ) -> npt.NDArray[np.uint8]: ...

    @staticmethod
    @abstractmethod
    def encode(
        symbols: npt.NDArray[np.uint8], prob_fn: ProbabilityFunction
    ) -> bytes: ...


def build_model(
    prob_fn: ProbabilityFunction, context: npt.NDArray[np.uint8]
) -> constriction.stream.model.Categorical:
    probabilities = prob_fn(context)
    frequencies = quantize(probabilities)
    coder_probabilities = to_coder_probabilities(frequencies)
    return constriction.stream.model.Categorical(coder_probabilities, perfect=True)
