from collections.abc import Callable

import numpy as np
import numpy.typing as npt

# Maps the symbols so far to a probability table over the next symbol.
ProbabilityFunction = Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.float64]]


def fit_histogram(sample: npt.NDArray[np.uint8]) -> ProbabilityFunction:
    counts: npt.NDArray[np.int64] = np.bincount(sample, minlength=256)
    probabilities: npt.NDArray[np.float64] = counts / np.sum(counts)

    def prob_fn(_context: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
        return probabilities

    return prob_fn


def uniform(_context: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
    return np.full(256, 1 / 256)
