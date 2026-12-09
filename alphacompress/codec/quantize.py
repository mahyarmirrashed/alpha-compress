import numpy as np
import numpy.typing as npt

TOTAL_FREQUENCY = 1 << 16


def quantize(probabilities: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    count = len(probabilities)
    normalized: npt.NDArray[np.float64] = probabilities / np.sum(probabilities)

    # Reserve one count per symbol, then share the rest in proportion.
    spread: npt.NDArray[np.float64] = normalized * (TOTAL_FREQUENCY - count)
    rounded_down: npt.NDArray[np.float64] = np.floor(spread)
    frequencies: npt.NDArray[np.int64] = rounded_down.astype(np.int64) + 1

    # Rounding down leaves fewer than `count` counts. Give them to the top symbol.
    leftover = TOTAL_FREQUENCY - int(np.sum(frequencies))
    top_symbol = int(np.argmax(frequencies))
    frequencies[top_symbol] += leftover
    return frequencies


def to_coder_probabilities(
    frequencies: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Divides by a power of two, so every float is exact."""
    coder_probabilities: npt.NDArray[np.float64] = frequencies / TOTAL_FREQUENCY
    return coder_probabilities
