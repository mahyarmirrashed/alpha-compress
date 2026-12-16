from typing import final, override

import numpy as np
import numpy.typing as npt

from alphacompress.models.context._base import ContextScheme


@final
class SlidingWindowScheme(ContextScheme):
    name = "sliding"
    cacheable = False

    @staticmethod
    @override
    def context(
        prefix: npt.NDArray[np.uint8], *, context_length: int
    ) -> npt.NDArray[np.uint8]:
        byte_count = context_length - 1
        return prefix[-byte_count:]
