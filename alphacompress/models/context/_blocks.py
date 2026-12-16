from typing import final, override

import numpy as np
import numpy.typing as npt

from alphacompress.models.context._base import ContextScheme


@final
class FixedBlocksScheme(ContextScheme):
    name = "blocks"
    cacheable = True

    @staticmethod
    @override
    def context(
        prefix: npt.NDArray[np.uint8], *, context_length: int
    ) -> npt.NDArray[np.uint8]:
        block_length = context_length - 1
        block_start = len(prefix) // block_length * block_length
        return prefix[block_start:]
