from typing import final, override

import numpy as np
import numpy.typing as npt

from alphacompress.models.context._base import ContextScheme


@final
class OverlappingBlocksScheme(ContextScheme):
    name = "overlap"
    cacheable = True

    @staticmethod
    @override
    def context(
        prefix: npt.NDArray[np.uint8], *, context_length: int
    ) -> npt.NDArray[np.uint8]:
        # Each block is step bytes of context, then step bytes it predicts.
        # The bytes predicted in one block are the context of the next. For
        # step 4:
        #
        #   block at a:  [ a b c d | e f g h ]  predicts e f g h
        #   block at e:  [ e f g h | i j k l ]  predicts i j k l
        #   block at i:  [ i j k l | m n o p ]  predicts m n o p
        step = (context_length - 1) // 2
        block_start = max(0, (len(prefix) - step) // step * step)
        return prefix[block_start:]
