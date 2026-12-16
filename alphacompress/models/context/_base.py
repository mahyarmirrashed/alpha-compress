from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
import numpy.typing as npt


class ContextScheme(ABC):
    # Stored in the container header, so never change it for an existing scheme.
    name: ClassVar[str]
    # True if the context never slides, so cached keys and values stay valid
    cacheable: ClassVar[bool]

    @staticmethod
    @abstractmethod
    def context(
        prefix: npt.NDArray[np.uint8], *, context_length: int
    ) -> npt.NDArray[np.uint8]:
        """The bytes the model sees, with one slot left for the start token."""
