from alphacompress.models.context._base import ContextScheme
from alphacompress.models.context._blocks import FixedBlocksScheme
from alphacompress.models.context._overlapping import OverlappingBlocksScheme
from alphacompress.models.context._sliding import SlidingWindowScheme

# Maps the name stored in the container header to its scheme.
SCHEMES: dict[str, type[ContextScheme]] = {
    scheme.name: scheme
    for scheme in (FixedBlocksScheme, OverlappingBlocksScheme, SlidingWindowScheme)
}

__all__ = [
    "SCHEMES",
    "ContextScheme",
    "FixedBlocksScheme",
    "OverlappingBlocksScheme",
    "SlidingWindowScheme",
]
