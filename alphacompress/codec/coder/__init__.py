from alphacompress.codec.coder._ans import AnsCoder
from alphacompress.codec.coder._base import Coder
from alphacompress.codec.coder._range import RangeCoder

# Maps the name stored in the container header to its coder.
CODERS: dict[str, type[Coder]] = {coder.name: coder for coder in (AnsCoder, RangeCoder)}

__all__ = ["CODERS", "AnsCoder", "Coder", "RangeCoder"]
