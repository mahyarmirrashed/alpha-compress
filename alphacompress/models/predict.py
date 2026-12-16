# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor

from alphacompress.codec.probability_functions import ProbabilityFunction
from alphacompress.models.cached_forward import CachedForward
from alphacompress.models.context import ContextScheme
from alphacompress.models.transformer import START_TOKEN, Transformer


def make_probability_function(
    model: Transformer, scheme: type[ContextScheme]
) -> ProbabilityFunction:
    _ = model.eval()

    # The cache is NumPy, so a model on a GPU runs the whole window in torch
    device = next(model.parameters()).device
    use_cache = scheme.cacheable and device.type == "cpu"
    cached_forward = CachedForward(model) if use_cache else None

    def prob_fn(prefix: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
        context_length = model.config.context_length
        context = scheme.context(prefix, context_length=context_length)

        # Put the start token before the context
        start = np.array([START_TOKEN], dtype=np.int64)
        tokens = np.concatenate([start, context.astype(np.int64)])

        # Predict logits for the last position
        if cached_forward is not None:
            last_logits = torch.from_numpy(cached_forward.last_logits(tokens))
        else:
            with torch.inference_mode():
                batch = torch.from_numpy(tokens).unsqueeze(0).to(device)
                logits: Tensor = model(batch)
            last_logits = logits[0, -1]
        probabilities = F.softmax(last_logits, dim=-1)

        result: npt.NDArray[np.float64] = probabilities.cpu().numpy().astype(np.float64)
        return result

    return prob_fn
