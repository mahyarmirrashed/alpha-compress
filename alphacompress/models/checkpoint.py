# pyright: reportAny=false, reportPrivateImportUsage=false, reportUnknownMemberType=false
import dataclasses
from pathlib import Path

import torch
from torch import Tensor

from alphacompress.models.transformer import Transformer, TransformerConfig


def load(path: Path) -> Transformer:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    config = TransformerConfig(**checkpoint["config"])
    model = Transformer(config)
    _ = model.load_state_dict(checkpoint["weights"])
    _ = model.eval()
    return model


def save(model: Transformer, path: Path) -> None:
    weights: dict[str, Tensor] = {}
    for name, value in model.state_dict().items():
        weights[name] = value.cpu()

    checkpoint = {"config": dataclasses.asdict(model.config), "weights": weights}

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
