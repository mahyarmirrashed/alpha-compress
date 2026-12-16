from pathlib import Path

import numpy as np
import torch
import typer

from alphacompress.codec import probability_functions
from alphacompress.codec.coder import RangeCoder
from alphacompress.models import checkpoint
from alphacompress.models import train as training

_CHECKPOINT_PATH = Path("runs/model.pt")
_DATA_PATH = Path("data/enwik8_10mb")

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    torch.use_deterministic_algorithms(True)


@app.command()
def compress(input_path: Path) -> None:
    data = np.fromfile(input_path, dtype=np.uint8)
    if len(data) == 0:
        raise typer.BadParameter("input is empty")

    prob_fn = probability_functions.fit_histogram(data)
    compressed = RangeCoder.encode(data, prob_fn)

    bits_per_byte = 8 * len(compressed) / len(data)
    print("model: order-0 histogram fit on the input, table not counted")
    print(f"original: {len(data)} bytes")
    print(f"compressed: {len(compressed)} bytes")
    print(f"bits per byte: {bits_per_byte:.3f}")


@app.command("train")
def train_command(*, steps: int = 5_000, out: Path = _CHECKPOINT_PATH) -> None:
    data = np.fromfile(_DATA_PATH, dtype=np.uint8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = training.TrainConfig(steps=steps, device=device)

    result = training.train(config, data)
    checkpoint.save(result.model, out)

    print(f"validation: {result.validation_bits_per_byte:.3f} bpb")
    print(f"saved: {out}")
