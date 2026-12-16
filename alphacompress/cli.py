# pyright: reportPrivateImportUsage=false
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer

from alphacompress import compression
from alphacompress.codec.coder import CODERS
from alphacompress.models import checkpoint
from alphacompress.models import train as training
from alphacompress.models.context import SCHEMES

_CHECKPOINT_PATH = Path("runs/model.pt")
_DATA_PATH = Path("data/enwik8_10mb")

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    torch.use_deterministic_algorithms(True)


@app.command()
def compress(
    input_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Argument(dir_okay=False)],
    *,
    model: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = _CHECKPOINT_PATH,
    coder: str = "range",
    scheme: str = "sliding",
) -> None:
    if coder not in CODERS:
        known = ", ".join(sorted(CODERS))
        raise typer.BadParameter(f"unknown coder {coder!r}, known coders: {known}")
    if scheme not in SCHEMES:
        known = ", ".join(sorted(SCHEMES))
        raise typer.BadParameter(f"unknown scheme {scheme!r}, known schemes: {known}")
    if not output_path.parent.is_dir():
        raise typer.BadParameter(f"{output_path.parent} is not a directory")

    torch.set_num_threads(1)
    data = input_path.read_bytes()

    compressed = compression.compress(
        data, checkpoint.load(model), coder=CODERS[coder], scheme=SCHEMES[scheme]
    )
    _ = output_path.write_bytes(compressed)

    print(f"original: {len(data)} bytes")
    print(f"compressed: {len(compressed)} bytes")


@app.command()
def decompress(
    input_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output_path: Annotated[Path, typer.Argument(dir_okay=False)],
    *,
    model: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = _CHECKPOINT_PATH,
) -> None:
    if not output_path.parent.is_dir():
        raise typer.BadParameter(f"{output_path.parent} is not a directory")

    torch.set_num_threads(1)
    compressed = input_path.read_bytes()

    try:
        decompressed = compression.decompress(compressed, checkpoint.load(model))
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error
    _ = output_path.write_bytes(decompressed)

    print(f"decompressed: {len(decompressed)} bytes")


@app.command()
def train(*, steps: int = 5_000, out: Path = _CHECKPOINT_PATH) -> None:
    data = np.fromfile(_DATA_PATH, dtype=np.uint8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = training.TrainConfig(steps=steps, device=device)

    result = training.train(config, data)
    checkpoint.save(result.model, out)

    print(f"validation: {result.validation_bits_per_byte:.3f} bpb")
    print(f"saved: {out}")
