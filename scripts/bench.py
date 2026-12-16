# pyright: reportPrivateImportUsage=false
import functools
import math
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import numpy.typing as npt
import torch
import typer
import zstandard

from alphacompress.cli import CHECKPOINT_PATH, DATA_PATH
from alphacompress.codec.coder import CODERS, Coder
from alphacompress.codec.container import HEADER_SIZE
from alphacompress.codec.probability_functions import ProbabilityFunction
from alphacompress.codec.quantize import TOTAL_FREQUENCY, quantize
from alphacompress.models import checkpoint
from alphacompress.models.context import SCHEMES, ContextScheme
from alphacompress.models.predict import make_probability_function
from alphacompress.models.train import TrainConfig
from alphacompress.models.transformer import Transformer


@dataclass(frozen=True)
class _Row:
    name: str
    theoretical_bits_per_byte: float | None
    actual_bits_per_byte: float
    weights_bits_per_byte: float | None
    encode_kilobytes_per_second: float
    decode_kilobytes_per_second: float


def main(
    *,
    byte_count: Annotated[int, typer.Option("--bytes")] = 20_000,
    model: Path = CHECKPOINT_PATH,
    coders: Annotated[list[str] | None, typer.Option("--coder")] = None,
    schemes: Annotated[list[str] | None, typer.Option("--scheme")] = None,
    device: str = "cpu",
    skip_baselines: bool = False,
) -> None:
    """compares zlib, zstd and the neural coders on validation bytes.

    slow: sliding costs about 7.6 ms per byte on one thread, so run it on the vm.
    on cuda, the block schemes run the whole window in torch, with no cache
    """
    if device not in ("cpu", "cuda"):
        raise typer.BadParameter(f"unknown device {device!r}, known: cpu, cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise typer.BadParameter("cuda is not available")

    coder_names = coders or sorted(CODERS)
    scheme_names = schemes or sorted(SCHEMES)
    for coder_name in coder_names:
        if coder_name not in CODERS:
            known = ", ".join(sorted(CODERS))
            raise typer.BadParameter(f"unknown coder {coder_name!r}, known: {known}")
    for scheme_name in scheme_names:
        if scheme_name not in SCHEMES:
            known = ", ".join(sorted(SCHEMES))
            raise typer.BadParameter(f"unknown scheme {scheme_name!r}, known: {known}")

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # The first bytes of the validation region, which the model never trained on
    validation_bytes = TrainConfig().validation_bytes
    data = np.fromfile(DATA_PATH, dtype=np.uint8)[-validation_bytes:][:byte_count]

    rows: list[_Row] = []
    if not skip_baselines:
        rows.extend(_baselines(data))

    transformer = checkpoint.load(model).to(device)
    for coder_name in coder_names:
        for scheme_name in scheme_names:
            row = _neural(
                f"neural {coder_name} {scheme_name} {device}",
                data,
                transformer,
                SCHEMES[scheme_name],
                CODERS[coder_name],
            )
            rows.append(row)
            print(_format_row(row), flush=True)

    print(f"\n{len(data)} bytes of validation data\n")
    _print_table(rows)


def _baselines(data: npt.NDArray[np.uint8]) -> list[_Row]:
    raw = data.tobytes()
    zstd_compressor = zstandard.ZstdCompressor(level=19)
    zstd_decompressor = zstandard.ZstdDecompressor()

    methods: list[tuple[str, Callable[[bytes], bytes], Callable[[bytes], bytes]]] = [
        ("zlib 9", functools.partial(zlib.compress, level=9), zlib.decompress),
        ("zstd 19", zstd_compressor.compress, zstd_decompressor.decompress),
    ]

    rows: list[_Row] = []
    for name, compress, decompress in methods:
        start = time.perf_counter()
        compressed = compress(raw)
        encode_seconds = time.perf_counter() - start

        start = time.perf_counter()
        decompressed = decompress(compressed)
        decode_seconds = time.perf_counter() - start

        assert decompressed == raw
        rows.append(
            _Row(
                name=name,
                theoretical_bits_per_byte=None,
                actual_bits_per_byte=8 * len(compressed) / len(raw),
                weights_bits_per_byte=None,
                encode_kilobytes_per_second=len(raw) / 1000 / encode_seconds,
                decode_kilobytes_per_second=len(raw) / 1000 / decode_seconds,
            )
        )
    return rows


def _format_optional(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _format_row(row: _Row) -> str:
    theoretical = _format_optional(row.theoretical_bits_per_byte)
    weights = _format_optional(row.weights_bits_per_byte)

    gap = None
    if row.theoretical_bits_per_byte is not None:
        gap = row.actual_bits_per_byte - row.theoretical_bits_per_byte

    return (
        f"{row.name:<26} {theoretical:>11} {row.actual_bits_per_byte:>9.4f} "
        f"{_format_optional(gap):>9} {weights:>14} "
        f"{row.encode_kilobytes_per_second:>10.3f} "
        f"{row.decode_kilobytes_per_second:>10.3f}"
    )


def _neural(
    name: str,
    data: npt.NDArray[np.uint8],
    transformer: Transformer,
    scheme: type[ContextScheme],
    coder: type[Coder],
) -> _Row:
    costs = np.zeros(len(data))

    # Each direction gets its own function, like compress and decompress do. Both
    # record the cost of every byte, so their speeds are comparable.
    encode_raw = make_probability_function(transformer, scheme)
    decode_raw = make_probability_function(transformer, scheme)

    # One call first, so one-time setup such as CUDA start-up is not timed
    _ = encode_raw(data[:0])
    _ = decode_raw(data[:0])

    encode_prob_fn = _recording(encode_raw, data, costs)
    decode_prob_fn = _recording(decode_raw, data, costs)

    start = time.perf_counter()
    payload = coder.encode(data, encode_prob_fn)
    encode_seconds = time.perf_counter() - start

    start = time.perf_counter()
    decoded = coder.decode(payload, len(data), decode_prob_fn)
    decode_seconds = time.perf_counter() - start

    if not np.array_equal(decoded, data):
        raise SystemExit(f"{name}: round trip failed")

    packed_size = HEADER_SIZE + len(payload)
    weight_bytes = sum(p.numel() * p.element_size() for p in transformer.parameters())
    return _Row(
        name=name,
        theoretical_bits_per_byte=float(np.sum(costs)) / len(data),
        actual_bits_per_byte=8 * packed_size / len(data),
        weights_bits_per_byte=8 * (packed_size + weight_bytes) / len(data),
        encode_kilobytes_per_second=len(data) / 1000 / encode_seconds,
        decode_kilobytes_per_second=len(data) / 1000 / decode_seconds,
    )


def _print_table(rows: list[_Row]) -> None:
    header = (
        f"{'method':<26} {'theoretical':>11} {'actual':>9} {'gap':>9} "
        f"{'with weights':>14} {'encode KB/s':>10} {'decode KB/s':>10}"
    )
    print(header)
    for row in rows:
        print(_format_row(row))


def _recording(
    prob_fn: ProbabilityFunction,
    data: npt.NDArray[np.uint8],
    costs: npt.NDArray[np.float64],
) -> ProbabilityFunction:
    """Stores the cost of each byte under the quantized table in `costs`."""

    def recording_prob_fn(prefix: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
        probabilities = prob_fn(prefix)
        frequencies = quantize(probabilities)
        position = len(prefix)
        costs[position] = -math.log2(
            frequencies.item(data.item(position)) / TOTAL_FREQUENCY
        )
        return probabilities

    return recording_prob_fn


if __name__ == "__main__":
    typer.run(main)
