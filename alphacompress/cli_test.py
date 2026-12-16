# pyright: reportUnknownMemberType=false
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from alphacompress.cli import app
from alphacompress.codec import container
from alphacompress.models import checkpoint
from alphacompress.models.transformer import Transformer

if TYPE_CHECKING:
    from click.testing import Result

Invoke = Callable[[str, *tuple[Path | str, ...]], "Result"]


@pytest.fixture
def invoke() -> Invoke:
    def run(command: str, *arguments: Path | str) -> "Result":
        return CliRunner().invoke(app, [command, *[str(item) for item in arguments]])

    return run


@pytest.fixture
def model_path(tmp_path: Path, tiny_model: Transformer) -> Path:
    path = tmp_path / "model.pt"
    checkpoint.save(tiny_model, path)
    return path


@pytest.fixture
def other_model_path(
    tmp_path: Path, make_tiny_model: Callable[[int], Transformer]
) -> Path:
    path = tmp_path / "other.pt"
    checkpoint.save(make_tiny_model(1), path)
    return path


def test_missing_input(invoke: Invoke, tmp_path: Path, model_path: Path) -> None:
    packed = tmp_path / "packed.acmp"

    result = invoke("compress", tmp_path / "missing.txt", packed, "--model", model_path)

    assert result.exit_code == 2
    assert not packed.exists()


def test_missing_model(invoke: Invoke, tmp_path: Path, input_path: Path) -> None:
    packed = tmp_path / "packed.acmp"

    result = invoke("compress", input_path, packed, "--model", tmp_path / "none.pt")

    assert result.exit_code == 2
    assert not packed.exists()


def test_missing_output_directory(
    invoke: Invoke, tmp_path: Path, model_path: Path, input_path: Path
) -> None:
    missing = tmp_path / "missing"

    compressed = invoke("compress", input_path, missing / "out", "--model", model_path)
    decompressed = invoke(
        "decompress", input_path, missing / "out", "--model", model_path
    )

    assert compressed.exit_code == 2
    assert decompressed.exit_code == 2
    assert "is not a directory" in compressed.output
    assert "is not a directory" in decompressed.output


def test_compress_then_decompress(
    invoke: Invoke, tmp_path: Path, model_path: Path, input_path: Path
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"

    compressed = invoke("compress", input_path, packed, "--model", model_path)
    decompressed = invoke("decompress", packed, restored, "--model", model_path)

    assert compressed.exit_code == 0
    assert decompressed.exit_code == 0
    assert restored.read_bytes() == input_path.read_bytes()


def test_unknown_coder_and_scheme_are_usage_errors(
    invoke: Invoke, tmp_path: Path, model_path: Path, input_path: Path
) -> None:
    packed = tmp_path / "packed.acmp"

    coder = invoke(
        "compress", input_path, packed, "--model", model_path, "--coder", "x"
    )
    scheme = invoke(
        "compress", input_path, packed, "--model", model_path, "--scheme", "x"
    )

    assert coder.exit_code == 2
    assert scheme.exit_code == 2
    assert "ans" in coder.output
    assert "sliding" in scheme.output
    assert not packed.exists()


def test_coder_option(
    invoke: Invoke,
    tmp_path: Path,
    model_path: Path,
    input_path: Path,
    tiny_model: Transformer,
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"

    compressed = invoke(
        "compress", input_path, packed, "--model", model_path, "--coder", "ans"
    )
    _ = invoke("decompress", packed, restored, "--model", model_path)

    model_id = tiny_model.digest()[: container.IDENTIFIER_SIZE]
    unpacked = container.unpack(packed.read_bytes(), model_id=model_id)
    assert compressed.exit_code == 0
    assert unpacked.coder_name == "ans"
    assert restored.read_bytes() == input_path.read_bytes()


def test_scheme_option(
    invoke: Invoke,
    tmp_path: Path,
    model_path: Path,
    input_path: Path,
    tiny_model: Transformer,
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"

    compressed = invoke(
        "compress", input_path, packed, "--model", model_path, "--scheme", "blocks"
    )
    _ = invoke("decompress", packed, restored, "--model", model_path)

    model_id = tiny_model.digest()[: container.IDENTIFIER_SIZE]
    unpacked = container.unpack(packed.read_bytes(), model_id=model_id)
    assert compressed.exit_code == 0
    assert unpacked.scheme_name == "blocks"
    assert restored.read_bytes() == input_path.read_bytes()


def test_wrong_model_is_rejected(
    invoke: Invoke,
    tmp_path: Path,
    model_path: Path,
    other_model_path: Path,
    input_path: Path,
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"
    _ = invoke("compress", input_path, packed, "--model", model_path)

    result = invoke("decompress", packed, restored, "--model", other_model_path)

    assert result.exit_code == 1
    assert "model id mismatch" in result.output
    assert not restored.exists()
