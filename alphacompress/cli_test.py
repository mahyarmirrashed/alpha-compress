# pyright: reportUnknownMemberType=false
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch
from click.testing import Result
from typer.testing import CliRunner

from alphacompress.cli import app
from alphacompress.models import checkpoint
from alphacompress.models.transformer import Transformer, TransformerConfig

_TINY = TransformerConfig(context_length=16, d_model=16, head_count=2, layer_count=2)

Invoke = Callable[[str, *tuple[Path | str, ...]], Result]


@pytest.fixture
def invoke() -> Invoke:
    def run(command: str, *arguments: Path | str) -> Result:
        return CliRunner().invoke(app, [command, *[str(item) for item in arguments]])

    return run


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    path = tmp_path / "model.pt"
    _ = torch.manual_seed(0)
    checkpoint.save(Transformer(_TINY), path)
    return path


@pytest.fixture
def original(tmp_path: Path) -> Path:
    path = tmp_path / "original.txt"
    _ = path.write_bytes(b"hello hello hello world" * 5)
    return path


@pytest.fixture
def other_model_path(tmp_path: Path) -> Path:
    path = tmp_path / "other.pt"
    _ = torch.manual_seed(1)
    checkpoint.save(Transformer(_TINY), path)
    return path


@pytest.fixture(autouse=True)
def restore_torch_settings() -> Iterator[None]:
    # The callback sets this process-wide, which would leak into other tests
    deterministic = torch.are_deterministic_algorithms_enabled()

    yield

    torch.use_deterministic_algorithms(deterministic)


def test_coder_and_scheme_options(
    invoke: Invoke, tmp_path: Path, model_path: Path, original: Path
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"

    compressed = invoke(
        "compress", original, packed, "--model", model_path, "--coder", "ans"
    )
    _ = invoke("decompress", packed, restored, "--model", model_path)

    assert compressed.exit_code == 0
    assert restored.read_bytes() == original.read_bytes()


def test_compress_then_decompress(
    invoke: Invoke, tmp_path: Path, model_path: Path, original: Path
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"

    compressed = invoke("compress", original, packed, "--model", model_path)
    decompressed = invoke("decompress", packed, restored, "--model", model_path)

    assert compressed.exit_code == 0
    assert decompressed.exit_code == 0
    assert restored.read_bytes() == original.read_bytes()


def test_decompress_with_the_wrong_model_fails_cleanly(
    invoke: Invoke,
    tmp_path: Path,
    model_path: Path,
    other_model_path: Path,
    original: Path,
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"
    _ = invoke("compress", original, packed, "--model", model_path)

    result = invoke("decompress", packed, restored, "--model", other_model_path)

    assert result.exit_code == 1
    assert "model id mismatch" in result.output
    assert not restored.exists()


def test_missing_input_fails_before_any_work(
    invoke: Invoke, tmp_path: Path, model_path: Path
) -> None:
    packed = tmp_path / "packed.acmp"

    result = invoke("compress", tmp_path / "missing.txt", packed, "--model", model_path)

    assert result.exit_code == 2
    assert not packed.exists()


def test_missing_model_fails_before_any_work(
    invoke: Invoke, tmp_path: Path, original: Path
) -> None:
    packed = tmp_path / "packed.acmp"

    result = invoke("compress", original, packed, "--model", tmp_path / "none.pt")

    assert result.exit_code == 2
    assert not packed.exists()


def test_output_in_a_missing_directory_fails_before_any_work(
    invoke: Invoke, tmp_path: Path, model_path: Path, original: Path
) -> None:
    missing = tmp_path / "missing"

    compressed = invoke("compress", original, missing / "out", "--model", model_path)
    decompressed = invoke(
        "decompress", original, missing / "out", "--model", model_path
    )

    assert compressed.exit_code == 2
    assert decompressed.exit_code == 2
    assert "is not a directory" in compressed.output
    assert "is not a directory" in decompressed.output


def test_unknown_coder_and_scheme_are_usage_errors(
    invoke: Invoke, tmp_path: Path, model_path: Path, original: Path
) -> None:
    packed = tmp_path / "packed.acmp"

    coder = invoke("compress", original, packed, "--model", model_path, "--coder", "x")
    scheme = invoke(
        "compress", original, packed, "--model", model_path, "--scheme", "x"
    )

    assert coder.exit_code == 2
    assert scheme.exit_code == 2
    assert "ans" in coder.output
    assert "sliding" in scheme.output
    assert not packed.exists()
