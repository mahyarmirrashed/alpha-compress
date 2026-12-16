import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).parent.parent


def test_compress_is_identical_across_processes(
    tmp_path: Path, model_path: Path, input_path: Path
) -> None:
    first = tmp_path / "first.acmp"
    second = tmp_path / "second.acmp"

    _run("compress", input_path, first, "--model", model_path)
    _run("compress", input_path, second, "--model", model_path)

    assert first.read_bytes() == second.read_bytes()


def test_decompress_in_a_new_process_restores_the_input(
    tmp_path: Path, model_path: Path, input_path: Path
) -> None:
    packed = tmp_path / "packed.acmp"
    restored = tmp_path / "restored.txt"

    _run("compress", input_path, packed, "--model", model_path)
    _run("decompress", packed, restored, "--model", model_path)

    assert restored.read_bytes() == input_path.read_bytes()


def _run(*arguments: Path | str) -> None:
    command = [sys.executable, "-m", "alphacompress", *map(str, arguments)]
    _ = subprocess.run(command, check=True, cwd=_REPO_ROOT)
