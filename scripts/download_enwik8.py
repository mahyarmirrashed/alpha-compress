import hashlib
import urllib.request
import zipfile
from pathlib import Path

_ARCHIVE_PATH = Path("data/enwik8.zip")
_KEPT_BYTES = 10_000_000
_MD5 = "a1fa5ffddb56f4953e226637dabbb36a"
_OUTPUT_PATH = Path("data/enwik8_10mb")
_URL = "https://mattmahoney.net/dc/enwik8.zip"


def main() -> None:
    _OUTPUT_PATH.parent.mkdir(exist_ok=True)

    if not _ARCHIVE_PATH.exists():
        print(f"downloading {_URL}")
        _ = urllib.request.urlretrieve(_URL, _ARCHIVE_PATH)

    with zipfile.ZipFile(_ARCHIVE_PATH) as archive:
        full = archive.read("enwik8")

    digest = hashlib.md5(full, usedforsecurity=False).hexdigest()
    if digest != _MD5:
        raise SystemExit(f"md5 mismatch: got {digest}, expected {_MD5}")

    _ = _OUTPUT_PATH.write_bytes(full[:_KEPT_BYTES])
    print(f"wrote {_KEPT_BYTES} bytes to {_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
