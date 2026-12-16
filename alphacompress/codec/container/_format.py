import hashlib
import struct

MAGIC = b"ACMP"
VERSION = 3

# The size of each identifier field: the coder name, scheme name and model id
IDENTIFIER_SIZE = 8
_SHA256_SIZE = hashlib.sha256().digest_size

# Each code is a type, and a number in front is its size in bytes.
_HEADER_FIELDS = [
    "<",  # little endian, no padding
    f"{len(MAGIC)}s",  # magic
    "B",  # version
    f"{IDENTIFIER_SIZE}s",  # coder name
    f"{IDENTIFIER_SIZE}s",  # context scheme name
    f"{IDENTIFIER_SIZE}s",  # model id
    "Q",  # original length
    "Q",  # payload size
    f"{_SHA256_SIZE}s",  # original sha256
]
HEADER_BODY = struct.Struct("".join(_HEADER_FIELDS))

# The CRC32 of the body, so a corrupted field is caught before any decoding
HEADER_CHECKSUM = struct.Struct("<I")
HEADER_SIZE = HEADER_BODY.size + HEADER_CHECKSUM.size
