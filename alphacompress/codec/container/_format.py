import struct

MAGIC = b"ACMP"
VERSION = 1

# Each code is a type, and a number in front is its size in bytes.
_HEADER_FIELDS = [
    "<",  # little endian, no padding
    "4s",  # magic
    "B",  # version
    "8s",  # coder name
    "8s",  # model id
    "Q",  # original length
    "Q",  # payload size
    "32s",  # original sha256
]
HEADER = struct.Struct("".join(_HEADER_FIELDS))
