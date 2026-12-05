import json
import struct

import pytest


@pytest.fixture
def scat_bytes() -> bytes:
    """Small v1 catalog with explicit little-endian payloads and offsets."""
    tensors = {
        "id": {"dtype": "int64", "shape": [2], "offset": 512, "nbytes": 16},
        "mag": {"dtype": "float64", "shape": [2], "offset": 576, "nbytes": 16},
        "dir_icrf": {"dtype": "float64", "shape": [2, 3], "offset": 640, "nbytes": 48},
    }
    header = json.dumps({"format": "star_catalog", "tensors": tensors}).encode("utf-8")
    prefix = struct.pack("<8sQ", b"SCAT0001", len(header))
    data = bytearray(688)
    data[:len(prefix + header)] = prefix + header
    struct.pack_into("<2q", data, 512, 11, 22)
    struct.pack_into("<2d", data, 576, 1.0, 2.0)
    struct.pack_into("<6d", data, 640, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    return bytes(data)
