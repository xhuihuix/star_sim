"""加载 v1 二进制星表或生成合成星表。"""

from __future__ import annotations

import json
import os
import struct
from math import prod
from pathlib import Path

import numpy as np

from .types import StarCatalog


_PREFIX = struct.Struct("<8sQ")
_ALIGNMENT = 64
_DTYPES = {
    "int32": np.dtype("<i4"),
    "int64": np.dtype("<i8"),
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
}
_CATALOG_FIELDS = {"id": "int64", "mag": "float64", "dir_icrf": "float64"}


def _tensor_layout(
    tensors: object, data_start: int, file_size: int
) -> dict[str, tuple[np.dtype, tuple[int, ...], int, int]]:
    if not isinstance(tensors, dict):
        raise ValueError("Missing SCAT tensors")
    layout = {}
    spans = []
    for name, spec in tensors.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid SCAT tensor descriptor: {name}")
        dtype_name = spec.get("dtype")
        if not isinstance(dtype_name, str) or dtype_name not in _DTYPES:
            raise ValueError(f"Invalid SCAT tensor dtype: {name}")
        dtype = _DTYPES[dtype_name]
        shape = spec.get("shape")
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError(f"Invalid SCAT tensor shape: {name}")
        offset, nbytes = spec.get("offset"), spec.get("nbytes")
        if type(nbytes) is not int or nbytes != prod(shape) * dtype.itemsize:
            raise ValueError(f"Invalid SCAT tensor nbytes: {name}")
        if type(offset) is not int or offset < data_start or offset % _ALIGNMENT:
            raise ValueError(f"Invalid SCAT tensor offset: {name}")
        if offset + nbytes > file_size:
            raise ValueError(f"Truncated SCAT tensor: {name}")
        if nbytes:
            spans.append((offset, offset + nbytes))
        layout[name] = (dtype, tuple(shape), offset, nbytes)

    end = data_start
    for start, stop in sorted(spans):
        if start < end:
            raise ValueError("Overlapping SCAT tensors")
        end = stop
    if max((offset + nbytes for _, _, offset, nbytes in layout.values()), default=end) != file_size:
        raise ValueError("SCAT file size does not match tensor layout")
    return layout


def load_binary_catalog(path: str | Path) -> StarCatalog:
    """读取 .scat 星表，保留文件中的星等顺序和惯性方向。"""
    with Path(path).open("rb") as file:
        file_size = os.fstat(file.fileno()).st_size
        prefix = file.read(_PREFIX.size)
        if len(prefix) != _PREFIX.size:
            raise ValueError("Truncated SCAT prefix")
        magic, header_size = _PREFIX.unpack(prefix)
        if magic != b"SCAT0001":
            raise ValueError(f"Invalid SCAT magic: {magic!r}")
        header_end = _PREFIX.size + header_size
        if header_end > file_size:
            raise ValueError("Truncated SCAT JSON header")
        header = json.loads(file.read(header_size).decode("utf-8"))
        if not isinstance(header, dict) or header.get("format") != "star_catalog":
            raise ValueError("Invalid SCAT format")
        if header.get("version", 1) != 1 or header.get("endianness", "little") != "little":
            raise ValueError("Expected a v1 little-endian SCAT catalog")

        data_start = (header_end + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        layout = _tensor_layout(header.get("tensors"), data_start, file_size)
        for name, dtype in _CATALOG_FIELDS.items():
            if name not in layout or layout[name][0] != _DTYPES[dtype]:
                raise ValueError(f"Missing SCAT tensor or incorrect dtype: {name}")

        id_shape = layout["id"][1]
        if (
            len(id_shape) != 1
            or layout["mag"][1] != id_shape
            or layout["dir_icrf"][1] != (*id_shape, 3)
        ):
            raise ValueError("Invalid SCAT star catalog tensor shapes")

        arrays = {}
        for name in _CATALOG_FIELDS:
            dtype, shape, offset, nbytes = layout[name]
            file.seek(offset)
            data = bytearray(nbytes)
            if file.readinto(data) != nbytes:
                raise ValueError(f"Truncated SCAT tensor: {name}")
            arrays[name] = np.frombuffer(data, dtype=dtype).reshape(shape)

    return StarCatalog(ids=arrays["id"], mags=arrays["mag"], dirs_icrf=arrays["dir_icrf"])


def generate_synthetic_catalog(
    num_stars: int = 4000,
    min_mag: float = 0.5,
    max_mag: float = 7.5,
    seed: int = 0,
) -> StarCatalog:
    """生成均匀分布于全天球的合成星表（按近似指数光度分布，按星等升序排列）。"""
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(num_stars, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    # 近似天文学星等分布 N(<m) ~ 10^(0.45 * m)
    u = rng.uniform(0.0, 1.0, size=num_stars)
    alpha = 0.45 * np.log(10.0)
    lo = np.exp(alpha * min_mag)
    hi = np.exp(alpha * max_mag)
    mags = np.log(lo + u * (hi - lo)) / alpha
    ids = np.arange(1, num_stars + 1, dtype=np.int64)

    order = np.argsort(mags, kind="mergesort")
    return StarCatalog(ids=ids[order], mags=mags[order], dirs_icrf=vecs[order])
