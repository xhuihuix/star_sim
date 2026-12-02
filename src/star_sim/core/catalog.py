"""星表加载（支持 HIP .mat 星表与合成星表生成）。"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import scipy.io
from .types import StarCatalog


def load_mat_catalog(path: str | Path) -> StarCatalog:
    """加载 MATLAB 黑体星表（如 hip_vmag7.5_vi_blackbody_700_1100nm.mat），按星等升序返回。"""
    mat = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    cat = mat["catalog"]
    ids = np.asarray(cat.id, dtype=np.int64).ravel()
    mags = np.asarray(cat.mag, dtype=np.float64).ravel()
    dirs = np.asarray(cat.dir_icrf, dtype=np.float64)

    order = np.argsort(mags, kind="mergesort")
    dirs_sorted = dirs[order]
    dirs_sorted /= np.linalg.norm(dirs_sorted, axis=1, keepdims=True)
    return StarCatalog(ids=ids[order], mags=mags[order], dirs_icrf=dirs_sorted)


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
