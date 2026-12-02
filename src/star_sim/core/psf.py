"""二维高斯 erf 像素积分 PSF 模块（见 specs/01_SIMULATOR.md）。"""

from __future__ import annotations

import numpy as np
from scipy.special import erf


def pixel_integrated_psf_1d(delta_px: np.ndarray, sigma_px: float) -> np.ndarray:
    """一维高斯像素积分：delta_px 为像素中心相对星点中心的偏移 (i - x0)。"""
    scale = np.sqrt(2.0) * float(sigma_px)
    return 0.5 * (erf((delta_px + 0.5) / scale) - erf((delta_px - 0.5) / scale))


def pixel_integrated_psf_2d(
    subpixel_dx: float,
    subpixel_dy: float,
    sigma_px: float,
    radius_px: int,
) -> np.ndarray:
    """生成 (2r+1, 2r+1) 二维像素积分 PSF 模板。"""
    offsets = np.arange(-radius_px, radius_px + 1, dtype=np.float64)
    hx = pixel_integrated_psf_1d(offsets + subpixel_dx, sigma_px)
    hy = pixel_integrated_psf_1d(offsets + subpixel_dy, sigma_px)
    return np.outer(hy, hx)


def centered_psf_norm(sigma_px: float, radius_px: int = 12) -> float:
    """亚像素居中时二维像素积分 PSF 的 L2 范数 ||h||_2。"""
    h = pixel_integrated_psf_2d(0.0, 0.0, sigma_px, radius_px)
    return float(np.linalg.norm(h))
