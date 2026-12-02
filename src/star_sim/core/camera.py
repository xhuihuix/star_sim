"""相机正向投影与像素反投影（0-based 像素中心坐标，见 specs/00_OVERVIEW.md）。"""

from __future__ import annotations

import numpy as np
from .types import CameraModel


def _ep_eq_distortion(
    x_m: np.ndarray, y_m: np.ndarray, camera: CameraModel
) -> tuple[np.ndarray, np.ndarray]:
    if camera.ep1 == 0.0 and camera.ep2 == 0.0 and camera.eq1 == 0.0 and camera.eq2 == 0.0:
        return np.zeros_like(x_m), np.zeros_like(y_m)

    r2 = x_m * x_m + y_m * y_m
    radial = camera.eq1 * r2 + camera.eq2 * r2 * r2
    dx = x_m * radial + camera.ep1 * (r2 + 2.0 * x_m * x_m) + 2.0 * camera.ep2 * x_m * y_m
    dy = y_m * radial + camera.ep2 * (r2 + 2.0 * y_m * y_m) + 2.0 * camera.ep1 * x_m * y_m
    return dx, dy


def project_unit_rays(
    dirs_cam: np.ndarray, camera: CameraModel
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将相机系方向向量投影到 0-based 像素平面，返回 (xy_px, on_sensor, in_front)。"""
    arr = np.asarray(dirs_cam, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    unit = arr / np.maximum(norms, 1e-300)

    in_front = unit[:, 2] > 0.0
    xy = np.full((arr.shape[0], 2), np.nan, dtype=np.float64)

    if np.any(in_front):
        x_ideal = camera.focal_length_m * unit[in_front, 0] / unit[in_front, 2]
        y_ideal = camera.focal_length_m * unit[in_front, 1] / unit[in_front, 2]
        dx_m, dy_m = _ep_eq_distortion(x_ideal, y_ideal, camera)
        xy[in_front, 0] = camera.cx_px + (x_ideal + dx_m) / camera.pixel_size_x_m
        xy[in_front, 1] = camera.cy_px + (y_ideal + dy_m) / camera.pixel_size_y_m

    on_sensor = (
        in_front
        & (xy[:, 0] >= 0.0)
        & (xy[:, 0] <= camera.width - 1.0)
        & (xy[:, 1] >= 0.0)
        & (xy[:, 1] <= camera.height - 1.0)
    )

    if single:
        return xy[0], bool(on_sensor[0]), bool(in_front[0])
    return xy, on_sensor, in_front


def pixels_to_unit_rays(xy_px: np.ndarray, camera: CameraModel) -> np.ndarray:
    """将 0-based 像素坐标反投影为相机系单位视线向量（+X 右, +Y 下, +Z 前）。"""
    arr = np.asarray(xy_px, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]

    x_m = (arr[:, 0] - camera.cx_px) * camera.pixel_size_x_m
    y_m = (arr[:, 1] - camera.cy_px) * camera.pixel_size_y_m
    dx_m, dy_m = _ep_eq_distortion(x_m, y_m, camera)

    x_corr = x_m - dx_m
    y_corr = y_m - dy_m
    z_m = np.full_like(x_corr, camera.focal_length_m)

    rays = np.column_stack([x_corr, y_corr, z_m])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays[0] if single else rays
