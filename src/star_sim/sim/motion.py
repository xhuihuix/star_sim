"""多帧运动学轨迹生成与陀螺仪积分接口（见 specs/01_SIMULATOR.md）。"""

from __future__ import annotations

import numpy as np
from star_sim.core.geometry import exp_so3, rotation_axis_angle
from star_sim.core.types import CameraModel


def attitude_from_radec(
    ra_deg: float, dec_deg: float, roll_deg: float = 0.0
) -> np.ndarray:
    """ICRF -> camera. Roll=0: north up, increasing RA left; positive roll
    rotates the projected sky clockwise (+X toward +Y, image Y down).
    At the poles RA defines the reference meridian for roll.
    """
    if not np.all(np.isfinite([ra_deg, dec_deg, roll_deg])) or not -90 <= dec_deg <= 90:
        raise ValueError("require finite RA/Dec/roll and -90 <= Dec <= 90 degrees")
    a, d, r = np.deg2rad([ra_deg % 360, dec_deg, roll_deg % 360])
    z = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    return rotation_axis_angle(np.array([0.0, 0.0, 1.0]), r) @ np.vstack(
        [-east, -north, z]
    )


def attitude_to_radec(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse pointing angles in degrees. At exact poles canonical RA=0;
    the remaining orientation is represented by roll.
    """
    R = np.asarray(R, dtype=np.float64)
    if (
        R.shape != (3, 3)
        or not np.all(np.isfinite(R))
        or not np.allclose(R @ R.T, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("expected a proper 3x3 rotation matrix")
    z = R[2]
    rho = np.hypot(z[0], z[1])
    a = float(np.degrees(np.arctan2(z[1], z[0])) % 360) if rho > 1e-14 else 0.0
    d = float(np.degrees(np.arctan2(z[2], rho)))
    delta = R @ attitude_from_radec(a, d).T
    r = float(np.degrees(np.arctan2(delta[1, 0], delta[0, 0])))
    return a, d, r


def random_attitude(rng: np.random.Generator) -> np.ndarray:
    """在 SO(3) 上均匀随机采样初始姿态矩阵 R_icrf_to_cam（均匀指向 + 随机滚转）。"""
    z = float(rng.uniform(-1.0, 1.0))
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    r = np.sqrt(max(0.0, 1.0 - z * z))
    boresight = np.array([r * np.cos(phi), r * np.sin(phi), z], dtype=np.float64)

    helper = np.array([0.0, 0.0, 1.0]) if abs(boresight[2]) <= 0.95 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(helper, boresight)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(boresight, e1)

    R0 = np.vstack([e1, e2, boresight])
    roll = float(rng.uniform(0.0, 2.0 * np.pi))
    return rotation_axis_angle(np.array([0.0, 0.0, 1.0]), roll) @ R0


def random_angular_rate(
    camera: CameraModel,
    num_frames: int,
    dt_s: float,
    drift_total_px: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """按目标总像面漂移量生成相机系常值角速度 [rad/s]（偏航/俯仰为主，少量滚转）。"""
    if num_frames <= 1 or drift_total_px[1] <= 0.0 or dt_s <= 0.0:
        return np.zeros(3, dtype=np.float64)

    drift_px = float(rng.uniform(drift_total_px[0], drift_total_px[1]))
    per_frame_rad = (drift_px / (num_frames - 1)) / camera.focal_length_px
    direction = np.array([rng.normal(), rng.normal(), 0.15 * rng.normal()], dtype=np.float64)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    return direction * (per_frame_rad / dt_s)


def integrate_attitude(
    R0: np.ndarray,
    times_s: np.ndarray,
    omega_cam_rad_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """由相机系角速度积分得到逐帧姿态 R_true 与相对参考帧旋转 rel_rotations。"""
    t = np.asarray(times_s, dtype=np.float64)
    K = t.shape[0]
    omega = np.asarray(omega_cam_rad_s, dtype=np.float64)

    R_true = np.empty((K, 3, 3), dtype=np.float64)
    R_true[0] = R0
    for k in range(1, K):
        dt = float(t[k] - t[k - 1])
        w = omega if omega.ndim == 1 else omega[k - 1]
        R_true[k] = exp_so3(-w * dt) @ R_true[k - 1]

    R_rel = np.einsum("kij,lj->kil", R_true, R_true[0])
    R_rel[0] = np.eye(3)
    return R_true, R_rel


def integrate_gyro(
    times_s: np.ndarray,
    gyro_rad_s: np.ndarray,
    bias_rad_s: np.ndarray | None = None,
) -> np.ndarray:
    """中点法积分相机系陀螺角速度序列，输出相对旋转 rel_rotations (K, 3, 3)。"""
    t = np.asarray(times_s, dtype=np.float64)
    g = np.asarray(gyro_rad_s, dtype=np.float64)
    if bias_rad_s is not None:
        g = g - np.asarray(bias_rad_s, dtype=np.float64)

    K = t.shape[0]
    R_rel = np.empty((K, 3, 3), dtype=np.float64)
    R_rel[0] = np.eye(3)
    for k in range(1, K):
        dt = float(t[k] - t[k - 1])
        w_mid = 0.5 * (g[k - 1] + g[k]) if g.shape[0] == K else g[k - 1]
        R_rel[k] = exp_so3(-w_mid * dt) @ R_rel[k - 1]
    return R_rel
