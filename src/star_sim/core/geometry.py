"""SO(3) 旋转矩阵与几何工具。"""

from __future__ import annotations

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """构造三维向量 v 的反对称矩阵 [v]_x。"""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]],
        dtype=np.float64,
    )


def exp_so3(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues 公式计算旋转向量对应的 SO(3) 矩阵：exp([rotvec]_x)。"""
    v = np.asarray(rotvec, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    S = skew(v)
    if theta < 1e-8:
        return np.eye(3) + S + 0.5 * (S @ S)
    c1 = np.sin(theta) / theta
    c2 = (1.0 - np.cos(theta)) / (theta * theta)
    return np.eye(3) + c1 * S + c2 * (S @ S)


def rotation_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """由单位转轴与转角 [rad] 构造旋转矩阵。"""
    u = np.asarray(axis, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-300)
    return exp_so3(u * float(angle_rad))


def angular_separation(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """计算单位向量 u, v 之间的角距 [rad]。"""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    cross_norm = np.linalg.norm(np.cross(u, v), axis=-1)
    dot = np.sum(u * v, axis=-1)
    return np.arctan2(cross_norm, dot)


def attitude_error_rad(
    R_est: np.ndarray, R_true: np.ndarray
) -> tuple[float, float, float]:
    """计算估计姿态相对真值姿态的误差分解 [rad]：(total_3d, boresight, roll)。"""
    R_err = R_est @ R_true.T
    vee = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ])
    total_rad = float(np.arctan2(np.linalg.norm(vee), np.trace(R_err) - 1.0))
    boresight_rad = float(np.arctan2(np.hypot(R_err[0, 2], R_err[1, 2]), R_err[2, 2]))
    roll_rad = float(abs(np.arctan2(R_err[1, 0] - R_err[0, 1], R_err[0, 0] + R_err[1, 1])))
    return total_rad, boresight_rad, roll_rad
