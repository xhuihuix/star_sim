"""核心物理与几何单元测试（相机投影、PSF 积分、SO(3) 旋转）。"""

from __future__ import annotations

import numpy as np

from star_sim.core.camera import pixels_to_unit_rays, project_unit_rays
from star_sim.core.geometry import angular_separation, attitude_error_rad, exp_so3
from star_sim.core.psf import pixel_integrated_psf_2d
from star_sim.core.types import CameraModel


def test_camera_projection_roundtrip() -> None:
    cam = CameraModel.pinhole(width=512, height=384, focal_length_px=1400.0)
    pts = np.array([[0.0, 0.0], [255.5, 191.5], [123.4, 300.7], [511.0, 383.0]])
    rays = pixels_to_unit_rays(pts, cam)
    xy, on_sensor, in_front = project_unit_rays(rays, cam)
    assert np.all(in_front)
    assert np.all(on_sensor)
    assert np.allclose(xy, pts, atol=1e-9)


def test_psf_total_flux_conservation() -> None:
    patch = pixel_integrated_psf_2d(subpixel_dx=0.32, subpixel_dy=-0.41, sigma_px=0.70, radius_px=12)
    assert patch.shape == (25, 25)
    assert np.isclose(np.sum(patch), 1.0, atol=1e-9)


def test_so3_and_attitude_error() -> None:
    R = exp_so3(np.array([0.01, -0.02, 0.03]))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
    tot, bore, roll = attitude_error_rad(R, R)
    assert np.isclose(tot, 0.0, atol=1e-12)
    assert np.isclose(bore, 0.0, atol=1e-12)
    assert np.isclose(roll, 0.0, atol=1e-12)
    sep = float(angular_separation(np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])))
    assert np.isclose(sep, np.pi / 2.0, atol=1e-12)
