"""星场仿真引擎单元测试（物理渲染、三轴角速度、可复现性、异常注入与 uint16 量化）。"""

from __future__ import annotations

import numpy as np

from star_sim import AnomalySpec, CameraModel, SimConfig, generate_synthetic_catalog, simulate_starfield


def test_simulate_starfield_reproducible_and_uint16() -> None:
    cat = generate_synthetic_catalog(num_stars=3000, seed=1)
    cam = CameraModel.pinhole(width=256, height=192, focal_length_px=900.0)
    cfg = SimConfig(frames=5, omega_cam_deg_s=(0.15, -0.08, 0.02), mag_limit=6.5, quantize_uint16=True)

    s1 = simulate_starfield(cat, cam, cfg=cfg, seed=123)
    s2 = simulate_starfield(cat, cam, cfg=cfg, seed=123)

    assert s1.images.shape == (5, 192, 256)
    assert s1.images.dtype == np.uint16
    assert np.array_equal(s1.images, s2.images)
    assert np.allclose(s1.omega_cam_rad_s, np.deg2rad([0.15, -0.08, 0.02]), atol=1e-12)
    assert np.allclose(s1.rel_rotations[0], np.eye(3), atol=1e-12)
    assert len(s1.stars_per_frame) == 5


def test_anomaly_injection_increases_local_signal() -> None:
    cat = generate_synthetic_catalog(num_stars=500, seed=2)
    cam = CameraModel.pinhole(width=256, height=192, focal_length_px=900.0)
    cfg = SimConfig(frames=3, mag_limit=6.0, zero_motion=True, quantize_uint16=True)

    clean = simulate_starfield(cat, cam, cfg=cfg, seed=99)
    anom = [AnomalySpec(kind="transient", xy_ref=(100.0, 80.0), z_snr=40.0, frame=1)]
    dirty = simulate_starfield(cat, cam, cfg=cfg, seed=99, anomalies=anom)

    assert np.array_equal(clean.images[0], dirty.images[0])
    assert int(dirty.images[1, 80, 100]) > int(clean.images[1, 80, 100]) + 300
