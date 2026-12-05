"""星场仿真引擎单元测试（物理渲染、三轴角速度、可复现性、异常注入与 uint16 量化）。"""

from __future__ import annotations

from dataclasses import replace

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
    assert len(dirty.anomalies_per_frame[0]) == 0
    assert len(dirty.anomalies_per_frame[1]) == 1
    assert dirty.anomalies_per_frame[1][0]["xy_true_px"] == [100.0, 80.0]


def test_anomaly_sky_drift_and_duration() -> None:
    cat = generate_synthetic_catalog(num_stars=300, seed=3)
    cam = CameraModel.pinhole(width=256, height=192, focal_length_px=900.0)
    cfg = SimConfig(frames=5, frame_interval_s=0.5, mag_limit=6.0, zero_motion=True, quantize_uint16=True)

    anom = [
        AnomalySpec(
            kind="star",
            xy_ref=(80.0, 60.0),
            z_snr=50.0,
            frame=1,
            duration_frames=3,
            motion_mode="sky_drift",
            vx_px_s=20.0,
            vy_px_s=10.0,
        )
    ]
    clean = simulate_starfield(cat, cam, cfg=cfg, seed=11)
    dirty = simulate_starfield(cat, cam, cfg=cfg, seed=11, anomalies=anom)

    # 帧 0 和 帧 4 未激活
    assert np.array_equal(clean.images[0], dirty.images[0])
    assert np.array_equal(clean.images[4], dirty.images[4])

    # 帧 1 位于 (80, 60)，帧 2 (dt=0.5s) 约位于 (90, 65)，帧 3 (dt=1.0s) 约位于 (100, 70)
    xy1 = dirty.anomalies_per_frame[1][0]["xy_true_px"]
    xy2 = dirty.anomalies_per_frame[2][0]["xy_true_px"]
    xy3 = dirty.anomalies_per_frame[3][0]["xy_true_px"]
    assert np.allclose(xy1, [80.0, 60.0], atol=1e-3)
    assert np.allclose(xy2, [90.0, 65.0], atol=0.3)
    assert np.allclose(xy3, [100.0, 70.0], atol=0.3)
    assert int(dirty.images[3, 70, 100]) > int(clean.images[3, 70, 100]) + 400


def test_anomaly_single_pixel_spike_and_disabled() -> None:
    cat = generate_synthetic_catalog(num_stars=200, seed=4)
    cam = CameraModel.pinhole(width=128, height=128, focal_length_px=800.0)
    cfg = SimConfig(frames=2, mag_limit=5.5, zero_motion=True, quantize_uint16=True)

    spike = AnomalySpec(
        kind="transient",
        xy_ref=(64.0, 64.0),
        z_snr=60.0,
        frame=0,
        duration_frames=1,
        psf_scale=0.0,
    )
    disabled = AnomalySpec(
        kind="star",
        xy_ref=(30.0, 30.0),
        z_snr=60.0,
        enabled=False,
    )
    clean = simulate_starfield(cat, cam, cfg=cfg, seed=5)
    dirty = simulate_starfield(cat, cam, cfg=cfg, seed=5, anomalies=[spike, disabled])

    diff = dirty.images[0].astype(np.int32) - clean.images[0].astype(np.int32)
    assert diff[64, 64] > 500
    # 单像素脉冲不应扩散到邻域像素
    assert diff[64, 65] == 0 and diff[65, 64] == 0
    # disabled 异常不应渲染也不应出现在真值中
    assert diff[30, 30] == 0
    assert len(dirty.anomalies_per_frame[0]) == 1


def test_streak_sky_locked_rotates_with_camera_roll() -> None:
    cat = generate_synthetic_catalog(num_stars=200, seed=6)
    cam = CameraModel.pinhole(width=256, height=192, focal_length_px=900.0)
    cfg = SimConfig(
        frames=3,
        frame_interval_s=1.0,
        omega_cam_deg_s=(0.0, 0.0, 15.0),
        mag_limit=5.5,
        quantize_uint16=True,
    )
    anom = [
        AnomalySpec(
            kind="streak",
            xy_ref=(160.0, 110.0),
            z_snr=30.0,
            frame=1,
            duration_frames=0,
            motion_mode="sky_locked",
            length_px=16.0,
            width_px=1.6,
            angle_rad=0.0,
        )
    ]
    scene = simulate_starfield(cat, cam, cfg=cfg, seed=8, anomalies=anom)
    assert scene.anomalies_per_frame[0] == []
    np.testing.assert_allclose(scene.anomalies_per_frame[1][0]["xy_true_px"], [160, 110])
    ang0 = scene.anomalies_per_frame[1][0]["angle_rad"]
    ang1 = scene.anomalies_per_frame[2][0]["angle_rad"]
    assert abs(ang0 - 0.0) < 1e-4
    # 绕 +Z 滚转 15 deg/s 后，图像平面拖尾角度应产生明显旋转
    assert abs(ang1 - ang0) > np.deg2rad(10.0)


def test_frame_quantization_matches_float_output_with_clipping() -> None:
    catalog = generate_synthetic_catalog(num_stars=100, seed=1)
    camera = CameraModel.pinhole(width=64, height=48)
    config = SimConfig(frames=3, gradient_dn_per_px=(1200.0, -25.0))
    float_scene = simulate_starfield(catalog, camera, replace(config, quantize_uint16=False), seed=23)
    uint16_scene = simulate_starfield(catalog, camera, config, seed=23)

    assert float_scene.images.min() < 0
    assert float_scene.images.max() > np.iinfo(np.uint16).max
    expected = np.clip(np.rint(float_scene.images), 0, np.iinfo(np.uint16).max).astype(np.uint16)
    np.testing.assert_array_equal(uint16_scene.images, expected)
