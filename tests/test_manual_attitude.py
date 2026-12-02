import json

import numpy as np
import pytest

from star_sim import (
    CameraModel,
    SimConfig,
    StarCatalog,
    attitude_from_radec,
    attitude_to_radec,
    export_scene,
    load_scene,
    random_attitude,
    simulate_starfield,
)
from star_sim.core.camera import project_unit_rays
from star_sim.core.psf import centered_psf_norm


@pytest.mark.parametrize(
    "angles",
    [
        (0, 0, 0),
        (194.20872797, -24.54747511, -67.0667005),
        (359.999, 89.999, 123),
        (45, 90, -30),
        (270, -90, 10),
    ],
)
def test_attitude_roundtrip(angles):
    R = attitude_from_radec(*angles)
    a, d = np.deg2rad(angles[:2])
    z = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)
    np.testing.assert_allclose(R @ z, [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(
        attitude_from_radec(*attitude_to_radec(R)), R, atol=1e-12
    )


def test_roll_image_convention():
    cam = CameraModel.pinhole(257, 193, 900)
    center = np.array([cam.cx_px, cam.cy_px])
    R = attitude_from_radec(0, 0, 0)
    rays = np.array([[1, 0, 0.01], [1, 0.01, 0]])
    xy, _, _ = project_unit_rays(rays @ R.T, cam)
    assert xy[0, 1] < center[1] and xy[1, 0] < center[0]
    R90 = attitude_from_radec(0, 0, 90)
    xy90, _, _ = project_unit_rays(rays @ R90.T, cam)
    np.testing.assert_allclose(
        xy90 - center, (xy - center) @ np.array([[0, 1], [-1, 0]]), atol=1e-10
    )


def test_default_snr_and_manual_export(tmp_path):
    cfg = SimConfig(
        frames=3,
        attitude_mode="manual",
        ra_deg=132.1,
        dec_deg=-33.2,
        roll_deg=31.5,
        zero_motion=True,
    )
    cam = CameraModel.pinhole(257, 193, 900)
    R = attitude_from_radec(cfg.ra_deg, cfg.dec_deg, cfg.roll_deg)
    cat = StarCatalog(np.array([1]), np.array([0.0]), R[2:3].copy())
    s = simulate_starfield(cat, cam, cfg, seed=15)
    np.testing.assert_allclose(s.R_true, np.repeat(R[None], 3, axis=0), atol=1e-12)
    np.testing.assert_allclose(s.stars_per_frame[0].xy_true_px, [[128, 96]], atol=1e-12)
    assert s.stars_per_frame[0].snr_matched_approx[0] == pytest.approx(
        4000 * centered_psf_norm(0.7) / 20
    )
    assert 50 < s.stars_per_frame[0].snr_matched_approx[0] < 100
    s2 = simulate_starfield(cat, cam, cfg, seed=16)
    np.testing.assert_allclose(s2.R_true, s.R_true)
    assert not np.array_equal(s2.images, s.images)
    p = export_scene(s, tmp_path / "scene")
    loaded = load_scene(p)
    assert loaded.config == cfg
    assert np.array_equal(s.images, loaded.images)
    actual = json.loads((p / "metadata.json").read_text())["generator"][
        "initial_attitude_actual_deg"
    ]
    np.testing.assert_allclose(
        attitude_from_radec(actual["ra"], actual["dec"], actual["roll"]), R, atol=1e-12
    )


def test_random_and_explicit_override_compatibility():
    cam = CameraModel.pinhole(65, 65, 900)
    cat = StarCatalog(np.array([1]), np.array([0.0]), np.array([[0.0, 0.0, 1.0]]))
    old = SimConfig.from_dict({"flux_mag0_dn": 150000.0, "frames": 1})
    assert old.attitude_mode == "random" and old.flux_mag0_dn == 150000
    s = simulate_starfield(cat, cam, old, seed=18477)
    np.testing.assert_array_equal(
        s.R_true[0], random_attitude(np.random.default_rng(18477))
    )
    cfg = SimConfig(frames=1, attitude_mode="manual", ra_deg=45)
    s = simulate_starfield(cat, cam, cfg, R0=np.eye(3))
    np.testing.assert_array_equal(s.R_true[0], np.eye(3))


@pytest.mark.parametrize(
    "kwargs", [{"dec_deg": 91}, {"ra_deg": float("nan")}, {"attitude_mode": "bad"}]
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SimConfig(**kwargs)


def test_single_precision_pointing():
    R = attitude_from_radec(123, 45, 67).astype(np.float32)
    np.testing.assert_allclose(attitude_from_radec(*attitude_to_radec(R)), R, atol=1e-7)
