import json

import numpy as np
import pytest

from star_sim import (
    CameraModel,
    SimConfig,
    StarCatalog,
    export_scene,
    load_scene,
    simulate_starfield,
)
from star_sim.core.camera import pixels_to_unit_rays
from star_sim.core.psf import pixel_integrated_psf_2d


def fixture():
    cam = CameraModel.pinhole(256, 192, 900)
    xy = np.array(
        [[40.0, 40.0], [120.0, 70.0], [190.0, 130.0], [65.0, 140.0], [200.0, 45.0]]
    )
    cat = StarCatalog(
        np.arange(1, 6), np.arange(1.0, 6.0), pixels_to_unit_rays(xy, cam)
    )
    return cat, cam


@pytest.mark.parametrize("n", [2, 3, 4])
def test_counts_constant_flux_and_roundtrip(n, tmp_path):
    cat, cam = fixture()
    cfg = SimConfig(
        frames=3,
        zero_motion=False,
        photometry_mode="controlled",
        bright_count=n,
        bright_peak_snr=12,
        weak_peak_snr_min=0.5,
        weak_peak_snr_max=1.5,
    )
    scene = simulate_starfield(cat, cam, cfg, seed=3, R0=np.eye(3))
    scene2 = simulate_starfield(cat, cam, cfg, seed=3, R0=np.eye(3))
    assert np.array_equal(scene.images, scene2.images)
    for t in scene.stars_per_frame:
        assert sum(t.snr_peak_approx >= 6) == n
        assert sum(t.snr_peak_approx <= 2) == 5 - n
        assert np.array_equal(t.flux_dn, scene.stars_per_frame[0].flux_dn)
        assert np.array_equal(t.mags, cat.mags)
        for j, (x, y) in enumerate(t.xy_true_px):
            h = pixel_integrated_psf_2d(np.rint(x) - x, np.rint(y) - y, 0.7, 12)
            assert np.isclose(
                t.snr_peak_approx[j], t.flux_dn[j] * h.max() / cfg.sigma0_dn
            )
            assert np.isclose(
                t.snr_matched_approx[j],
                t.flux_dn[j] * np.linalg.norm(h) / cfg.sigma0_dn,
            )
    loaded = load_scene(export_scene(scene, tmp_path / "scene"))
    assert loaded.config == cfg
    assert np.allclose(
        loaded.stars_per_frame[0].snr_matched_approx,
        scene.stars_per_frame[0].snr_matched_approx,
        atol=0.0005,
    )
    assert np.array_equal(loaded.images, scene.images)


def test_reject_insufficient_or_invalid():
    cat, cam = fixture()
    with pytest.raises(ValueError, match="persistent"):
        simulate_starfield(
            cat,
            cam,
            SimConfig(photometry_mode="controlled", bright_count=6),
            R0=np.eye(3),
        )
    with pytest.raises(ValueError):
        SimConfig(
            photometry_mode="controlled", weak_peak_snr_min=3, weak_peak_snr_max=2
        )


def test_catalog_flux_unchanged():
    cat, cam = fixture()
    cfg = SimConfig(frames=1)
    s = simulate_starfield(cat, cam, cfg, R0=np.eye(3))
    assert np.allclose(
        s.stars_per_frame[0].flux_dn, cfg.flux_mag0_dn * 10 ** (-0.4 * cat.mags)
    )


def test_edge_snr_matches_rendered_signal():
    cam = CameraModel.pinhole(65, 65, 900)
    ray = pixels_to_unit_rays(np.array([[0.2, 0.3]]), cam)
    cat = StarCatalog(np.array([1]), np.array([0.0]), ray)
    cfg = SimConfig(frames=1, quantize_uint16=False)
    star = simulate_starfield(cat, cam, cfg, R0=np.eye(3))
    empty = StarCatalog(cat.ids[:0], cat.mags[:0], ray[:0])
    background = simulate_starfield(empty, cam, cfg, R0=np.eye(3))
    signal = (star.images - background.images) / cfg.sigma0_dn
    truth = star.stars_per_frame[0]
    assert truth.snr_peak_approx[0] == pytest.approx(signal.max())
    assert truth.snr_matched_approx[0] == pytest.approx(np.linalg.norm(signal))


def test_empty_frame_roundtrip(tmp_path):
    cat, cam = fixture()
    scene = simulate_starfield(cat, cam, SimConfig(frames=1, mag_limit=0), R0=np.eye(3))
    truth = load_scene(export_scene(scene, tmp_path)).stars_per_frame[0]
    assert truth.snr_matched_approx.shape == (0,)


def test_noiseless_catalog_and_legacy_records(tmp_path):
    cat, cam = fixture()
    scene = simulate_starfield(cat, cam, SimConfig(frames=1, sigma0_dn=0), R0=np.eye(3))
    export_scene(scene, tmp_path)
    path = tmp_path / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf8"))
    rows = meta["ground_truth"]["stars_per_frame"][0]
    assert rows[0]["snr_peak_approx"] is None
    assert np.isnan(load_scene(tmp_path).stars_per_frame[0].snr_matched_approx).all()

    del meta["generator"]["snr_definition"]
    for r in rows:
        del r["snr_matched_approx"]
        r["snr_peak_approx"] = 12.5
    path.write_text(json.dumps(meta), encoding="utf8")
    old = load_scene(tmp_path)
    assert old.stars_per_frame[0].snr_matched_approx is None
    assert np.all(old.stars_per_frame[0].snr_peak_approx == 12.5)
    export_scene(old, tmp_path)
    assert (
        json.loads(path.read_text(encoding="utf8"))["generator"]["snr_definition"]
        == "legacy_l2_labeled_peak"
    )
