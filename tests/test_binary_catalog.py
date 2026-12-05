"""SCAT container validation and real-catalog batch simulation."""

import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from star_sim import CameraModel, SimConfig, load_binary_catalog, load_scene, simulate_starfield
from star_sim.scripts_entry import batch_main


@pytest.fixture
def hip_catalog_path() -> Path:
    local_path = "D:/codeProject/python/single_star_id/data/hip_vmag7.5_johnson_v.scat"
    override = os.environ.get("STAR_SIM_TEST_SCAT")
    path = Path(override or local_path)
    if not path.is_file():
        if override:
            pytest.fail(f"STAR_SIM_TEST_SCAT does not point to a file: {path}")
        pytest.skip(f"Local HIP catalog unavailable: {path}")
    return path


def test_load_binary_catalog_reads_little_endian_tensors(tmp_path: Path, scat_bytes: bytes) -> None:
    path = tmp_path / "tiny.scat"
    path.write_bytes(scat_bytes)

    catalog = load_binary_catalog(str(path))

    np.testing.assert_array_equal(catalog.ids, [11, 22])
    np.testing.assert_array_equal(catalog.mags, [1.0, 2.0])
    np.testing.assert_array_equal(catalog.dirs_icrf, [[1, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (lambda data: data[:15], "Truncated SCAT prefix"),
        (lambda data: b"SIDX0001" + data[8:], "Invalid SCAT magic"),
        (lambda data: struct.pack("<8sQ", b"SCAT0001", len(data)) + data[16:], "JSON header"),
        (lambda data: data.replace(b'"nbytes": 48', b'"nbytes": 47'), "tensor nbytes"),
        (lambda data: data.replace(b'"offset": 640', b'"offset": 641'), "tensor offset"),
        (lambda data: data[:-1], "Truncated SCAT tensor"),
        (lambda data: data + b"\x00", "file size"),
    ],
)
def test_load_binary_catalog_rejects_invalid_container(
    tmp_path: Path, scat_bytes: bytes, corrupt, message: str
) -> None:
    path = tmp_path / "invalid.scat"
    path.write_bytes(corrupt(scat_bytes))

    with pytest.raises(ValueError, match=message):
        load_binary_catalog(path)


def test_real_hip_catalog_and_batch_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hip_catalog_path: Path
) -> None:
    catalog = load_binary_catalog(hip_catalog_path)
    count = catalog.ids.size
    assert count > 0
    assert catalog.ids.shape == catalog.mags.shape == (count,)
    assert catalog.dirs_icrf.shape == (count, 3)
    assert catalog.ids.dtype == np.dtype("<i8")
    assert catalog.mags.dtype == catalog.dirs_icrf.dtype == np.dtype("<f8")
    assert np.all(catalog.ids > 0)
    assert np.all(np.isfinite(catalog.mags))
    assert np.all(np.diff(catalog.mags) >= 0)
    assert catalog.mags[-1] <= 7.5
    np.testing.assert_allclose(np.linalg.norm(catalog.dirs_icrf, axis=1), 1, atol=1e-12, rtol=0)

    monkeypatch.setattr(sys, "argv", [
        "star-sim-batch", "--catalog", str(hip_catalog_path),
        "--num-scenes", "1", "--frames", "2", "--mag-limit", "7.5",
        "--attitude-deg", "194.208728", "-24.547475", "-67.066701",
        "--output", str(tmp_path),
    ])
    batch_main()

    scene = load_scene(tmp_path / "scene_0000")
    assert scene.images.shape == (2, 384, 512)
    assert scene.images.dtype == np.uint16
    assert np.ptp(scene.images) > 0
    mags_by_id = dict(zip(catalog.ids, catalog.mags))
    for frame in scene.stars_per_frame:
        assert frame.star_ids.size > 0
        expected_mags = [mags_by_id[star_id] for star_id in frame.star_ids]
        np.testing.assert_allclose(frame.mags, expected_mags, atol=5e-5, rtol=0)


def test_real_pair_index_matches_simulated_stars(hip_catalog_path: Path) -> None:
    star_id = pytest.importorskip("single_star_id")
    override = os.environ.get("STAR_SIM_TEST_SIDX")
    path = (
        Path(override)
        if override
        else hip_catalog_path.with_name("hip_vmag7.5_johnson_v_pairs_mag5_max50deg.sidx")
    )
    if not path.is_file():
        if override:
            pytest.fail(f"STAR_SIM_TEST_SIDX does not point to a file: {path}")
        pytest.skip(f"Local HIP pair index unavailable: {path}")

    index = star_id.load_binary_pair_index(path)
    angles, pairs = index.angles_rad, index.pair_indices
    assert angles.shape == (len(pairs),) and angles.dtype == np.dtype("<f8")
    assert pairs.shape == (len(angles), 2) and pairs.dtype == np.dtype("<i4")
    assert index.star_ids.shape == (len(index.star_dirs),)
    assert index.star_ids.dtype == np.dtype("<i8")
    assert index.star_dirs.shape == (len(index.star_ids), 3)
    assert index.star_dirs.dtype == np.dtype("<f8")
    assert 0 <= angles[0] <= angles[-1] <= index.max_angle_rad
    assert np.all(np.diff(angles) >= 0)
    assert pairs.min() == 0 and pairs.max() < index.star_ids.size
    np.testing.assert_allclose(np.linalg.norm(index.star_dirs, axis=1), 1, atol=1e-12, rtol=0)
    first, second = index.star_dirs[pairs].transpose(1, 0, 2)
    pair_angles = np.arctan2(
        np.linalg.norm(np.cross(first, second), axis=1), np.sum(first * second, axis=1)
    )
    np.testing.assert_allclose(pair_angles, angles, atol=1e-12, rtol=0)

    catalog = load_binary_catalog(hip_catalog_path)
    camera = CameraModel.pinhole(512, 384, 1000)
    config = SimConfig(
        frames=1, mag_limit=5.0, attitude_mode="manual",
        ra_deg=194.208728, dec_deg=-24.547475, roll_deg=-67.066701,
    )
    scene = simulate_starfield(catalog, camera, config, seed=18477)
    truth = scene.stars_per_frame[0]
    indexed = np.isin(truth.star_ids, index.star_ids)
    recognizer = star_id.PyramidRecognizer(
        index, cfg=star_id.GeometricConfig(angle_tolerance_deg=0.001)
    )
    result = recognizer.identify(
        truth.xy_true_px[indexed], star_id.CameraModel.pinhole(512, 384, 1000)
    )

    assert result.accepted, result.diagnostics
    assert len(result.matched_star_ids) == 4
    matched = result.diagnostics["matched_detection_indices"]
    np.testing.assert_array_equal(result.matched_star_ids, truth.star_ids[indexed][matched])
    np.testing.assert_allclose(result.R_est, scene.R_true[0], atol=1e-9, rtol=0)
