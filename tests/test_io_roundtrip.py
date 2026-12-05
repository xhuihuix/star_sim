"""uint16 TIFF + metadata.json 导出与回读一致性测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest

from star_sim import (
    AnomalySpec,
    CameraModel,
    SimConfig,
    export_scene,
    generate_synthetic_catalog,
    load_scene,
    simulate_starfield,
)

from star_sim.io import replace_scene_directory


def test_export_and_load_roundtrip() -> None:
    cat = generate_synthetic_catalog(num_stars=2500, seed=7)
    cam = CameraModel.pinhole(width=256, height=192, focal_length_px=900.0)
    cfg = SimConfig(frames=4, mag_limit=6.5, quantize_uint16=True)
    anomalies = [AnomalySpec(kind="streak", xy_ref=(90.0, 70.0), z_snr=25.0, frame=0, angle_rad=0.4)]

    scene = simulate_starfield(cat, cam, cfg=cfg, seed=42, anomalies=anomalies)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = export_scene(scene, Path(tmp) / "scene_0000")
        assert (out_dir / "metadata.json").is_file()
        assert (out_dir / "frames" / "frame_0000.tiff").is_file()

        meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["schema_version"] == "1.0"
        assert set(meta.keys()) == {"schema_version", "generator", "inputs", "ground_truth"}
        assert meta["inputs"]["image_dtype"] == "uint16"

        loaded = load_scene(out_dir)
        assert loaded.anomalies_per_frame == scene.anomalies_per_frame
        assert meta["ground_truth"]["anomalies_per_frame"] == scene.anomalies_per_frame
        del meta["ground_truth"]["anomalies_per_frame"]
        (out_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        assert load_scene(out_dir).anomalies_per_frame == []
        assert loaded.images.dtype == np.uint16
        assert np.array_equal(loaded.images, scene.images)
        assert np.allclose(loaded.rel_rotations, scene.rel_rotations, atol=1e-12)
        assert np.allclose(loaded.R_true, scene.R_true, atol=1e-12)
        assert len(loaded.stars_per_frame) == 4
        assert len(loaded.anomalies) == 1
        assert loaded.anomalies[0].kind == "streak"


@pytest.fixture
def small_scene():
    catalog = generate_synthetic_catalog(num_stars=20, seed=6)
    camera = CameraModel.pinhole(width=16, height=16)
    return simulate_starfield(catalog, camera, cfg=SimConfig(frames=1), seed=7)


def test_replacement_preserves_other_files(tmp_path, small_scene):
    target = export_scene(small_scene, tmp_path / "scene")
    unrelated = target / "notes.txt"
    unrelated.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        replace_scene_directory(small_scene, target, overwrite=True)

    assert unrelated.read_text(encoding="utf-8") == "keep"
    assert sorted(tmp_path.iterdir()) == [target]


def test_replacement_removes_old_frames(tmp_path, small_scene):
    target = export_scene(small_scene, tmp_path / "scene")
    stale = target / "frames" / "frame_0001.tiff"
    stale.write_bytes((target / "frames" / "frame_0000.tiff").read_bytes())
    small_scene.seed = 99

    assert replace_scene_directory(small_scene, target, overwrite=True) == target

    assert not stale.exists()
    assert load_scene(target).seed == 99
    assert sorted(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("restore_fails", [False, True])
def test_failed_publication_preserves_original_scene(tmp_path, monkeypatch, small_scene, restore_fails):
    target = export_scene(small_scene, tmp_path / "scene")
    original_seed = small_scene.seed
    small_scene.seed = 99
    rename = Path.rename

    def fail_rename(source, destination):
        if destination == target:
            if source.name == "scene":
                raise PermissionError("publish blocked")
            if restore_fails and source.name == "backup":
                raise PermissionError("restore blocked")
        return rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_rename)
    if restore_fails:
        with pytest.raises(RuntimeError, match="publish blocked") as error:
            replace_scene_directory(small_scene, target, overwrite=True)
        backup, = tmp_path.glob(".star-sim-*/backup")
        assert str(backup) in str(error.value)
        assert load_scene(backup).seed == original_seed
    else:
        with pytest.raises(PermissionError, match="publish blocked"):
            replace_scene_directory(small_scene, target, overwrite=True)
        assert load_scene(target).seed == original_seed
        assert sorted(tmp_path.iterdir()) == [target]


def test_replacement_refuses_directory_links(tmp_path, small_scene):
    original = export_scene(small_scene, tmp_path / "original")
    target = tmp_path / "alias"
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(target), str(original)],
            check=True,
            capture_output=True,
        )
    else:
        target.symlink_to(original, target_is_directory=True)
    try:
        small_scene.seed = 99
        with pytest.raises(FileExistsError):
            replace_scene_directory(small_scene, target, overwrite=True)
        assert load_scene(original).seed == 7
        assert target.is_dir()
    finally:
        if os.name == "nt":
            target.rmdir()
        else:
            target.unlink()
