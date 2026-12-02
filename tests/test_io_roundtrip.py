"""uint16 TIFF + metadata.json 导出与回读一致性测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from star_sim import (
    AnomalySpec,
    CameraModel,
    SimConfig,
    export_scene,
    generate_synthetic_catalog,
    load_scene,
    simulate_starfield,
)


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
        assert loaded.images.dtype == np.uint16
        assert np.array_equal(loaded.images, scene.images)
        assert np.allclose(loaded.rel_rotations, scene.rel_rotations, atol=1e-12)
        assert np.allclose(loaded.R_true, scene.R_true, atol=1e-12)
        assert len(loaded.stars_per_frame) == 4
        assert len(loaded.anomalies) == 1
        assert loaded.anomalies[0].kind == "streak"
