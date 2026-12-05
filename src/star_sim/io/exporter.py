"""数据集导出与读取模块（uint16 TIFF + metadata.json）。"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum, auto
import json
from os import stat_result
from os.path import lexists
from pathlib import Path
import re
import shutil
import stat
import tempfile
import numpy as np
from star_sim.sim.motion import attitude_to_radec
from star_sim.core.types import (
    AnomalySpec,
    CameraModel,
    FrameStarTruth,
    SimConfig,
    SimulatedScene,
)


CURRENT_SNR_DEFINITION = "isolated_noiseless_subpixel_peak_and_psf_l2_over_sigma0"


def _write_uint16_tiff(path: Path, image: np.ndarray) -> None:
    arr = np.clip(np.rint(image), 0, 65535).astype(np.uint16) if image.dtype != np.uint16 else image
    try:
        import tifffile

        tifffile.imwrite(str(path), arr)
    except ImportError:
        from PIL import Image

        Image.fromarray(arr, mode="I;16").save(str(path), format="TIFF")


def _read_uint16_tiff(path: Path) -> np.ndarray:
    try:
        import tifffile

        return tifffile.imread(str(path)).astype(np.uint16)
    except ImportError:
        from PIL import Image

        with Image.open(path) as img:
            return np.asarray(img, dtype=np.uint16)


def export_scene(scene: SimulatedScene, output_dir: str | Path) -> Path:
    """将仿真场景导出为标准目录：frames/*.tiff (uint16) + metadata.json。"""
    out_dir = Path(output_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_entries: list[dict] = []
    for k in range(scene.num_frames):
        rel_path = Path("frames") / f"frame_{k:04d}.tiff"
        _write_uint16_tiff(out_dir / rel_path, scene.images[k])
        frame_entries.append(
            {
                "frame_idx": k,
                "timestamp_s": float(scene.times_s[k]),
                "image_path": rel_path.as_posix(),
                "rel_rotation": scene.rel_rotations[k].tolist(),
            }
        )

    ra, dec, roll = attitude_to_radec(scene.R_true[0])
    metadata = {
        "schema_version": "1.0",
        "generator": {
            "name": "star_sim",
            "seed": int(scene.seed),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sim_config": scene.config.to_dict(),
            "initial_attitude_actual_deg": {"ra": ra, "dec": dec, "roll": roll},
            "snr_definition": CURRENT_SNR_DEFINITION
            if all(s.snr_matched_approx is not None for s in scene.stars_per_frame)
            else "legacy_l2_labeled_peak",
        },
        "inputs": {
            "camera": scene.camera.to_dict(),
            "num_frames": int(scene.num_frames),
            "image_dtype": "uint16",
            "image_shape": [int(scene.camera.height), int(scene.camera.width)],
            "frames": frame_entries,
        },
        "ground_truth": {
            "omega_cam_rad_s": scene.omega_cam_rad_s.tolist(),
            "R_true": scene.R_true.tolist(),
            "stars_per_frame": [s.to_records() for s in scene.stars_per_frame],
            "anomalies": [a.to_dict() for a in scene.anomalies],
            "anomalies_per_frame": scene.anomalies_per_frame,
        },
    }

    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


class SceneDestination(Enum):
    AVAILABLE = auto()
    SCENE = auto()
    OCCUPIED = auto()


def _is_plain_path(path_stat: stat_result) -> bool:
    return not (
        stat.S_ISLNK(path_stat.st_mode)
        or getattr(path_stat, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def inspect_scene_destination(target: Path) -> SceneDestination:
    """仅允许整目录替换由 StarSim 导出且没有额外文件的场景。"""
    try:
        target_stat = target.lstat()
    except FileNotFoundError:
        return SceneDestination.AVAILABLE
    if not _is_plain_path(target_stat) or not stat.S_ISDIR(target_stat.st_mode):
        return SceneDestination.OCCUPIED

    entries = {entry.name: entry for entry in target.iterdir()}
    if not entries:
        return SceneDestination.AVAILABLE
    if entries.keys() != {"frames", "metadata.json"}:
        return SceneDestination.OCCUPIED

    frames = entries["frames"]
    metadata = entries["metadata.json"]
    frames_stat = frames.lstat()
    metadata_stat = metadata.lstat()
    if not (
        _is_plain_path(frames_stat)
        and stat.S_ISDIR(frames_stat.st_mode)
        and _is_plain_path(metadata_stat)
        and stat.S_ISREG(metadata_stat.st_mode)
    ):
        return SceneDestination.OCCUPIED

    try:
        info = json.loads(metadata.read_text(encoding="utf-8"))
        generator = info["generator"]["name"]
        frame_paths = {frame["image_path"] for frame in info["inputs"]["frames"]}
    except (KeyError, ValueError, TypeError):
        return SceneDestination.OCCUPIED
    if info.get("schema_version") != "1.0" or generator != "star_sim" or not frame_paths:
        return SceneDestination.OCCUPIED

    actual_paths = set()
    for frame in frames.iterdir():
        frame_stat = frame.lstat()
        if not (
            re.fullmatch(r"frame_[0-9]{4,}\.tiff", frame.name)
            and _is_plain_path(frame_stat)
            and stat.S_ISREG(frame_stat.st_mode)
        ):
            return SceneDestination.OCCUPIED
        actual_paths.add(f"frames/{frame.name}")

    # 旧版直接写入已有场景时，可能遗留上一场景的同格式帧文件。
    if frame_paths <= actual_paths:
        return SceneDestination.SCENE
    return SceneDestination.OCCUPIED


def replace_scene_directory(scene: SimulatedScene, target: Path, *, overwrite: bool) -> Path:
    """先导出完整场景，再替换目标。发布失败时尝试恢复备份。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=".star-sim-", dir=target.parent))
    staging = work_dir / "scene"
    backup = work_dir / "backup"
    keep_backup = False
    try:
        export_scene(scene, staging)
        destination = inspect_scene_destination(target)
        if destination is SceneDestination.OCCUPIED or (
            destination is SceneDestination.SCENE and not overwrite
        ):
            raise FileExistsError(f"目标已存在，请改用其他场景名称：{target}")

        if destination is SceneDestination.SCENE:
            target.rename(backup)
            keep_backup = True
        elif target.exists():
            # 只移除空目录。如果其他进程已写入内容，rmdir 会失败。
            target.rmdir()

        try:
            if keep_backup and inspect_scene_destination(backup) is not SceneDestination.SCENE:
                raise FileExistsError(f"目标目录在保存期间发生变化：{target}")
            staging.rename(target)
        except BaseException as publish_error:
            if keep_backup:
                try:
                    if lexists(target):
                        raise FileExistsError(f"目标路径已被占用：{target}")
                    backup.rename(target)
                    keep_backup = False
                except OSError as restore_error:
                    raise RuntimeError(
                        f"发布新场景失败：{publish_error}\n"
                        f"恢复旧场景失败：{restore_error}\n旧场景备份：{backup}"
                    ) from restore_error
            raise
        else:
            keep_backup = False
    finally:
        if not keep_backup:
            shutil.rmtree(work_dir, ignore_errors=True)
    return target


def load_scene(scene_dir: str | Path) -> SimulatedScene:
    """从导出目录读取 uint16 TIFF 序列与 metadata.json，重建 SimulatedScene。"""
    root = Path(scene_dir)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))

    inputs = meta["inputs"]
    gt = meta["ground_truth"]
    gen = meta["generator"]

    camera = CameraModel.from_dict(inputs["camera"])
    cfg = SimConfig.from_dict(gen.get("sim_config", {}))

    frames_meta = inputs["frames"]
    images = np.stack([_read_uint16_tiff(root / f["image_path"]) for f in frames_meta], axis=0)
    times_s = np.array([f["timestamp_s"] for f in frames_meta], dtype=np.float64)
    rel_rotations = np.array([f["rel_rotation"] for f in frames_meta], dtype=np.float64)

    R_true = np.array(gt["R_true"], dtype=np.float64)
    omega = np.array(gt["omega_cam_rad_s"], dtype=np.float64)
    current_snr = gen.get("snr_definition") == CURRENT_SNR_DEFINITION
    stars_per_frame = [
        FrameStarTruth.from_records(recs, empty_has_matched=current_snr)
        for recs in gt["stars_per_frame"]
    ]
    anomalies = [AnomalySpec.from_dict(a) for a in gt.get("anomalies", [])]

    return SimulatedScene(
        images=images,
        times_s=times_s,
        rel_rotations=rel_rotations,
        camera=camera,
        config=cfg,
        seed=int(gen.get("seed", 0)),
        R_true=R_true,
        omega_cam_rad_s=omega,
        stars_per_frame=stars_per_frame,
        anomalies=anomalies,
        anomalies_per_frame=gt.get("anomalies_per_frame", []),
    )
