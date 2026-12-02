"""无界面批量生成多帧星图数据集（输出 uint16 TIFF + metadata.json）。

用法示例：
    PYTHONPATH=src python3 scripts/run_batch_sim.py --synthetic-stars 3000 --num-scenes 3 --omega-deg-s 0.1 -0.05 0.01 --output outputs/demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

from star_sim import (
    CameraModel,
    SimConfig,
    export_scene,
    generate_synthetic_catalog,
    load_mat_catalog,
    simulate_starfield,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=str, default=None, help="HIP .mat 星表路径；不指定则使用合成星表")
    parser.add_argument("--synthetic-stars", type=int, default=4000, help="合成星表星数")
    parser.add_argument("--num-scenes", type=int, default=3, help="生成场景数量")
    parser.add_argument("--base-seed", type=int, default=2026, help="起始随机种子")
    parser.add_argument("--frames", type=int, default=10, help="每个场景帧数")
    parser.add_argument(
        "--omega-deg-s",
        type=float,
        nargs=3,
        default=(0.10, -0.05, 0.01),
        metavar=("WX", "WY", "WZ"),
        help="相机系三轴角速度 [deg/s]",
    )
    parser.add_argument("--mag-limit", type=float, default=6.5, help="极限星等上限")
    parser.add_argument("--output", type=str, default="outputs/dataset", help="输出根目录")
    args = parser.parse_args()

    if args.catalog is not None:
        catalog = load_mat_catalog(args.catalog)
    else:
        catalog = generate_synthetic_catalog(num_stars=args.synthetic_stars, seed=0)

    camera = CameraModel.pinhole(width=512, height=384, focal_length_px=1400.0, psf_sigma_px=0.70)
    cfg = SimConfig(
        frames=args.frames,
        omega_cam_deg_s=tuple(args.omega_deg_s),
        mag_limit=args.mag_limit,
        quantize_uint16=True,
    )

    out_root = Path(args.output)
    for i in range(args.num_scenes):
        seed = args.base_seed + i
        scene = simulate_starfield(catalog, camera, cfg=cfg, seed=seed)
        scene_dir = export_scene(scene, out_root / f"scene_{i:04d}")
        n0 = scene.stars_per_frame[0].star_ids.shape[0]
        print(f"[{i+1}/{args.num_scenes}] seed={seed} -> {scene_dir} (frames={scene.num_frames}, frame0_stars={n0})")


if __name__ == "__main__":
    main()
