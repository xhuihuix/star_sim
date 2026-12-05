"""无界面批量生成多帧星图数据集（输出 uint16 TIFF + metadata.json）。

用法示例：
    star-sim-batch --synthetic-stars 3000 --num-scenes 3 --omega-deg-s 0.1 -0.05 0.01 --output outputs/demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

from star_sim import (
    CameraModel,
    SimConfig,
    export_scene,
    generate_synthetic_catalog,
    load_binary_catalog,
    simulate_starfield,
)


def batch_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=str, default=None, help="HIP .scat 星表路径；不指定则使用合成星表")
    parser.add_argument("--synthetic-stars", type=int, default=4000, help="合成星表星数")
    parser.add_argument("--num-scenes", type=int, default=3, help="生成场景数量")
    parser.add_argument("--base-seed", type=int, default=2026, help="起始随机种子")
    parser.add_argument("--attitude-deg", type=float, nargs=3, metavar=("RA", "DEC", "ROLL"), help="手动初始光轴赤经、赤纬、滚转角（度）；不指定则随机姿态")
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
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--focal-px", type=float, default=1400.0)
    parser.add_argument("--flux-mag0", type=float, default=SimConfig().flux_mag0_dn)
    parser.add_argument("--sigma0", type=float, default=20.0)
    parser.add_argument("--photometry-mode", choices=["catalog", "controlled"], default="catalog")
    parser.add_argument("--bright-count", type=int, default=2)
    parser.add_argument("--bright-peak-snr", type=float, default=12.0)
    parser.add_argument("--weak-peak-snr-min", type=float, default=0.5)
    parser.add_argument("--weak-peak-snr-max", type=float, default=1.5)
    parser.add_argument("--output", type=str, default="outputs/dataset", help="输出根目录")
    args = parser.parse_args()

    if args.catalog is not None:
        catalog = load_binary_catalog(args.catalog)
    else:
        catalog = generate_synthetic_catalog(num_stars=args.synthetic_stars, seed=0)

    camera = CameraModel.pinhole(width=args.width, height=args.height, focal_length_px=args.focal_px, psf_sigma_px=0.70)
    ra, dec, roll = args.attitude_deg or (0.0, 0.0, 0.0)
    cfg = SimConfig(
        attitude_mode="manual" if args.attitude_deg is not None else "random",
        ra_deg=ra,
        dec_deg=dec,
        roll_deg=roll,
        frames=args.frames,
        omega_cam_deg_s=tuple(args.omega_deg_s),
        mag_limit=args.mag_limit,
        quantize_uint16=True,
        flux_mag0_dn=args.flux_mag0, sigma0_dn=args.sigma0,
        photometry_mode=args.photometry_mode, bright_count=args.bright_count,
        bright_peak_snr=args.bright_peak_snr, weak_peak_snr_min=args.weak_peak_snr_min,
        weak_peak_snr_max=args.weak_peak_snr_max,
    )

    out_root = Path(args.output)
    for i in range(args.num_scenes):
        seed = args.base_seed + i
        scene = simulate_starfield(catalog, camera, cfg=cfg, seed=seed)
        scene_dir = export_scene(scene, out_root / f"scene_{i:04d}")
        n0 = scene.stars_per_frame[0].star_ids.shape[0]
        print(f"[{i+1}/{args.num_scenes}] seed={seed} -> {scene_dir} (frames={scene.num_frames}, frame0_stars={n0})")
