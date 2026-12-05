"""Scan 20,000 initial pointings and write natural_384.csv and natural_512.csv."""

import csv
import argparse

import numpy as np
from scipy.spatial import cKDTree

from star_sim import CameraModel, SimConfig, load_binary_catalog, random_attitude
from star_sim.core.camera import project_unit_rays
from star_sim.core.psf import pixel_integrated_psf_2d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", help="HIP .scat catalog")
    cat = load_binary_catalog(parser.parse_args().catalog)
    m = cat.mags <= 7.5
    dirs = cat.dirs_icrf[m]
    mags = cat.mags[m]
    ids = cat.ids[m]
    tree = cKDTree(dirs)
    for H in (384, 512):
        cam = CameraModel.pinhole(512, H, 1400)
        r = 2 * np.sin(np.arctan(np.hypot(cam.cx_px, cam.cy_px) / cam.fx_px) / 2)
        factor = (
            SimConfig.flux_mag0_dn * pixel_integrated_psf_2d(0, 0, 0.7, 12).max() / 20
        )
        rows = []
        counts = {n: [0, 0, 0] for n in [2, 3, 4]}
        bright_hist = []
        for seed in range(20000):
            R = random_attitude(np.random.default_rng(seed))
            idx = np.array(tree.query_ball_point(R[2], r), dtype=int)
            xy, vis, _ = project_unit_rays(dirs[idx] @ R.T, cam)
            idx = np.sort(idx[vis])
            z = factor * 10 ** (-0.4 * mags[idx])
            bright_hist.append((len(z), sum(z >= 6), sum(mags[idx] <= 6.5)))
            for n in [2, 3, 4]:
                if len(z) < n + 4:
                    continue
                gap = z[n - 1] / z[n]
                weak = z[n:] * 8 / z[n - 1]
                nw = sum((weak >= 0.5) & (weak <= 2))
                counts[n][0] += int(sum(z >= 6) == n and max(z[n:]) <= 2)
                counts[n][1] += int(gap >= 4)
                counts[n][2] += int(gap >= 4 and nw >= 4)
                if gap >= 4 and nw >= 4:
                    rows.append(
                        dict(
                            height=H,
                            n=n,
                            seed=seed,
                            stars=len(z),
                            gap=gap,
                            weak_count=nw,
                            flux=SimConfig.flux_mag0_dn * 8 / z[n - 1],
                            bright_ids=";".join(map(str, ids[idx[:n]])),
                            bright_mags=";".join(map(str, mags[idx[:n]])),
                            next_mag=mags[idx[n]],
                            ra=np.degrees(np.arctan2(R[2, 1], R[2, 0])) % 360,
                            dec=np.degrees(np.arcsin(R[2, 2])),
                        )
                    )
        print(
            H,
            "median total bright default6.5",
            np.median(bright_hist, axis=0),
            "counts",
            counts,
            flush=True,
        )
        for n in [2, 3, 4]:
            rr = sorted(
                [x for x in rows if x["n"] == n],
                key=lambda x: (-x["weak_count"], -x["gap"]),
            )
            print(n, rr[:3], flush=True)
        with open(f"natural_{H}.csv", "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=(
                    "height",
                    "n",
                    "seed",
                    "stars",
                    "gap",
                    "weak_count",
                    "flux",
                    "bright_ids",
                    "bright_mags",
                    "next_mag",
                    "ra",
                    "dec",
                ),
            )
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
