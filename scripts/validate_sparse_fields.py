"""Validate both candidate CSV files over the full simulated trajectory."""

import csv
import argparse

import numpy as np
from scipy.spatial.distance import pdist

from star_sim import (
    CameraModel,
    SimConfig,
    integrate_attitude,
    load_binary_catalog,
    random_attitude,
)
from star_sim.core.camera import project_unit_rays
from star_sim.core.psf import pixel_integrated_psf_1d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", help="HIP .scat catalog")
    cat = load_binary_catalog(parser.parse_args().catalog)
    mask = cat.mags <= 7.5
    ds = cat.dirs_icrf[mask]
    ms = cat.mags[mask]
    ids = cat.ids[mask]
    cfg = SimConfig(mag_limit=7.5)
    times = np.arange(cfg.frames) * cfg.frame_interval_s
    for H in [384, 512]:
        cam = CameraModel.pinhole(512, H, 1400)
        with open(f"natural_{H}.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        for n in [2, 3, 4]:
            good = []
            for row in rows:
                if int(row["n"]) != n:
                    continue
                seed = int(row["seed"])
                R0 = random_attitude(np.random.default_rng(seed))
                Rs, _ = integrate_attitude(R0, times, np.deg2rad(cfg.omega_cam_deg_s))
                bright_ids = np.array(list(map(int, row["bright_ids"].split(";"))))
                bright = np.isin(ids, bright_ids)
                weakest = np.inf
                maxweak = 0
                weakcounts = []
                stable = True
                for R in Rs:
                    xy, vis, _ = project_unit_rays(ds @ R.T, cam)
                    i = np.flatnonzero(vis)
                    p = xy[i]
                    h = pixel_integrated_psf_1d(np.rint(p) - p, 0.7).prod(axis=1)
                    z = h * 10 ** (-0.4 * ms[i]) / 20
                    b = bright[i]
                    if (
                        b.sum() != n
                        or np.any(p[b] < 16)
                        or np.any(p[b] > np.array([cam.width - 17, cam.height - 17]))
                    ):
                        stable = False
                        break
                    if pdist(p[b]).min() < 32:
                        stable = False
                        break
                    weakest = min(weakest, z[b].min())
                    maxweak = max(maxweak, z[~b].max(initial=0))
                    weakcounts.append(z[~b])
                if not stable:
                    continue
                flux = 8 / weakest
                if maxweak * flux > 2:
                    continue
                count = min(
                    np.sum((x * flux >= 0.5) & (x * flux <= 2)) for x in weakcounts
                )
                if count >= 4:
                    good.append(
                        (
                            int(count),
                            seed,
                            flux,
                            maxweak * flux,
                            bright_ids.tolist(),
                            float(row["ra"]),
                            float(row["dec"]),
                        )
                    )
            good.sort(reverse=True)
            print(H, n, "valid", len(good), "top", good[:3], flush=True)


if __name__ == "__main__":
    main()
