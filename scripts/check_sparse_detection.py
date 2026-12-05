"""Requires StarID on PYTHONPATH. Generates examples and measures one-to-one truth matches (2 px)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from star_id.algos.detectors import (
    NavigationConfig,
    detect_stars,
    select_navigation_tracks,
)

from star_sim import (
    CameraModel,
    SimConfig,
    export_scene,
    load_binary_catalog,
    simulate_starfield,
)


def match(xy, truth):
    if not len(xy) or not len(truth):
        return np.empty(0, dtype=int)
    d = cdist(xy, truth)
    r, c = linear_sum_assignment(np.where(d <= 2, d, 1e6))
    return c[d[r, c] <= 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog", help="HIP .scat catalog")
    ap.add_argument("output")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    cat = load_binary_catalog(a.catalog)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    cases = [
        ("natural2", 384, 18477, 4614.072919872823, 2),
        ("natural3", 384, 4431, 1749.2534656853668, 3),
        ("natural2_square", 512, 16964, 2356.8901193622266, 2),
        ("natural3_square", 512, 6686, 1824.2120705669342, 3),
    ]
    cases += [
        (f"controlled{n}", 384, 18477, SimConfig.flux_mag0_dn, n) for n in (2, 3, 4)
    ]
    rows = []
    summary = []
    for name, H, seed, flux, n in cases:
        cam = CameraModel.pinhole(512, H, 1400)
        cfg = SimConfig(
            mag_limit=7.5,
            flux_mag0_dn=flux,
            photometry_mode="controlled"
            if name.startswith("controlled")
            else "catalog",
            bright_count=n,
        )
        s = simulate_starfield(cat, cam, cfg, seed=seed)
        if a.export:
            export_scene(s, out / name)
        bright_ids = (
            s.stars_per_frame[0]
            .star_ids[s.stars_per_frame[0].snr_peak_approx >= 6]
            .tolist()
        )
        bright_counts = []
        weak_counts = []
        maxweak = []
        nav_d = []
        for k, t in enumerate(s.stars_per_frame):
            bright = t.snr_peak_approx >= 6
            bright_counts.append(int(bright.sum()))
            weak_counts.append(
                int(np.sum((t.snr_peak_approx >= 0.5) & (t.snr_peak_approx <= 2)))
            )
            maxweak.append(float(t.snr_peak_approx[~bright].max(initial=0)))
            for threshold in (2.0, 3.0, 4.5, 6.0):
                d = detect_stars(
                    s.images[k],
                    cfg=NavigationConfig(threshold_snr=threshold, min_area_px=2),
                )
                hits = match(d.xy_px, t.xy_true_px)
                rows.append(
                    dict(
                        case=name,
                        frame=k,
                        threshold=threshold,
                        detected=len(d.xy_px),
                        true_matches=len(hits),
                        unmatched=len(d.xy_px) - len(hits),
                        bright_matches=int(bright[hits].sum()),
                        weak_matches=int((t.snr_peak_approx[hits] <= 2).sum()),
                    )
                )
                if threshold == 4.5 and k < 6:
                    nav_d.append(d)
        tracks = select_navigation_tracks(nav_d, s.rel_rotations[:6], cam)
        nav_hits = match(
            np.array([tr.reference_xy_px for tr in tracks]).reshape(-1, 2),
            s.stars_per_frame[0].xy_true_px,
        )
        summary.append(
            dict(
                case=name,
                height=H,
                seed=seed,
                flux=flux,
                stars0=len(s.stars_per_frame[0].star_ids),
                bright_ids=bright_ids,
                bright_counts=bright_counts,
                weak_min_count=min(weak_counts),
                max_nonbright_peak=max(maxweak),
                nav_ids=s.stars_per_frame[0].star_ids[nav_hits].tolist(),
                nav_tracks=len(tracks),
            )
        )
        print(summary[-1], flush=True)
    with (out / "detections.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
