"""物理星场序列渲染器（2D 高斯 erf 像素积分 + 异常注入 + uint16 量化）。"""

from __future__ import annotations

import numpy as np
from scipy.special import erf
from star_sim.core.camera import pixels_to_unit_rays, project_unit_rays
from star_sim.core.geometry import exp_so3
from star_sim.core.psf import centered_psf_norm, pixel_integrated_psf_2d
from star_sim.core.types import (
    AnomalySpec,
    CameraModel,
    FrameStarTruth,
    SimConfig,
    SimulatedScene,
    StarCatalog,
)
from .motion import attitude_from_radec, integrate_attitude, random_attitude


def _add_local_patch(
    image: np.ndarray, patch: np.ndarray, cx: int, cy: int, radius: int
) -> np.ndarray:
    """将 (2r+1, 2r+1) 局部图块叠加到图像 (H, W) 上，自动处理边界裁剪。"""
    H, W = image.shape
    r0 = max(0, cy - radius)
    r1 = min(H, cy + radius + 1)
    c0 = max(0, cx - radius)
    c1 = min(W, cx + radius + 1)
    if r0 >= r1 or c0 >= c1:
        return patch[:0, :0]
    pr0 = r0 - (cy - radius)
    pc0 = c0 - (cx - radius)
    visible_patch = patch[pr0 : pr0 + (r1 - r0), pc0 : pc0 + (c1 - c0)]
    image[r0:r1, c0:c1] += visible_patch
    return visible_patch


def _add_psf_star(
    image: np.ndarray, x0: float, y0: float, flux_dn: float, sigma_px: float, radius: int = 12
) -> np.ndarray:
    """在亚像素位置 (x0, y0) 叠加二维高斯像素积分星点。"""
    cx = int(np.rint(x0))
    cy = int(np.rint(y0))
    patch = flux_dn * pixel_integrated_psf_2d(cx - x0, cy - y0, sigma_px, radius)
    return _add_local_patch(image, patch, cx, cy, radius)


def _add_streak(image: np.ndarray, xy: np.ndarray, anom: AnomalySpec, sigma0_dn: float) -> None:
    """在指定位置叠加细长亮纹（峰值亮度 z_snr * sigma0_dn）。"""
    peak = anom.z_snr * sigma0_dn
    half_len = 0.5 * anom.length_px
    sigma_w = max(0.5 * anom.width_px, 1e-3)
    radius = int(np.ceil(half_len + 4.0 * sigma_w + 2.0))

    x0, y0 = float(xy[0]), float(xy[1])
    cx, cy = int(np.rint(x0)), int(np.rint(y0))
    off = np.arange(-radius, radius + 1, dtype=np.float64)
    XX, YY = np.meshgrid(off + (cx - x0), off + (cy - y0))

    ct, st = np.cos(anom.angle_rad), np.sin(anom.angle_rad)
    u = XX * ct + YY * st
    t = -XX * st + YY * ct
    along = 0.5 * (erf((u + half_len) / np.sqrt(2.0)) - erf((u - half_len) / np.sqrt(2.0)))
    patch = peak * np.exp(-0.5 * (t / sigma_w) ** 2) * along
    _add_local_patch(image, patch, cx, cy, radius)


def _make_base_background(
    camera: CameraModel, cfg: SimConfig, fpn_map: np.ndarray | None = None
) -> np.ndarray:
    x = np.arange(camera.width, dtype=np.float64)
    y = np.arange(camera.height, dtype=np.float64)[:, None]
    bg = cfg.background_dn + cfg.gradient_dn_per_px[0] * x + cfg.gradient_dn_per_px[1] * y
    return bg + fpn_map if fpn_map is not None else bg


def _inside_image(xy, camera, margin):
    """Positive margin excludes edge stars; a negative margin includes PSF wings."""
    x, y = xy.T
    return (
        (x >= margin)
        & (x <= camera.width - 1 - margin)
        & (y >= margin)
        & (y <= camera.height - 1 - margin)
    )


_RENDER_MARGIN = -15.0
_UINT16_MAX = np.iinfo(np.uint16).max


def _controlled_flux(mags, ids, dirs, camera, cfg, attitudes, psf_sigma):
    """Choose persistent, separated bright catalog stars; fix flux across all frames.

    All remaining catalog stars (including stars entering the FOV) get weak flux.
    The weak band uses catalog magnitude order, not per-frame random amplitudes.
    """
    persistent = np.ones(len(mags), dtype=bool)
    seen = np.zeros(len(mags), dtype=bool)
    xy0 = None
    for R in attitudes:
        xy, vis, front = project_unit_rays(dirs @ R.T, camera)
        if xy0 is None:
            xy0 = xy
        persistent &= vis & _inside_image(xy, camera, 16)
        seen |= front & _inside_image(xy, camera, _RENDER_MARGIN)
    selected = []
    for i in np.lexsort((ids, mags)):
        if persistent[i] and all(
            np.linalg.norm(xy0[i] - xy0[j]) >= 32 for j in selected
        ):
            selected.append(i)
            if len(selected) == cfg.bright_count:
                break
    if len(selected) != cfg.bright_count:
        raise ValueError(
            f"only {len(selected)} separated persistent stars; change seed/FOV or bright_count"
        )
    weak = seen
    weak[selected] = False
    if np.any(weak):
        lo, hi = np.min(mags[weak]), np.max(mags[weak])
        frac = np.clip((mags - lo) / max(hi - lo, 1e-12), 0, 1)
    else:
        frac = np.ones(len(mags))
    z = cfg.weak_peak_snr_max - frac * (cfg.weak_peak_snr_max - cfg.weak_peak_snr_min)
    z[selected] = cfg.bright_peak_snr
    peak = pixel_integrated_psf_2d(0, 0, psf_sigma, 12).max()
    return z * cfg.sigma0_dn / peak


def simulate_starfield(
    catalog: StarCatalog,
    camera: CameraModel,
    cfg: SimConfig | None = None,
    seed: int = 2026,
    R0: np.ndarray | None = None,
    omega_cam_rad_s: np.ndarray | None = None,
    anomalies: list[AnomalySpec] | None = None,
    render_psf_sigma_px: float | None = None,
    fpn_map: np.ndarray | None = None,
) -> SimulatedScene:
    """生成多帧物理星图序列（纯内存返回 SimulatedScene，不写磁盘）。"""
    scfg = SimConfig() if cfg is None else cfg
    rng = np.random.default_rng(seed)

    times_s = np.arange(scfg.frames, dtype=np.float64) * scfg.frame_interval_s
    if R0 is not None:
        R_init = np.asarray(R0, dtype=np.float64)
    elif scfg.attitude_mode == "manual":
        R_init = attitude_from_radec(scfg.ra_deg, scfg.dec_deg, scfg.roll_deg)
    else:
        R_init = random_attitude(rng)

    if omega_cam_rad_s is not None:
        omega = np.asarray(omega_cam_rad_s, dtype=np.float64)
    elif scfg.zero_motion:
        omega = np.zeros(3, dtype=np.float64)
    else:
        omega = np.deg2rad(np.asarray(scfg.omega_cam_deg_s, dtype=np.float64))

    R_nominal, rel_rotations = integrate_attitude(R_init, times_s, omega)

    # 若开启帧间微抖动，则真值姿态叠加随机小扰动，而输入的 rel_rotations 保持名义值
    R_true = R_nominal.copy()
    if scfg.jitter_sigma_px > 0.0 and scfg.frames > 1:
        sigma_rad = scfg.jitter_sigma_px / camera.focal_length_px
        for k in range(1, scfg.frames):
            jitter_rotvec = np.array(
                [rng.normal(0.0, sigma_rad), rng.normal(0.0, sigma_rad), 0.0],
                dtype=np.float64,
            )
            R_true[k] = exp_so3(jitter_rotvec) @ R_nominal[k]

    K = scfg.frames
    H, W = camera.height, camera.width
    psf_sigma = camera.psf_sigma_px if render_psf_sigma_px is None else float(render_psf_sigma_px)
    psf_norm_ref = centered_psf_norm(psf_sigma, radius_px=12)
    base_bg = _make_base_background(camera, scfg, fpn_map)

    cat_mask = catalog.mags <= scfg.mag_limit
    cand_ids = catalog.ids[cat_mask]
    cand_mags = catalog.mags[cat_mask]
    cand_dirs = catalog.dirs_icrf[cat_mask]
    if scfg.photometry_mode == "controlled":
        cand_flux = _controlled_flux(cand_mags, cand_ids, cand_dirs, camera, scfg, R_true, psf_sigma)
    else:
        cand_flux = scfg.flux_mag0_dn * (10.0 ** (-0.4 * cand_mags))

    anom_list = list(anomalies) if anomalies is not None else []
    anom_dirs: list[np.ndarray | None] = []
    for a in anom_list:
        if a.kind == "star" or (a.kind == "streak" and a.persistent):
            ray_cam = pixels_to_unit_rays(np.asarray(a.xy_ref, dtype=np.float64), camera)
            anom_dirs.append(R_true[0].T @ ray_cam)
        else:
            anom_dirs.append(None)

    noise_scale = scfg.sigma0_dn or np.nan
    images = np.empty((K, H, W), dtype=np.uint16 if scfg.quantize_uint16 else np.float64)
    stars_per_frame: list[FrameStarTruth] = []

    for k in range(K):
        img = rng.normal(0.0, scfg.sigma0_dn, size=(H, W))
        np.add(base_bg, img, out=img)
        xy_k, on_sensor_k, in_front_k = project_unit_rays(cand_dirs @ R_true[k].T, camera)

        in_pad = in_front_k & _inside_image(xy_k, camera, _RENDER_MARGIN)
        peak_dn = []
        matched_dn = []
        for j in np.flatnonzero(in_pad):
            signal = _add_psf_star(img, float(xy_k[j, 0]), float(xy_k[j, 1]), float(cand_flux[j]), psf_sigma)
            if on_sensor_k[j]:
                peak_dn.append(signal.max())
                matched_dn.append(np.linalg.norm(signal))

        for a, d_icrf in zip(anom_list, anom_dirs):
            if a.kind == "star":
                xy, _, in_front = project_unit_rays(R_true[k] @ d_icrf, camera)
                if in_front:
                    _add_psf_star(
                        img, float(xy[0]), float(xy[1]), a.z_snr * scfg.sigma0_dn / psf_norm_ref, psf_sigma
                    )
            elif a.kind == "transient":
                if k == a.frame:
                    _add_psf_star(
                        img,
                        float(a.xy_ref[0]),
                        float(a.xy_ref[1]),
                        a.z_snr * scfg.sigma0_dn / psf_norm_ref,
                        psf_sigma,
                    )
            elif a.kind == "streak":
                if a.persistent:
                    xy, _, in_front = project_unit_rays(R_true[k] @ d_icrf, camera)
                    if in_front:
                        _add_streak(img, xy, a, scfg.sigma0_dn)
                elif k == a.frame:
                    _add_streak(img, np.asarray(a.xy_ref, dtype=np.float64), a, scfg.sigma0_dn)
            else:
                raise ValueError(f"Unknown anomaly kind: {a.kind}")

        if scfg.quantize_uint16:
            np.rint(img, out=img)
            np.clip(img, 0.0, _UINT16_MAX, out=img)
        images[k] = img
        # Release the frame before allocating the next noise buffer.
        del img
        idx_vis = np.flatnonzero(on_sensor_k)
        stars_per_frame.append(
            FrameStarTruth(
                star_ids=cand_ids[idx_vis],
                mags=cand_mags[idx_vis],
                flux_dn=cand_flux[idx_vis],
                xy_true_px=xy_k[idx_vis],
                snr_peak_approx=np.asarray(peak_dn) / noise_scale,
                snr_matched_approx=np.asarray(matched_dn) / noise_scale,
            )
        )

    return SimulatedScene(
        images=images,
        times_s=times_s,
        rel_rotations=rel_rotations,
        camera=camera,
        config=scfg,
        seed=seed,
        R_true=R_true,
        omega_cam_rad_s=omega,
        stars_per_frame=stars_per_frame,
        anomalies=anom_list,
    )
