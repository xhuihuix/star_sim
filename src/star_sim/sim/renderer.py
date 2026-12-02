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
from .motion import integrate_attitude, random_attitude


def _add_local_patch(
    image: np.ndarray, patch: np.ndarray, cx: int, cy: int, radius: int
) -> None:
    """将 (2r+1, 2r+1) 局部图块叠加到图像 (H, W) 上，自动处理边界裁剪。"""
    H, W = image.shape
    r0 = max(0, cy - radius)
    r1 = min(H, cy + radius + 1)
    c0 = max(0, cx - radius)
    c1 = min(W, cx + radius + 1)
    if r0 >= r1 or c0 >= c1:
        return
    pr0 = r0 - (cy - radius)
    pc0 = c0 - (cx - radius)
    image[r0:r1, c0:c1] += patch[pr0 : pr0 + (r1 - r0), pc0 : pc0 + (c1 - c0)]


def _add_psf_star(
    image: np.ndarray, x0: float, y0: float, flux_dn: float, sigma_px: float, radius: int = 12
) -> None:
    """在亚像素位置 (x0, y0) 叠加二维高斯像素积分星点。"""
    cx = int(np.rint(x0))
    cy = int(np.rint(y0))
    patch = flux_dn * pixel_integrated_psf_2d(cx - x0, cy - y0, sigma_px, radius)
    _add_local_patch(image, patch, cx, cy, radius)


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
    xg, yg = np.meshgrid(
        np.arange(camera.width, dtype=np.float64),
        np.arange(camera.height, dtype=np.float64),
    )
    bg = cfg.background_dn + cfg.gradient_dn_per_px[0] * xg + cfg.gradient_dn_per_px[1] * yg
    return bg + fpn_map if fpn_map is not None else bg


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
    R_init = random_attitude(rng) if R0 is None else np.asarray(R0, dtype=np.float64)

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
    cand_flux = scfg.flux_mag0_dn * (10.0 ** (-0.4 * cand_mags))

    anom_list = list(anomalies) if anomalies is not None else []
    anom_dirs: list[np.ndarray | None] = []
    for a in anom_list:
        if a.kind == "star" or (a.kind == "streak" and a.persistent):
            ray_cam = pixels_to_unit_rays(np.asarray(a.xy_ref, dtype=np.float64), camera)
            anom_dirs.append(R_true[0].T @ ray_cam)
        else:
            anom_dirs.append(None)

    pad = 15.0
    images_f64 = np.empty((K, H, W), dtype=np.float64)
    stars_per_frame: list[FrameStarTruth] = []

    for k in range(K):
        img = base_bg + rng.normal(0.0, scfg.sigma0_dn, size=(H, W))
        xy_k, on_sensor_k, in_front_k = project_unit_rays(cand_dirs @ R_true[k].T, camera)

        in_pad = (
            in_front_k
            & (xy_k[:, 0] >= -pad)
            & (xy_k[:, 0] <= W - 1.0 + pad)
            & (xy_k[:, 1] >= -pad)
            & (xy_k[:, 1] <= H - 1.0 + pad)
        )
        for j in np.flatnonzero(in_pad):
            _add_psf_star(img, float(xy_k[j, 0]), float(xy_k[j, 1]), float(cand_flux[j]), psf_sigma)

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

        images_f64[k] = img
        idx_vis = np.flatnonzero(on_sensor_k)
        snr_approx = (cand_flux[idx_vis] * psf_norm_ref) / max(scfg.sigma0_dn, 1e-12)
        stars_per_frame.append(
            FrameStarTruth(
                star_ids=cand_ids[idx_vis],
                mags=cand_mags[idx_vis],
                flux_dn=cand_flux[idx_vis],
                xy_true_px=xy_k[idx_vis],
                snr_peak_approx=snr_approx,
            )
        )

    if scfg.quantize_uint16:
        images = np.clip(np.rint(images_f64), 0.0, 65535.0).astype(np.uint16)
    else:
        images = images_f64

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
