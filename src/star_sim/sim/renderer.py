"""物理星场序列渲染器（2D 高斯 erf 像素积分 + 异常注入 + uint16 量化）。"""

from __future__ import annotations

from dataclasses import dataclass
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


def _add_single_pixel_spike(image: np.ndarray, x0: float, y0: float, peak_dn: float) -> None:
    """在最近邻像素位置叠加单像素脉冲（用于宇宙线/热像元仿真）。"""
    H, W = image.shape
    ix = int(np.rint(x0))
    iy = int(np.rint(y0))
    if 0 <= ix < W and 0 <= iy < H:
        image[iy, ix] += peak_dn


def _add_streak(
    image: np.ndarray,
    xy: np.ndarray,
    anom: AnomalySpec,
    sigma0_dn: float,
    angle_rad: float | None = None,
) -> None:
    """在指定位置叠加细长亮纹（峰值亮度 z_snr * sigma0_dn）。"""
    peak = anom.z_snr * sigma0_dn
    half_len = 0.5 * max(anom.length_px, 0.5)
    sigma_w = max(0.5 * anom.width_px, 1e-3)
    radius = int(np.ceil(half_len + 4.0 * sigma_w + 2.0))

    x0, y0 = float(xy[0]), float(xy[1])
    cx, cy = int(np.rint(x0)), int(np.rint(y0))
    off = np.arange(-radius, radius + 1, dtype=np.float64)
    XX, YY = np.meshgrid(off + (cx - x0), off + (cy - y0))

    ang = anom.angle_rad if angle_rad is None else float(angle_rad)
    ct, st = np.cos(ang), np.sin(ang)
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


@dataclass(frozen=True)
class _PreparedAnomalyTrack:
    """预计算的异常惯性方向与相对星空角速度。"""

    spec: AnomalySpec
    mode: str
    ref_frame: int
    d_ref_icrf: np.ndarray | None
    d_tip_icrf: np.ndarray | None
    omega_icrf_rad_s: np.ndarray | None


def _prepare_anomaly_tracks(
    anom_list: list[AnomalySpec], R_true: np.ndarray, camera: CameraModel
) -> list[_PreparedAnomalyTrack]:
    K = R_true.shape[0]
    tracks: list[_PreparedAnomalyTrack] = []
    for a in anom_list:
        if a.kind not in ("transient", "streak", "star"):
            raise ValueError(f"Unknown anomaly kind: {a.kind}")
        mode = a.effective_motion_mode()
        ref_k = int(np.clip(a.frame, 0, max(K - 1, 0)))

        if a.motion_mode is None and a.duration_frames is None and a.legacy_all_frames:
            ref_k = 0

        if mode == "sensor_fixed":
            tracks.append(_PreparedAnomalyTrack(a, mode, ref_k, None, None, None))
            continue

        xy_ref = np.asarray(a.xy_ref, dtype=np.float64)
        ray_cam_ref = pixels_to_unit_rays(xy_ref, camera)
        d_ref_icrf = R_true[ref_k].T @ ray_cam_ref

        d_tip_icrf: np.ndarray | None = None
        if a.kind == "streak":
            tip_xy = xy_ref + np.array([np.cos(a.angle_rad), np.sin(a.angle_rad)], dtype=np.float64) * 2.0
            ray_tip = pixels_to_unit_rays(tip_xy, camera)
            d_tip_icrf = R_true[ref_k].T @ ray_tip

        omega_icrf: np.ndarray | None = None
        if mode == "sky_drift":
            eps = 1e-4
            xy_next = xy_ref + np.array([a.vx_px_s * eps, a.vy_px_s * eps], dtype=np.float64)
            ray_next = pixels_to_unit_rays(xy_next, camera)
            d_ray_dt = (ray_next - ray_cam_ref) / eps
            omega_cam = np.cross(ray_cam_ref, d_ray_dt)
            omega_icrf = R_true[ref_k].T @ omega_cam

        tracks.append(_PreparedAnomalyTrack(a, mode, ref_k, d_ref_icrf, d_tip_icrf, omega_icrf))
    return tracks


def _evaluate_anomaly_at_frame(
    track: _PreparedAnomalyTrack,
    frame_idx: int,
    times_s: np.ndarray,
    R_true: np.ndarray,
    camera: CameraModel,
) -> tuple[np.ndarray, bool, bool, float]:
    """计算异常在指定帧的像素坐标、在视场标志、在相机前方标志及拖尾方向角。"""
    a = track.spec
    if track.mode == "sensor_fixed":
        xy = np.asarray(a.xy_ref, dtype=np.float64)
        on_sensor = bool(0.0 <= xy[0] <= camera.width - 1.0 and 0.0 <= xy[1] <= camera.height - 1.0)
        return xy, on_sensor, True, float(a.angle_rad)

    assert track.d_ref_icrf is not None
    if track.mode == "sky_drift" and track.omega_icrf_rad_s is not None:
        dt = float(times_s[frame_idx] - times_s[track.ref_frame])
        rot = exp_so3(track.omega_icrf_rad_s * dt)
        d_icrf_k = rot @ track.d_ref_icrf
        d_tip_k = (rot @ track.d_tip_icrf) if track.d_tip_icrf is not None else None
    else:
        d_icrf_k = track.d_ref_icrf
        d_tip_k = track.d_tip_icrf

    xy, on_sensor, in_front = project_unit_rays(R_true[frame_idx] @ d_icrf_k, camera)
    angle_k = float(a.angle_rad)
    if a.kind == "streak" and d_tip_k is not None and bool(in_front):
        xy_tip, _, tip_front = project_unit_rays(R_true[frame_idx] @ d_tip_k, camera)
        if bool(tip_front):
            delta = xy_tip - xy
            if float(np.hypot(delta[0], delta[1])) > 1e-9:
                angle_k = float(np.arctan2(delta[1], delta[0]))
    return np.asarray(xy, dtype=np.float64), bool(on_sensor), bool(in_front), angle_k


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
    anom_tracks = _prepare_anomaly_tracks(anom_list, R_true, camera)

    noise_scale = scfg.sigma0_dn or np.nan
    images = np.empty((K, H, W), dtype=np.uint16 if scfg.quantize_uint16 else np.float64)
    stars_per_frame: list[FrameStarTruth] = []
    anomalies_per_frame: list[list[dict]] = []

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

        frame_anom_truth: list[dict] = []
        for idx_a, track in enumerate(anom_tracks):
            a = track.spec
            if not a.is_active_at(k, K):
                continue
            xy_a, on_sensor_a, in_front_a, angle_k = _evaluate_anomaly_at_frame(
                track, k, times_s, R_true, camera
            )
            if in_front_a and a.kind in ("transient", "star"):
                if a.psf_scale <= 0.0:
                    _add_single_pixel_spike(img, float(xy_a[0]), float(xy_a[1]), a.z_snr * scfg.sigma0_dn)
                else:
                    eff_sigma = max(psf_sigma * float(a.psf_scale), 1e-3)
                    eff_norm = centered_psf_norm(eff_sigma, radius_px=12)
                    _add_psf_star(
                        img,
                        float(xy_a[0]),
                        float(xy_a[1]),
                        a.z_snr * scfg.sigma0_dn / max(eff_norm, 1e-12),
                        eff_sigma,
                    )
            elif in_front_a and a.kind == "streak":
                _add_streak(img, xy_a, a, scfg.sigma0_dn, angle_rad=angle_k)

            rec = {
                "anomaly_idx": idx_a,
                "kind": a.kind,
                "motion_mode": track.mode,
                "xy_true_px": np.round(xy_a, 4).tolist() if in_front_a else None,
                "z_snr": round(float(a.z_snr), 3),
                "on_sensor": bool(on_sensor_a),
            }
            if a.kind == "streak":
                rec["length_px"] = round(float(a.length_px), 3)
                rec["width_px"] = round(float(a.width_px), 3)
                rec["angle_rad"] = round(float(angle_k), 6)
            else:
                rec["psf_scale"] = round(float(a.psf_scale), 4)
            frame_anom_truth.append(rec)

        anomalies_per_frame.append(frame_anom_truth)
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
        anomalies_per_frame=anomalies_per_frame,
    )
