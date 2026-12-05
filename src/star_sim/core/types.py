"""全局数据契约（Data Contracts）。

严格遵守 0-based 像素中心坐标与右手系相机坐标约定（见 specs/00_OVERVIEW.md）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


VALID_MOTION_MODES = ("sensor_fixed", "sky_locked", "sky_drift")


@dataclass(frozen=True)
class CameraModel:
    """针孔 + 可选 Brown-Conrady (ep_eq) 畸变相机模型。"""

    width: int
    height: int
    focal_length_m: float
    pixel_size_x_m: float
    pixel_size_y_m: float
    cx_px: float
    cy_px: float
    psf_sigma_px: float = 0.70
    ep1: float = 0.0
    ep2: float = 0.0
    eq1: float = 0.0
    eq2: float = 0.0

    @property
    def fx_px(self) -> float:
        return self.focal_length_m / self.pixel_size_x_m

    @property
    def fy_px(self) -> float:
        return self.focal_length_m / self.pixel_size_y_m

    @property
    def focal_length_px(self) -> float:
        return 0.5 * (self.fx_px + self.fy_px)

    @classmethod
    def pinhole(
        cls,
        width: int = 512,
        height: int = 384,
        focal_length_px: float = 1400.0,
        pixel_size_m: float = 3.76e-6,
        psf_sigma_px: float = 0.70,
    ) -> "CameraModel":
        """构造理想针孔相机，主点位于 (W-1)/2, (H-1)/2。"""
        return cls(
            width=width,
            height=height,
            focal_length_m=focal_length_px * pixel_size_m,
            pixel_size_x_m=pixel_size_m,
            pixel_size_y_m=pixel_size_m,
            cx_px=(width - 1) / 2.0,
            cy_px=(height - 1) / 2.0,
            psf_sigma_px=psf_sigma_px,
        )

    def to_dict(self) -> dict:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "focal_length_m": float(self.focal_length_m),
            "pixel_size_x_m": float(self.pixel_size_x_m),
            "pixel_size_y_m": float(self.pixel_size_y_m),
            "cx_px": float(self.cx_px),
            "cy_px": float(self.cy_px),
            "psf_sigma_px": float(self.psf_sigma_px),
            "ep1": float(self.ep1),
            "ep2": float(self.ep2),
            "eq1": float(self.eq1),
            "eq2": float(self.eq2),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraModel":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            focal_length_m=float(data["focal_length_m"]),
            pixel_size_x_m=float(data["pixel_size_x_m"]),
            pixel_size_y_m=float(data["pixel_size_y_m"]),
            cx_px=float(data["cx_px"]),
            cy_px=float(data["cy_px"]),
            psf_sigma_px=float(data.get("psf_sigma_px", 0.70)),
            ep1=float(data.get("ep1", 0.0)),
            ep2=float(data.get("ep2", 0.0)),
            eq1=float(data.get("eq1", 0.0)),
            eq2=float(data.get("eq2", 0.0)),
        )


@dataclass(frozen=True)
class StarCatalog:
    """星表数据结构（按星等 mags 升序排列）。"""

    ids: np.ndarray        # (N,) int64 星号
    mags: np.ndarray       # (N,) float64 仪器等效星等
    dirs_icrf: np.ndarray  # (N, 3) float64 惯性系单位方向向量


@dataclass(frozen=True)
class AnomalySpec:
    """可控异常注入描述（支持 transient / streak / star 及三种运动模式）。"""

    kind: str                  # "transient" | "streak" | "star"
    xy_ref: tuple[float, float] = (120.0, 100.0)  # 参考帧 (frame) 像素位置 [x, y]
    z_snr: float = 15.0        # 相对背景 sigma0 的信噪比强度
    frame: int = 0             # 起始/参考帧号（0-based）
    persistent: bool = False   # 旧版兼容字段：True 时默认锁定惯性天空并全序列可见
    length_px: float = 14.0    # streak 长度 [px]
    width_px: float = 1.8      # streak 宽度 [px]
    angle_rad: float = 0.0     # streak 方向角 [rad]
    duration_frames: int | None = None  # 持续帧数；None 按旧版兼容语义，<=0 表示从 frame 到末帧
    motion_mode: str | None = None  # "sensor_fixed" | "sky_locked" | "sky_drift"
    vx_px_s: float = 0.0       # sky_drift 模式下相对星空的 X 速度 [px/s]
    vy_px_s: float = 0.0       # sky_drift 模式下相对星空的 Y 速度 [px/s]
    psf_scale: float = 1.0     # transient/star PSF 缩放因子（<=0 表示单像素脉冲）
    enabled: bool = True       # 是否启用该异常注入

    @property
    def legacy_all_frames(self) -> bool:
        """旧版星点和持续亮纹的坐标锚定在第 0 帧。"""
        return self.kind == "star" or (self.kind == "streak" and self.persistent)

    def effective_motion_mode(self) -> str:
        """返回生效的运动模式，兼容未显式指定 motion_mode 的旧版配置。"""
        if self.motion_mode is not None:
            if self.motion_mode not in VALID_MOTION_MODES:
                raise ValueError(f"Unknown motion_mode: {self.motion_mode}")
            return self.motion_mode
        if self.legacy_all_frames:
            return "sky_locked"
        return "sensor_fixed"

    def effective_duration_frames(self, total_frames: int) -> int:
        """返回生效的持续帧数（至少为 0）。"""
        if self.duration_frames is not None:
            if self.duration_frames <= 0:
                return max(0, total_frames - max(0, self.frame))
            return int(self.duration_frames)
        if self.legacy_all_frames:
            return max(0, total_frames)
        return 1

    def is_active_at(self, frame_idx: int, total_frames: int) -> bool:
        """判断异常在指定帧是否激活。"""
        if not self.enabled:
            return False
        if self.duration_frames is None and self.legacy_all_frames:
            return 0 <= frame_idx < total_frames
        start = max(0, int(self.frame))
        dur = self.effective_duration_frames(total_frames)
        return start <= frame_idx < min(total_frames, start + dur)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "xy_ref": [float(self.xy_ref[0]), float(self.xy_ref[1])],
            "z_snr": float(self.z_snr),
            "frame": int(self.frame),
            "duration_frames": None if self.duration_frames is None else int(self.duration_frames),
            "persistent": bool(self.persistent),
            "motion_mode": self.motion_mode,
            "vx_px_s": float(self.vx_px_s),
            "vy_px_s": float(self.vy_px_s),
            "psf_scale": float(self.psf_scale),
            "length_px": float(self.length_px),
            "width_px": float(self.width_px),
            "angle_rad": float(self.angle_rad),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AnomalySpec":
        raw_dur = data.get("duration_frames")
        raw_mode = data.get("motion_mode")
        return cls(
            kind=str(data["kind"]),
            xy_ref=(float(data["xy_ref"][0]), float(data["xy_ref"][1])),
            z_snr=float(data.get("z_snr", 15.0)),
            frame=int(data.get("frame", 0)),
            duration_frames=None if raw_dur is None else int(raw_dur),
            persistent=bool(data.get("persistent", False)),
            motion_mode=None if raw_mode is None else str(raw_mode),
            vx_px_s=float(data.get("vx_px_s", 0.0)),
            vy_px_s=float(data.get("vy_px_s", 0.0)),
            psf_scale=float(data.get("psf_scale", 1.0)),
            length_px=float(data.get("length_px", 14.0)),
            width_px=float(data.get("width_px", 1.8)),
            angle_rad=float(data.get("angle_rad", 0.0)),
            enabled=bool(data.get("enabled", True)),
        )



@dataclass(frozen=True)
class SimConfig:
    """物理星图序列仿真配置（以相机系三轴角速度 omega_cam_deg_s 驱动多帧运动）。"""

    frames: int = 10
    frame_interval_s: float = 0.4
    omega_cam_deg_s: tuple[float, float, float] = (0.10, -0.05, 0.01)
    zero_motion: bool = False

    mag_limit: float = 6.5
    flux_mag0_dn: float = 4000.0
    background_dn: float = 1200.0
    gradient_dn_per_px: tuple[float, float] = (0.05, 0.08)
    sigma0_dn: float = 20.0
    jitter_sigma_px: float = 0.0
    quantize_uint16: bool = True
    # Controlled benchmark only: targets are centered, noiseless peak / sigma0.
    photometry_mode: str = "catalog"
    bright_count: int = 2
    bright_peak_snr: float = 12.0
    weak_peak_snr_min: float = 0.5
    weak_peak_snr_max: float = 1.5

    # Initial pointing, degrees, in the catalog inertial frame.
    attitude_mode: str = "random"
    ra_deg: float = 0.0
    dec_deg: float = 0.0
    roll_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.frames < 1:
            raise ValueError("frames must be positive")
        if not np.isfinite(self.sigma0_dn) or self.sigma0_dn < 0:
            raise ValueError("sigma0_dn must be finite and nonnegative")
        if self.attitude_mode not in ("random", "manual"):
            raise ValueError("attitude_mode must be random or manual")
        if (
            not np.all(np.isfinite([self.ra_deg, self.dec_deg, self.roll_deg]))
            or not -90 <= self.dec_deg <= 90
        ):
            raise ValueError("require finite RA/Dec/roll and -90 <= Dec <= 90 degrees")
        if self.photometry_mode not in ("catalog", "controlled"):
            raise ValueError("photometry_mode must be catalog or controlled")
        if self.photometry_mode == "controlled":
            if (
                not isinstance(self.bright_count, (int, np.integer))
                or self.bright_count < 1
            ):
                raise ValueError("bright_count must be a positive integer")
            values = [
                self.sigma0_dn,
                self.bright_peak_snr,
                self.weak_peak_snr_min,
                self.weak_peak_snr_max,
            ]
            if not np.all(np.isfinite(values)) or not (
                self.sigma0_dn > 0
                and 0
                <= self.weak_peak_snr_min
                <= self.weak_peak_snr_max
                < self.bright_peak_snr
            ):
                raise ValueError(
                    "require sigma0 > 0 and 0 <= weak min <= weak max < bright SNR"
                )

    def to_dict(self) -> dict:
        return {
            "frames": int(self.frames),
            "frame_interval_s": float(self.frame_interval_s),
            "omega_cam_deg_s": [
                float(self.omega_cam_deg_s[0]),
                float(self.omega_cam_deg_s[1]),
                float(self.omega_cam_deg_s[2]),
            ],
            "zero_motion": bool(self.zero_motion),
            "mag_limit": float(self.mag_limit),
            "flux_mag0_dn": float(self.flux_mag0_dn),
            "background_dn": float(self.background_dn),
            "gradient_dn_per_px": [float(self.gradient_dn_per_px[0]), float(self.gradient_dn_per_px[1])],
            "sigma0_dn": float(self.sigma0_dn),
            "jitter_sigma_px": float(self.jitter_sigma_px),
            "quantize_uint16": bool(self.quantize_uint16),
            "attitude_mode": self.attitude_mode,
            "ra_deg": float(self.ra_deg),
            "dec_deg": float(self.dec_deg),
            "roll_deg": float(self.roll_deg),
            "photometry_mode": self.photometry_mode,
            "bright_count": int(self.bright_count),
            "bright_peak_snr": float(self.bright_peak_snr),
            "weak_peak_snr_min": float(self.weak_peak_snr_min),
            "weak_peak_snr_max": float(self.weak_peak_snr_max),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SimConfig":
        raw_omega = data.get("omega_cam_deg_s", (0.10, -0.05, 0.01))
        return cls(
            frames=int(data.get("frames", 10)),
            frame_interval_s=float(data.get("frame_interval_s", 0.4)),
            omega_cam_deg_s=(
                float(raw_omega[0]),
                float(raw_omega[1]),
                float(raw_omega[2]),
            ),
            zero_motion=bool(data.get("zero_motion", False)),
            mag_limit=float(data.get("mag_limit", 6.5)),
            flux_mag0_dn=float(data.get("flux_mag0_dn", 4000.0)),
            background_dn=float(data.get("background_dn", 1200.0)),
            gradient_dn_per_px=(
                float(data.get("gradient_dn_per_px", (0.05, 0.08))[0]),
                float(data.get("gradient_dn_per_px", (0.05, 0.08))[1]),
            ),
            sigma0_dn=float(data.get("sigma0_dn", 20.0)),
            jitter_sigma_px=float(data.get("jitter_sigma_px", 0.0)),
            quantize_uint16=bool(data.get("quantize_uint16", True)),
            attitude_mode=str(data.get("attitude_mode", "random")),
            ra_deg=float(data.get("ra_deg", 0.0)),
            dec_deg=float(data.get("dec_deg", 0.0)),
            roll_deg=float(data.get("roll_deg", 0.0)),
            photometry_mode=str(data.get("photometry_mode", "catalog")),
            bright_count=int(data.get("bright_count", 2)),
            bright_peak_snr=float(data.get("bright_peak_snr", 12.0)),
            weak_peak_snr_min=float(data.get("weak_peak_snr_min", 0.5)),
            weak_peak_snr_max=float(data.get("weak_peak_snr_max", 1.5)),
        )


@dataclass(frozen=True)
class FrameStarTruth:
    """单帧视场内的真值恒星记录（用于 JSON 导出与 GUI 叠加检查）。"""

    star_ids: np.ndarray  # (M_k,) int64
    mags: np.ndarray  # (M_k,) float64
    flux_dn: np.ndarray  # (M_k,) float64
    xy_true_px: np.ndarray  # (M_k, 2) float64
    snr_peak_approx: np.ndarray  # (M_k,) noiseless peak / background sigma
    snr_matched_approx: np.ndarray | None = None  # PSF L2 SNR, optional for old files

    def to_records(self) -> list[dict]:
        records = []
        for i in range(self.star_ids.shape[0]):
            records.append(
                {
                    "star_id": int(self.star_ids[i]),
                    "mag": round(float(self.mags[i]), 4),
                    "flux_dn": round(float(self.flux_dn[i]), 3),
                    "xy_true_px": [
                        round(float(self.xy_true_px[i, 0]), 4),
                        round(float(self.xy_true_px[i, 1]), 4),
                    ],
                    "snr_peak_approx": round(float(self.snr_peak_approx[i]), 3)
                    if np.isfinite(self.snr_peak_approx[i])
                    else None,
                }
            )
            if self.snr_matched_approx is not None:
                records[-1]["snr_matched_approx"] = (
                    round(float(self.snr_matched_approx[i]), 3)
                    if np.isfinite(self.snr_matched_approx[i])
                    else None
                )
        return records

    @classmethod
    def from_records(
        cls, records: list[dict], *, empty_has_matched: bool = False
    ) -> "FrameStarTruth":
        if not records:
            return cls(
                star_ids=np.empty(0, dtype=np.int64),
                mags=np.empty(0, dtype=np.float64),
                flux_dn=np.empty(0, dtype=np.float64),
                xy_true_px=np.empty((0, 2), dtype=np.float64),
                snr_peak_approx=np.empty(0, dtype=np.float64),
                snr_matched_approx=np.empty(0) if empty_has_matched else None,
            )
        return cls(
            star_ids=np.array([r["star_id"] for r in records], dtype=np.int64),
            mags=np.array([r["mag"] for r in records], dtype=np.float64),
            flux_dn=np.array([r["flux_dn"] for r in records], dtype=np.float64),
            xy_true_px=np.array([r["xy_true_px"] for r in records], dtype=np.float64),
            snr_peak_approx=np.array(
                [r["snr_peak_approx"] for r in records], dtype=np.float64
            ),
            snr_matched_approx=np.array(
                [r["snr_matched_approx"] for r in records], dtype=np.float64
            )
            if all("snr_matched_approx" in r for r in records)
            else None,
        )


@dataclass
class SimulatedScene:
    """完整的内存仿真场景（包含算法输入与真值，可被 GUI 预览或 IO 导出）。"""

    images: np.ndarray                     # (K, H, W) uint16 或 float64
    times_s: np.ndarray                    # (K,) float64
    rel_rotations: np.ndarray              # (K, 3, 3) float64
    camera: CameraModel
    config: SimConfig
    seed: int
    R_true: np.ndarray                     # (K, 3, 3) float64
    omega_cam_rad_s: np.ndarray            # (3,) float64
    stars_per_frame: list[FrameStarTruth]
    anomalies: list[AnomalySpec] = field(default_factory=list)
    anomalies_per_frame: list[list[dict]] = field(default_factory=list)

    @property
    def num_frames(self) -> int:
        return int(self.images.shape[0])
