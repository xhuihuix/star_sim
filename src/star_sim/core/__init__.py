"""Pure physics, geometry, catalog, and data contracts (zero UI/IO dependencies)."""

from .camera import pixels_to_unit_rays, project_unit_rays
from .catalog import generate_synthetic_catalog, load_binary_catalog
from .geometry import angular_separation, attitude_error_rad, exp_so3, rotation_axis_angle, skew
from .psf import centered_psf_norm, pixel_integrated_psf_1d, pixel_integrated_psf_2d
from .types import (
    AnomalySpec,
    CameraModel,
    FrameStarTruth,
    SimConfig,
    SimulatedScene,
    StarCatalog,
)

__all__ = [
    "AnomalySpec",
    "CameraModel",
    "FrameStarTruth",
    "SimConfig",
    "SimulatedScene",
    "StarCatalog",
    "angular_separation",
    "attitude_error_rad",
    "centered_psf_norm",
    "exp_so3",
    "generate_synthetic_catalog",
    "load_binary_catalog",
    "pixel_integrated_psf_1d",
    "pixel_integrated_psf_2d",
    "pixels_to_unit_rays",
    "project_unit_rays",
    "rotation_axis_angle",
    "skew",
]
