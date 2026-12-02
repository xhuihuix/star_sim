"""StarSim: 独立多帧星图仿真与可视化工程。"""

from .core import (
    AnomalySpec,
    CameraModel,
    FrameStarTruth,
    SimConfig,
    SimulatedScene,
    StarCatalog,
    generate_synthetic_catalog,
    load_mat_catalog,
)
from .io import export_scene, load_scene
from .sim import integrate_attitude, integrate_gyro, random_angular_rate, random_attitude, simulate_starfield

__all__ = [
    "AnomalySpec",
    "CameraModel",
    "FrameStarTruth",
    "SimConfig",
    "SimulatedScene",
    "StarCatalog",
    "export_scene",
    "generate_synthetic_catalog",
    "integrate_attitude",
    "integrate_gyro",
    "load_mat_catalog",
    "load_scene",
    "random_angular_rate",
    "random_attitude",
    "simulate_starfield",
]
