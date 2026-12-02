"""物理星图仿真引擎（仅生成内存对象 SimulatedScene，不写磁盘）。"""

from .motion import attitude_from_radec, attitude_to_radec, integrate_attitude, integrate_gyro, random_angular_rate, random_attitude
from .renderer import simulate_starfield

__all__ = [
    "attitude_from_radec",
    "attitude_to_radec",
    "integrate_attitude",
    "integrate_gyro",
    "random_angular_rate",
    "random_attitude",
    "simulate_starfield",
]
