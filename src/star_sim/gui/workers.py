"""后台仿真工作线程（避免多帧渲染阻塞 Qt 主事件循环）。"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
import numpy as np

from star_sim.core.types import AnomalySpec, CameraModel, SimConfig, SimulatedScene, StarCatalog
from star_sim.sim.renderer import simulate_starfield


class SimulationWorker(QObject):
    """在 QThread 中执行星图序列仿真。"""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        catalog: StarCatalog,
        camera: CameraModel,
        cfg: SimConfig,
        seed: int,
        anomalies: list[AnomalySpec],
        R0: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self._catalog = catalog
        self._camera = camera
        self._cfg = cfg
        self._seed = seed
        self._anomalies = anomalies
        self._R0 = R0

    def run(self) -> None:
        try:
            scene: SimulatedScene = simulate_starfield(
                catalog=self._catalog,
                camera=self._camera,
                cfg=self._cfg,
                seed=self._seed,
                R0=self._R0,
                anomalies=self._anomalies,
            )
            self.finished.emit(scene)
        except Exception as exc:  # pragma: no cover - GUI error path
            self.failed.emit(str(exc))
