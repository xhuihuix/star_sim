"""启动 StarSim PySide6 + pyqtgraph 交互式仿真预览界面。

用法：
    PYTHONPATH=src python3 scripts/launch_gui.py
"""

from __future__ import annotations

import sys

from star_sim.gui import launch_gui


if __name__ == "__main__":
    raise SystemExit(launch_gui())
