"""Qt 应用程序启动入口。"""

from __future__ import annotations

import sys


def launch_gui() -> int:
    """启动 StarSim PySide6 + pyqtgraph 可视化界面。"""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    import pyqtgraph as pg

    from .main_window import StarSimMainWindow

    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setOrganizationName("StarSim")
    app.setApplicationName("StarSim")
    settings = QSettings("StarSim", "StarSim")
    window = StarSimMainWindow(settings=settings)
    window.show()
    window.apply_startup_parameters()
    return app.exec()
