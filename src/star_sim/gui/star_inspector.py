"""星点局部归一化窗口检查器。"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from star_sim.core.types import SimulatedScene
from .star_table import snr_label


class StarInspectorWindow(QDialog):
    """显示目标星附近局部归一化窗口，并叠加窗口内真值星点。"""

    def __init__(self, parent: QWidget | None = None, *, half_width: int = 10) -> None:
        super().__init__(parent)
        self._target_xy: tuple[float, float] | None = None
        self._scene: SimulatedScene | None = None
        self._frame_index = 0
        self._row = -1

        self.setWindowTitle("星点局部检查")
        self.setModal(False)
        self.resize(760, 600)
        self.finished.connect(self.clear_scene)

        layout = QVBoxLayout(self)
        self.lbl_info = QLabel("尚未选择星点")
        self.lbl_info.setWordWrap(True)
        layout.addWidget(self.lbl_info)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("局部窗口半宽 [px]:"))
        self.spin_half_width = QSpinBox()
        self.spin_half_width.setRange(8, 256)
        self.spin_half_width.setSingleStep(2)
        self.spin_half_width.setValue(half_width)
        self.spin_half_width.setToolTip(
            "目标星到窗口边缘的单边像素数；实际窗口大小为 2×半宽+1。"
            "靠近图像边缘时窗口会被裁剪。"
        )
        self.spin_half_width.valueChanged.connect(self._on_half_width_changed)
        controls.addWidget(self.spin_half_width)
        self.lbl_window_size = QLabel()
        self._update_window_size()
        self.lbl_window_size.setStyleSheet("color: #666;")
        controls.addWidget(self.lbl_window_size)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.glw = pg.GraphicsLayoutWidget()
        self.plot_item = self.glw.addPlot(row=0, col=0)
        self.plot_item.setAspectLocked(True)
        self.plot_item.invertY(True)
        self.plot_item.setLabel("bottom", "x [px]")
        self.plot_item.setLabel("left", "y [px]")

        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.plot_item.addItem(self.image_item)
        self.hist_item = pg.HistogramLUTItem()
        self.hist_item.setImageItem(self.image_item)
        self.glw.addItem(self.hist_item, row=0, col=1)

        self.cross_x = pg.InfiniteLine(
            angle=90, pen=pg.mkPen("#ffeb3b", width=1.2, style=Qt.PenStyle.DashLine)
        )
        self.cross_y = pg.InfiniteLine(
            angle=0, pen=pg.mkPen("#ffeb3b", width=1.2, style=Qt.PenStyle.DashLine)
        )
        self.local_scatter = pg.ScatterPlotItem(
            size=11, brush=None, pen=pg.mkPen("#00e5ff", width=1.3)
        )
        self.target_scatter = pg.ScatterPlotItem(
            size=20, symbol="o", brush=None, pen=pg.mkPen("#ffeb3b", width=2.2)
        )
        for item in (self.cross_x, self.cross_y, self.local_scatter, self.target_scatter):
            self.plot_item.addItem(item)

        layout.addWidget(self.glw, stretch=1)

        self.lbl_hint = QLabel(
            "显示为局部归一化：(DN - 窗口中位数) / 稳健σ；虚线交叉为目标星坐标，"
            "青色圆圈为窗口内其他真值星。"
        )
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setStyleSheet("color: #666;")
        layout.addWidget(self.lbl_hint)

    @property
    def target_xy(self) -> tuple[float, float] | None:
        return self._target_xy

    def _update_window_size(self) -> None:
        size = 2 * self.spin_half_width.value() + 1
        self.lbl_window_size.setText(f"{size}×{size} px")

    def _on_half_width_changed(self) -> None:
        if self._scene is None:
            self._update_window_size()
        else:
            self.show_star(self._scene, self._frame_index, self._row)

    def clear_scene(self) -> None:
        self.hide()
        self._scene = None
        self._target_xy = None
        self.image_item.clear()

    def show_star(self, scene: SimulatedScene, frame_index: int, row: int) -> None:
        """把窗口切换到指定帧、指定星点。"""
        truth = scene.stars_per_frame[frame_index]
        if not 0 <= row < truth.star_ids.shape[0]:
            return
        self._scene = scene
        self._frame_index = int(frame_index)
        self._row = int(row)
        x = float(truth.xy_true_px[row, 0])
        y = float(truth.xy_true_px[row, 1])
        self._target_xy = (x, y)

        image = scene.images[frame_index]
        height, width = image.shape
        half = self.spin_half_width.value()
        cx, cy = int(np.floor(x)), int(np.floor(y))
        x0, x1 = max(0, cx - half), min(width, cx + half + 1)
        y0, y1 = max(0, cy - half), min(height, cy + half + 1)
        if x0 >= x1 or y0 >= y1:
            self.lbl_info.setText("目标坐标超出当前帧图像范围。")
            return

        self.lbl_window_size.setText(f"{x1 - x0}×{y1 - y0} px")
        patch = np.asarray(image[y0:y1, x0:x1], dtype=np.float64)
        background = float(np.median(patch))
        mad = float(np.median(np.abs(patch - background)))
        sigma = 1.4826 * mad
        if not np.isfinite(sigma) or sigma <= 1e-9:
            sigma = float(np.std(patch))
        if not np.isfinite(sigma) or sigma <= 1e-9:
            sigma = 1.0
        normalized = (patch - background) / sigma

        self.image_item.setImage(normalized, autoLevels=False)
        self.image_item.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        lo, hi = np.percentile(normalized, [1.0, 99.8])
        if not np.isfinite(lo):
            lo = float(normalized.min())
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.0
        self.hist_item.setLevels(float(lo), float(hi))

        local = (
            (truth.xy_true_px[:, 0] >= x0)
            & (truth.xy_true_px[:, 0] < x1)
            & (truth.xy_true_px[:, 1] >= y0)
            & (truth.xy_true_px[:, 1] < y1)
        )
        local[row] = False
        spots = truth.xy_true_px[local]
        self.local_scatter.setData(pos=spots)
        self.target_scatter.setData([{"pos": (x, y)}])
        self.cross_x.setValue(x)
        self.cross_y.setValue(y)
        self.plot_item.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)

        star_id = int(truth.star_ids[row])
        self.setWindowTitle(
            f"星点局部检查 - #{star_id} (帧 {frame_index + 1}/{scene.num_frames})"
        )
        matched_text = ""
        if truth.snr_matched_approx is not None:
            matched_text = (
                f" | 匹配 SNR={float(truth.snr_matched_approx[row]):.2f}"
            )
        self.lbl_info.setText(
            f"目标 #{star_id} | 星等 {float(truth.mags[row]):.2f} | "
            f"X={x:.2f}, Y={y:.2f} px | "
            f"{snr_label(truth)}={float(truth.snr_peak_approx[row]):.2f}{matched_text}\n"
            f"窗口 {x1 - x0}×{y1 - y0} px | 局部背景中位数 {background:.1f} DN | "
            f"稳健 σ {sigma:.2f} DN | 窗口内其他真值星 {len(spots)} 颗"
        )
