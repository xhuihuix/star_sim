"""StarSim 主窗口：参数调节 + pyqtgraph 实时预览 + 星点明细 + TIFF/JSON 导出。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from star_sim.core.catalog import generate_synthetic_catalog, load_mat_catalog
from star_sim.core.types import AnomalySpec, CameraModel, SimConfig, SimulatedScene, StarCatalog
from star_sim.io.exporter import load_scene, replace_scene_directory
from star_sim.core.psf import centered_psf_norm
from star_sim.sim.motion import attitude_to_radec
from .save_dialog import SaveSceneDialog
from .workers import SimulationWorker


class StarSimMainWindow(QMainWindow):
    """星图序列仿真与交互式检查主窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("StarSim · 多帧星图仿真与预览")
        self.resize(1440, 880)

        self._catalog: StarCatalog = generate_synthetic_catalog(num_stars=4000, seed=0)
        self._catalog_source: str = "内置合成星表 (4000 颗)"
        self._scene: SimulatedScene | None = None
        self._current_frame: int = 0
        self._anomalies: list[AnomalySpec] = []
        self._thread: QThread | None = None
        self._worker: SimulationWorker | None = None
        self._text_items: list[pg.TextItem] = []

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(300)
        self._play_timer.timeout.connect(self._advance_frame)

        self._build_ui()
        self._refresh_catalog_label()

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.setCentralWidget(splitter)

        # --- 左侧：参数控制面板 ---
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(340)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_scroll.setWidget(left_panel)
        splitter.addWidget(left_scroll)

        # 1. 星表组
        cat_group = QGroupBox("星表数据源")
        cat_layout = QVBoxLayout(cat_group)
        self.lbl_catalog = QLabel()
        self.lbl_catalog.setWordWrap(True)
        btn_row_cat = QHBoxLayout()
        btn_load_mat = QPushButton("加载 .mat 星表")
        btn_load_mat.clicked.connect(self._on_load_mat_catalog)
        btn_synth = QPushButton("重置合成星表")
        btn_synth.clicked.connect(self._on_reset_synthetic_catalog)
        btn_row_cat.addWidget(btn_load_mat)
        btn_row_cat.addWidget(btn_synth)
        cat_layout.addWidget(self.lbl_catalog)
        cat_layout.addLayout(btn_row_cat)
        left_layout.addWidget(cat_group)

        # 2. 相机与序列运动参数
        cam_group = QGroupBox("相机与序列运动")
        cam_form = QFormLayout(cam_group)
        self.spin_width = self._make_int_spin(64, 4096, 512)
        self.spin_height = self._make_int_spin(64, 4096, 384)
        self.spin_focal = self._make_double_spin(100.0, 10000.0, 1400.0, 1)
        self.spin_psf = self._make_double_spin(0.2, 5.0, 0.70, 2, step=0.05)
        self.spin_frames = self._make_int_spin(1, 200, 10)
        self.spin_dt = self._make_double_spin(0.01, 10.0, 0.40, 2, step=0.05)
        self.spin_wx = self._make_double_spin(-30.0, 30.0, 0.10, 4, step=0.02)
        self.spin_wy = self._make_double_spin(-30.0, 30.0, -0.05, 4, step=0.02)
        self.spin_wz = self._make_double_spin(-30.0, 30.0, 0.01, 4, step=0.01)
        self.chk_zero_motion = QCheckBox("静止视场 (三轴角速度置 0)")
        self.chk_zero_motion.toggled.connect(self._on_zero_motion_toggled)
        self.spin_seed = self._make_int_spin(0, 9999999, 2026)

        cam_form.addRow("图像宽 W [px]:", self.spin_width)
        cam_form.addRow("图像高 H [px]:", self.spin_height)
        cam_form.addRow("焦距 [px]:", self.spin_focal)
        cam_form.addRow("PSF σ [px]:", self.spin_psf)
        cam_form.addRow("序列帧数 K:", self.spin_frames)
        cam_form.addRow("帧间隔 Δt [s]:", self.spin_dt)
        cam_form.addRow("ωx (绕X) [deg/s]:", self.spin_wx)
        cam_form.addRow("ωy (绕Y) [deg/s]:", self.spin_wy)
        cam_form.addRow("ωz (绕Z滚转) [deg/s]:", self.spin_wz)
        cam_form.addRow(self.chk_zero_motion)
        cam_form.addRow("随机种子 Seed:", self.spin_seed)
        left_layout.addWidget(cam_group)

        # Initial attitude: independent of the subsequent angular velocity.
        attitude_group = QGroupBox("初始姿态 / 光轴指向 (ICRF)")
        attitude_form = QFormLayout(attitude_group)
        self.cmb_attitude = QComboBox()
        self.cmb_attitude.addItem("随机姿态（由 Seed 决定）", "random")
        self.cmb_attitude.addItem("手动指定 RA / Dec / Roll", "manual")
        self.spin_ra = self._make_double_spin(0.0, 360.0, 0.0, 6, step=1.0)
        self.spin_dec = self._make_double_spin(-90.0, 90.0, 0.0, 6, step=1.0)
        self.spin_roll = self._make_double_spin(-180.0, 180.0, 0.0, 6, step=1.0)
        self.spin_ra.setWrapping(True)
        self.spin_roll.setWrapping(True)
        attitude_form.addRow("姿态模式:", self.cmb_attitude)
        attitude_form.addRow("光轴赤经 RA [°]:", self.spin_ra)
        attitude_form.addRow("光轴赤纬 Dec [°]:", self.spin_dec)
        attitude_form.addRow("初始滚转 Roll [°]:", self.spin_roll)
        hint_attitude = QLabel("Roll=0：天北朝上、赤经增大方向朝左；正角使星图顺时针旋转。")
        hint_attitude.setWordWrap(True)
        attitude_form.addRow(hint_attitude)
        self.btn_reuse_attitude = QPushButton("采用预览首帧姿态")
        self.btn_reuse_attitude.setEnabled(False)
        self.btn_reuse_attitude.clicked.connect(self._reuse_initial_attitude)
        attitude_form.addRow(self.btn_reuse_attitude)
        self.cmb_attitude.currentIndexChanged.connect(self._on_attitude_changed)
        self._on_attitude_changed()
        left_layout.addWidget(attitude_group)

        # 3. 光度与噪声参数
        photo_group = QGroupBox("光度、背景与噪声")
        photo_form = QFormLayout(photo_group)
        self.spin_mag_limit = self._make_double_spin(1.0, 12.0, 6.5, 2, step=0.25)
        self.spin_flux0 = self._make_double_spin(1.0, 1e7, SimConfig().flux_mag0_dn, 2, step=100.0)
        self.spin_bg = self._make_double_spin(0.0, 30000.0, 1200.0, 1, step=100.0)
        self.spin_grad_x = self._make_double_spin(-5.0, 5.0, 0.05, 3, step=0.01)
        self.spin_grad_y = self._make_double_spin(-5.0, 5.0, 0.08, 3, step=0.01)
        self.spin_sigma0 = self._make_double_spin(0.5, 500.0, 20.0, 2, step=1.0)
        self.spin_jitter = self._make_double_spin(0.0, 5.0, 0.0, 2, step=0.05)

        photo_form.addRow("极限星等上限:", self.spin_mag_limit)
        photo_form.addRow("0 等星通量 [DN]:", self.spin_flux0)
        photo_form.addRow("背景直流 [DN]:", self.spin_bg)
        photo_form.addRow("背景梯度 X [DN/px]:", self.spin_grad_x)
        photo_form.addRow("背景梯度 Y [DN/px]:", self.spin_grad_y)
        photo_form.addRow("噪声标准差 σ0 [DN]:", self.spin_sigma0)
        photo_form.addRow("帧间抖动 σ [px]:", self.spin_jitter)
        self.lbl_mag0_snr = QLabel()
        self.lbl_mag0_snr.setWordWrap(True)
        photo_form.addRow("0 等星匹配 SNR:", self.lbl_mag0_snr)
        self.btn_flux75 = QPushButton("按当前 PSF / 噪声设为 SNR 75")
        self.btn_flux75.clicked.connect(self._set_flux_for_snr75)
        photo_form.addRow(self.btn_flux75)
        for spin in (self.spin_flux0, self.spin_psf, self.spin_sigma0):
            spin.valueChanged.connect(self._update_mag0_snr)
        self._update_mag0_snr()
        left_layout.addWidget(photo_group)

        snr_group = QGroupBox("光度模式 / 少星受控实验")
        snr_form = QFormLayout(snr_group)
        self.cmb_photometry = QComboBox()
        self.cmb_photometry.addItem("星表物理相对光度", "catalog")
        self.cmb_photometry.addItem("受控峰值 SNR（非物理光度）", "controlled")
        self.spin_bright_count = self._make_int_spin(1, 30, 2)
        self.spin_bright_snr = self._make_double_spin(0.1, 500, 12, 2, step=0.5)
        self.spin_weak_min = self._make_double_spin(0, 100, 0.5, 2, step=0.1)
        self.spin_weak_max = self._make_double_spin(0, 100, 1.5, 2, step=0.1)
        snr_form.addRow("模式:", self.cmb_photometry)
        snr_form.addRow("持续亮星数:", self.spin_bright_count)
        snr_form.addRow("亮星居中峰值 SNR:", self.spin_bright_snr)
        snr_form.addRow("弱星居中峰值 SNR 下限:", self.spin_weak_min)
        snr_form.addRow("弱星居中峰值 SNR 上限:", self.spin_weak_max)
        hint = QLabel("保持星号、星等与运动几何；仅调整渲染通量。实际检测 SNR 不等于目标值。")
        hint.setWordWrap(True)
        snr_form.addRow(hint)
        self.cmb_photometry.currentIndexChanged.connect(self._on_photometry_changed)
        self._on_photometry_changed()
        left_layout.addWidget(snr_group)

        # 4. 异常注入组
        anom_group = QGroupBox("异常注入 (可选)")
        anom_layout = QVBoxLayout(anom_group)
        anom_form = QFormLayout()
        self.cmb_anom_kind = QComboBox()
        self.cmb_anom_kind.addItems(["transient", "streak", "star"])
        self.spin_anom_x = self._make_double_spin(0.0, 4096.0, 120.0, 1)
        self.spin_anom_y = self._make_double_spin(0.0, 4096.0, 100.0, 1)
        self.spin_anom_snr = self._make_double_spin(1.0, 500.0, 20.0, 1)
        self.spin_anom_frame = self._make_int_spin(0, 199, 0)
        self.chk_anom_persist = QCheckBox("随天空持续运动 (persistent)")
        anom_form.addRow("类型:", self.cmb_anom_kind)
        anom_form.addRow("参考帧 X / Y:", self._pair_widget(self.spin_anom_x, self.spin_anom_y))
        anom_form.addRow("信噪比 z_snr:", self.spin_anom_snr)
        anom_form.addRow("出现帧号 (0-based):", self.spin_anom_frame)
        anom_form.addRow(self.chk_anom_persist)
        anom_layout.addLayout(anom_form)

        anom_btns = QHBoxLayout()
        btn_add_anom = QPushButton("添加异常")
        btn_add_anom.clicked.connect(self._on_add_anomaly)
        btn_clear_anom = QPushButton("清空异常")
        btn_clear_anom.clicked.connect(self._on_clear_anomalies)
        anom_btns.addWidget(btn_add_anom)
        anom_btns.addWidget(btn_clear_anom)
        anom_layout.addLayout(anom_btns)
        self.lbl_anom_count = QLabel("当前异常数: 0")
        anom_layout.addWidget(self.lbl_anom_count)
        left_layout.addWidget(anom_group)

        # 5. 操作按钮
        self.btn_generate = QPushButton("生成预览 (内存)")
        self.btn_generate.setMinimumHeight(36)
        self.btn_generate.clicked.connect(self._on_generate_preview)

        self.btn_save = QPushButton("保存场景... (uint16 TIFF + JSON)")
        self.btn_save.setMinimumHeight(36)
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._on_save_scene)

        self.btn_load_scene = QPushButton("打开已保存场景...")
        self.btn_load_scene.clicked.connect(self._on_open_saved_scene)

        left_layout.addWidget(self.btn_generate)
        left_layout.addWidget(self.btn_save)
        left_layout.addWidget(self.btn_load_scene)
        left_layout.addStretch(1)

        # --- 中央：pyqtgraph 图像 + 直方图 + 帧控制 ---
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        splitter.addWidget(center_widget)

        overlay_bar = QHBoxLayout()
        self.chk_show_stars = QCheckBox("显示真值星点")
        self.chk_show_stars.setChecked(True)
        self.chk_show_labels = QCheckBox("显示星号/星等")
        self.chk_show_tracks = QCheckBox("显示帧间轨迹")
        self.chk_show_anomalies = QCheckBox("显示异常标记")
        self.chk_show_anomalies.setChecked(True)
        btn_auto_contrast = QPushButton("自动对比度 (2%~99.8%)")
        btn_auto_contrast.clicked.connect(self._auto_contrast)
        for w in (
            self.chk_show_stars,
            self.chk_show_labels,
            self.chk_show_tracks,
            self.chk_show_anomalies,
        ):
            w.toggled.connect(self._render_current_frame)
            overlay_bar.addWidget(w)
        overlay_bar.addStretch(1)
        overlay_bar.addWidget(btn_auto_contrast)
        center_layout.addLayout(overlay_bar)

        self.glw = pg.GraphicsLayoutWidget()
        self.plot_item = self.glw.addPlot(row=0, col=0)
        self.plot_item.setAspectLocked(True)
        self.plot_item.invertY(True)
        self.plot_item.setLabel("bottom", "x [px]")
        self.plot_item.setLabel("left", "y [px]")

        self.image_item = pg.ImageItem()
        self.plot_item.addItem(self.image_item)

        self.hist_item = pg.HistogramLUTItem()
        self.hist_item.setImageItem(self.image_item)
        self.glw.addItem(self.hist_item, row=0, col=1)

        self.star_scatter = pg.ScatterPlotItem(size=12, brush=None)
        self.anom_scatter = pg.ScatterPlotItem(size=14, symbol="x", brush=None)
        self.track_curves = pg.PlotDataItem(pen=pg.mkPen("#40c4ff", width=1.2))
        self.highlight_scatter = pg.ScatterPlotItem(
            size=20, brush=None, pen=pg.mkPen("#ffeb3b", width=2.2)
        )
        self.plot_item.addItem(self.track_curves)
        self.plot_item.addItem(self.star_scatter)
        self.plot_item.addItem(self.anom_scatter)
        self.plot_item.addItem(self.highlight_scatter)

        self.plot_item.scene().sigMouseMoved.connect(self._on_mouse_moved)
        center_layout.addWidget(self.glw, stretch=1)

        frame_bar = QHBoxLayout()
        self.btn_play = QPushButton("播放")
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._on_toggle_play)
        self.slider_frame = QSlider(Qt.Orientation.Horizontal)
        self.slider_frame.setMinimum(0)
        self.slider_frame.setMaximum(0)
        self.slider_frame.valueChanged.connect(self._on_frame_changed)
        self.lbl_frame_info = QLabel("帧: - / -")
        frame_bar.addWidget(self.btn_play)
        frame_bar.addWidget(self.slider_frame, stretch=1)
        frame_bar.addWidget(self.lbl_frame_info)
        center_layout.addLayout(frame_bar)

        # --- 右侧：当前帧星点明细表 ---
        right_widget = QWidget()
        right_widget.setMinimumWidth(300)
        right_layout = QVBoxLayout(right_widget)
        splitter.addWidget(right_widget)

        self.lbl_scene_summary = QLabel("尚未生成星图")
        self.lbl_scene_summary.setWordWrap(True)
        right_layout.addWidget(self.lbl_scene_summary)

        self.star_table = QTableWidget(0, 6)
        self.star_table.setHorizontalHeaderLabels(["星号", "星等", "X", "Y", "峰值 SNR*", "匹配 SNR"])
        self.star_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.star_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.star_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.star_table.cellClicked.connect(self._on_star_row_clicked)
        right_layout.addWidget(self.star_table)

        splitter.setSizes([350, 770, 320])
        self.statusBar().showMessage("就绪：点击“生成预览”在内存中渲染星图序列")

    @staticmethod
    def _make_int_spin(lo: int, hi: int, val: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setKeyboardTracking(True)
        s.setValue(val)
        return s

    @staticmethod
    def _make_double_spin(lo: float, hi: float, val: float, decimals: int, step: float = 1.0) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setKeyboardTracking(True)
        s.setValue(val)
        return s

    @staticmethod
    def _pair_widget(w1: QWidget, w2: QWidget) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(w1)
        lay.addWidget(w2)
        return box

    def _on_zero_motion_toggled(self, checked: bool) -> None:
        for w in (self.spin_wx, self.spin_wy, self.spin_wz):
            w.setEnabled(not checked)

    def _refresh_catalog_label(self) -> None:
        n = int(self._catalog.ids.shape[0])
        m_lo = float(self._catalog.mags.min()) if n else 0.0
        m_hi = float(self._catalog.mags.max()) if n else 0.0
        self.lbl_catalog.setText(f"{self._catalog_source}\n共 {n} 颗星，星等 [{m_lo:.2f}, {m_hi:.2f}]")

    def _on_load_mat_catalog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 HIP .mat 星表", "", "MAT Files (*.mat)")
        if not path:
            return
        try:
            self._catalog = load_mat_catalog(path)
            self._catalog_source = f"MAT 星表: {Path(path).name}"
            self._refresh_catalog_label()
        except Exception as exc:
            QMessageBox.critical(self, "加载星表失败", str(exc))

    def _on_reset_synthetic_catalog(self) -> None:
        self._catalog = generate_synthetic_catalog(num_stars=4000, seed=0)
        self._catalog_source = "内置合成星表 (4000 颗)"
        self._refresh_catalog_label()

    def _on_add_anomaly(self) -> None:
        spec = AnomalySpec(
            kind=self.cmb_anom_kind.currentText(),
            xy_ref=(float(self.spin_anom_x.value()), float(self.spin_anom_y.value())),
            z_snr=float(self.spin_anom_snr.value()),
            frame=int(self.spin_anom_frame.value()),
            persistent=bool(self.chk_anom_persist.isChecked()),
        )
        self._anomalies.append(spec)
        self.lbl_anom_count.setText(f"当前异常数: {len(self._anomalies)}")

    def _on_clear_anomalies(self) -> None:
        self._anomalies.clear()
        self.lbl_anom_count.setText("当前异常数: 0")

    def _on_attitude_changed(self, *_args) -> None:
        manual = self.cmb_attitude.currentData() == "manual"
        for spin in (self.spin_ra, self.spin_dec, self.spin_roll):
            spin.setEnabled(manual)

    def _reuse_initial_attitude(self) -> None:
        if self._scene is None:
            return
        ra, dec, roll = attitude_to_radec(self._scene.R_true[0])
        self.cmb_attitude.setCurrentIndex(self.cmb_attitude.findData("manual"))
        self.spin_ra.setValue(ra)
        self.spin_dec.setValue(dec)
        self.spin_roll.setValue(roll)

    def _update_mag0_snr(self, *_args) -> None:
        if hasattr(self, "cmb_photometry") and self.cmb_photometry.currentData() == "controlled":
            self.lbl_mag0_snr.setText("受控模式不使用此通量")
            return
        norm = centered_psf_norm(self.spin_psf.value())
        value = self.spin_flux0.value() * norm / self.spin_sigma0.value()
        self.lbl_mag0_snr.setText(f"{value:.2f}（理想居中）")

    def _set_flux_for_snr75(self) -> None:
        norm = centered_psf_norm(self.spin_psf.value())
        self.spin_flux0.setValue(75.0 * self.spin_sigma0.value() / norm)

    def _on_photometry_changed(self, *_args) -> None:
        controlled = self.cmb_photometry.currentData() == "controlled"
        self.spin_flux0.setEnabled(not controlled)
        self.btn_flux75.setEnabled(not controlled)
        self._update_mag0_snr()
        for spin in (self.spin_bright_count, self.spin_bright_snr, self.spin_weak_min, self.spin_weak_max):
            spin.setEnabled(controlled)

    def _collect_params(self) -> tuple[CameraModel, SimConfig, int]:
        for spin in self.findChildren(QAbstractSpinBox):
            spin.interpretText()
        cam = CameraModel.pinhole(
            width=int(self.spin_width.value()),
            height=int(self.spin_height.value()),
            focal_length_px=float(self.spin_focal.value()),
            psf_sigma_px=float(self.spin_psf.value()),
        )
        cfg = SimConfig(
            attitude_mode=self.cmb_attitude.currentData(),
            ra_deg=self.spin_ra.value(), dec_deg=self.spin_dec.value(), roll_deg=self.spin_roll.value(),
            frames=int(self.spin_frames.value()),
            frame_interval_s=float(self.spin_dt.value()),
            omega_cam_deg_s=(
                float(self.spin_wx.value()),
                float(self.spin_wy.value()),
                float(self.spin_wz.value()),
            ),
            zero_motion=bool(self.chk_zero_motion.isChecked()),
            mag_limit=float(self.spin_mag_limit.value()),
            flux_mag0_dn=float(self.spin_flux0.value()),
            background_dn=float(self.spin_bg.value()),
            gradient_dn_per_px=(float(self.spin_grad_x.value()), float(self.spin_grad_y.value())),
            sigma0_dn=float(self.spin_sigma0.value()),
            jitter_sigma_px=float(self.spin_jitter.value()),
            quantize_uint16=True,
            photometry_mode=self.cmb_photometry.currentData(),
            bright_count=self.spin_bright_count.value(),
            bright_peak_snr=self.spin_bright_snr.value(),
            weak_peak_snr_min=self.spin_weak_min.value(),
            weak_peak_snr_max=self.spin_weak_max.value(),
        )
        return cam, cfg, int(self.spin_seed.value())

    def _on_generate_preview(self) -> None:
        if self._thread is not None:
            return
        try:
            cam, cfg, seed = self._collect_params()
        except ValueError as exc:
            QMessageBox.warning(self, "参数错误", str(exc))
            return
        self.btn_load_scene.setEnabled(False)
        self.btn_generate.setEnabled(False)
        self.statusBar().showMessage("正在后台渲染星图序列...")

        self._thread = QThread(self)
        self._worker = SimulationWorker(self._catalog, cam, cfg, seed, list(self._anomalies))
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_sim_finished)
        self._worker.failed.connect(self._on_sim_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def closeEvent(self, event) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
        super().closeEvent(event)

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self.btn_generate.setEnabled(True)
        self.btn_load_scene.setEnabled(True)

    def _on_sim_finished(self, scene: SimulatedScene) -> None:
        self._set_scene(scene)
        self.statusBar().showMessage("预览生成完成（尚未写入磁盘）")

    def _on_sim_failed(self, err: str) -> None:
        QMessageBox.critical(self, "仿真失败", err)
        self.statusBar().showMessage("仿真失败")

    def _set_scene(self, scene: SimulatedScene) -> None:
        self._play_timer.stop()
        self.btn_play.setChecked(False)
        self._scene = scene
        self._current_frame = 0
        self.btn_save.setEnabled(True)
        self.btn_reuse_attitude.setEnabled(True)
        self.slider_frame.blockSignals(True)
        self.slider_frame.setRange(0, max(scene.num_frames - 1, 0))
        self.slider_frame.setValue(0)
        self.slider_frame.blockSignals(False)

        self.highlight_scatter.clear()
        self._render_current_frame()
        self._auto_contrast()

    def _auto_contrast(self) -> None:
        if self._scene is None:
            return
        img = self._scene.images[self._current_frame]
        lo, hi = np.percentile(img, [2.0, 99.8])
        if hi <= lo:
            hi = lo + 1.0
        self.hist_item.setLevels(float(lo), float(hi))

    def _on_frame_changed(self, idx: int) -> None:
        self._current_frame = int(idx)
        self._render_current_frame()

    def _on_toggle_play(self, playing: bool) -> None:
        if playing and self._scene is not None and self._scene.num_frames > 1:
            self.btn_play.setText("暂停")
            self._play_timer.start()
        else:
            self.btn_play.setText("播放")
            self._play_timer.stop()

    def _advance_frame(self) -> None:
        if self._scene is None:
            return
        nxt = (self._current_frame + 1) % self._scene.num_frames
        self.slider_frame.setValue(nxt)

    def _clear_text_items(self) -> None:
        for item in self._text_items:
            self.plot_item.removeItem(item)
        self._text_items.clear()

    def _render_current_frame(self) -> None:
        if self._scene is None:
            return
        k = self._current_frame
        img = self._scene.images[k]
        self.image_item.setImage(img, autoLevels=False)
        self.lbl_frame_info.setText(
            f"帧: {k + 1}/{self._scene.num_frames} (t={self._scene.times_s[k]:.2f}s)"
        )

        truth_k = self._scene.stars_per_frame[k]
        w_deg = np.rad2deg(self._scene.omega_cam_rad_s)
        snr_name = "旧 L2 SNR" if truth_k.snr_matched_approx is None else "峰值 SNR"
        ra, dec, roll = attitude_to_radec(self._scene.R_true[k])
        self.lbl_scene_summary.setText(
            f"当前姿态: RA={ra:.4f}°, Dec={dec:.4f}°, Roll={roll:.4f}°\n"
            f"分辨率: {self._scene.camera.width}×{self._scene.camera.height} | "
            f"数据类型: {img.dtype} | 当前帧星数: {truth_k.star_ids.shape[0]}\n"
            f"模式: {self._scene.config.photometry_mode} | {snr_name}≥6: {np.sum(truth_k.snr_peak_approx >= 6)} | {snr_name}≤2: {np.sum(truth_k.snr_peak_approx <= 2)}\n"
            f"三轴角速度: ({w_deg[0]:.3f}, {w_deg[1]:.3f}, {w_deg[2]:.3f}) deg/s"
        )

        self._clear_text_items()
        if self.chk_show_stars.isChecked() and truth_k.star_ids.shape[0] > 0:
            spots = []
            for i in range(truth_k.star_ids.shape[0]):
                mag = float(truth_k.mags[i])
                color = "#00e5ff" if truth_k.snr_peak_approx[i] >= 6 else "#76ff03"
                spots.append(
                    {
                        "pos": (float(truth_k.xy_true_px[i, 0]), float(truth_k.xy_true_px[i, 1])),
                        "pen": pg.mkPen(color, width=1.4),
                    }
                )
                if self.chk_show_labels.isChecked():
                    txt = pg.TextItem(f"#{int(truth_k.star_ids[i])} ({mag:.1f}m / {truth_k.snr_peak_approx[i]:.1f})", color=color, anchor=(0.0, 1.0))
                    txt.setPos(float(truth_k.xy_true_px[i, 0]) + 4.0, float(truth_k.xy_true_px[i, 1]) - 4.0)
                    self.plot_item.addItem(txt)
                    self._text_items.append(txt)
            self.star_scatter.setData(spots)
        else:
            self.star_scatter.clear()

        if self.chk_show_tracks.isChecked() and k > 0:
            xs: list[float] = []
            ys: list[float] = []
            t0 = self._scene.stars_per_frame[0]
            id_to_xy0 = {int(sid): t0.xy_true_px[i] for i, sid in enumerate(t0.star_ids)}
            for i, sid in enumerate(truth_k.star_ids):
                xy0 = id_to_xy0.get(int(sid))
                if xy0 is not None:
                    xs.extend([float(xy0[0]), float(truth_k.xy_true_px[i, 0]), np.nan])
                    ys.extend([float(xy0[1]), float(truth_k.xy_true_px[i, 1]), np.nan])
            self.track_curves.setData(xs, ys)
        else:
            self.track_curves.clear()

        if self.chk_show_anomalies.isChecked() and self._scene.anomalies:
            aspots = []
            for a in self._scene.anomalies:
                if a.frame == k or a.persistent or a.kind == "star":
                    aspots.append({"pos": (a.xy_ref[0], a.xy_ref[1]), "pen": pg.mkPen("#ff1744", width=1.8)})
            self.anom_scatter.setData(aspots)
        else:
            self.anom_scatter.clear()

        self._populate_star_table(truth_k)

    def _populate_star_table(self, truth_k) -> None:
        self.star_table.setHorizontalHeaderItem(4, QTableWidgetItem("旧 L2 SNR" if truth_k.snr_matched_approx is None else "峰值 SNR"))
        n = int(truth_k.star_ids.shape[0])
        self.star_table.setRowCount(n)
        for i in range(n):
            vals = (
                str(int(truth_k.star_ids[i])),
                f"{truth_k.mags[i]:.2f}",
                f"{truth_k.xy_true_px[i, 0]:.2f}",
                f"{truth_k.xy_true_px[i, 1]:.2f}",
                f"{truth_k.snr_peak_approx[i]:.2f}",
                "—" if truth_k.snr_matched_approx is None else f"{truth_k.snr_matched_approx[i]:.2f}",
            )
            for col, val in enumerate(vals):
                self.star_table.setItem(i, col, QTableWidgetItem(val))

    def _on_star_row_clicked(self, row: int, _col: int) -> None:
        if self._scene is None:
            return
        truth_k = self._scene.stars_per_frame[self._current_frame]
        if 0 <= row < truth_k.xy_true_px.shape[0]:
            x, y = float(truth_k.xy_true_px[row, 0]), float(truth_k.xy_true_px[row, 1])
            self.highlight_scatter.setData([{"pos": (x, y)}])

    def _on_mouse_moved(self, pos) -> None:
        if self._scene is None or not self.plot_item.sceneBoundingRect().contains(pos):
            return
        pt = self.plot_item.vb.mapSceneToView(pos)
        ix, iy = int(np.rint(pt.x())), int(np.rint(pt.y()))
        img = self._scene.images[self._current_frame]
        H, W = img.shape
        if 0 <= ix < W and 0 <= iy < H:
            self.statusBar().showMessage(f"x={pt.x():.2f}, y={pt.y():.2f} | 像素[{iy}, {ix}] DN={int(img[iy, ix])}")

    def _on_save_scene(self) -> None:
        scene = self._scene
        if scene is None:
            return
        dialog = SaveSceneDialog(self, scene=scene)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            saved = replace_scene_directory(
                scene,
                dialog.target_dir,
                overwrite=dialog.overwrite_existing,
            )
            self.statusBar().showMessage(f"已保存场景至: {saved}")
            box = QMessageBox(self)
            box.setWindowTitle("保存成功")
            box.setIcon(QMessageBox.Icon.Information)
            box.setText("场景已导出到：")
            box.setInformativeText(str(saved))
            btn_open = box.addButton("打开文件夹", QMessageBox.ButtonRole.ActionRole)
            box.addButton("确定", QMessageBox.ButtonRole.AcceptRole)
            box.exec()
            if box.clickedButton() is btn_open:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(saved)))
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    def _on_open_saved_scene(self) -> None:
        scene_dir = QFileDialog.getExistingDirectory(self, "选择已保存的场景目录（含 metadata.json）")
        if not scene_dir:
            return
        try:
            scene = load_scene(scene_dir)
            self._set_scene(scene)
            self.statusBar().showMessage(f"已加载场景: {scene_dir}")
        except Exception as exc:
            QMessageBox.critical(self, "读取场景失败", str(exc))
