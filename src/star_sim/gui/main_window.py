"""StarSim 主窗口：参数调节 + pyqtgraph 实时预览 + 星点明细 + TIFF/JSON 导出。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QSettings, Qt, QThread, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices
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
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from star_sim.core.catalog import generate_synthetic_catalog, load_binary_catalog
from star_sim.core.types import AnomalySpec, CameraModel, SimConfig, SimulatedScene, StarCatalog
from star_sim.io import load_scene, replace_scene_directory
from star_sim.core.psf import centered_psf_norm
from star_sim.sim.motion import attitude_to_radec
from .param_store import (
    ParameterSnapshot,
    default_parameter_snapshot,
    load_preset,
    save_preset,
    snapshot_from_json,
    snapshot_to_json,
)
from .paths import default_presets_dir, project_root
from .resource_estimate import (
    MEMORY_WARNING_BYTES,
    ResourceEstimate,
    estimate_scene_resources,
    format_bytes,
)
from .save_dialog import SaveSceneDialog
from .star_inspector import StarInspectorWindow
from .star_table import StarTableWidget, snr_label
from .workers import SimulationWorker


_EMPTY_CURSOR_READOUT = "x=—, y=— | DN=—"
_STATUS_MESSAGE_MS = 5000


class StarSimMainWindow(QMainWindow):
    """星图序列仿真与交互式检查主窗口。"""

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self._settings = settings
        self.setWindowTitle("StarSim · 多帧星图仿真与预览")
        self.resize(1440, 880)

        self._catalog: StarCatalog = generate_synthetic_catalog(num_stars=4000, seed=0)
        self._catalog_source: str = "内置合成星表 (4000 颗)"
        self._catalog_path: str = ""
        self._scene: SimulatedScene | None = None
        self._scene_saved_path: Path | None = None
        self._current_frame: int = 0
        self._anomalies: list[AnomalySpec] = []
        self._selected_anom_row: int = -1
        self._loading_anom_form: bool = False
        self._updating_anom_table: bool = False
        self._thread: QThread | None = None
        self._worker: SimulationWorker | None = None
        self._text_items: list[pg.TextItem] = []
        self._preview_dirty: bool = False
        self._pending_splitter_sizes: list[int] | None = None
        self._star_inspector: StarInspectorWindow | None = None

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(300)
        self._play_timer.timeout.connect(self._advance_frame)

        self._build_ui()
        self._build_menus()
        self._restore_ui_state()
        self._refresh_catalog_label()
        self._update_preview_state_label()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self._splitter = splitter
        self.setCentralWidget(splitter)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([360, 760, 320])
        self._build_status_bar()
        self._show_status_message("就绪：点击“生成预览”在内存中渲染星图序列", timeout_ms=0)

    def _build_status_bar(self) -> None:
        """左侧显示场景保存状态，右侧固定显示鼠标坐标与 DN。"""
        bar = self.statusBar()
        self.lbl_scene_status = QLabel()
        self.lbl_scene_status.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_scene_status.setObjectName("scene_status")
        self.lbl_scene_dirty = QLabel("未保存更改")
        self.lbl_scene_dirty.setObjectName("scene_dirty")
        self.lbl_scene_dirty.setStyleSheet("color: #ef6c00; font-weight: bold;")
        self.lbl_scene_dirty.hide()
        self.lbl_status_message = QLabel()
        self.lbl_status_message.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_status_message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_cursor_status = QLabel(_EMPTY_CURSOR_READOUT)
        self.lbl_cursor_status.setObjectName("cursor_status")
        content = QWidget(bar)
        layout = QHBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.lbl_scene_status)
        layout.addWidget(self.lbl_scene_dirty)
        layout.addWidget(self.lbl_status_message, stretch=1)
        layout.addWidget(self.lbl_cursor_status)
        bar.addPermanentWidget(content, stretch=1)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self.lbl_status_message.clear)
        self._update_scene_status()

    def _show_status_message(self, message: str, *, timeout_ms: int = _STATUS_MESSAGE_MS) -> None:
        self._status_timer.stop()
        self.lbl_status_message.setText(message)
        if timeout_ms:
            self._status_timer.start(timeout_ms)

    def _build_menus(self) -> None:
        menu = self.menuBar().addMenu("参数(&P)")
        self.param_menu = menu
        self.action_load_preset = menu.addAction("加载参数预设...")
        self.action_load_preset.triggered.connect(self._on_load_preset)
        self.action_save_preset = menu.addAction("保存参数预设...")
        self.action_save_preset.triggered.connect(self._on_save_preset)
        menu.addSeparator()
        self.action_reset_default = menu.addAction("恢复默认参数")
        self.action_reset_default.triggered.connect(self._on_reset_default_parameters)
        menu.addSeparator()

        startup_menu = menu.addMenu("启动行为")
        group = QActionGroup(self)
        group.setExclusive(True)
        self._startup_actions: dict[str, QAction] = {}
        for mode, label in (
            ("ask", "每次询问"),
            ("last", "上次参数"),
            ("default", "默认参数"),
        ):
            action = startup_menu.addAction(label)
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked=False, m=mode: self._set_startup_mode(m)
            )
            group.addAction(action)
            self._startup_actions[mode] = action
        self._sync_startup_actions()

    def _current_startup_mode(self) -> str:
        if self._settings is None:
            return "ask"
        mode = str(self._settings.value("startup/mode", "ask") or "ask")
        return mode if mode in {"ask", "last", "default"} else "ask"

    def _sync_startup_actions(self) -> None:
        if not hasattr(self, "_startup_actions"):
            return
        mode = self._current_startup_mode()
        for key, action in self._startup_actions.items():
            action.setChecked(key == mode)

    def _set_startup_mode(self, mode: str) -> None:
        if mode not in {"ask", "last", "default"}:
            raise ValueError(f"未知的启动行为: {mode}")
        if self._settings is not None:
            self._settings.setValue("startup/mode", mode)
            self._settings.sync()
        self._sync_startup_actions()

    def _restore_ui_state(self) -> None:
        if self._settings is None:
            return
        geometry = self._settings.value("ui/window_geometry")
        if geometry is not None:
            try:
                self.restoreGeometry(geometry)
            except (TypeError, ValueError):
                pass
        raw_sizes = self._settings.value("ui/splitter_sizes")
        if raw_sizes:
            try:
                sizes = json.loads(raw_sizes) if isinstance(raw_sizes, str) else list(raw_sizes)
                if len(sizes) == 3:
                    restored_sizes = [int(value) for value in sizes]
                    self._pending_splitter_sizes = restored_sizes
                    self._splitter.setSizes(restored_sizes)
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        try:
            tab_index = int(self._settings.value("ui/current_tab", 0))
        except (TypeError, ValueError):
            return
        if 0 <= tab_index < self.param_tabs.count():
            self.param_tabs.setCurrentIndex(tab_index)

    def _save_session_settings(self) -> None:
        if self._settings is None:
            return
        self._settings.setValue("ui/window_geometry", self.saveGeometry())
        self._settings.setValue("ui/splitter_sizes", json.dumps(self._splitter.sizes()))
        self._settings.setValue("ui/current_tab", int(self.param_tabs.currentIndex()))
        self._settings.setValue("catalog/last_path", self._catalog_path)
        try:
            snapshot = self._capture_parameter_snapshot()
        except Exception as exc:  # 避免关闭窗口时因参数暂时非法而丢失其他 UI 状态
            self._show_status_message(f"无法保存上次参数: {exc}")
        else:
            self._settings.setValue("params/last", snapshot_to_json(snapshot))
        self._settings.sync()

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(340)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        self.param_tabs = QTabWidget()
        self.param_tabs.setObjectName("param_tabs")
        self._add_tab("基础", self._build_basic_tab(), "tab_basic")
        self._add_tab("运动与姿态", self._build_motion_tab(), "tab_motion")
        self._add_tab("光度噪声", self._build_photometry_tab(), "tab_photometry")
        self._add_tab("异常注入", self._build_anomaly_tab(), "tab_anomaly")
        layout.addWidget(self.param_tabs, stretch=1)

        # 操作按钮固定在底部，永远不随参数页滚动。
        layout.addWidget(self._build_action_bar())
        self._connect_param_dirty_signals()
        return panel

    def _add_tab(self, title: str, page: QWidget, object_name: str) -> None:
        """把参数页包进独立滚动区后加入 QTabWidget。"""
        page.setObjectName(f"{object_name}_page")
        scroll = QScrollArea()
        scroll.setObjectName(object_name)
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self.param_tabs.addTab(scroll, title)

    @staticmethod
    def _new_tab_page(*groups: QWidget) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)
        for group in groups:
            layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _build_basic_tab(self) -> QWidget:
        return self._new_tab_page(self._build_catalog_group(), self._build_camera_group())

    def _build_motion_tab(self) -> QWidget:
        return self._new_tab_page(self._build_motion_group(), self._build_attitude_group())

    def _build_photometry_tab(self) -> QWidget:
        return self._new_tab_page(
            self._build_photometry_group(), self._build_controlled_group()
        )

    def _build_anomaly_tab(self) -> QWidget:
        return self._new_tab_page(self._build_anomaly_group())

    def _build_catalog_group(self) -> QGroupBox:
        group = QGroupBox("星表数据源")
        layout = QVBoxLayout(group)
        self.lbl_catalog = QLabel()
        self.lbl_catalog.setWordWrap(True)
        btn_row = QHBoxLayout()
        btn_load_catalog = QPushButton("加载 .scat 星表")
        btn_load_catalog.setToolTip("从 .scat 文件加载 HIP 等星表；星号、星等与惯性方向将用于投影。")
        btn_load_catalog.clicked.connect(self._on_load_catalog)
        btn_synth = QPushButton("重置合成星表")
        btn_synth.setToolTip("恢复内置 4000 颗合成星表（seed=0），用于快速测试。")
        btn_synth.clicked.connect(self._on_reset_synthetic_catalog)
        btn_row.addWidget(btn_load_catalog)
        btn_row.addWidget(btn_synth)
        layout.addWidget(self.lbl_catalog)
        layout.addLayout(btn_row)
        return group

    def _build_camera_group(self) -> QGroupBox:
        group = QGroupBox("相机参数")
        form = QFormLayout(group)
        self.spin_width = self._make_int_spin(
            64, 4096, 512,
            tooltip="图像宽度 W [px]。决定水平视场与可容纳的星点数，并与高度共同决定导出 TIFF 尺寸。",
        )
        self.spin_height = self._make_int_spin(
            64, 4096, 384,
            tooltip="图像高度 H [px]。决定垂直视场与导出 TIFF 尺寸。",
        )
        self.spin_focal = self._make_double_spin(
            100.0, 10000.0, 1400.0, 1,
            tooltip="有效焦距 [px]（以像素为单位）。焦距越大视场越小、星点位移越大、投影比例越高。",
        )
        self.spin_psf = self._make_double_spin(
            0.2, 5.0, 0.70, 2, step=0.05,
            tooltip="高斯 PSF 标准差 σ [px]。σ 越大星点越扩散、峰值越低（总通量不变），同时影响峰值 SNR 与匹配滤波 SNR。",
        )
        form.addRow("图像宽 W [px]:", self.spin_width)
        form.addRow("图像高 H [px]:", self.spin_height)
        form.addRow("焦距 [px]:", self.spin_focal)
        form.addRow("PSF σ [px]:", self.spin_psf)
        return group

    def _build_motion_group(self) -> QGroupBox:
        group = QGroupBox("序列与运动")
        form = QFormLayout(group)
        self.spin_frames = self._make_int_spin(
            1, 200, 10,
            tooltip="序列总帧数 K（1~200）。帧数越多，导出 TIFF 体积与渲染时间越大。",
        )
        self.spin_dt = self._make_double_spin(
            0.01, 10.0, 0.40, 2, step=0.05,
            tooltip="相邻帧时间间隔 Δt [s]，用于对角速度积分得到帧间姿态变化；它不是单帧曝光时间。",
        )
        self.spin_wx = self._make_double_spin(
            -30.0, 30.0, 0.10, 4, step=0.02,
            tooltip="相机系绕 X 轴角速度 ωx [deg/s]。与 Δt 相乘得到每帧旋转，方向遵循右手系。",
        )
        self.spin_wy = self._make_double_spin(
            -30.0, 30.0, -0.05, 4, step=0.02,
            tooltip="相机系绕 Y 轴角速度 ωy [deg/s]。与 Δt 相乘得到每帧旋转。",
        )
        self.spin_wz = self._make_double_spin(
            -30.0, 30.0, 0.01, 4, step=0.01,
            tooltip="绕相机光轴 Z 的滚转角速度 ωz [deg/s]，表现为星图整体旋转。",
        )
        self.chk_zero_motion = QCheckBox("静止视场 (三轴角速度置 0)")
        self.chk_zero_motion.setToolTip(
            "勾选后强制三轴角速度为 0，星场静止；噪声、抖动等随机效应仍然保留。"
        )
        self.chk_zero_motion.toggled.connect(self._on_zero_motion_toggled)
        self.spin_seed = self._make_int_spin(
            0, 9999999, 2026,
            tooltip="随机种子：控制噪声、抖动与随机初始姿态的可复现性。手动姿态模式下不改变初始指向，但仍影响噪声与抖动。",
        )
        form.addRow("序列帧数 K:", self.spin_frames)
        form.addRow("帧间隔 Δt [s]:", self.spin_dt)
        form.addRow("ωx (绕X) [deg/s]:", self.spin_wx)
        form.addRow("ωy (绕Y) [deg/s]:", self.spin_wy)
        form.addRow("ωz (绕Z滚转) [deg/s]:", self.spin_wz)
        form.addRow(self.chk_zero_motion)
        form.addRow("随机种子 Seed:", self.spin_seed)
        return group

    def _build_attitude_group(self) -> QGroupBox:
        group = QGroupBox("初始姿态 / 光轴指向 (ICRF)")
        form = QFormLayout(group)
        self.cmb_attitude = QComboBox()
        self.cmb_attitude.setToolTip(
            "初始光轴姿态来源：随机姿态由随机种子决定；手动模式使用下方 RA/Dec/Roll。"
        )
        self.cmb_attitude.addItem("随机姿态（由 Seed 决定）", "random")
        self.cmb_attitude.addItem("手动指定 RA / Dec / Roll", "manual")
        self.spin_ra = self._make_double_spin(
            0.0, 360.0, 0.0, 6, step=1.0,
            tooltip="初始光轴赤经 RA [°]（ICRF）。仅手动姿态模式生效，0~360° 循环。",
        )
        self.spin_dec = self._make_double_spin(
            -90.0, 90.0, 0.0, 6, step=1.0,
            tooltip="初始光轴赤纬 Dec [°]（ICRF），范围 -90°~+90°。",
        )
        self.spin_roll = self._make_double_spin(
            -180.0, 180.0, 0.0, 6, step=1.0,
            tooltip="初始滚转角 Roll [°]。Roll=0 时天北朝上、赤经增大方向朝左；正角使星图顺时针旋转。",
        )
        self.spin_ra.setWrapping(True)
        self.spin_roll.setWrapping(True)
        form.addRow("姿态模式:", self.cmb_attitude)
        form.addRow("光轴赤经 RA [°]:", self.spin_ra)
        form.addRow("光轴赤纬 Dec [°]:", self.spin_dec)
        form.addRow("初始滚转 Roll [°]:", self.spin_roll)
        hint_attitude = QLabel("Roll=0：天北朝上、赤经增大方向朝左；正角使星图顺时针旋转。")
        hint_attitude.setWordWrap(True)
        form.addRow(hint_attitude)
        self.btn_reuse_attitude = QPushButton("采用预览首帧姿态")
        self.btn_reuse_attitude.setToolTip(
            "把当前预览首帧的真实 RA/Dec/Roll 复制到手动姿态参数；不会修改已生成的场景。"
        )
        self.btn_reuse_attitude.setEnabled(False)
        self.btn_reuse_attitude.clicked.connect(self._reuse_initial_attitude)
        form.addRow(self.btn_reuse_attitude)
        self.cmb_attitude.currentIndexChanged.connect(self._on_attitude_changed)
        self._on_attitude_changed()
        return group

    def _build_photometry_group(self) -> QGroupBox:
        group = QGroupBox("光度、背景与噪声")
        form = QFormLayout(group)
        self.spin_mag_limit = self._make_double_spin(
            1.0, 12.0, 6.5, 2, step=0.25,
            tooltip="星表星等筛选上限：只决定参与仿真的最暗星等，不是检测极限。实际检测能力还取决于 0 等星通量、PSF、背景与噪声。",
        )
        self.spin_flux0 = self._make_double_spin(
            1.0, 1e7, SimConfig().flux_mag0_dn, 2, step=100.0,
            tooltip="星等 0 的恒星在传感器上叠加的总通量 [DN]；其他星按 10^(-0.4·m) 缩放。仅星表物理光度模式使用。",
        )
        self.spin_bg = self._make_double_spin(
            0.0, 30000.0, 1200.0, 1, step=100.0,
            tooltip="每像素均匀背景直流 [DN]，不含随机散粒噪声。背景越高，星点相对对比度越低。",
        )
        self.spin_grad_x = self._make_double_spin(
            -5.0, 5.0, 0.05, 3, step=0.01,
            tooltip="背景沿 X 方向的线性梯度 [DN/px]，模拟渐晕或杂散光；只改变背景，不增加噪声。",
        )
        self.spin_grad_y = self._make_double_spin(
            -5.0, 5.0, 0.08, 3, step=0.01,
            tooltip="背景沿 Y 方向的线性梯度 [DN/px]，模拟渐晕或杂散光；只改变背景，不增加噪声。",
        )
        self.spin_sigma0 = self._make_double_spin(
            0.5, 500.0, 20.0, 2, step=1.0,
            tooltip="每像素背景噪声标准差 σ0 [DN]（读出/暗电流等）。它是峰值 SNR 与匹配滤波 SNR 的分母。",
        )
        self.spin_jitter = self._make_double_spin(
            0.0, 5.0, 0.0, 2, step=0.05,
            tooltip="每帧整体平移的高斯抖动标准差 [px]，模拟平台振动或指向抖动；0 表示关闭。",
        )
        form.addRow("极限星等上限:", self.spin_mag_limit)
        form.addRow("0 等星通量 [DN]:", self.spin_flux0)
        form.addRow("背景直流 [DN]:", self.spin_bg)
        form.addRow("背景梯度 X [DN/px]:", self.spin_grad_x)
        form.addRow("背景梯度 Y [DN/px]:", self.spin_grad_y)
        form.addRow("噪声标准差 σ0 [DN]:", self.spin_sigma0)
        form.addRow("帧间抖动 σ [px]:", self.spin_jitter)
        self.lbl_mag0_snr = QLabel()
        self.lbl_mag0_snr.setWordWrap(True)
        self.lbl_mag0_snr.setToolTip(
            "理想居中的 0 等星匹配滤波 SNR 估计 = 总通量 × PSF 中心归一化 / σ0。"
            "它不是实际检测 SNR，也不含背景梯度；受控模式下不使用该通量。"
        )
        form.addRow("0 等星匹配 SNR:", self.lbl_mag0_snr)
        self.btn_flux75 = QPushButton("按当前 PSF / 噪声设为 SNR 75")
        self.btn_flux75.setToolTip(
            "按当前 PSF σ 与噪声 σ0 反算，使理想居中 0 等星匹配 SNR=75 的 0 等星通量。"
        )
        self.btn_flux75.clicked.connect(self._set_flux_for_snr75)
        form.addRow(self.btn_flux75)
        for spin in (self.spin_flux0, self.spin_psf, self.spin_sigma0):
            spin.valueChanged.connect(self._update_mag0_snr)
        self._update_mag0_snr()
        return group

    def _build_controlled_group(self) -> QGroupBox:
        group = QGroupBox("光度模式 / 少星受控实验")
        form = QFormLayout(group)
        self.cmb_photometry = QComboBox()
        self.cmb_photometry.setToolTip(
            "星表物理相对光度：按星等缩放通量。受控峰值 SNR：直接指定孤立星居中无噪峰值/σ0，"
            "用于少星实验；受控峰值 SNR 不是物理光度。"
        )
        self.cmb_photometry.addItem("星表物理相对光度", "catalog")
        self.cmb_photometry.addItem("受控峰值 SNR（非物理光度）", "controlled")
        self.spin_bright_count = self._make_int_spin(
            1, 30, 2,
            tooltip="受控模式中整段轨迹持续可见、彼此分离的亮星数量（1~30）；可用星不足时渲染会报错。",
        )
        self.spin_bright_snr = self._make_double_spin(
            0.1, 500, 12, 2, step=0.5,
            tooltip="受控亮星在像素居中、无噪声时的峰值 SNR 目标（峰值通量/σ0）。它不是物理星等或总通量 SNR。",
        )
        self.spin_weak_min = self._make_double_spin(
            0, 100, 0.5, 2, step=0.1,
            tooltip="受控弱星目标峰值 SNR 下限（含端点），弱星按星等顺序分配通量。",
        )
        self.spin_weak_max = self._make_double_spin(
            0, 100, 1.5, 2, step=0.1,
            tooltip="受控弱星目标峰值 SNR 上限，必须小于亮星峰值 SNR。实际检测 SNR 会随亚像素位置和噪声变化。",
        )
        form.addRow("模式:", self.cmb_photometry)
        form.addRow("持续亮星数:", self.spin_bright_count)
        form.addRow("亮星居中峰值 SNR:", self.spin_bright_snr)
        form.addRow("弱星居中峰值 SNR 下限:", self.spin_weak_min)
        form.addRow("弱星居中峰值 SNR 上限:", self.spin_weak_max)
        hint = QLabel("保持星号、星等与运动几何；仅调整渲染通量。实际检测 SNR 不等于目标值。")
        hint.setWordWrap(True)
        hint.setToolTip(
            "峰值 SNR = 单像素峰值/σ0；匹配滤波 SNR = 按 PSF 权重的积分信噪比；"
            "旧 L2 SNR 是旧版场景缺少匹配 SNR 时的替代口径。受控峰值 SNR 不是物理光度。"
        )
        form.addRow(hint)
        self.cmb_photometry.currentIndexChanged.connect(self._on_photometry_changed)
        self._on_photometry_changed()
        return group

    def _build_anomaly_group(self) -> QGroupBox:
        anom_group = QGroupBox("异常注入与管理 (可选)")
        anom_layout = QVBoxLayout(anom_group)
        self.anom_form = QFormLayout()

        self.cmb_anom_kind = QComboBox()
        self.cmb_anom_kind.setToolTip("异常形态：瞬态点、拖尾或星点。")
        self.cmb_anom_kind.addItems(["transient", "streak", "star"])
        self.cmb_anom_kind.currentTextChanged.connect(self._on_anom_kind_changed)

        self.cmb_anom_motion = QComboBox()
        self.cmb_anom_motion.setToolTip("选择异常相对像面或星空的运动方式。")
        self.cmb_anom_motion.addItem("像面固定 (sensor_fixed)", "sensor_fixed")
        self.cmb_anom_motion.addItem("随星空锁定 (sky_locked)", "sky_locked")
        self.cmb_anom_motion.addItem("相对星空自主运动 (sky_drift)", "sky_drift")
        self.cmb_anom_motion.currentIndexChanged.connect(self._update_anom_form_visibility)

        self.spin_anom_x = self._make_double_spin(0.0, 4096.0, 120.0, 1, tooltip="参考帧的水平像素坐标。")
        self.spin_anom_y = self._make_double_spin(0.0, 4096.0, 100.0, 1, tooltip="参考帧的垂直像素坐标。")
        self.btn_pick_anom = QPushButton("画布拾取")
        self.btn_pick_anom.setCheckable(True)
        self.btn_pick_anom.setToolTip("开启后在右侧星图画布上点击即可填入坐标")
        self.btn_pick_anom.toggled.connect(self._on_pick_toggled)
        xy_box = QWidget()
        xy_lay = QHBoxLayout(xy_box)
        xy_lay.setContentsMargins(0, 0, 0, 0)
        xy_lay.addWidget(self.spin_anom_x)
        xy_lay.addWidget(self.spin_anom_y)
        xy_lay.addWidget(self.btn_pick_anom)

        self.spin_anom_snr = self._make_double_spin(1.0, 500.0, 20.0, 1, step=2.0, tooltip="以背景噪声 σ 为单位设置异常亮度。")

        self.spin_anom_frame = self._make_int_spin(0, 199, 0, tooltip="起始帧也是坐标和方向的参考帧，从 0 开始。")
        btn_curr_frame = QPushButton("当前帧")
        btn_curr_frame.setToolTip("将起始/参考帧设为当前预览帧号")
        btn_curr_frame.clicked.connect(self._on_use_current_frame_for_anom)
        frame_box = QWidget()
        frame_lay = QHBoxLayout(frame_box)
        frame_lay.setContentsMargins(0, 0, 0, 0)
        frame_lay.addWidget(self.spin_anom_frame, stretch=1)
        frame_lay.addWidget(btn_curr_frame)

        self.spin_anom_duration = self._make_int_spin(0, 200, 1, tooltip="持续帧数，0 表示从起始帧到序列结束。")
        self.spin_anom_duration.setSpecialValueText("0 (至末帧)")

        self.spin_anom_vx = self._make_double_spin(-500.0, 500.0, 12.0, 2, step=1.0, tooltip="参考帧相对星空的水平速度 [px/s]。")
        self.spin_anom_vy = self._make_double_spin(-500.0, 500.0, 4.0, 2, step=1.0, tooltip="参考帧相对星空的垂直速度 [px/s]。")
        self.w_anom_vel = self._pair_widget(self.spin_anom_vx, self.spin_anom_vy)

        self.spin_anom_psf_scale = self._make_double_spin(0.0, 5.0, 1.0, 2, step=0.1, tooltip="点异常相对相机 PSF 的宽度倍数，0 产生单像素脉冲。")

        self.spin_anom_length = self._make_double_spin(1.0, 500.0, 14.0, 1, step=2.0, tooltip="拖尾线段的长度 [px]。")
        self.spin_anom_width = self._make_double_spin(0.3, 50.0, 1.8, 2, step=0.2, tooltip="拖尾横向高斯轮廓的宽度（2σ）[px]。")
        self.spin_anom_angle_deg = self._make_double_spin(-180.0, 180.0, 0.0, 1, step=5.0, tooltip="参考帧内从 +X 朝 +Y 旋转的角度 [deg]。")

        self.anom_form.addRow("类型:", self.cmb_anom_kind)
        self.anom_form.addRow("运动模式:", self.cmb_anom_motion)
        self.anom_form.addRow("参考帧 X / Y:", xy_box)
        self.anom_form.addRow("信噪比 z_snr:", self.spin_anom_snr)
        self.anom_form.addRow("起始/参考帧:", frame_box)
        self.anom_form.addRow("持续帧数:", self.spin_anom_duration)
        self.anom_form.addRow("自主速度 vx / vy [px/s]:", self.w_anom_vel)
        self.anom_form.addRow("PSF 缩放 (0=单像素):", self.spin_anom_psf_scale)
        self.anom_form.addRow("拖尾长度 [px]:", self.spin_anom_length)
        self.anom_form.addRow("拖尾宽度 [px]:", self.spin_anom_width)
        self.anom_form.addRow("拖尾角度 [deg]:", self.spin_anom_angle_deg)
        anom_layout.addLayout(self.anom_form)

        anom_btns = QHBoxLayout()
        self.btn_add_anomaly = QPushButton("添加")
        self.btn_add_anomaly.clicked.connect(self._on_add_anomaly)
        self.btn_update_anom = QPushButton("更新选中")
        self.btn_update_anom.setEnabled(False)
        self.btn_update_anom.clicked.connect(self._on_update_anomaly)
        self.btn_del_anom = QPushButton("删除选中")
        self.btn_del_anom.setEnabled(False)
        self.btn_del_anom.clicked.connect(self._on_delete_anomaly)
        self.btn_clear_anomalies = QPushButton("清空")
        self.btn_clear_anomalies.clicked.connect(self._on_clear_anomalies)
        for b in (self.btn_add_anomaly, self.btn_update_anom, self.btn_del_anom, self.btn_clear_anomalies):
            anom_btns.addWidget(b)
        anom_layout.addLayout(anom_btns)

        self.lbl_anom_count = QLabel("当前异常数: 0")
        anom_layout.addWidget(self.lbl_anom_count)

        self.anom_table = QTableWidget(0, 6)
        self.anom_table.setHorizontalHeaderLabels(["启用", "类型", "运动", "帧", "SNR", "参数"])
        self.anom_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.anom_table.horizontalHeader().setStretchLastSection(True)
        self.anom_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.anom_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.anom_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.anom_table.setMinimumHeight(140)
        self.anom_table.setMaximumHeight(220)
        self.anom_table.currentCellChanged.connect(self._on_anom_row_changed)
        self.anom_table.cellClicked.connect(self._on_anom_row_changed)
        self.anom_table.itemChanged.connect(self._on_anom_item_changed)
        anom_layout.addWidget(self.anom_table)
        self._update_anom_form_visibility()
        return anom_group

    def _build_action_bar(self) -> QWidget:
        bar = QGroupBox("操作")
        bar.setObjectName("action_bar")
        layout = QVBoxLayout(bar)
        layout.setSpacing(4)

        self.btn_generate = QPushButton("生成预览")
        self.btn_generate.setMinimumHeight(36)
        self.btn_generate.setToolTip("在内存中按当前参数渲染整段序列；不会自动写入磁盘。")
        self.btn_generate.clicked.connect(self._on_generate_preview)

        self.btn_save = QPushButton("保存场景...")
        self.btn_save.setMinimumHeight(36)
        self.btn_save.setEnabled(False)
        self.btn_save.setToolTip("通过保存对话框导出 uint16 TIFF 序列和 metadata.json。")
        self.btn_save.clicked.connect(self._on_save_scene)

        self.btn_load_scene = QPushButton("打开已保存场景...")
        self.btn_load_scene.setToolTip("读取已有场景目录中的 metadata.json 与 TIFF 帧用于预览。")
        self.btn_load_scene.clicked.connect(self._on_open_saved_scene)

        layout.addWidget(self.btn_generate)
        layout.addWidget(self.btn_save)
        layout.addWidget(self.btn_load_scene)

        self.lbl_resource_estimate = QLabel()
        self.lbl_resource_estimate.setObjectName("resource_estimate")
        self.lbl_resource_estimate.setWordWrap(True)
        self.lbl_resource_estimate.setToolTip(
            "预计 TIFF 为未压缩 uint16 序列。内存峰值包含输出序列、背景、当前帧和已显示的旧预览图像。"
            f"达到 {format_bytes(MEMORY_WARNING_BYTES)} 时生成前会确认。"
        )
        layout.addWidget(self.lbl_resource_estimate)
        for spin in (self.spin_width, self.spin_height, self.spin_frames):
            spin.valueChanged.connect(self._update_resource_estimate)
        self._update_resource_estimate()
        return bar

    def _connect_param_dirty_signals(self) -> None:
        """只监听左侧参数 Tab，右侧显示开关不参与预览过期判断。"""
        for spin in self.param_tabs.findChildren(QSpinBox):
            spin.valueChanged.connect(self._mark_preview_dirty)
        for spin in self.param_tabs.findChildren(QDoubleSpinBox):
            spin.valueChanged.connect(self._mark_preview_dirty)
        for combo in self.param_tabs.findChildren(QComboBox):
            combo.currentIndexChanged.connect(self._mark_preview_dirty)
        for check in self.param_tabs.findChildren(QCheckBox):
            check.toggled.connect(self._mark_preview_dirty)

    def _build_center_panel(self) -> QWidget:
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)

        status_row = QHBoxLayout()
        self.lbl_preview_state = QLabel("尚未生成预览")
        self.lbl_preview_state.setObjectName("preview_state")
        status_row.addWidget(self.lbl_preview_state)
        status_row.addStretch(1)
        center_layout.addLayout(status_row)

        overlay_bar = QHBoxLayout()
        self.chk_show_stars = QCheckBox("显示真值星点")
        self.chk_show_stars.setChecked(True)
        self.chk_show_labels = QCheckBox("显示星号/星等")
        self.chk_show_tracks = QCheckBox("显示帧间轨迹")
        self.chk_show_anomalies = QCheckBox("显示异常标记")
        self.chk_show_anomalies.setChecked(True)
        btn_auto_contrast = QPushButton("自动对比度 (2%~99.8%)")
        btn_auto_contrast.clicked.connect(self._auto_contrast)
        btn_reset_view = QPushButton("全图视图")
        btn_reset_view.setToolTip("恢复完整视场范围；双击星点表行可再次缩放。")
        btn_reset_view.clicked.connect(self._reset_view)
        for w in (
            self.chk_show_stars,
            self.chk_show_labels,
            self.chk_show_tracks,
            self.chk_show_anomalies,
        ):
            w.toggled.connect(self._render_overlays)
            overlay_bar.addWidget(w)
        overlay_bar.addStretch(1)
        overlay_bar.addWidget(btn_reset_view)
        overlay_bar.addWidget(btn_auto_contrast)
        center_layout.addLayout(overlay_bar)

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

        self.star_scatter = pg.ScatterPlotItem(size=12, brush=None)
        self.anom_scatter = pg.ScatterPlotItem(size=14, symbol="x", brush=None)
        self.anom_streak_curves = pg.PlotDataItem(pen=pg.mkPen("#ff5252", width=1.8))
        self.track_curves = pg.PlotDataItem(pen=pg.mkPen("#40c4ff", width=1.2))
        self.highlight_scatter = pg.ScatterPlotItem(
            size=20, brush=None, pen=pg.mkPen("#ffeb3b", width=2.2)
        )
        self.plot_item.addItem(self.track_curves)
        self.plot_item.addItem(self.star_scatter)
        self.plot_item.addItem(self.anom_scatter)
        self.plot_item.addItem(self.anom_streak_curves)
        self.plot_item.addItem(self.highlight_scatter)

        self.plot_item.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.plot_item.scene().sigMouseClicked.connect(self._on_mouse_clicked)
        self._preview_viewport = self.glw.viewport()
        self._preview_viewport.installEventFilter(self)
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
        return center_widget

    def _build_right_panel(self) -> QWidget:
        right_widget = QWidget()
        right_widget.setMinimumWidth(300)
        right_layout = QVBoxLayout(right_widget)

        self.lbl_scene_summary = QLabel("尚未生成星图")
        self.lbl_scene_summary.setWordWrap(True)
        self.lbl_scene_summary.setToolTip(
            "峰值 SNR = 单像素峰值/σ0；匹配滤波 SNR = 按 PSF 权重的积分信噪比；"
            "旧 L2 SNR 是旧版场景缺少匹配 SNR 时的替代口径。"
        )
        right_layout.addWidget(self.lbl_scene_summary)

        self.star_table = StarTableWidget()
        self.star_table.starClicked.connect(self._highlight_star)
        self.star_table.starActivated.connect(self._on_star_row_activated)
        self.star_table.csvExported.connect(self._on_star_csv_exported)
        right_layout.addWidget(self.star_table, stretch=1)
        return right_widget

    @staticmethod
    def _make_int_spin(
        lo: int, hi: int, val: int, *, tooltip: str | None = None
    ) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setKeyboardTracking(True)
        s.setValue(val)
        if tooltip:
            s.setToolTip(tooltip)
        return s

    @staticmethod
    def _make_double_spin(
        lo: float,
        hi: float,
        val: float,
        decimals: int,
        step: float = 1.0,
        *,
        tooltip: str | None = None,
    ) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setKeyboardTracking(True)
        s.setValue(val)
        if tooltip:
            s.setToolTip(tooltip)
        return s

    @staticmethod
    def _pair_widget(w1: QWidget, w2: QWidget) -> QWidget:
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(w1)
        lay.addWidget(w2)
        return box

    # ------------------------------------------------------------------
    # 预览状态
    # ------------------------------------------------------------------
    def _update_resource_estimate(self, *_args) -> None:
        estimate = self._estimate_resources(
            self.spin_frames.value(),
            self.spin_width.value(),
            self.spin_height.value(),
        )
        text = (
            f"预计 {estimate.frames} 帧 × {estimate.width}×{estimate.height} | "
            f"TIFF ≈ {format_bytes(estimate.output_bytes)} | "
            f"内存峰值 ≈ {format_bytes(estimate.peak_memory_bytes)}"
        )
        if estimate.exceeds_warning:
            text += "（达到预警阈值，生成前会确认）"
            self.lbl_resource_estimate.setStyleSheet(
                "color: #c62828; font-weight: bold;"
            )
        else:
            self.lbl_resource_estimate.setStyleSheet("color: #666;")
        self.lbl_resource_estimate.setText(text)

    def _estimate_resources(self, frames: int, width: int, height: int) -> ResourceEstimate:
        retained_bytes = self._scene.images.nbytes if self._scene is not None else 0
        return estimate_scene_resources(frames, width, height, retained_image_bytes=retained_bytes)

    def _confirm_large_render(self, estimate: ResourceEstimate) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle("内存占用过高")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("当前参数预计占用大量内存，可能导致程序无响应或崩溃。")
        box.setInformativeText(
            f"预计内存峰值 ≈ {format_bytes(estimate.peak_memory_bytes)}，"
            f"达到预警阈值 {format_bytes(MEMORY_WARNING_BYTES)}。\n"
            f"建议降低帧数或分辨率。仍要生成吗？"
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes

    def _update_scene_status(self) -> None:
        if not hasattr(self, "lbl_scene_status"):
            return
        if self._scene is None:
            text = "当前场景: 未生成"
        elif self._scene_saved_path is None:
            text = "当前场景: 未保存"
        else:
            text = f"当前场景: 已保存到 {self._format_scene_path(self._scene_saved_path)}"
        self.lbl_scene_status.setText(text)

        unsaved = self._scene is not None and (
            self._scene_saved_path is None or self._preview_dirty
        )
        self.lbl_scene_dirty.setVisible(unsaved)

    @staticmethod
    def _format_scene_path(path: Path) -> str:
        try:
            return path.resolve().relative_to(project_root() or Path.cwd()).as_posix()
        except (OSError, ValueError):
            return str(path)

    def _mark_preview_dirty(self, *_args) -> None:
        if self._preview_dirty or self._loading_anom_form:
            return
        self._preview_dirty = True
        if hasattr(self, "lbl_preview_state"):
            self._update_preview_state_label()

    def _update_preview_state_label(self) -> None:
        if not hasattr(self, "lbl_preview_state"):
            return
        if self._scene is None:
            text = "尚未生成预览"
            style = "color: #666;"
        elif self._preview_dirty:
            text = "参数已修改，预览已过期，请重新生成"
            style = "color: #ef6c00; font-weight: bold;"
        else:
            text = "预览与当前参数一致"
            style = "color: #2e7d32;"
        self.lbl_preview_state.setText(text)
        self.lbl_preview_state.setStyleSheet(style)
        self._update_scene_status()

    def _confirm_save_stale_preview(self) -> bool:
        if not self._preview_dirty:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("预览已过期")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("当前预览不是由最新参数生成，仍要保存旧预览吗？")
        box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------------
    # 交互回调
    # ------------------------------------------------------------------
    def _on_zero_motion_toggled(self, checked: bool) -> None:
        for w in (self.spin_wx, self.spin_wy, self.spin_wz):
            w.setEnabled(not checked)

    def _refresh_catalog_label(self) -> None:
        n = int(self._catalog.ids.shape[0])
        m_lo = float(self._catalog.mags.min()) if n else 0.0
        m_hi = float(self._catalog.mags.max()) if n else 0.0
        self.lbl_catalog.setText(f"{self._catalog_source}\n共 {n} 颗星，星等 [{m_lo:.2f}, {m_hi:.2f}]")

    def _use_synthetic_catalog(self, *, mark_dirty: bool = True) -> None:
        self._catalog = generate_synthetic_catalog(num_stars=4000, seed=0)
        self._catalog_path = ""
        self._catalog_source = "内置合成星表 (4000 颗)"
        self._refresh_catalog_label()
        if mark_dirty:
            self._mark_preview_dirty()

    def _load_catalog_from_path(self, path: str | Path, *, notify: bool) -> bool:
        try:
            catalog = load_binary_catalog(path)
        except Exception as exc:
            message = f"加载星表失败: {path}\n{exc}"
            if notify:
                QMessageBox.critical(self, "加载星表失败", str(exc))
            else:
                self._show_status_message(message)
            return False
        self._catalog = catalog
        self._catalog_path = str(path)
        self._catalog_source = f"SCAT 星表: {Path(path).name}"
        self._refresh_catalog_label()
        self._mark_preview_dirty()
        return True

    def _apply_catalog_path(self, catalog_path: str | None, *, notify: bool) -> None:
        if catalog_path is None:
            return
        if catalog_path == "":
            self._use_synthetic_catalog(mark_dirty=False)
            return
        path = Path(catalog_path).expanduser()
        if not path.is_file():
            self._use_synthetic_catalog(mark_dirty=False)
            message = f"预设中的星表不存在，已回退到内置合成星表: {catalog_path}"
            if notify:
                QMessageBox.warning(self, "星表不存在", message)
            else:
                self._show_status_message(message)
            return
        if not self._load_catalog_from_path(path, notify=notify):
            self._use_synthetic_catalog(mark_dirty=False)

    def _on_load_catalog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 HIP .scat 星表", "", "SCAT Files (*.scat)")
        if not path:
            return
        self._load_catalog_from_path(path, notify=True)

    def _on_reset_synthetic_catalog(self) -> None:
        self._use_synthetic_catalog(mark_dirty=True)

    def _set_form_row_visible(self, field_widget: QWidget, visible: bool) -> None:
        field_widget.setVisible(visible)
        lbl = self.anom_form.labelForField(field_widget)
        if lbl is not None:
            lbl.setVisible(visible)

    def _update_anom_form_visibility(self) -> None:
        kind = self.cmb_anom_kind.currentText()
        motion = self.cmb_anom_motion.currentData()
        is_streak = kind == "streak"
        is_point = kind in ("transient", "star")
        is_drift = motion == "sky_drift"

        self._set_form_row_visible(self.w_anom_vel, is_drift)
        self._set_form_row_visible(self.spin_anom_psf_scale, is_point)
        self._set_form_row_visible(self.spin_anom_length, is_streak)
        self._set_form_row_visible(self.spin_anom_width, is_streak)
        self._set_form_row_visible(self.spin_anom_angle_deg, is_streak)

    def _on_anom_kind_changed(self, kind: str) -> None:
        if not self._loading_anom_form:
            if kind == "star":
                idx = self.cmb_anom_motion.findData("sky_locked")
                if idx >= 0:
                    self.cmb_anom_motion.setCurrentIndex(idx)
                self.spin_anom_duration.setValue(0)
            elif kind == "transient":
                idx = self.cmb_anom_motion.findData("sensor_fixed")
                if idx >= 0:
                    self.cmb_anom_motion.setCurrentIndex(idx)
                self.spin_anom_duration.setValue(1)
            elif kind == "streak":
                idx = self.cmb_anom_motion.findData("sensor_fixed")
                if idx >= 0:
                    self.cmb_anom_motion.setCurrentIndex(idx)
                self.spin_anom_duration.setValue(1)
        self._update_anom_form_visibility()

    def _on_pick_toggled(self, checked: bool) -> None:
        if checked:
            self.statusBar().showMessage("拾取模式已开启：请在星图画布上左键点击目标像素位置")
        else:
            self.statusBar().showMessage("已退出画布拾取模式")

    def _on_use_current_frame_for_anom(self) -> None:
        self.spin_anom_frame.setValue(int(self._current_frame))

    def _build_anomaly_from_form(self, enabled: bool = True) -> AnomalySpec:
        for spin in self.findChildren(QAbstractSpinBox):
            spin.interpretText()
        kind = self.cmb_anom_kind.currentText()
        motion = str(self.cmb_anom_motion.currentData())
        dur = int(self.spin_anom_duration.value())
        return AnomalySpec(
            kind=kind,
            xy_ref=(float(self.spin_anom_x.value()), float(self.spin_anom_y.value())),
            z_snr=float(self.spin_anom_snr.value()),
            frame=int(self.spin_anom_frame.value()),
            duration_frames=dur,
            persistent=(motion != "sensor_fixed" and dur == 0),
            motion_mode=motion,
            vx_px_s=float(self.spin_anom_vx.value()) if motion == "sky_drift" else 0.0,
            vy_px_s=float(self.spin_anom_vy.value()) if motion == "sky_drift" else 0.0,
            psf_scale=float(self.spin_anom_psf_scale.value()),
            length_px=float(self.spin_anom_length.value()),
            width_px=float(self.spin_anom_width.value()),
            angle_rad=float(np.deg2rad(self.spin_anom_angle_deg.value())),
            enabled=enabled,
        )

    def _load_anomaly_to_form(self, spec: AnomalySpec) -> None:
        self._loading_anom_form = True
        try:
            idx_k = self.cmb_anom_kind.findText(spec.kind)
            if idx_k >= 0:
                self.cmb_anom_kind.setCurrentIndex(idx_k)
            mode = spec.effective_motion_mode()
            idx_m = self.cmb_anom_motion.findData(mode)
            if idx_m >= 0:
                self.cmb_anom_motion.setCurrentIndex(idx_m)

            self.spin_anom_x.setValue(float(spec.xy_ref[0]))
            self.spin_anom_y.setValue(float(spec.xy_ref[1]))
            self.spin_anom_snr.setValue(float(spec.z_snr))
            self.spin_anom_frame.setValue(0 if spec.duration_frames is None and spec.legacy_all_frames and spec.motion_mode is None else spec.frame)
            if spec.duration_frames is None:
                self.spin_anom_duration.setValue(0 if spec.legacy_all_frames else 1)
            else:
                self.spin_anom_duration.setValue(int(max(0, spec.duration_frames)))
            self.spin_anom_vx.setValue(float(spec.vx_px_s))
            self.spin_anom_vy.setValue(float(spec.vy_px_s))
            self.spin_anom_psf_scale.setValue(float(spec.psf_scale))
            self.spin_anom_length.setValue(float(spec.length_px))
            self.spin_anom_width.setValue(float(spec.width_px))
            self.spin_anom_angle_deg.setValue(float(np.rad2deg(spec.angle_rad)))
        finally:
            self._loading_anom_form = False
        self._update_anom_form_visibility()

    def _update_anomaly_count(self) -> None:
        total = len(self._anomalies)
        enabled = sum(a.enabled for a in self._anomalies)
        suffix = f" (已启用 {enabled})" if enabled < total else ""
        self.lbl_anom_count.setText(f"当前异常数: {total}{suffix}")

    def _refresh_anomaly_table(self) -> None:
        self._updating_anom_table = True
        try:
            self.anom_table.setRowCount(len(self._anomalies))
            mode_short = {
                "sensor_fixed": "固定",
                "sky_locked": "锁星",
                "sky_drift": "自主",
            }
            for row, a in enumerate(self._anomalies):
                chk_item = QTableWidgetItem()
                chk_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                chk_item.setCheckState(Qt.CheckState.Checked if a.enabled else Qt.CheckState.Unchecked)
                self.anom_table.setItem(row, 0, chk_item)

                mode = a.effective_motion_mode()
                if a.duration_frames is None:
                    frame_str = "全帧" if a.legacy_all_frames else f"f{a.frame}"
                elif a.duration_frames <= 0:
                    frame_str = f"f{a.frame}~末"
                elif a.duration_frames == 1:
                    frame_str = f"f{a.frame}"
                else:
                    frame_str = f"f{a.frame}+{a.duration_frames}"

                if a.kind == "streak":
                    detail = f"L={a.length_px:.0f} W={a.width_px:.1f} {np.rad2deg(a.angle_rad):.0f}°"
                else:
                    detail = "脉冲" if a.psf_scale <= 0.0 else f"PSF×{a.psf_scale:.1f}"
                if mode == "sky_drift":
                    detail += f" v=({a.vx_px_s:.1f},{a.vy_px_s:.1f})"

                vals = (
                    a.kind,
                    mode_short.get(mode, mode),
                    frame_str,
                    f"{a.z_snr:.1f}",
                    f"({a.xy_ref[0]:.0f},{a.xy_ref[1]:.0f}) {detail}",
                )
                for col, text in enumerate(vals, start=1):
                    self.anom_table.setItem(row, col, QTableWidgetItem(text))
        finally:
            self._updating_anom_table = False

        self._update_anomaly_count()
        has_sel = 0 <= self._selected_anom_row < len(self._anomalies)
        self.btn_update_anom.setEnabled(has_sel)
        self.btn_del_anom.setEnabled(has_sel)

    def _on_add_anomaly(self) -> None:
        spec = self._build_anomaly_from_form(enabled=True)
        self._anomalies.append(spec)
        self._selected_anom_row = len(self._anomalies) - 1
        self._refresh_anomaly_table()
        self._mark_preview_dirty()
        self.anom_table.selectRow(self._selected_anom_row)

    def _on_update_anomaly(self) -> None:
        row = self._selected_anom_row
        if not (0 <= row < len(self._anomalies)):
            return
        prev_enabled = self._anomalies[row].enabled
        self._anomalies[row] = self._build_anomaly_from_form(enabled=prev_enabled)
        self._refresh_anomaly_table()
        self._mark_preview_dirty()
        self.anom_table.selectRow(row)

    def _on_delete_anomaly(self) -> None:
        row = self._selected_anom_row
        if not (0 <= row < len(self._anomalies)):
            return
        self._anomalies.pop(row)
        if not self._anomalies:
            self._selected_anom_row = -1
        else:
            self._selected_anom_row = min(row, len(self._anomalies) - 1)
        self._refresh_anomaly_table()
        self._mark_preview_dirty()
        if self._selected_anom_row >= 0:
            self.anom_table.selectRow(self._selected_anom_row)
            self._load_anomaly_to_form(self._anomalies[self._selected_anom_row])

    def _on_clear_anomalies(self) -> None:
        self._anomalies.clear()
        self._selected_anom_row = -1
        self._refresh_anomaly_table()
        self._mark_preview_dirty()

    def _on_anom_row_changed(self, row: int, *_args) -> None:
        if not self._updating_anom_table and 0 <= row < len(self._anomalies):
            self._selected_anom_row = row
            self._load_anomaly_to_form(self._anomalies[row])
            self.btn_update_anom.setEnabled(True)
            self.btn_del_anom.setEnabled(True)

    def _on_anom_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_anom_table or item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self._anomalies):
            checked = item.checkState() == Qt.CheckState.Checked
            self._anomalies[row] = replace(self._anomalies[row], enabled=checked)
            self._update_anomaly_count()
            self._mark_preview_dirty()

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

    # ------------------------------------------------------------------
    # 参数快照、预设与启动恢复
    # ------------------------------------------------------------------
    def _capture_parameter_snapshot(self) -> ParameterSnapshot:
        cam, cfg, seed = self._collect_params()
        return ParameterSnapshot(
            camera=cam,
            config=cfg,
            seed=seed,
            anomalies=list(self._anomalies),
            catalog_path=self._catalog_path,
        )

    def _apply_parameter_snapshot(
        self,
        snapshot: ParameterSnapshot,
        *,
        notify_catalog_missing: bool = False,
    ) -> None:
        cam = snapshot.camera
        cfg = snapshot.config

        self.spin_width.setValue(int(cam.width))
        self.spin_height.setValue(int(cam.height))
        self.spin_focal.setValue(float(cam.focal_length_px))
        self.spin_psf.setValue(float(cam.psf_sigma_px))

        self.spin_frames.setValue(int(cfg.frames))
        self.spin_dt.setValue(float(cfg.frame_interval_s))
        self.spin_wx.setValue(float(cfg.omega_cam_deg_s[0]))
        self.spin_wy.setValue(float(cfg.omega_cam_deg_s[1]))
        self.spin_wz.setValue(float(cfg.omega_cam_deg_s[2]))
        self.chk_zero_motion.setChecked(bool(cfg.zero_motion))
        self.spin_seed.setValue(int(snapshot.seed))

        attitude_index = self.cmb_attitude.findData(cfg.attitude_mode)
        if attitude_index >= 0:
            self.cmb_attitude.setCurrentIndex(attitude_index)
        self.spin_ra.setValue(float(cfg.ra_deg))
        self.spin_dec.setValue(float(cfg.dec_deg))
        self.spin_roll.setValue(float(cfg.roll_deg))

        self.spin_mag_limit.setValue(float(cfg.mag_limit))
        self.spin_flux0.setValue(float(cfg.flux_mag0_dn))
        self.spin_bg.setValue(float(cfg.background_dn))
        self.spin_grad_x.setValue(float(cfg.gradient_dn_per_px[0]))
        self.spin_grad_y.setValue(float(cfg.gradient_dn_per_px[1]))
        self.spin_sigma0.setValue(float(cfg.sigma0_dn))
        self.spin_jitter.setValue(float(cfg.jitter_sigma_px))

        photometry_index = self.cmb_photometry.findData(cfg.photometry_mode)
        if photometry_index >= 0:
            self.cmb_photometry.setCurrentIndex(photometry_index)
        self.spin_bright_count.setValue(int(cfg.bright_count))
        self.spin_bright_snr.setValue(float(cfg.bright_peak_snr))
        self.spin_weak_min.setValue(float(cfg.weak_peak_snr_min))
        self.spin_weak_max.setValue(float(cfg.weak_peak_snr_max))

        self._anomalies = list(snapshot.anomalies)
        self._selected_anom_row = -1
        self._refresh_anomaly_table()

        self._apply_catalog_path(
            snapshot.catalog_path, notify=notify_catalog_missing
        )

        self._on_zero_motion_toggled(self.chk_zero_motion.isChecked())
        self._on_attitude_changed()
        self._on_photometry_changed()
        self._mark_preview_dirty()

    def _reset_default_parameters(self) -> None:
        self._apply_parameter_snapshot(default_parameter_snapshot())

    def _last_preset_dir(self) -> Path:
        if self._settings is not None:
            last = self._settings.value("presets/last_dir", "")
            if last:
                return Path(str(last)).expanduser()
        return default_presets_dir()

    def _remember_preset_dir(self, path: str | Path) -> None:
        if self._settings is not None:
            self._settings.setValue("presets/last_dir", str(Path(path).expanduser().parent))
            self._settings.sync()

    def _on_save_preset(self) -> None:
        start = self._last_preset_dir()
        try:
            start.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存参数预设",
            str(start / "参数预设.json"),
            "JSON Files (*.json)",
        )
        if not path:
            return
        try:
            saved = save_preset(path, self._capture_parameter_snapshot())
        except Exception as exc:
            QMessageBox.critical(self, "保存参数预设失败", str(exc))
            return
        self._remember_preset_dir(saved)
        self._show_status_message(f"已保存参数预设: {saved}")

    def _on_load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "加载参数预设",
            str(self._last_preset_dir()),
            "JSON Files (*.json)",
        )
        if not path:
            return
        try:
            snapshot = load_preset(path)
        except Exception as exc:
            QMessageBox.critical(self, "加载参数预设失败", str(exc))
            return
        self._apply_parameter_snapshot(
            snapshot, notify_catalog_missing=True
        )
        self._remember_preset_dir(path)
        name = snapshot.name or Path(path).stem
        self._show_status_message(f"已加载参数预设: {name} ({path})")

    def _on_reset_default_parameters(self) -> None:
        self._reset_default_parameters()
        self._show_status_message("已恢复默认参数")

    def _prompt_startup_choice(self) -> str | None:
        box = QMessageBox(self)
        box.setWindowTitle("启动参数")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("检测到上次使用的参数，是否继续使用？")
        btn_last = box.addButton("继续上次参数", QMessageBox.ButtonRole.AcceptRole)
        btn_default = box.addButton("恢复默认参数", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_last)
        remember = QCheckBox("记住我的选择")
        box.setCheckBox(remember)
        box.exec()

        clicked = box.clickedButton()
        if clicked is btn_last:
            choice = "last"
        elif clicked is btn_default:
            choice = "default"
        else:
            return None
        if remember.isChecked() and self._settings is not None:
            self._settings.setValue("startup/mode", choice)
            self._settings.sync()
            self._sync_startup_actions()
        return choice

    def _restore_last_parameters(self, raw: str) -> None:
        try:
            snapshot = snapshot_from_json(raw)
        except ValueError as exc:
            self._show_status_message(f"无法恢复上次参数: {exc}")
            return
        if snapshot.catalog_path is None and self._settings is not None:
            last_catalog = self._settings.value("catalog/last_path", None)
            if last_catalog is not None:
                snapshot.catalog_path = str(last_catalog)

        requested_catalog = snapshot.catalog_path
        self._apply_parameter_snapshot(
            snapshot, notify_catalog_missing=False
        )
        if requested_catalog and self._catalog_path != requested_catalog:
            self._show_status_message(
                f"已恢复上次参数；星表不可用，已回退到内置合成星表: {requested_catalog}"
            )
        else:
            self._show_status_message("已恢复上次参数")

    def apply_startup_parameters(self) -> None:
        if self._settings is None:
            return
        raw = self._settings.value("params/last", "")
        if not raw:
            return
        mode = self._current_startup_mode()
        if mode == "default":
            return
        if mode == "last":
            self._restore_last_parameters(str(raw))
            return
        choice = self._prompt_startup_choice()
        if choice == "last":
            self._restore_last_parameters(str(raw))
        elif choice == "default":
            self._reset_default_parameters()

    def _on_generate_preview(self) -> None:
        if self._thread is not None:
            return
        try:
            cam, cfg, seed = self._collect_params()
        except ValueError as exc:
            QMessageBox.warning(self, "参数错误", str(exc))
            return
        estimate = self._estimate_resources(cfg.frames, cam.width, cam.height)
        if estimate.exceeds_warning and not self._confirm_large_render(estimate):
            self._show_status_message("已取消生成：预计内存占用过高")
            return
        self.btn_load_scene.setEnabled(False)
        self.btn_generate.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.param_tabs.setEnabled(False)
        self.param_menu.setEnabled(False)
        self._show_status_message("正在后台渲染星图序列...", timeout_ms=0)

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

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # 窗口首次显示后布局才最终生效，此时再应用一次记住的分割条尺寸。
        if self._pending_splitter_sizes is not None:
            sizes = self._pending_splitter_sizes
            self._pending_splitter_sizes = None
            self._splitter.setSizes(sizes)

    def closeEvent(self, event) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
        self._save_session_settings()
        super().closeEvent(event)

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self.btn_generate.setEnabled(True)
        self.btn_load_scene.setEnabled(True)
        self.btn_save.setEnabled(self._scene is not None)
        self.param_tabs.setEnabled(True)
        self.param_menu.setEnabled(True)

    def _on_sim_finished(self, scene: SimulatedScene) -> None:
        self._set_scene(scene)
        self._show_status_message("预览生成完成（尚未写入磁盘）")

    def _on_sim_failed(self, err: str) -> None:
        QMessageBox.critical(self, "仿真失败", err)
        self._show_status_message("仿真失败")

    def _set_scene(
        self, scene: SimulatedScene, *, saved_path: str | Path | None = None
    ) -> None:
        self._play_timer.stop()
        self.btn_play.setChecked(False)
        if self._star_inspector is not None:
            self._star_inspector.clear_scene()
        self._scene = scene
        self._scene_saved_path = Path(saved_path) if saved_path is not None else None
        self._current_frame = 0
        self.btn_save.setEnabled(True)
        self.btn_reuse_attitude.setEnabled(True)
        self.slider_frame.blockSignals(True)
        self.slider_frame.setRange(0, max(scene.num_frames - 1, 0))
        self.slider_frame.setValue(0)
        self.slider_frame.blockSignals(False)

        self.highlight_scatter.clear()
        self.lbl_cursor_status.setText(_EMPTY_CURSOR_READOUT)
        self._render_current_frame()
        self._auto_contrast()
        self._reset_view()
        self._preview_dirty = False
        self._update_preview_state_label()
        self._update_resource_estimate()

    def _auto_contrast(self) -> None:
        if self._scene is None:
            return
        img = self._scene.images[self._current_frame]
        lo, hi = np.percentile(img, [2.0, 99.8])
        if hi <= lo:
            hi = lo + 1.0
        self.hist_item.setLevels(float(lo), float(hi))

    def _reset_view(self) -> None:
        if self._scene is None:
            return
        self.plot_item.setRange(rect=self.image_item.boundingRect(), padding=0)

    def _on_frame_changed(self, idx: int) -> None:
        self._current_frame = int(idx)
        self.highlight_scatter.clear()
        self.lbl_cursor_status.setText(_EMPTY_CURSOR_READOUT)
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
        snr_name = snr_label(truth_k)
        ra, dec, roll = attitude_to_radec(self._scene.R_true[k])
        self.lbl_scene_summary.setText(
            f"当前姿态: RA={ra:.4f}°, Dec={dec:.4f}°, Roll={roll:.4f}°\n"
            f"分辨率: {self._scene.camera.width}×{self._scene.camera.height} | "
            f"数据类型: {img.dtype} | 当前帧星数: {truth_k.star_ids.shape[0]}\n"
            f"模式: {self._scene.config.photometry_mode} | {snr_name}≥6: {np.sum(truth_k.snr_peak_approx >= 6)} | {snr_name}≤2: {np.sum(truth_k.snr_peak_approx <= 2)}\n"
            f"三轴角速度: ({w_deg[0]:.3f}, {w_deg[1]:.3f}, {w_deg[2]:.3f}) deg/s"
        )

        self._render_overlays()
        self.star_table.set_truth(truth_k, frame_index=k)

    def _render_overlays(self) -> None:
        if self._scene is None:
            return
        k = self._current_frame
        truth_k = self._scene.stars_per_frame[k]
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

        if self.chk_show_anomalies.isChecked():
            aspots = []
            s_xs: list[float] = []
            s_ys: list[float] = []
            mode_colors = {
                "sensor_fixed": "#ff1744",
                "sky_locked": "#ff9100",
                "sky_drift": "#e040fb",
            }
            if k < len(self._scene.anomalies_per_frame):
                recs = self._scene.anomalies_per_frame[k]
                for r in recs:
                    if not r["on_sensor"]:
                        continue
                    x, y = float(r["xy_true_px"][0]), float(r["xy_true_px"][1])
                    color = mode_colors.get(r.get("motion_mode", ""), "#ff1744")
                    aspots.append({"pos": (x, y), "pen": pg.mkPen(color, width=1.8)})
                    if r.get("kind") == "streak":
                        half_l = 0.5 * float(r.get("length_px", 14.0))
                        ang = float(r.get("angle_rad", 0.0))
                        dx = half_l * np.cos(ang)
                        dy = half_l * np.sin(ang)
                        s_xs.extend([x - dx, x + dx, np.nan])
                        s_ys.extend([y - dy, y + dy, np.nan])
                    if self.chk_show_labels.isChecked():
                        lbl = f"A{int(r.get('anomaly_idx', 0))}:{r.get('kind', '')}"
                        txt = pg.TextItem(lbl, color=color, anchor=(0.0, 0.0))
                        txt.setPos(x + 5.0, y + 5.0)
                        self.plot_item.addItem(txt)
                        self._text_items.append(txt)
            elif self._scene.anomalies:
                for a in self._scene.anomalies:
                    if a.is_active_at(k, self._scene.num_frames):
                        aspots.append({"pos": (a.xy_ref[0], a.xy_ref[1]), "pen": pg.mkPen("#ff1744", width=1.8)})
            self.anom_scatter.setData(aspots)
            self.anom_streak_curves.setData(s_xs, s_ys, connect="finite")
        else:
            self.anom_scatter.clear()
            self.anom_streak_curves.clear()

        # Clearing a scatter or curve can leave pixels at its old location.
        self._preview_viewport.update()

    def _highlight_star(self, row: int) -> tuple[float, float] | None:
        if self._scene is None:
            return None
        truth_k = self._scene.stars_per_frame[self._current_frame]
        if not 0 <= row < truth_k.xy_true_px.shape[0]:
            return None
        x, y = map(float, truth_k.xy_true_px[row])
        self.highlight_scatter.setData(x=[x], y=[y])
        return x, y

    def _on_star_row_activated(self, row: int) -> None:
        """双击星点行：居中缩放并打开局部归一化检查窗口。"""
        position = self._highlight_star(row)
        if position is None or self._scene is None:
            return
        x, y = position

        camera = self._scene.camera
        span = min(max(48.0, min(camera.width, camera.height) * 0.15), 256.0)
        self.plot_item.setRange(
            xRange=(x - span / 2.0, x + span / 2.0),
            yRange=(y - span / 2.0, y + span / 2.0),
            padding=0,
        )

        if self._star_inspector is None:
            self._star_inspector = StarInspectorWindow(self)
        self._star_inspector.show_star(self._scene, self._current_frame, row)
        self._star_inspector.show()
        self._star_inspector.raise_()
        self._star_inspector.activateWindow()

    def _on_star_csv_exported(self, path: str) -> None:
        self._show_status_message(f"已导出星点 CSV: {path}")

    def eventFilter(self, watched, event) -> bool:
        if watched is getattr(self, "_preview_viewport", None) and event.type() == QEvent.Type.Leave:
            self.lbl_cursor_status.setText(_EMPTY_CURSOR_READOUT)
        return super().eventFilter(watched, event)

    def _on_mouse_moved(self, pos) -> None:
        text = _EMPTY_CURSOR_READOUT
        view = self.plot_item.vb
        if self._scene is not None and view.sceneBoundingRect().contains(pos):
            pt = view.mapSceneToView(pos)
            ix, iy = int(np.rint(pt.x())), int(np.rint(pt.y()))
            img = self._scene.images[self._current_frame]
            height, width = img.shape
            if 0 <= ix < width and 0 <= iy < height:
                text = f"x={pt.x():.2f}, y={pt.y():.2f} | DN={int(img[iy, ix])}"
        self.lbl_cursor_status.setText(text)

    def _on_mouse_clicked(self, event) -> None:
        if not self.btn_pick_anom.isChecked() or event.button() != Qt.MouseButton.LeftButton:
            return
        scene_pos = event.scenePos()
        if not self.plot_item.vb.sceneBoundingRect().contains(scene_pos):
            return
        pt = self.plot_item.vb.mapSceneToView(scene_pos)
        w = self._scene.camera.width if self._scene is not None else int(self.spin_width.value())
        h = self._scene.camera.height if self._scene is not None else int(self.spin_height.value())
        px = float(np.clip(pt.x(), 0.0, max(w - 1, 0)))
        py = float(np.clip(pt.y(), 0.0, max(h - 1, 0)))
        self.spin_anom_x.setValue(px)
        self.spin_anom_y.setValue(py)
        self.btn_pick_anom.setChecked(False)
        self.statusBar().showMessage(f"已拾取异常坐标: ({px:.1f}, {py:.1f})")
        event.accept()

    def _on_save_scene(self) -> None:
        scene = self._scene
        if scene is None:
            return
        if not self._confirm_save_stale_preview():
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
            self._scene_saved_path = Path(saved)
            self._update_scene_status()
            self._show_status_message(f"已保存场景至: {saved}")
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
            self._anomalies = list(scene.anomalies)
            self._selected_anom_row = -1
            self._refresh_anomaly_table()
            self._set_scene(scene, saved_path=scene_dir)
            self._show_status_message(f"已加载场景: {scene_dir}")
        except Exception as exc:
            QMessageBox.critical(self, "读取场景失败", str(exc))
