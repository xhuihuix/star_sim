"""左侧参数 Tab、固定操作栏与预览过期提示的离屏测试。"""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QScrollArea,
    QTabWidget,
)

from star_sim import CameraModel, FrameStarTruth, SimConfig, SimulatedScene
from star_sim.gui import main_window


def _dummy_scene(num_frames: int = 2) -> SimulatedScene:
    empty = FrameStarTruth(
        star_ids=np.empty(0, dtype=np.int64),
        mags=np.empty(0, dtype=np.float64),
        flux_dn=np.empty(0, dtype=np.float64),
        xy_true_px=np.empty((0, 2), dtype=np.float64),
        snr_peak_approx=np.empty(0, dtype=np.float64),
        snr_matched_approx=np.empty(0, dtype=np.float64),
    )
    rotations = np.repeat(np.eye(3)[None, :, :], num_frames, axis=0)
    return SimulatedScene(
        images=np.zeros((num_frames, 8, 8), dtype=np.uint16),
        times_s=np.arange(num_frames, dtype=np.float64) * 0.4,
        rel_rotations=rotations,
        camera=CameraModel.pinhole(width=8, height=8),
        config=SimConfig(frames=num_frames),
        seed=7,
        R_true=rotations,
        omega_cam_rad_s=np.zeros(3),
        stars_per_frame=[empty] * num_frames,
        anomalies=[],
    )


def _window() -> main_window.StarSimMainWindow:
    QApplication.instance() or QApplication([])
    return main_window.StarSimMainWindow()


def test_left_panel_tabs_keep_parameter_widgets() -> None:
    window = _window()
    try:
        tabs = window.findChild(QTabWidget, "param_tabs")
        assert tabs is window.param_tabs
        assert [tabs.tabText(i) for i in range(tabs.count())] == [
            "基础",
            "运动与姿态",
            "光度噪声",
            "异常注入",
        ]
        assert all(isinstance(tabs.widget(i), QScrollArea) for i in range(tabs.count()))

        def on_tab(index: int, widget) -> bool:
            return tabs.widget(index).isAncestorOf(widget)

        assert on_tab(0, window.spin_width)
        assert on_tab(0, window.spin_psf)
        assert not on_tab(1, window.spin_width)
        assert on_tab(1, window.spin_frames)
        assert on_tab(1, window.spin_ra)
        assert on_tab(2, window.spin_flux0)
        assert on_tab(2, window.btn_flux75)
        assert on_tab(3, window.cmb_anom_kind)
        assert on_tab(3, window.lbl_anom_count)

        required = (
            "spin_ra",
            "spin_flux0",
            "lbl_mag0_snr",
            "btn_flux75",
            "btn_generate",
            "btn_save",
            "btn_load_scene",
            "_thread",
            "_scene",
            "_catalog",
            "_set_scene",
        )
        for name in required:
            assert hasattr(window, name)
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_action_buttons_are_outside_scroll_areas_and_visible() -> None:
    window = _window()
    try:
        window.show()
        QApplication.instance().processEvents()
        for button in (window.btn_generate, window.btn_save, window.btn_load_scene):
            assert button.isVisible()
            assert not window.param_tabs.isAncestorOf(button)
            parent = button.parentWidget()
            while parent is not None:
                assert not isinstance(parent, QScrollArea)
                parent = parent.parentWidget()
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_every_parameter_control_has_a_tooltip() -> None:
    window = _window()
    try:
        controls = [
            *window.param_tabs.findChildren(QAbstractSpinBox),
            *window.param_tabs.findChildren(QComboBox),
            *window.param_tabs.findChildren(QCheckBox),
        ]
        assert controls
        for control in controls:
            assert control.toolTip().strip(), control.objectName() or type(control).__name__
        assert "不是检测极限" in window.spin_mag_limit.toolTip()
        assert "不是物理光度" in window.cmb_photometry.toolTip()
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_parameter_change_marks_preview_stale_and_set_scene_clears_it() -> None:
    window = _window()
    try:
        assert window._preview_dirty is False
        assert window.lbl_preview_state.text() == "尚未生成预览"

        window._set_scene(_dummy_scene())
        assert window._preview_dirty is False
        assert window.lbl_preview_state.text() == "预览与当前参数一致"

        window.spin_frames.setValue(11)
        assert window._preview_dirty is True
        assert window.lbl_preview_state.text() == "参数已修改，预览已过期，请重新生成"
        assert "#ef6c00" in window.lbl_preview_state.styleSheet()

        window._set_scene(_dummy_scene(num_frames=1))
        assert window._preview_dirty is False
        assert window.lbl_preview_state.text() == "预览与当前参数一致"
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_rendering_disables_parameter_tabs_and_save() -> None:
    window = _window()
    try:
        window._set_scene(_dummy_scene())
        assert window.btn_save.isEnabled()

        window.spin_frames.setValue(1)
        window.btn_generate.click()
        assert not window.param_tabs.isEnabled()
        assert not window.param_menu.isEnabled()
        assert not window.btn_generate.isEnabled()
        assert not window.btn_load_scene.isEnabled()
        assert not window.btn_save.isEnabled()

        deadline = time.monotonic() + 10
        while window._thread is not None and time.monotonic() < deadline:
            QApplication.instance().processEvents()
            time.sleep(0.005)

        assert window._thread is None
        assert window.param_tabs.isEnabled()
        assert window.param_menu.isEnabled()
        assert window.btn_generate.isEnabled()
        assert window.btn_load_scene.isEnabled()
        assert window.btn_save.isEnabled()
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_display_toggles_do_not_mark_preview_stale() -> None:
    window = _window()
    try:
        window._set_scene(_dummy_scene())
        window.chk_show_stars.setChecked(not window.chk_show_stars.isChecked())
        window.chk_show_labels.setChecked(not window.chk_show_labels.isChecked())
        assert window._preview_dirty is False
        assert window.lbl_preview_state.text() == "预览与当前参数一致"
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_catalog_and_anomaly_actions_mark_preview_stale() -> None:
    window = _window()
    try:
        window._set_scene(_dummy_scene())
        window._on_reset_synthetic_catalog()
        assert window._preview_dirty is True

        window._set_scene(_dummy_scene())
        window._on_add_anomaly()
        assert window._preview_dirty is True
        assert window.lbl_anom_count.text() == "当前异常数: 1"

        window._set_scene(_dummy_scene())
        window._on_clear_anomalies()
        assert window._preview_dirty is True
        assert window.lbl_anom_count.text() == "当前异常数: 0"
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_stale_preview_requires_confirmation_before_saving(monkeypatch) -> None:
    window = _window()
    try:
        window._set_scene(_dummy_scene())
        window.spin_frames.setValue(11)
        assert window._preview_dirty is True

        def slow_down_dialog(*args, **kwargs):  # pragma: no cover - should not open
            raise AssertionError("过期预览未经确认就打开了保存对话框")

        monkeypatch.setattr(main_window, "SaveSceneDialog", slow_down_dialog)
        monkeypatch.setattr(
            window,
            "_confirm_save_stale_preview",
            lambda: False,
        )
        window._on_save_scene()
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_confirm_dialog_defaults_to_no(monkeypatch) -> None:
    window = _window()
    try:
        window._set_scene(_dummy_scene())
        window.spin_frames.setValue(11)
        captured = {}

        def fake_exec(box):
            captured["buttons"] = box.standardButtons()
            captured["default"] = box.defaultButton()
            return main_window.QMessageBox.StandardButton.No

        monkeypatch.setattr(main_window.QMessageBox, "exec", fake_exec)
        assert window._confirm_save_stale_preview() is False
        assert captured["default"] is not None
        assert captured["default"].text().replace("&", "") in {"No", "否"}
        assert captured["buttons"] & main_window.QMessageBox.StandardButton.Yes
        assert captured["buttons"] & main_window.QMessageBox.StandardButton.No
    finally:
        window.close()
        QApplication.instance().processEvents()
