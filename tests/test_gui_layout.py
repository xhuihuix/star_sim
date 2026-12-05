"""左侧参数 Tab、固定操作栏与预览过期提示的离屏测试。"""

import os
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QMessageBox,
    QScrollArea,
    QTabWidget,
)

from star_sim import AnomalySpec, CameraModel, FrameStarTruth, SimConfig, SimulatedScene
from star_sim.gui import main_window


def _dummy_scene(num_frames: int = 2, size: int = 8) -> SimulatedScene:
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
        images=np.zeros((num_frames, size, size), dtype=np.uint16),
        times_s=np.arange(num_frames, dtype=np.float64) * 0.4,
        rel_rotations=rotations,
        camera=CameraModel.pinhole(width=size, height=size),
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
        assert all(isinstance(tabs.widget(i), QScrollArea) for i in range(3))
        assert tabs.widget(3) is window.anom_pages
        assert window.anom_pages.currentWidget() is window.anom_list_page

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


def test_catalog_and_anomaly_actions_mark_preview_stale(monkeypatch) -> None:
    window = _window()
    try:
        window._set_scene(_dummy_scene())
        window._on_reset_synthetic_catalog()
        assert window._preview_dirty is True

        window._set_scene(_dummy_scene())
        window.btn_new_anom.click()
        window.btn_submit_anom.click()
        assert window._preview_dirty is True
        assert window.lbl_anom_count.text() == "异常 1 项，已启用 1 项"

        window._set_scene(_dummy_scene())
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
        window.btn_clear_anomalies.click()
        assert len(window._anomalies) == 1
        assert not window._preview_dirty
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
        window.btn_clear_anomalies.click()
        assert window._preview_dirty is True
        assert window.lbl_anom_count.text() == "异常 0 项，已启用 0 项"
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


def test_anomaly_list_and_editor_fit_narrow_left_panel() -> None:
    window = _window()
    app = QApplication.instance()
    try:
        window.resize(1100, 590)
        window.show()
        window.param_tabs.setCurrentWidget(window.anom_pages)
        window._anomalies = [
            AnomalySpec(
                kind="streak", frame=123, duration_frames=50,
                motion_mode="sky_drift", z_snr=123.4,
            )
        ]
        window.spin_frames.setValue(200)
        window._refresh_anomaly_list()
        app.processEvents()

        assert window._splitter.sizes()[0] == 340
        assert window.anom_list.horizontalScrollBar().maximum() == 0
        item = window.anom_list.item(0)
        card = window.anom_list.itemWidget(item)
        summary = card.findChild(QLabel, "anomaly_summary")
        assert summary.text() == "第 123–172 帧 · 相对星空自主运动 · SNR 123.4"
        assert summary.wordWrap()
        assert summary.height() >= summary.heightForWidth(summary.width())
        point = window.anom_list.visualItemRect(item).center()
        QTest.mouseClick(window.anom_list.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert window.anom_pages.currentWidget() is window.anom_list_page
        QTest.mouseDClick(window.anom_list.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert window.anom_pages.currentWidget() is window.anom_editor_page
        app.processEvents()
        assert window.anom_editor_scroll.horizontalScrollBar().maximum() == 0
        scroll = window.anom_editor_scroll.verticalScrollBar()
        assert scroll.maximum() > 0
        scroll.setValue(scroll.maximum())
        assert window.spin_anom_angle_deg.isVisible()
        assert window.btn_submit_anom.isVisible()
        assert not window.anom_editor_scroll.isAncestorOf(window.btn_submit_anom)
        assert window.btn_cancel_anom.isVisible()
    finally:
        window.close()
        app.processEvents()


def test_anomaly_draft_validation_defaults_and_commit(monkeypatch) -> None:
    window = _window()
    try:
        window._set_scene(_dummy_scene())
        window.btn_new_anom.click()
        window.spin_anom_frame.setValue(window.spin_frames.value())
        window.spin_anom_x.setValue(window.spin_width.value())
        window.btn_submit_anom.click()
        assert window.lbl_anom_frame_error.text()
        assert window.lbl_anom_xy_error.text()
        assert not window._anomalies
        assert not window._preview_dirty

        messages = []
        monkeypatch.setattr(QMessageBox, "information", lambda *_args: messages.append(_args[2]))
        window.btn_generate.click()
        assert messages and "提交或取消" in messages[0]
        assert window._thread is None
        window.btn_cancel_anom.click()
        assert not window._anomalies and not window._preview_dirty

        for kind, default_motion, to_end in (
            ("transient", "sensor_fixed", False),
            ("streak", "sensor_fixed", False),
            ("star", "sky_locked", True),
        ):
            window.btn_new_anom.click()
            window.cmb_anom_kind.setCurrentIndex(window.cmb_anom_kind.findData(kind))
            assert window.cmb_anom_motion.currentData() == default_motion
            assert window.chk_anom_to_end.isChecked() == to_end
            assert window.anom_form.isRowVisible(window.spin_anom_psf_scale) == (kind != "streak")
            assert window.anom_form.isRowVisible(window.spin_anom_length) == (kind == "streak")
            if kind == "streak":
                window.cmb_anom_motion.setCurrentIndex(window.cmb_anom_motion.findData("sky_drift"))
                assert window.anom_form.isRowVisible(window.w_anom_vel)
            window.btn_submit_anom.click()
            assert window._anomalies[-1].kind == kind

        assert [a.motion_mode for a in window._anomalies] == ["sensor_fixed", "sky_drift", "sky_locked"]
        assert [a.duration_frames for a in window._anomalies] == [1, 1, 0]
        assert window.anom_list.currentRow() == 2
        window._set_scene(_dummy_scene())
        toggle = window.anom_list.itemWidget(window.anom_list.item(2)).findChild(QCheckBox)
        toggle.click()
        assert not window._anomalies[2].enabled
        assert window.lbl_anom_count.text() == "异常 3 项，已启用 2 项"
        assert window._preview_dirty
        window._set_scene(_dummy_scene())
        window.btn_del_anom.click()
        assert window.anom_list.currentRow() == 1
        assert window._preview_dirty
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_edit_legacy_anomaly_preserves_untouched_values() -> None:
    window = _window()
    try:
        legacy = AnomalySpec(
            kind="star", frame=4, xy_ref=(11.234, 17.654), angle_rad=0.123456,
            psf_scale=1.2345, enabled=False,
        )
        window._anomalies = [legacy]
        window._refresh_anomaly_list()
        window.anom_list.setCurrentRow(0)
        window._set_scene(_dummy_scene())

        window.btn_edit_anom.click()
        assert window.spin_anom_frame.value() == 0
        assert window.chk_anom_to_end.isChecked()
        window.btn_submit_anom.click()
        assert window._anomalies[0] == legacy
        assert not window._preview_dirty

        window.btn_edit_anom.click()
        window.spin_anom_y.setValue(18.0)
        window.btn_cancel_anom.click()
        assert window._anomalies[0] == legacy
        assert not window._preview_dirty
        assert window.anom_list.currentRow() == 0

        window.btn_edit_anom.click()
        window.spin_anom_y.setValue(18.0)
        window.btn_submit_anom.click()
        assert window._anomalies[0] == replace(legacy, xy_ref=(11.234, 18.0))
        assert window._preview_dirty

        window.btn_edit_anom.click()
        window.cmb_anom_kind.setCurrentIndex(window.cmb_anom_kind.findData("streak"))
        assert window.chk_anom_to_end.isChecked()
        assert window.cmb_anom_motion.currentData() == "sky_locked"
        window.btn_submit_anom.click()
        updated = window._anomalies[0]
        assert updated.effective_motion_mode() == "sky_locked"
        assert updated.frame == 0
        assert updated.duration_frames == 0
        assert not updated.enabled
        assert updated.angle_rad == legacy.angle_rad
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_anomaly_canvas_picker_uses_current_frame_and_image_bounds() -> None:
    class CanvasClick:
        def __init__(self, x, y):
            self.position = window.plot_item.vb.mapViewToScene(QPointF(x, y))
            self.accepted = False

        def button(self):
            return Qt.MouseButton.LeftButton

        def scenePos(self):
            return self.position

        def accept(self):
            self.accepted = True

    window = _window()
    app = QApplication.instance()
    try:
        window.show()
        window.param_tabs.setCurrentWidget(window.anom_pages)
        window.spin_width.setValue(64)
        window.spin_height.setValue(64)
        window.spin_frames.setValue(3)
        window.btn_new_anom.click()
        assert not window.btn_pick_anom.isEnabled()

        window._set_scene(_dummy_scene(3, size=64))
        window.slider_frame.setValue(2)
        window.plot_item.vb.setRange(xRange=(-15, 70), yRange=(-15, 70), padding=0)
        app.processEvents()
        window.btn_play.click()
        assert window._play_timer.isActive()
        window.btn_pick_anom.click()
        assert not window._play_timer.isActive()

        outside = CanvasClick(-3, 12)
        assert window.plot_item.vb.sceneBoundingRect().contains(outside.scenePos())
        window._on_mouse_clicked(outside)
        assert not outside.accepted and window.btn_pick_anom.isChecked()
        QTest.keyClick(window, Qt.Key.Key_Escape)
        assert not window.btn_pick_anom.isChecked()

        window.btn_pick_anom.click()
        inside = CanvasClick(13.25, 24.5)
        window._on_mouse_clicked(inside)
        assert inside.accepted and not window.btn_pick_anom.isChecked()
        assert window.spin_anom_frame.value() == 2
        assert window.spin_anom_x.value() == pytest.approx(13.25, abs=0.06)
        assert window.spin_anom_y.value() == pytest.approx(24.5)
        assert not window._preview_dirty
        window.btn_submit_anom.click()
        assert window._anomalies[0].frame == 2

        window.btn_edit_anom.click()
        assert window.btn_pick_anom.isEnabled()
        assert "旧预览" in window.lbl_anom_pick_hint.text()
        window.spin_frames.setValue(2)
        assert not window.btn_pick_anom.isEnabled()
        window.slider_frame.setValue(1)
        assert window.btn_pick_anom.isEnabled()
        window.spin_width.setValue(65)
        assert not window.btn_pick_anom.isEnabled()
    finally:
        window.close()
        app.processEvents()
