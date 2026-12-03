"""状态栏、星点表、局部检查与资源估算的离屏测试。"""

import os
from dataclasses import replace
from weakref import ref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from star_sim import CameraModel, FrameStarTruth, SimConfig, SimulatedScene
from star_sim.gui.main_window import StarSimMainWindow
from star_sim.gui.resource_estimate import (
    MEMORY_WARNING_BYTES,
    estimate_scene_resources,
)
from star_sim.gui.star_table import StarTableWidget


def _truth() -> FrameStarTruth:
    return FrameStarTruth(
        star_ids=np.array([10, 2, 30], dtype=np.int64),
        mags=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        flux_dn=np.array([1000.0, 500.0, 100.0], dtype=np.float64),
        xy_true_px=np.array([[2.0, 3.0], [8.0, 9.0], [32.0, 32.0]], dtype=np.float64),
        snr_peak_approx=np.array([15.0, 8.0, 3.0], dtype=np.float64),
        snr_matched_approx=np.array([20.0, 10.0, 4.0], dtype=np.float64),
    )


def _scene(num_frames: int = 2, *, size: int = 16) -> SimulatedScene:
    rotations = np.repeat(np.eye(3)[None, :, :], num_frames, axis=0)
    images = np.zeros((num_frames, size, size), dtype=np.uint16)
    images[:, 3, 2] = 100
    images[:, 9, 8] = 60
    if size > 32:
        images[:, 32, 32] = 80
    return SimulatedScene(
        images=images,
        times_s=np.arange(num_frames, dtype=np.float64) * 0.4,
        rel_rotations=rotations,
        camera=CameraModel.pinhole(width=size, height=size),
        config=SimConfig(frames=num_frames),
        seed=7,
        R_true=rotations,
        omega_cam_rad_s=np.zeros(3),
        stars_per_frame=[_truth()] * num_frames,
        anomalies=[],
    )


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _window() -> StarSimMainWindow:
    _app()
    return StarSimMainWindow()


def test_resource_estimate_reports_output_and_peak() -> None:
    estimate = estimate_scene_resources(10, 512, 384)
    assert estimate.total_pixels == 10 * 512 * 384
    assert estimate.output_bytes == estimate.total_pixels * 2
    assert estimate.peak_memory_bytes == estimate.output_bytes + estimate.pixels_per_frame * 16
    assert not estimate.exceeds_warning

    previous_frame_bytes = 4096 * 4096 * 2
    assert not estimate_scene_resources(119, 4096, 4096).exceeds_warning
    huge = estimate_scene_resources(119, 4096, 4096, retained_image_bytes=previous_frame_bytes)
    assert huge.exceeds_warning
    assert huge.peak_memory_bytes == MEMORY_WARNING_BYTES


def test_status_bar_separates_scene_and_cursor_and_marks_unsaved_changes() -> None:
    window = _window()
    try:
        window.show()
        assert window.lbl_scene_status.text() == "当前场景: 未生成"
        assert window.lbl_cursor_status.text() == "x=—, y=— | DN=—"

        window._set_scene(_scene())
        assert window.lbl_scene_status.text() == "当前场景: 未保存"
        assert not window.lbl_scene_dirty.isHidden()
        assert window.lbl_cursor_status.text() == "x=—, y=— | DN=—"

        window._set_scene(_scene(), saved_path="outputs/scene_0001")
        assert "已保存到" in window.lbl_scene_status.text()
        assert "outputs/scene_0001" in window.lbl_scene_status.text()
        assert window.lbl_scene_dirty.isHidden()

        window.spin_frames.setValue(3)
        assert not window.lbl_scene_dirty.isHidden()
        assert window.lbl_scene_dirty.text() == "未保存更改"

        # 临时消息不会覆盖左右两侧的固定状态。
        message = "已保存场景至: outputs/scene_0001"
        window._show_status_message(message)
        QApplication.instance().processEvents()
        assert window.lbl_scene_status.isVisible()
        assert window.lbl_scene_dirty.isVisible()
        assert window.lbl_cursor_status.isVisible()
        assert window.lbl_status_message.text() == message
        assert window.lbl_scene_dirty.geometry().right() < window.lbl_status_message.geometry().left()
        assert window.lbl_status_message.geometry().right() < window.lbl_cursor_status.geometry().left()
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_mouse_readout_updates_cursor_label_only() -> None:
    window = _window()
    try:
        window._set_scene(_scene(), saved_path="outputs/scene_0001")
        window.show()
        QApplication.instance().processEvents()
        position = window.plot_item.vb.mapViewToScene(QPointF(2.0, 3.0))
        assert window.plot_item.sceneBoundingRect().contains(position)
        window._on_mouse_moved(position)
        assert window.lbl_cursor_status.text() == "x=2.00, y=3.00 | DN=100"
        assert "已保存到" in window.lbl_scene_status.text()

        window._on_mouse_moved(QPointF(-100, -100))
        assert window.lbl_cursor_status.text() == "x=—, y=— | DN=—"
        window._on_mouse_moved(position)
        window.slider_frame.setValue(1)
        assert window.lbl_cursor_status.text() == "x=—, y=— | DN=—"
        window._on_mouse_moved(position)
        window._set_scene(_scene())
        assert window.lbl_cursor_status.text() == "x=—, y=— | DN=—"
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_resource_estimate_label_tracks_parameters() -> None:
    window = _window()
    try:
        window.spin_frames.setValue(5)
        window.spin_width.setValue(1024)
        window.spin_height.setValue(1024)
        text = window.lbl_resource_estimate.text()
        assert "预计 5 帧 × 1024×1024" in text
        assert "内存峰值" in text

        window.spin_frames.setValue(200)
        window.spin_width.setValue(4096)
        window.spin_height.setValue(4096)
        assert "#c62828" in window.lbl_resource_estimate.styleSheet()
        assert "生成前会确认" in window.lbl_resource_estimate.text()
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_large_render_can_be_cancelled_before_starting_thread(monkeypatch) -> None:
    window = _window()
    try:
        window.spin_frames.setValue(200)
        window.spin_width.setValue(4096)
        window.spin_height.setValue(4096)
        monkeypatch.setattr(window, "_confirm_large_render", lambda _estimate: False)
        window.btn_generate.click()
        assert window._thread is None
        assert window.btn_generate.isEnabled()
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_star_table_sorts_filters_and_exports_current_view(tmp_path) -> None:
    _app()
    table = StarTableWidget()
    try:
        table.set_truth(_truth(), frame_index=0)
        assert table.proxy.rowCount() == 3

        table.table.sortByColumn(1, Qt.SortOrder.AscendingOrder)
        assert table.proxy.index(0, 0).data() == "10"

        table.filter_edit.setText("30")
        assert table.proxy.rowCount() == 1
        assert table.lbl_count.text() == "1 / 3 颗"

        target = tmp_path / "stars.csv"
        table.export_csv(target)
        lines = target.read_text(encoding="utf-8").splitlines()
        assert lines[0] == (
            "star_id,mag,x_px,y_px,snr_peak_or_legacy_l2,snr_matched"
        )
        assert len(lines) == 2
        assert lines[1].startswith("30,")
    finally:
        table.close()
        QApplication.instance().processEvents()


def test_star_double_click_zooms_and_opens_local_inspector() -> None:
    window = _window()
    try:
        scene = _scene(size=64)
        scene.stars_per_frame[0] = replace(scene.stars_per_frame[0], snr_matched_approx=None)
        old_scene = ref(scene)
        window._set_scene(scene)
        del scene
        window._on_star_row_activated(2)
        x, y = 32.0, 32.0
        x_range, y_range = window.plot_item.viewRange()
        assert x_range[0] < x < x_range[1]
        assert y_range[0] < y < y_range[1]
        assert window._star_inspector is not None
        assert window._star_inspector.target_xy == (x, y)
        assert window._star_inspector.spin_half_width.value() == 10
        assert window._star_inspector.lbl_window_size.text() == "21×21 px"
        assert "旧 L2 SNR=3.00" in window._star_inspector.lbl_info.text()

        window._star_inspector.spin_half_width.setValue(8)
        assert window._star_inspector.lbl_window_size.text() == "17×17 px"
        assert window._star_inspector.image_item.boundingRect().width() == 17

        window._reset_view()
        x_range, y_range = window.plot_item.viewRange()
        assert x_range[0] <= 0.5
        assert x_range[1] >= 64 - 1e-9
        assert y_range[1] >= 64 - 1e-9

        window._set_scene(_scene())
        assert not window._star_inspector.isVisible()
        assert old_scene() is None
    finally:
        window.close()
        QApplication.instance().processEvents()


def test_star_table_sorts_and_exports_int64_ids_exactly(tmp_path) -> None:
    _app()
    table = StarTableWidget()
    high_id = 2**53
    table.set_truth(replace(_truth(), star_ids=np.array([high_id + 1, high_id, 3], dtype=np.int64)))
    table.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)

    path = table.export_csv(tmp_path / "sorted.csv")
    ids = [int(line.split(",", 1)[0]) for line in path.read_text(encoding="utf-8").splitlines()[1:]]
    assert ids == [3, high_id, high_id + 1]
