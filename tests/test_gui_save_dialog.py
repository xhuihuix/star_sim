"""自定义保存对话框的离屏测试。"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDialog

from star_sim import CameraModel, SimConfig, SimulatedScene
from star_sim.gui.save_dialog import (
    SaveSceneDialog,
    default_output_root,
    make_default_scene_name,
    validate_scene_name,
)


def _dummy_scene() -> SimulatedScene:
    return SimulatedScene(
        images=np.zeros((2, 8, 8), dtype=np.uint16),
        times_s=np.array([0.0, 1.0]),
        rel_rotations=np.stack([np.eye(3), np.eye(3)]),
        camera=CameraModel.pinhole(width=8, height=8),
        config=SimConfig(frames=2),
        seed=7,
        R_true=np.stack([np.eye(3), np.eye(3)]),
        omega_cam_rad_s=np.zeros(3),
        stars_per_frame=[],
        anomalies=[],
    )


def test_default_output_root_ends_with_outputs() -> None:
    assert default_output_root().name == "outputs"
    assert make_default_scene_name(2026).startswith("scene_")
    assert make_default_scene_name(2026).endswith("_s2026")


def test_validate_scene_name() -> None:
    assert validate_scene_name("scene_0001") is None
    assert validate_scene_name("") is not None
    assert validate_scene_name("bad/name") is not None
    assert validate_scene_name("CON") is not None
    assert validate_scene_name("trailing.") is not None


def test_dialog_returns_target_without_precreating_directory(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    dialog = SaveSceneDialog(
        scene=_dummy_scene(),
        default_name="scene_test",
        default_parent=tmp_path,
        settings=settings,
    )
    try:
        target = (tmp_path / "scene_test").resolve()
        assert dialog.lbl_target.text() == str(target)
        assert not target.exists()
        assert dialog.btn_save.isEnabled()

        dialog._on_save_clicked()

        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.target_dir == target
        assert not dialog.overwrite_existing
        assert Path(str(settings.value("save/last_parent_dir"))) == tmp_path.resolve()
    finally:
        dialog.close()
        app.processEvents()


@pytest.mark.parametrize(
    ("name", "hint"),
    [("../outside", "不能包含"), ("scene_test ", "不能以空格"), ("scene_test.", "不能以空格")],
)
def test_invalid_name_disables_save(tmp_path: Path, name: str, hint: str) -> None:
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    dialog = SaveSceneDialog(
        scene=_dummy_scene(),
        default_name="scene_test",
        default_parent=tmp_path,
        settings=settings,
    )
    try:
        dialog.edit_name.setText(name)
        assert not dialog.btn_save.isEnabled()
        assert dialog.lbl_target.text() == "—"
        assert hint in dialog.lbl_hint.text()
    finally:
        dialog.close()
        app.processEvents()


def test_save_uses_the_scene_shown_in_the_dialog(tmp_path, monkeypatch):
    pytest.importorskip("pyqtgraph")
    from PySide6.QtCore import QTimer
    from star_sim import load_scene
    from star_sim.gui import main_window

    app = QApplication.instance() or QApplication([])
    window = main_window.StarSimMainWindow()
    preview = _dummy_scene()
    replacement = _dummy_scene()
    replacement.seed = 99
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)

    class Dialog(SaveSceneDialog):
        def __init__(self, parent, *, scene):
            super().__init__(parent, scene=scene, default_parent=tmp_path, settings=settings)

        def exec(self):
            def finish_render_and_confirm():
                window._scene = replacement
                self.btn_save.click()

            QTimer.singleShot(0, finish_render_and_confirm)
            return super().exec()

    monkeypatch.setattr(main_window, "SaveSceneDialog", Dialog)
    monkeypatch.setattr(main_window.QMessageBox, "exec", lambda self: 0)
    try:
        window._scene = preview
        window._on_save_scene()
        saved, = tmp_path.glob("scene_*_s7")
        assert load_scene(saved).seed == 7
    finally:
        window.close()
        app.processEvents()
