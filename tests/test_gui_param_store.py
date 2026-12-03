"""参数快照、JSON 预设、QSettings 持久化与启动恢复的离屏测试。"""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from star_sim import (
    AnomalySpec,
    CameraModel,
    FrameStarTruth,
    SimConfig,
    SimulatedScene,
)
from star_sim.gui import main_window
from star_sim.gui.param_store import (
    ParameterSnapshot,
    default_parameter_snapshot,
    load_preset,
    save_preset,
    snapshot_from_json,
)
from star_sim.gui.paths import default_presets_dir


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _snapshot() -> ParameterSnapshot:
    camera = CameraModel.pinhole(
        width=320,
        height=240,
        focal_length_px=900.0,
        psf_sigma_px=1.1,
    )
    config = SimConfig(
        frames=3,
        frame_interval_s=0.8,
        omega_cam_deg_s=(1.2, -2.3, 0.4),
        zero_motion=True,
        mag_limit=7.25,
        flux_mag0_dn=5000.0,
        background_dn=800.0,
        gradient_dn_per_px=(0.1, 0.2),
        sigma0_dn=30.0,
        jitter_sigma_px=0.5,
        photometry_mode="controlled",
        bright_count=3,
        bright_peak_snr=25.0,
        weak_peak_snr_min=1.0,
        weak_peak_snr_max=2.0,
        attitude_mode="manual",
        ra_deg=120.0,
        dec_deg=30.0,
        roll_deg=-45.0,
    )
    anomalies = [
        AnomalySpec(kind="transient", xy_ref=(12.5, 34.5), z_snr=18.0, frame=1),
        AnomalySpec(
            kind="streak",
            xy_ref=(80.0, 60.0),
            z_snr=22.0,
            frame=0,
            persistent=True,
            length_px=20.0,
            angle_rad=0.3,
        ),
    ]
    return ParameterSnapshot(
        camera=camera,
        config=config,
        seed=4242,
        anomalies=anomalies,
        catalog_path="C:/catalogs/hip.mat",
        name="受控SNR",
    )


def _dummy_scene() -> SimulatedScene:
    empty = FrameStarTruth(
        star_ids=np.empty(0, dtype=np.int64),
        mags=np.empty(0, dtype=np.float64),
        flux_dn=np.empty(0, dtype=np.float64),
        xy_true_px=np.empty((0, 2), dtype=np.float64),
        snr_peak_approx=np.empty(0, dtype=np.float64),
        snr_matched_approx=np.empty(0, dtype=np.float64),
    )
    rotations = np.repeat(np.eye(3)[None, :, :], 2, axis=0)
    return SimulatedScene(
        images=np.zeros((2, 8, 8), dtype=np.uint16),
        times_s=np.array([0.0, 0.4]),
        rel_rotations=rotations,
        camera=CameraModel.pinhole(width=8, height=8),
        config=SimConfig(frames=2),
        seed=7,
        R_true=rotations,
        omega_cam_rad_s=np.zeros(3),
        stars_per_frame=[empty, empty],
        anomalies=[],
    )


def test_default_snapshot_and_presets_path() -> None:
    snapshot = default_parameter_snapshot()
    assert snapshot.seed == 2026
    assert snapshot.config.frames == 10
    assert snapshot.catalog_path == ""
    assert default_presets_dir().name == "presets"


def test_preset_roundtrip_writes_utf8_json_and_adds_suffix(tmp_path: Path) -> None:
    snapshot = _snapshot()
    saved = save_preset(tmp_path / "两亮星_512x384", snapshot)

    assert saved == tmp_path / "两亮星_512x384.json"
    text = saved.read_text(encoding="utf-8")
    assert "受控SNR" in text
    data = json.loads(text)
    assert data["schema_version"] == "1.0"
    assert data["name"] == "受控SNR"
    assert data["created_at"]
    assert data["camera"] == snapshot.camera.to_dict()
    assert data["sim_config"] == snapshot.config.to_dict()
    assert data["catalog_path"] == "C:/catalogs/hip.mat"

    loaded = load_preset(saved)
    assert loaded.camera == snapshot.camera
    assert loaded.config == snapshot.config
    assert loaded.seed == snapshot.seed
    assert loaded.anomalies == snapshot.anomalies
    assert loaded.catalog_path == snapshot.catalog_path
    assert loaded.name == snapshot.name
    assert loaded.created_at
    assert not list(tmp_path.glob(".*.tmp"))


def test_snapshot_from_dict_tolerates_missing_optional_fields() -> None:
    snapshot = ParameterSnapshot.from_dict(
        {
            "camera": CameraModel.pinhole().to_dict(),
            "sim_config": SimConfig().to_dict(),
        }
    )
    assert snapshot.seed == 2026
    assert snapshot.anomalies == []
    assert snapshot.catalog_path is None
    assert snapshot.name == ""

    with pytest.raises(ValueError, match="camera"):
        ParameterSnapshot.from_dict({"sim_config": SimConfig().to_dict()})
    with pytest.raises(ValueError, match="sim_config"):
        ParameterSnapshot.from_dict({"camera": CameraModel.pinhole().to_dict()})
    with pytest.raises(ValueError, match="camera"):
        ParameterSnapshot.from_dict(
            {
                "camera": {"width": 512},
                "sim_config": SimConfig().to_dict(),
            }
        )


def test_apply_snapshot_updates_controls_and_marks_preview_stale() -> None:
    _app()
    window = main_window.StarSimMainWindow()
    try:
        window._set_scene(_dummy_scene())
        assert window._preview_dirty is False

        snapshot = _snapshot()
        snapshot.catalog_path = ""
        window._apply_parameter_snapshot(snapshot)

        assert window.spin_width.value() == 320
        assert window.spin_height.value() == 240
        assert window.spin_focal.value() == pytest.approx(900.0)
        assert window.spin_psf.value() == pytest.approx(1.1)
        assert window.spin_frames.value() == 3
        assert window.spin_dt.value() == pytest.approx(0.8)
        assert window.spin_wx.value() == pytest.approx(1.2)
        assert window.spin_wy.value() == pytest.approx(-2.3)
        assert window.spin_wz.value() == pytest.approx(0.4)
        assert window.chk_zero_motion.isChecked()
        assert not window.spin_wx.isEnabled()
        assert window.spin_seed.value() == 4242
        assert window.cmb_attitude.currentData() == "manual"
        assert window.spin_ra.isEnabled()
        assert window.spin_ra.value() == pytest.approx(120.0)
        assert window.spin_dec.value() == pytest.approx(30.0)
        assert window.spin_roll.value() == pytest.approx(-45.0)
        assert window.spin_mag_limit.value() == pytest.approx(7.25)
        assert window.spin_flux0.value() == pytest.approx(5000.0)
        assert window.spin_bg.value() == pytest.approx(800.0)
        assert window.spin_grad_x.value() == pytest.approx(0.1)
        assert window.spin_grad_y.value() == pytest.approx(0.2)
        assert window.spin_sigma0.value() == pytest.approx(30.0)
        assert window.spin_jitter.value() == pytest.approx(0.5)
        assert window.cmb_photometry.currentData() == "controlled"
        assert not window.spin_flux0.isEnabled()
        assert window.spin_bright_count.isEnabled()
        assert window.spin_bright_count.value() == 3
        assert window.spin_bright_snr.value() == pytest.approx(25.0)
        assert window.spin_weak_min.value() == pytest.approx(1.0)
        assert window.spin_weak_max.value() == pytest.approx(2.0)
        assert window.lbl_anom_count.text() == "当前异常数: 2"
        assert window._anomalies == snapshot.anomalies
        assert window._catalog_path == ""
        assert window._preview_dirty is True
        assert window.lbl_preview_state.text() == "参数已修改，预览已过期，请重新生成"
    finally:
        window.close()
        _app().processEvents()


def test_reset_default_parameters_restores_gui_defaults() -> None:
    _app()
    window = main_window.StarSimMainWindow()
    try:
        window._set_scene(_dummy_scene())
        window._apply_parameter_snapshot(_snapshot())
        assert window.spin_frames.value() == 3

        window._reset_default_parameters()

        assert window.spin_width.value() == 512
        assert window.spin_height.value() == 384
        assert window.spin_focal.value() == pytest.approx(1400.0)
        assert window.spin_psf.value() == pytest.approx(0.70)
        assert window.spin_frames.value() == 10
        assert window.spin_dt.value() == pytest.approx(0.4)
        assert window.spin_wx.value() == pytest.approx(0.10)
        assert window.spin_wy.value() == pytest.approx(-0.05)
        assert window.spin_wz.value() == pytest.approx(0.01)
        assert window.chk_zero_motion.isChecked() is False
        assert window.spin_seed.value() == 2026
        assert window.cmb_attitude.currentData() == "random"
        assert not window.spin_ra.isEnabled()
        assert window.spin_mag_limit.value() == pytest.approx(6.5)
        assert window.spin_flux0.value() == pytest.approx(4000.0)
        assert window.spin_bg.value() == pytest.approx(1200.0)
        assert window.spin_sigma0.value() == pytest.approx(20.0)
        assert window.cmb_photometry.currentData() == "catalog"
        assert window._anomalies == []
        assert window.lbl_anom_count.text() == "当前异常数: 0"
        assert window._catalog_path == ""
        assert "内置合成星表" in window._catalog_source
    finally:
        window.close()
        _app().processEvents()


def test_missing_catalog_falls_back_to_synthetic(tmp_path: Path, monkeypatch) -> None:
    _app()
    window = main_window.StarSimMainWindow()
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window.QMessageBox,
        "warning",
        lambda _parent, _title, message: warnings.append(str(message)),
    )
    try:
        snapshot = _snapshot()
        snapshot.catalog_path = str(tmp_path / "missing.mat")
        window._apply_parameter_snapshot(snapshot, notify_catalog_missing=True)
        assert window._catalog_path == ""
        assert "内置合成星表" in window._catalog_source
        assert warnings and "不存在" in warnings[0]
    finally:
        window.close()
        _app().processEvents()


def test_catalog_path_none_keeps_current_and_mat_path_is_loaded(tmp_path: Path) -> None:
    import scipy.io

    _app()
    mat_path = tmp_path / "toy.mat"
    scipy.io.savemat(
        mat_path,
        {
            "catalog": {
                "id": np.array([11, 22], dtype=np.int64),
                "mag": np.array([1.0, 2.0], dtype=np.float64),
                "dir_icrf": np.array(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
                ),
            }
        },
    )
    window = main_window.StarSimMainWindow()
    try:
        snapshot = _snapshot()
        snapshot.catalog_path = str(mat_path)
        window._apply_parameter_snapshot(snapshot)
        assert window._catalog_path == str(mat_path)
        assert window._catalog.ids.tolist() == [11, 22]
        assert "MAT 星表" in window._catalog_source

        keep_catalog = _snapshot()
        keep_catalog.catalog_path = None
        window._apply_parameter_snapshot(keep_catalog)
        assert window._catalog_path == str(mat_path)
        assert window._catalog.ids.tolist() == [11, 22]
    finally:
        window.close()
        _app().processEvents()


def test_close_saves_settings_and_new_window_restores_ui_and_last_params(
    tmp_path: Path,
) -> None:
    app = _app()
    settings = _settings(tmp_path)
    window = main_window.StarSimMainWindow(settings=settings)
    try:
        window.show()
        app.processEvents()
        window.spin_width.setValue(300)
        window.spin_frames.setValue(5)
        window.spin_seed.setValue(99)
        window._anomalies = [AnomalySpec(kind="transient")]
        window.lbl_anom_count.setText("当前异常数: 1")
        window._splitter.setSizes([410, 690, 340])
        window.param_tabs.setCurrentIndex(2)
        saved_sizes = window._splitter.sizes()
        window.close()
    finally:
        app.processEvents()

    for key in (
        "ui/window_geometry",
        "ui/splitter_sizes",
        "ui/current_tab",
        "params/last",
        "catalog/last_path",
    ):
        assert settings.contains(key), key
    assert settings.value("catalog/last_path") == ""
    snapshot = snapshot_from_json(str(settings.value("params/last")))
    assert snapshot.config.frames == 5
    assert snapshot.seed == 99
    assert snapshot.camera.width == 300
    assert len(snapshot.anomalies) == 1

    restored = main_window.StarSimMainWindow(settings=settings)
    try:
        # 离屏窗口的可用宽度会限制几何尺寸，因此验证保存值已被读取并交给 splitter；
        # 显示后只要求得到三个有效分区，不要求与保存像素完全一致。
        assert restored._pending_splitter_sizes == saved_sizes
        restored.show()
        app.processEvents()
        assert restored.param_tabs.currentIndex() == 2
        assert len(restored._splitter.sizes()) == 3
        assert all(size > 0 for size in restored._splitter.sizes())
    finally:
        restored.close()
        app.processEvents()


def test_startup_last_and_default_modes(tmp_path: Path) -> None:
    app = _app()
    settings = _settings(tmp_path)
    first = main_window.StarSimMainWindow(settings=settings)
    first.spin_frames.setValue(4)
    first.spin_seed.setValue(321)
    first.close()
    app.processEvents()

    settings.setValue("startup/mode", "last")
    settings.sync()
    last = main_window.StarSimMainWindow(settings=settings)
    try:
        last.apply_startup_parameters()
        assert last.spin_frames.value() == 4
        assert last.spin_seed.value() == 321
    finally:
        last.close()
        app.processEvents()

    settings.setValue("startup/mode", "default")
    settings.sync()
    default = main_window.StarSimMainWindow(settings=settings)
    try:
        default.apply_startup_parameters()
        assert default.spin_frames.value() == 10
        assert default.spin_seed.value() == 2026
    finally:
        default.close()
        app.processEvents()


def test_startup_ask_branch_can_be_monkeypatched(tmp_path: Path, monkeypatch) -> None:
    app = _app()
    settings = _settings(tmp_path)
    first = main_window.StarSimMainWindow(settings=settings)
    first.spin_frames.setValue(6)
    first.spin_seed.setValue(654)
    first.close()
    app.processEvents()

    settings.setValue("startup/mode", "ask")
    settings.sync()

    choose_last = main_window.StarSimMainWindow(settings=settings)
    monkeypatch.setattr(choose_last, "_prompt_startup_choice", lambda: "last")
    try:
        choose_last.apply_startup_parameters()
        assert choose_last.spin_frames.value() == 6
        assert choose_last.spin_seed.value() == 654
    finally:
        choose_last.close()
        app.processEvents()

    choose_default = main_window.StarSimMainWindow(settings=settings)
    monkeypatch.setattr(choose_default, "_prompt_startup_choice", lambda: "default")
    try:
        choose_default.apply_startup_parameters()
        assert choose_default.spin_frames.value() == 10
        assert choose_default.spin_seed.value() == 2026
    finally:
        choose_default.close()
        app.processEvents()


def test_preset_menu_actions_save_and_load(tmp_path: Path, monkeypatch) -> None:
    app = _app()
    settings = _settings(tmp_path)
    window = main_window.StarSimMainWindow(settings=settings)
    target = tmp_path / "presets" / "受控SNR.json"
    try:
        window.spin_frames.setValue(3)
        window.spin_seed.setValue(777)
        window.cmb_photometry.setCurrentIndex(
            window.cmb_photometry.findData("controlled")
        )
        window.spin_bright_count.setValue(4)

        monkeypatch.setattr(
            main_window.QFileDialog,
            "getSaveFileName",
            lambda *args, **kwargs: (str(target), "JSON Files (*.json)"),
        )
        window._on_save_preset()
        assert target.is_file()
        assert settings.value("presets/last_dir") == str(target.parent)

        window._reset_default_parameters()
        assert window.spin_frames.value() == 10

        monkeypatch.setattr(
            main_window.QFileDialog,
            "getOpenFileName",
            lambda *args, **kwargs: (str(target), "JSON Files (*.json)"),
        )
        window._on_load_preset()
        assert window.spin_frames.value() == 3
        assert window.spin_seed.value() == 777
        assert window.cmb_photometry.currentData() == "controlled"
        assert window.spin_bright_count.value() == 4
        assert "已加载参数预设" in window.statusBar().currentMessage()
    finally:
        window.close()
        app.processEvents()


def test_set_startup_mode_persists_and_updates_actions(tmp_path: Path) -> None:
    _app()
    settings = _settings(tmp_path)
    window = main_window.StarSimMainWindow(settings=settings)
    try:
        window._set_startup_mode("last")
        assert settings.value("startup/mode") == "last"
        assert window._startup_actions["last"].isChecked()
        window._set_startup_mode("default")
        assert settings.value("startup/mode") == "default"
        assert window._startup_actions["default"].isChecked()
        with pytest.raises(ValueError):
            window._set_startup_mode("invalid")
    finally:
        window.close()
        _app().processEvents()
