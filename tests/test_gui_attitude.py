"""Optional offscreen Qt smoke test."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
import numpy as np
from PySide6.QtWidgets import QApplication

from star_sim import attitude_from_radec, simulate_starfield
from star_sim.gui.main_window import StarSimMainWindow


def test_attitude_controls():
    app = QApplication.instance() or QApplication([])
    w = StarSimMainWindow()
    try:
        assert not w.spin_ra.isEnabled()
        assert w.spin_flux0.value() == 4000
        assert "74.83" in w.lbl_mag0_snr.text()
        w.cmb_attitude.setCurrentIndex(w.cmb_attitude.findData("manual"))
        assert w.spin_ra.isEnabled()
        w.spin_ra.setValue(120)
        w.spin_dec.setValue(30)
        w.spin_roll.setValue(-45)
        w.spin_frames.setValue(1)
        cam, cfg, seed = w._collect_params()
        s = simulate_starfield(w._catalog, cam, cfg, seed)
        np.testing.assert_allclose(
            s.R_true[0], attitude_from_radec(120, 30, -45), atol=1e-12
        )
        w._set_scene(s)
        w._reuse_initial_attitude()
        assert abs(w.spin_ra.value() - 120) < 1e-5
        w.spin_sigma0.setValue(30)
        w.btn_flux75.click()
        assert "75.00" in w.lbl_mag0_snr.text()
        w.cmb_photometry.setCurrentIndex(w.cmb_photometry.findData("controlled"))
        assert not w.btn_flux75.isEnabled()
    finally:
        w.close()


def test_background_preview_locks_scene_loading():
    app = QApplication.instance() or QApplication([])
    window = StarSimMainWindow()
    try:
        window.spin_frames.setValue(1)
        window.btn_generate.click()
        assert not window.btn_load_scene.isEnabled()
        deadline = time.monotonic() + 10
        while window._thread is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert window._thread is None
        assert window._scene.num_frames == 1
        assert window.btn_generate.isEnabled() and window.btn_load_scene.isEnabled()
    finally:
        window.close()
