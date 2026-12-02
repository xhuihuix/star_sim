# StarSim 工作日志（Worklog）

## 2026-12-02 · 工程初始化与核心实现

### 变更 1：工程初始化
- 完成 `specs/`（00~03）、`core/`、`sim/`、`io/`、`gui/`（PySide6 + pyqtgraph）、`scripts/` 与 `tests/`。

### 变更 2：多帧运动模型重构为三轴角速度输入
- 将 `SimConfig.drift_total_px` 替换为 `SimConfig.omega_cam_deg_s: tuple[float, float, float]`（单位 `deg/s`），直接由用户指定相机系三轴角速度 $(\omega_x, \omega_y, \omega_z)$。
- 更新 `sim/renderer.py`、`gui/main_window.py`（增加 `ωx / ωy / ωz` 输入框并与 `zero_motion` 联动）、`scripts/run_batch_sim.py`（增加 `--omega-deg-s`）以及 `specs/01_SIMULATOR.md`、`specs/03_GUI_DESIGN.md`、`tests/test_simulator.py`。

### 变更 3：修复安装后的批量生成命令

- 新增包内入口 `star_sim.scripts_entry:batch_main`，由 `star-sim-batch` 和 `scripts/run_batch_sim.py` 共用。
