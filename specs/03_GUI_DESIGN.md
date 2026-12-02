# 03 · PySide6 + pyqtgraph 可视化界面规范

## 1. 架构原则

- **MVC / Presenter 隔离**：`star_sim/gui/` 仅作为 `sim/` 与 `io/` 的交互外壳，严禁在界面层编写物理投影或渲染公式。
- **异步渲染**：点击“生成预览”时通过 `QThread`（`workers.py`）在后台执行仿真，避免多帧大视场渲染阻塞主事件循环。
- **内存预览优先**：生成的 `SimulatedScene` 仅保存在当前界面状态中，用户确认图像、星点分布与运动轨迹无误后，再点击“保存场景”调用 `export_scene()` 写入磁盘。

## 2. 核心界面布局与功能

1. **左侧参数面板（可滚动表单）**：
   - 星表选择（加载 `.mat` 星表或生成内置合成星表用于快速测试）；
   - 相机参数（宽、高、焦距 px、PSF $\sigma$）；
   - 序列与运动（帧数 $K$、帧间隔 $\Delta t$、**相机系三轴角速度 $\omega_x, \omega_y, \omega_z$ [deg/s]**、随机种子、静止开关）；
   - 光度与噪声（极限星等、0 等星通量、背景直流、梯度、噪声 $\sigma_0$）；
   - 异常列表编辑器（可视化添加/删除 `transient`、`streak`、`star` 异常）。
2. **中央预览区（`pyqtgraph`）**：
   - 使用 `GraphicsLayoutWidget` + `PlotItem`（开启 `invertY(True)` 对齐 `0-based` 像素左上角原点约定）+ `ImageItem` + `HistogramLUTItem`；
   - 实时对比度拉伸、真值星点/星号/轨迹/异常叠加开关、鼠标悬停 `(x, y, DN)` 读数、帧滑块与播放控制。
3. **右侧信息面板**：
   - 当前帧视场内星点明细表（`star_id`, `mag`, `x`, `y`, `SNR`），支持点击高亮对应星点。
