# StarSim · 多帧星图仿真与可视化工程

面向多帧星图识别算法评测的**独立星图仿真工程**。核心设计目标是让**星图仿真**与**下游识别算法**彻底分离：仿真器仅输出标准化的 `uint16` TIFF 图像序列与结构化 `metadata.json`（严格区分算法可见输入 `inputs` 与评估真值 `ground_truth`），并配套基于 `PySide6 + pyqtgraph` 的交互式预览界面，支持“调参 → 内存预览 → 检查星点/轨迹 → 确认保存”的工作流。

## 目录结构

- `specs/`：工程设计规范（人机协作的统一事实源）
  - `00_OVERVIEW.md`：架构边界、依赖方向与统一坐标/物理约定
  - `01_SIMULATOR.md`：相机模型、PSF、运动学积分、物理星场渲染与异常注入
  - `02_DATA_FORMAT.md`：`uint16` TIFF 与 `metadata.json` 数据契约
  - `03_GUI_DESIGN.md`：`PySide6 + pyqtgraph` 界面架构与交互规范
- `records/`：开发与验证留痕（`WORKLOG.md`）
- `src/star_sim/`：
  - `core/`：相机投影、2D 像素积分 PSF、SO(3) 几何、星表加载与数据契约（零 UI/IO 依赖）
  - `sim/`：运动学轨迹生成与物理星场渲染引擎（仅返回内存对象，不直接写盘）
  - `io/`：`uint16` TIFF 与 `metadata.json` 导出/读取模块
  - `gui/`：`PySide6 + pyqtgraph` 可视化预览与参数调节界面
- `scripts/`：CLI 批量生成脚本（`run_batch_sim.py`）与 GUI 启动脚本（`launch_gui.py`）
- `tests/`：物理约定、仿真可复现性与 TIFF/JSON 往返一致性测试

## 快速安装与使用

### 1. 安装依赖

```bash
# 仅核心仿真与导出
pip install -e .

# 含 PySide6 + pyqtgraph 可视化界面与测试依赖
pip install -e ".[gui,dev]"
```

### 2. 启动可视化预览界面

```bash
python scripts/launch_gui.py
```

在界面中可调整相机、帧数、像面漂移、背景噪声、极限星等及瞬态/亮纹异常，点击 **生成预览** 后通过帧滑块、对比度直方图与星点叠加层检查画面，满意后点击 **保存场景** 导出 `frames/*.tiff` 与 `metadata.json`。

### 3. 命令行批量生成测试集（无界面）

```bash
# 使用内置合成星表快速生成 3 组场景用于验证
star-sim-batch --synthetic-stars 2500 --num-scenes 3 --output outputs/demo_dataset

# 使用真实 HIP .mat 星表生成
star-sim-batch --catalog path/to/hip_vmag7.5.mat --num-scenes 10 --output outputs/hip_dataset
```

也可在源码目录中使用 `python scripts/run_batch_sim.py`，参数相同。

### 4. 运行单元测试

```bash
python -m pytest -q
```
