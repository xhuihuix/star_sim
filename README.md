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

在界面中通过左侧四个参数 Tab（基础 / 运动与姿态 / 光度噪声 / 异常注入）调节相机、帧数、姿态、背景噪声、极限星等及瞬态/亮纹异常；每个控件都有中文 tooltip 说明单位与物理含义。底部固定的 **生成预览**、**保存场景...**、**打开已保存场景...** 三个按钮不随参数页滚动。点击 **生成预览** 后通过帧滑块、对比度直方图与星点叠加层检查画面；若生成后又改动参数，预览上方会提示“参数已修改，预览已过期”，保存旧预览前需确认。满意后点击 **保存场景**，对话框默认使用项目下的 `outputs/`，输入场景名即可，程序会自动创建 `outputs/<场景名>/` 并写入 `frames/*.tiff` 与 `metadata.json`，无需提前建文件夹。

状态栏左侧显示当前场景的保存状态（未生成 / 未保存 / 已保存到路径）与“未保存更改”标记，中间显示提示，右侧固定显示鼠标 `x, y, DN`。右侧星点表支持点击表头排序、实时筛选与导出当前视图 CSV。双击星点行会居中缩放并打开局部归一化检查窗口，默认半宽为 10 px。左侧操作栏实时估算 TIFF 体积和渲染图像缓冲的峰值，估算达到 4 GiB 时标红并在生成前二次确认。

**参数持久化与预设**：窗口会自动记住大小、分割条、当前 Tab 和上次参数；启动时可选择继续上次参数或恢复默认（可在「参数 → 启动行为」中固定为每次询问 / 上次参数 / 默认参数）。「参数」菜单支持把当前相机、运动、姿态、光度、噪声、异常和星表路径保存为 `presets/*.json`，或从预设加载；预设未指定星表时保持当前星表，星表文件缺失时自动回退到内置合成星表并提示。

### 3. 命令行批量生成测试集（无界面）

```bash
# 使用内置合成星表快速生成 3 组场景用于验证
star-sim-batch --synthetic-stars 2500 --num-scenes 3 --output outputs/demo_dataset

# 使用真实 HIP .scat 星表生成
star-sim-batch --catalog path/to/hip_vmag7.5.scat --num-scenes 10 --output outputs/hip_dataset
```

也可在源码目录中使用 `python scripts/run_batch_sim.py`，参数相同。

### 4. 运行单元测试

```bash
python -m pytest -q
```

真实数据测试默认从 `D:/codeProject/python/single_star_id/data/` 读取 HIP Johnson V 星表。可通过 `STAR_SIM_TEST_SCAT` 指定星表路径。若环境能导入 `single_star_id` 且存在同目录的 `.sidx`，测试会用仿真星点真值验证 Pyramid 匹配。角距库路径可通过 `STAR_SIM_TEST_SIDX` 指定。缺少本地数据时，相应集成测试会跳过。

## 少星对比场景

受控模式按整段轨迹选择持续可见的恒星，每颗星的渲染通量跨帧固定。命令行指定的 SNR 以像素居中的孤立星为基准，逐帧实际峰值会随亚像素位置变化。天然少星天区、HIP 星号和搜索复现步骤见 [少星实验记录](records/2026-12-02_sparse_photometry.md)。

历史实验的星号、星等和亮星计数对应 700–1100 nm 黑体星表。使用 Johnson V 星表时，请以新生成场景的真值为准。

```powershell
python scripts/run_batch_sim.py --catalog "path/to/hip.scat" --num-scenes 1 --base-seed 18477 --mag-limit 7.5 --flux-mag0 4614.072919872823 --output outputs/natural2
python scripts/run_batch_sim.py --catalog "path/to/hip.scat" --num-scenes 1 --base-seed 18477 --mag-limit 7.5 --photometry-mode controlled --bright-count 2 --bright-peak-snr 12 --weak-peak-snr-min 0.5 --weak-peak-snr-max 1.5 --output outputs/controlled2
```

## 手动初始姿态与默认光度

新版默认 `flux_mag0_dn=4000`，PSF σ=0.70 px、背景噪声 σ0=20 DN 时，0 等星理想居中匹配滤波 SNR=74.83。其他默认参数不变；需要旧光度时显式设置 `--flux-mag0 150000`。受控光度模式仍使用亮/弱星峰值 SNR 参数，与 0 等星通量无关。

在 GUI 的「初始姿态 / 光轴指向」中选择随机或手动模式；手动输入光轴赤经、赤纬及初始滚转角（均为度）。Roll=0 时天北向上、赤经增大向左，正角表示星图顺时针旋转。生成或载入场景后可点击「采用预览首帧姿态」将该姿态复制到手动参数，右侧显示当前帧真实指向。Seed 在手动模式仍控制噪声和抖动，但不改变初始指向。注意随机与手动模式消费的随机数不同，切换模式不保证噪声逐像素一致。

推荐使用真实 HIP 星表、512×384、焦距1400 px、极限星等7.5、4000 DN 的两亮星场景：

```powershell
python scripts/run_batch_sim.py --catalog "path/to/hip.scat" --num-scenes 1 --base-seed 18477 --attitude-deg 194.208728 -24.547475 -67.066701 --mag-limit 7.5 --output outputs/manual_sparse2
```

GUI 中「0 等星匹配 SNR」为实时估计；可点击「按当前 PSF / 噪声设为 SNR 75」重算通量。旧场景中已记录的实际通量与姿态矩阵不会被修改。进一步说明见 `records/2026-12-03_manual_attitude.md`。
