# StarSim 工作日志（Worklog）

## 2026-12-02 · 工程初始化与核心实现

### 变更 1：工程初始化
- 完成 `specs/`（00~03）、`core/`、`sim/`、`io/`、`gui/`（PySide6 + pyqtgraph）、`scripts/` 与 `tests/`。

### 变更 2：多帧运动模型重构为三轴角速度输入
- 将 `SimConfig.drift_total_px` 替换为 `SimConfig.omega_cam_deg_s: tuple[float, float, float]`（单位 `deg/s`），直接由用户指定相机系三轴角速度 $(\omega_x, \omega_y, \omega_z)$。
- 更新 `sim/renderer.py`、`gui/main_window.py`（增加 `ωx / ωy / ωz` 输入框并与 `zero_motion` 联动）、`scripts/run_batch_sim.py`（增加 `--omega-deg-s`）以及 `specs/01_SIMULATOR.md`、`specs/03_GUI_DESIGN.md`、`tests/test_simulator.py`。

### 变更 3：修复安装后的批量生成命令

- 新增包内入口 `star_sim.scripts_entry:batch_main`，由 `star-sim-batch` 和 `scripts/run_batch_sim.py` 共用。

- 2026-12-02：HIP 随机姿态扫描、自然光度少星场景及受控峰值 SNR 模式；修正峰值与匹配 SNR 的真值字段，增加 GUI/CLI 参数及测试。详见 `2026-12-02_sparse_photometry.md`。

- 手动初始姿态（RA/Dec/Roll）、实际指向显示、复用首帧姿态、默认4000 DN及实时0等星匹配SNR；参见 `2026-12-03_manual_attitude.md`。

### 2026-12-03 工作区审核与复测

- 在 Windows 的 `day-star-flow` Conda 环境运行 `python -m pytest -q`，28 项通过，包含 Qt 离屏预览、后台加载互斥、边缘星 SNR、空帧及旧格式回读。
- 渲染器直接从叠加到传感器的孤立星图块计算峰值和 L2，受控模式独立分配通量。旧星表光度（150000 DN、seed 18477）的十帧图像 SHA256 与 12 月 2 日记录一致。
- 使用本地 HIP 等效星表重新扫描两个视场各 20,000 个指向。512×384 的 2/3/4 亮星十帧通过数为 56/2/0，512×512 为 46/3/0。受控场景的 2、3、4 颗亮星均保持十帧。
- 用相邻 StarID 工作区的加载器读回七个自然/受控场景和一个 CLI 手动姿态场景，共 80 帧。核对 TIFF 的 uint16 类型、像素、时间戳、相对旋转、真值姿态、星号、坐标、通量和峰值 SNR。重新运行 280 次检测，逐帧统计与 detections.csv 一致。识别后端对比留待后续实验。
- 保留小型 CSV、JSON 和候选验证摘要。两个本地预览导出目录 `output_data/` 和 `假SNR注入/` 已加入 Git 忽略规则。

### 2026-12-03 GUI 自定义保存对话框

- 新增 `gui/save_dialog.py`：保存位置默认 `outputs/`，场景名默认 `scene_<时间戳>_s<seed>`，实时显示最终目录和预计体积；程序自动创建场景目录，支持名称校验、覆盖/自动改名/取消以及 `QSettings` 记住上次保存位置。
- 对话框确认后将已选场景交给 I/O 层导出。先写同级临时目录，再替换可覆盖的旧场景；发布失败时尝试恢复备份。成功后可直接打开文件夹。
- 新增离屏测试覆盖默认输出根目录、名称校验、目录未预创建和非法名称禁用保存；数据格式与 `metadata.json` 契约保持不变。

### 2026-12-03 GUI 左侧参数 Tab 与预览过期提示

- 将左侧参数面板重构为 `QTabWidget` 四个独立滚动页：基础（星表 + 相机）、运动与姿态、光度噪声、异常注入；相机参数与序列运动拆开，避免长表单滚动时丢失上下文。
- “生成预览”“保存场景...”“打开已保存场景...”移入 Tab 之外的固定底部操作栏；后台渲染期间同时禁用参数 Tab、生成、保存与载入按钮。
- 为全部左侧参数控件补充中文 tooltip，说明单位与物理含义，并明确极限星等不是检测极限、受控峰值 SNR 不是物理光度，以及峰值/匹配滤波/旧 L2 SNR 的区别。
- 新增 `_preview_dirty` 与预览状态标签：参数变化、星表加载/重置、异常添加/清空会标记过期；`_set_scene()` 成功后清除；右侧显示开关不触发过期。保存过期预览前弹出确认框，默认选择“否”。
- 将 `_build_ui` 拆分为 `_build_left_panel`、`_build_center_panel`、`_build_right_panel`、`_build_action_bar`、`_add_tab` 及各参数组构建 helper；保留测试依赖的属性名与保存对话框/数据契约不变。
- 新增 `tests/test_gui_layout.py`，覆盖 Tab 分组、固定操作栏、tooltip、dirty 状态、渲染期间按钮禁用与 `_set_scene` 清除逻辑；全量测试 49 项通过。

### 2026-12-03 GUI 参数持久化与预设

- 新增 `gui/param_store.py`：`ParameterSnapshot` 统一承载相机、`SimConfig`、seed、异常列表与星表路径，提供 dict/JSON 往返和 `save_preset/load_preset`；预设文件采用 UTF-8、缩进 2 空格，并自动补 `.json`，写入使用临时文件替换避免半写文件。
- 主窗口「参数」菜单新增保存/加载预设、恢复默认参数和启动行为（每次询问 / 上次参数 / 默认参数）。应用快照会同步全部参数控件、异常列表与星表，并复用现有 dirty 提示标记预览过期；星表缺失时回退到内置合成星表。后台渲染期间同时禁用参数菜单，避免渲染中加载预设。
- 注入式 `QSettings("StarSim","StarSim")` 保存窗口几何、分割条、当前 Tab、上次参数、上次星表路径与预设目录。`app.py` 在窗口显示后调用 `apply_startup_parameters()`，支持询问/自动恢复/保持默认。
- 默认构造不传 `QSettings` 时不读写真实用户设置，现有测试与保存对话框/数据格式保持不变。
- 新增 `gui/paths.py` 统一源码工程根目录、默认 `outputs/` 与 `presets/` 路径，保存对话框与预设目录不再各自重复探测。
- 新增 `tests/test_gui_param_store.py`，覆盖预设往返、缺失字段、控件映射、预览过期、默认恢复、星表加载与回退、QSettings 往返和三种启动模式；全量 61 项测试通过。
