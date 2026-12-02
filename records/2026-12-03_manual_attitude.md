# StarSim 手动姿态与默认光度调整

## 修改范围
- 基于上一轮 `star_sim_sparse_full.zip`，保留自然/受控光度、峰值与匹配 SNR 字段、天区扫描和测试记录。
- `SimConfig` 新增姿态模式、RA/Dec/Roll；`sim/motion.py` 增加互逆转换；`renderer` 接入配置，保留显式 R0 优先权。
- GUI 增加姿态输入、采用预览首帧姿态、当前帧姿态显示；CLI 增加 `--attitude-deg RA DEC ROLL`。
- GUI、SimConfig、CLI 默认通量统一为 4000 DN。其他默认参数保持原值。0 等星理想居中匹配 SNR=4000×0.37416836655/20=74.83367；峰值约55.11。GUI 实时显示 L2 SNR，可按当前 PSF、噪声将通量重新设为目标75。
- metadata 增加姿态配置及实际首帧姿态角，不更改 inputs / ground_truth 结构。旧场景保留已记录通量。

## 真实 HIP 场景复测
使用上传的 `hip_vmag7.5_vi_blackbody_700_1100nm(1).mat`，512×384、焦距1400 px、PSF 0.7 px、极限星等7.5、10帧、0.4s、角速度 (0.10,-0.05,0.01) deg/s、Seed 18477、背景1200 DN、σ0=20 DN。手动姿态由原随机 Seed 18477 的矩阵反算：RA 194.20872797149917°，Dec -24.547475109548998°，Roll -67.06670050140201°。手动与随机十帧真值矩阵最大元素差2.22e-16；随机数消耗路径不同，跨模式的噪声不是逐像素一致。下表三个光度对照全部使用手动模式、同 Seed，因此噪声一致。

调用上一轮 StarID `detect_stars`，阈值4.5、最小连通面积2 px。

| 光度 | 各帧候选数 | 平均 | 每帧理想峰值SNR≥6 |
|---|---|---:|---|
| 旧 150000 DN | 81,87,82,87,91,83,82,85,91,87 |85.6|82–86|
| 新 4000 DN | 2,2,2,2,2,2,2,2,2,2 |2.0|2|
| 受控2亮星（12，弱0.5–1.5） | 2,2,2,2,2,2,2,2,2,2 |2.0|2|

首帧共147颗星表星。新自然光度首帧两颗亮星 HIP 61359、64962 的峰值 SNR 为10.053、7.506，匹配 SNR为14.640、10.906。十帧中每帧有20–24颗理想峰值SNR在0.5–2之间的弱星。这里的检测候选数不等于严格真值匹配数。未运行识别后端，不据此推断识别成功率。

## 测试
`PYTHONPATH=src python -m pytest -q`：22 passed, 1 skipped。11项新增核心测试覆盖姿态正交性、光轴、图像滚转方向、极点、转换往返、SNR、手动Seed独立性、显式R0优先、元数据导出及异常参数。原有11项通过。新增 Qt 测试因 PySide6/pyqtgraph 未安装跳过。`python -m compileall -q src scripts tests` 通过。真实 HIP CLI 两帧手动姿态 TIFF/JSON 导出成功。

复现：
```powershell
python scripts/run_batch_sim.py --catalog "path/to/hip.mat" --num-scenes 1 --base-seed 18477 --attitude-deg 194.208728 -24.547475 -67.066701 --mag-limit 7.5 --output outputs/manual_sparse2
python -m pytest -q
python scripts/launch_gui.py
```

限制：测试环境 Linux；Qt 实际窗口尚未启动。0等星目标为理想居中匹配滤波SNR，不是实际噪声图上的检测峰值SNR；改变 PSF 或噪声时需重新设通量。手动角度采用 ICRF/星表赤道系，不是当地地平坐标。
