# 01 · 星图仿真引擎规范

## 1. 相机与投影模型（`core/camera.py`）

- 支持理想针孔模型及可选 Brown-Conrady (`ep1, ep2, eq1, eq2`) 畸变。
- 正向投影 `project_unit_rays(dirs_cam, camera)` 返回 `(xy_px, on_sensor, in_front)`：
  - `in_front`：$Z > 0$；
  - `on_sensor`：$Z > 0$ 且 $0 \le x \le W - 1$、$0 \le y \le H - 1$。
- 反向投影 `pixels_to_unit_rays(xy_px, camera)` 将 0-based 像素坐标还原为相机系单位视线向量。

## 2. 物理 PSF 模型（`core/psf.py`）

采用二维高斯分布在一个像素区间 $[i-0.5, i+0.5] \times [j-0.5, j+0.5]$ 上的精确解析积分（`erf` 差）：
$$h_x(i; x_0, \sigma) = \frac{1}{2}\left[\operatorname{erf}\left(\frac{i - x_0 + 0.5}{\sqrt{2}\sigma}\right) - \operatorname{erf}\left(\frac{i - x_0 - 0.5}{\sqrt{2}\sigma}\right)\right]$$
$$h(j, i) = h_y(j; y_0, \sigma)\, h_x(i; x_0, \sigma)$$

默认在半径 `radius_px = 12`（即 $25\times 25$ 局部窗）内渲染并叠加到图像，确保边缘星翼完整。

## 3. 运动学轨迹（`sim/motion.py`）

- `random_attitude(rng)`：在 $SO(3)$ 上均匀随机采样初始姿态 $R_0$（均匀光轴指向 + $[0, 2\pi)$ 随机滚转）。
- **三轴角速度驱动**：`SimConfig.omega_cam_deg_s = (wx, wy, wz)` 直接指定相机坐标系三轴角速度（单位 `deg/s`，分别对应绕相机 $+X$ 俯仰、$+Y$ 偏航、$+Z$ 滚转）；仿真时换算为弧度/秒 `omega_cam_rad_s = deg2rad(omega_cam_deg_s)`。
- `integrate_attitude(R0, times, omega_cam_rad_s)`：由角速度精确积分得到 `R_true (K, 3, 3)` 与 `rel_rotations (K, 3, 3)`。
- 预留 `integrate_gyro(times, gyro_rad_s, bias_rad_s)`，便于后续注入带零偏/噪声的陀螺仪测量。

## 4. 物理星场渲染与异常注入（`sim/renderer.py`）

1. **恒星通量公式**：对星等 $m \le m_{\text{lim}}$ 的视场恒星（含外扩 `pad_px = 15` 边缘以保留星翼），总通量按物理星等关系计算：
   $$\text{flux}(m) = \text{flux\_mag0\_dn} \cdot 10^{-0.4 m}$$
2. **背景与噪声**：
   - 均匀直流背景 `background_dn` + 线性天光梯度 `gradient_dn_per_px` + 可选固定模式噪声 `fpn_map`；
   - 逐像素独立高斯白噪声 $\mathcal{N}(0, \sigma_0^2)$；
   - 可选帧间相机抖动 `jitter_sigma_px`。
3. **可控异常注入（`AnomalySpec`）**：支持 `"transient"`、`"star"`、`"streak"`。
   - `sensor_fixed` 保持像素位置，`sky_locked` 按参考帧姿态反投影并随星空运动，`sky_drift` 另加参考帧像面速度 `vx_px_s / vy_px_s`。天空模式下亮纹方向随投影旋转。
   - `frame` 是零基起始帧和参考帧。`duration_frames` 为持续帧数，0 表示直到序列结束。`enabled=false` 停用该项。点异常的 `psf_scale` 缩放相机 PSF，0 表示单像素脉冲。亮度由 `z_snr` 和背景噪声标准差决定。
4. **`uint16` 量化**：默认 `quantize_uint16=True`，输出 `np.uint16`。

## 5. 少星受控光度（独立实验模式）

默认 `photometry_mode="catalog"` 保留原星等-通量公式。`controlled` 为非物理光度实验：在整段真实姿态序列中选取始终位于图像内侧 16 px 的恒星，按星等优先、参考帧两两间隔至少 32 px 选出 `bright_count` 颗。其余恒星（含进入视场者）全部使用弱星光度，依据序列外扩视场内剩余星的星等范围线性映射至弱星目标 SNR 区间。亮星目标相同；目标值指居中、无噪声峰值除以背景标准差。实际通量 `A=z*sigma0/max(h_center)` 在整段序列固定，保留亚像素相位导致的峰值变化。无足够持续星时明确报错；不修改星表、星号或运动几何。受控模式不是实际星等关系，弱星的相对亮度仍单调（但不再遵循物理星等律）。改变亮星数可能改变弱星映射范围。应在独立场景中检验真值星的实际检测情况。

## 6. 手动初始姿态与默认光度

`SimConfig.attitude_mode` 为 `random`（默认）或 `manual`。手动模式的 `ra_deg, dec_deg, roll_deg` 均为度，RA 周期360°、Dec∈[-90°,90°]、Roll 周期360°；光轴为惯性系赤道坐标单位向量。令 east、north 为光轴处赤经增大和赤纬增大的切向单位矢量，z 为光轴，零滚转 R0 的三行为 -east、-north、z，正滚转左乘相机 +Z 旋转矩阵（星图顺时针）。`attitude_to_radec` 在极点以 RA=0 为规范表示，其他自由度合并入 roll；重建矩阵不变。显式传入 `simulate_starfield(..., R0=...)` 优先于配置，兼容旧接口。后续运动仍按原角速度积分。随机模式采样算法与随机数调用顺序未改动；手动模式不消耗初始姿态随机数，因此同 Seed 跨模式不保证同噪声。

默认 `flux_mag0_dn=4000`，σ=0.7 px、σ0=20 DN，0等星理想居中 L2 SNR=74.83367。`controlled` 模式不使用该通量。此前实验若使用 150000 DN 应显式设置原值。
