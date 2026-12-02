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
4. **`uint16` 量化**：默认 `quantize_uint16=True`，输出 `np.uint16`。
