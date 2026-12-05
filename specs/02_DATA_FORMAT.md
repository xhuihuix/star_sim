# 02 · 数据落盘格式规范（`uint16` TIFF + `metadata.json`）

## 1. 场景目录布局

每个仿真场景独立保存为一个目录（例如 `scene_0001/`）：

```text
scene_0001/
├── metadata.json
└── frames/
    ├── frame_0000.tiff
    ├── frame_0001.tiff
    └── ...
```

## 2. 图像格式

- **格式**：单页无损灰度 TIFF（`.tiff`）。
- **数据类型**：`uint16`（动态范围 `0 ~ 65535`，与 `metadata.json` 中 `inputs.image_dtype == "uint16"` 一致）。
- **尺寸**：`(height, width)`，像素坐标约定见 `00_OVERVIEW.md`。

## 3. `metadata.json` 结构规范（Schema v1.0）

顶层严格分为 `schema_version`、`generator`、`inputs`（**算法允许读取**）和 `ground_truth`（**仅评估与可视化可读**）：

```json
{
  "schema_version": "1.0",
  "generator": {
    "name": "star_sim",
    "seed": 2026,
    "created_at": "2026-12-02T03:35:00+00:00",
    "sim_config": { ... }
  },
  "inputs": {
    "camera": {
      "width": 512,
      "height": 384,
      "focal_length_m": 0.005264,
      "pixel_size_x_m": 3.76e-06,
      "pixel_size_y_m": 3.76e-06,
      "cx_px": 255.5,
      "cy_px": 191.5,
      "psf_sigma_px": 0.7,
      "ep1": 0.0,
      "ep2": 0.0,
      "eq1": 0.0,
      "eq2": 0.0
    },
    "num_frames": 10,
    "image_dtype": "uint16",
    "image_shape": [384, 512],
    "frames": [
      {
        "frame_idx": 0,
        "timestamp_s": 0.0,
        "image_path": "frames/frame_0000.tiff",
        "rel_rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
      }
    ]
  },
  "ground_truth": {
    "omega_cam_rad_s": [0.001, -0.002, 0.0001],
    "R_true": [
      [[...], [...], [...]]
    ],
    "stars_per_frame": [
      [
        {
          "star_id": 12345,
          "mag": 4.21,
          "flux_dn": 3102.5,
          "xy_true_px": [128.42, 210.17],
          "snr_peak_approx": 38.4,
          "snr_matched_approx": 55.6
        }
      ]
    ],
    "anomalies": [
      {
        "kind": "streak",
        "xy_ref": [120.0, 100.0],
        "z_snr": 20.0,
        "frame": 0,
        "persistent": false,
        "length_px": 16.0,
        "width_px": 1.8,
        "angle_rad": 0.6
      }
    ]
  }
}
```

### SNR 字段修订（兼容旧结构）

新导出 `generator.snr_definition` 为 `isolated_noiseless_subpixel_peak_and_psf_l2_over_sigma0`：`snr_peak_approx` 是单个星源实际亚像素位置的无噪声峰值除以 sigma0（不含邻星、噪声、背景或量化）；新增可选 `snr_matched_approx` 为传感器范围内的 PSF L2 匹配滤波 SNR。旧文件的 `snr_peak_approx` 实际为居中模板 L2 SNR，不能直接与新版峰值比较；旧文件读取仍支持，缺少新字段时 GUI 标记旧 L2 SNR。原 schema_version 与 StarID 读取所需键不变。`generator.sim_config` 记录光度模式及受控参数。

### 姿态配置（向后兼容）

`generator.sim_config` 新增 `attitude_mode`、`ra_deg`、`dec_deg`、`roll_deg`。`generator.initial_attitude_actual_deg` 记录由实际首帧 `ground_truth.R_true[0]` 反算的 `ra`、`dec`、`roll`（度），包括随机和显式 R0 情况；这些仅用于复现/评测，不是识别算法可用输入。旧场景没有新字段时仍按旧矩阵读取，缺失姿态配置默认 random；原有已记录通量保持不变，完全缺失通量字段时使用新默认 4000。schema_version 保持 1.0。

星表模式允许 `sigma0_dn=0` 生成无噪声图像。此时两种 SNR 均无有限定义，在 JSON 中记录为 `null`，读取后为浮点 NaN。受控模式要求噪声标准差大于零。

### 异常逐帧真值

`ground_truth.anomalies` 保存异常定义。`anomalies_per_frame[k]` 列出第 k 帧处于启用时间范围的异常，`anomaly_idx` 对应定义列表的零基下标。`xy_true_px` 为投影中心坐标，目标位于相机后方时为 `null`。`on_sensor` 表示中心位于传感器范围内。亮纹还记录当帧的 `angle_rad`、`length_px` 和 `width_px`。旧场景可省略逐帧真值字段。
