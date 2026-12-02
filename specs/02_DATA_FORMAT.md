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
          "snr_peak_approx": 38.4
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
