# 00 · 工程总览、架构边界与坐标约定

## 1. 工程定位

`star_sim` 是一个**纯粹的多帧星图仿真与数据集生成工程**，不绑定任何特定的星图识别或姿态验证算法。

核心设计原则：
1. **仿真与算法彻底分离**：`star_sim` 不包含导航星选择、星对匹配或候选池逻辑；它只根据真实物理参数与星表生成多帧星图序列及对应真值，并以 `uint16` TIFF + `metadata.json` 落盘。任何下游算法只需读取该标准目录即可开展公平对比。
2. **内核与 GUI 彻底分离**：`core/`、`sim/`、`io/` 严禁导入 `PySide6` 或 `pyqtgraph`。仿真函数默认只在内存中返回 `SimulatedScene`，不产生磁盘副作用；CLI 批量脚本与 Qt 界面调用同一套仿真内核，保证预览与批量产出 100% 一致。
3. **单一事实源与留痕**：所有坐标约定与 JSON 字段以 `specs/` 为准；功能迭代与测试记录写入 `records/WORKLOG.md`。

## 2. 模块依赖方向

依赖关系严格单向，禁止反向引用：

```text
core/  <--  sim/  <--  io/
  ^          ^          ^
  |          |          |
  +----------+----------+---  gui/  (PySide6 + pyqtgraph, 按需导入)
  +----------+----------+---  scripts/ & tests/
```

## 3. 统一坐标与物理约定

为了保证下游不同算法在读取图像与旋转矩阵时零歧义，全工程严格遵守以下约定：

1. **像素坐标系（0-based 像素中心）**：
   - 图像数组形状为 `(H, W)`，索引为 `image[y, x]`；
   - 像素 `(x, y)` 的中心坐标为整数 `(x, y)`，像素覆盖区间为 `[x - 0.5, x + 0.5] × [y - 0.5, y + 0.5]`；
   - 针孔相机默认主点为 `cx_px = (W - 1) / 2.0`，`cy_px = (H - 1) / 2.0`。
2. **相机坐标系与姿态矩阵**：
   - 相机系采用右手系：$+x$ 向右、$+y$ 向下、$+z$ 沿光轴向前；
   - 姿态矩阵 `R_icrf_to_cam`（$3\times 3$ 正交阵，$\det = +1$）满足 $\mathbf{v}_{\text{cam}} = \mathbf{R}_{\text{icrf}\to\text{cam}}\,\mathbf{v}_{\text{icrf}}$。
3. **帧间相对运动**：
   - `rel_rotations[k]` 表示从参考帧（第 0 帧）到第 $k$ 帧的相机系旋转：
     $$\mathbf{R}_k = \mathbf{R}_{\text{rel},k}\,\mathbf{R}_0, \qquad \mathbf{R}_{\text{rel},0} = \mathbf{I}_3$$
   - 递推积分遵循 $\mathbf{R}_k = \exp(-[\boldsymbol{\omega}_{\text{cam}}]_ \times \Delta t_k)\,\mathbf{R}_{k-1}$。
