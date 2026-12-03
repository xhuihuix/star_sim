"""预览数据量与内存峰值估算。

GUI 渲染期间保留 uint16 输出序列、float64 背景和当前帧，以及仍在显示的旧预览。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: 导出 TIFF 为未压缩 uint16。
OUTPUT_BYTES_PER_PIXEL = np.dtype(np.uint16).itemsize
WORK_BYTES_PER_PIXEL = 2 * np.dtype(np.float64).itemsize
#: 超过该峰值时在生成前给出二次确认，避免大分辨率 × 多帧直接耗尽内存。
MEMORY_WARNING_BYTES = 4 * 1024**3


def format_bytes(num_bytes: int | float) -> str:
    """以二进制单位显示字节数。"""
    value = float(max(num_bytes, 0))
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TiB"


@dataclass(frozen=True)
class ResourceEstimate:
    """当前参数下的预览数据量估算。"""

    frames: int
    width: int
    height: int
    retained_image_bytes: int = 0

    @property
    def pixels_per_frame(self) -> int:
        return self.width * self.height

    @property
    def total_pixels(self) -> int:
        return self.frames * self.pixels_per_frame

    @property
    def output_bytes(self) -> int:
        """未压缩 uint16 TIFF 序列的预计体积。"""
        return self.total_pixels * OUTPUT_BYTES_PER_PIXEL

    @property
    def peak_memory_bytes(self) -> int:
        """渲染与量化期间同时占用的内存峰值估算。"""
        frame_buffers = self.pixels_per_frame * WORK_BYTES_PER_PIXEL
        return self.output_bytes + frame_buffers + self.retained_image_bytes

    @property
    def exceeds_warning(self) -> bool:
        return self.peak_memory_bytes >= MEMORY_WARNING_BYTES


def estimate_scene_resources(
    frames: int, width: int, height: int, *, retained_image_bytes: int = 0
) -> ResourceEstimate:
    """按帧数与分辨率估算输出体积和内存峰值。"""
    return ResourceEstimate(
        frames=max(int(frames), 0),
        width=max(int(width), 0),
        height=max(int(height), 0),
        retained_image_bytes=retained_image_bytes,
    )
