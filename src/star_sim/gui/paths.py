"""GUI 使用的项目路径约定。"""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path | None:
    """定位源码工程根目录；安装运行或找不到时返回 ``None``。"""
    for start in (Path.cwd(), Path(__file__).resolve()):
        for base in (start, *start.parents):
            if (base / "pyproject.toml").is_file() and (base / "src" / "star_sim").is_dir():
                return base
    return None


def default_output_root() -> Path:
    """默认场景输出根目录。"""
    return (project_root() or Path.cwd()) / "outputs"


def default_presets_dir() -> Path:
    """默认参数预设目录。"""
    return (project_root() or Path.cwd()) / "presets"
