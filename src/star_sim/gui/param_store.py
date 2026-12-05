"""参数快照与 JSON 预设的序列化。

本模块只负责数据契约（快照 <-> dict/JSON），不依赖任何 Qt 控件，
便于主窗口专注于“控件 <-> 快照”的映射。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

from star_sim.core.types import AnomalySpec, CameraModel, SimConfig

SCHEMA_VERSION = "1.0"
DEFAULT_SEED = 2026


@dataclass
class ParameterSnapshot:
    """一次完整的 GUI 参数快照，可保存为预设或写入 QSettings。"""

    camera: CameraModel
    config: SimConfig
    seed: int = DEFAULT_SEED
    anomalies: list[AnomalySpec] = field(default_factory=list)
    # None: 预设未指定星表；"": 内置合成星表；非空: .scat 星表路径。
    catalog_path: str | None = None
    name: str = ""
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "created_at": self.created_at,
            "camera": self.camera.to_dict(),
            "sim_config": self.config.to_dict(),
            "seed": int(self.seed),
            "anomalies": [spec.to_dict() for spec in self.anomalies],
            "catalog_path": self.catalog_path,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ParameterSnapshot":
        if not isinstance(data, dict):
            raise ValueError("参数预设根节点必须是 JSON 对象")

        camera_data = data.get("camera")
        if not isinstance(camera_data, dict):
            raise ValueError("参数预设缺少有效的 camera 对象")
        try:
            camera = CameraModel.from_dict(camera_data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"camera 字段格式错误: {exc}") from exc

        config_data = data.get("sim_config")
        if not isinstance(config_data, dict):
            raise ValueError("参数预设缺少有效的 sim_config 对象")
        try:
            config = SimConfig.from_dict(config_data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"sim_config 字段格式错误: {exc}") from exc

        try:
            seed = int(data.get("seed", DEFAULT_SEED))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"seed 字段格式错误: {exc}") from exc

        raw_anomalies = data.get("anomalies", [])
        if raw_anomalies is None:
            raw_anomalies = []
        if not isinstance(raw_anomalies, list):
            raise ValueError("anomalies 字段必须是数组")
        anomalies: list[AnomalySpec] = []
        for index, item in enumerate(raw_anomalies):
            if not isinstance(item, dict):
                raise ValueError(f"anomalies[{index}] 必须是 JSON 对象")
            try:
                anomalies.append(AnomalySpec.from_dict(item))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"anomalies[{index}] 格式错误: {exc}") from exc

        raw_catalog = data.get("catalog_path")
        catalog_path = None if raw_catalog is None else str(raw_catalog)

        return cls(
            camera=camera,
            config=config,
            seed=seed,
            anomalies=anomalies,
            catalog_path=catalog_path,
            name=str(data.get("name") or ""),
            created_at=str(data.get("created_at") or ""),
        )


def snapshot_to_json(snapshot: ParameterSnapshot) -> str:
    """把快照编码为单行 JSON，供 QSettings 存储。"""
    return json.dumps(snapshot.to_dict(), ensure_ascii=False)


def snapshot_from_json(text: str) -> ParameterSnapshot:
    """从 QSettings 中的 JSON 字符串恢复快照。"""
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"参数快照 JSON 格式错误: {exc}") from exc
    return ParameterSnapshot.from_dict(data)


def save_preset(path: str | Path, snapshot: ParameterSnapshot) -> Path:
    """保存参数预设，自动补 ``.json`` 后缀并返回实际写入路径。"""
    target = Path(path).expanduser()
    if target.suffix.lower() != ".json":
        target = target.with_name(f"{target.name}.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    data = snapshot.to_dict()
    if not data["name"]:
        data["name"] = target.stem
    if not data["created_at"]:
        data["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load_preset(path: str | Path) -> ParameterSnapshot:
    """读取参数预设；JSON 或字段格式错误时抛出 ``ValueError``。"""
    source = Path(path).expanduser()
    text = source.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"参数预设 JSON 格式错误: {exc}") from exc
    return ParameterSnapshot.from_dict(data)


def default_parameter_snapshot() -> ParameterSnapshot:
    """返回 GUI 的默认参数快照。"""
    return ParameterSnapshot(
        camera=CameraModel.pinhole(
            width=512,
            height=384,
            focal_length_px=1400.0,
            psf_sigma_px=0.70,
        ),
        config=SimConfig(),
        seed=DEFAULT_SEED,
        anomalies=[],
        catalog_path="",
    )
