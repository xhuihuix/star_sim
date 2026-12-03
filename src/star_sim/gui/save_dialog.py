"""自定义“保存场景”对话框：选择工作区与场景名，由程序自动创建目录。"""

from __future__ import annotations

from datetime import datetime
from os.path import lexists
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from star_sim.core.types import SimulatedScene
from star_sim.io.exporter import SceneDestination, inspect_scene_destination


_SETTINGS_ORG = "StarSim"
_SETTINGS_APP = "StarSim"
_KEY_LAST_PARENT = "save/last_parent_dir"

_INVALID_NAME_CHARS = '<>:"/\\|?*'
_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def default_output_root() -> Path:
    """返回默认输出根目录：源码运行时为项目下的 ``outputs/``。"""
    for start in (Path.cwd(), Path(__file__).resolve()):
        for base in (start, *start.parents):
            if (base / "pyproject.toml").is_file() and (base / "src" / "star_sim").is_dir():
                return base / "outputs"
    return Path.cwd() / "outputs"


def make_default_scene_name(seed: int) -> str:
    """生成带时间戳和随机种子的默认场景名。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"scene_{stamp}_s{int(seed)}"


def validate_scene_name(name: str) -> str | None:
    """校验场景名，返回错误信息；合法时返回 ``None``。"""
    if not name:
        return "场景名称不能为空。"
    if name in (".", ".."):
        return "场景名称不能是 . 或 ..。"
    if any(ch in _INVALID_NAME_CHARS for ch in name):
        return '场景名称不能包含 < > : " / \\ | ? * 等字符。'
    if any(ord(ch) < 32 for ch in name):
        return "场景名称不能包含控制字符。"
    if name != name.rstrip(" ."):
        return "场景名称不能以空格或点结尾。"
    if name.split(".")[0].upper() in _RESERVED_NAMES:
        return "场景名称不能使用 Windows 保留名称（如 CON、NUL、COM1）。"
    return None


def _format_bytes(num_bytes: int) -> str:
    value = float(max(num_bytes, 0))
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"


class SaveSceneDialog(QDialog):
    """保存场景对话框。

    用户只需选择“保存位置 + 场景名称”，程序在保存时自动创建
    ``<保存位置>/<场景名称>/`` 目录，无需事先在文件管理器中建文件夹。
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        scene: SimulatedScene,
        default_name: str | None = None,
        default_parent: str | Path | None = None,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings if settings is not None else QSettings(_SETTINGS_ORG, _SETTINGS_APP)
        self._target_dir: Path | None = None
        self._overwrite_existing = False

        self.setWindowTitle("保存场景")
        self.setModal(True)
        self.setMinimumWidth(560)

        parent_path = Path(default_parent).expanduser() if default_parent is not None else self._remembered_parent()
        scene_name = default_name or make_default_scene_name(scene.seed)

        layout = QVBoxLayout(self)

        info = QLabel(
            f"分辨率 {scene.camera.width}×{scene.camera.height} px"
            f" | 帧数 {scene.num_frames}"
            f" | 预计 TIFF 体积 {_format_bytes(scene.num_frames * scene.camera.width * scene.camera.height * 2)}"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()

        self.edit_parent = QLineEdit(str(parent_path))
        self.edit_parent.setClearButtonEnabled(True)
        btn_browse = QPushButton("浏览...")
        btn_browse.clicked.connect(self._browse_parent)
        parent_row = QWidget()
        parent_layout = QHBoxLayout(parent_row)
        parent_layout.setContentsMargins(0, 0, 0, 0)
        parent_layout.addWidget(self.edit_parent, stretch=1)
        parent_layout.addWidget(btn_browse)
        form.addRow("保存位置:", parent_row)

        self.edit_name = QLineEdit(scene_name)
        self.edit_name.setClearButtonEnabled(True)
        form.addRow("场景名称:", self.edit_name)

        self.lbl_target = QLabel()
        self.lbl_target.setWordWrap(True)
        self.lbl_target.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("将创建:", self.lbl_target)

        layout.addLayout(form)

        self.lbl_hint = QLabel()
        self.lbl_hint.setWordWrap(True)
        layout.addWidget(self.lbl_hint)

        content_hint = QLabel("保存内容：frames/*.tiff + metadata.json")
        content_hint.setStyleSheet("color: #666;")
        layout.addWidget(content_hint)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.btn_save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        self.btn_save.setText("保存")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.buttons.accepted.connect(self._on_save_clicked)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.edit_parent.textChanged.connect(self._refresh_state)
        self.edit_name.textChanged.connect(self._refresh_state)
        self._refresh_state()

    @property
    def target_dir(self) -> Path:
        """用户确认后的完整场景目录。"""
        if self._target_dir is None:
            raise RuntimeError("对话框尚未确认保存路径")
        return self._target_dir

    @property
    def overwrite_existing(self) -> bool:
        """用户是否确认覆盖已存在的非空场景目录。"""
        return self._overwrite_existing

    def _remembered_parent(self) -> Path:
        last = self._settings.value(_KEY_LAST_PARENT, "")
        if last:
            return Path(str(last)).expanduser()
        return default_output_root()

    def _parent_path(self) -> Path | None:
        text = self.edit_parent.text().strip()
        if not text:
            return None
        return Path(text).expanduser()

    def _destination(self) -> tuple[Path, SceneDestination]:
        name = self.edit_name.text()
        error = validate_scene_name(name)
        if error is not None:
            raise ValueError(error)

        parent = self._parent_path()
        if parent is None:
            raise ValueError("请填写保存位置。")
        parent = parent.resolve()
        if parent.exists() and not parent.is_dir():
            raise ValueError("保存位置不是文件夹。")

        # 保留目标的末级路径，以便检查同名目录链接或联接。
        target = parent / name
        return target, inspect_scene_destination(target)

    def _refresh_state(self) -> None:
        try:
            target, destination = self._destination()
        except (ValueError, OSError, RuntimeError) as exc:
            self.lbl_target.setText("—")
            self.btn_save.setEnabled(False)
            self.lbl_hint.setText(str(exc))
            self.lbl_hint.setStyleSheet("color: #c62828;")
            return

        self.lbl_target.setText(str(target))
        self.btn_save.setEnabled(True)
        if destination is SceneDestination.AVAILABLE:
            self.lbl_hint.setText("程序会自动创建该场景目录，无需提前建文件夹。")
            self.lbl_hint.setStyleSheet("color: #2e7d32;")
        else:
            self.lbl_hint.setText(
                "目标场景已存在，保存时会询问是否覆盖。"
                if destination is SceneDestination.SCENE
                else "目标路径已被占用，请使用其他场景名称。"
            )
            self.lbl_hint.setStyleSheet("color: #ef6c00;")

    def _browse_parent(self) -> None:
        try:
            start = (self._parent_path() or default_output_root()).resolve()
            while not start.is_dir() and start != start.parent:
                start = start.parent
        except (ValueError, OSError, RuntimeError):
            start = default_output_root().parent
        picked = QFileDialog.getExistingDirectory(self, "选择保存位置", str(start))
        if picked:
            self.edit_parent.setText(picked)

    def _on_save_clicked(self) -> None:
        try:
            target, destination = self._destination()
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "无法保存", str(exc))
            return

        overwrite = False
        if destination is not SceneDestination.AVAILABLE:
            box = QMessageBox(self)
            box.setWindowTitle("目标已存在")
            box.setIcon(QMessageBox.Icon.Question)
            box.setText("目标路径已被占用：")
            box.setInformativeText(str(target))
            btn_overwrite = None
            if destination is SceneDestination.SCENE:
                btn_overwrite = box.addButton("覆盖", QMessageBox.ButtonRole.DestructiveRole)
            btn_rename = box.addButton("自动改名", QMessageBox.ButtonRole.ActionRole)
            box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.exec()

            clicked = box.clickedButton()
            if btn_overwrite is not None and clicked is btn_overwrite:
                overwrite = True
            elif clicked is btn_rename:
                index = 2
                while lexists(target.with_name(f"{target.name}_{index}")):
                    index += 1
                self.edit_name.setText(f"{target.name}_{index}")
                return
            else:
                return

        self._target_dir = target
        self._overwrite_existing = overwrite
        self._settings.setValue(_KEY_LAST_PARENT, str(target.parent))
        self.accept()
