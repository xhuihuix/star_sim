"""右侧星点明细表：排序、筛选与 CSV 导出。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from star_sim.core.types import FrameStarTruth


_STAR_ID_COLUMN = 0
_PRIMARY_SNR_COLUMN = 4
_HEADERS = ("星号", "星等", "X", "Y", "峰值 SNR", "匹配 SNR")
_HEADER_TIPS = {
    0: "星表星号。点击表头可按星号排序。",
    1: "仪器等效星等。点击表头可按星等排序。",
    2: "当前帧真值 X 坐标 [px]。双击行可缩放并打开局部检查窗口。",
    3: "当前帧真值 Y 坐标 [px]。双击行可缩放并打开局部检查窗口。",
    4: "峰值 SNR：单像素峰值通量 / σ0（无噪声理想值），随亚像素位置变化；旧场景可能显示旧 L2 SNR。",
    5: "匹配滤波 SNR：用 PSF 匹配滤波后的总信噪比。旧场景缺少该值时显示 —。",
}
_CSV_HEADER = (
    "star_id",
    "mag",
    "x_px",
    "y_px",
    "snr_peak_or_legacy_l2",
    "snr_matched",
)


def snr_label(truth: FrameStarTruth) -> str:
    return "旧 L2 SNR" if truth.snr_matched_approx is None else _HEADERS[_PRIMARY_SNR_COLUMN]


class StarTableModel(QAbstractTableModel):
    """以 FrameStarTruth 为数据源的只读表模型。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._truth: FrameStarTruth | None = None
        self._columns = ()

    def set_truth(self, truth: FrameStarTruth | None) -> None:
        if truth is self._truth:
            return
        self.beginResetModel()
        self._truth = truth
        self._columns = () if truth is None else (
            truth.star_ids,
            truth.mags,
            truth.xy_true_px[:, 0],
            truth.xy_true_px[:, 1],
            truth.snr_peak_approx,
            truth.snr_matched_approx,
        )
        self.endResetModel()
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, _PRIMARY_SNR_COLUMN, _PRIMARY_SNR_COLUMN)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid() or self._truth is None:
            return 0
        return int(self._truth.star_ids.shape[0])

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(_HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation != Qt.Orientation.Horizontal:
            return super().headerData(section, orientation, role)
        if role == Qt.ItemDataRole.DisplayRole:
            if section == _PRIMARY_SNR_COLUMN and self._truth is not None:
                return snr_label(self._truth)
            return _HEADERS[section]
        if role == Qt.ItemDataRole.ToolTipRole:
            return _HEADER_TIPS.get(section)
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None

        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            value = self.value(index.row(), index.column())
            if value is None:
                return "—"
            return str(value) if index.column() == _STAR_ID_COLUMN else f"{value:.2f}"
        return None

    def value(self, row: int, column: int) -> int | float | None:
        values = self._columns[column]
        return None if values is None else values[row].item()


class _StarSortProxy(QSortFilterProxyModel):
    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:  # noqa: N802
        model = self.sourceModel()
        return self._sort_key(model.value(left.row(), left.column())) < self._sort_key(
            model.value(right.row(), right.column())
        )

    @staticmethod
    def _sort_key(value: int | float | None) -> tuple[bool, int | float]:
        if value is None or math.isnan(value):
            return True, 0
        return False, value


class StarTableWidget(QWidget):
    """带筛选、排序和 CSV 导出的星点表。"""

    starClicked = Signal(int)
    starActivated = Signal(int)
    csvExported = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frame_index = 0
        self._model = StarTableModel(self)
        self._proxy = _StarSortProxy(self)
        self._proxy.setSourceModel(self._model)
        self._proxy.setFilterKeyColumn(-1)
        self._proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._proxy.setDynamicSortFilter(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        filter_row = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("筛选星号 / 星等 / SNR...")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setToolTip("实时筛选当前帧星点表；匹配所有列。")
        self.filter_edit.textChanged.connect(self._apply_filter)
        self.btn_export = QPushButton("导出 CSV")
        self.btn_export.setToolTip("导出当前筛选和排序后的星点表。")
        self.btn_export.clicked.connect(self._on_export_clicked)
        filter_row.addWidget(self.filter_edit, stretch=1)
        filter_row.addWidget(self.btn_export)
        layout.addLayout(filter_row)

        self.table = QTableView()
        self.table.setModel(self._proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setToolTip(
            "点击行高亮星点；双击行缩放并打开局部归一化窗口。"
            "点击表头排序，上方输入框实时筛选。"
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.clicked.connect(self._on_clicked)
        self.table.doubleClicked.connect(self._on_double_clicked)
        layout.addWidget(self.table, stretch=1)

        self.lbl_count = QLabel("0 颗")
        self.lbl_count.setStyleSheet("color: #666;")
        layout.addWidget(self.lbl_count)

    @property
    def model(self) -> StarTableModel:
        return self._model

    @property
    def proxy(self) -> QSortFilterProxyModel:
        return self._proxy

    def set_truth(self, truth: FrameStarTruth | None, *, frame_index: int = 0) -> None:
        self._frame_index = int(frame_index)
        self._model.set_truth(truth)
        self._update_count()

    def _apply_filter(self, text: str) -> None:
        self._proxy.setFilterFixedString(text.strip())
        self._update_count()

    def _update_count(self) -> None:
        total = self._model.rowCount()
        shown = self._proxy.rowCount()
        if shown == total:
            self.lbl_count.setText(f"{total} 颗")
        else:
            self.lbl_count.setText(f"{shown} / {total} 颗")

    def _source_row(self, proxy_index) -> int:
        if not proxy_index.isValid():
            return -1
        return int(self._proxy.mapToSource(proxy_index).row())

    def _on_clicked(self, proxy_index) -> None:
        row = self._source_row(proxy_index)
        if row >= 0:
            self.starClicked.emit(row)

    def _on_double_clicked(self, proxy_index) -> None:
        row = self._source_row(proxy_index)
        if row >= 0:
            self.starActivated.emit(row)

    def _on_export_clicked(self) -> None:
        if self._model.rowCount() == 0:
            QMessageBox.information(self, "没有可导出的星点", "当前帧星点表为空。")
            return
        default_name = f"frame_{self._frame_index + 1:04d}_stars.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出星点 CSV", default_name, "CSV Files (*.csv)"
        )
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            saved = self.export_csv(path)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.csvExported.emit(str(saved))

    def export_csv(self, path: str | Path) -> Path:
        """导出当前筛选、排序视图为 UTF-8 CSV。"""
        target = Path(path)
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(_CSV_HEADER)
            for proxy_row in range(self._proxy.rowCount()):
                source_row = self._proxy.mapToSource(
                    self._proxy.index(proxy_row, 0)
                ).row()
                writer.writerow(self._model.value(source_row, col) for col in range(len(_CSV_HEADER)))
        return target
