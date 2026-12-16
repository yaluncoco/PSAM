"""Choose independent dataset layouts and preview the actual training labels."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QCheckBox,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
)
from .controls import Combo, button, label, swatch
from ..core.training import FORMATS, training_classes, eligible, valid_scene, suggest_scene
from ..core.exchange import _classes


def frame_layout(parent, spacing=9):
    frame = QFrame()
    frame.setObjectName("popup")
    parent.addWidget(frame)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(spacing)
    return layout


def make_table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setShowGrid(False)
    table.verticalHeader().setDefaultSectionSize(29)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    return table


class TrainingDialog(QDialog):
    def __init__(self, cloud, categories, parent=None, profile="npz"):
        super().__init__(parent)
        self.setWindowTitle("导出训练数据  ·  PSAM")
        self.resize(822, min(586, self.screen().availableGeometry().height() - 65))
        self.setMinimumWidth(730)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 19, 24, 18)
        root.setSpacing(12)
        heading = QHBoxLayout()
        heading.addWidget(label("导出训练数据", "heroTitle"))
        heading.addStretch()
        heading.addWidget(label("合成示例" if cloud.source_path.startswith("demo:") else "当前工作点", "count"))
        root.addLayout(heading)
        ok = eligible(cloud)
        sem = cloud.semantic_id
        self.counts = [
            (c, int(np.count_nonzero(ok & (sem == c.semantic_id)))) for c in training_classes(categories)
        ]
        valid = sum(n for _, n in self.counts)
        self.valid = valid
        self.active = sum(n > 0 for _, n in self.counts)
        root.addWidget(
            label(
                f"{cloud.num_points:,} 个工作点    /    {valid:,} 个有效语义标签    /    {cloud.num_points - valid:,} 个忽略点     ·     不含抽稀前的额外回波",
                "hint",
            )
        )
        cards = QHBoxLayout()
        cards.setSpacing(13)
        root.addLayout(cards, 1)
        left = frame_layout(cards, 6)
        right = frame_layout(cards, 9)
        cards.setStretch(0, 9)
        cards.setStretch(1, 12)
        row = QHBoxLayout()
        left.addLayout(row)
        row.addWidget(label("选择格式", "heading"))
        row.addStretch()
        row.addWidget(label("可多选"))
        self.checks = {}

        def has_tree(*names):
            return (ok & (cloud.instance_id > 0) & np.isin(sem, _classes(categories, *names))).any()

        unavailable = {}
        if not has_tree("tree", "trunk"):
            unavailable["treelearn"] = "需要带编号的有效树木或树干。"
        if not has_tree("tree", "trunk", "wood", "leaf"):
            unavailable["satv2"] = "需要带编号的有效树木或组件。"
        if cloud.source_schema != "forest-patches-1" or cloud.parent_rows is None:
            unavailable["patch"] = "需要含原始清单和双 NPY 的 forest-patches-1 切块。"
        if max(cloud.instance_id.max(initial=0), sem.max(initial=0)) > 65535:
            unavailable["kitti"] = "语义或实例编号超出 16 位，不能无损导出。"
        for key, (title, ext, help_text) in FORMATS.items():
            row = QHBoxLayout()
            box = QCheckBox(title)
            box.setMinimumHeight(25)
            box.setToolTip(unavailable.get(key, help_text))
            box.setEnabled(key not in unavailable)
            self.checks[key] = box
            row.addWidget(box)
            row.addStretch()
            tag = label(ext if key not in unavailable else "条件不足")
            tag.setToolTip(box.toolTip())
            row.addWidget(tag)
            left.addLayout(row)
            box.toggled.connect(lambda checked, k=key: self._changed(k, checked))
        left.addStretch()
        self.detail = label("", "hint", True)
        self.detail.setMinimumHeight(53)
        left.addWidget(self.detail)
        fields = QHBoxLayout()
        fields.addWidget(label("场景名", "value"))
        self.scene = QLineEdit(suggest_scene(cloud))
        self.scene.setMaxLength(64)
        self.scene.setToolTip("字母或数字开头，只用英文、数字、短横线和下划线。不同样地请用不同名称。")
        fields.addWidget(self.scene, 2)
        self.split = Combo()
        self.split.setMinimumWidth(109)
        for s, t in [("train", "训练"), ("val", "验证"), ("test", "测试")]:
            self.split.addItem(f"{t}  {s}", s)
        self.split.setToolTip("按场景划分；不会把同一片林地随机拆成训练点和验证点。")
        fields.addWidget(self.split, 1)
        right.addLayout(fields)
        right.addSpacing(4)
        row = QHBoxLayout()
        row.addWidget(label("通用语义映射", "heading"))
        row.addStretch()
        self.compact = QCheckBox("仅保留出现的类")
        row.addWidget(self.compact)
        right.addLayout(row)
        self.table = make_table(["训练码", "工程号", "类别", "有效点"])
        h = self.table.horizontalHeader()
        for i, size in [(0, 57), (1, 56), (3, 95)]:
            h.setSectionResizeMode(i, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(i, size)
        right.addWidget(self.table, 1)
        self.map_hint = label("", "hint", True)
        self.map_hint.setMinimumHeight(47)
        right.addWidget(self.map_hint)
        self.status = label("", "hint", True)
        footer = QHBoxLayout()
        footer.addWidget(self.status, 1)
        root.addLayout(footer)
        cancel = button("取消")
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        self.save = button("导出 ZIP…", "primary", "export", "white")
        self.save.setMinimumWidth(133)
        footer.addWidget(self.save)
        self.save.clicked.connect(self.accept)
        self.scene.textChanged.connect(self._update)
        self.compact.toggled.connect(self._mapping)
        self.checks[profile if profile not in unavailable else "npz"].setChecked(True)
        self._mapping()

    @property
    def selected(self):
        return [k for k, box in self.checks.items() if box.isChecked()]

    def _mapping(self):
        self.table.setRowCount(0)
        for c, count in self.counts:
            if not count and self.compact.isChecked():
                continue
            i = self.table.rowCount()
            self.table.insertRow(i)
            for j, text in enumerate((str(i), str(c.semantic_id), c.display_name.split(" (")[0], f"{count:,}")):
                item = QTableWidgetItem(text)
                item.setToolTip(c.display_name)
                if j == 2:
                    item.setIcon(swatch(c.color))
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)
        self.map_hint.setText(
            "仅对通用格式生效。多场景训练须共用同一类别顺序，建议关闭此选项。"
            if self.compact.isChecked()
            else "通用格式从 0 编码，−1 忽略。专用格式另附各自的标签映射。噪声、离群及禁训点不参与训练。"
        )
        self._update()

    def _changed(self, key, checked):
        keys = self.selected
        focus = key if checked else (keys[-1] if keys else None)
        self.detail.setText(FORMATS[focus][2] if focus else "勾选一种或多种格式，保存到同一个压缩包。")
        self._update()

    def _update(self):
        keys = self.selected
        problem = ""
        if not self.valid:
            problem = "没有可训练的语义标签。请先确认标注。"
        elif not keys:
            problem = "请至少选择一种格式。"
        elif not valid_scene(self.scene.text()):
            problem = "场景名须以字母或数字开头，仅用英文、数字、- 和 _。"
        elif "h5" in keys and self.table.rowCount() > 256:
            problem = "HDF5 最多支持 256 类。"
        self.save.setEnabled(not problem)
        self.status.setText(
            problem
            or f"已选 {len(keys)} 种格式   ·   "
            + ("仅有一个有效类，建议补充其他类别。" if self.active == 1 else "附类别表、读取脚本与点序说明")
        )
