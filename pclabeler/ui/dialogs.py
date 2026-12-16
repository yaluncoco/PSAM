"""Dialogs for Model Configuration, Category Editing, and LAZ Export Options."""

from __future__ import annotations

from typing import List, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from pclabeler.core.data_model import CategoryDef
from .controls import swatch
from pclabeler.segmentation.model_registry import ModelSpec


class ModelConfigDialog(QDialog):
    """Show model installation guide & configure external LAZ->LAZ inference command."""

    def __init__(self, spec: ModelSpec, parent=None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.setWindowTitle(f"模型说明与配置 — {spec.name}")
        self.resize(640, 480)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        header = QLabel(
            f"<b>{spec.name}</b> （{spec.role}）<br>"
            f"状态：{spec.status_label}<br>"
            f"适用数据：{spec.applicable_data}<br>"
            f"方法：{spec.description}<br>"
            f"运行环境：{spec.gpu_note}<br>"
            f"说明：{spec.metrics_summary}"
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        layout.addWidget(QLabel("安装与配置步骤："))
        self.txt_steps = QPlainTextEdit()
        self.txt_steps.setReadOnly(True)
        self.txt_steps.setPlainText(spec.install_steps)
        layout.addWidget(self.txt_steps, 1)

        if not spec.is_builtin:
            form = QFormLayout()
            self.edit_cmd = QLineEdit(spec.command_template)
            self.edit_cmd.setPlaceholderText(
                '例如：wsl python3 /path/infer.py --input "{input_laz}" --output "{output_laz}"'
            )
            form.addRow("外部推理命令模板：", self.edit_cmd)

            dir_row = QHBoxLayout()
            self.edit_cwd = QLineEdit(spec.working_dir)
            self.edit_cwd.setPlaceholderText("可选工作目录")
            btn_browse = QPushButton("浏览...")
            btn_browse.clicked.connect(self._browse_dir)
            dir_row.addWidget(self.edit_cwd, 1)
            dir_row.addWidget(btn_browse)
            form.addRow("工作目录：", dir_row)

            contract = QLabel(
                "插件契约：命令须读取 {input_laz}，并将结果写入 {output_laz}，"
                "保持点序与点数完全不变，且包含 tree_id、semantic_id（可选 confidence）字段。"
            )
            contract.setWordWrap(True)
            contract.setStyleSheet("color: #706f6b; font-size: 11px;")
            layout.addLayout(form)
            layout.addWidget(contract)
        else:
            self.edit_cmd = None
            self.edit_cwd = None

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
            if not spec.is_builtin
            else QDialogButtonBox.StandardButton.Close
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_dir(self) -> None:
        if self.edit_cwd is None:
            return
        d = QFileDialog.getExistingDirectory(self, "选择模型工作目录", self.edit_cwd.text().strip())
        if d:
            self.edit_cwd.setText(d)

    def get_config(self) -> Tuple[str, str]:
        if self.edit_cmd is None or self.edit_cwd is None:
            return "", ""
        return self.edit_cmd.text().strip(), self.edit_cwd.text().strip()


class CategoryEditorDialog(QDialog):
    """Manage semantic categories and colors (supports component/species extensions per §6.5)."""

    def __init__(self, categories: List[CategoryDef], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("管理语义类别与颜色")
        self.resize(480, 380)
        self._cats = [CategoryDef(**c.__dict__) for c in categories]

        layout = QVBoxLayout(self)
        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget, 1)

        add_row = QHBoxLayout()
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("输入新类别名称（如 Branch / Pine / Car）")
        btn_add = QPushButton("新增类别")
        btn_add.clicked.connect(self._add_cat)
        btn_color = QPushButton("修改颜色")
        btn_color.clicked.connect(self._recolor)
        add_row.addWidget(self.edit_name, 1)
        add_row.addWidget(btn_add)
        add_row.addWidget(btn_color)
        layout.addLayout(add_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh()

    def _refresh(self) -> None:
        self.list_widget.clear()
        for c in self._cats:
            item = QListWidgetItem(f"[{c.semantic_id}] {c.display_name}  RGB{c.color}")
            item.setIcon(swatch(c.color))
            item.setData(Qt.ItemDataRole.UserRole, c.semantic_id)
            self.list_widget.addItem(item)

    def _add_cat(self) -> None:
        name = self.edit_name.text().strip()
        if not name:
            return
        next_id = max([c.semantic_id for c in self._cats], default=0) + 1
        color = QColorDialog.getColor(QColor(80, 190, 240), self, "选择类别颜色")
        rgb = (color.red(), color.green(), color.blue()) if color.isValid() else (80, 190, 240)
        self._cats.append(CategoryDef(next_id, name, name, rgb, is_instance_class=True))
        self.edit_name.clear()
        self._refresh()

    def _recolor(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0 or row >= len(self._cats):
            return
        cat = self._cats[row]
        color = QColorDialog.getColor(QColor(*cat.color), self, f"修改「{cat.display_name}」颜色")
        if color.isValid():
            cat.color = (color.red(), color.green(), color.blue())
            self._refresh()

    def get_categories(self) -> List[CategoryDef]:
        return self._cats


class ExportLazOptionsDialog(QDialog):
    """Choose between exporting the working downsampled cloud or full-resolution back-mapped LAZ."""

    def __init__(
        self,
        has_full_res_source: bool,
        original_count: int,
        working_count: int,
        parent=None,
        *,
        replace_source_labels=False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("导出标注点云")
        self.resize(470, 230)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        self.rb_full = QRadioButton(f"保留原始记录  ·  {original_count:,} 点")
        self.rb_full.setEnabled(has_full_res_source)
        self.rb_retained = QRadioButton(f"保留工作点的原始记录  ·  {working_count:,} 点")
        self.rb_working = QRadioButton(f"精简工作点  ·  {working_count:,} 点")
        layout.addWidget(self.rb_full)
        exact = original_count == working_count
        text = (
            "逐行写入标注，保留原始精度、投影和采集字段。"
            if exact
            else "代表点按原始行号写入，其余点按体素近似回填。保留未改动的原标签，树冠边界需复核。"
        )
        if replace_source_labels and not exact:
            text = "全场重算后按新标注近似回填同一体素，不再混用原树号。树冠边界需复核。"
        if not has_full_res_source:
            text = "当前没有可对齐的 LAS / LAZ 源文件或原始行号。"
        for radio, desc in [
            (self.rb_full, text),
            (self.rb_retained, "只写出选中的代表行，保留原始精度、投影与采集字段，不向其他点传播。"),
            (self.rb_working, "导出当前工作点的世界坐标和标注字段，毫米精度。不含原始投影及其他自定义字段。"),
        ]:
            if radio is self.rb_retained and (exact or not has_full_res_source):
                radio.hide()
                continue
            if radio is not self.rb_full:
                layout.addWidget(radio)
            lbl = QLabel(desc)
            lbl.setObjectName("hint")
            lbl.setWordWrap(True)
            lbl.setIndent(23)
            layout.addWidget(lbl)
        (self.rb_full if has_full_res_source else self.rb_working).setChecked(True)
        layout.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def full_resolution(self) -> bool:
        return self.rb_full.isChecked()
