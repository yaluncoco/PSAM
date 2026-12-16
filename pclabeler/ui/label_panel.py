"""Semantic targets, searchable instances and synchronized multi-selection."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal, QSignalBlocker, QItemSelectionModel, QSize
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pclabeler.core.data_model import CategoryDef, InstanceRecord, instance_palette_color
from pclabeler.core.scores import CROWN_MARGIN, MIXED, STEM_MARGIN
from .controls import badge, Combo, button, icon, label, swatch


_SCORE, _REVIEW = 4, 5
_SCORE_HINTS = {
    STEM_MARGIN: "SLAM 距离评分：越低，点到最近两棵树干的距离越接近。不是类别概率。",
    CROWN_MARGIN: "分配评分：综合相邻树干的距离差和冠幅范围。不是类别概率。",
    MIXED: "包含不同来源的评分，不合并判断置信度。",
}


def _review_label(flag):
    if not flag:
        return ""
    if "、" in flag:
        return "多项"
    if flag.startswith("疑似双干"):
        return "双干"
    return {"含高空离群点": "离群", "疑似欠分割/粘连": "粘连", "低置信度": "低分"}.get(flag, "复核")


class _Value(QTableWidgetItem):
    def __init__(self, text, value):
        super().__init__(text)
        self.setData(Qt.ItemDataRole.UserRole, value)

    def __lt__(self, other):
        return self.data(Qt.ItemDataRole.UserRole) < other.data(Qt.ItemDataRole.UserRole)


class LabelPanel(QWidget):
    active_category_changed = pyqtSignal(int)
    preset_requested = pyqtSignal(str)
    edit_categories_requested = pyqtSignal()
    instances_selected = pyqtSignal(list)
    change_category_requested = pyqtSignal(list, int)
    delete_instances_requested = pyqtSignal(list)
    merge_instances_requested = pyqtSignal(list)
    split_instance_requested = pyqtSignal(int)
    focus_instance_requested = pyqtSignal(int)

    def __init__(self, categories: list[CategoryDef], parent=None):
        super().__init__(parent)
        self._records = {}
        self._qc_count = 0
        self._has_scores = False
        self.measurements = {}
        self._preview_locked = False
        self._cat_map = {}
        self.setObjectName("side")
        self.setMinimumWidth(265)
        self.setMaximumWidth(440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(2)
        layout.addWidget(splitter)
        cats, objects = QWidget(), QWidget()
        splitter.addWidget(cats)
        splitter.addWidget(objects)
        cl = QVBoxLayout(cats)
        cl.setContentsMargins(0, 0, 0, 6)
        top = QHBoxLayout()
        top.addWidget(label("标注类别", "heading"))
        top.addStretch()
        self.btn_edit_cat = button("管理", "link", "edit", "#575753")
        self.btn_edit_cat.clicked.connect(self.edit_categories_requested.emit)
        top.addWidget(self.btn_edit_cat)
        cl.addLayout(top)
        self.combo_preset = Combo()
        self.combo_preset.addItem(badge("tree"), "森林样地", "forest")
        self.combo_preset.addItem(badge("cube"), "通用物体", "general")
        self.combo_preset.activated.connect(lambda: self.preset_requested.emit(self.combo_preset.currentData()))
        cl.addWidget(self.combo_preset)
        self.list_cats = QListWidget(objectName="categories")
        self.list_cats.setIconSize(QSize(14, 14))
        self.list_cats.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_cats.setMinimumHeight(50)
        self.list_cats.currentRowChanged.connect(lambda: self.active_category_changed.emit(self.active_semantic_id))
        cl.addWidget(self.list_cats)
        il = QVBoxLayout(objects)
        il.setContentsMargins(0, 10, 0, 0)
        il.setSpacing(9)
        title = QHBoxLayout()
        title.addWidget(label("实例", "heading"))
        self.lbl_inst_count = label("0", "count")
        title.addWidget(self.lbl_inst_count)
        title.addStretch(1)
        self.chk_qc_only = QCheckBox("仅待复核")
        self.chk_qc_only.setToolTip("仅显示有分割复核提示的实例。悬停查看原因，不影响类别或导出范围。")
        self.chk_qc_only.toggled.connect(lambda: self._refresh_table())
        title.addWidget(self.chk_qc_only)
        il.addLayout(title)
        self.edit_search = QLineEdit()
        self.edit_search.setClearButtonEnabled(True)
        self.edit_search.addAction(icon("search", "#858581"), QLineEdit.ActionPosition.LeadingPosition)
        self.edit_search.setPlaceholderText("搜索 ID、类别、树种或复核原因")
        self.edit_search.textChanged.connect(lambda: self._refresh_table())
        il.addWidget(self.edit_search)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "类别", "高 (m)", "点数", "评分", "复核"])
        self.table.horizontalHeaderItem(1).setToolTip("当前实例点数最多的语义类别，与检测方法和复核提示无关。")
        self.table.horizontalHeaderItem(_SCORE).setToolTip(
            "实例内的平均分配评分，可点击排序。不同方法的评分不能直接比较。"
        )
        self.table.horizontalHeaderItem(_REVIEW).setToolTip("分割复核原因，悬停查看详情。与胸径测量的严检独立。")
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(80)
        self.table.setIconSize(QSize(13, 13))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(31)
        hdr = self.table.horizontalHeader()
        hdr.setMinimumSectionSize(38)
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.cellDoubleClicked.connect(lambda r, _: self.focus_instance_requested.emit(self._id_at(r)))
        self.empty = label("尚无实例\n运行自动标注或点击分割", "subtle")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        blank = QVBoxLayout(self.table.viewport())
        blank.setContentsMargins(0, 0, 0, 0)
        blank.addWidget(self.empty)
        il.addWidget(self.table, 1)
        self.details = label("", "details", wrap=True)
        details = QHBoxLayout()
        details.addWidget(self.details, 1)
        self.btn_isolate = button("", "plain", "ghost", "#575753")
        self.btn_isolate.setCheckable(True)
        self.btn_isolate.setToolTip("仅显示所选实例 / 返回全景  I")
        details.addWidget(self.btn_isolate)
        il.addLayout(details)
        ed = QHBoxLayout()
        self.btn_reclass = button("改类别")
        self.btn_merge = button("合并")
        self.btn_split = button("拆分")
        self.btn_reclass.setToolTip("改为上方选中的类别")
        self.btn_merge.setToolTip("Ctrl 多选后合并到最小 ID")
        self.btn_split.setToolTip("沿水平主轴拆成两个实例")
        self.btn_reclass.clicked.connect(
            lambda: self.change_category_requested.emit(self.selected_instance_ids(), self.active_semantic_id)
        )
        self.btn_merge.clicked.connect(lambda: self.merge_instances_requested.emit(self.selected_instance_ids()))
        self.btn_split.clicked.connect(lambda: self.split_instance_requested.emit(self.selected_instance_ids()[0]))
        for b in (self.btn_reclass, self.btn_merge, self.btn_split):
            ed.addWidget(b, 1)
        il.addLayout(ed)
        row = QHBoxLayout()
        self.btn_focus = button("聚焦  F", "", "target")
        self.btn_delete = button("删除  Del", "danger", "trash", "#b5484e")
        self.btn_focus.clicked.connect(lambda: self.focus_instance_requested.emit(self.selected_instance_ids()[0]))
        self.btn_delete.clicked.connect(lambda: self.delete_instances_requested.emit(self.selected_instance_ids()))
        row.addWidget(self.btn_focus, 1)
        row.addWidget(self.btn_delete, 1)
        il.addLayout(row)
        splitter.setSizes([270, 490])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self.set_categories(categories)

    @property
    def active_semantic_id(self):
        item = self.list_cats.currentItem()
        return int(item.data(Qt.ItemDataRole.UserRole)) if item else 1

    def set_categories(self, categories):
        selected = self.active_semantic_id
        self._cat_map = {c.semantic_id: c for c in categories}
        new_preset = int(any(c.name == "Object" for c in categories))
        # Defaults differ: 2 means ground in forest data, but tree in general data.
        if getattr(self, "_preset", None) != new_preset:
            selected = 1
        self._preset = new_preset
        with QSignalBlocker(self.list_cats):
            self.list_cats.clear()
            row = 0
            for cat in categories:
                if not cat.semantic_id:
                    continue
                item = QListWidgetItem(swatch(cat.color), cat.display_name)
                item.setData(Qt.ItemDataRole.UserRole, cat.semantic_id)
                item.setToolTip(f"{cat.semantic_id}  ·  {cat.display_name}")
                if selected == cat.semantic_id:
                    row = self.list_cats.count()
                self.list_cats.addItem(item)
            self.list_cats.setCurrentRow(row)
        self.combo_preset.setCurrentIndex(new_preset)
        self._refresh_table()

    def set_instances(self, records: list[InstanceRecord], keep_selection=()):
        self._records = {r.instance_id: r for r in records}
        self._refresh_table(keep_selection)

    def _id_at(self, row):
        return int(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole))

    def selected_instance_ids(self):
        return [self._id_at(idx.row()) for idx in self.table.selectionModel().selectedRows()]

    def clear_filters(self):
        with QSignalBlocker(self.edit_search), QSignalBlocker(self.chk_qc_only):
            self.edit_search.clear()
            self.chk_qc_only.setChecked(False)

    def select_instances_external(self, ids):
        targets = set(ids)
        if targets - {self._id_at(i) for i in range(self.table.rowCount())}:
            self.clear_filters()
            self._refresh_table(ids)
            return
        self._select(targets)

    def _select(self, targets):
        sm = self.table.selectionModel()
        flags = QItemSelectionModel.SelectionFlag
        first = None
        with QSignalBlocker(self.table):
            sm.clearSelection()
            if targets:
                for i in range(self.table.rowCount()):
                    if self._id_at(i) in targets:
                        sm.select(self.table.model().index(i, 0), flags.Select | flags.Rows)
                        if first is None:
                            first = self.table.item(i, 0)
            if first is not None:
                self.table.scrollToItem(first)
        self._selection_changed()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_columns()

    def _sync_columns(self):
        # Give actual review reasons priority on narrow panels. Scores remain in the tooltip.
        show_score = self._has_scores and (not self._qc_count or self.width() >= 360)
        for col, show in ((_SCORE, show_score), (_REVIEW, bool(self._qc_count))):
            if not show and self.table.horizontalHeader().sortIndicatorSection() == col:
                self.table.sortItems(0, Qt.SortOrder.AscendingOrder)
            self.table.setColumnHidden(col, not show)

    def _refresh_table(self, keep_selection=None):
        selected = set(self.selected_instance_ids() if keep_selection is None else keep_selection)
        query = self.edit_search.text().casefold().strip()
        self._qc_count = sum(bool(r.qc_flag) for r in self._records.values())
        self._has_scores = any(r.score_kind in (STEM_MARGIN, CROWN_MARGIN) for r in self._records.values())
        if not self._qc_count:
            with QSignalBlocker(self.chk_qc_only):
                self.chk_qc_only.setChecked(False)
        self.chk_qc_only.setEnabled(bool(self._qc_count))
        self.chk_qc_only.setText(f"仅待复核  {self._qc_count}")
        qc_only = self.chk_qc_only.isChecked()
        filtered = []
        for rec in self._records.values():
            if qc_only and not rec.qc_flag:
                continue
            cat = self._cat_map.get(rec.semantic_id)
            name = cat.display_name if cat else f"C{rec.semantic_id}"
            review = _review_label(rec.qc_flag)
            if query and query not in f"{rec.instance_id} {name} {review} {rec.qc_flag} {rec.species}".casefold():
                continue
            filtered.append((rec, name.split(" (")[0], review))
        total = len(self._records)
        self.lbl_inst_count.setText(f"{len(filtered)} / {total}" if query or qc_only else str(total))
        self.empty.setText("没有匹配的实例" if total else "尚无实例\n运行自动标注或点击分割")
        self.empty.setVisible(not filtered)
        with QSignalBlocker(self.table):
            self.table.setSortingEnabled(False)
            self.table.clearSelection()
            self._sync_columns()
            self.table.setRowCount(len(filtered))
            for i, (rec, name, review) in enumerate(filtered):
                iid = _Value(str(rec.instance_id), rec.instance_id)
                iid.setIcon(swatch(instance_palette_color(rec.instance_id), 7))
                t = self.measurements.get(rec.instance_id)
                h = t["height_m"] if t else rec.height_m
                scored = rec.score_kind in (STEM_MARGIN, CROWN_MARGIN)
                qc = _Value(review or "—", rec.qc_flag)
                if review:
                    qc.setForeground(QColor("#9a500e"))
                items = [
                    iid,
                    _Value(name, name),
                    _Value(f"{h:.1f}" if h is not None else "—", h if h is not None else -1),
                    _Value(f"{rec.point_count:,}", rec.point_count),
                    _Value(f"{rec.confidence:.2f}" if scored else "—", rec.confidence if scored else -1),
                    qc,
                ]
                tooltip = (
                    f"#{rec.instance_id}  {name}  ·  {rec.point_count:,} 点\n{self._metrics(rec, tooltip=True)}"
                )
                for j, item in enumerate(items):
                    item.setToolTip(tooltip)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(i, j, item)
            self.table.setSortingEnabled(True)
        self._select(selected)

    def set_measurements(self, report):
        self.measurements = {t["id"]: t for t in report["trees"]} if report else {}
        if self._records:
            self._refresh_table()

    def _metrics(self, rec, *, tooltip=False):
        t = self.measurements.get(rec.instance_id)
        if t:

            def value(k, unit, d=1):
                return f"{t[k]:.{d}f} {unit}" if t[k] is not None else "—"

            text = f"冠幅 {value('crown_diameter_m', 'm')}   胸径 {value('dbh_cm', 'cm')}"
            if t["stem_volume_m3"] is not None:
                text += f"\n干材积 {value('stem_volume_m3', 'm³', 3)}  ·  {t['volume_basis']}"
            elif t["candidate_dbh_cm"] is not None and t["dbh_cm"] is None:
                text += f"\n候选胸径 {value('candidate_dbh_cm', 'cm')}  ·  仅供参考"
        else:
            text = f"{rec.point_count:,} 点   ·   高度跨度 {rec.height_m:.1f} m"
        if rec.qc_flag:
            reason = (
                rec.qc_flag
                if tooltip
                else self.fontMetrics().elidedText(
                    rec.qc_flag, Qt.TextElideMode.ElideRight, max(110, self.width() - 128)
                )
            )
            text += f"\n分割复核：{reason}"
        if tooltip:
            if rec.score_kind == MIXED:
                text += "\n" + _SCORE_HINTS[MIXED]
            elif rec.score_kind in _SCORE_HINTS:
                text += f"\n评分 {rec.confidence:.3f}  ·  {_SCORE_HINTS[rec.score_kind]}"
            elif "低置信度" in rec.qc_flag:
                text += f"\n平均置信度 {rec.confidence:.3f}"
        return text

    def set_preview_lock(self, active, existing=False):
        self._preview_locked = active
        self.btn_edit_cat.setEnabled(not active)
        self.combo_preset.setEnabled(not active)
        self.list_cats.setEnabled(not existing)
        if active:
            self.btn_isolate.setChecked(False)
        self._sync_edit_actions(len(self.selected_instance_ids()))

    def _sync_edit_actions(self, n):
        editable = not self._preview_locked
        self.btn_isolate.setEnabled(editable and n > 0)
        self.btn_reclass.setEnabled(editable and n > 0)
        self.btn_delete.setEnabled(editable and n > 0)
        self.btn_merge.setEnabled(editable and n >= 2)
        self.btn_split.setEnabled(editable and n == 1)
        self.btn_focus.setEnabled(editable and n == 1)

    def _selection_changed(self):
        ids = self.selected_instance_ids()
        n = len(ids)
        if not n:
            self.btn_isolate.setChecked(False)
        self._sync_edit_actions(n)
        if n == 1:
            self.details.setText(f"#{ids[0]}    {self._metrics(self._records[ids[0]])}")
        else:
            self.details.setText(f"已选 {n} 个实例" if n else "双击聚焦   ·   Ctrl 多选")
        self.instances_selected.emit(ids)
