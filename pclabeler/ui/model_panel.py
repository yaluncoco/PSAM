"""Task-oriented tools for batch segmentation and interactive refinement."""

from __future__ import annotations

from PyQt6.QtCore import Qt, QRectF, QSize, pyqtSignal, QSignalBlocker, QTimer
from PyQt6.QtGui import QColor, QPen, QPainter
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
    QFrame,
)

from pclabeler.segmentation.click_segmenter import ClickSegmentParams
from pclabeler.segmentation.model_registry import ModelSpec, detect_local_treelearn_command
from .controls import badge, Combo, button, icon, label, FloatField, IntField, StatusText


_HINTS = {
    "segmentanytree_v2": "外部推理 · 需 16 GB 以上显存",
    "treex_mls": "手持扫描 · 树干截面生长",
    "treex_uls": "低空扫描 · 需树干回波",
    "slam_forest": "档案原法 · 胸径验证树干",
    "axis_forest": "逐层拟合倾斜树干",
    "geometric_forest": "树干清晰的手持扫描",
    "csf_voronoi_forest": "山地、起伏林地",
    "watershed_chm_forest": "无人机与俯视冠层",
    "geometric_general": "分离的独立物体",
    "stem_paths": "交叠树冠与偏斜枝干",
    "voxel_dbscan": "含噪声的通用物体",
    "treelearn": "移动激光扫描 · 含小树",
    "treelearn_tls": "地面站扫 · 多样地微调",
}


class ModelRow(QStyledItemDelegate):
    """Two-line selectable rows; state is textual, not just a colored dot."""

    def paint(self, p, opt, index):
        spec = index.data(Qt.ItemDataRole.UserRole)
        selected = index.row() == self.parent().currentRow()
        r = QRectF(opt.rect).adjusted(1, 2, -1, -2)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#e8e8e5"), 1) if selected else Qt.PenStyle.NoPen)
        if selected or opt.state & opt.state.State_MouseOver:
            p.setBrush(QColor("#eaeae7" if selected else "#f0f0ed"))
            p.drawRoundedRect(r, 11, 11)
        x, y = r.x() + 13, r.center().y()
        p.setBrush(QColor("#2d2d2a" if selected else "#ffffff"))
        p.setPen(QPen(QColor("#2d2d2a" if selected else "#c6c6c3"), 1.3))
        p.drawEllipse(QRectF(x - 5, y - 5, 10, 10))
        if selected:
            p.setBrush(QColor("white"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(x - 2, y - 2, 4, 4))
        ready = spec.status == "ready"
        tag = (
            (
                "CPU"
                if spec.is_builtin or spec.model_id.startswith("treex_")
                else ("GPU" if spec.model_id.startswith("treelearn") else "外部")
            )
            if ready
            else ("预留" if spec.status == "reserved" else "配置")
        )
        p.setPen(QColor("#191918" if selected else "#292927"))
        font = opt.font
        font.setPixelSize(13)
        font.setBold(True)
        p.setFont(font)
        align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        p.drawText(
            QRectF(x + 14, y - 19, r.width() - 70, 21),
            align,
            p.fontMetrics().elidedText(spec.name, Qt.TextElideMode.ElideRight, int(r.width() - 70)),
        )
        font.setBold(False)
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(QColor("#73736f"))
        hint = _HINTS.get(spec.model_id, spec.role)
        p.drawText(
            QRectF(x + 14, y + 1, r.width() - 40, 18),
            align,
            p.fontMetrics().elidedText(hint, Qt.TextElideMode.ElideRight, int(r.width() - 40)),
        )
        font.setFamily("Segoe UI" if ready and tag != "外部" else "Microsoft YaHei UI")
        font.setBold(True)
        p.setFont(font)
        p.setPen(
            QColor("#41413e" if selected else "#757571" if tag == "CPU" else "#996044" if ready else "#94611a")
        )
        p.drawText(
            QRectF(r.right() - 42, y - 19, 33, 21), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tag
        )
        p.restore()


class ModelPanel(QWidget):
    model_changed = pyqtSignal(str)
    run_full_scene_clicked = pyqtSignal(str, dict, bool)
    configure_model_clicked = pyqtSignal(str)
    click_mode_toggled = pyqtSignal(bool)
    click_params_changed = pyqtSignal(object)
    confirm_preview_clicked = pyqtSignal()
    cancel_preview_clicked = pyqtSignal()
    encode_scene_clicked = pyqtSignal()
    prompt_model_changed = pyqtSignal()
    prompt_polarity_changed = pyqtSignal(bool)
    prompt_undo = pyqtSignal()
    prompt_redo = pyqtSignal()
    prompt_focus = pyqtSignal()
    chm_prior_toggled = pyqtSignal(bool)
    show_chm_peaks_toggled = pyqtSignal(bool)

    def __init__(self, models: dict[str, ModelSpec], parent=None):
        super().__init__(parent)
        self._models = models
        self._active_model_id = "geometric_forest"
        self._param_widgets = {}
        self._saved_params = {}
        self._has_cloud = False
        self._has_result = False
        self._target_class = "树木"
        self._encoders = {
            name: tls
            for name, tls in [("TreeLearn · MLS", False), ("TreeLearn · TLS", True)]
            if detect_local_treelearn_command(tls=tls) is not None
        }
        self._preview_active = False
        self._editing_existing = False
        self._prepared = False
        self.setObjectName("side")
        self.setMinimumWidth(242)
        self.setMaximumWidth(380)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 15, 14, 14)
        outer.setSpacing(13)
        tabs = QFrame(objectName="tabs")
        row = QHBoxLayout(tabs)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.btn_auto = button("自动标注", "tab", "layers")
        self.btn_click_mode = button("点击分割", "tab", "cursor")
        self.btn_click_mode.setToolTip("切换点击分割模式  C")
        for btn in (self.btn_auto, self.btn_click_mode):
            btn.setCheckable(True)
            row.addWidget(btn, 1)
        self.btn_auto.setChecked(True)
        self.btn_auto.clicked.connect(lambda: self.btn_click_mode.setChecked(False))
        self.btn_auto.clicked.connect(lambda: self.btn_auto.setChecked(not self.btn_click_mode.isChecked()))
        self.btn_click_mode.toggled.connect(self._set_mode)
        outer.addWidget(tabs)
        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        self.pages.addWidget(self._batch_page())
        self.pages.addWidget(self._click_page())
        self.refresh_model_list_labels()
        self.set_cloud_ready(False)

    def _set_mode(self, on):
        if on and not self._preview_active:
            # Carry an explicit batch choice into the click workflow, without
            # resetting the user's last click model on every mode toggle.
            if getattr(self, "_last_batch", None) != self._active_model_id:
                mid = self._active_model_id
                if mid.startswith("treelearn"):
                    mid += "_vote"
                elif mid in ("geometric_general", "voxel_dbscan"):
                    mid = "general"
                choice = self.encoder.findData(mid)
                if choice >= 0:
                    self.encoder.setCurrentIndex(choice)
                self._last_batch = self._active_model_id
        self.btn_auto.setChecked(not on)
        self.pages.setCurrentIndex(int(on))
        self.click_mode_toggled.emit(on)

    def _batch_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        top = QHBoxLayout()
        top.addWidget(label("分割模型", "heading"))
        top.addStretch()
        self.combo_model_cat = Combo()
        self.combo_model_cat.setFixedWidth(123)
        self.combo_model_cat.currentIndexChanged.connect(self._populate)
        top.addWidget(self.combo_model_cat)
        layout.addLayout(top)
        self.model_list = QListWidget(objectName="models")
        self.model_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.model_list.setMouseTracking(True)
        self.model_list.setItemDelegate(ModelRow(self.model_list))
        self.model_list.setMinimumHeight(82)
        self.model_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.model_list.currentRowChanged.connect(self._select)
        self.model_list.itemDoubleClicked.connect(lambda: self.configure_model_clicked.emit(self.active_model_id))
        layout.addWidget(self.model_list, 3)
        line = QHBoxLayout()
        self.btn_params = button("模型参数", "plain", "down")
        self.btn_params.setCheckable(True)
        self.btn_params.toggled.connect(self._toggle_params)
        self.btn_config = button("说明与配置", "link")
        self.btn_config.clicked.connect(lambda: self.configure_model_clicked.emit(self.active_model_id))
        line.addWidget(self.btn_params)
        line.addStretch()
        line.addWidget(self.btn_config)
        layout.addLayout(line)
        self.param_area = QScrollArea()
        self.param_area.setWidgetResizable(True)
        self.param_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.param_area.setMinimumHeight(90)
        self.param_area.hide()
        self.param_box = QWidget()
        self.param_area.setWidget(self.param_box)
        self.param_form = QFormLayout(self.param_box)
        self.param_form.setContentsMargins(1, 0, 8, 0)
        self.param_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.param_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.param_form.setVerticalSpacing(6)
        layout.addWidget(self.param_area, 2)
        self.lbl_result = StatusText()
        self.lbl_result.setObjectName("hint")
        self.lbl_result.hide()
        layout.addWidget(self.lbl_result)
        self.chk_preserve = QCheckBox("本次只补标，保留已有实例")
        self.chk_preserve.setToolTip(
            "只处理未分配实例的点，保留已有实例的类别与置信度。仅本次生效，切换模型后恢复全场重算。"
        )
        self.chk_preserve.hide()
        self.chk_preserve.toggled.connect(self._update_run_button)
        layout.addWidget(self.chk_preserve)
        self.btn_run_full = button("运行自动标注", "primary", "play", "white")
        self.btn_run_full.setStyleSheet("padding: 9px 6px;")
        self.btn_run_full.clicked.connect(self._run)
        layout.addWidget(self.btn_run_full)
        return page

    def _click_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        cl = QVBoxLayout(body)
        cl.setContentsMargins(1, 2, 5, 4)
        cl.setSpacing(10)
        row = QHBoxLayout()
        row.addWidget(label("点选修正", "heading"))
        row.addStretch()
        self.lbl_prompts = label("等待起点", "count")
        row.addWidget(self.lbl_prompts)
        cl.addLayout(row)
        tools = QHBoxLayout()
        self.polarity = QButtonGroup(self)
        self.btn_positive = button("补选", "addPrompt", "plus", "#088261")
        self.btn_negative = button("排除", "cutPrompt", "minus", "#c84949")
        self.btn_positive.setToolTip("默认左键补选，Shift + 左键可临时补选")
        self.btn_negative.setToolTip("左键改为排除；也可直接单击右键或 Alt + 左键")
        for btn in (self.btn_positive, self.btn_negative):
            btn.setCheckable(True)
            self.polarity.addButton(btn)
            tools.addWidget(btn, 1)
        self.btn_positive.setChecked(True)
        self.btn_negative.toggled.connect(self.prompt_polarity_changed.emit)
        self.btn_negative.toggled.connect(self._update_guide)
        cl.addLayout(tools)
        self.lbl_guide = label("", "hint", True)
        cl.addWidget(self.lbl_guide)
        self.lbl_point = label("", "subtle")
        self.lbl_point.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_point.hide()
        cl.addWidget(self.lbl_point)
        self.btn_revisit = button("回到点选视角   G", "link", "target")
        self.btn_revisit.setToolTip("回到最后一个提示的相机位置，不改变选区。  G")
        self.btn_revisit.hide()
        cl.addWidget(self.btn_revisit)
        cl.addSpacing(4)
        row = QHBoxLayout()
        row.addWidget(label("修正范围", "heading"))
        row.addStretch()
        self.lbl_extent = label("", "subtle")
        row.addWidget(self.lbl_extent)
        cl.addLayout(row)
        extent = QHBoxLayout()
        self.ranges = QButtonGroup(self)
        for title, cm in [("智能", 0), ("精细", 55), ("标准", 160), ("大片", 360)]:
            b = button(title, "reach")
            b.setCheckable(True)
            b.setToolTip(
                f"下一次修正最多沿连通枝叶扩展 {cm / 100:g} 米，不改变历史提示"
                if cm
                else "自动寻找枝叶边界；点错并进来的邻树树干可整棵排除。"
            )
            self.ranges.addButton(b, cm)
            extent.addWidget(b, 1)
        self.lbl_extent_tip = label("", "subtle", True)
        self.ranges.idToggled.connect(self._extent_changed)
        cl.addLayout(extent)
        cl.addWidget(self.lbl_extent_tip)
        line = QFrame(objectName="hairline")
        line.setFixedHeight(1)
        cl.addSpacing(3)
        cl.addWidget(line)
        cl.addSpacing(3)
        self.model_heading = label("首点模型", "heading")
        cl.addWidget(self.model_heading)
        self.edit_info = QWidget()
        info = QVBoxLayout(self.edit_info)
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(8)
        self.original_count = label("", "hint")
        self.change_summary = label("", "value", True)
        info.addWidget(self.original_count)
        info.addWidget(self.change_summary)
        info.addWidget(label("未改动点保留原有置信度，其他实例已锁定。", "subtle", True))
        cl.addWidget(self.edit_info)
        self.encoder = Combo()
        for title, mid in [
            ("树干竞争 · CPU", "geometric_forest"),
            ("SLAM 单木 · 档案法", "slam_forest"),
            ("分层树轴 · CPU", "axis_forest"),
            ("枝干路径 · CPU", "stem_paths"),
            ("坡地单木 · CPU", "csf_voronoi_forest"),
            ("冠层分水岭 · CPU", "watershed_chm_forest"),
            ("局部连通 · CPU", "local"),
            *(
                (name + " · 混合", "treelearn_tls_vote" if tls else "treelearn_vote")
                for name, tls in self._encoders.items()
            ),
            *((name + " · 特征", "treelearn_tls" if tls else "treelearn") for name, tls in self._encoders.items()),
            ("通用物体 · CPU", "general"),
        ]:
            self.encoder.addItem(badge("cube" if mid == "general" else "tree"), title, mid)
        self.encoder.currentIndexChanged.connect(self._encoder_changed)
        cl.addWidget(self.encoder)
        self.lbl_model_hint = label("", "hint", True)
        cl.addWidget(self.lbl_model_hint)
        self.lbl_scene_cache = label("请先打开点云", wrap=True)
        cl.addWidget(self.lbl_scene_cache)
        self.btn_encode_scene = button("预计算场景", "", "layers")
        self.btn_encode_scene.setToolTip("可选。提前准备整片林分的特征或候选树，不写入标注；也可直接点击树木。")
        self.btn_encode_scene.clicked.connect(self.encode_scene_clicked.emit)
        cl.addWidget(self.btn_encode_scene)
        self.settings_box = QWidget()
        settings = QVBoxLayout(self.settings_box)
        settings.setContentsMargins(0, 0, 0, 0)
        radius = QHBoxLayout()
        radius.addWidget(QLabel("连通半径"))
        radius.addStretch()
        self.lbl_radius = label("0.55 m", "value")
        radius.addWidget(self.lbl_radius)
        settings.addLayout(radius)
        self.slider_radius = QSlider(Qt.Orientation.Horizontal)
        self.slider_radius.setRange(20, 130)
        self.slider_radius.setValue(55)
        self.slider_radius.setTracking(False)
        self.slider_radius.sliderMoved.connect(lambda v: self.lbl_radius.setText(f"{v / 100:.2f} m"))
        self.slider_radius.valueChanged.connect(self._emit_click_params)
        settings.addWidget(self.slider_radius)
        self.chk_chm_prior = QCheckBox("自动匹配树顶")
        self.chk_chm_prior.setChecked(True)
        self.chk_chm_prior.toggled.connect(self.chm_prior_toggled.emit)
        settings.addWidget(self.chk_chm_prior)
        cl.addWidget(self.settings_box)
        self.chk_show_chm_peaks = QCheckBox("显示全部树顶")
        self.chk_show_chm_peaks.toggled.connect(self.show_chm_peaks_toggled.emit)
        cl.addWidget(self.chk_show_chm_peaks)
        cl.addStretch()

        self.preview_card = QFrame(objectName="proposal")
        card = QVBoxLayout(self.preview_card)
        card.setContentsMargins(11, 9, 11, 8)
        card.setSpacing(5)
        self.lbl_preview = label("", "heading", True)
        card.addWidget(self.lbl_preview)
        counts = QHBoxLayout()
        self.lbl_count = label("", "previewNumber")
        self.lbl_delta = label("", "previewDelta")
        counts.addWidget(self.lbl_count)
        counts.addStretch()
        counts.addWidget(self.lbl_delta)
        card.addLayout(counts)
        self.lbl_target = label("", "subtle", True)
        card.addWidget(self.lbl_target)
        self.btn_compare = button("同点对比", "link", "layers")
        self.btn_compare.setToolTip("不移动视角，也不添加新点。比较同一首点的两种候选，确认前不会更改标签。")
        self.btn_compare.hide()
        card.addWidget(self.btn_compare)
        history = QHBoxLayout()
        history.setSpacing(3)
        self.btn_undo_prompt = button("撤点", "plain", "undo")
        self.btn_redo_prompt = button("恢复", "plain", "redo")
        self.btn_focus_prompt = button("聚焦", "plain", "target")
        for btn, signal, tip in [
            (self.btn_undo_prompt, self.prompt_undo, "撤回上一个提示  Backspace / Ctrl+Z"),
            (self.btn_redo_prompt, self.prompt_redo, "恢复上一个提示  Ctrl+Y"),
            (self.btn_focus_prompt, self.prompt_focus, "聚焦本次预览  F"),
        ]:
            btn.clicked.connect(signal.emit)
            btn.setToolTip(tip)
            history.addWidget(btn, 1)
        card.addLayout(history)
        layout.addWidget(self.preview_card)
        actions = QHBoxLayout()
        self.btn_cancel = button("取消  Esc")
        self.btn_confirm = button("确认  Enter", "primary", "check", "white")
        self.btn_confirm.clicked.connect(self.confirm_preview_clicked.emit)
        self.btn_cancel.clicked.connect(self.cancel_preview_clicked.emit)
        for btn in (self.btn_cancel, self.btn_confirm):
            btn.setStyleSheet("padding: 8px 4px;")
            actions.addWidget(btn, 1)
        layout.addLayout(actions)
        self.ranges.button(0).setChecked(True)
        self.set_preview_active(False)
        return page

    @property
    def active_model_id(self):
        return self._active_model_id

    def _populate(self):
        group = self.combo_model_cat.currentData()
        with QSignalBlocker(self.model_list):
            self.model_list.clear()
            current = 0
            priority = [
                "geometric_forest",
                "slam_forest",
                "axis_forest",
                "treelearn",
                "treelearn_tls",
                "treex_mls",
                "treex_uls",
                "stem_paths",
                "csf_voronoi_forest",
                "watershed_chm_forest",
                "voxel_dbscan",
                "geometric_general",
            ]
            for mid in sorted(self._models, key=lambda k: priority.index(k) if k in priority else len(priority)):
                spec = self._models[mid]
                if group not in ("all", spec.category, spec.status):
                    continue
                item = QListWidgetItem(spec.name)
                item.setData(Qt.ItemDataRole.UserRole, spec)
                item.setToolTip(f"{spec.name} · {spec.status_label}\n{spec.applicable_data}\n双击查看说明与配置")
                item.setSizeHint(QSize(110, 54))
                if mid == self._active_model_id:
                    current = self.model_list.count()
                self.model_list.addItem(item)
            self.model_list.setCurrentRow(current)
        self._select()

    def _select(self):
        item = self.model_list.currentItem()
        if item is None:
            return
        if self._param_widgets:
            self._saved_params[self.active_model_id] = self.current_param_values()
        spec = item.data(Qt.ItemDataRole.UserRole)
        if self._active_model_id != spec.model_id:
            self.chk_preserve.setChecked(False)
        self._active_model_id = spec.model_id
        self._rebuild_params(spec)
        self.param_area.verticalScrollBar().setValue(0)
        self._update_run_button()
        self.model_changed.emit(spec.model_id)

    def refresh_model_list_labels(self):
        old = self.combo_model_cat.currentData() or "ready"
        with QSignalBlocker(self.combo_model_cat):
            self.combo_model_cat.clear()
            for key, name in [
                ("ready", "可运行"),
                ("all", "全部模型"),
                ("builtin", "内置算法"),
                ("forest_dl", "林业扩展"),
                ("general_dl", "通用扩展"),
            ]:
                n = sum(key in ("all", m.category, m.status) for m in self._models.values())
                self.combo_model_cat.addItem(f"{name}  {n}", key)
            self.combo_model_cat.setCurrentIndex(self.combo_model_cat.findData(old))
        self._populate()
        # External registrations can change while the window stays open.
        for mid in ("treex_mls", "treex_uls", "segmentanytree_v2"):
            available = self._models[mid].status == "ready"
            idx = self.encoder.findData(mid)
            if available and idx < 0:
                tag = "外部" if mid == "segmentanytree_v2" else "CPU"
                self.encoder.insertItem(
                    self.encoder.findData("general"), badge("tree"), f"{self._models[mid].name} · {tag}", mid
                )
            elif not available and idx >= 0:
                self.encoder.removeItem(idx)

    def set_active_model(self, mid):
        if mid not in self._models:
            return
        if not self.model_list.findItems(self._models[mid].name, Qt.MatchFlag.MatchExactly):
            self.combo_model_cat.setCurrentIndex(self.combo_model_cat.findData("all"))
        for i in range(self.model_list.count()):
            if self.model_list.item(i).data(Qt.ItemDataRole.UserRole).model_id == mid:
                self.model_list.setCurrentRow(i)
                break

    def _toggle_params(self, shown):
        self.btn_params.setIcon(icon("up" if shown else "down"))
        self.param_area.setVisible(shown)
        if shown:
            QTimer.singleShot(0, self._show_current_model)

    def _show_current_model(self):
        if self.model_list.currentItem():
            self.model_list.scrollToItem(self.model_list.currentItem())

    def _rebuild_params(self, spec: ModelSpec):
        while self.param_form.rowCount():
            self.param_form.removeRow(0)
        self._param_widgets.clear()
        self.btn_params.setEnabled(bool(spec.params))
        self.btn_params.setToolTip(spec.name)
        if not spec.params:
            self.btn_params.setChecked(False)
            return
        for param in spec.params:
            val = self._saved_params.get(spec.model_id, {}).get(param.key, param.default)
            if param.param_type == "bool":
                w = QCheckBox()
                w.setChecked(bool(val))
            else:
                w = FloatField() if param.param_type == "float" else IntField()
                w.setRange(param.min_val, param.max_val)
                w.setSingleStep(param.step)
                w.setValue(val)
                w.setMinimumWidth(77)
            w.setToolTip(param.tooltip or param.label)
            self._param_widgets[param.key] = w
            self.param_form.addRow(label(param.label, "field", wrap=True), w)
        reset = button("恢复默认参数", "link")
        reset.clicked.connect(self._reset_params)
        self.param_form.addRow(reset)

    def _reset_params(self):
        self._saved_params.pop(self.active_model_id, None)
        self._rebuild_params(self._models[self.active_model_id])

    def current_param_values(self):
        return {
            key: w.isChecked() if isinstance(w, QCheckBox) else w.value() for key, w in self._param_widgets.items()
        }

    def prompt_parameters(self, mid):
        """Share only matching proposal parameters, never a plugin's unrelated batch settings."""
        spec = self._models.get(mid)
        if not spec or not spec.is_builtin:
            return {}
        if mid == self._active_model_id:
            return self.current_param_values()
        return self._saved_params.get(mid, spec.default_param_values()).copy()

    def _run(self):
        if self._models[self.active_model_id].status != "ready":
            self.configure_model_clicked.emit(self.active_model_id)
        else:
            self.run_full_scene_clicked.emit(
                self.active_model_id, self.current_param_values(), self.chk_preserve.isChecked()
            )

    def set_target_class(self, name):
        self._target_class = name
        self._update_run_button()

    def set_result(self, method, has_instances):
        # The selected model is the next action, not the origin of the displayed labels.
        self._has_result = bool(method)
        self.lbl_result.setText("当前结果  ·  " + method if method else "")
        self.lbl_result.setVisible(self._has_result)
        self.chk_preserve.setVisible(has_instances)
        self.chk_preserve.setChecked(False)
        self._update_run_button()

    def _update_run_button(self):
        spec = self._models[self.active_model_id]
        ready = spec.status == "ready"
        self.btn_run_full.setEnabled(self._has_cloud or not ready)
        target = (
            "  ·  " + self._target_class if self.active_model_id in ("voxel_dbscan", "geometric_general") else ""
        )
        if self.chk_preserve.isChecked():
            action = "只补标未分配点"
        else:
            action = "全场重算并替换" if self._has_result else "运行全场分割"
        scope = (
            "保留已有实例的类别和评分，仅为其余点补标。"
            if self.chk_preserve.isChecked()
            else "按新结果更新实例号、类别和评分，重新计算测量值与复核提示。"
        )
        self.btn_run_full.setToolTip(
            f"{spec.name}  ·  {action}{target}\n{scope}成功后可用 Ctrl+Z 撤销。" if ready else spec.status_label
        )
        caption = self.fontMetrics().elidedText(action + target, Qt.TextElideMode.ElideRight, 163)
        self.btn_run_full.setText(caption if ready else "查看接入说明")
        self.btn_run_full.setIcon(icon("play" if ready else "info", "white"))
        self.chk_preserve.setEnabled(ready and self._has_cloud)

    def _extent_changed(self, cm, checked):
        if not checked:
            return
        self.lbl_extent.setText(f"≤ {cm / 100:g} m" if cm else "自动边界")
        self.lbl_extent_tip.setText(
            "仅影响下一次点选，不改变历史修正。"
            if cm
            else "误选邻树时，右键点它的树干。"
            if self.prompt_model != "general"
            else "沿连通点寻找边界，不跨越扫描空隙。"
        )

    def set_cloud_ready(self, ready):
        self._has_cloud = ready
        self._sync_model_controls()
        self._update_run_button()

    @property
    def model_prepared(self):
        return self._prepared

    @property
    def prompt_model(self):
        return self.encoder.currentData()

    def _encoder_changed(self):
        self._prepared = False
        self._sync_model_controls()
        self._extent_changed(self.ranges.checkedId(), True)
        self._update_guide()
        self.prompt_model_changed.emit()

    def _sync_model_controls(self):
        model = self.prompt_model
        self.lbl_model_hint.setText(
            {
                "slam_forest": "按技术档案进行树干高度跨度检测与胸径验证，再按最近树干分配。",
                "csf_voronoi_forest": "先估计起伏地面，再用候选树干划分坡地林木。",
                "axis_forest": "沿树轴逐层划分树冠，适合树干连续的倾斜林木。",
                "geometric_forest": "树干清晰的地面扫描。按树干位置区分相邻树冠。",
                "stem_paths": "沿三维枝干追踪，适合倾斜树干和相接树冠。",
                "watershed_chm_forest": "从树顶向下分区，适合冠层清晰的俯视扫描。",
                "segmentanytree_v2": "外部推理 · 首次运行需要已配置的 Linux GPU 环境。",
                "treex_mls": "手持扫描。先拟合树干截面，再追踪枝叶。首次处理可能需要几分钟。",
                "treex_uls": "低空稀疏扫描，需地面和树干回波。首次准备较慢。",
                "local": "仅计算点击附近的单木，适合局部补标。",
                "treelearn_vote": "移动扫描 · GPU。树干用中心投票，树冠用深度特征。两种方式共享一次编码。",
                "treelearn_tls_vote": "地面站扫 · GPU。低位点投票寻找树干，树冠按深度特征分割。",
                "treelearn": "移动扫描权重，包含小树。首次编码后复用场景特征。",
                "treelearn_tls": "地面站扫微调权重。首次编码后复用场景特征。",
                "general": "按空间连通性选择独立物体，不依赖树干。",
            }[model]
        )
        editing = self._editing_existing
        self.model_heading.setText(
            "本次变更" if editing else "默认首点模型" if self._preview_active else "首点模型"
        )
        self.edit_info.setVisible(editing)
        for field in (self.encoder, self.lbl_model_hint, self.lbl_scene_cache):
            field.setVisible(not editing)
        self.settings_box.setVisible(not editing and model in ("general", "local", "treelearn", "treelearn_tls"))
        self.chk_chm_prior.setVisible(model != "general")
        self.chk_show_chm_peaks.setVisible(model != "general")
        self.btn_encode_scene.setVisible(
            not self._preview_active and not self._prepared and model not in ("general", "local")
        )
        self.btn_encode_scene.setEnabled(self._has_cloud and not self._preview_active)
        self.btn_encode_scene.setText("预先编码场景" if model.startswith("treelearn") else "预先计算候选树")
        self.encoder.setEnabled(not self._preview_active)

    def set_scene_cache_status(self, ready, text):
        self._prepared = ready
        self.lbl_scene_cache.setText(text)
        self._sync_model_controls()

    def set_preview_active(
        self, active, text="", *, count=0, pos=0, neg=0, delta=None, target="", redo=False, original=0, added=0
    ):
        self._preview_active = active
        self._editing_existing = original > 0
        if original:
            self.original_count.setText(f"原标注  {original:,} 点")
            self.change_summary.setText(f"补入 {added:,} 点   ·   移除 {original + added - count:,} 点")
        self.lbl_point.setVisible(active)
        if not active:
            self.btn_revisit.hide()
        self.btn_auto.setEnabled(not active)
        self.btn_confirm.setEnabled(active and count > 0)
        self.btn_cancel.setEnabled(active or redo)
        self.btn_undo_prompt.setEnabled(active)
        self.btn_redo_prompt.setEnabled(redo)
        self.btn_focus_prompt.setEnabled(active and count > 0)
        self.btn_negative.setEnabled(active)
        if not active:
            self.btn_positive.setChecked(True)
        self._sync_model_controls()
        self._update_guide()
        self.lbl_prompts.setText(f"正 {pos}   负 {neg}" if active else "等待起点")
        self.lbl_preview.setText(text or ("已撤回全部提示" if redo else "尚未选树"))
        self.lbl_count.setVisible(active)
        self.lbl_count.setText(f"{count:,} 点")
        self.lbl_delta.setText(f"{delta:+,}" if delta else "")
        self.lbl_delta.setVisible(active and bool(delta))
        self.lbl_target.setText(
            target if active else ("按 Ctrl+Y 恢复，或点击新目标。" if redo else "橙色为预览，确认后才写入标注。")
        )
        if self.preview_card.property("active") != active:
            self.preview_card.setProperty("active", active)
            self.preview_card.style().unpolish(self.preview_card)
            self.preview_card.style().polish(self.preview_card)

    def set_prompt_location(self, cloud, index, agl):
        row = f"原始行 {cloud.source_rows[index]:,}" if cloud.source_rows is not None else f"工作行 {index:,}"
        self.lbl_point.setText(f"{row}  ·  离地 {agl:.2f} m")
        world = cloud.xyz[index].astype(float) + cloud.origin
        parent = f"\n父文件 source_index: {cloud.parent_rows[index]}" if cloud.parent_rows is not None else ""
        self.lbl_point.setToolTip(
            f"最后一次点选，行号从 0 开始。工作行 {index:,}{parent}\n世界坐标 XYZ (m)："
            + ", ".join(f"{v:.4f}" for v in world)
        )

    def set_visible_prompts(self, visible, total):
        self.btn_revisit.setVisible(total > 0 and self._preview_active)
        hidden = total - visible
        self.btn_revisit.setText(f"{hidden} 点不可见 · 返回视角  G" if hidden else "回到点选视角  G")

    def _update_guide(self):
        if not self._preview_active:
            self.lbl_guide.setText(
                "左键点树干或树冠开始。点击已标注的树可直接修正。"
                if self.prompt_model != "general"
                else "左键点选物体。点击已有实例可直接修正。"
            )
        elif self.btn_negative.isChecked():
            self.lbl_guide.setText("左键排除橙色区域。按住 Shift 点击可临时补选。")
        else:
            self.lbl_guide.setText("只点可见的回波。被遮挡的提示会暂时隐藏。")

    def set_busy(self, busy):
        self.setEnabled(not busy)

    def current_click_params(self):
        local = self.prompt_model in ("general", "local", "treelearn", "treelearn_tls")
        return ClickSegmentParams(
            mode="general" if self.prompt_model == "general" else "tree",
            connect_radius_m=self.slider_radius.value() / 100.0 if local else 0.55,
        )

    @property
    def use_chm_prior(self):
        return self.prompt_model != "general" and (self.chk_chm_prior.isChecked() or self.settings_box.isHidden())

    def _emit_click_params(self):
        self.lbl_radius.setText(f"{self.slider_radius.value() / 100:.2f} m")
        self.click_params_changed.emit(self.current_click_params())
