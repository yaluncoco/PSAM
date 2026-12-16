"""Viewport controls and empty state. Display controls never modify the underlying cloud."""

from __future__ import annotations

import math
import numpy as np
from PyQt6.QtCore import Qt, QSize, QPointF
from PyQt6.QtGui import QColor, QPainter, QPen, QLinearGradient, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QMenu,
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from .controls import Combo, badge, button, icon, label
from .gl_canvas import PointCloudCanvas, TREE_MAPS

ANNOTATION_MODES = {"instance", "semantic", *TREE_MAPS}


class Welcome(QWidget):
    """Procedural point relief drawn only on the empty workspace."""

    def __init__(self, window):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)
        box.addStretch(5)
        logo = label("")
        logo.setPixmap(icon("logo").pixmap(QSize(69, 69), self.devicePixelRatioF()))
        box.addWidget(logo, 0, Qt.AlignmentFlag.AlignCenter)
        box.addSpacing(6)
        center = Qt.AlignmentFlag.AlignCenter
        box.addWidget(label("拖入点云，开始标注", "heroTitle"), 0, center)
        box.addWidget(label("支持 LAS、LAZ、PLY、PCD、文本点云与 PSAM 工程", "heroSub"), 0, center)
        box.addSpacing(9)
        actions = QHBoxLayout()
        actions.setSpacing(11)
        actions.addStretch()
        for text, name, glyph, slot in [
            ("打开文件", "primary", "open", window.action_open_cloud),
            ("打开示例点云", "heroDemo", "tree", window.action_load_demo),
        ]:
            btn = button(text, name, glyph, "white" if name == "primary" else "#51514e")
            btn.setFixedWidth(127)
            btn.setStyleSheet("padding: 9px 10px;")
            if name == "heroDemo":
                btn.setToolTip("12 棵模拟树，仅供练习。打开自己的点云后，使用顶部「林分分析」。")
            btn.clicked.connect(slot)
            actions.addWidget(btn)
        actions.addStretch()
        box.addLayout(actions)
        box.addStretch(8)
        self._relief = QPixmap()

    def paintEvent(self, event):
        w, h = self.width(), self.height()
        if self._relief.size() != self.size() * self.devicePixelRatioF():
            self._relief = QPixmap(self.size() * self.devicePixelRatioF())
            self._relief.setDevicePixelRatio(self.devicePixelRatioF())
            p = QPainter(self._relief)
            grad = QLinearGradient(0, 0, 0, h)
            grad.setColorAt(0.0, QColor("#fdfdfc"))
            grad.setColorAt(1.0, QColor("#f8f8f6"))
            p.fillRect(self.rect(), grad)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            # A small parametric terrain with contour rows, receding into the background.
            for j in range(55):
                y = j / 54
                alpha = int(12 + 52 * math.sin(math.pi * y) ** 0.8)
                p.setPen(
                    QPen(
                        QColor(125, 122, 113, alpha),
                        0.95 + y * 1.1,
                        cap=Qt.PenCapStyle.RoundCap,
                    )
                )
                for i in range(-2, int(w / 5) + 3):
                    x = (i * 5 + (j % 2) * 2.5) / w
                    z = (
                        0.15 * math.exp(-((x - 0.22) ** 2 * 15 + (y - 0.57) ** 2 * 10))
                        + 0.19 * math.exp(-((x - 0.83) ** 2 * 23 + (y - 0.37) ** 2 * 8))
                        + 0.036 * math.sin(12 * x + 4 * y)
                        + 0.024 * math.sin(17 * x - 8 * y)
                    )
                    p.drawPoint(QPointF(x * w, h * (0.815 + 0.255 * y - z)))
            p.end()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._relief)
        p.end()


class ViewPane(QWidget):
    def __init__(self, win):
        super().__init__()
        self.pages = QStackedLayout(self)
        self.pages.setContentsMargins(0, 0, 0, 0)
        self.welcome = Welcome(win)
        self.pages.addWidget(self.welcome)
        panel = QWidget()
        self.pages.addWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QFrame(objectName="viewbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(9, 5, 9, 5)
        row.setSpacing(7)
        layout.addWidget(bar)
        self.canvas = PointCloudCanvas()
        layout.addWidget(self.canvas, 1)
        self.combo_color = Combo()
        self.combo_color.setIconSize(QSize(20, 20))
        self.combo_color.setFixedWidth(138)
        self.combo_color.setToolTip("着色模式 · 快捷键 1 至 6")
        for text, mode in [
            ("原始 RGB", "rgb"),
            ("高程 Z", "elevation"),
            ("离地高度", "agl"),
            ("强度灰度", "intensity"),
            ("实例颜色", "instance"),
            ("语义类别", "semantic"),
        ]:
            self.combo_color.addItem(badge("layers"), text, mode)
        for key, (name, _, _, _) in TREE_MAPS.items():
            self.combo_color.addItem(badge("tree"), name, key)
            self.combo_color.model().item(self.combo_color.count() - 1).setEnabled(False)
        self.combo_color.currentIndexChanged.connect(self._color_changed)
        row.addWidget(self.combo_color)
        self.source_mode = "rgb"
        self.label_mode = "instance"
        self._preview_mode = False
        self.compare = self._tool("layers", "在原始点云与标注之间切换  V")
        self.compare.setCheckable(True)
        self.compare.setText("标注")
        self.compare.clicked.connect(self.toggle_comparison)
        row.addWidget(self.compare)
        row.addStretch(1)
        self.ortho = button("正交")
        self.ortho.setToolTip("切换正交 / 透视投影  P")
        self.ortho.setCheckable(True)
        self.ortho.setChecked(True)
        self.ortho.toggled.connect(self.canvas.set_ortho_mode)
        self.ortho.toggled.connect(lambda on: self.ortho.setText("正交" if on else "透视"))
        row.addWidget(self.ortho)
        self.reset = self._tool("fit", "适配窗口  R")
        self.reset.clicked.connect(self.canvas.reset_view)
        row.addWidget(self.reset)
        view = self._tool("cube", "切换视角")
        view.setText("视角")
        self.view = view
        menu = QMenu(view)
        for title, slot in [
            ("全景  R", self.canvas.reset_view),
            ("俯视", self.canvas.set_top_view),
            ("正视", self.canvas.set_front_view),
            ("侧视", self.canvas.set_side_view),
        ]:
            menu.addAction(title, slot)
        view.setMenu(menu)
        view.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row.addWidget(view)
        self.settings = self._tool("sliders", "光照与辅助图层")
        self.settings.setText("图层")
        self.settings.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row.addWidget(self.settings)
        self._build_settings()
        self._color_changed()

    def _tool(self, glyph, tip):
        b = QToolButton()
        b.setIcon(icon(glyph, "#50504d"))
        b.setToolTip(tip)
        b.setIconSize(QSize(17, 17))
        return b

    def resizeEvent(self, event):
        super().resizeEvent(event)
        wide = self.width() >= 565
        for tool in (self.compare, self.view, self.settings):
            tool.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextBesideIcon if wide else Qt.ToolButtonStyle.ToolButtonIconOnly
            )
        self.ortho.setVisible(self.width() >= 375)

    def _build_settings(self):
        menu = QMenu(self.settings)
        self.settings.setMenu(menu)

        def layer(text, value, slot):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(value)
            action.toggled.connect(slot)
            return action

        self.round_points = layer("工作点云柔和圆点  ·  3 px", False, self.canvas.set_round_points)
        self.round_points.setToolTip("适合稀疏点云与单木专题图；原扫描和点击精修始终使用单像素。")
        self.edl = layer("深度增强 EDL", True, self.canvas.set_edl_enabled)
        layer(
            "蓝灰渐变背景", False, lambda on: self.canvas.set_backdrop_theme("studio_dark" if on else "pure_black")
        )
        layer("隐藏高空离群点", True, self.canvas.set_hide_outliers)
        menu.addSeparator()
        layer("地面网格", False, self.canvas.set_show_grid)
        layer("实例编号与高度", False, self.canvas.set_show_3d_labels)
        layer("全部包围盒", False, self.canvas.set_show_all_bboxes)

    def set_preview_mode(self, active, cloud):
        was_active = self._preview_mode
        self._preview_mode = active
        if active:
            self.compare.setVisible(True)
            self.compare.setEnabled(True)
            self.compare.setChecked(True)
            self.compare.setText("隐藏预览")
            self.compare.setToolTip("按 V 只读对照；在原色、高度或强度视图，可用时显示全量扫描。再按 V 返回修正。")
        elif was_active and cloud is not None:
            self.update_annotation_modes(cloud)
            annotation = self.combo_color.currentData() in ANNOTATION_MODES
            self.compare.setChecked(annotation)
            self.compare.setText("看原图" if annotation else "看标注")

    def toggle_comparison(self):
        if self._preview_mode:
            self.canvas.show_preview_overlay(self.canvas.preview_hidden)
            self.compare.setChecked(not self.canvas.preview_hidden)
            self.compare.setText("显示预览" if self.canvas.preview_hidden else "隐藏预览")
        elif self.compare.isEnabled():
            self.set_color_mode(
                self.source_mode if self.combo_color.currentData() in ANNOTATION_MODES else self.label_mode
            )

    def set_measurements(self, records):
        self.canvas.set_tree_values(records)
        for key, (name, _, _, _) in TREE_MAPS.items():
            n = sum(t[key] is not None for t in records.values())
            item = self.combo_color.model().item(self.combo_color.findData(key))
            item.setEnabled(bool(n))
            item.setToolTip(
                f"{name}  ·  {n:,} 株，灰色为无测值" if n else "暂无测值，请在林分分析中复测胸径或设置系数"
            )
            if not n and self.label_mode == key:
                self.label_mode = "instance"
                if self.combo_color.currentData() == key:
                    self.set_color_mode(self.label_mode)

    def update_annotation_modes(self, cloud):
        instances = bool(np.any(cloud.instance_id > 0))
        semantic = bool(np.any(cloud.semantic_id > 0))
        self.compare.setEnabled(instances or semantic)
        self.compare.setVisible(instances or semantic)
        for mode, available in (("instance", instances), ("semantic", semantic)):
            item = self.combo_color.model().item(self.combo_color.findData(mode))
            item.setEnabled(available)
            item.setToolTip("" if available else "还没有对应的标注")
        if not instances:
            self.label_mode = "semantic" if semantic else "instance"
        elif not semantic:
            self.label_mode = "instance"
        if not self.combo_color.model().item(self.combo_color.currentIndex()).isEnabled():
            self.set_color_mode(self.source_mode)
        self.compare.setToolTip(
            "在原始点云与标注之间切换  V" if self.compare.isEnabled() else "有标注后，按 V 对照原始点云"
        )

    def show_cloud(self, cloud):
        self.pages.setCurrentIndex(1)
        for mode, available in [
            ("rgb", cloud.rgb is not None and bool(np.any(cloud.rgb))),
            ("intensity", cloud.intensity is not None and bool(np.ptp(cloud.intensity) > 0)),
            ("agl", cloud.ground_z is not None),
        ]:
            item = self.combo_color.model().item(self.combo_color.findData(mode))
            item.setEnabled(available)
            item.setToolTip("" if available else "当前点云没有该属性")
        # Start with sensor observations, even if the file contains existing labels.
        self.source_mode = next(
            m
            for m in ("rgb", "intensity", "elevation")
            if self.combo_color.model().item(self.combo_color.findData(m)).isEnabled()
        )
        self.label_mode = "instance"
        self.set_color_mode(self.source_mode)
        self.update_annotation_modes(cloud)

    def set_color_mode(self, mode):
        index = self.combo_color.findData(mode)
        if index >= 0 and self.combo_color.model().item(index).isEnabled():
            self.combo_color.setCurrentIndex(index)

    def _color_changed(self):
        mode = self.combo_color.currentData()
        annotation = mode in ANNOTATION_MODES
        if annotation:
            self.label_mode = mode
        else:
            self.source_mode = mode
        if not self._preview_mode:
            self.compare.setChecked(annotation)
            self.compare.setText("看原图" if annotation else "看标注")
        self.canvas.set_color_mode(mode)
