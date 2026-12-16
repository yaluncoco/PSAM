"""Current-cloud analysis. All labels stay in the workstation; the report is a snapshot."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PyQt6.QtCore import Qt, QRectF, pyqtSignal, QPointF
from PyQt6.QtGui import QImage, QPainter, QColor, QLinearGradient, QFont, QPolygonF, QPen
from PyQt6.QtWidgets import (
    QDialog,
    QWidget,
    QFrame,
    QButtonGroup,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QStackedWidget,
    QCheckBox,
    QTableWidgetItem,
    QHeaderView,
    QFileDialog,
    QMessageBox,
    QToolTip,
)
from .controls import Combo, FloatField, StatusText, button, label
from .training_dialog import frame_layout, make_table
from .folder_history import FolderHistory
from ..core.stand import per_hectare, export_report
from ..core.forestry import Assumptions, recalculate, TOTALS


def fmt(v, unit="", digits=2):
    return "—" if v is None else f"{v:,.{digits}f}{unit}"


class Footprint(QWidget):
    """Y-up, square cells. Missing cells are separate from zero-height returns."""

    palette = ["#eadfc8", "#cedbb6", "#85bc9e", "#40968a", "#236775", "#183d51"]

    def __init__(self, grid, meta):
        super().__init__()
        self.grid = grid
        self.meta = meta
        self.setMinimumSize(220, 150)
        self.setMouseTracking(True)
        self.limit = max(2, float(np.ceil(np.percentile(grid[np.isfinite(grid)], 98))))
        colors = np.array([QColor(c).getRgb()[:3] for c in self.palette])
        steps = np.linspace(0, self.limit, len(colors))
        rgb = np.stack([np.interp(grid, steps, c) for c in colors.T], axis=2).astype(np.uint8)
        rgb[~np.isfinite(grid)] = [246, 247, 244]
        rgb = np.ascontiguousarray(rgb[::-1])
        self.image = QImage(
            rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888
        ).copy()

    def area(self):
        ny, nx = self.grid.shape
        scale = min((self.width() - 14) / nx, (self.height() - 37) / ny)
        return QRectF(
            (self.width() - nx * scale) / 2, (self.height() - 31 - ny * scale) / 2, nx * scale, ny * scale
        )

    def paintEvent(self, event):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h - 31, QColor("#f6f7f4"))
        p.drawImage(self.area(), self.image)
        p.setPen(QColor("#535650"))
        p.drawText(10, 19, "↑ Y")
        ramp = QLinearGradient(36, 0, w - 65, 0)
        for i, c in enumerate(self.palette):
            ramp.setColorAt(i / (len(self.palette) - 1), QColor(c))
        p.fillRect(QRectF(36, h - 17, w - 101, 7), ramp)
        p.drawText(0, h - 9, "0 m")
        p.drawText(w - 58, h - 9, f"≥ {self.limit:.0f} m")
        p.end()

    def mouseMoveEvent(self, event):
        r = self.area()
        pos = event.position()
        meta = self.meta
        if r.contains(pos):
            i = min(self.grid.shape[1] - 1, int((pos.x() - r.x()) / r.width() * self.grid.shape[1]))
            j = min(self.grid.shape[0] - 1, int((r.bottom() - pos.y()) / r.height() * self.grid.shape[0]))
            h = self.grid[j, i]
            x, y = meta["world_xy"]
            size = meta["cell_m"]
            text = (
                f"最高离地回波  {h:.2f} m" if np.isfinite(h) else "无回波"
            ) + f"\nX  {x + (i + 0.5) * size:.2f}     Y  {y + (j + 0.5) * size:.2f}"
            QToolTip.showText(event.globalPosition().toPoint(), text, self)
        else:
            QToolTip.hideText()


class Distribution(QWidget):
    def __init__(self):
        super().__init__()
        self.data = {}
        self.setMinimumSize(310, 158)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        total = sum(self.data.values())
        w = self.width()
        h = self.height()
        if not total:
            p.setPen(QColor("#73736f"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无合格样本")
            p.end()
            return
        font = QFont(self.font())
        font.setPixelSize(12)
        p.setFont(font)
        for i, (key, count) in enumerate(reversed(self.data.items())):
            y = (i + 0.5) * h / len(self.data)
            v = count / total
            p.setPen(QColor("#656661"))
            p.drawText(QRectF(0, y - 11, 58, 22), Qt.AlignmentFlag.AlignVCenter, key)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#f0f1ee"))
            p.drawRoundedRect(QRectF(58, y - 5, w - 189, 10), 4, 4)
            if v:
                p.setBrush(QColor("#347c70"))
                p.drawRoundedRect(QRectF(58, y - 5, max(1, (w - 189) * v), 10), 4, 4)
            align = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
            p.setPen(QColor("#343531"))
            p.drawText(QRectF(w - 131, y - 11, 75, 22), align, f"{count:,}")
            p.setPen(QColor("#72736f"))
            p.drawText(QRectF(w - 56, y - 11, 56, 22), align, f"{v:.1%}")
        p.end()


class CrownMap(QWidget):
    """Top-down crown footprints; use the same world XY as the clipped-area calculation."""

    selected = pyqtSignal(int)

    def __init__(self, report):
        super().__init__()
        self.plot = None
        self.view = None
        self.setMinimumSize(144, 106)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rings = {
            int(k): QPolygonF([QPointF(x, y) for x, y in pts]) for k, pts in report["crown_polygons"].items()
        }
        self.bounds = QRectF()
        for ring in self.rings.values():
            self.bounds = self.bounds.united(ring.boundingRect())
        self.bounds = self.bounds.normalized()
        self.active = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#f4f6f3"))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.bounds.isEmpty():
            p.setPen(QColor("#73736f"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "暂无可测冠层")
            p.end()
            return
        bounds = self.bounds
        boundary = None
        if self.plot:
            t = self.plot
            w = t["size"]
            h = t.get("height", w)
            if t["shape"] == "circle":
                w = h = w * 2
            boundary = QRectF(t["x"] - w / 2, t["y"] - h / 2, w, h)
            bounds = bounds.united(boundary)
        ratio = min((self.width() - 22) / bounds.width(), (self.height() - 16) / bounds.height())
        p.translate(self.width() / 2, self.height() / 2)
        p.scale(ratio, -ratio)
        p.translate(-bounds.center())
        self.view = p.transform().inverted()[0]
        for uid, ring in self.rings.items():
            active = uid == self.active
            p.setPen(QPen(QColor("#174f49" if active else "#39786a"), (0.95 if active else 0.5) / ratio))
            p.setBrush(QColor("#ffb477") if active else QColor(41, 136, 108, 116))
            p.drawPolygon(ring)
        if boundary:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#cc642a"), 1.65 / ratio))
            if self.plot["shape"] == "circle":
                p.drawEllipse(boundary)
            else:
                p.drawRect(boundary)
        p.resetTransform()
        p.setPen(QColor("#5b635e"))
        p.drawText(8, 18, "↑ Y")
        p.end()

    def hit(self, pos):
        if self.view is None:
            return None
        point = self.view.map(pos)
        return next(
            (i for i, ring in self.rings.items() if ring.containsPoint(point, Qt.FillRule.OddEvenFill)), None
        )

    def mouseMoveEvent(self, event):
        uid = self.hit(event.position())
        if uid != self.active:
            self.active = uid
            self.update()
            if uid:
                QToolTip.showText(event.globalPosition().toPoint(), f"#{uid}  ·  点击查看单木", self)
            else:
                QToolTip.hideText()

    def leaveEvent(self, event):
        self.active = None
        self.update()

    def mousePressEvent(self, event):
        uid = self.hit(event.position())
        if uid and event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(uid)


def field(low, high, value, step, decimals, unit="", empty=""):
    f = FloatField()
    f.setDecimals(decimals)
    f.setRange(low, high)
    f.setSingleStep(step)
    f.setValue(value or 0)
    f.setKeyboardTracking(False)
    if unit:
        f.setSuffix("  " + unit)
    if empty:
        f.setSpecialValueText(empty)
    f.setMinimumWidth(106)
    return f


class StandDialog(QDialog):
    color_by = pyqtSignal(str)
    focus_tree = pyqtSignal(int)
    resample = pyqtSignal()

    def __init__(self, result, cloud, project_path=None, parent=None):
        super().__init__(parent)
        self.report, self.grid = result
        r = self.report
        self.sources = (cloud.source_path, project_path)
        self._folders = FolderHistory()
        self.setWindowTitle("林分分析  ·  PSAM")
        self.resize(978, min(674, self.screen().availableGeometry().height() - 65))
        self.setMinimumWidth(830)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 17)
        root.setSpacing(11)
        line = QHBoxLayout()
        root.addLayout(line)
        line.addWidget(label("林分分析", "heroTitle"))
        line.addWidget(label("合成示例" if r["synthetic"] else "当前点云", "count"))
        line.addStretch()
        tabs = QFrame()
        tabs.setObjectName("tabs")
        switch = QHBoxLayout(tabs)
        switch.setContentsMargins(3, 3, 3, 3)
        switch.setSpacing(2)
        group = QButtonGroup(self)
        self.tabs = []
        self.pages = QStackedWidget()
        for i, title in enumerate(["结构概览", "单木清单", "体积与生物量", "样地与郁闭度"]):
            b = button(title, "tab")
            b.setFixedWidth(88 if i < 2 else 112)
            b.setCheckable(True)
            switch.addWidget(b)
            group.addButton(b, i)
            self.tabs.append(b)
        group.idClicked.connect(self.pages.setCurrentIndex)
        self.tabs[0].setChecked(True)
        line.addWidget(tabs)
        text = StatusText()
        text.setObjectName("hint")
        text.setMinimumHeight(19)
        name = (
            "12 棵模拟树，仅供练习"
            if r["synthetic"]
            else ((Path(project_path).name + "    /    ") if project_path else "") + r["source"]
        )
        text.setText(
            f"{r['segmentation']}    /    {name}     ·     有效工作点 {r['valid_points']:,} / {r['working_points']:,}     ·     原始 {r['original_points']:,} 点"
        )
        root.addWidget(text)
        metrics = QHBoxLayout()
        root.addLayout(metrics)
        for title, value, desc in [
            ("已标树木实例", f"{r['tree_ids']:,}" if r["tree_ids"] else "—", "按树号去重，非清查总数"),
            ("平均估计树高", fmt(r["height_m"]["mean"], " m"), f"有效 {r['height_m']['n']} 株  ·  树顶 P99.5"),
            (
                "平均冠幅",
                fmt(r["crown_diameter_m"]["mean"], " m"),
                f"有效 {r['crown_diameter_m']['n']} 株  ·  两轴均值",
            ),
            ("平均严检胸径", fmt(r["dbh_cm"]["mean"], " cm", 1), f"合格 {r['dbh_cm']['n']} 株  ·  不计候选"),
        ]:
            box = frame_layout(metrics, 1)
            box.setContentsMargins(13, 9, 11, 10)
            box.addWidget(label(title, "hint"))
            box.addWidget(label(value, "heroTitle"))
            box.addWidget(label(desc))
        root.addWidget(self.pages, 1)
        self._overview()
        self._tree_list()
        self._biomass()
        self._inventory()
        footer = QHBoxLayout()
        root.addLayout(footer)
        self.raw = button("原扫描复测胸径", glyph="target")
        self.raw.setToolTip("重新读取并核对原始 LAS / LAZ，只在已标树木的基部附近拟合胸高截面。不会改动工程。")
        can_scan = bool(
            r["tree_ids"]
            and not r["native_checked"]
            and cloud.source_digest
            and cloud.num_points < cloud.original_point_count
            and Path(cloud.source_path).suffix.lower() in (".las", ".laz")
        )
        self.raw.setVisible(can_scan)
        self.raw.clicked.connect(self.resample.emit)
        footer.addWidget(self.raw)
        msg = (
            f"胸径合格样本 {r['dbh_cm']['n']} / {r['tree_ids']} 株"
            if r["tree_ids"]
            else "标注单木后可查看树高和径级"
        )
        if r["native_checked"]:
            msg += "   ·   已核对原扫描"
        footer.addWidget(label(msg, "hint"))
        footer.addStretch()
        close = button("关闭")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        save = button("导出报告…", "primary", "export", "white")
        save.setMinimumWidth(124)
        save.clicked.connect(self.save)
        footer.addWidget(save)

    def _overview(self):
        page = QWidget()
        self.pages.addWidget(page)
        cards = QHBoxLayout(page)
        cards.setContentsMargins(0, 0, 0, 0)
        cards.setSpacing(12)
        r = self.report
        left = frame_layout(cards, 8)
        right = frame_layout(cards, 8)
        cards.setStretch(0, 9)
        cards.setStretch(1, 12)
        head = QHBoxLayout()
        head.addWidget(label("最高回波分布", "heading"))
        head.addStretch()
        head.addWidget(label(f"{r['grid']['cell_m']} m 网格", "count"))
        left.addLayout(head)
        left.addWidget(Footprint(self.grid, r["grid"]), 1)
        left.addWidget(label("浅灰为无回波区域。网格占比不等于郁闭度。", "hint", True))
        head = QHBoxLayout()
        right.addLayout(head)
        self.graph_title = label("垂直结构", "heading")
        head.addWidget(self.graph_title)
        head.addStretch()
        self.mode = Combo()
        self.mode.setFixedWidth(151)
        for name in ("离地回波  ·  m", "单木树高  ·  m", "胸径分级  ·  cm"):
            self.mode.addItem(name)
        head.addWidget(self.mode)
        self.chart = Distribution()
        right.addWidget(self.chart, 1)
        self.caption = label("", "hint", True)
        self.caption.setMinimumHeight(43)
        right.addWidget(self.caption)
        self.mode.currentIndexChanged.connect(self._change_graph)
        self._change_graph(0)

    def _change_graph(self, i):
        r = self.report
        self.graph_title.setText(["垂直结构", "树高分布", "径级结构"][i])
        self.chart.data = r[("layers_m", "height_classes_m", "dbh_classes_cm")[i]]
        self.chart.update()
        if i == 0:
            text = f"按估计地面归一化，排除 {r['excluded_points']:,} 个噪声、离群或无效点。各层占比按工作点数计算，不代表叶面积。"
            if not r["tree_ids"]:
                text = "未找到带编号的树木，仅展示点云结构。请先运行整图分割或确认单木标注。"
        elif i == 1:
            text = f"上半部平均宽度 {fmt(r['upper_width_m']['mean'], ' m')}，基部近邻中位距 {fmt(r['neighbor_m']['median'], ' m')}。仅统计有足够回波的已标树木。"
        else:
            text = f"仅统计通过圆拟合的 {r['dbh_cm']['n']} 株，样本中位径 {fmt(r['dbh_cm']['median'], ' cm', 1)}。1.30 ± 0.15 m 水平截面，不合格留空。"
        self.caption.setText(text)

    GROUPS = [
        (
            "树高与胸径",
            [
                ("points", "点数"),
                ("height_m", "树高 m"),
                ("max_height_m", "最高 m"),
                ("dbh_cm", "严检 cm"),
                ("candidate_dbh_cm", "候选 cm"),
                ("crown_diameter_m", "冠幅 m"),
                ("neighbor_m", "近邻 m"),
                ("flags", "复核提示"),
            ],
        ),
        (
            "冠层结构",
            [
                ("clear_bole_m", "枝下高 m"),
                ("crown_base_m", "冠底 m"),
                ("crown_length_m", "冠长 m"),
                ("crown_ratio", "冠长率"),
                ("crown_ew_m", "X 幅 m"),
                ("crown_ns_m", "Y 幅 m"),
                ("crown_diameter_m", "均幅 m"),
                ("crown_area_m2", "冠区 m²"),
            ],
        ),
        (
            "体积与生物量",
            [
                ("volume_basis", "材积依据"),
                ("stem_volume_m3", "干材 m³"),
                ("crown_volume_m3", "占据 m³"),
                ("crown_ellipsoid_m3", "椭球 m³"),
                ("stem_dry_kg", "干材 kg"),
                ("biomass_kg", "地上量 kg"),
                ("carbon_kg", "碳 kg"),
                ("archive_stem_m3", "档案 m³"),
            ],
        ),
        (
            "胸径质检",
            [
                ("dbh_cm", "严检 cm"),
                ("dbh_source", "截面来源"),
                ("section_points", "截面点"),
                ("fit_inlier", "内点率"),
                ("arc_deg", "覆盖 °"),
                ("rmse_mm", "RMSE mm"),
                ("candidate_method", "候选法"),
                ("candidate_inlier", "候选内点率"),
            ],
        ),
        (
            "基部与形态",
            [
                ("x_m", "基部 X"),
                ("y_m", "基部 Y"),
                ("ground_m", "地面高程 m"),
                ("basal_area_m2", "断面积 m²"),
                ("slenderness", "高径比"),
                ("upper_width_m", "上部宽 m"),
                ("neighbor_m", "近邻 m"),
            ],
        ),
    ]

    def _tree_list(self):
        page = QWidget()
        self.pages.addWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.grouping = Combo()
        self.grouping.setFixedWidth(172)
        self.grouping.addItems([title for title, _ in self.GROUPS])
        row.addWidget(self.grouping)
        self.explain = StatusText()
        self.explain.setObjectName("hint")
        row.addWidget(self.explain, 1)
        self.map_button = button("点云着色", "plain", "layers")
        from PyQt6.QtWidgets import QMenu
        from .gl_canvas import TREE_MAPS

        menu = QMenu(self.map_button)
        self.map_button.setMenu(menu)
        self.map_actions = {}
        for key, (name, _, _, _) in TREE_MAPS.items():
            action = menu.addAction(name)
            self.map_actions[key] = action
            action.triggered.connect(lambda checked=False, k=key: self._color_cloud(k))
        row.addWidget(self.map_button)
        self.table = make_table([])
        self.table.horizontalHeader().setMinimumSectionSize(55)
        self.table.cellDoubleClicked.connect(self._focus)
        layout.addWidget(self.table)
        self.tree_note = label("双击一行定位到点云。表内 “—” 表示缺测，并非 0。", "hint", True)
        layout.addWidget(self.tree_note)
        if not self.report["tree_ids"]:
            self.grouping.setEnabled(False)
            self.tree_note.setText("尚无带编号的树木或树干。运行全场分割，或点击并确认单木后再查看。")
        self.grouping.currentIndexChanged.connect(self._fill_table)
        self._fill_table()

    def _fill_table(self):
        idx = self.grouping.currentIndex()
        r = self.report
        table = self.table
        self.explain.setText(
            [
                f"树高用 P99.5，最高为最大离地高。候选径 {r['candidate_passed']} 株通过初筛，需复核。",
                "枝下高按连续两层冠幅估计，冠底是实际冠点最低离地高度。",
                "占据和椭球是两种树冠体积。档案材积按候选胸径与最大离地高估算。",
                "严检采用 1.30±0.15 m 截面。候选估计不能替代严检。",
                "坐标为源点云米制坐标。缺基部时位置为实例中心估计。",
            ][idx]
        )
        selected = table.currentRow()
        uid = int(table.item(selected, 0).text()) if selected >= 0 and table.item(selected, 0) else None
        cols = [("id", "树号"), *self.GROUPS[idx][1]]
        table.setUpdatesEnabled(False)
        table.setSortingEnabled(False)
        table.clearContents()
        table.setColumnCount(len(cols))
        table.setRowCount(r["tree_ids"])
        table.setHorizontalHeaderLabels([x[1] for x in cols])
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        table.setColumnWidth(0, 58)
        if idx == 0:
            hdr.setSectionResizeMode(8, QHeaderView.ResizeMode.Fixed)
            table.setColumnWidth(8, 147)
        if idx == 4:
            for j in (1, 2):
                hdr.setSectionResizeMode(j, QHeaderView.ResizeMode.Fixed)
                table.setColumnWidth(j, 128)
        for i, t in enumerate(r["trees"]):
            tip = f"树 #{t['id']}   ·   {t['points']:,} 点   ·   {t['flags'] or '无额外提示'}\n树高 {fmt(t['height_m'], ' m')}   冠幅 {fmt(t['crown_diameter_m'], ' m')}   严检胸径 {fmt(t['dbh_cm'], ' cm', 1)}\n候选 {t['candidate_method'] or '—'}   内点率 {fmt(t['candidate_inlier'])}   RMSE {fmt(t['candidate_rmse_m'], ' m', 4)}\n双击定位此树"
            for j, (key, _) in enumerate(cols):
                item = QTableWidgetItem()
                v = t[key]
                if isinstance(v, float):
                    v = round(
                        v, 5 if key in ("stem_volume_m3", "basal_area_m2") else 4 if key in ("x_m", "y_m") else 3
                    )
                if v is None or v == "":
                    v = "—"
                    item.setForeground(QColor("#a3a6a2"))
                elif key == "candidate_dbh_cm" or v == "档案候选":
                    item.setForeground(QColor("#a45b24"))
                elif key in ("dbh_cm", "biomass_kg"):
                    item.setForeground(QColor("#217162"))
                item.setData(Qt.ItemDataRole.DisplayRole, v)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(tip)
                table.setItem(i, j, item)
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        table.setUpdatesEnabled(True)
        if uid:
            self._highlight(uid)

    def _color_cloud(self, key):
        self.accept()
        self.color_by.emit(key)

    def _highlight(self, uid):
        for i in range(self.table.rowCount()):
            if int(self.table.item(i, 0).text()) == uid:
                self.table.selectRow(i)
                self.table.scrollToItem(self.table.item(i, 0))
                return True
        return False

    def select_tree(self, uid):
        if self._highlight(uid):
            self.tabs[1].click()
            self._highlight(uid)

    def _focus(self, row, col):
        uid = int(self.table.item(row, 0).text())
        self.accept()
        self.focus_tree.emit(uid)

    def _pair(self):
        page = QWidget()
        self.pages.addWidget(page)
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        left = frame_layout(row, 8)
        right = frame_layout(row, 8)
        row.setStretch(0, 10)
        row.setStretch(1, 12)
        return left, right

    def _biomass(self):
        left, right = self._pair()
        a = self.report["assumptions"]
        head = QHBoxLayout()
        head.addWidget(label("估算系数", "heading"))
        head.addStretch()
        reset = button("恢复默认", "plain")
        head.addWidget(reset)
        left.addLayout(head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(7)
        left.addLayout(grid)
        self.factor = field(0.001, 1, a["form_factor"], 0.05, 3)
        self.wood = field(0, 2000, a["density_kg_m3"], 10, 0, "kg/m³", "待输入")
        self.bef = field(0, 20, a["bef"], 0.05, 3, "", "待输入")
        self.carbon = field(0, 1, a["carbon_fraction"], 0.01, 3, "", "选填")
        for i, (name, f) in enumerate(
            [
                ("干形系数", self.factor),
                ("木材基本密度", self.wood),
                ("地上扩展系数 BEF", self.bef),
                ("碳质量分数", self.carbon),
            ]
        ):
            grid.addWidget(label(name, "field"), i, 0)
            grid.addWidget(f, i, 1)
        self.allow = QCheckBox("用初筛候选补充缺失胸径，仅作估算")
        self.allow.setChecked(a["allow_candidates"])
        left.addWidget(self.allow)
        left.addWidget(
            label(
                "密度和 BEF 请用适合树种、地区及全干材积口径的值。系数仅在当前点云会话有效，导出报告会记录。",
                "hint",
                True,
            )
        )
        left.addStretch()
        head = QHBoxLayout()
        head.addWidget(label("有效样本小计", "heading"))
        head.addStretch()
        self.used = label("", "count")
        head.addWidget(self.used)
        right.addLayout(head)
        self.sums = {}
        grid = QGridLayout()
        grid.setVerticalSpacing(10)
        grid.setHorizontalSpacing(14)
        right.addLayout(grid)
        for i, (key, name) in enumerate(
            [
                ("stem_volume_m3", "干材积"),
                ("biomass_kg", "地上生物量"),
                ("stem_dry_kg", "干材干质量"),
                ("carbon_kg", "地上碳量"),
                ("crown_volume_m3", "树冠占据体积"),
                ("crown_ellipsoid_m3", "树冠椭球体积"),
            ]
        ):
            col = QVBoxLayout()
            col.setSpacing(2)
            tag = label("", "hint")
            value = label("", "heading")
            col.addWidget(tag)
            col.addWidget(value)
            grid.addLayout(col, i // 2, i % 2)
            self.sums[key] = (name, tag, value)
        right.addStretch()
        self.mass_note = label("", "hint", True)
        right.addWidget(self.mass_note)
        right.addWidget(
            label("地上干生物量 = 干材积 × 基本密度 × BEF。树冠体积不参与材积或生物量计算。", "hint", True)
        )
        for f in (self.factor, self.wood, self.bef, self.carbon):
            f.valueChanged.connect(self._recalculate)
        self.allow.toggled.connect(self._recalculate)
        reset.clicked.connect(self._reset_coefficients)
        self._update_sums()

    def _reset_coefficients(self):
        self.factor.setValue(0.5)
        self.wood.setValue(0)
        self.bef.setValue(0)
        self.carbon.setValue(0)
        self.allow.setChecked(False)

    def _recalculate(self):
        self.invalid_bef = 0 < self.bef.value() < 1
        a = Assumptions(
            self.factor.value(),
            self.wood.value() or None,
            None if self.invalid_bef else self.bef.value() or None,
            self.carbon.value() or None,
            self.allow.isChecked(),
        )
        self.report = recalculate(self.report, a)
        self._update_sums()
        self._update_area()
        if self.grouping.currentIndex() == 2:
            self._fill_table()

    def _update_sums(self):
        r = self.report
        for key, action in self.map_actions.items():
            action.setEnabled(any(t[key] is not None for t in r["trees"]))
        self.used.setText(f"含候选 {r['candidate_used']} 株" if r["candidate_used"] else "仅严检胸径")
        for k, (name, tag, value) in self.sums.items():
            t = r["totals"][k]
            tag.setText(f"{name}  ·  {t['n']} 株")
            value.setText(fmt(t["sum"], " " + TOTALS[k][1], 3 if k == "stem_volume_m3" else 2))
        if getattr(self, "invalid_bef", False):
            note = "BEF 应不小于 1，当前值不参与计算。"
        elif not r["totals"]["stem_volume_m3"]["n"]:
            note = "暂无可用材积。可复测原扫描，或核查候选后启用补充。"
        elif not self.wood.value() or not self.bef.value():
            note = "输入基本密度及 BEF 后计算地上生物量。"
        else:
            note = "仅汇总有依据的单木，不补算缺测树木。"
        self.mass_note.setText(note)

    def _inventory(self):
        left, right = self._pair()
        r = self.report
        g = r["grid"]
        head = QHBoxLayout()
        left.addLayout(head)
        head.addWidget(label("实测样地", "heading"))
        head.addStretch()
        self.shape = Combo()
        self.shape.setFixedWidth(162)
        for name, code in [("仅已知面积", "area"), ("圆形样地", "circle"), ("矩形样地", "rectangle")]:
            self.shape.addItem(name, code)
        head.addWidget(self.shape)
        self.area = field(0, 1e9, 0, 10, 2, "m²", "输入实测面积")
        left.addWidget(self.area)
        self.coords = QWidget()
        grid = QGridLayout(self.coords)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(6)
        left.addWidget(self.coords)
        cx, cy = g["world_xy"]
        cell = g["cell_m"]
        self.x = field(-1e10, 1e10, cx + cell * g["cols"] / 2, 1, 3)
        self.y = field(-1e10, 1e10, cy + cell * g["rows"] / 2, 1, 3)
        self.span = field(0, 100000, 0, 1, 3, "m", "待输入")
        self.depth = field(0, 100000, 0, 1, 3, "m", "待输入")
        self.span_label = label("半径", "field")
        self.depth_label = label("Y 向长度", "field")
        for i, (tag, f) in enumerate(
            [
                (label("中心 X", "field"), self.x),
                (label("中心 Y", "field"), self.y),
                (self.span_label, self.span),
                (self.depth_label, self.depth),
            ]
        ):
            grid.addWidget(tag, i, 0)
            grid.addWidget(f, i, 1)
        self.confirm = QCheckBox("已核对样地边界、树木归属及冠层完整性")
        left.addWidget(self.confirm)
        self.plot_note = label("", "hint", True)
        left.addWidget(self.plot_note)
        left.addStretch()
        self.block = ""
        if r["synthetic"]:
            self.block = "合成示例不作样地换算。"
        elif not r["tree_ids"]:
            self.block = "尚无已标单木。"
        elif r["untagged_tree_points"]:
            self.block = f"仍有 {r['untagged_tree_points']:,} 个树木点未分配树号。"
        self.area.setEnabled(not self.block)
        self.shape.setEnabled(not self.block)
        head = QHBoxLayout()
        head.addWidget(label("冠层垂直投影", "heading"))
        head.addStretch()
        self.cover_tag = label("", "count")
        head.addWidget(self.cover_tag)
        right.addLayout(head)
        self.crown_map = CrownMap(r)
        right.addWidget(self.crown_map, 1)
        self.crown_map.selected.connect(self.select_tree)
        grid = QGridLayout()
        right.addLayout(grid)
        self.outputs = {}
        for i, (key, title) in enumerate(
            [
                ("canopy_cover", "郁闭度估计"),
                ("trees_per_ha", "株数 / ha"),
                ("basal_area_m2_per_ha", "断面积 m²/ha"),
                ("volume_m3_per_ha", "材积 m³/ha"),
                ("biomass_t_per_ha", "地上量 t/ha"),
                ("carbon_t_per_ha", "碳量 t C/ha"),
            ]
        ):
            box = QVBoxLayout()
            box.setSpacing(2)
            box.addWidget(label(title, "hint"))
            self.outputs[key] = label("—", "heading")
            box.addWidget(self.outputs[key])
            grid.addLayout(box, i // 3, i % 3)
        self.basal = self.outputs["basal_area_m2_per_ha"]
        self.density = self.outputs["trees_per_ha"]
        self.bounds_note = label("", "hint", True)
        right.addWidget(self.bounds_note)
        self.shape.currentIndexChanged.connect(self._edit_plot)
        for f in (self.area, self.x, self.y, self.span, self.depth):
            f.valueChanged.connect(self._edit_plot)
        self.confirm.toggled.connect(self._update_area)
        self._edit_plot()

    def plot_state(self):
        return (
            self.shape.currentIndex(),
            self.area.value(),
            self.x.value(),
            self.y.value(),
            self.span.value(),
            self.depth.value(),
            self.confirm.isChecked(),
        )

    def restore_plot(self, state):
        self.shape.setCurrentIndex(state[0])
        for f, v in zip((self.area, self.x, self.y, self.span, self.depth), state[1:6]):
            f.setValue(v)
        if self.confirm.isEnabled():
            self.confirm.setChecked(state[-1])

    def _edit_plot(self):
        self.confirm.setChecked(False)
        shape = self.shape.currentData()
        self.area.setVisible(shape == "area")
        self.coords.setVisible(shape != "area")
        self.depth_label.setVisible(shape == "rectangle")
        self.depth.setVisible(shape == "rectangle")
        self.span_label.setText("半径" if shape == "circle" else "X 向宽度")
        self._update_area()

    def _update_area(self):
        shape = self.shape.currentData()
        self.plot = None
        if shape != "area" and self.span.value() > 0 and (shape == "circle" or self.depth.value() > 0):
            self.plot = dict(shape=shape, x=self.x.value(), y=self.y.value(), size=self.span.value())
            if shape == "rectangle":
                self.plot["height"] = self.depth.value()
        self.crown_map.plot = self.plot
        self.crown_map.update()
        self.confirm.setEnabled(not self.block and bool(self.plot or (shape == "area" and self.area.value())))
        r = self.report
        values = per_hectare(
            r, self.area.value() if shape == "area" else None, self.confirm.isChecked(), plot=self.plot
        )
        for k, label_ in self.outputs.items():
            v = values[k]
            label_.setText(f"{v:.1%}" if k == "canopy_cover" and v is not None else fmt(v))
        obs = values["observed_cover_m2"]
        self.cover_tag.setText(
            ("界内 " if obs is not None else "并集 ")
            + fmt(obs if obs is not None else r["crown_union_m2"], " m²", 1)
        )
        if shape == "area":
            note = "仅有面积可换算株数和蓄积，不能裁剪冠层。选择圆形或矩形后可估算郁闭度。"
        elif values["area_m2"]:
            note = f"样地 {values['area_m2']:,.2f} m²，界内 {values['in_plot']} 株。株数按基部入界，冠层按相交部分计算。"
        elif self.confirm.isChecked():
            note = "部分树木缺基部，不能可靠判断入界株数。"
        else:
            note = "中心预填扫描范围中点，请按实测坐标修正。橙线为边界，重叠冠层只计一次。"
        self.plot_note.setText(self.block or note)
        missing = r["tree_ids"] - len(r["crown_polygons"])
        self.bounds_note.setText(
            f"{missing} 株缺少冠投影，暂不估算郁闭度。"
            if missing
            else "点击树冠查看单木。凸包可能填平空隙；公顷材积要求界内胸径全部通过严检。"
        )

    def save(self):
        stem = Path(self.sources[1] or self.report["source"] or "PSAM").stem
        filename, _ = QFileDialog.getSaveFileName(
            self, "导出林分分析报告", self._folders.suggest(stem + "_林分分析.zip"), "报告包 (*.zip)"
        )
        if not filename:
            return
        try:
            export_report(
                filename,
                self.report,
                self.grid,
                self.area.value() if self.shape.currentData() == "area" else None,
                self.confirm.isChecked(),
                sources=self.sources,
                plot=self.plot,
            )
        except Exception as exc:
            QMessageBox.critical(self, "报告导出失败", str(exc))
            return
        self._folders.remember("export", filename)
        QMessageBox.information(self, "报告已导出", f"已保存单木参数、档案对照、样地汇总和冠层轮廓。\n{filename}")
