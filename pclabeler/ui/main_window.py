"""Main Application Window (§5, §6): Toolbar, Left/Center/Right Panels, Status Bar, Workers & Preview Lock."""

from __future__ import annotations

from copy import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, List, Optional

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer
from PyQt6.QtGui import QAction, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QMenu,
    QSplitter,
    QStatusBar,
    QToolBar,
    QToolButton,
    QWidget,
    QSizePolicy,
    QLineEdit,
    QAbstractSpinBox,
)

from pclabeler import APP_DISPLAY_NAME, APP_VERSION, PROJECT_EXT
from pclabeler.core.data_model import (
    CategoryDef,
    PointCloudData,
    UndoRedoStack,
    default_forest_categories,
    default_general_categories,
)
from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.core.exchange import export_training
from pclabeler.core.stand import analyze_stand
from pclabeler.core.scores import MIXED
from pclabeler.core.forestry import Assumptions, recalculate
from pclabeler.core.inventory_pipeline import segment_and_measure, prepare_labels, MeasuredScene
from pclabeler.ui.stand_dialog import StandDialog
from pclabeler.ui.training_dialog import TrainingDialog
from pclabeler.segmentation.offset_vote import stem_proposals
from pclabeler.core.io_engine import (
    export_instances_csv,
    export_laz,
    export_laz_full_resolution,
    load_point_cloud,
)
from pclabeler.core.metrics import compute_instance_records
from pclabeler.core.project_io import load_project, save_project
from pclabeler.diagnostics import StartupLogger
from pclabeler.segmentation.click_segmenter import (
    split_instance_points,
)
from pclabeler.segmentation.forest_baseline import SegmentationOutput
from pclabeler.segmentation.prompt_session import PromptSession
from pclabeler.segmentation.select_any_tree import (
    SceneFeatureCache,
    SelectAnyTreeEngine,
    build_geometric_scene_cache,
    encode_scene_with_local_treelearn,
)
from pclabeler.segmentation.model_registry import (
    ModelNotConfiguredError,
    ModelSpec,
    build_default_model_registry,
    configure_external_model,
    load_user_and_detected_model_configs,
    run_model_inference,
    save_user_model_configs,
)
from pclabeler.ui.dialogs import (
    CategoryEditorDialog,
    ExportLazOptionsDialog,
    ModelConfigDialog,
)
from pclabeler.ui.folder_history import FolderHistory
from pclabeler.ui.view_pane import ViewPane
from pclabeler.ui.controls import icon, label, StatusText
from pclabeler.ui.label_panel import LabelPanel
from pclabeler.ui.model_panel import ModelPanel


@dataclass(frozen=True)
class _RevisionDetails:
    """Non-label state paired with an undo revision; share immutable terrain and maps."""

    context: dict
    species: dict
    notes: dict
    automatic: bool
    replace_source_labels: bool


class FunctionWorker(QThread):
    """Generic background QThread executing a long-running callable with progress signals."""

    progress = pyqtSignal(int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(object)  # passes the Exception instance

    def __init__(self, fn: Callable, *args, **kwargs) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            res = self._fn(*self._args, progress_cb=self._on_progress, **self._kwargs)
            self.succeeded.emit(res)
        except Exception as exc:
            self.failed.emit(exc)

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress.emit(int(pct), str(msg))


class MainWindow(QMainWindow):
    """Primary Chinese 3D Point Cloud Auto-Labeling Window."""

    def __init__(self, startup_logger: Optional[StartupLogger] = None) -> None:
        super().__init__()
        self._logger = startup_logger
        self.setWindowTitle(f"{APP_DISPLAY_NAME} v{APP_VERSION}")
        screen = self.screen().availableGeometry()
        self.resize(min(1560, screen.width() - 60), min(930, screen.height() - 75))
        self.setAcceptDrops(True)
        self.setWindowIcon(icon("logo"))
        self._folders = FolderHistory()
        self._saved_revision = 0
        self._saved_categories = []
        self._busy = False
        self._stand_dialog = None
        self._measure_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="psam-stand")
        self._measure_timer = QTimer(self)
        self._measure_timer.setInterval(70)
        self._measure_timer.timeout.connect(self._poll_analysis)
        self._stand_future = self._stand_result = None
        self._stand_cache = {}
        self._stand_context = {}
        self._assumptions = Assumptions()
        self._plot_state = None

        # Core state
        self._cloud: Optional[PointCloudData] = None
        self._scene_cache: Optional[SceneFeatureCache] = None
        self._select_engine: Optional[SelectAnyTreeEngine] = None
        self._categories: List[CategoryDef] = default_forest_categories()
        self._models: Dict[str, ModelSpec] = build_default_model_registry()
        load_user_and_detected_model_configs(self._models)
        self._undo_stack = UndoRedoStack(max_steps=60)
        self._revision_details: dict[int, _RevisionDetails] = {}
        self._project_path: Optional[Path] = None
        self._species_map: Dict[int, str] = {}
        self._note_map: Dict[int, str] = {}

        # Interactive click-to-segment preview state (SelectAnyTree iterative loop)
        self._click_mode: bool = False
        self._pos_prompts: List[int] = []
        self._neg_prompts: List[int] = []
        self._preview_indices: np.ndarray = np.zeros(0, dtype=np.int32)
        self._preview_mask: Optional[np.ndarray] = None
        self._preview_delta = None
        self._prompt_session: Optional[PromptSession] = None
        self._deep_model = None
        self._deep_cache = None
        self._proposal_maps: dict[str, np.ndarray] = {}
        self._proposal_params: dict[str, dict] = {}
        self._active_worker: Optional[FunctionWorker] = None

        self._prompt_cameras = []
        self._compared_from = None
        self._build_toolbar()
        self._build_central_ui()
        self._build_statusbar()
        self.model_panel.hide()
        self.label_panel.hide()
        for action in (self.act_left, self.act_right):
            action.setChecked(False)
            action.setEnabled(False)
        self.model_panel.btn_revisit.clicked.connect(self._return_to_prompt)
        self.model_panel.btn_compare.clicked.connect(self._compare_first_point)
        self.canvas.marker_visibility.connect(self.model_panel.set_visible_prompts)
        self.canvas.pick_missed.connect(lambda: self.lbl_sb_msg.setText("这里没有可见的点。请放大后点在回波上。"))
        self._bind_shortcuts()
        self._set_busy(False)
        self._update_status_counts()

    # ---- UI Construction ----

    def _build_toolbar(self) -> None:
        tb = QToolBar("主工具栏")
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        logo = QLabel()
        logo.setPixmap(icon("logo").pixmap(QSize(29, 29), self.devicePixelRatioF()))
        tb.addWidget(logo)
        tb.addWidget(label("PSAM", "brand"))

        def action(text, glyph, slot, shortcut="", *, show=True, compact=False, primary=False):
            act = QAction(icon(glyph, "white" if primary else "#51514e"), text, self)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            act.setToolTip(f"{text}  {shortcut}".rstrip())
            act.triggered.connect(slot)
            if show:
                tb.addAction(act)
                btn = tb.widgetForAction(act)
                if compact:
                    btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                if primary:
                    btn.setObjectName("primary")
            else:
                self.addAction(act)
            return act

        self.act_open_cloud = action("打开文件", "open", self.action_open_cloud, "Ctrl+O", primary=True)
        self.act_open_proj = action("打开工程", "project", self.action_open_project, "Ctrl+Shift+O", show=False)
        self.act_save_proj = action("保存工程", "save", self.action_save_project, "Ctrl+S")
        self.act_save_as = action(
            "工程另存为…", "save", lambda: self.action_save_project(True), "Ctrl+Shift+S", show=False
        )
        self.act_export_laz = action(
            "标注点云  ·  LAZ / LAS", "export", self.action_export_laz, "Ctrl+E", show=False
        )
        self.act_export_csv = action("实例清单  ·  CSV", "grid", self.action_export_csv, show=False)
        self.export_btn = QToolButton()
        self.export_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.export_btn.setText("导出  ▾")
        self.export_btn.setIcon(icon("export"))
        menu = QMenu(self.export_btn)
        menu.addActions([self.act_export_laz, self.act_export_csv])
        menu.addSeparator()
        self.act_training = action(
            "训练数据…", "layers", lambda: self.action_export_training(), "Ctrl+Shift+E", show=False
        )
        menu.addAction(self.act_training)
        menu.addSeparator()
        menu.addAction(self.act_save_as)
        self.export_btn.setMenu(menu)
        self.export_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tb.addWidget(self.export_btn)
        tb.addSeparator()
        self.act_undo = action("撤销", "undo", self.action_undo, "Ctrl+Z")
        self.act_redo = action("重做", "redo", self.action_redo, "Ctrl+Y")
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.act_demo = action("示例点云", "tree", self.action_load_demo)
        self.act_demo.setToolTip("打开 12 棵模拟树组成的练习数据，不是当前点云的分析结果。")
        self.act_stand = action("林分分析", "tree", self.action_stand, "Ctrl+M")
        self.act_stand.setToolTip("查看自动测得的树高、胸径、冠幅和材积；设置生物量与郁闭度  ·  Ctrl+M")
        self.act_stand.setVisible(False)
        action("快捷键", "keyboard", self._show_keys, "F1", compact=True)
        tb.addSeparator()
        self.act_left = action(
            "标注工具", "left", lambda on: self.model_panel.setVisible(on), "Ctrl+1", compact=True
        )
        self.act_right = action(
            "类别与实例", "right", lambda on: self.label_panel.setVisible(on), "Ctrl+2", compact=True
        )
        for act in (self.act_left, self.act_right):
            act.setCheckable(True)
            act.setChecked(True)
        action("专注视图", "focus", self._toggle_panels, "F11", compact=True)

    def _toggle_panels(self):
        if self._cloud is None:
            return
        if self.act_left.isChecked() or self.act_right.isChecked():
            self._panel_visibility = (self.act_left.isChecked(), self.act_right.isChecked())
            targets = (False, False)
        else:
            targets = getattr(self, "_panel_visibility", (True, True))
        for act, target in zip((self.act_left, self.act_right), targets):
            if target != act.isChecked():
                act.trigger()

    def _show_keys(self):
        QMessageBox.information(
            self,
            "操作与快捷键",
            "浏览    左键旋转，右键或中键平移，滚轮围绕光标缩放，双击设置旋转中心。\n\n"
            "视图    R 全景  ·  P 切换投影  ·  F 聚焦实例  ·  I 隔离实例  ·  F11 隐藏或恢复侧栏\n"
            "着色    1 原始 RGB  ·  2 高程  ·  3 离地高度  ·  4 强度灰度  ·  5 实例  ·  6 类别  ·  V 原图对照\n\n"
            "标注    C 点击分割，左键选树或补选，右键排除，Enter 确认，Esc 取消。\n"
            "修正    Shift / Alt + 左键强制补选 / 排除，Backspace 撤点，F 聚焦，G 回到点选视角，V 对照。\n"
            "           点击已有实例可原位修正。预览时 Ctrl+Z / Ctrl+Y 只撤回 / 恢复提示。\n"
            "编辑    Ctrl 多选  ·  Del 删除  ·  Ctrl+Z 撤销  ·  Ctrl+Y 重做\n"
            "文件    Ctrl+O 打开  ·  Ctrl+S 保存  ·  Ctrl+Shift+S 另存为  ·  Ctrl+E 导出点云\n"
            "数据    Ctrl+Shift+E 导出训练数据  ·  Ctrl+M 当前点云林分分析",
        )

    def _build_central_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(1)
        self.setCentralWidget(splitter)

        # Left Panel: Model Library + Click-to-Segment
        self.model_panel = ModelPanel(self._models)
        self.model_panel.model_changed.connect(self._on_model_changed)
        self.model_panel.run_full_scene_clicked.connect(self._on_run_full_scene)
        self.model_panel.configure_model_clicked.connect(self._on_configure_model)
        self.model_panel.click_mode_toggled.connect(self._on_click_mode_toggled)
        self.model_panel.click_params_changed.connect(self._on_click_params_changed)
        self.model_panel.confirm_preview_clicked.connect(self.confirm_preview)
        self.model_panel.cancel_preview_clicked.connect(self.cancel_preview)
        self.model_panel.encode_scene_clicked.connect(self._prepare_prompts)
        self.model_panel.prompt_model_changed.connect(self._on_prompt_model_changed)
        self.model_panel.prompt_undo.connect(lambda: self._move_prompt(-1))
        self.model_panel.prompt_redo.connect(lambda: self._move_prompt(1))
        self.model_panel.prompt_focus.connect(self._shortcut_focus)
        self.model_panel.chm_prior_toggled.connect(self._on_click_params_changed)
        self.model_panel.show_chm_peaks_toggled.connect(lambda on: self.canvas.set_show_chm_peaks(on))
        splitter.addWidget(self.model_panel)

        self.view_pane = ViewPane(self)
        self.canvas = self.view_pane.canvas
        self.combo_color = self.view_pane.combo_color
        self.model_panel.prompt_polarity_changed.connect(self.canvas.set_negative_tool)
        self.canvas.point_picked.connect(self._on_canvas_point_picked)
        self.canvas.empty_clicked.connect(lambda: self.label_panel.select_instances_external([]))
        self.canvas.gl_info_ready.connect(self._on_gl_info_ready)
        self.canvas.scan_layer_changed.connect(self._scan_layer_changed)
        splitter.addWidget(self.view_pane)

        # Right Panel: Categories + Instance List
        self.label_panel = LabelPanel(self._categories)
        self.label_panel.preset_requested.connect(self._on_category_preset_requested)
        self.label_panel.edit_categories_requested.connect(self._on_edit_categories)
        self.label_panel.instances_selected.connect(self._on_table_instances_selected)
        self.label_panel.change_category_requested.connect(self._on_change_instances_category)
        self.label_panel.delete_instances_requested.connect(self._on_delete_instances)
        self.label_panel.merge_instances_requested.connect(self._on_merge_instances)
        self.label_panel.split_instance_requested.connect(self._on_split_instance)
        self.label_panel.focus_instance_requested.connect(
            lambda iid: (
                self.canvas.focus_preview() if self._has_pending_preview() else self.canvas.focus_instance(iid)
            )
        )
        splitter.addWidget(self.label_panel)

        self.label_panel.btn_isolate.toggled.connect(self.canvas.set_isolated)
        self.label_panel.active_category_changed.connect(self._update_preview_text)
        self.label_panel.active_category_changed.connect(self._update_target_class)
        for i in range(3):
            splitter.setStretchFactor(i, int(i == 1))
        splitter.setSizes([278, 850, 304])

    def _build_statusbar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.lbl_sb_points = QLabel()
        self.lbl_sb_instances = QLabel()
        self.lbl_sb_model = QLabel("已选  ·  " + self._models[self.model_panel.active_model_id].name)
        self.lbl_sb_model.hide()
        self.lbl_sb_msg = StatusText("就绪")
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedSize(125, 8)
        self.progress_bar.setTextVisible(False)
        sb.addWidget(self.lbl_sb_msg, 1)
        for widget in (self.progress_bar, self.lbl_sb_points, self.lbl_sb_instances, self.lbl_sb_model):
            sb.addPermanentWidget(widget)

    def _bind_shortcuts(self):
        def bind(key, slot):
            def invoke():
                if not isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox)):
                    slot()

            QShortcut(QKeySequence(key), self, activated=invoke)

        bind("C", lambda: self.model_panel.btn_click_mode.toggle() if not self._busy else None)
        bind("R", self.canvas.reset_view)
        bind("F", self._shortcut_focus)
        bind("G", self._return_to_prompt)
        for key in ("Return", "Enter", "Space"):
            bind(key, self._shortcut_confirm)
        bind("Escape", self._shortcut_cancel)
        bind("Delete", self._shortcut_delete)
        bind("Backspace", lambda: self._move_prompt(-1))
        for i, mode in enumerate(("rgb", "elevation", "agl", "intensity", "instance", "semantic"), 1):
            bind(str(i), lambda m=mode: self._set_color_mode(m))
        bind("V", self.view_pane.toggle_comparison)
        bind("P", self.view_pane.ortho.toggle)
        bind("I", self.label_panel.btn_isolate.click)

    # ---- Helpers ----

    def _category_map(self) -> Dict[int, CategoryDef]:
        return {c.semantic_id: c for c in self._categories}

    def _has_pending_preview(self) -> bool:
        return self._prompt_session is not None and self._prompt_session.cursor > 0

    def _guard_preview_locked(self, op_name: str) -> bool:
        """Intercept edits/exports while click-segmentation preview is unconfirmed (§6.3)."""
        if self._has_pending_preview():
            QMessageBox.information(
                self,
                "存在未确认的分割预览",
                f"当前有 {self._preview_indices.size:,} 个点的物体分割预览尚未确认。\n"
                f"在执行「{op_name}」之前，请先按 Enter 确认标注，或按 Esc 取消预览。",
            )
            return True
        return False

    def _guard_busy(self) -> bool:
        if self._busy:
            QMessageBox.information(self, "任务运行中", "当前有后台任务正在执行，请等待完成后再操作。")
            return True
        return False

    def _set_busy(self, busy: bool, msg: str = "") -> None:
        self._busy = busy
        self.model_panel.set_busy(busy)
        self.view_pane.welcome.setEnabled(not busy)
        self.label_panel.setEnabled(not busy)
        if busy:
            self.model_panel.btn_run_full.setText("处理中…")
        else:
            self.model_panel.set_cloud_ready(self._cloud is not None)
        for act in (self.act_open_cloud, self.act_open_proj, self.act_demo):
            act.setEnabled(not busy)
        ready = not busy and self._cloud is not None
        for act in (
            self.act_save_proj,
            self.act_save_as,
            self.act_export_laz,
            self.act_export_csv,
            self.act_training,
            self.act_stand,
            self.export_btn,
        ):
            act.setEnabled(ready)
        self._update_undo_redo_actions()
        self.progress_bar.setVisible(busy)
        if not busy:
            self.progress_bar.setValue(0)
        if msg:
            self.lbl_sb_msg.setText(msg)

    def _start_worker(
        self, fn: Callable, on_done: Callable, on_err: Optional[Callable] = None, *args, **kwargs
    ) -> None:
        if self._busy:
            return
        self._set_busy(True, "正在处理…")
        worker = FunctionWorker(fn, *args, **kwargs)
        self._active_worker = worker
        worker.setParent(self)
        worker.finished.connect(worker.deleteLater)
        worker.progress.connect(self._on_worker_progress)
        worker.succeeded.connect(lambda res: self._finish_worker(worker, on_done, res))
        worker.failed.connect(lambda exc: self._fail_worker(worker, on_err, exc))
        worker.start()

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.lbl_sb_msg.setText(msg)

    def _finish_worker(self, worker: FunctionWorker, on_done: Callable, result) -> None:
        if self._active_worker is worker:
            self._active_worker = None
        try:
            on_done(result)
        finally:
            self._set_busy(False)

    def _fail_worker(self, worker: FunctionWorker, on_err: Optional[Callable], exc: Exception) -> None:
        self._set_busy(False, f"任务失败：{exc}")
        if self._active_worker is worker:
            self._active_worker = None
        if on_err is not None:
            on_err(exc)
        else:
            QMessageBox.critical(self, "操作失败", str(exc))

    def _set_color_mode(self, mode: str) -> None:
        self.view_pane.set_color_mode(mode)

    def _update_undo_redo_actions(self):
        session = self._prompt_session
        self.act_undo.setEnabled(
            not self._busy and (self._has_pending_preview() if session else self._undo_stack.can_undo)
        )
        self.act_redo.setEnabled(not self._busy and (session.can_redo if session else self._undo_stack.can_redo))
        self.act_undo.setToolTip("撤回提示  Ctrl+Z" if session else "撤销标注  Ctrl+Z")
        self.act_redo.setToolTip("恢复提示  Ctrl+Y" if session else "重做标注  Ctrl+Y")
        if self._cloud is not None:
            self.setWindowModified(self._dirty())

    def _dirty(self):
        return self._cloud is not None and (
            self._undo_stack.revision != self._saved_revision or self._saved_categories != self._categories
        )

    def _can_replace(self):
        if self._guard_busy() or self._guard_preview_locked("切换文件"):
            return False
        if not self._dirty():
            return True
        buttons = QMessageBox.StandardButton
        choice = QMessageBox.question(
            self,
            "未保存的标注",
            "要先保存当前工程吗？",
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        return choice == buttons.Discard or (choice == buttons.Save and self.action_save_project())

    def closeEvent(self, event):
        if self._busy:
            self.lbl_sb_msg.setText("正在处理数据，请在任务结束后关闭窗口。")
            event.ignore()
        elif self.isVisible() and not self._can_replace():
            event.ignore()
        else:
            self._cancel_analysis()
            self._measure_pool.shutdown(wait=False, cancel_futures=True)
            event.accept()

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if not self._busy and len(urls) == 1 and urls[0].isLocalFile():
            if Path(urls[0].toLocalFile()).suffix.lower() in (
                ".laz",
                ".las",
                ".ply",
                ".pcd",
                ".xyz",
                ".csv",
                ".txt",
                PROJECT_EXT,
            ):
                event.acceptProposedAction()

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            self.load_cloud_file(event.mimeData().urls()[0].toLocalFile())
            event.acceptProposedAction()

    def _instance_records(self):
        return compute_instance_records(
            self._cloud,
            species_map=self._species_map,
            note_map=self._note_map,
            score_kinds=self._stand_context.get("score_kinds"),
        )

    def _refresh_instances_and_canvas(
        self, keep_selection: List[int] | None = None, *, measured=None, context=None, automatic=False
    ) -> None:
        if self._cloud is None:
            self.label_panel.set_instances([])
            self.canvas.set_instance_records([])
            self._update_status_counts()
            return
        if self._prompt_session is not None and not self._has_pending_preview():
            self._clear_preview_state()
        revision = self._undo_stack.revision
        if context is None and revision not in self._revision_details:
            # A caller may have pushed a raw label delta without measurement hints.
            context = {"method": "交互标注 / 编辑后"}
        if context is not None:
            self._revision_details[revision] = _RevisionDetails(
                context, self._species_map, self._note_map, automatic, self._cloud.replace_source_labels
            )
            for stale in self._revision_details.keys() - self._undo_stack.reachable_revisions:
                del self._revision_details[stale]
            # A remeasurement can change the method without changing a single label.
            for key in list(self._stand_cache):
                if key[0] == revision:
                    del self._stand_cache[key]
        details = self._revision_details[revision]
        self._stand_context = details.context
        self._species_map, self._note_map = details.species, details.notes
        self._cloud.replace_source_labels = details.replace_source_labels
        records = self._instance_records()
        restoring_instances = context is None and not self.label_panel._records and bool(records)
        self.label_panel.measurements = {}
        self.view_pane.set_measurements({})
        self.label_panel.set_instances(records, keep_selection=keep_selection or [])
        self.canvas.set_instance_records(records)
        self.view_pane.update_annotation_modes(self._cloud)
        if restoring_instances:
            self._set_color_mode("instance")
        self.canvas.refresh_labels()
        self._update_status_counts(len(records))
        has_labels = bool(records) or bool(np.any(self._cloud.semantic_id > 0))
        self.model_panel.set_result(
            self._stand_context.get("method", "已有标注") if has_labels else "", bool(records)
        )
        self._auto_measure(records, measured, context)
        self._update_undo_redo_actions()

    def _scan_layer_changed(self, using_scan: bool):
        c = self._cloud
        if c is not None and c.voxel_size > 0:
            if using_scan:
                self.lbl_sb_points.setText(f"原始扫描  {c.original_point_count:,} 点")
            else:
                self.lbl_sb_points.setText(f"工作点云  {c.num_points:,} / {c.original_point_count:,} 点")

    def _update_status_counts(self, inst_count: Optional[int] = None) -> None:
        if self._cloud is None:
            self.lbl_sb_points.clear()
            self.lbl_sb_instances.clear()
            return
        c = self._cloud
        if c.voxel_size > 0:
            self._scan_layer_changed(self.canvas.showing_scan)
        else:
            self.lbl_sb_points.setText(f"{c.num_points:,} 点")
        if inst_count is None:
            inst_count = int(len(np.unique(c.instance_id[c.instance_id > 0])))
        self.lbl_sb_instances.setText(f"{inst_count:,} 个实例")

    # ---- File & Project Actions ----

    def action_open_cloud(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "打开点云或工程",
            self._folders.directory(),
            "点云与工程 (*.laz *.las *.pcd *.ply *.xyz *.txt *.csv *.pclproj);;标注工程 (*.pclproj);;所有文件 (*.*)",
        )
        if file_path:
            self.load_cloud_file(file_path)

    def action_open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开标注工程", self._folders.directory(), f"点云标注工程 (*{PROJECT_EXT})"
        )
        if path:
            self.load_cloud_file(path)

    def load_cloud_file(self, file_path: str):
        if self._can_replace():
            self._start_worker(self._read_document, self._on_cloud_loaded, None, Path(file_path).absolute())

    @staticmethod
    def _read_document(path, progress_cb):
        if path.suffix.lower() == PROJECT_EXT:
            progress_cb(5, "正在读取标注工程…")
            cloud, cats, meta = load_project(path)
        else:
            cloud, _ = load_point_cloud(
                path, keep_scan=True, progress_cb=lambda pct, msg: progress_cb(int(0.78 * pct), msg)
            )
            cats, meta = None, {}
        if not cloud.num_points:
            raise ValueError("文件不包含有效点。")
        progress_cb(82, "计算地形与树顶…")
        cache = build_geometric_scene_cache(cloud)
        progress_cb(97, "准备三维视图…")
        return cloud, cache, path, cats, meta

    def _on_cloud_loaded(self, payload):
        cloud, cache, path, categories, meta = payload
        if categories is not None:
            self._categories = categories
            self.label_panel.set_categories(categories)
            # Project files contain data, not trusted machine-local launch commands.
            self.model_panel.set_active_model(meta.get("active_model_id", "geometric_forest"))
        else:
            # Do not reinterpret a forest patch using a previous project's category schema.
            self._categories = cloud.source_categories or default_forest_categories()
            self.label_panel.set_categories(self._categories)
        self._project_path = path if categories is not None else None
        self._install_new_cloud(cloud, cache, meta)
        self._folders.remember("open", path)
        self.setWindowTitle(f"{path.name}[*]  —  PSAM  ·  {APP_VERSION}")
        self.lbl_sb_msg.setText(f"已打开  {path.name}")
        self.lbl_sb_points.setToolTip(
            f"原始 {cloud.original_point_count:,} 点  ·  保留 {cloud.num_points:,} 点\n"
            f"体素 {cloud.voxel_size:.3f} m  ·  离群点 {cloud.outlier_mask.sum():,}\n"
            f"局部原点 {', '.join(f'{v:.3f}' for v in cloud.origin)}"
        )

    def _install_new_cloud(self, cloud, cache=None, meta=None):
        self.label_panel.btn_isolate.setChecked(False)
        self._clear_preview_state()
        self._cancel_analysis()
        self._stand_cache.clear()
        self._stand_context = {}
        self._assumptions = Assumptions()
        self._cloud = cloud
        self.act_demo.setVisible(False)
        self.act_stand.setVisible(True)
        self._revision_details.clear()
        self._scene_cache = cache or build_geometric_scene_cache(cloud)
        if cloud.ground_z is None:
            cloud.ground_z = cloud.xyz[:, 2] - self._scene_cache.agl
        self._select_engine = SelectAnyTreeEngine(cloud, self._scene_cache)
        self._undo_stack.clear()
        self._species_map = (meta or {}).get("species_map", {})
        self._note_map = (meta or {}).get("note_map", {})
        self._saved_revision = self._undo_stack.revision
        self._saved_categories = list(self._categories)
        self._update_target_class()
        self.label_panel.clear_filters()
        self.canvas.set_cloud(cloud, self._category_map(), reset_camera=True)
        if not self.act_left.isEnabled():
            for action in (self.act_left, self.act_right):
                action.setEnabled(True)
                if not action.isChecked():
                    action.trigger()
        self.lbl_sb_model.show()
        self.view_pane.show_cloud(cloud)
        self.canvas.set_chm_peaks(self._scene_cache.chm_peaks_xyz)
        self._deep_model = self._deep_cache = None
        self._proposal_maps.clear()
        self._proposal_params.clear()
        self._on_prompt_model_changed()
        self._refresh_instances_and_canvas(context=(meta or {}).get("analysis_context", {"method": "已有标注"}))
        if not self._busy:
            self._set_busy(False)
        self.canvas.setFocus()

    def action_load_demo(self):
        if not self._can_replace():
            return
        cloud, _ = generate_synthetic_forest_scene(num_trees=12, seed=42, include_high_outliers=True)
        self._project_path = None
        self._categories = default_forest_categories()
        self.label_panel.set_categories(self._categories)
        self._install_new_cloud(cloud)
        self.setWindowTitle(f"示例点云 · 12 棵模拟树[*]  —  PSAM  ·  {APP_VERSION}")
        self.lbl_sb_points.setToolTip("合成林分  ·  12 棵树")
        self.lbl_sb_msg.setText("示例点云   ·   12 棵模拟树，供练习标注")

    def action_save_project(self, save_as=False):
        if self._guard_busy() or self._guard_preview_locked("保存工程") or self._cloud is None:
            return False
        path = self._project_path
        if save_as or not path:
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "保存标注工程",
                str(path or self._folders.suggest(f"project{PROJECT_EXT}", "save")),
                f"点云标注工程 (*{PROJECT_EXT})",
            )
            if not chosen:
                return False
            path = Path(chosen if chosen.lower().endswith(PROJECT_EXT) else chosen + PROJECT_EXT)
        try:
            save_project(
                path,
                self._cloud,
                self._categories,
                active_model_id=self.model_panel.active_model_id,
                species_map=self._species_map,
                note_map=self._note_map,
                analysis_context=self._stand_context,
            )
        except Exception as exc:
            QMessageBox.critical(self, "保存工程失败", str(exc))
            return False
        self._project_path = path
        self._folders.remember("save", path)
        self._saved_revision = self._undo_stack.revision
        self._saved_categories = list(self._categories)
        self.setWindowTitle(f"{path.name}[*]  —  PSAM  ·  {APP_VERSION}")
        self.setWindowModified(False)
        self.lbl_sb_msg.setText(f"工程已保存  ·  {path.name}")
        return True

    def action_export_training(self, profile="npz"):
        if self._guard_busy() or self._guard_preview_locked("导出训练数据") or self._cloud is None:
            return
        dlg = TrainingDialog(self._cloud, self._categories, self, profile)
        try:
            if dlg.exec() != dlg.DialogCode.Accepted:
                return
            scene = dlg.scene.text()
            split = dlg.split.currentData()
            formats = dlg.selected
            suffix = formats[0] if len(formats) == 1 else "training"
            out, _ = QFileDialog.getSaveFileName(
                self, "导出训练数据", self._folders.suggest(f"{scene}_{split}_{suffix}.zip"), "训练包 (*.zip)"
            )
            if not out:
                return

            def exported(path):
                self._folders.remember("export", path)
                self.lbl_sb_msg.setText(f"训练数据已导出  ·  {len(formats)} 种格式  ·  {path.name}")

            self._start_worker(
                export_training,
                exported,
                None,
                self._cloud,
                out,
                formats,
                list(self._categories),
                scene=scene,
                split=split,
                only_present=dlg.compact.isChecked(),
                safe_kitti=True,
                project_path=self._project_path,
            )
        finally:
            dlg.deleteLater()

    def _edited_context(self, changed, method="交互标注 / 编辑后", *, targets=None, manual=False):
        # A correction invalidates the affected seeds only. Do not silently change the height datum of other trees.
        ctx = dict(self._stand_context, method=method)
        changed = set(changed)
        # Reclassifying leaves scores untouched. Splits inherit the source, but a merge
        # or a hand-added point can combine scores that no longer share a scale.
        if targets is not None and ctx.get("score_kinds"):
            kinds = ctx["score_kinds"].copy()
            sources = {kinds.pop(i, "") for i in changed}
            if any(sources):
                kind = MIXED if manual or len(sources) > 1 else sources.pop()
                kinds.update(dict.fromkeys(targets, kind))
            ctx["score_kinds"] = kinds
        if "stem_hints" in ctx:
            ctx["stem_hints"] = {i: v for i, v in ctx["stem_hints"].items() if i not in changed}
        return ctx

    def _analysis_key(self):
        return (self._undo_stack.revision, tuple((c.semantic_id, c.name) for c in self._categories))

    def _cancel_analysis(self):
        self._measure_timer.stop()
        if self._stand_future is not None:
            self._stand_future.cancel()
            self._stand_future = None

    def _cache_analysis(self, result):
        self._stand_result = result
        if not result:
            return
        r = result[0]
        key = self._analysis_key()
        self._stand_cache.pop(key, None)
        self._stand_cache[key] = self._stand_context, result
        while len(self._stand_cache) > 4:
            self._stand_cache.pop(next(iter(self._stand_cache)))
        self.label_panel.set_measurements(r)
        self.view_pane.set_measurements(self.label_panel.measurements)
        self.act_stand.setToolTip(
            f"{r['segmentation']}  ·  {r['tree_ids']} 株  ·  冠幅 {r['crown_diameter_m']['n']} 株  ·  严检胸径 {r['dbh_cm']['n']} 株   Ctrl+M"
        )

    def _auto_measure(self, records, measured, context):
        # The timer reads only the current future. Running tasks hold independent label snapshots,
        # never widget references. A superseded result cannot overwrite a later edit or file.
        self._cancel_analysis()
        self._stand_result = None
        self._plot_state = None
        self.act_stand.setToolTip("查看单木和林分参数  ·  Ctrl+M")
        if context is None and self._analysis_key() in self._stand_cache:
            self._stand_context, (report, grid) = self._stand_cache[self._analysis_key()]
            self._cache_analysis((recalculate(report, self._assumptions), grid))
            return
        if measured is not None:
            self._cache_analysis(measured.analysis)
            if measured.error:
                self.act_stand.setToolTip("自动测量未完成：" + measured.error + "，点击重试。")
            return
        if not records:
            return
        work = copy(self._cloud)
        for attr in ("instance_id", "semantic_id", "confidence"):
            setattr(work, attr, getattr(work, attr).copy())
        self._stand_future = self._measure_pool.submit(
            analyze_stand, work, list(self._categories), context=self._stand_context, assumptions=self._assumptions
        )
        self.act_stand.setToolTip("正在后台更新单木参数，点击查看…")
        self._measure_timer.start()

    def _poll_analysis(self):
        future = self._stand_future
        if future is None or not future.done():
            return
        self._measure_timer.stop()
        self._stand_future = None
        try:
            self._cache_analysis(future.result())
        except Exception as exc:
            self.act_stand.setToolTip(f"自动测量未完成：{exc}，点击重试。")
            if not self._busy:
                self.lbl_sb_msg.setText("单木参数未更新：" + str(exc))

    def _with_analysis(self, callback):
        if self._stand_result is not None:
            callback(self._stand_result)
            return
        future = self._stand_future
        self._stand_future = None
        self._measure_timer.stop()

        def wait_or_measure(cloud, cats, progress_cb=None):
            if future is not None:
                return future.result()
            return analyze_stand(cloud, cats, context=ctx, assumptions=assumptions, progress_cb=progress_cb)

        ctx = self._stand_context
        assumptions = self._assumptions

        def ready(result):
            self._cache_analysis(result)
            callback(result)

        self._start_worker(wait_or_measure, ready, None, self._cloud, list(self._categories))

    def action_stand(self):
        if self._guard_busy() or self._guard_preview_locked("分析林分") or self._cloud is None:
            return
        self._with_analysis(self._show_stand)

    def _show_stand(self, result):
        r, _ = result
        self.lbl_sb_msg.setText(f"林分分析  ·  {r['valid_points']:,} 个有效工作点  ·  {r['tree_ids']} 个树木实例")
        dlg = StandDialog(result, self._cloud, self._project_path, self)
        self._stand_dialog = dlg
        if self._plot_state:
            dlg.restore_plot(self._plot_state)
        selected = self.label_panel.selected_instance_ids()
        if len(selected) == 1:
            dlg.select_tree(selected[0])
        dlg.focus_tree.connect(self._focus_tree)
        dlg.color_by.connect(self._set_color_mode)
        dlg.resample.connect(self._resample_stand)
        dlg.finished.connect(self._close_stand)
        dlg.open()

    def _close_stand(self):
        dlg = self._stand_dialog
        if dlg is not None:
            self._assumptions = Assumptions(**dlg.report["assumptions"])
            self._plot_state = dlg.plot_state()
            self._cache_analysis((dlg.report, dlg.grid))
            dlg.deleteLater()
            self._stand_dialog = None

    def _resample_stand(self):
        dlg = self._stand_dialog
        if dlg is None or self._busy:
            return
        previous = dlg.report, dlg.grid
        tab = dlg.pages.currentIndex()
        group = dlg.grouping.currentIndex()
        dlg.accept()

        def restore(result):
            self._cache_analysis(result)
            self._show_stand(result)
            self._stand_dialog.tabs[tab].click()
            self._stand_dialog.grouping.setCurrentIndex(group)
            self._stand_dialog.mode.setCurrentIndex(2)

        def failed(error):
            QMessageBox.warning(self, "无法复测胸径", f"{error}\n已保留工作点分析。")
            restore(previous)

        self._start_worker(
            analyze_stand,
            restore,
            failed,
            self._cloud,
            list(self._categories),
            native=True,
            context=self._stand_context,
            assumptions=self._assumptions,
        )

    def _focus_tree(self, uid):
        self.label_panel.btn_isolate.setChecked(False)
        self.label_panel.select_instances_external([uid])
        self.canvas.focus_instance(uid)
        self.lbl_sb_msg.setText(f"已定位树木 #{uid}  ·  R 返回全景")

    def action_export_laz(self) -> None:
        if self._guard_busy() or self._guard_preview_locked("导出 LAZ"):
            return
        if self._cloud is None:
            QMessageBox.warning(self, "提示", "请先打开点云。")
            return

        src_path = Path(self._cloud.source_path) if self._cloud.source_path else None
        has_full = bool(
            src_path is not None
            and src_path.exists()
            and src_path.suffix.lower() in (".laz", ".las")
            and (self._cloud.source_rows is not None or self._cloud.original_point_count == self._cloud.num_points)
        )

        dlg = ExportLazOptionsDialog(
            has_full_res_source=has_full,
            original_count=self._cloud.original_point_count,
            working_count=self._cloud.num_points,
            replace_source_labels=self._cloud.replace_source_labels,
            parent=self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        out_path, _ = QFileDialog.getSaveFileName(
            self, "导出标注 LAZ", self._folders.suggest("labeled_output.laz"), "LAZ 点云 (*.laz);;LAS 点云 (*.las)"
        )
        if not out_path:
            return

        if src_path and Path(out_path).resolve() == src_path.resolve():
            QMessageBox.warning(self, "请另存文件", "不要覆盖原始点云，请选择其他输出路径。")
            return
        if (dlg.full_resolution or dlg.rb_retained.isChecked()) and src_path is not None:
            self._start_worker(
                export_laz_full_resolution,
                lambda res: self._on_export_laz_done(res[0], res[1]),
                None,
                self._cloud,
                src_path,
                out_path,
                categories=list(self._categories),
                working_only=dlg.rb_retained.isChecked(),
            )
        else:
            self._start_worker(
                export_laz,
                lambda out_p: self._on_export_laz_done(out_p, self._cloud.num_points if self._cloud else 0),
                None,
                self._cloud,
                out_path,
                categories=list(self._categories),
            )

    def _on_export_laz_done(self, out_path: Path, count: int) -> None:
        self._folders.remember("export", out_path)
        self.lbl_sb_msg.setText(f"导出完成  ·  {out_path.name}  ·  {count:,} 点")

    def action_export_csv(self) -> None:
        if self._guard_busy() or self._guard_preview_locked("导出 CSV"):
            return
        if self._cloud is None:
            QMessageBox.warning(self, "提示", "请先打开点云。")
            return
        records = self._instance_records()
        if not records:
            QMessageBox.information(self, "提示", "当前没有已标注的实例可导出。")
            return
        self._with_analysis(partial(self._export_inventory, records))

    def _export_inventory(self, records, result):
        out_path, _ = QFileDialog.getSaveFileName(
            self, "导出单木/目标清单 CSV", self._folders.suggest("instances_inventory.csv"), "CSV 表格 (*.csv)"
        )
        if not out_path:
            return
        if self._cloud.source_path and Path(out_path).resolve() == Path(self._cloud.source_path).resolve():
            QMessageBox.warning(self, "请另存文件", "不要覆盖原始点云，请选择其他输出路径。")
            return
        try:
            export_instances_csv(
                records,
                self._category_map(),
                out_path,
                report=result[0],
                sources=(self._cloud.source_path, self._project_path),
            )
            self._folders.remember("export", out_path)
            self.lbl_sb_msg.setText(f"CSV 清单已导出：{Path(out_path).name} ({len(records)} 条)")
        except Exception as exc:
            QMessageBox.critical(self, "导出 CSV 失败", str(exc))

    # ---- Model Inference (§6.1) ----

    def _update_target_class(self):
        cat = self._category_map().get(self.label_panel.active_semantic_id)
        self.model_panel.set_target_class(cat.display_name.split(" (")[0] if cat else "目标")

    def _on_model_changed(self, model_id: str) -> None:
        spec = self._models[model_id]
        if self._click_mode:
            return
        self.lbl_sb_model.setText("已选  ·  " + spec.name[:24])
        self.lbl_sb_model.setToolTip(f"已选模型：{spec.name}。点击运行才会更新结果。")
        if self._cloud is not None and not self._busy:
            hint = "点击运行后更新结果" if spec.status == "ready" else spec.status_label
            self.lbl_sb_msg.setText(f"已选「{spec.name}」  ·  {hint}")

    def _on_configure_model(self, model_id: str) -> None:
        spec = self._models[model_id]
        dlg = ModelConfigDialog(spec, self)
        if dlg.exec() == dlg.DialogCode.Accepted and not spec.is_builtin:
            cmd, cwd = dlg.get_config()
            configure_external_model(spec, cmd, cwd)
            self._proposal_maps.pop(model_id, None)
            self._proposal_params.pop(model_id, None)
            try:
                save_user_model_configs(self._models)
            except OSError as exc:
                QMessageBox.warning(self, "配置仅在本次生效", f"无法写入当前用户的模型配置：{exc}")
            self.model_panel.refresh_model_list_labels()

    def _on_run_full_scene(self, model_id: str, params: dict, preserve_existing: bool) -> None:
        if self._guard_busy() or self._guard_preview_locked("自动标注"):
            return
        if self._cloud is None or self._cloud.num_points == 0:
            QMessageBox.warning(self, "提示", "请先打开点云，或点击顶部「示例点云」。")
            return

        spec = self._models[model_id]
        if not spec.is_builtin and spec.status != "ready":
            QMessageBox.warning(
                self,
                f"模型未配置 — {spec.name}",
                f"模型「{spec.name}」当前状态为「{spec.status_label}」，无法运行（软件不会返回伪造结果）。\n\n"
                f"安装与配置步骤：\n{spec.install_steps}",
            )
            return

        if model_id in ("geometric_general", "voxel_dbscan"):
            params = {**params, "object_semantic_id": self.label_panel.active_semantic_id}
        labels = self._cloud.labeled_mask()
        prot = labels if preserve_existing and labels.any() else None
        if prot is not None and not np.any(~prot & ~self._cloud.outlier_mask):
            self.lbl_sb_msg.setText("没有可补标的点，已保留原结果。取消勾选可全场重算。")
            return
        details = self._revision_details[self._undo_stack.revision]
        if prot is None and not details.automatic and (labels.any() or np.any(self._cloud.semantic_id > 0)):
            warning = f"将用「{spec.name}」重新分割整个工作点云，替换导入或手工修改的标注。"
            if labels.any():
                warning += "\n旧实例的树种和备注不会转给新实例。要保留已有实例，请选「否」，再勾选「本次只补标」。"
            if (
                QMessageBox.question(
                    self,
                    "替换已有标注？",
                    warning + "\n\n成功后可按 Ctrl+Z 撤销。是否继续？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        self.model_panel.chk_preserve.setChecked(False)
        self._start_worker(
            segment_and_measure,
            lambda out: self._on_full_scene_done(spec, out, prot),
            self._on_full_scene_failed,
            spec,
            copy(self._cloud),
            param_values=params,
            protected_mask=prot,
            categories=list(self._categories),
            general=self.label_panel.combo_preset.currentData() == "general",
            prior=self._stand_context,
            assumptions=self._assumptions,
        )

    def _on_full_scene_done(self, spec: ModelSpec, out: SegmentationOutput | MeasuredScene, protected=None) -> None:
        if self._cloud is None:
            return
        cloud = self._cloud
        measured = out if isinstance(out, MeasuredScene) else None
        if measured:
            out = measured.segmentation
            context = measured.context
        else:
            try:
                context = prepare_labels(
                    spec,
                    cloud,
                    out,
                    protected,
                    self.label_panel.combo_preset.currentData() == "general",
                    self._stand_context,
                )
            except ValueError as exc:
                self._on_full_scene_failed(exc)
                return

        supplement = protected is not None and bool(np.any(protected))
        predicted = out.instance_id > 0
        if supplement:
            predicted &= ~protected
        has_instances = bool(predicted.any())
        # Some external adapters are semantic classifiers. They can label an
        # unsegmented scene, but an empty instance result must not erase trees.
        semantic_only = (
            not spec.is_builtin
            and not supplement
            and not np.any(cloud.instance_id > 0)
            and np.any(out.semantic_id > 0)
        )
        if not has_instances and not semantic_only:
            reason = "没有可补标的新实例" if supplement else "未检出有效实例"
            self.lbl_sb_msg.setText(f"{reason}，未替换已有标注  ·  {spec.name}  ·  {out.summary_text}")
            return

        previous = self._revision_details[self._undo_stack.revision]
        operation = "补标" if supplement else "全场重算"
        old_count = len(self.label_panel._records)
        reassigned = np.count_nonzero(cloud.instance_id != out.instance_id)
        reclassified = np.count_nonzero(cloud.semantic_id != out.semantic_id)
        changed = self._undo_stack.apply_change(
            cloud,
            None,
            out.instance_id,
            out.semantic_id,
            out.confidence,
            description=f"{operation}（{spec.name}）",
        )
        if changed and not supplement:
            # New instance #1 is not necessarily the same tree as old #1.
            self._species_map, self._note_map = {}, {}
            cloud.replace_source_labels = cloud.source_labels is not None
        self.label_panel.btn_isolate.setChecked(False)
        self.label_panel.clear_filters()
        if changed or (measured and measured.analysis):
            self._refresh_instances_and_canvas(
                measured=measured,
                context=context,
                automatic=(changed and not supplement) or previous.automatic,
            )
        else:
            self._refresh_instances_and_canvas()
        if changed and not supplement:
            self.label_panel.table.scrollToTop()
        self._set_color_mode("instance" if has_instances else "semantic")
        if not changed:
            self.lbl_sb_msg.setText(f"已{operation}，标注没有变化  ·  {spec.name}")
            return
        count = len(self.label_panel._records)
        if reassigned:
            delta = f"实例号改变 {reassigned:,} 点  ·  类别改变 {reclassified:,} 点"
        elif reclassified:
            delta = f"类别改变 {reclassified:,} 点"
        else:
            delta = f"评分更新 {self._undo_stack.last_change_size:,} 点"
        message = f"{operation}完成  ·  实例 {old_count:,} → {count:,}  ·  {delta}  ·  Ctrl+Z 撤销"
        detail = f"{spec.name}  ·  {out.summary_text}"
        if measured and measured.error:
            message += "  ·  测量未完成"
            detail += "\n" + measured.error
        elif self._stand_result and self._stand_result[0]["tree_ids"]:
            report = self._stand_result[0]
            detail += f"\n已测 {report['tree_ids']} 株，胸径严检 {report['dbh_cm']['n']} 株  ·  Ctrl+M 查看"
        self.lbl_sb_msg.setText(message, detail)

    def _on_full_scene_failed(self, exc: Exception) -> None:
        self.lbl_sb_msg.setText(f"分割失败，已保留原结果  ·  {exc}")
        if isinstance(exc, ModelNotConfiguredError):
            QMessageBox.warning(self, "模型未配置", str(exc))
        else:
            QMessageBox.critical(self, "模型推理失败", str(exc))

    # ---- Single-tree proposal and non-destructive, ordered point prompts ----

    def _on_prompt_model_changed(self):
        if self._prompt_session is not None and not self._has_pending_preview():
            self._clear_preview_state()
        panel = self.model_panel
        mid = panel.prompt_model
        if self._click_mode:
            self.lbl_sb_model.setText(panel.encoder.currentText())
            self.lbl_sb_model.setToolTip(panel.lbl_model_hint.text())
        if self._cloud is None:
            panel.set_scene_cache_status(False, "请先打开点云")
            return
        # An automatic model may have been tuned since its candidates were created.
        if mid in self._proposal_maps and self._proposal_params.get(mid) != panel.prompt_parameters(mid):
            self._proposal_maps.pop(mid, None)
            self._proposal_params.pop(mid, None)
        use_deep = self._deep_model == mid.removesuffix("_vote") and self._deep_cache is not None
        self._select_engine.set_cache(self._deep_cache if use_deep else self._scene_cache)
        if use_deep:
            if mid.endswith("_vote"):
                n = int(self._deep_cache.vote_proposals.max(initial=0))
                panel.set_scene_cache_status(
                    True, f"树干投票  ·  {n} 个中心" if n else "没有可靠峰值，将使用特征分割。"
                )
            else:
                panel.set_scene_cache_status(True, f"特征已就绪  ·  {len(self._deep_cache.vox_xyz):,} 体素")
        elif mid in self._proposal_maps:
            ids = self._proposal_maps[mid]
            panel.set_scene_cache_status(True, f"已就绪  ·  {int(ids.max(initial=0)):,} 棵候选树")
        elif mid in ("local", "general"):
            panel.set_scene_cache_status(True, "已就绪  ·  无需预计算")
        else:
            panel.set_scene_cache_status(False, "首次点选时自动准备，后续直接复用。")

    def _prepare_prompts(self, seed=None):
        """Warm the selected model without installing a single annotation."""
        if self._busy or self._cloud is None or self._has_pending_preview():
            return
        mid = self.model_panel.prompt_model
        if mid in ("local", "general"):
            return
        camera = self.canvas.camera_snapshot()
        params = self.model_panel.prompt_parameters(mid)

        def prepared(result):
            if isinstance(result, SceneFeatureCache):
                self._deep_model = mid.removesuffix("_vote")
                self._deep_cache = result
            else:
                self._proposal_maps[mid] = result.instance_id
                self._proposal_params[mid] = params
            self._on_prompt_model_changed()
            self.lbl_sb_msg.setText(f"{self.model_panel.encoder.currentText()} 已就绪，点击一棵树开始。")
            if seed is not None and self._click_mode and mid == self.model_panel.prompt_model:
                self._apply_prompt(seed, True, camera)

        def failed(exc):
            self.lbl_sb_msg.setText("场景准备失败。可切换到「局部连通」后再点选。")
            QMessageBox.warning(self, "首点模型不可用", f"{exc}\n\n可切换「局部连通 · CPU」直接点选。")

        if mid.removesuffix("_vote") in ("treelearn", "treelearn_tls"):
            self._start_worker(
                encode_scene_with_local_treelearn,
                prepared,
                failed,
                self._cloud,
                base_cache=copy(self._scene_cache),
                tls=mid.removesuffix("_vote") == "treelearn_tls",
            )
        elif seed is not None and self._models[mid].is_builtin and self._cloud.num_points <= 150_000:
            # Small scenes complete within one frame or two; avoid a worker race
            # when the next click immediately follows the first.
            try:
                result = run_model_inference(self._models[mid], copy(self._cloud), params)
            except Exception as exc:
                failed(exc)
                return
            prepared(result)
        else:
            self._start_worker(run_model_inference, prepared, failed, self._models[mid], copy(self._cloud), params)

    def _on_click_mode_toggled(self, enabled: bool) -> None:
        if not enabled and self._has_pending_preview():
            self.model_panel.btn_click_mode.setChecked(True)
            self.lbl_sb_msg.setText("请先确认或取消预览，再切换自动标注。")
            return
        self.label_panel.btn_isolate.setChecked(False)
        self._click_mode = bool(enabled)
        self.canvas.set_click_mode(enabled)
        if enabled:
            self._on_prompt_model_changed()
            self.lbl_sb_msg.setText("左键点选目标，继续左键补选，单击右键排除。")
        else:
            self._clear_preview_state()
            self._on_model_changed(self.model_panel.active_model_id)
            self.lbl_sb_msg.setText("已返回浏览模式")
        self.canvas.setFocus()

    def _on_click_params_changed(self, _params=None):
        if self._prompt_session is None or self._busy:
            return
        try:
            self._prompt_session = self._prompt_session.reconfigured(
                self.model_panel.current_click_params(), self.model_panel.use_chm_prior
            )
        except (ValueError, MemoryError) as exc:
            self.lbl_sb_msg.setText(f"无法更新预览：{exc}")
            return
        self._show_prompt_result("已按当前参数重新分割")

    def _on_canvas_point_picked(self, point_idx: int, button_mode: str) -> None:
        if (
            self._busy
            or self._cloud is None
            or self._select_engine is None
            or not 0 <= point_idx < self._cloud.num_points
        ):
            return
        existing_inst = int(self._cloud.instance_id[point_idx])
        if not self._click_mode or self.label_panel.btn_isolate.isChecked():
            ids = set(self.label_panel.selected_instance_ids()) if button_mode == "toggle" else set()
            if existing_inst > 0:
                ids.symmetric_difference_update([existing_inst])
            self.label_panel.select_instances_external(sorted(ids))
            if ids:
                self.lbl_sb_msg.setText(f"已选 {len(ids)} 个实例  ·  Ctrl 多选，F 聚焦")
            return
        positive = button_mode != "add_neg" and (
            button_mode == "add_pos" or not self.model_panel.btn_negative.isChecked()
        )
        if not self._has_pending_preview():
            if not positive:
                self.lbl_sb_msg.setText("请先用左键选树，再用右键排除多余部分。")
                return
            if self._cloud.outlier_mask[point_idx]:
                self.lbl_sb_msg.setText("不能以离群点为起点，请点击树干或树冠。")
                return
            if existing_inst <= 0 and not self.model_panel.model_prepared:
                self._prepare_prompts(point_idx)
                return
        self._apply_prompt(point_idx, positive)

    def _return_to_prompt(self):
        if not self._has_pending_preview() or self._busy:
            return
        cursor = self._prompt_session.cursor
        if 0 < cursor <= len(self._prompt_cameras):
            state = self._prompt_cameras[cursor - 1]
            self.view_pane.ortho.setChecked(state[-1])
            self.canvas.restore_camera(state)
            if self.canvas.preview_hidden:
                self.view_pane.toggle_comparison()
            self.lbl_sb_msg.setText("已回到最后一个提示的点选视角，标注未改变。")
            self.canvas.setFocus()

    def _apply_prompt(self, point_idx, positive, camera=None):
        start = perf_counter()
        panel = self.model_panel
        initial = not self._has_pending_preview()
        try:
            if initial:
                self._compared_from = None
                # Refining an existing instance bypasses scene preparation entirely,
                # even when an uncached hybrid model is selected.
                proposals = None
                if self._cloud.instance_id[point_idx] <= 0:
                    proposals = (
                        stem_proposals(self._deep_cache, point_idx)
                        if panel.prompt_model.endswith("_vote")
                        else self._proposal_maps.get(panel.prompt_model)
                    )
                self._prompt_session = PromptSession(
                    self._select_engine,
                    point_idx,
                    panel.current_click_params(),
                    panel.use_chm_prior,
                    proposals,
                )
            else:
                self._prompt_session.add(point_idx, positive, panel.ranges.checkedId() / 100.0)
        except (ValueError, MemoryError) as exc:
            self.lbl_sb_msg.setText(f"未改变选区：{exc}")
            return
        session = self._prompt_session
        self._prompt_cameras[session.cursor - 1 :] = [camera or self.canvas.camera_snapshot()]
        if initial:
            if session.instance_id:
                detail = f"精修原实例 #{session.instance_id}，保留原类别和编号"
            elif session.proposal_ids is not None and not session.used_proposal:
                detail = (
                    "没有可靠的投票，已使用特征分割"
                    if panel.prompt_model.endswith("_vote")
                    else "未匹配候选树，已改用局部连通"
                )
            else:
                if panel.prompt_model.endswith("_vote"):
                    detail = "已按树干投票选取目标" if session.used_proposal else "已使用树冠特征选取目标"
                else:
                    detail = f"{panel.encoder.currentText()}  ·  已选取目标"
        else:
            detail = "补选" if positive else "排除"
        self._show_prompt_result(detail, (perf_counter() - start) * 1000)

    def _comparison_choices(self):
        """Return actual decoder and alternative for an unedited, single-click mask."""
        session = self._prompt_session
        if not session or not session.cursor or session.instance_id:
            return "", ""
        mid = self.model_panel.prompt_model
        if mid in ("geometric_forest", "axis_forest"):
            axis = (mid == "axis_forest") != (self._compared_from is not None)
            return ("分层树轴", "树干竞争") if axis else ("树干竞争", "分层树轴")
        if mid.startswith("treelearn") and self._deep_cache is not None:
            index = session.steps[0].index
            if self._deep_cache.vote_proposals[index] > 0:
                return ("中心投票", "深度特征") if session.used_proposal else ("深度特征", "中心投票")
        return "", ""

    def _compare_first_point(self):
        # The other decoder never sees a re-picked screen pixel or any new
        # annotation. The original session can be restored bit for bit.
        session = self._prompt_session
        if self._busy or not session or session.cursor != 1 or len(session.steps) != 1:
            return
        current, alternate = self._comparison_choices()
        if not alternate:
            return
        if self._compared_from is not None:
            self._prompt_session, self._compared_from = self._compared_from, None
            self._show_prompt_result(f"已换回{alternate}，首点未改变")
            return
        first = session.steps[0].index

        def try_map(proposals):
            if self._prompt_session is not session or session.cursor != 1:
                return
            try:
                other = PromptSession(self._select_engine, first, session.params, session.use_chm, proposals)
            except (ValueError, MemoryError) as exc:
                self.lbl_sb_msg.setText(f"对比失败，保留原预览：{exc}")
                return
            if proposals is not None and not other.used_proposal:
                self.lbl_sb_msg.setText(f"{alternate}没有匹配该点的候选，保留原预览。")
                return
            self._compared_from = session
            self._prompt_session = other
            self._show_prompt_result(f"同点对比：{current} → {alternate}，确认后才写入")

        mid = self.model_panel.prompt_model
        if mid.startswith("treelearn"):
            try_map(None if session.used_proposal else self._deep_cache.vote_proposals)
            return
        mid = "axis_forest" if mid == "geometric_forest" else "geometric_forest"
        params = self.model_panel.prompt_parameters(mid)
        if mid in self._proposal_maps and self._proposal_params.get(mid) == params:
            try_map(self._proposal_maps[mid])
            return

        def prepared(result):
            self._proposal_maps[mid] = result.instance_id
            self._proposal_params[mid] = params
            try_map(result.instance_id)

        def failed(exc):
            self.lbl_sb_msg.setText(f"对比失败，保留原预览：{exc}")

        self._start_worker(run_model_inference, prepared, failed, self._models[mid], copy(self._cloud), params)

    def _show_prompt_result(self, action, elapsed=None):
        session = self._prompt_session
        previous = self._preview_indices.size
        active = self._has_pending_preview()
        self._preview_mask = session.mask if active else None
        self._preview_indices = np.flatnonzero(session.mask).astype(np.int32)
        self._pos_prompts, self._neg_prompts = session.prompts()
        self._preview_delta = self._preview_indices.size - previous if previous and active else None
        tag = f"精修 #{session.instance_id}" if session.instance_id else "新实例"
        self.canvas.set_preview(
            self._preview_indices,
            self._pos_prompts,
            self._neg_prompts,
            paired_chm_peak_xyz=session.peak if active else None,
            extra_hud_text=tag,
        )
        self.view_pane.set_preview_mode(active, self._cloud)
        self._update_preview_text()
        self._update_undo_redo_actions()
        if active and self._preview_delta == 0 and action in ("补选", "排除"):
            action = "已加保留点，请点橙色外的遗漏区域" if action == "补选" else "已加排除点，请点橙色内的多余区域"
        if self._preview_delta:
            action += f"  {self._preview_delta:+,} 点"
        if elapsed is not None:
            action += f"  ·  {elapsed:.0f} ms"
        self.lbl_sb_msg.setText(action)
        self.canvas.setFocus()

    def _update_preview_text(self):
        session = self._prompt_session
        active = self._has_pending_preview()
        iid = session.instance_id if active else 0
        cat = self._category_map().get(session.semantic_id if iid else self.label_panel.active_semantic_id)
        name = cat.display_name.split(" (")[0] if cat else "未分类"
        self.model_panel.set_preview_active(
            active,
            (f"精修 #{iid}  ·  {name}" if iid else f"新实例  ·  {name}") if active else "",
            count=len(self._preview_indices),
            pos=len(self._pos_prompts),
            neg=len(self._neg_prompts),
            delta=self._preview_delta,
            target="保留原编号与类别  ·  V 对照" if iid else "橙色为待确认区域  ·  V 对照",
            redo=session is not None and session.can_redo,
            original=session.initial_count if iid else 0,
            added=int(np.count_nonzero(self._cloud.instance_id[self._preview_indices] <= 0)) if iid else 0,
        )
        method, other = self._comparison_choices()
        button = self.model_panel.btn_compare
        button.setVisible(bool(other) and len(session.steps) == 1)
        if other:
            button.setText(("同点对比  ·  " + other) if self._compared_from is None else ("换回" + other))
            label = (
                method
                if session.used_proposal or self.model_panel.prompt_model.startswith("treelearn")
                else "局部连通"
            )
            self.model_panel.lbl_target.setText(f"当前：{label}  ·  V 对照原图")
        if active:
            last = session.steps[session.cursor - 1].index
            self.model_panel.set_prompt_location(self._cloud, last, self._scene_cache.agl[last])
        self.label_panel.set_preview_lock(active, existing=bool(iid))

    def _move_prompt(self, direction):
        session = self._prompt_session
        if self._busy or session is None or not 0 <= session.cursor + direction <= len(session.steps):
            return
        session.move(session.cursor + direction)
        self._show_prompt_result("已撤回一个提示" if direction < 0 else "已恢复一个提示")

    def confirm_preview(self) -> None:
        if self._busy or self._cloud is None or not self._has_pending_preview() or not self._preview_indices.size:
            return
        cloud, session = self._cloud, self._prompt_session
        editing = session.instance_id > 0
        iid = session.instance_id or cloud.next_instance_id()
        sem = session.semantic_id if editing else self.label_panel.active_semantic_id
        added = session.mask & (cloud.instance_id <= 0) & ~cloud.outlier_mask
        changed = added.copy()
        if editing:
            changed |= (cloud.instance_id == iid) & ~session.mask & ~cloud.outlier_mask
        rows = np.flatnonzero(changed).astype(np.int32)
        plus = added[rows]
        # One transaction even when the same edit both adds and removes points.
        # Unchanged samples keep their original confidence and semantic fields.
        desc = ("精修" if editing else "标注") + f"实例 #{iid}"
        written = self._undo_stack.apply_change(
            cloud,
            rows,
            np.where(plus, iid, 0),
            np.where(plus, sem, 0),
            np.where(plus, 1.0, 0.0),
            description=desc,
        )
        self._clear_preview_state()
        if written:
            self.label_panel.clear_filters()
            self._refresh_instances_and_canvas(
                keep_selection=[iid],
                context=self._edited_context(
                    [iid],
                    "交互确认 · " + self.model_panel.encoder.currentText(),
                    targets=[iid],
                    manual=bool(plus.any()),
                ),
            )
            n_add = int(plus.sum())
            self.lbl_sb_msg.setText(
                f"已{desc}  ·  增加 {n_add:,} 点，移除 {len(rows) - n_add:,} 点  ·  Ctrl+Z 撤销"
            )
        else:
            self.lbl_sb_msg.setText("选区未变化，原标注保持不变。")
        self.canvas.setFocus()

    def cancel_preview(self) -> None:
        self._clear_preview_state()
        self.lbl_sb_msg.setText("已取消预览，未更改任何标注。")
        self.canvas.setFocus()

    def _clear_preview_state(self) -> None:
        self._prompt_cameras.clear()
        self._compared_from = None
        self._prompt_session = None
        self._pos_prompts.clear()
        self._neg_prompts.clear()
        self._preview_indices = np.zeros(0, dtype=np.int32)
        self._preview_mask = None
        self._preview_delta = None
        self.canvas.set_preview(self._preview_indices)
        self.view_pane.set_preview_mode(False, self._cloud)
        self._update_preview_text()
        self._update_undo_redo_actions()

    # ---- Manual Correction & Editing (§6.3) ----

    def _on_table_instances_selected(self, ids: List[int]) -> None:
        self.canvas.set_selected_instances(ids)

    def _on_change_instances_category(self, ids: List[int], target_sem_id: int) -> None:
        if self._busy or self._cloud is None or self._guard_preview_locked("修改类别"):
            return
        mask = np.isin(self._cloud.instance_id, ids)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        changed = self._undo_stack.apply_change(
            self._cloud,
            idx,
            new_instance_id=self._cloud.instance_id[idx],
            new_semantic_id=target_sem_id,
            description=f"修改 {len(ids)} 个实例类别",
        )
        if not changed:
            self.lbl_sb_msg.setText("所选实例已经是该类别")
            return
        self.label_panel.clear_filters()
        self._refresh_instances_and_canvas(keep_selection=ids, context=self._edited_context(ids))
        self.lbl_sb_msg.setText(f"已修改 {len(ids)} 个实例的语义类别")

    def _on_delete_instances(self, ids: List[int]) -> None:
        if self._busy or self._cloud is None or self._guard_preview_locked("删除实例"):
            return
        mask = np.isin(self._cloud.instance_id, ids)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        self._undo_stack.apply_change(
            self._cloud,
            idx,
            new_instance_id=0,
            new_semantic_id=0,
            new_confidence=1.0,
            description=f"删除 {len(ids)} 个实例",
        )
        self.canvas.set_selected_instances([])
        self._refresh_instances_and_canvas(context=self._edited_context(ids, targets=[]))
        self.lbl_sb_msg.setText(f"已删除 {len(ids)} 个实例（{idx.size:,} 点重置为未标注）")

    def _on_merge_instances(self, ids: List[int]) -> None:
        if self._busy or self._cloud is None or len(ids) < 2 or self._guard_preview_locked("合并实例"):
            return
        target_id = int(min(ids))
        mask = np.isin(self._cloud.instance_id, ids)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        # Inherit semantic id from target instance
        t_sem_vals = self._cloud.semantic_id[self._cloud.instance_id == target_id]
        target_sem = int(t_sem_vals[0]) if t_sem_vals.size > 0 else self.label_panel.active_semantic_id
        self._undo_stack.apply_change(
            self._cloud,
            idx,
            new_instance_id=target_id,
            new_semantic_id=target_sem,
            description=f"合并实例 {ids} -> #{target_id}",
        )
        self.label_panel.clear_filters()
        self._refresh_instances_and_canvas(
            keep_selection=[target_id], context=self._edited_context(ids, targets=[target_id])
        )
        self._update_undo_redo_actions()
        self.lbl_sb_msg.setText(f"已将 {len(ids)} 个实例合并为实例 #{target_id}")

    def _on_split_instance(self, instance_id: int) -> None:
        if self._busy or self._cloud is None or self._guard_preview_locked("拆分实例"):
            return
        idx = np.flatnonzero(self._cloud.instance_id == int(instance_id))
        if idx.size < 6:
            QMessageBox.information(self, "无法拆分", "该实例点数过少，无法拆分为两个实例。")
            return
        idx_a, idx_b = split_instance_points(self._cloud.xyz, idx)
        if idx_a.size == 0 or idx_b.size == 0:
            QMessageBox.information(self, "无法拆分", "未能将该实例有效一分为二。")
            return
        new_id = self._cloud.next_instance_id()
        sem = int(self._cloud.semantic_id[idx[0]])
        self._undo_stack.apply_change(
            self._cloud,
            idx_b,
            new_instance_id=new_id,
            new_semantic_id=sem,
            description=f"拆分实例 #{instance_id} -> #{instance_id}, #{new_id}",
        )
        self.label_panel.clear_filters()
        self._refresh_instances_and_canvas(
            keep_selection=[instance_id, new_id],
            context=self._edited_context([instance_id], targets=[instance_id, new_id]),
        )
        self._update_undo_redo_actions()
        self.lbl_sb_msg.setText(
            f"已将实例 #{instance_id} 拆分为 #{instance_id} ({idx_a.size:,} 点) 与 #{new_id} ({idx_b.size:,} 点)"
        )

    def action_undo(self) -> None:
        if self._prompt_session is not None:
            self._move_prompt(-1)
            return
        if self._busy or self._cloud is None:
            return
        desc = self._undo_stack.undo(self._cloud)
        if desc:
            self._refresh_instances_and_canvas()
            self.lbl_sb_msg.setText(f"已撤销：{desc}")

    def action_redo(self) -> None:
        if self._prompt_session is not None:
            self._move_prompt(1)
            return
        if self._busy or self._cloud is None:
            return
        desc = self._undo_stack.redo(self._cloud)
        if desc:
            self._refresh_instances_and_canvas()
            self.lbl_sb_msg.setText(f"已重做：{desc}")

    # ---- Display & Category Callbacks ----

    def _on_category_preset_requested(self, preset: str) -> None:
        old = "general" if any(c.name == "Object" for c in self._categories) else "forest"
        if preset == old:
            return
        if self._guard_preview_locked("切换模板") or (
            self._cloud is not None
            and np.any(self._cloud.semantic_id > 0)
            and QMessageBox.question(
                self,
                "切换类别模板",
                "已有类别编号会按新模板重新解释，确定切换吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            self.label_panel.combo_preset.setCurrentIndex(self.label_panel.combo_preset.findData(old))
            return
        if preset == "general":
            self._categories = default_general_categories()
        else:
            self._categories = default_forest_categories()
        self.label_panel.set_categories(self._categories)
        self._update_target_class()
        self.canvas.set_categories(self._category_map())
        self._refresh_instances_and_canvas()

    def _on_edit_categories(self) -> None:
        if self._busy or self._guard_preview_locked("修改类别模板"):
            return
        dlg = CategoryEditorDialog(self._categories, self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._categories = dlg.get_categories()
            self.label_panel.set_categories(self._categories)
            self._update_target_class()
            self.canvas.set_categories(self._category_map())
            self._refresh_instances_and_canvas()

    def _on_gl_info_ready(self, info: str) -> None:
        if self._logger is not None:
            self._logger.step(info)

    # ---- Shortcuts ----

    def _shortcut_confirm(self) -> None:
        if self._has_pending_preview():
            self.confirm_preview()

    def _shortcut_cancel(self) -> None:
        if self._busy:
            return
        if self.label_panel.btn_isolate.isChecked():
            self.label_panel.btn_isolate.setChecked(False)
        elif self._prompt_session is not None:
            self.cancel_preview()
        elif self._click_mode:
            self.model_panel.btn_click_mode.setChecked(False)
        else:
            self.label_panel.select_instances_external([])

    def _shortcut_focus(self) -> None:
        if self._has_pending_preview():
            self.canvas.focus_preview()
            return
        ids = self.label_panel.selected_instance_ids()
        if len(ids) == 1:
            self.canvas.focus_instance(ids[0])

    def _shortcut_delete(self) -> None:
        ids = self.label_panel.selected_instance_ids()
        if ids:
            self._on_delete_instances(ids)
