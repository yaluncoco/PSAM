"""Workstation workflow regression tests. Never touch the user's actual point clouds."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import laspy
import numpy as np
import pytest

from pclabeler.diagnostics import prepare_windows_dll_environment

prepare_windows_dll_environment()
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
from PyQt6.QtTest import QTest
from pclabeler.core.data_model import UndoRedoStack, PointCloudData, default_forest_categories
from pclabeler.core.io_engine import load_point_cloud
from pclabeler.core.project_io import save_project
from pclabeler.ui.main_window import MainWindow
from pclabeler.segmentation.model_registry import (
    build_default_model_registry,
    configure_external_model,
    run_model_inference,
)


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "用户配置"))
    win = MainWindow()
    yield win
    win.hide()
    win.close()
    app.processEvents()


def test_revision_and_unsorted_duplicate_input():
    c = PointCloudData(xyz=np.zeros((4, 3), np.float32), origin=np.zeros(3))
    history = UndoRedoStack()
    history.apply_change(c, np.array([3, 0, 3]), np.array([9, 6, 7]), 1, np.array([0.1, 0.2, 0.3]))
    assert list(c.instance_id) == [6, 0, 0, 7] and np.isclose(c.confidence[3], 0.3)
    saved = history.revision
    history.undo(c)
    history.redo(c)
    assert history.revision == saved
    history.undo(c)
    history.apply_change(c, np.array([3]), 1, 4)
    assert history.revision != saved and not history.can_redo


def test_forest_patch_requires_explicit_schema_and_mapping(tmp_path):
    path = tmp_path / "0001" / "points.laz"
    path.parent.mkdir()
    las = laspy.create(point_format=3, file_version="1.2")
    for field in ("semantic_id", "instance_id", "source_index", "train_mask"):
        las.add_extra_dim(laspy.ExtraBytesParams(name=field, type=np.int32))
    las.x = np.arange(90) * 0.1
    las.y = np.zeros(90)
    las.z = np.arange(90) / 50
    las["semantic_id"] = np.arange(90) % 3
    las["instance_id"] = np.where(np.arange(90) % 3 == 2, 99, 0)
    las.write(path)
    manifest = tmp_path / "patch_project.json"
    meta = {"schema": "forest-patches-1", "laz_semantic_mapping": {"0": "unknown", "1": "ground", "2": "tree"}}
    for schema, expected in [("other", [0, 1, 2]), ("forest-patches-1", [0, 2, 1])]:
        manifest.write_text(json.dumps({**meta, "schema": schema}), encoding="utf-8")
        c, _ = load_point_cloud(path)
        assert list(c.semantic_id[:3]) == expected
        assert list(c.instance_id[:3]) == [0, 0, 99]


def test_external_output_with_changed_order_is_rejected(tmp_path):
    script = tmp_path / "reverse.py"
    script.write_text(
        "import sys,laspy\na=laspy.read(sys.argv[1]);a.points=a.points[::-1].copy();a.write(sys.argv[2])",
        encoding="utf-8",
    )
    spec = build_default_model_registry()["custom_plugin"]
    configure_external_model(spec, f'"{sys.executable}" "{script}" "{{input_laz}}" "{{output_laz}}"')
    c = PointCloudData(xyz=np.arange(90, dtype=np.float32).reshape(-1, 3), origin=np.zeros(3))
    with pytest.raises(RuntimeError, match="坐标或点序变化"):
        run_model_inference(spec, c)


def test_model_filter_parameter_retention_and_unavailable_entry(window):
    panel = window.model_panel
    assert panel.combo_model_cat.currentData() == "ready"
    assert panel.model_list.count() == sum(s.status == "ready" for s in window._models.values())
    panel.combo_model_cat.setCurrentIndex(panel.combo_model_cat.findData("builtin"))
    assert panel.model_list.count() == 8 and "slam_forest" in window._models and "axis_forest" in window._models
    panel.set_active_model("stem_paths")
    assert not panel.btn_run_full.isEnabled()
    panel._param_widgets["voxel_size_m"].setValue(0.46)
    panel.set_active_model("voxel_dbscan")
    panel.set_active_model("stem_paths")
    assert panel.current_param_values()["voxel_size_m"] == 0.46
    panel._reset_params()
    assert panel.current_param_values()["voxel_size_m"] == 0.32
    unconfigured = next(m for m in window._models.values() if m.status != "ready")
    panel.set_active_model(unconfigured.model_id)
    assert panel.model_list.count() == len(window._models)
    assert panel.btn_run_full.text() == "查看接入说明"


def test_selection_search_isolation_and_undo(window, tmp_path):
    window.action_load_demo()
    c = window._cloud
    model = window._models["stem_paths"]
    result = run_model_inference(model, c)
    window._on_full_scene_done(model, result)
    assert window._dirty()
    window._project_path = tmp_path / "森林.pclproj"
    assert window.action_save_project() and not window._dirty()
    window._on_full_scene_done(model, result)
    assert "没有变化" in window.lbl_sb_msg.toolTip() and not window._dirty()
    panel = window.label_panel
    panel.table.sortItems(2, Qt.SortOrder.DescendingOrder)
    panel.select_instances_external([1, 9])
    assert set(panel.selected_instance_ids()) == {1, 9}
    ids = c.instance_id.copy()
    panel.btn_isolate.click()
    assert window.canvas._isolated and set(ids[window.canvas._display_idx]) == {1, 9}
    panel.edit_search.setText("no match")
    assert not panel.selected_instance_ids() and not window.canvas._isolated
    assert np.array_equal(ids, c.instance_id) and not window._dirty()
    panel.edit_search.setText("Tree")
    assert panel.table.rowCount() == 12
    panel.edit_search.setText("树木")
    assert panel.table.rowCount() == 12
    window.action_undo()
    assert not c.instance_id.any() and window._dirty()
    window.action_redo()
    assert not window._dirty() and np.array_equal(ids, c.instance_id)
    assert window.combo_color.currentData() == "instance"


def test_project_reopens_with_fresh_engine_and_never_installs_commands(window, tmp_path):
    window.action_load_demo()
    previous = window._select_engine
    c = window._cloud
    path = tmp_path / "林分.pclproj"
    old = window._models["custom_plugin"].command_template
    save_project(
        path,
        c,
        default_forest_categories(),
        active_model_id="stem_paths",
        model_configs={"custom_plugin": {"command_template": "UNTRUSTED"}},
    )
    window._on_cloud_loaded(window._read_document(path, lambda *_: None))
    assert window.model_panel.active_model_id == "stem_paths"
    assert window._models["custom_plugin"].command_template == old
    assert window._select_engine is not previous and window._select_engine.cloud is window._cloud
    assert not window._dirty() and window._project_path == path


def test_framing_and_compact_display_controls(window):
    window.action_load_demo()
    canvas = window.canvas
    pane = window.view_pane
    assert pane.ortho.isChecked() and canvas._ortho_mode
    assert not hasattr(pane, "size_slider") and not hasattr(pane, "quality")
    assert pane.combo_color.currentData() == "rgb"
    assert np.array_equal(canvas._display_rgb, window._cloud.rgb[canvas._display_idx])
    assert len(canvas._display_idx) == (~window._cloud.outlier_mask).sum()
    pane.edl.trigger()
    assert not canvas._edl_enabled
    for width, height in ((380, 740), (1180, 510)):
        canvas.resize(width, height)
        for ortho in (False, True):
            canvas.set_ortho_mode(ortho)
            for view in (canvas.reset_view, canvas.set_front_view, canvas.set_top_view):
                view()
                v, p, _, _ = canvas._compute_matrices()
                xyz = canvas._display_xyz
                clip = np.column_stack([xyz, np.ones(len(xyz))]) @ (p @ v).T
                assert (clip[:, 3] > 0).all()
                assert np.max(np.abs(clip[:, :2] / clip[:, 3:])) < 1.0


def test_general_model_uses_selected_category_and_worker_unlocks(window, app, monkeypatch):
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args))
    window.action_load_demo()
    window.model_panel.set_active_model("voxel_dbscan")
    window.label_panel.list_cats.setCurrentRow(3)
    window.model_panel.btn_run_full.click()
    assert window._busy and not window.act_save_proj.isEnabled()
    limit = time.monotonic() + 20
    while window._busy and time.monotonic() < limit:
        QTest.qWait(15)
    assert not errors and not window._busy and window.act_save_proj.isEnabled()
    c = window._cloud
    assert set(c.semantic_id[c.instance_id > 0]) == {4}
    assert window._categories == default_forest_categories()
    assert window.act_undo.isEnabled()


def test_legacy_treeid_and_full_resolution_export_stay_in_sync(tmp_path):
    from pclabeler.core.io_engine import export_laz, export_laz_full_resolution

    source = tmp_path / "raw.laz"
    las = laspy.create(point_format=3, file_version="1.2")
    las.add_extra_dim(laspy.ExtraBytesParams(name="TreeID", type=np.int32))
    las.x = np.arange(160) * 0.05
    las.y = np.zeros(160)
    las.z = np.arange(160) * 0.005
    las["TreeID"] = np.full(160, 3, np.int32)
    las.write(source)
    cloud, _ = load_point_cloud(source, voxel_size=0.3)
    assert np.all(cloud.instance_id == 3) and np.all(cloud.semantic_id == 1)
    cloud.instance_id[:] = 66
    with pytest.raises(ValueError, match="不能覆盖"):
        export_laz(cloud, source)
    with pytest.raises(ValueError, match="不能覆盖"):
        export_laz_full_resolution(cloud, source, source)
    out = tmp_path / "full.laz"
    export_laz_full_resolution(cloud, source, out)
    result = laspy.read(out)
    assert len(result.points) == 160 and (result["TreeID"] == 66).all()
    assert np.array_equal(result["tree_id"], result["TreeID"])
    assert np.all(laspy.read(source)["TreeID"] == 3)


def test_template_change_does_not_reuse_incompatible_target_ids(window):
    panel = window.label_panel
    panel.list_cats.setCurrentRow(1)
    assert panel.active_semantic_id == 2
    window._on_category_preset_requested("general")
    assert panel.active_semantic_id == 1 and panel.combo_preset.currentData() == "general"
    window.action_load_demo()
    assert panel.combo_preset.currentData() == "forest"
    assert window._categories == default_forest_categories()


def test_compare_source_and_labels_preserves_camera_and_labels(window):
    window.action_load_demo()
    cloud = window._cloud
    cloud.instance_id[:50] = 9
    cloud.semantic_id[:50] = 1
    window._install_new_cloud(cloud)
    view = window.view_pane
    assert view.combo_color.currentData() == "rgb"
    assert view.compare.isEnabled()
    view.set_color_mode("agl")
    window.canvas.set_front_view()
    target = window.canvas._target.copy()
    distance = window.canvas._distance
    view.compare.click()
    assert view.combo_color.currentData() == "instance"
    view.compare.click()
    assert view.combo_color.currentData() == "agl"
    assert np.array_equal(window.canvas._target, target) and window.canvas._distance == distance
    assert not window._dirty()
    window._on_delete_instances([9])
    assert not view.compare.isEnabled()
    window.action_undo()
    assert view.compare.isEnabled()


def test_las_display_stream_preserves_input_points_without_inflating_project(tmp_path):
    from pclabeler.core.project_io import load_project

    source = tmp_path / "sample.laz"
    las = laspy.create(point_format=3, file_version="1.2")
    rng = np.random.default_rng(11)
    las.x, las.y, las.z = rng.uniform(0.0, 5.0, (3, 8000))
    las.red = np.arange(8000, dtype=np.uint16) % 255 * 256
    las.intensity = np.arange(8000, dtype=np.uint16)
    las.write(source)
    c, _ = load_point_cloud(source, voxel_size=0.5, chunk_size=501, keep_scan=True)
    raw = c.scan_vertices
    assert len(raw) == 8000 and c.num_points < 1500 and not raw.flags.writeable
    assert np.allclose(raw["xyz"] + c.origin, las.xyz)
    assert np.array_equal(raw["rgb"][:, 0], las.red >> 8)
    assert np.array_equal(raw["intensity"], las.intensity)
    assert np.isfinite(raw["agl"]).all()
    assert raw.dtype.itemsize == 24
    assert raw.dtype.fields["intensity"][1] + 4 == raw.dtype.fields["agl"][1]
    archive = tmp_path / "small.pclproj"
    save_project(archive, c, default_forest_categories())
    loaded, _, _ = load_project(archive)
    assert loaded.scan_vertices is None and loaded.num_points == c.num_points
    regular, _ = load_point_cloud(source, voxel_size=0, keep_scan=True)
    assert regular.scan_vertices is None


def test_uncolored_cloud_falls_back_to_return_intensity_then_height(window):
    xyz = np.random.default_rng(10).uniform(0, 8, (1500, 3)).astype(np.float32)
    cloud = PointCloudData(xyz=xyz, origin=np.zeros(3), rgb=np.zeros((1500, 3), np.uint8), intensity=xyz[:, 0])
    window._install_new_cloud(cloud)
    assert window.combo_color.currentData() == "intensity"
    rgb = window.canvas._display_rgb
    assert np.array_equal(rgb[:, 0], rgb[:, 1]) and np.array_equal(rgb[:, 0], rgb[:, 2])
    cloud.intensity = None
    window._install_new_cloud(cloud)
    assert window.combo_color.currentData() == "elevation"


def test_stand_action_current_labels_and_undo(window, monkeypatch):
    from pclabeler.ui.training_dialog import TrainingDialog
    from pclabeler.core.demo_scene import generate_synthetic_forest_scene
    from pclabeler.core.stand import analyze_stand

    assert window.act_demo.isVisible() and not window.act_stand.isVisible() and not window.act_training.isEnabled()
    c, ids = generate_synthetic_forest_scene()
    window._install_new_cloud(c)
    assert not window.act_demo.isVisible() and window.act_stand.isVisible() and window.act_training.isEnabled()
    dlg = TrainingDialog(c, window._categories)
    assert not dlg.save.isEnabled() and not dlg.checks["treelearn"].isEnabled()
    dlg.close()
    indices = np.flatnonzero(ids > 0)
    window._undo_stack.apply_change(c, indices, ids[indices], 1)
    window._refresh_instances_and_canvas()
    dlg = TrainingDialog(c, window._categories)
    assert dlg.save.isEnabled() and not dlg.checks["patch"].isEnabled()
    dlg.checks["pointcept"].click()
    dlg.compact.click()
    assert dlg.selected == ["npz", "pointcept"] and dlg.table.rowCount() == 1
    dlg.scene.setText("../bad")
    assert not dlg.save.isEnabled()
    dlg.close()
    monkeypatch.setattr(window, "_start_worker", lambda fn, done, err, cloud, cats: done(fn(cloud, cats)))
    window.act_stand.trigger()
    dialog = window._stand_dialog
    assert dialog.report["tree_ids"] == 12
    assert not dialog.area.isEnabled()
    dialog.tabs[1].click()
    dialog._focus(0, 0)
    assert window.label_panel.selected_instance_ids() == [1] and np.array_equal(ids, c.instance_id)
    window.action_undo()
    window.action_stand()
    assert not window._stand_dialog.report["tree_ids"] and not window._dirty()
    window._stand_dialog.reject()
    assert analyze_stand(c)[0]["tree_ids"] == 0
    blocked = []
    monkeypatch.setattr(window, "_has_pending_preview", lambda: True)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: blocked.append(args[1]))
    window.act_training.trigger()
    window.act_stand.trigger()
    assert len(blocked) == 2 and window._stand_dialog is None


def _settle_inventory(window):
    deadline = time.monotonic() + 15
    while (window._busy or window._stand_future is not None) and time.monotonic() < deadline:
        QTest.qWait(25)
    assert not window._busy and window._stand_future is None


def test_slam_ui_measures_then_updates_after_edits(window):
    window.action_load_demo()
    panel = window.model_panel
    panel.set_active_model("slam_forest")
    window._on_run_full_scene("slam_forest", panel.current_param_values(), False)
    _settle_inventory(window)
    report = window._stand_result[0]
    assert report["tree_ids"] == 19 and report["candidate_passed"] == 19 and not window._stand_dialog
    assert len(window.label_panel.measurements) == 19 and len(window.canvas._tree_values) == 19
    ground = window._stand_context["analysis_ground"]
    panel.set_active_model("geometric_forest")
    window.action_stand()
    dlg = window._stand_dialog
    assert "SLAM" in dlg.report["segmentation"] and not dlg.map_actions["biomass_kg"].isEnabled()
    dlg.tabs[2].click()
    dlg.wood.setValue(525)
    dlg.bef.setValue(0.7)
    assert not dlg.report["totals"]["biomass_kg"]["n"]
    dlg.bef.setValue(1.25)
    dlg.allow.click()
    assert dlg.report["totals"]["biomass_kg"]["n"] == 19
    dlg.tabs[1].click()
    dlg.grouping.setCurrentIndex(2)
    assert dlg.table.rowCount() == 19
    dlg.map_actions["biomass_kg"].trigger()
    assert not window._stand_dialog and window.combo_color.currentData() == "biomass_kg"
    assert window.canvas._scalar_range[-1] == "生物量 kg"
    view = window.view_pane
    view.toggle_comparison()
    assert window.combo_color.currentData() == "rgb"
    view.toggle_comparison()
    assert window.combo_color.currentData() == "biomass_kg"
    window._on_merge_instances([1, 2])
    _settle_inventory(window)
    assert window._stand_context["analysis_ground"] is ground and 1 not in window._stand_context["stem_hints"]
    assert window._stand_result[0]["tree_ids"] == 18 and 2 not in window.label_panel.measurements
    window.action_undo()
    assert window._stand_result[0]["tree_ids"] == 19 and window._stand_result[0]["candidate_used"] == 19
    window.action_undo()
    assert not window.label_panel.measurements and not window.canvas._tree_values
    window.action_redo()
    assert window._stand_result[0]["tree_ids"] == 19
    window._on_delete_instances([1])
    window.action_undo()
    QTest.qWait(200)
    assert window._stand_result[0]["tree_ids"] == 19


def test_slam_click_candidates_do_not_pollute_analysis(window):
    window.action_load_demo()
    p = window.model_panel
    p.set_active_model("slam_forest")
    p.btn_click_mode.click()
    assert p.prompt_model == "slam_forest"
    p.btn_encode_scene.click()
    _settle_inventory(window)
    assert "slam_forest" in window._proposal_maps and window._stand_result is None
    idx = int(np.flatnonzero(window._proposal_maps["slam_forest"] == 1)[0])
    window._on_canvas_point_picked(idx, "primary")
    assert window._has_pending_preview() and window._stand_result is None
    window.confirm_preview()
    _settle_inventory(window)
    report = window._stand_result[0]
    assert report["tree_ids"] == 1 and report["height_m"]["n"] == 1 and "交互确认" in report["segmentation"]
    window._on_change_instances_category([1], 4)
    _settle_inventory(window)
    assert window._stand_result[0]["tree_ids"] == 0 and not window.label_panel.measurements
    window.action_undo()
    assert window._stand_result[0]["tree_ids"] == 1


def test_view_layers_and_area_validation(window):
    from pclabeler.core.demo_scene import generate_synthetic_forest_scene

    c, truth = generate_synthetic_forest_scene()
    c.source_path = "synthetic-test-only.las"
    c.instance_id[:] = truth
    c.semantic_id[truth > 0] = 1
    window._install_new_cloud(c)
    _settle_inventory(window)
    window.action_stand()
    dlg = window._stand_dialog
    dlg.tabs[3].click()
    dlg.shape.setCurrentIndex(1)
    dlg.span.setValue(15)
    dlg.confirm.click()
    assert dlg.outputs["canopy_cover"].text().endswith("%")
    dlg.span.setValue(16)
    assert not dlg.confirm.isChecked() and dlg.outputs["canopy_cover"].text() == "—"
    dlg.crown_map.selected.emit(1)
    assert dlg.pages.currentIndex() == 1 and dlg.table.currentRow() == 0
    dlg.map_actions["crown_diameter_m"].trigger()
    assert window.combo_color.currentData() == "crown_diameter_m"
    cv = window.canvas
    before = cv._display_idx.copy()
    window.view_pane.round_points.setChecked(True)
    assert cv._round_points and np.array_equal(before, cv._display_idx)
    colors = cv._tree_colors(np.array([0, 1, 2, 2147483000]), "height_m")
    assert np.array_equal(colors[0], colors[3]) and not np.array_equal(colors[0], colors[1])


def _labels(cloud):
    return tuple(getattr(cloud, k).copy() for k in ("instance_id", "semantic_id", "confidence"))


def _assert_labels(cloud, expected):
    for current, saved in zip(_labels(cloud), expected):
        np.testing.assert_array_equal(current, saved)


def _batch(win, model):
    panel = win.model_panel
    panel.set_active_model(model)
    assert panel.active_model_id == model and panel.btn_run_full.isEnabled()
    panel.btn_run_full.click()
    assert win._busy
    _settle_inventory(win)


def test_batch_replaces_entire_scene_and_restores_colors_and_measurements(window, monkeypatch):
    from pclabeler.core.data_model import instance_palette_color

    questions = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: questions.append(a) or QMessageBox.StandardButton.No)
    window.action_load_demo()
    c, panel = window._cloud, window.model_panel
    xyz = c.xyz.copy()
    standalone = _labels(run_model_inference(window._models["slam_forest"], c))
    _batch(window, "geometric_forest")
    first = _labels(c)
    assert len(window.label_panel._records) == 12 and not panel.chk_preserve.isChecked()
    assert "替换" in panel.btn_run_full.text()
    panel.chk_preserve.click()
    panel.set_active_model("slam_forest")
    assert not panel.chk_preserve.isChecked() and "NMS" in panel.lbl_result.toolTip()
    _assert_labels(c, first)
    window.label_panel.select_instances_external([1])
    window.label_panel.btn_isolate.click()
    assert window.canvas._isolated
    window._set_color_mode("height_m")
    _batch(window, "slam_forest")
    assert not questions and not window.canvas._isolated and not window.label_panel.selected_instance_ids()
    _assert_labels(c, standalone)
    assert "SLAM" in panel.lbl_result.toolTip() and "12 → 19" in window.lbl_sb_msg.toolTip()
    assert window.combo_color.currentData() == "instance" and len(window.canvas._tree_values) == 19
    assert window._stand_result[0]["tree_ids"] == window.label_panel.table.rowCount() == 19
    idx = window.canvas._display_idx
    ids = c.instance_id[idx]
    assert len(ids) == (~c.outlier_mask).sum()
    palette = np.array([instance_palette_color(i) for i in range(20)])
    np.testing.assert_array_equal(window.canvas._display_rgb[ids > 0], palette[ids[ids > 0]])
    window.action_undo()
    _assert_labels(c, first)
    assert "NMS" in panel.lbl_result.toolTip() and len(window.canvas._tree_values) == 12
    window.action_redo()
    _assert_labels(c, standalone)
    assert "SLAM" in panel.lbl_result.toolTip() and len(window.canvas._tree_values) == 19
    _batch(window, "geometric_forest")
    _assert_labels(c, first)
    assert np.array_equal(xyz, c.xyz) and window._undo_stack.undo_count == 3
    panel._param_widgets["crown_base_radius_m"].setValue(0.5)
    panel._param_widgets["crown_radius_per_height"].setValue(0.05)
    _batch(window, "geometric_forest")
    assert (c.instance_id != first[0]).any()
    _assert_labels(
        c, _labels(run_model_inference(window._models[panel.active_model_id], c, panel.current_param_values()))
    )
    revision = window._undo_stack.revision
    window.view_pane.toggle_comparison()
    _batch(window, "geometric_forest")
    assert window._undo_stack.revision == revision and "没有变化" in window.lbl_sb_msg.toolTip()
    assert window.combo_color.currentData() == "instance" and not questions


def test_import_and_manual_work_require_confirmation_supplement_is_one_shot(window, monkeypatch):
    from pclabeler.core.demo_scene import generate_synthetic_forest_scene

    c, truth = generate_synthetic_forest_scene(seed=42)
    keep = truth == 1
    c.instance_id[keep], c.semantic_id[keep], c.confidence[keep] = 91, 4, 0.657
    c.source_labels = np.column_stack((c.instance_id, c.semantic_id))
    window._install_new_cloud(c, meta={"species_map": {91: "松"}, "note_map": {91: "复查"}})
    panel = window.model_panel
    original = _labels(c)
    questions = []

    def cancel(*args):
        questions.append(args)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", cancel)
    panel.btn_run_full.click()
    assert len(questions) == 1 and not window._busy and not window._dirty()
    _assert_labels(c, original)
    panel.chk_preserve.click()
    assert "补标" in panel.btn_run_full.text()
    _batch(window, "geometric_forest")
    assert len(questions) == 1 and not panel.chk_preserve.isChecked() and not c.replace_source_labels
    for actual, saved in zip(_labels(c), original):
        np.testing.assert_array_equal(actual[keep], saved[keep])
    assert c.instance_id.max() > 91 and window.label_panel._records[91].note == "复查"
    panel.btn_run_full.click()
    assert len(questions) == 2 and not window._busy
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    _batch(window, "geometric_forest")
    assert c.replace_source_labels and not window._note_map and not window._species_map
    window.action_undo()
    assert not c.replace_source_labels and window._species_map == {91: "松"} and window._note_map == {91: "复查"}
    window.action_redo()
    assert c.replace_source_labels and not window._note_map
    window._on_change_instances_category([1], 4)
    edited = _labels(c)
    monkeypatch.setattr(QMessageBox, "question", cancel)
    panel.btn_run_full.click()
    assert len(questions) == 3 and not window._busy
    _assert_labels(c, edited)
    window.action_undo()
    _batch(window, "slam_forest")
    assert len(questions) == 3 and not window._undo_stack.can_redo
    assert set(window._revision_details) == window._undo_stack.reachable_revisions


def test_failed_empty_or_invalid_run_preserves_labels_history_and_report(window, monkeypatch):
    from pclabeler.core import inventory_pipeline
    from pclabeler.segmentation.forest_baseline import SegmentationOutput

    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a))
    window.action_load_demo()
    _batch(window, "geometric_forest")
    c = window._cloud
    old = _labels(c)
    old_report = window._stand_result

    def broken(*a):
        raise RuntimeError("推理中断")

    monkeypatch.setattr(inventory_pipeline, "run_model_inference", broken)
    _batch(window, "slam_forest")
    assert len(errors) == 1 and "已保留" in window.lbl_sb_msg.toolTip()
    # A summary count must not authorize writes; even a nonempty ground mask is not a tree.
    empty = SegmentationOutput(
        np.zeros_like(c.instance_id), np.full_like(c.semantic_id, 2), np.ones_like(c.confidence), 100, "empty"
    )
    monkeypatch.setattr(inventory_pipeline, "run_model_inference", lambda *a: empty)
    _batch(window, "stem_paths")
    assert "未替换" in window.lbl_sb_msg.toolTip()
    empty.confidence[0] = np.nan
    _batch(window, "axis_forest")
    assert len(errors) == 2
    empty.confidence[0] = 0
    empty.instance_id = c.instance_id[:-1]
    _batch(window, "axis_forest")
    assert len(errors) == 3
    empty.instance_id = c.instance_id.copy()
    window.model_panel.chk_preserve.setChecked(True)
    _batch(window, "axis_forest")
    assert len(errors) == 4 and "受保护" in str(errors[-1])
    empty.semantic_id = c.semantic_id.copy()
    empty.confidence = c.confidence.copy()
    empty.semantic_id[c.instance_id == 0] = 3
    window.model_panel.chk_preserve.setChecked(True)
    _batch(window, "axis_forest")
    assert len(errors) == 4 and "没有可补标" in window.lbl_sb_msg.toolTip()
    _assert_labels(c, old)
    assert window._stand_result is old_report and window._undo_stack.undo_count == 1
    assert "NMS" in window.model_panel.lbl_result.toolTip()


def test_undo_rebuilds_evicted_slam_analysis_with_its_original_ground(window):
    window.action_load_demo()
    _batch(window, "slam_forest")
    original = window._stand_context
    labels = _labels(window._cloud)
    window._on_merge_instances([2, 3])
    _settle_inventory(window)
    window._stand_cache.clear()
    window.action_undo()
    _settle_inventory(window)
    _assert_labels(window._cloud, labels)
    assert window._stand_context is original and "SLAM" in window._stand_result[0]["segmentation"]
    assert window._stand_result[0]["candidate_passed"] == 19


def test_open_history_cross_process_does_not_follow_project_source_or_outputs(window, monkeypatch, tmp_path):
    from pclabeler.core.io_engine import export_laz
    from pclabeler.ui.folder_history import FolderHistory

    capture = []
    failures = []

    def choose(_parent, title, path, _ext):
        capture.append((title, Path(path)))
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: failures.append(a))
    window.action_load_demo()
    raw = tmp_path / "原始 扫描" / "示例.laz"
    export_laz(window._cloud, raw)
    window.load_cloud_file(str(raw))
    _settle_inventory(window)
    window.action_open_project()
    assert capture[-1][1] == raw.parent
    project = tmp_path / "工作区 2" / "工程.pclproj"
    save_project(project, window._cloud, window._categories)
    window.load_cloud_file(str(project))
    _settle_inventory(window)
    assert Path(window._cloud.source_path) == raw
    window.action_open_cloud()
    assert capture[-1][1] == project.parent
    window.load_cloud_file(str(tmp_path / "未找到.xyz"))
    _settle_inventory(window)
    assert len(failures) == 1
    window.action_load_demo()
    window.action_open_project()
    assert capture[-1][1] == project.parent
    window.action_save_project(save_as=True)
    assert capture[-1][1] == project.parent / "project.pclproj"
    _batch(window, "geometric_forest")
    target = tmp_path / "单独保存" / "新工程.pclproj"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    assert window.action_save_project(save_as=True)
    target = tmp_path / "对外交付" / "清单.csv"
    target.parent.mkdir()
    window.action_export_csv()
    assert target.exists()
    history = FolderHistory()
    assert Path(history.directory()) == project.parent
    assert Path(history.directory("save")) == tmp_path / "单独保存"
    assert Path(history.directory("export")) == target.parent
    # A new interpreter has no in-process Qt settings cache.
    probe = """
import sys
from pathlib import Path
from pclabeler.diagnostics import prepare_windows_dll_environment
prepare_windows_dll_environment()
from pclabeler.ui.folder_history import FolderHistory
assert Path(FolderHistory().directory()) == Path(sys.argv[1])
"""
    subprocess.run(
        [sys.executable, "-c", probe, str(project.parent)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=30,
    )
    assert not (tmp_path / "用户配置" / "PSAM" / "model_configs.json").exists()


def test_history_missing_and_damaged_folders_fall_back(window, tmp_path):
    h = window._folders
    h.settings.setValue("open", str(tmp_path / "移走的文件夹" / "子目录"))
    assert Path(h.directory()) == tmp_path
    for bad in ("relative/path", "", "bad\0path", ["not", "a path"]):
        h.settings.setValue("open", bad)
        assert Path(h.directory()) == Path.home()


def test_csf_terrain_is_preserved_in_report_but_never_input_to_next_model(window, tmp_path):
    from pclabeler.core.project_io import load_project

    window.action_load_demo()
    c = window._cloud
    ground = c.ground_z.copy()
    original = _labels(run_model_inference(window._models["geometric_forest"], c))
    _batch(window, "csf_voronoi_forest")
    assert "CSF" in window._stand_result[0]["terrain"]
    csf = window._stand_context["analysis_ground"]
    assert np.array_equal(ground, c.ground_z) and not np.array_equal(csf, ground)
    path = save_project(tmp_path / "CSF.pclproj", c, window._categories, analysis_context=window._stand_context)
    restored, _, meta = load_project(path)
    assert np.array_equal(restored.ground_z, ground)
    assert np.array_equal(meta["analysis_context"]["analysis_ground"], csf)
    assert "CSF" in meta["analysis_context"]["terrain_label"]
    _batch(window, "geometric_forest")
    _assert_labels(c, original)
    assert "analysis_ground" not in window._stand_context
    window.action_undo()
    assert window._stand_context["analysis_ground"] is csf


def test_recompute_replaces_edited_category_and_displays_actual_score_origin(window, monkeypatch, tmp_path):
    import csv

    from pclabeler.core.project_io import load_project
    from pclabeler.core.scores import CROWN_MARGIN, STEM_MARGIN

    window.action_load_demo()
    _batch(window, "geometric_forest")
    c, p = window._cloud, window.label_panel
    table = p.table
    window._on_change_instances_category([1], 4)
    _settle_inventory(window)
    assert table.item(0, 1).text() == "灌木" and p._records[1].score_kind == CROWN_MARGIN
    edited = _labels(c)
    window.model_panel.set_active_model("slam_forest")
    assert table.item(0, 1).text() == "灌木" and "SLAM" not in table.item(0, 1).toolTip()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    _batch(window, "slam_forest")
    reference = run_model_inference(window._models["slam_forest"], c)
    _assert_labels(c, _labels(reference))
    changed = np.count_nonzero(edited[1] != c.semantic_id)
    assert changed > 0 and f"类别改变 {changed:,} 点" in window.lbl_sb_msg.toolTip()
    assert table.rowCount() == 19 and not table.isColumnHidden(4) and table.isColumnHidden(5)
    assert any(r.confidence < 0.55 for r in p._records.values())
    assert all(r.score_kind == STEM_MARGIN and not r.qc_flag for r in p._records.values())
    assert all("低置信度" not in t["flags"] for t in window._stand_result[0]["trees"])
    assert not p.chk_qc_only.isEnabled()
    table.sortItems(4, Qt.SortOrder.AscendingOrder)
    scores = []
    for row in range(table.rowCount()):
        item = table.item(row, 1)
        assert item.text() == "树木" and "SLAM 距离评分" in item.toolTip()
        assert item.data(Qt.ItemDataRole.ForegroundRole) is None
        scores.append(p._records[p._id_at(row)].confidence)
        assert table.item(row, 4).text() == f"{scores[-1]:.2f}"
    assert scores == sorted(scores)
    window.model_panel.set_active_model("geometric_forest")
    assert p._records[1].score_kind == STEM_MARGIN
    path = tmp_path / "分类.pclproj"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    assert window.action_save_project(save_as=True)
    _, _, meta = load_project(path)
    assert meta["active_model_id"] == "geometric_forest"
    assert meta["analysis_context"]["score_kinds"] == {i: STEM_MARGIN for i in p._records}
    path = tmp_path / "分类.csv"
    window.action_export_csv()
    _settle_inventory(window)
    rows = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
    assert len(rows) == 19 and all(r["category"] == "Tree" and not r["qc_flag"] for r in rows)
    assert all(r["score_kind"] == STEM_MARGIN and "低置信度" not in r["flags"] for r in rows)
    window.action_undo()
    _assert_labels(c, edited)
    assert p._records[1].semantic_id == 4 and p._records[1].score_kind == CROWN_MARGIN
    window.action_redo()
    assert p._records[1].semantic_id == 1 and p._records[1].score_kind == STEM_MARGIN


def test_measured_review_reasons_stay_separate_and_filterable(window):
    from pclabeler.core.demo_scene import generate_synthetic_forest_scene
    from pclabeler.core.scores import STEM_MARGIN

    c, truth = generate_synthetic_forest_scene()
    c.instance_id[:] = truth
    c.semantic_id[truth > 0] = 1
    c.confidence[np.isin(truth, [1, 2])] = 0.23
    c.outlier_mask[np.flatnonzero(truth == 1)[0]] = True
    window._install_new_cloud(c, meta={"analysis_context": {"score_kinds": {1: STEM_MARGIN}}})
    _settle_inventory(window)
    p = window.label_panel
    assert p._records[1].qc_flag == "含高空离群点" and p._records[2].qc_flag == "低置信度"
    assert "低置信度" not in p.measurements[1]["flags"] and "低置信度" in p.measurements[2]["flags"]
    assert not p.table.isColumnHidden(5) and p.table.horizontalHeaderItem(5).text() == "复核"
    p.chk_qc_only.click()
    assert p.table.rowCount() == 2
    p.table.sortItems(5, Qt.SortOrder.DescendingOrder)
    p.edit_search.setText("离群")
    assert p.table.rowCount() == 1 and p.table.item(0, 1).text() == "树木"
    assert p.table.item(0, 5).text() == "离群" and "含高空离群点" in p.table.item(0, 5).toolTip()
    p.table.selectRow(0)
    assert "含高空离群点" in p.details.text() and p.selected_instance_ids() == [1]
    p.edit_search.setText("低分")
    assert p._id_at(0) == 2 and "低置信度" in p.table.item(0, 1).toolTip()
    p.select_instances_external([3])
    assert not p.chk_qc_only.isChecked() and p.selected_instance_ids() == [3]


def test_supplement_preserves_old_class_and_score_provenance_through_edits(window):
    from pclabeler.core.demo_scene import generate_synthetic_forest_scene
    from pclabeler.core.scores import MIXED, STEM_MARGIN

    c, truth = generate_synthetic_forest_scene()
    kept = truth == 1
    c.instance_id[kept], c.semantic_id[kept], c.confidence[kept] = 91, 4, 0.23
    window._install_new_cloud(c)
    window.model_panel.set_active_model("slam_forest")
    window.model_panel.chk_preserve.click()
    _batch(window, "slam_forest")
    p = window.label_panel
    assert p._records[91].semantic_id == 4 and p._records[91].qc_flag == "低置信度"
    assert 91 not in window._stand_context["score_kinds"] and p._records[92].score_kind == STEM_MARGIN
    split_id = c.next_instance_id()
    window._on_split_instance(92)
    assert p._records[92].score_kind == p._records[split_id].score_kind == STEM_MARGIN
    window._on_merge_instances([91, split_id])
    assert p._records[91].score_kind == MIXED and split_id not in window._stand_context["score_kinds"]
    window.action_undo()
    assert p._records[91].score_kind == "" and p._records[split_id].score_kind == STEM_MARGIN
    window._on_delete_instances([split_id])
    assert split_id not in window._stand_context["score_kinds"]
    _settle_inventory(window)
