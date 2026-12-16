"""Behavioral tests of the point-prompt editor, using only synthetic scenes."""

from __future__ import annotations

import time
import numpy as np
import pytest

from pclabeler.diagnostics import prepare_windows_dll_environment

prepare_windows_dll_environment()
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.segmentation.click_segmenter import ClickSegmentParams
from pclabeler.segmentation.prompt_session import PromptSession
from pclabeler.segmentation.select_any_tree import SelectAnyTreeEngine
from pclabeler.ui.main_window import MainWindow


@pytest.fixture
def win():
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    yield w
    w.hide()
    w.close()
    app.processEvents()


def scene():
    c, gt = generate_synthetic_forest_scene(num_trees=12, seed=42, include_high_outliers=True)
    eng = SelectAnyTreeEngine(c)
    agl = eng.cache.agl
    trunk1, trunk2 = [int(np.flatnonzero((gt == i) & (agl > 1.1) & (agl < 1.8))[0]) for i in (1, 2)]
    canopy = np.flatnonzero(gt == 1)
    tip = int(canopy[np.argmax(agl[canopy])])
    # Construct two separate, known errors: a merged neighbor and a missing tuft.
    missing = (gt == 1) & (np.linalg.norm(c.xyz - c.xyz[tip], axis=1) < 1.3)
    c.instance_id[((gt == 1) | (gt == 2)) & ~missing] = 71
    c.instance_id[gt == 3] = 84
    c.semantic_id[c.instance_id == 71] = 4
    c.semantic_id[c.instance_id == 84] = 1
    c.confidence[:] = np.linspace(0.05, 0.95, len(gt))
    return c, gt, eng, trunk1, trunk2, tip, missing


def iou(a, b):
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


def test_signed_corrections_repair_both_errors_without_overwriting_other_instances():
    c, gt, eng, a, b, tip, missing = scene()
    s = PromptSession(eng, a, ClickSegmentParams(mode="tree"), True)
    first = s.mask.copy()
    assert s.instance_id == 71 and s.semantic_id == 4
    assert np.array_equal(first, c.instance_id == 71) and iou(first, gt == 1) < 0.5
    s.add(b, False, 0)
    cut = s.mask.copy()
    assert not np.any(cut & ~first) and not cut[b] and cut[a]
    assert np.count_nonzero(first & ~cut) > 5000
    assert iou(cut, gt == 1) > 0.9
    s.add(tip, True, 0)
    assert not np.any(cut & ~s.mask) and s.mask[tip] and not s.mask[b]
    assert np.count_nonzero(s.mask & missing) > 0.9 * missing.sum() > 25
    assert iou(s.mask, gt == 1) > iou(cut, gt == 1)
    assert not s.mask[gt == 3].any()
    with pytest.raises(ValueError):
        s.add(int(np.flatnonzero(gt == 3)[0]), True, 3.6)
    with pytest.raises(ValueError):
        s.add(a, False, 0)
    assert s.cursor == 3 and np.array_equal(c.instance_id == 71, first)


def test_fine_and_broad_scales_geodesic_boundaries_and_history_replay():
    c, gt, eng, a, b, tip, missing = scene()
    cfg = ClickSegmentParams(mode="tree")
    s = PromptSession(eng, a, cfg, True)
    s._capacity = 1  # make repeated undo and redo exercise snapshot eviction
    first = s.mask.copy()
    s.add(b, False, 0.55)
    small = s.mask.copy()
    changed = first & ~small
    assert changed.sum() > 10
    assert np.linalg.norm(c.xyz[changed] - c.xyz[b], axis=1).max() <= 0.55001
    s.add(tip, True, 1.6)
    revised = s.mask.copy()
    s.move(0)
    assert not s.mask.any() and s.can_redo
    s.move(2)
    assert np.array_equal(s.mask, small)
    s.move(3)
    assert np.array_equal(s.mask, revised)
    s.move(1)
    s.add(b, False, 3.6)
    assert not s.can_redo and np.count_nonzero(first & ~s.mask) > 2 * changed.sum()
    assert np.all(s.mask[gt == 1] == first[gt == 1])
    s.add(b, True, 0.55)
    assert s.mask[b] and s.prompts() == ([a, b], [])
    with pytest.raises(ValueError):
        s.add(b, True, 0.55)
    s.move(2)
    assert not s.mask[b] and s.prompts() == ([a], [b])
    s.move(3)
    assert s.mask[b] and s.prompts() == ([a, b], [])
    assert np.array_equal(s.reconfigured(cfg, False).mask, s.mask)


def test_opposite_prompts_remain_hard_constraints_inside_one_branch():
    c, gt, eng, a, b, tip, missing = scene()
    s = PromptSession(eng, a, ClickSegmentParams(mode="tree"), False)
    distance = np.linalg.norm(c.xyz - c.xyz[b], axis=1)
    keep = int(np.flatnonzero((gt == 2) & (distance > 0.6) & (distance < 0.9))[0])
    s.add(keep, True, 0)
    s.add(b, False, 0)
    assert s.mask[a] and s.mask[keep] and not s.mask[b]
    some = np.flatnonzero((gt == 2) & (distance > 0.15) & (distance < 0.28) & ~s.mask)
    assert len(some) > 3
    s.add(int(some[0]), True, 1.6)
    assert s.mask[some[0]] and not s.mask[b] and s.mask[keep] and s.mask[a]


def test_existing_instance_confirmation_is_one_exact_transaction(win):
    c, gt, eng, a, b, tip, missing = scene()
    win._install_new_cloud(c, eng.cache)
    panel = win.model_panel
    panel.btn_click_mode.click()
    before = [v.copy() for v in (c.instance_id, c.semantic_id, c.confidence)]
    win._on_canvas_point_picked(a, "primary")
    panel.btn_negative.click()
    win._on_canvas_point_picked(b, "primary")
    cut = win._preview_mask.copy()
    win._on_canvas_point_picked(tip, "add_pos")
    mask = win._preview_mask.copy()
    assert not win._dirty() and mask.sum() > cut.sum()
    assert mask[a] and not mask[b] and mask[tip]
    assert all(
        np.array_equal(arr, expected) for arr, expected in zip((c.instance_id, c.semantic_id, c.confidence), before)
    )
    panel.btn_undo_prompt.click()
    assert np.array_equal(win._preview_mask, cut)
    panel.btn_redo_prompt.click()
    assert np.array_equal(win._preview_mask, mask)
    panel.btn_confirm.click()
    assert np.array_equal(c.instance_id == 71, mask) and win._dirty() and panel.btn_positive.isChecked()
    assert c.semantic_id[tip] == 4 and c.semantic_id[b] == 0 and c.confidence[b] == 0.0
    assert np.array_equal(c.confidence[mask & ~missing], before[2][mask & ~missing])
    assert np.array_equal(c.instance_id[gt == 3], before[0][gt == 3])
    win.action_undo()
    assert not win._dirty() and all(
        np.array_equal(arr, expected) for arr, expected in zip((c.instance_id, c.semantic_id, c.confidence), before)
    )
    win.action_redo()
    assert np.array_equal(c.instance_id == 71, mask)
    revision = win._undo_stack.revision
    win._on_canvas_point_picked(a, "primary")
    win.confirm_preview()
    assert win._undo_stack.revision == revision


def test_click_models_cache_and_undo_before_first_prompt(win):
    win.action_load_demo()
    panel = win.model_panel
    panel.btn_click_mode.click()
    agl = win._scene_cache.agl
    i = int(np.flatnonzero((agl > 1.0) & (agl < 1.5))[0])
    win._on_canvas_point_picked(i, "add_neg")
    assert not win._has_pending_preview()
    for mid in ("geometric_forest", "stem_paths", "watershed_chm_forest", "local", "general"):
        panel.encoder.setCurrentIndex(panel.encoder.findData(mid))
        assert panel.prompt_model == mid
        if mid == "stem_paths":
            panel.btn_encode_scene.click()
            deadline = time.monotonic() + 12
            while win._busy and time.monotonic() < deadline:
                QTest.qWait(20)
            assert panel.model_prepared and not win._has_pending_preview()
        win._on_canvas_point_picked(i, "primary")
        assert win._preview_mask[i]
        proposed = win._preview_mask.copy()
        win.action_undo()
        assert not win._has_pending_preview() and win.act_redo.isEnabled()
        win.action_redo()
        assert np.array_equal(proposed, win._preview_mask)
        panel.btn_cancel.click()
        assert not win._dirty() and not win.act_redo.isEnabled()
    assert not win._cloud.labeled_mask().any() and len(win._proposal_maps) == 3
    win.action_load_demo()
    assert not win._proposal_maps and win._prompt_session is None


def test_real_qt_click_drag_compare_and_shortcuts(win):
    c, gt, eng, a, b, tip, missing = scene()
    win._install_new_cloud(c, eng.cache)
    win.resize(1130, 740)
    win.show()
    QApplication.setActiveWindow(win)
    QTest.qWait(100)
    panel = win.model_panel
    cv = win.canvas
    panel.btn_click_mode.click()
    cv._view_from(-90.0, 10.0)
    cv.focus_instance(71)
    QTest.qWait(40)

    def at(i):
        v, p, *_ = cv._compute_matrices()
        clip = p @ v @ np.r_[c.xyz[i], 1.0]
        x, y = (clip / clip[3])[:2]
        return QPoint(round((x * 0.5 + 0.5) * cv.width()), round((0.5 - y * 0.5) * cv.height()))

    left, right = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
    # Confirm a real projected return, not a direct call to the click handler.
    QTest.mouseClick(cv, left, pos=at(a))
    assert win._prompt_session.instance_id == 71
    initial = win._preview_mask.copy()
    QTest.mouseClick(cv, right, pos=at(b))
    assert win._preview_mask.sum() < initial.sum() - 2000 and len(win._neg_prompts) == 1
    cut = win._preview_mask.copy()
    QTest.mouseClick(cv, left, pos=at(tip))
    assert win._preview_mask.sum() > cut.sum() + 20
    assert len(win._pos_prompts) == 2 and not win._preview_mask[b]
    added = win._preview_mask.copy()
    QTest.keyClick(cv, Qt.Key.Key_V)
    assert cv.preview_hidden and np.array_equal(cv._display_rgb, cv._base_rgb)
    QTest.mouseClick(cv, right, pos=at(a))
    assert win._prompt_session.cursor == 3 and np.array_equal(added, win._preview_mask)
    QTest.keyClick(cv, Qt.Key.Key_V)
    assert not cv.preview_hidden
    saved_camera = cv.camera_snapshot()
    pt = at(a)
    QTest.mousePress(cv, right, pos=pt)
    QTest.mouseMove(cv, pt + QPoint(21, 10))
    QTest.mouseRelease(cv, right, pos=pt + QPoint(21, 10))
    assert win._prompt_session.cursor == 3 and np.array_equal(added, win._preview_mask)
    QTest.keyClick(cv, Qt.Key.Key_P)
    QTest.keyClick(cv, Qt.Key.Key_G)
    np.testing.assert_array_equal(cv.camera_snapshot()[0], saved_camera[0])
    assert cv.camera_snapshot()[1:] == saved_camera[1:] and np.array_equal(added, win._preview_mask)
    QTest.keyClick(cv, Qt.Key.Key_Backspace)
    assert np.array_equal(cut, win._preview_mask)
    QTest.keyClick(cv, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert np.array_equal(added, win._preview_mask)
    QTest.keyClick(cv, Qt.Key.Key_Escape)
    assert not win._dirty() and not win._has_pending_preview() and win._click_mode
    assert np.array_equal(c.instance_id == 71, initial)


def test_reopen_instance_in_uncached_hybrid_mode(win):
    c, gt, eng, a, b, tip, missing = scene()
    win._install_new_cloud(c, eng.cache)
    panel = win.model_panel
    panel.btn_click_mode.click()
    # Simulate the entry even on a machine without an external GPU runtime.
    if panel.encoder.findData("treelearn_vote") < 0:
        panel.encoder.addItem("TreeLearn · MLS · 混合", "treelearn_vote")
    panel.encoder.setCurrentIndex(panel.encoder.findData("treelearn_vote"))
    assert not panel.model_prepared and win._deep_cache is None
    win._on_canvas_point_picked(a, "primary")
    assert not win._busy and np.array_equal(win._preview_mask, c.instance_id == 71)
    panel.btn_cancel.click()


def test_batch_settings_update_cached_click_model(win):
    win.action_load_demo()
    panel = win.model_panel
    panel.set_active_model("axis_forest")
    panel._param_widgets["axis_strength"].setValue(1.1)
    panel.btn_click_mode.click()
    assert panel.prompt_model == "axis_forest" and not panel.model_prepared
    agl = win._scene_cache.agl
    i = int(np.flatnonzero((agl > 1.0) & (agl < 1.5))[0])
    win._on_canvas_point_picked(i, "primary")
    assert win._proposal_params["axis_forest"]["axis_strength"] == 1.1 and panel.model_prepared
    panel.btn_cancel.click()
    panel.btn_auto.click()
    panel.btn_click_mode.click()
    assert panel.model_prepared
    panel.btn_auto.click()
    panel._param_widgets["axis_strength"].setValue(0.4)
    panel.btn_click_mode.click()
    assert not panel.model_prepared and "axis_forest" not in win._proposal_maps
    win._on_canvas_point_picked(i, "primary")
    assert win._proposal_params["axis_forest"]["axis_strength"] == 0.4 and panel.model_prepared
    panel.btn_cancel.click()
    panel.btn_auto.click()
    for auto, click in [("csf_voronoi_forest", "csf_voronoi_forest"), ("voxel_dbscan", "general")]:
        panel.set_active_model(auto)
        panel.btn_click_mode.click()
        assert panel.prompt_model == click
        panel.btn_auto.click()
    assert not win._cloud.labeled_mask().any()


def test_compare_same_seed_preserves_camera_and_reverts_exactly(win):
    win.action_load_demo()
    panel = win.model_panel
    panel.btn_click_mode.click()
    c = win._cloud
    agl = win._scene_cache.agl
    i = int(np.flatnonzero((agl > 1.1) & (agl < 1.6))[0])
    win._on_canvas_point_picked(i, "primary")
    first = win._prompt_session
    original = first.mask.copy()
    assert not panel.btn_compare.isHidden()
    win.canvas._view_from(55.0, 30.0)
    camera = win.canvas.camera_snapshot()
    panel.btn_compare.click()
    deadline = time.monotonic() + 10
    while win._busy and time.monotonic() < deadline:
        QTest.qWait(20)
    assert win._prompt_session is not first and win._pos_prompts == [i] and len(win._prompt_cameras) == 1
    assert win.canvas.camera_snapshot()[1:] == camera[1:] and "换回" in panel.btn_compare.text()
    panel.btn_compare.click()
    assert win._prompt_session is first and np.array_equal(win._preview_mask, original)
    panel.btn_compare.click()
    session = win._prompt_session
    other = int(np.flatnonzero(session.mask & (np.arange(c.num_points) != i))[0])
    win._on_canvas_point_picked(other, "add_neg")
    assert panel.btn_compare.isHidden() and win._prompt_session.cursor == 2
    win.action_undo()
    assert panel.btn_compare.isHidden() and session.can_redo
    panel.btn_cancel.click()
    assert not c.labeled_mask().any() and not win._dirty()
