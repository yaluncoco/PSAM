"""Tiny deterministic visibility scenes and a dense real Qt depth-buffer test."""

from types import SimpleNamespace
import numpy as np
import pytest
from pclabeler.diagnostics import prepare_windows_dll_environment

prepare_windows_dll_environment()
from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from pclabeler.core.data_model import PointCloudData
from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.ui.gl_canvas import PointCloudCanvas
from pclabeler.ui.picking import RenderFrame, unpack_ids
from pclabeler.segmentation.offset_vote import offset_vote_proposals, stem_proposals
from pclabeler.segmentation.model_registry import build_default_model_registry, run_model_inference
from tools.benchmark_tree_prompts import apply_lean


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5, 2.0])
def test_same_pixel_depth_and_high_dpi(scale):
    frame = RenderFrame(np.eye(4), np.eye(4), 801, 603, scale)
    xyz = np.array([[0.0006, 0.0004, 0.45], [0.0009, 0, -0.5], [0.0009, 0, -0.5], [0, 0, -2.0]])
    ids = np.array([81, 33, 55, 24])
    assert frame.cpu_pick(xyz, ids, 400.45 / scale, 301.6 / scale, 0) == 33
    assert frame.cpu_pick(xyz, ids, 0, 0, 5) is None
    assert unpack_ids(np.array([[[0, 0, 0, 0], [1, 0, 0, 255], [4, 1, 2, 255]]], np.uint8)).tolist() == [
        [-1, 0, 131331]
    ]


def test_gl_same_pixel_hidden_preview_cannot_capture_negative_click():
    app = QApplication.instance() or QApplication([])
    cv = PointCloudCanvas()
    cv.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    cv.resize(620, 450)
    cv.show()
    QTest.qWait(80)
    try:
        xyz = np.array([[0.0, 2.0, 0.0], [0.0, -2.0, 0.0], [-3.0, 0.0, -2.0], [3.0, 0.0, 2.0]], np.float32)
        c = PointCloudData(xyz=xyz, origin=np.zeros(3))
        cv.set_cloud(c, {})
        cv.set_click_mode(True)
        cv.set_front_view()
        cv.set_preview(np.array([0]), [0])
        QTest.qWait(100)
        assert cv._frame is not None
        if cv.isValid() and cv._use_edl_pipeline:
            assert cv._id_ready
        pt = QPoint(cv.width() // 2, cv.height() // 2)
        assert cv.pick_point_at(pt.x(), pt.y()) == 1 and not cv._markers
        clicks = []
        cv.point_picked.connect(lambda i, m: clicks.append((i, m)))
        QTest.mouseClick(cv, Qt.MouseButton.RightButton, pos=pt)
        assert clicks == [(1, "add_neg")]
        camera = cv.camera_snapshot()
        cv._view_from(90.0, 0.0)
        QTest.qWait(60)
        assert cv._markers[0][0] == 0 and cv.pick_point_at(pt.x(), pt.y()) == 0
        for ortho in [True, False]:
            cv.set_ortho_mode(ortho)
            cv._view_from(-15.0, 10.0)
            cv._pan_camera(24, -11)
            cv._distance *= 1.2
            cv.update()
            QTest.qWait(70)
            idx, positive, x, y = cv._markers[0]
            assert positive and idx == 0 and cv.pick_point_at(x, y, 0) == 0
            assert np.array_equal(cv._pos_prompt_xyz[0], xyz[0]) and cv._preview_indices.tolist() == [0]
        cv.restore_camera(camera)
        QTest.qWait(50)
        assert not cv._markers and cv.pick_point_at(pt.x(), pt.y()) == 1
    finally:
        cv.hide()
        cv.close()
        app.processEvents()


def test_offset_votes_split_cores_preserve_row_order():
    rng = np.random.default_rng(37)
    xyz = rng.normal(0, 0.035, (400, 3)).astype("f4")
    xyz[200:, 0] += 3
    cache = SimpleNamespace(
        shifted_xyz=xyz,
        offsets=np.zeros_like(xyz),
        tree_prob=np.ones(400),
        verticality=np.ones(400),
        vox_inv=np.arange(399, -1, -1),
        num_points=400,
        agl=np.arange(400) * 0.1,
    )
    cache.tree_prob[0] = 0
    ids = cache.vote_proposals = offset_vote_proposals(cache)
    assert ids[-1] == 0 and ids[2] != ids[211] and len(np.unique(ids)) == 3
    assert stem_proposals(cache, 15) is ids and stem_proposals(cache, 90) is None
    cache.verticality.fill(0)
    assert not offset_vote_proposals(cache).any()


def test_leaning_stem_fit_and_protected_returns():
    c, truth = generate_synthetic_forest_scene(num_trees=12, seed=85, include_high_outliers=True)
    apply_lean(c, truth, 85)
    models = build_default_model_registry()

    def score(pred):
        result = []
        for k in range(1, 13):
            target = truth == k
            ids = pred[target]
            uid = np.bincount(ids[ids > 0]).argmax()
            mask = pred == uid
            result.append(np.sum(mask & target) / np.sum(mask | target))
        return np.mean(result)

    baseline = run_model_inference(models["geometric_forest"], c)
    axis = run_model_inference(models["axis_forest"], c)
    assert score(axis.instance_id) > score(baseline.instance_id) + 0.03
    protected = truth == 4
    c.instance_id[protected] = 99
    c.semantic_id[protected] = 5
    c.confidence[protected] = 0.67
    out = run_model_inference(models["axis_forest"], c, protected_mask=protected)
    assert (
        (out.instance_id[protected] == 99).all()
        and (out.semantic_id[protected] == 5).all()
        and np.allclose(out.confidence[protected], 0.67)
    )
