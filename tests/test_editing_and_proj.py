"""Tests for 20+ step Undo/Redo, SLAM double-trunk QC, and .pclproj project persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pclabeler.core.data_model import PointCloudData, UndoRedoStack, default_forest_categories
from pclabeler.core.metrics import compute_instance_records
from pclabeler.core.project_io import load_project, save_project


def test_undo_redo_25_steps() -> None:
    xyz = np.random.default_rng(1).uniform(0, 10, (500, 3)).astype(np.float32)
    cloud = PointCloudData(xyz=xyz, origin=np.zeros(3))
    stack = UndoRedoStack(max_steps=60)

    # Perform 25 distinct labeling edits
    for step in range(1, 26):
        idx = np.arange((step - 1) * 10, step * 10, dtype=np.int32)
        assert stack.apply_change(cloud, idx, new_instance_id=step, new_semantic_id=1, description=f"edit {step}")

    assert stack.undo_count == 25
    assert int(cloud.instance_id.max()) == 25

    # Undo all 25 steps
    for _ in range(25):
        assert stack.undo(cloud) is not None
    assert np.all(cloud.instance_id == 0)
    assert stack.redo_count == 25

    # Redo 10 steps
    for _ in range(10):
        assert stack.redo(cloud) is not None
    assert int(cloud.instance_id.max()) == 10
    assert int(np.sum(cloud.instance_id > 0)) == 100


def test_project_save_and_reload_zero_loss(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    xyz = rng.uniform(0, 20, (2000, 3)).astype(np.float32)
    rgb = rng.integers(0, 255, (2000, 3), dtype=np.uint8)
    cloud = PointCloudData(
        xyz=xyz,
        origin=np.array([500100.5, 4425200.25, 34.7], dtype=np.float64),
        rgb=rgb,
        source_path="D:/data/test.laz",
        original_point_count=25_000_000,
        voxel_size=0.22,
    )
    cloud.instance_id[:400] = 1
    cloud.instance_id[400:900] = 2
    cloud.semantic_id[:900] = 1
    cloud.confidence[:900] = 0.77

    cats = default_forest_categories()
    proj = tmp_path / "plot_test.pclproj"
    save_project(proj, cloud, cats, active_model_id="treelearn", species_map={1: "Pinus"})

    loaded_cloud, loaded_cats, meta = load_project(proj)
    assert np.allclose(loaded_cloud.origin, cloud.origin)
    assert np.array_equal(loaded_cloud.instance_id, cloud.instance_id)
    assert np.array_equal(loaded_cloud.semantic_id, cloud.semantic_id)
    assert np.allclose(loaded_cloud.confidence, cloud.confidence)
    assert loaded_cloud.original_point_count == 25_000_000
    assert loaded_cloud.voxel_size == 0.22
    assert len(loaded_cats) == len(cats)
    assert meta["active_model_id"] == "treelearn"
    assert meta["species_map"] == {1: "Pinus"}


def test_slam_double_trunk_qc_detection() -> None:
    rng = np.random.default_rng(11)
    # Two tall instances only 0.45m apart (classic SLAM double-trunk drift artifact)
    t1 = np.column_stack([rng.normal(5.0, 0.1, 200), rng.normal(5.0, 0.1, 200), rng.uniform(0.0, 12.0, 200)])
    t2 = np.column_stack([rng.normal(5.45, 0.1, 200), rng.normal(5.0, 0.1, 200), rng.uniform(0.0, 12.0, 200)])
    xyz = np.vstack([t1, t2]).astype(np.float32)
    cloud = PointCloudData(xyz=xyz, origin=np.zeros(3))
    cloud.instance_id[:200] = 1
    cloud.instance_id[200:] = 2
    cloud.semantic_id[:] = 1

    recs = compute_instance_records(cloud, double_trunk_dist_m=0.95)
    assert len(recs) == 2
    assert "疑似双干" in recs[0].qc_flag
    assert "疑似双干" in recs[1].qc_flag
    cloud.confidence[:] = 0.23
    recs = compute_instance_records(cloud, score_kinds={1: "stem_margin", 2: "crown_margin"})
    assert all("疑似双干" in r.qc_flag and "低置信度" not in r.qc_flag for r in recs)


def test_legacy_score_migration_uses_recorded_run_not_selected_model(tmp_path):
    from pclabeler.core.scores import STEM_MARGIN

    c = PointCloudData(xyz=np.zeros((6, 3), np.float32), origin=np.zeros(3))
    c.instance_id[:] = [0, 1, 1, 3, 3, 3]
    c.semantic_id[1:] = 1
    c.confidence[:] = 0.23
    for method, expected in [
        ("SLAM 单木 · 档案法", {1: STEM_MARGIN, 3: STEM_MARGIN}),
        ("SLAM 单木 · 档案法 + 保留标注", {}),
        ("已有标注", {}),
    ]:
        path = save_project(
            tmp_path / "prior.pclproj",
            c,
            default_forest_categories(),
            active_model_id="slam_forest",
            analysis_context={"method": method},
        )
        reopened, _, meta = load_project(path)
        kinds = meta["analysis_context"].get("score_kinds", {})
        assert kinds == expected
        records = compute_instance_records(reopened, score_kinds=kinds)
        assert all(("低置信度" in r.qc_flag) == (not expected) for r in records)
        np.testing.assert_array_equal(reopened.confidence, c.confidence)
