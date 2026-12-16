"""Regression checks for the two CPU graph models and the independent TreeLearn adapters."""

from __future__ import annotations

import numpy as np
import pytest

from pclabeler.core.data_model import PointCloudData
from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.segmentation.model_registry import (
    build_default_model_registry,
    detect_local_treelearn_command,
    run_model_inference,
)
from pclabeler.segmentation.voxel_graph import _density


def test_paths_recover_separate_trees_in_the_reference_demo():
    cloud, truth = generate_synthetic_forest_scene(num_trees=12, seed=42, include_high_outliers=True)
    result = run_model_inference(build_default_model_registry()["stem_paths"], cloud)
    assert result.num_instances == 12
    assert not result.instance_id[cloud.outlier_mask].any()
    for tree in range(1, 13):
        mask = truth == tree
        best = np.bincount(result.instance_id[mask]).argmax()
        pred = result.instance_id == best
        assert best and (pred & mask).sum() / (pred | mask).sum() > 0.95
    assert not cloud.instance_id.any()


@pytest.mark.parametrize("model", ["stem_paths", "voxel_dbscan"])
def test_protected_instances_keep_id_class_and_confidence(model):
    cloud, truth = generate_synthetic_forest_scene(num_trees=12, seed=42)
    keep = truth == 2
    cloud.instance_id[keep] = 120
    cloud.semantic_id[keep] = 4
    cloud.confidence[keep] = 0.73
    result = run_model_inference(build_default_model_registry()[model], cloud, protected_mask=keep)
    for attr in ("instance_id", "semantic_id", "confidence"):
        assert np.array_equal(getattr(result, attr)[keep], getattr(cloud, attr)[keep])
    fresh = result.instance_id[~keep & (result.instance_id > 0)]
    assert len(fresh) > 0 and fresh.min() > 120


def test_dbscan_sparse_bridge_cannot_join_cores():
    clusters = np.random.default_rng(55).normal(0, 0.05, (24, 3))
    bridge = [[x, 0, 0] for x in range(1, 7)]
    pts = np.vstack([clusters, clusters + [7, 0, 0], bridge, [110, 1, 0]])
    ids = _density(pts, 1.2, 6)
    assert len(set(ids[:24])) == len(set(ids[24:48])) == 1
    assert ids[0] != ids[24] and ids[0] and ids[24]
    # The two endpoints are cores; only their immediate neighbors are border voxels.
    assert list(ids[-7:]) == [ids[0], ids[0], 0, 0, ids[24], ids[24], 0]


@pytest.mark.parametrize("model", ["stem_paths", "voxel_dbscan"])
def test_no_instances_on_empty_cloud_or_isolated_unrooted_noise(model):
    for n in (0, 4):
        xyz = np.array([[3 * i, 0, 10] for i in range(n)], np.float32).reshape(-1, 3)
        cloud = PointCloudData(xyz=xyz, origin=np.zeros(3), ground_z=np.zeros(n, np.float32))
        result = run_model_inference(build_default_model_registry()[model], cloud)
        assert result.num_instances == 0
        assert result.instance_id.shape == (n,)


def test_scanner_profiles_never_fall_back_to_the_other_checkpoint(tmp_path):
    py = tmp_path / ".venv_treelearn/Scripts/python.exe"
    script = tmp_path / "models/treelearn_infer_laz.py"
    weights = tmp_path / "models/weights"
    py.parent.mkdir(parents=True)
    weights.mkdir(parents=True)
    py.touch()
    script.touch()
    tls = weights / "TreeLearn_finetuned_weights_all.pth"
    mls = weights / "model_weights_with_small_20241213.pth"
    tls.write_bytes(b"x" * 1000001)
    assert detect_local_treelearn_command([tmp_path]) is None
    assert str(tls) in detect_local_treelearn_command([tmp_path], tls=True)[0]
    mls.write_bytes(b"x" * 1000001)
    assert str(mls) in detect_local_treelearn_command([tmp_path])[0]
    assert str(tls) in detect_local_treelearn_command([tmp_path], tls=True)[0]
