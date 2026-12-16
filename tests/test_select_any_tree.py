"""Tests for SelectAnyTree (arXiv:2606.27491) single-pass scene encoding, CHM pairing & click decoder."""

from __future__ import annotations

import numpy as np
import pytest

from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.segmentation.model_registry import (
    build_default_model_registry,
    detect_local_treelearn_command,
)
from pclabeler.segmentation.select_any_tree import (
    SelectAnyTreeEngine,
    build_geometric_scene_cache,
    encode_scene_with_local_treelearn,
)


def test_selectanytree_model_registered() -> None:
    models = build_default_model_registry()
    assert "selectanytree" in models
    spec = models["selectanytree"]
    assert spec.category == "forest_dl"
    assert not spec.is_builtin
    assert "2606.27491" in spec.metrics_summary


def test_chm_treetop_detection_and_geometric_pairing() -> None:
    cloud, gt = generate_synthetic_forest_scene(num_trees=12, seed=42)
    cache = build_geometric_scene_cache(cloud)
    assert len(cache.chm_peaks_xyz) >= 10
    assert len(cache.chm_peaks_xyz) == len(cache.chm_peak_point_indices)

    engine = SelectAnyTreeEngine(cloud, cache)
    # Pick a trunk point on Tree #1
    tree1_idx = np.flatnonzero(gt == 1)
    agl1 = cache.agl[tree1_idx]
    trunk_pts = tree1_idx[(agl1 >= 0.8) & (agl1 <= 2.0)]
    p_trunk = cloud.xyz[trunk_pts[0]]

    peak_xyz, peak_i = engine.pair_click_with_chm_treetop(p_trunk)
    assert peak_xyz is not None and peak_i >= 0
    # Paired peak must sit on Tree #1 (within 1.5m of Tree #1 points)
    assert float(np.linalg.norm(cloud.xyz[tree1_idx] - peak_xyz[None, :], axis=1).min()) < 1.5

    # Geometric + CHM click segmentation must segment Tree #1 and respect protected_mask
    prot = gt == 2
    res = engine.predict_mask([p_trunk], use_chm_prior=True, protected_mask=prot, iteration=1)
    assert res.mask.sum() > 200
    assert not np.any(res.mask & prot), "Must never steal protected points"
    iou = float(np.sum(res.mask & (gt == 1))) / float(np.sum(res.mask | (gt == 1)))
    assert iou >= 0.65, f"Expected geometric+CHM 1-click IoU >= 0.65, got {iou:.3f}"


@pytest.mark.skipif(
    detect_local_treelearn_command() is None,
    reason="Local Quadro P4000 TreeLearn GPU encoder runtime not installed",
)
def test_selectanytree_gpu_single_pass_cache_and_refinement() -> None:
    cloud, gt = generate_synthetic_forest_scene(num_trees=12, seed=42)
    cache = encode_scene_with_local_treelearn(cloud)
    assert cache.has_deep_features
    assert cache.vox_xyz is not None and cache.backbone_feat is not None
    assert cache.backbone_feat.shape[1] == 32
    assert len(cache.chm_peaks_xyz) == 12

    engine = SelectAnyTreeEngine(cloud, cache)
    gt_ids = np.unique(gt[gt > 0])
    ious = []
    latencies = []
    for gid in gt_ids:
        gmask = gt == gid
        pts = cloud.xyz[gmask]
        agl = cache.agl[gmask]
        tc = np.flatnonzero((agl >= 0.8) & (agl <= 2.0))
        p_click = pts[tc[len(tc) // 2]] if len(tc) else pts[0]
        r = engine.predict_mask([p_click], use_chm_prior=True)
        assert r.used_deep_cache
        assert r.paired_chm_peak_xyz is not None
        ious.append(float(np.sum(r.mask & gmask)) / float(np.sum(r.mask | gmask)))
        latencies.append(r.elapsed_ms)

    assert float(np.mean(ious)) >= 0.85, f"Expected GPU 1-click mean IoU >= 0.85, got {np.mean(ious):.3f}"
    assert float(np.mean(latencies)) < 150.0, f"Expected <150ms per click, got {np.mean(latencies):.1f}ms"

    # Iterative mask feedback + negative click carving check
    t1_pts = cloud.xyz[gt == 1]
    t2_pts = cloud.xyz[gt == 2]
    r1 = engine.predict_mask([t1_pts[len(t1_pts) // 2]], use_chm_prior=True, iteration=1)
    r2 = engine.predict_mask(
        [t1_pts[len(t1_pts) // 2]],
        negative_clicks=[t2_pts[len(t2_pts) // 2]],
        use_chm_prior=True,
        prev_mask=r1.mask,
        iteration=2,
    )
    assert r2.iteration == 2
    assert int(np.sum(r2.mask & (gt == 2))) == 0
