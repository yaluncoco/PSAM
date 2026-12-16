"""Tests for Forest Baseline, General Clustering, Click-to-Segment, and Instance Splitting."""

from __future__ import annotations

import numpy as np

from pclabeler.core.data_model import PointCloudData
from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.core.metrics import compute_instance_records
from pclabeler.segmentation.click_segmenter import (
    ClickSegmentParams,
    ClickSegmenter,
    split_instance_points,
)
from pclabeler.segmentation.forest_baseline import ForestBaselineParams, run_forest_baseline
from pclabeler.segmentation.general_clustering import GeneralClusteringParams, run_general_clustering


def _best_mean_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[int, float]:
    gt_ids = np.unique(gt[gt > 0])
    ious = []
    detected = 0
    for gid in gt_ids:
        gmask = gt == gid
        p_in = pred[gmask]
        p_in = p_in[p_in > 0]
        if p_in.size == 0:
            ious.append(0.0)
            continue
        vals, cnts = np.unique(p_in, return_counts=True)
        best_iou = 0.0
        for pid in vals:
            pmask = pred == pid
            inter = int(np.sum(gmask & pmask))
            union = int(np.sum(gmask | pmask))
            best_iou = max(best_iou, inter / max(1, union))
        ious.append(best_iou)
        if best_iou >= 0.5:
            detected += 1
    return detected, float(np.mean(ious)) if ious else 0.0


def test_forest_baseline_12_trees_and_outlier_rejection() -> None:
    cloud, gt = generate_synthetic_forest_scene(num_trees=12, seed=42, include_high_outliers=True)
    out = run_forest_baseline(cloud, ForestBaselineParams())
    assert out.num_instances == 12
    detected, mean_iou = _best_mean_iou(out.instance_id, gt)
    assert detected == 12, f"Expected 12/12 trees detected, got {detected}/12"
    assert mean_iou >= 0.78, f"Expected mean best IoU >= 0.78, got {mean_iou:.3f}"

    # High-altitude outliers (~35-44m AGL) must NOT inflate tree heights (trees are 11-19.5m)
    cloud.instance_id = out.instance_id
    cloud.semantic_id = out.semantic_id
    recs = compute_instance_records(cloud)
    max_h = max(r.height_m for r in recs)
    assert max_h < 23.0, f"Outliers inflated max tree height to {max_h:.2f}m"


def test_click_to_segment_tree_trunk_and_crown_and_no_steal() -> None:
    cloud, gt = generate_synthetic_forest_scene(num_trees=12, seed=42, include_high_outliers=True)
    seg = ClickSegmenter(cloud)

    # 1. Click on Tree #1's TRUNK (low AGL ~1.5m)
    t1_idx = np.flatnonzero(gt == 1)
    t1_agl = cloud.xyz[t1_idx, 2] - cloud.ground_z[t1_idx]
    trunk_seed = int(t1_idx[np.argmin(np.abs(t1_agl - 1.5))])
    res_trunk = seg.segment_from_clicks([trunk_seed], params=ClickSegmentParams(mode="auto"))
    assert res_trunk.mode_used == "tree"
    inter = int(np.sum(np.isin(res_trunk.point_indices, t1_idx)))
    union = len(t1_idx) + len(res_trunk.point_indices) - inter
    iou_trunk = inter / max(1, union)
    assert iou_trunk >= 0.70, f"Trunk click IoU too low: {iou_trunk:.3f}"

    # Commit Tree #1 as already labeled
    cloud.instance_id[res_trunk.point_indices] = 1
    cloud.semantic_id[res_trunk.point_indices] = 1
    labeled_t1 = set(res_trunk.point_indices.tolist())

    # 2. Click on Tree #2's CROWN (high AGL ~top 80%) -> should trace down & segment whole Tree #2
    # AND must NOT steal a single point already assigned to Tree #1 (§6.3)!
    t2_idx = np.flatnonzero(gt == 2)
    t2_agl = cloud.xyz[t2_idx, 2] - cloud.ground_z[t2_idx]
    crown_seed = int(t2_idx[np.argmax(t2_agl)])
    res_crown = seg.segment_from_clicks([crown_seed], params=ClickSegmentParams(mode="tree"))
    assert len(res_crown.point_indices) > 1000
    assert len(labeled_t1.intersection(res_crown.point_indices.tolist())) == 0, "Stole already-labeled points!"

    inter2 = int(np.sum(np.isin(res_crown.point_indices, t2_idx)))
    union2 = len(t2_idx) + len(res_crown.point_indices) - inter2
    iou_crown = inter2 / max(1, union2)
    assert iou_crown >= 0.65, f"Crown click IoU too low: {iou_crown:.3f}"


def test_general_3d_objects_full_and_click_with_negative_prompt() -> None:
    rng = np.random.default_rng(123)
    # Ground plane
    gx = rng.uniform(0, 20, 4000)
    gy = rng.uniform(0, 20, 4000)
    gz = rng.normal(0.0, 0.02, 4000)
    ground = np.column_stack([gx, gy, gz])

    # Object A: vehicle-sized box at (4..8, 4..6, 0.3..1.9)
    obj_a = np.column_stack([rng.uniform(4.0, 8.0, 1200), rng.uniform(4.0, 6.0, 1200), rng.uniform(0.35, 1.9, 1200)])
    # Object B: separate box at (13..15, 12..14, 0.35..2.4)
    obj_b = np.column_stack([rng.uniform(13.0, 15.0, 900), rng.uniform(12.0, 14.0, 900), rng.uniform(0.35, 2.4, 900)])

    xyz = np.vstack([ground, obj_a, obj_b]).astype(np.float32)
    cloud = PointCloudData(xyz=xyz, origin=np.zeros(3, dtype=np.float64))

    # Full-scene general clustering should find exactly 2 objects
    out = run_general_clustering(cloud, GeneralClusteringParams(cluster_radius_m=0.6, min_points=50))
    assert out.num_instances == 2

    # Interactive click on Object A in universal mode
    seg = ClickSegmenter(cloud)
    seed_a = 4000 + 10  # inside obj_a
    res = seg.segment_from_clicks([seed_a], params=ClickSegmentParams(mode="general", connect_radius_m=0.55))
    assert 1150 <= len(res.point_indices) <= 1250
    assert np.all((res.point_indices >= 4000) & (res.point_indices < 5200))

    # Negative prompt on far right end of Object A carves that side away
    right_end = 4000 + int(np.argmax(obj_a[:, 0]))
    left_end = 4000 + int(np.argmin(obj_a[:, 0]))
    res_carved = seg.segment_from_clicks(
        [left_end],
        negative_indices=[right_end],
        params=ClickSegmentParams(mode="general", connect_radius_m=0.55),
    )
    assert 300 < len(res_carved.point_indices) < len(res.point_indices) * 0.75


def test_split_instance_separates_merged_pair() -> None:
    rng = np.random.default_rng(5)
    c1 = np.column_stack([rng.normal(0.0, 0.4, 300), rng.normal(0.0, 0.4, 300), rng.uniform(0.5, 10.0, 300)])
    c2 = np.column_stack([rng.normal(4.0, 0.4, 300), rng.normal(0.0, 0.4, 300), rng.uniform(0.5, 10.0, 300)])
    xyz = np.vstack([c1, c2]).astype(np.float32)
    a, b = split_instance_points(xyz, np.arange(600, dtype=np.int32))
    assert 270 <= len(a) <= 330
    assert 270 <= len(b) <= 330
    assert abs(float(xyz[a, 0].mean()) - float(xyz[b, 0].mean())) > 3.0


def test_csf_voronoi_and_watershed_chm_builtin_models() -> None:
    from pclabeler.segmentation.csf_voronoi_forest import CsfVoronoiParams, run_csf_voronoi_forest
    from pclabeler.segmentation.watershed_chm import WatershedChmParams, run_watershed_chm

    cloud, gt = generate_synthetic_forest_scene(num_trees=12, seed=42, include_high_outliers=True)

    # 1. CSF Cloth Filter + Grid Voronoi pipeline
    out_csf = run_csf_voronoi_forest(cloud, CsfVoronoiParams())
    assert out_csf.num_instances == 12
    det_csf, iou_csf = _best_mean_iou(out_csf.instance_id, gt)
    assert det_csf == 12 and iou_csf >= 0.78

    # 2. CHM Watershed pipeline
    out_chm = run_watershed_chm(cloud, WatershedChmParams())
    assert 10 <= out_chm.num_instances <= 14
    det_chm, iou_chm = _best_mean_iou(out_chm.instance_id, gt)
    assert det_chm >= 10 and iou_chm >= 0.65
