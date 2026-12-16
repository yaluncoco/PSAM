"""General-purpose 3D point cloud object segmentation (ground removal + voxel-accelerated Euclidean clustering)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
from scipy.spatial import cKDTree

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.dtm import build_dtm, detect_high_altitude_outliers
from pclabeler.segmentation.forest_baseline import SegmentationOutput

ProgressCallback = Optional[Callable[[int, str], None]]


@dataclass
class GeneralClusteringParams:
    dtm_cell_size: float = 1.5
    ground_threshold_m: float = 0.30
    cluster_radius_m: float = 0.60
    min_points: int = 30
    min_height_m: float = 0.40
    max_instances: int = 2000
    object_semantic_id: int = 1
    ground_semantic_id: int = 2
    label_ground: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "GeneralClusteringParams":
        valid = {k: v for k, v in d.items() if hasattr(cls, k)}
        return cls(**valid)  # type: ignore[arg-type]


def _emit(cb: ProgressCallback, pct: int, msg: str) -> None:
    if cb is not None:
        cb(int(np.clip(pct, 0, 100)), msg)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int32)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = int(p[x])
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def run_general_clustering(
    cloud: PointCloudData,
    params: Optional[GeneralClusteringParams] = None,
    protected_mask: Optional[np.ndarray] = None,
    start_instance_id: int = 1,
    progress_cb: ProgressCallback = None,
) -> SegmentationOutput:
    """Segment any 3D scene into distinct non-ground objects via voxel-accelerated connected components."""
    cfg = params or GeneralClusteringParams()
    n = cloud.num_points
    if n == 0:
        return SegmentationOutput(
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.ones(0, dtype=np.float32),
            0,
            "点云为空",
        )

    _emit(progress_cb, 10, "估计地面并分离非地面物体点...")
    if cloud.ground_z is not None and cloud.ground_z.size == n:
        agl = (cloud.xyz[:, 2] - cloud.ground_z).astype(np.float32)
    else:
        dtm = build_dtm(cloud.xyz, cell_size=cfg.dtm_cell_size)
        cloud.ground_z = dtm.ground_z
        agl = dtm.agl

    if cloud.outlier_mask is not None and cloud.outlier_mask.size == n:
        outlier_mask = cloud.outlier_mask
    else:
        outlier_mask, _ = detect_high_altitude_outliers(cloud.xyz, agl=agl)
        cloud.outlier_mask = outlier_mask

    out_inst = cloud.instance_id.copy() if protected_mask is not None else np.zeros(n, dtype=np.int32)
    out_sem = cloud.semantic_id.copy() if protected_mask is not None else np.zeros(n, dtype=np.int32)
    out_conf = cloud.confidence.copy() if protected_mask is not None else np.ones(n, dtype=np.float32)
    free_mask = ~protected_mask if protected_mask is not None else np.ones(n, dtype=bool)

    ground_mask = free_mask & (~outlier_mask) & (agl < cfg.ground_threshold_m)
    if cfg.label_ground and np.any(ground_mask):
        out_inst[ground_mask] = 0
        out_sem[ground_mask] = cfg.ground_semantic_id
        out_conf[ground_mask] = 0.9

    fg_idx = np.flatnonzero(free_mask & (~outlier_mask) & (agl >= cfg.ground_threshold_m))
    if len(fg_idx) < cfg.min_points:
        _emit(progress_cb, 100, "非地面点数不足")
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "未检测到足够大的非地面物体")

    _emit(progress_cb, 35, "构建体素超点图并执行欧氏聚类...")
    # Cluster on voxels of size radius/2 for O(M log M) speed even at 3M points
    r = max(0.08, float(cfg.cluster_radius_m))
    vox = max(0.05, r * 0.55)
    fg_xyz = cloud.xyz[fg_idx]
    q = np.floor(fg_xyz / vox).astype(np.int64) + 500_000
    keys = (
        (np.clip(q[:, 0], 0, (1 << 21) - 1).astype(np.uint64) << np.uint64(42))
        | (np.clip(q[:, 1], 0, (1 << 21) - 1).astype(np.uint64) << np.uint64(21))
        | np.clip(q[:, 2], 0, (1 << 21) - 1).astype(np.uint64)
    )
    _, first_idx, inv_vox = np.unique(keys, return_index=True, return_inverse=True)
    vox_centers = fg_xyz[first_idx]
    m = len(vox_centers)

    _emit(progress_cb, 55, f"连接 {m:,} 个体素节点...")
    tree = cKDTree(vox_centers)
    pairs = tree.query_pairs(r=r * 1.15, output_type="ndarray")
    uf = _UnionFind(m)
    for a, b in pairs:
        uf.union(int(a), int(b))

    roots = np.array([uf.find(i) for i in range(m)], dtype=np.int32)
    pt_roots = roots[inv_vox]

    _emit(progress_cb, 80, "过滤小噪点团块并分配实例 ID...")
    uniq_roots, pt_comp, counts = np.unique(pt_roots, return_inverse=True, return_counts=True)
    # Sort clusters by size descending
    order = np.argsort(-counts)
    next_id = max(1, int(start_instance_id))
    kept = 0
    comp_to_inst = np.zeros(len(uniq_roots), dtype=np.int32)

    for ci in order:
        if counts[ci] < cfg.min_points:
            break
        if kept >= cfg.max_instances:
            break
        mask_c = pt_comp == ci
        pts_z = fg_xyz[mask_c, 2]
        if float(pts_z.max() - pts_z.min()) < cfg.min_height_m:
            continue
        comp_to_inst[ci] = next_id
        next_id += 1
        kept += 1

    assigned_inst = comp_to_inst[pt_comp]
    got = assigned_inst > 0
    out_inst[fg_idx[got]] = assigned_inst[got]
    out_sem[fg_idx[got]] = cfg.object_semantic_id
    out_conf[fg_idx[got]] = 0.85

    summary = f"通用聚类完成：分割 {kept} 个独立物体实例"
    _emit(progress_cb, 100, summary)
    return SegmentationOutput(out_inst, out_sem, out_conf, kept, summary)
