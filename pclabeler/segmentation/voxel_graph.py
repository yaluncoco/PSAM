"""CPU instance segmentation on a bounded sparse graph of occupied voxels."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from pclabeler.core.data_model import PointCloudData
from .dtm import build_dtm
from .forest_baseline import ForestBaselineParams, SegmentationOutput, detect_trunk_seeds


def _voxel_centers(xyz, cell):
    # Keep an inverse map to exactly the input rows, including duplicates.
    grid = np.floor((xyz - xyz.min(axis=0)) / cell).astype(np.int64)
    dims = tuple(grid.max(axis=0) + 1)
    keys = np.ravel_multi_index(grid.T, dims)
    _, inv, count = np.unique(keys, return_inverse=True, return_counts=True)
    if len(count) > 600_000:
        raise ValueError("候选体素超过 60 万。请增大体素或邻域半径，或分块运行。")
    centers = np.column_stack([np.bincount(inv, col) / count for col in xyz.T])
    return centers, inv, count


def _paths(centers, seeds, cell):
    """Grow each stem along connected branches, penalizing horizontal jumps and scan gaps."""
    scaled = centers * [1.0, 1.0, 0.78]
    tree = cKDTree(scaled)
    distance, roots = tree.query(seeds * [1.0, 1.0, 0.78], distance_upper_bound=0.85)
    roots = np.unique(roots[np.isfinite(distance)])
    if not len(roots):
        return np.zeros(len(centers), np.int32)
    # At most 14 outgoing links per voxel. Build in chunks rather than an N-by-N distance matrix.
    k = min(15, len(centers))
    if k == 1:
        return np.ones(1, np.int32)
    neighbors = np.empty((len(centers), k - 1), dtype=np.int32)
    costs = np.empty(neighbors.shape, dtype=np.float32)
    for i in range(0, len(centers), 40_000):
        part = slice(i, i + 40_000)
        dist, near = tree.query(scaled[part], k=list(range(2, k + 1)), distance_upper_bound=2.25 * cell)
        near[~np.isfinite(dist)] = 0
        dist[~np.isfinite(dist)] = 0
        neighbors[part] = near
        costs[part] = dist * (1.0 + np.square(dist / cell) * 0.32)
    offsets = np.arange(len(centers) + 1, dtype=np.int32) * (k - 1)
    graph = csr_matrix((costs.ravel(), neighbors.ravel(), offsets), shape=(len(centers),) * 2)
    graph.eliminate_zeros()
    _, _, source = dijkstra(graph, directed=False, indices=roots, return_predecessors=True, min_only=True)
    ids = np.zeros(len(centers), dtype=np.int32)
    ids[roots] = np.arange(1, len(roots) + 1)
    return np.where(source >= 0, ids[source.clip(min=0)], 0)


def _density(centers, radius, min_neighbors):
    """Voxel DBSCAN: only core voxels connect components; border voxels never bridge them."""
    tree = cKDTree(centers)
    core = tree.query_ball_point(centers, radius, return_length=True) >= min_neighbors
    labels = np.zeros(len(centers), dtype=np.int32)
    if not core.any():
        return labels
    core_tree = cKDTree(centers[core])
    pairs = core_tree.query_pairs(radius, output_type="ndarray")
    n = int(core.sum())
    graph = csr_matrix((np.ones(len(pairs), np.uint8), pairs.T), shape=(n, n))
    _, components = connected_components(graph, directed=False)
    labels[core] = components + 1
    d, nearest = core_tree.query(centers[~core], distance_upper_bound=radius)
    border = np.flatnonzero(~core)[np.isfinite(d)]
    labels[border] = components[nearest[np.isfinite(d)]] + 1
    return labels


def run_voxel_graph(cloud: PointCloudData, params: dict, protected_mask=None, progress_cb=None, *, forest: bool):
    """Split trees by geodesic distance from detected stems or objects by local density."""
    report = progress_cb or (lambda *_: None)
    name = "枝干路径" if forest else "体素 DBSCAN"
    n = cloud.num_points
    protected = np.zeros(n, bool) if protected_mask is None else np.asarray(protected_mask, bool)
    inst = np.where(protected, cloud.instance_id, 0).astype(np.int32)
    sem = np.where(protected, cloud.semantic_id, 0).astype(np.int32)
    conf = np.where(protected, cloud.confidence, 0.0).astype(np.float32)
    if not n:
        return SegmentationOutput(inst, sem, conf, 0, "点云为空")
    report(8, "计算地面与候选点…")
    ground = cloud.ground_z if cloud.ground_z is not None else build_dtm(cloud.xyz, cell_size=1.5).ground_z
    agl = cloud.xyz[:, 2] - ground
    valid = ~protected & ~cloud.outlier_mask
    above = agl > params["ground_threshold_m"]
    sem[valid & ~above] = params.get("ground_semantic_id", 2)
    conf[valid & ~above] = 1.0
    rows = np.flatnonzero(valid & above)
    if len(rows):
        report(20, "构建稀疏体素索引…")
        cell = params["voxel_size_m"] if forest else params["radius_m"] / 2
        centers, inv, counts = _voxel_centers(cloud.xyz[rows], cell)
        if forest:
            report(38, "检测树干，沿三维枝干追踪树冠…")
            xy = detect_trunk_seeds(
                cloud.xyz, agl, valid, ForestBaselineParams(nms_distance_m=params["nms_distance_m"])
            )
            _, nearest = cKDTree(cloud.xyz[rows, :2]).query(xy)
            roots = np.column_stack((xy, ground[rows[nearest]] + 1.35))
            ids = _paths(centers, roots, cell)
        else:
            report(38, "分析密度核心与边界点…")
            ids = _density(centers, params["radius_m"], params["min_neighbors"])
        report(85, "过滤小实例，回填逐点标注…")
        sizes = np.bincount(ids, weights=counts)
        keep = sizes >= params["min_points"]
        keep[0] = False
        if forest:
            heights = np.zeros(len(keep))
            np.maximum.at(heights, ids[inv], agl[rows])
            keep &= heights >= params["min_tree_height_m"]
        remap = np.where(keep, keep.cumsum() + inst.max(), 0)
        inst[rows] = remap[ids[inv]]
        assigned = rows[inst[rows] > 0]
        sem[assigned] = params.get("tree_semantic_id" if forest else "object_semantic_id", 1)
        # Occupancy support, not a calibrated probability.
        conf[assigned] = 1.0 - 0.5 / np.sqrt(counts[inv[inst[rows] > 0]])
    total = len(np.unique(inst[inst > 0]))
    msg = f"{name}完成 · 共 {total:,} 个实例"
    report(100, msg)
    return SegmentationOutput(inst, sem, conf, total, msg)
