"""Built-in Forest Geometric Baseline for single-tree instance segmentation (§4, §7).

Algorithm:
1. Build grid-minimum DTM & filter high-altitude outliers.
2. Detect trunk seeds in 0.4–2.5m AGL via vertical-slice occupancy in a 2D grid + NMS (~1.5m).
3. Assign canopy/tree points to nearest trunk with height-adaptive crown radius cap.
4. Filter short/tiny instances and compute distance-margin confidence scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.dtm import build_dtm, detect_high_altitude_outliers

ProgressCallback = Optional[Callable[[int, str], None]]


@dataclass
class ForestBaselineParams:
    dtm_cell_size: float = 1.5
    ground_threshold_m: float = 0.35
    trunk_z_min_m: float = 0.4
    trunk_z_max_m: float = 2.5
    trunk_grid_size_m: float = 0.25
    min_trunk_slices: int = 3
    min_trunk_points: int = 8
    nms_distance_m: float = 1.5
    crown_base_radius_m: float = 1.6
    crown_radius_per_height: float = 0.22
    max_crown_radius_m: float = 7.5
    min_tree_height_m: float = 2.5
    min_tree_points: int = 25
    label_ground: bool = True
    ground_semantic_id: int = 2
    tree_semantic_id: int = 1
    noise_semantic_id: int = 6
    filter_high_outliers: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "ForestBaselineParams":
        valid = {k: v for k, v in d.items() if hasattr(cls, k)}
        return cls(**valid)  # type: ignore[arg-type]


@dataclass
class SegmentationOutput:
    instance_id: np.ndarray  # (N,) int32
    semantic_id: np.ndarray  # (N,) int32
    confidence: np.ndarray  # (N,) float32
    num_instances: int
    summary_text: str
    analysis_ground: Optional[np.ndarray] = None
    stem_hints: Optional[dict] = None


def _emit(cb: ProgressCallback, pct: int, msg: str) -> None:
    if cb is not None:
        cb(int(np.clip(pct, 0, 100)), msg)


def detect_trunk_seeds(
    xyz: np.ndarray,
    agl: np.ndarray,
    valid_mask: np.ndarray,
    params: ForestBaselineParams,
) -> np.ndarray:
    """Detect candidate trunk XY centers (M, 2) using vertical occupancy in 0.4–2.5m AGL."""
    trunk_mask = valid_mask & (agl >= params.trunk_z_min_m) & (agl <= params.trunk_z_max_m)
    t_pts = xyz[trunk_mask]
    t_agl = agl[trunk_mask]
    if len(t_pts) < params.min_trunk_points:
        return np.zeros((0, 2), dtype=np.float32)

    cs = max(0.10, float(params.trunk_grid_size_m))
    x_min, y_min = float(t_pts[:, 0].min()), float(t_pts[:, 1].min())
    x_max, y_max = float(t_pts[:, 0].max()), float(t_pts[:, 1].max())
    nx = max(1, int(np.floor((x_max - x_min) / cs)) + 1)
    ny = max(1, int(np.floor((y_max - y_min) / cs)) + 1)

    if nx * ny > 16_000_000:
        scale = float(np.sqrt((nx * ny) / 8_000_000.0))
        cs *= scale
        nx = max(1, int(np.floor((x_max - x_min) / cs)) + 1)
        ny = max(1, int(np.floor((y_max - y_min) / cs)) + 1)

    ix = np.clip(((t_pts[:, 0] - x_min) / cs).astype(np.int32), 0, nx - 1)
    iy = np.clip(((t_pts[:, 1] - y_min) / cs).astype(np.int32), 0, ny - 1)
    cell_id = iy * nx + ix

    # Count points per cell
    counts = np.bincount(cell_id, minlength=nx * ny).reshape(ny, nx).astype(np.float32)

    # Count occupied vertical slices (0.25m bins in trunk band -> up to 8-9 slices)
    n_slices = max(4, int(np.ceil((params.trunk_z_max_m - params.trunk_z_min_m) / 0.25)))
    iz = np.clip(
        ((t_agl - params.trunk_z_min_m) / max(0.05, params.trunk_z_max_m - params.trunk_z_min_m) * n_slices).astype(
            np.int32
        ),
        0,
        n_slices - 1,
    )
    slice_grid = np.zeros((n_slices, ny * nx), dtype=np.uint8)
    slice_grid[iz, cell_id] = 1
    vertical_occ = slice_grid.sum(axis=0).reshape(ny, nx).astype(np.float32)

    # Combined trunkness score: emphasizes vertical continuity across slices * log point density
    score = np.where(
        (vertical_occ >= params.min_trunk_slices) & (counts >= max(3, params.min_trunk_points // 2)),
        vertical_occ * np.log1p(counts),
        0.0,
    ).astype(np.float32)

    if float(score.max()) <= 0.0:
        # Relax slightly for very sparse scans
        score = np.where((vertical_occ >= 2) & (counts >= 3), vertical_occ * np.log1p(counts), 0.0).astype(
            np.float32
        )
    if float(score.max()) <= 0.0:
        return np.zeros((0, 2), dtype=np.float32)

    # Mild Gaussian smoothing aggregates hollow-ring LiDAR trunk cross-section to a single center peak
    smooth_score = gaussian_filter(score, sigma=0.85, mode="constant")
    win = max(3, int(round(params.nms_distance_m / cs)) * 2 + 1)
    local_max = maximum_filter(smooth_score, size=win, mode="constant")
    is_peak = (smooth_score == local_max) & (smooth_score > 0.35)

    py, px = np.nonzero(is_peak)
    if len(px) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    # Sort peaks by score descending and apply exact Euclidean NMS
    peak_scores = smooth_score[py, px]
    order = np.argsort(-peak_scores)
    px, py = px[order], py[order]

    cand_xy = np.column_stack([x_min + (px + 0.5) * cs, y_min + (py + 0.5) * cs]).astype(np.float32)

    kept_xy = []
    nms_r2 = float(params.nms_distance_m) ** 2
    for pt in cand_xy:
        if not kept_xy:
            kept_xy.append(pt)
            continue
        arr = np.asarray(kept_xy, dtype=np.float32)
        d2 = np.sum((arr - pt) ** 2, axis=1)
        if float(d2.min()) >= nms_r2:
            kept_xy.append(pt)

    seeds = np.asarray(kept_xy, dtype=np.float32)
    if len(seeds) == 0:
        return seeds

    # Refine each seed XY to median of trunk-band points within 0.50m & reject low shrubs
    trunk_tree = cKDTree(t_pts[:, :2])
    refined = []
    for s in seeds:
        nbrs = trunk_tree.query_ball_point(s, r=0.50)
        if len(nbrs) >= max(5, params.min_trunk_points // 2):
            sub = t_pts[nbrs]
            sub_agl = t_agl[nbrs]
            # Real tree trunks span vertically through the trunk band (rejects low shrubs <= 1.5m)
            if float(sub_agl.max() - sub_agl.min()) >= 1.10 and float(sub_agl.max()) >= 1.65:
                refined.append([float(np.median(sub[:, 0])), float(np.median(sub[:, 1]))])

    if not refined:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(refined, dtype=np.float32)


def run_forest_baseline(
    cloud: PointCloudData,
    params: Optional[ForestBaselineParams] = None,
    protected_mask: Optional[np.ndarray] = None,
    start_instance_id: int = 1,
    progress_cb: ProgressCallback = None,
    *,
    axis_strength: float | None = None,
) -> SegmentationOutput:
    """Run full-scene Geometric Forest Baseline segmentation."""
    cfg = params or ForestBaselineParams()
    n = cloud.num_points
    if n == 0:
        return SegmentationOutput(
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.ones(0, dtype=np.float32),
            0,
            "点云为空",
        )

    _emit(progress_cb, 8, "正在构建地面 DTM 并计算相对树高...")
    if cloud.ground_z is not None and cloud.ground_z.size == n:
        ground_z = cloud.ground_z
        agl = (cloud.xyz[:, 2] - ground_z).astype(np.float32)
    else:
        dtm = build_dtm(cloud.xyz, cell_size=cfg.dtm_cell_size)
        ground_z = dtm.ground_z
        agl = dtm.agl
        cloud.ground_z = ground_z

    if cfg.filter_high_outliers:
        if cloud.outlier_mask is not None and cloud.outlier_mask.size == n:
            outlier_mask = cloud.outlier_mask
        else:
            outlier_mask, _ = detect_high_altitude_outliers(cloud.xyz, agl=agl)
            cloud.outlier_mask = outlier_mask
    else:
        outlier_mask = np.zeros(n, dtype=bool)

    out_inst = cloud.instance_id.copy() if protected_mask is not None else np.zeros(n, dtype=np.int32)
    out_sem = cloud.semantic_id.copy() if protected_mask is not None else np.zeros(n, dtype=np.int32)
    out_conf = cloud.confidence.copy() if protected_mask is not None else np.ones(n, dtype=np.float32)

    free_mask = ~protected_mask if protected_mask is not None else np.ones(n, dtype=bool)

    # Mark high-altitude outliers as noise
    outlier_free = free_mask & outlier_mask
    if np.any(outlier_free):
        out_inst[outlier_free] = 0
        out_sem[outlier_free] = cfg.noise_semantic_id
        out_conf[outlier_free] = 0.9

    # Mark ground points
    ground_mask = free_mask & (~outlier_mask) & (agl < cfg.ground_threshold_m)
    if cfg.label_ground and np.any(ground_mask):
        out_inst[ground_mask] = 0
        out_sem[ground_mask] = cfg.ground_semantic_id
        out_conf[ground_mask] = 0.95

    valid_veg = free_mask & (~outlier_mask) & (agl >= cfg.ground_threshold_m)

    _emit(progress_cb, 30, "在 0.4–2.5m 树干带检测单木树干种子并执行 NMS...")
    seeds = detect_trunk_seeds(cloud.xyz, agl, valid_veg, cfg)
    if len(seeds) == 0:
        _emit(progress_cb, 100, "未检测到符合条件的树干种子")
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "几何基线未检测到单木（0 棵）")

    _emit(progress_cb, 55, f"检测到 {len(seeds)} 个候选树干，正在分配树冠点...")
    veg_idx = np.flatnonzero(valid_veg)
    veg_xy = cloud.xyz[veg_idx, :2]
    veg_agl = agl[veg_idx]

    if axis_strength is not None:
        from pclabeler.segmentation.axis_forest import track_stems, assign_by_height

        seeds, slopes = track_stems(veg_xy, veg_agl, seeds)
        _emit(progress_cb, 68, f"截面复核后保留 {len(seeds)} 条树轴，逐层分配树冠…")
        d1, d2, nearest = assign_by_height(veg_xy, veg_agl, seeds, slopes, axis_strength)
    else:
        seed_tree = cKDTree(seeds)
        k_query = 2 if len(seeds) >= 2 else 1
        dists, nn_ids = seed_tree.query(veg_xy, k=k_query, workers=-1)
        if k_query == 1:
            d1 = dists.astype(np.float32)
            d2 = np.full_like(d1, 999.0)
            nearest = nn_ids.astype(np.int32)
        else:
            d1 = dists[:, 0].astype(np.float32)
            d2 = dists[:, 1].astype(np.float32)
            nearest = nn_ids[:, 0].astype(np.int32)

    # First pass: estimate each seed's top height within conservative radius (2.2m)
    near_core = d1 <= 2.2
    seed_heights = np.full(len(seeds), 3.0, dtype=np.float32)
    if np.any(near_core):
        np.maximum.at(seed_heights, nearest[near_core], veg_agl[near_core])

    # Height-adaptive crown radius cap (§4: 冠幅上限随树高增长)
    max_r_per_seed = np.clip(
        cfg.crown_base_radius_m + cfg.crown_radius_per_height * seed_heights,
        cfg.crown_base_radius_m,
        cfg.max_crown_radius_m,
    )
    # Also tighten lower-band radius (< 2.2m AGL) so trunks don't steal nearby shrubs
    point_r_cap = max_r_per_seed[nearest]
    low_band = veg_agl < 2.2
    point_r_cap = np.where(low_band, np.minimum(point_r_cap, 1.35), point_r_cap)

    assigned = d1 <= point_r_cap
    assigned_seed = np.where(assigned, nearest, -1)

    # Compute confidence from relative separation margin (d2 - d1) / (d2 + eps)
    margin = np.clip((d2 - d1) / (d2 + 1e-3), 0.0, 1.0)
    radial_conf = np.clip(1.0 - d1 / (point_r_cap + 1e-3), 0.15, 1.0)
    pt_conf = (0.55 * margin + 0.45 * radial_conf).astype(np.float32)

    _emit(progress_cb, 80, "过滤矮小实例并整理单木编号...")
    # Filter short/tiny instances (§4)
    valid_assigned = assigned_seed >= 0
    if not np.any(valid_assigned):
        _emit(progress_cb, 100, "过滤后无有效单木实例")
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "几何基线过滤后得到 0 棵单木")

    counts = np.bincount(assigned_seed[valid_assigned], minlength=len(seeds))
    inst_max_h = np.zeros(len(seeds), dtype=np.float32)
    np.maximum.at(inst_max_h, assigned_seed[valid_assigned], veg_agl[valid_assigned])

    keep_seed = (counts >= cfg.min_tree_points) & (inst_max_h >= cfg.min_tree_height_m)
    remap = np.zeros(len(seeds), dtype=np.int32)
    next_id = max(1, int(start_instance_id))
    kept_count = 0
    for s_idx in range(len(seeds)):
        if keep_seed[s_idx]:
            remap[s_idx] = next_id
            next_id += 1
            kept_count += 1

    final_inst = np.where(assigned_seed >= 0, remap[np.maximum(assigned_seed, 0)], 0)
    got_tree = final_inst > 0
    out_inst[veg_idx[got_tree]] = final_inst[got_tree]
    out_sem[veg_idx[got_tree]] = cfg.tree_semantic_id
    out_conf[veg_idx[got_tree]] = pt_conf[got_tree]

    labeled_ratio = 100.0 * float(np.sum(out_inst > 0)) / max(1, n)
    method = "分层树轴" if axis_strength is not None else "树干竞争"
    summary = f"{method}完成：分割 {kept_count} 棵单木（树点占比 {labeled_ratio:.1f}%）"
    _emit(progress_cb, 100, summary)
    return SegmentationOutput(out_inst, out_sem, out_conf, kept_count, summary)
