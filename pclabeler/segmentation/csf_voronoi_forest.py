"""Built-in CSF Cloth Simulation Ground Filter + Z-Span Stem Detection + Grid Voronoi Tree Segmentation.

Inspired by the LidarWorks / CloudCompare CSF + Forestry workflow (Zhang et al. 2015):
1. Cloth Simulation Filtering (CSF) separates ground points cleanly even on sloped/undulating terrain.
2. Refits smoothed bilinear DTM from classified ground points & normalizes AGL heights.
3. Detects stems in [low_z, up_z] using vertical Z-span criterion (robust to hollow-ring LiDAR trunks).
4. Fast grid-accelerated Voronoi assignment with height-adaptive crown radius cap & short-tree filtering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.dtm import detect_high_altitude_outliers
from pclabeler.segmentation.forest_baseline import SegmentationOutput

ProgressCallback = Optional[Callable[[int, str], None]]


@dataclass
class CsfVoronoiParams:
    cloth_resolution_m: float = 0.60
    cloth_iterations: int = 250
    cloth_rigidness: int = 3  # 1=steep slope, 2=relief, 3=flat
    ground_threshold_m: float = 0.35
    stem_z_low_m: float = 0.35
    stem_z_up_m: float = 2.40
    stem_grid_m: float = 0.25
    nms_distance_m: float = 1.45
    voronoi_grid_m: float = 0.30
    crown_base_radius_m: float = 1.65
    crown_radius_per_height: float = 0.22
    max_crown_radius_m: float = 7.5
    min_tree_height_m: float = 2.5
    min_tree_points: int = 25
    tree_semantic_id: int = 1
    ground_semantic_id: int = 2
    noise_semantic_id: int = 6

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "CsfVoronoiParams":
        valid = {k: v for k, v in d.items() if hasattr(cls, k)}
        return cls(**valid)  # type: ignore[arg-type]


def _emit(cb: ProgressCallback, pct: int, msg: str) -> None:
    if cb is not None:
        cb(int(np.clip(pct, 0, 100)), msg)


def run_csf_ground_filter(
    xyz: np.ndarray,
    cloth_resolution: float = 0.60,
    iterations: int = 250,
    rigidness: int = 3,
    ground_threshold: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cloth Simulation Filter (CSF, Zhang et al. 2015) returning (ground_mask, ground_z_per_point)."""
    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float32)

    x = xyz[:, 0].astype(np.float64)
    y = xyz[:, 1].astype(np.float64)
    z = xyz[:, 2].astype(np.float64)
    x0, y0 = float(x.min()), float(y.min())
    x1, y1 = float(x.max()), float(y.max())

    res = max(0.25, float(cloth_resolution))
    nx = max(2, int(np.ceil((x1 - x0) / res)) + 1)
    ny = max(2, int(np.ceil((y1 - y0) / res)) + 1)
    if nx * ny > 1_200_000:
        res *= float(np.sqrt((nx * ny) / 800_000.0))
        nx = max(2, int(np.ceil((x1 - x0) / res)) + 1)
        ny = max(2, int(np.ceil((y1 - y0) / res)) + 1)

    ix = np.clip(((x - x0) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((y - y0) / res).astype(np.int32), 0, ny - 1)
    flat = iy * nx + ix

    # Guard against extreme low-Z pit outliers
    z_floor = float(np.percentile(z, 0.1)) - 1.5 if n > 1000 else float(z.min())
    ok = z >= z_floor
    zmin = np.full(nx * ny, np.inf, dtype=np.float64)
    np.minimum.at(zmin, flat[ok], z[ok])
    surf = zmin.reshape(ny, nx)
    missing = ~np.isfinite(surf)
    if np.all(missing):
        surf.fill(float(z.min()))
    elif np.any(missing):
        _, idx_nn = distance_transform_edt(missing, return_indices=True)
        surf = surf[idx_nn[0], idx_nn[1]]

    # Use p99 as cloth drop ceiling so high-altitude sky outliers don't waste iterations
    z_top = float(np.percentile(z, 99.0)) + 1.0 if n > 200 else float(z.max()) + 0.5
    z_bot = float(surf.min())
    descent = max(0.5, z_top - z_bot)
    iters = max(40, int(iterations))
    step = max(res * 0.02, descent / iters * 1.25)
    stiff = 0.5 * min(1.0, max(1, int(rigidness)) / 3.0)

    cloth = np.full((ny, nx), z_top, dtype=np.float64)
    fixed = np.zeros((ny, nx), dtype=bool)

    for _ in range(iters):
        cloth = np.where(fixed, cloth, cloth - step)
        hit = (~fixed) & (cloth <= surf)
        cloth[hit] = surf[hit]
        fixed[hit] = True
        if np.all(fixed):
            break
        pad = np.pad(cloth, 1, mode="edge")
        avg = 0.25 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
        cloth = np.where(fixed, cloth, cloth + stiff * (avg - cloth))
        cloth = np.maximum(cloth, surf)

    # Bilinear interpolation at all points
    def _sample(grid: np.ndarray) -> np.ndarray:
        fx = np.clip((x - x0) / res, 0.0, nx - 1.0001)
        fy = np.clip((y - y0) / res, 0.0, ny - 1.0001)
        gx0 = np.floor(fx).astype(np.int32)
        gy0 = np.floor(fy).astype(np.int32)
        gx1 = np.minimum(gx0 + 1, nx - 1)
        gy1 = np.minimum(gy0 + 1, ny - 1)
        wx = fx - gx0
        wy = fy - gy0
        return (
            grid[gy0, gx0] * (1.0 - wx) * (1.0 - wy)
            + grid[gy0, gx1] * wx * (1.0 - wy)
            + grid[gy1, gx0] * (1.0 - wx) * wy
            + grid[gy1, gx1] * wx * wy
        )

    h0 = _sample(cloth)
    ground_mask = np.abs(z - h0) <= ground_threshold

    # Refit smooth DTM using classified ground points
    if np.sum(ground_mask) >= 20:
        gs = np.zeros(nx * ny, dtype=np.float64)
        gc = np.zeros(nx * ny, dtype=np.float64)
        np.add.at(gs, flat[ground_mask], z[ground_mask])
        np.add.at(gc, flat[ground_mask], 1.0)
        refit = np.where(gc > 0, gs / np.maximum(gc, 1.0), np.nan).reshape(ny, nx)
        refit = np.where(np.isfinite(refit), refit, cloth)
        refit = gaussian_filter(refit, sigma=0.9, mode="nearest")
        ground_z = _sample(refit).astype(np.float32)
    else:
        ground_z = h0.astype(np.float32)

    return ground_mask, ground_z


def run_csf_voronoi_forest(
    cloud: PointCloudData,
    params: Optional[CsfVoronoiParams] = None,
    protected_mask: Optional[np.ndarray] = None,
    start_instance_id: int = 1,
    progress_cb: ProgressCallback = None,
) -> SegmentationOutput:
    """Run full CSF + Z-span stem detection + grid-Voronoi single-tree segmentation."""
    cfg = params or CsfVoronoiParams()
    n = cloud.num_points
    if n == 0:
        return SegmentationOutput(np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.ones(0, dtype=np.float32), 0, "点云为空")

    _emit(progress_cb, 10, "正在执行 CSF 布料模拟地面滤波与高程归一化...")
    ground_mask, ground_z = run_csf_ground_filter(
        cloud.xyz,
        cloth_resolution=cfg.cloth_resolution_m,
        iterations=cfg.cloth_iterations,
        rigidness=cfg.cloth_rigidness,
        ground_threshold=cfg.ground_threshold_m,
    )
    cloud.ground_z = ground_z
    agl = (cloud.xyz[:, 2] - ground_z).astype(np.float32)

    outlier_mask, _ = detect_high_altitude_outliers(cloud.xyz, agl=agl)
    cloud.outlier_mask = outlier_mask

    out_inst = cloud.instance_id.copy() if protected_mask is not None else np.zeros(n, dtype=np.int32)
    out_sem = cloud.semantic_id.copy() if protected_mask is not None else np.zeros(n, dtype=np.int32)
    out_conf = cloud.confidence.copy() if protected_mask is not None else np.ones(n, dtype=np.float32)
    free_mask = ~protected_mask if protected_mask is not None else np.ones(n, dtype=bool)

    # Noise & Ground labels
    out_free = free_mask & outlier_mask
    if np.any(out_free):
        out_inst[out_free] = 0
        out_sem[out_free] = cfg.noise_semantic_id
        out_conf[out_free] = 0.92

    g_free = free_mask & (~outlier_mask) & (ground_mask | (agl < cfg.ground_threshold_m))
    if np.any(g_free):
        out_inst[g_free] = 0
        out_sem[g_free] = cfg.ground_semantic_id
        out_conf[g_free] = 0.96

    veg_mask = free_mask & (~outlier_mask) & (~g_free) & (agl >= cfg.ground_threshold_m)

    _emit(progress_cb, 38, "基于 Z-跨度判据提取树干种子...")
    stem_mask = veg_mask & (agl >= cfg.stem_z_low_m) & (agl <= cfg.stem_z_up_m)
    s_pts = cloud.xyz[stem_mask]
    s_agl = agl[stem_mask]
    if len(s_pts) < 10:
        _emit(progress_cb, 100, "未检测到足够树干点")
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "CSF+Voronoi 未检测到单木")

    cs = max(0.12, float(cfg.stem_grid_m))
    x0, y0 = float(s_pts[:, 0].min()), float(s_pts[:, 1].min())
    nx = max(1, int(np.floor((float(s_pts[:, 0].max()) - x0) / cs)) + 1)
    ny = max(1, int(np.floor((float(s_pts[:, 1].max()) - y0) / cs)) + 1)
    ix = np.clip(((s_pts[:, 0] - x0) / cs).astype(np.int32), 0, nx - 1)
    iy = np.clip(((s_pts[:, 1] - y0) / cs).astype(np.int32), 0, ny - 1)
    cid = iy * nx + ix

    cnt = np.bincount(cid, minlength=nx * ny)
    zmin = np.full(nx * ny, np.inf, dtype=np.float32)
    zmax = np.full(nx * ny, -np.inf, dtype=np.float32)
    np.minimum.at(zmin, cid, s_agl)
    np.maximum.at(zmax, cid, s_agl)
    zspan = np.where(cnt >= 3, zmax - zmin, 0.0).reshape(ny, nx)
    cnt2d = cnt.reshape(ny, nx).astype(np.float32)

    band_h = max(0.5, cfg.stem_z_up_m - cfg.stem_z_low_m)
    # Z-span criterion (from 03_林业模块.md §6.2: robust to hollow LiDAR trunks!)
    score = np.where(zspan >= 0.45 * band_h, zspan * np.log1p(cnt2d), 0.0).astype(np.float32)
    smooth = gaussian_filter(score, sigma=0.9, mode="constant")
    win = max(3, int(round(cfg.nms_distance_m / cs)) * 2 + 1)
    is_peak = (smooth == maximum_filter(smooth, size=win, mode="constant")) & (smooth > 0.4)
    py, px = np.nonzero(is_peak)
    if len(px) == 0:
        _emit(progress_cb, 100, "未检测到树干极大值")
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "CSF+Voronoi 未检测到单木")

    order = np.argsort(-smooth[py, px])
    cand_xy = np.column_stack([x0 + (px[order] + 0.5) * cs, y0 + (py[order] + 0.5) * cs]).astype(np.float32)

    # Exact NMS + continuous-space vertical span refinement
    nms_r2 = cfg.nms_distance_m ** 2
    s_tree = cKDTree(s_pts[:, :2])
    seeds = []
    for pt in cand_xy:
        if any(float(np.sum((s - pt) ** 2)) < nms_r2 for s in seeds):
            continue
        nbrs = s_tree.query_ball_point(pt, r=0.50)
        if len(nbrs) >= 5:
            sub_agl = s_agl[nbrs]
            if float(sub_agl.max() - sub_agl.min()) >= 0.55 * band_h and float(sub_agl.max()) >= 1.6:
                cxy = np.median(s_pts[nbrs, :2], axis=0).astype(np.float32)
                if not any(float(np.sum((s - cxy) ** 2)) < nms_r2 for s in seeds):
                    seeds.append(cxy)

    if not seeds:
        _emit(progress_cb, 100, "过滤后无有效树干种子")
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "CSF+Voronoi 未检测到有效单木")

    seeds_arr = np.asarray(seeds, dtype=np.float32)

    _emit(progress_cb, 65, f"检测到 {len(seeds_arr)} 个树干，执行格网 Voronoi 单木分配...")
    veg_idx = np.flatnonzero(veg_mask)
    v_xy = cloud.xyz[veg_idx, :2]
    v_agl = agl[veg_idx]

    # Grid-accelerated Voronoi assignment (fast O(G + N) as noted in 03_林业模块.md §6.2)
    vg = max(0.15, float(cfg.voronoi_grid_m))
    vx0, vy0 = float(v_xy[:, 0].min()), float(v_xy[:, 1].min())
    vnx = max(1, int(np.floor((float(v_xy[:, 0].max()) - vx0) / vg)) + 1)
    vny = max(1, int(np.floor((float(v_xy[:, 1].max()) - vy0) / vg)) + 1)
    vix = np.clip(((v_xy[:, 0] - vx0) / vg).astype(np.int32), 0, vnx - 1)
    viy = np.clip(((v_xy[:, 1] - vy0) / vg).astype(np.int32), 0, vny - 1)
    vcell = viy * vnx + vix

    uniq_cells, inv_cell = np.unique(vcell, return_inverse=True)
    cy_u, cx_u = np.divmod(uniq_cells, vnx)
    cell_centers = np.column_stack([vx0 + (cx_u + 0.5) * vg, vy0 + (cy_u + 0.5) * vg]).astype(np.float32)

    seed_tree = cKDTree(seeds_arr)
    k = 2 if len(seeds_arr) >= 2 else 1
    cdist, cid_nn = seed_tree.query(cell_centers, k=k, workers=-1)
    if k == 1:
        d1_c = cdist.astype(np.float32)
        d2_c = np.full_like(d1_c, 999.0)
        nn_c = cid_nn.astype(np.int32)
    else:
        d1_c = cdist[:, 0].astype(np.float32)
        d2_c = cdist[:, 1].astype(np.float32)
        nn_c = cid_nn[:, 0].astype(np.int32)

    d1 = d1_c[inv_cell]
    d2 = d2_c[inv_cell]
    nearest = nn_c[inv_cell]

    # Estimate per-tree height within core 2.2m & apply height-adaptive crown cap
    seed_h = np.full(len(seeds_arr), 3.0, dtype=np.float32)
    core = d1 <= 2.2
    if np.any(core):
        np.maximum.at(seed_h, nearest[core], v_agl[core])
    r_cap = np.clip(cfg.crown_base_radius_m + cfg.crown_radius_per_height * seed_h, cfg.crown_base_radius_m, cfg.max_crown_radius_m)
    pt_cap = np.where(v_agl < 2.2, np.minimum(r_cap[nearest], 1.40), r_cap[nearest])

    assigned = d1 <= pt_cap
    a_seed = np.where(assigned, nearest, -1)
    conf = (0.55 * np.clip((d2 - d1) / (d2 + 1e-3), 0.0, 1.0) + 0.45 * np.clip(1.0 - d1 / (pt_cap + 1e-3), 0.15, 1.0)).astype(np.float32)

    _emit(progress_cb, 86, "过滤矮小实例并整理输出...")
    ok_a = a_seed >= 0
    if not np.any(ok_a):
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "CSF+Voronoi 过滤后得到 0 棵单木")

    counts = np.bincount(a_seed[ok_a], minlength=len(seeds_arr))
    max_h = np.zeros(len(seeds_arr), dtype=np.float32)
    np.maximum.at(max_h, a_seed[ok_a], v_agl[ok_a])

    keep = (counts >= cfg.min_tree_points) & (max_h >= cfg.min_tree_height_m)
    remap = np.zeros(len(seeds_arr), dtype=np.int32)
    nid = max(1, int(start_instance_id))
    kept = 0
    for i in range(len(seeds_arr)):
        if keep[i]:
            remap[i] = nid
            nid += 1
            kept += 1

    final_inst = np.where(a_seed >= 0, remap[np.maximum(a_seed, 0)], 0)
    got = final_inst > 0
    out_inst[veg_idx[got]] = final_inst[got]
    out_sem[veg_idx[got]] = cfg.tree_semantic_id
    out_conf[veg_idx[got]] = conf[got]

    ratio = 100.0 * float(np.sum(out_inst > 0)) / max(1, n)
    summary = f"CSF+Voronoi 完成：检出 {kept} 棵单木（树点占比 {ratio:.1f}%，地面点 {100.0 * float(ground_mask.mean()):.1f}%）"
    _emit(progress_cb, 100, summary)
    return SegmentationOutput(out_inst, out_sem, out_conf, kept, summary, analysis_ground=ground_z)
