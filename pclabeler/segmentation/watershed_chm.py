"""Built-in Canopy Height Model (CHM) Marker-Controlled Watershed Single-Tree Segmentation.

Complements trunk-based MLS methods: excels on UAV / ALS / open-canopy point clouds where
treetops are clearly visible from above even if lower trunks are sparse or occluded.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing, maximum_filter

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.dtm import build_dtm, detect_high_altitude_outliers
from pclabeler.segmentation.forest_baseline import SegmentationOutput

ProgressCallback = Optional[Callable[[int, str], None]]


@dataclass
class WatershedChmParams:
    chm_resolution_m: float = 0.40
    smooth_sigma_cells: float = 1.2
    treetop_window_m: float = 2.4
    min_treetop_height_m: float = 3.0
    ground_threshold_m: float = 0.35
    min_tree_points: int = 25
    tree_semantic_id: int = 1
    ground_semantic_id: int = 2
    noise_semantic_id: int = 6

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "WatershedChmParams":
        valid = {k: v for k, v in d.items() if hasattr(cls, k)}
        return cls(**valid)  # type: ignore[arg-type]


def _emit(cb: ProgressCallback, pct: int, msg: str) -> None:
    if cb is not None:
        cb(int(np.clip(pct, 0, 100)), msg)


def _marker_watershed_2d(chm: np.ndarray, markers: np.ndarray, canopy_mask: np.ndarray) -> np.ndarray:
    """Fast priority-queue marker-controlled inverted-CHM watershed (pure NumPy/heapq, zero extra deps)."""
    ny, nx = chm.shape
    labels = markers.copy()
    heap: list[tuple[float, int, int]] = []

    ys, xs = np.nonzero(markers > 0)
    for y, x in zip(ys, xs):
        heapq.heappush(heap, (-float(chm[y, x]), int(y), int(x)))

    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while heap:
        _, y, x = heapq.heappop(heap)
        lab = int(labels[y, x])
        for dy, dx in nbrs:
            ny_i = y + dy
            nx_i = x + dx
            if 0 <= ny_i < ny and 0 <= nx_i < nx:
                if canopy_mask[ny_i, nx_i] and labels[ny_i, nx_i] == 0:
                    labels[ny_i, nx_i] = lab
                    heapq.heappush(heap, (-float(chm[ny_i, nx_i]), ny_i, nx_i))
    return labels


def run_watershed_chm(
    cloud: PointCloudData,
    params: Optional[WatershedChmParams] = None,
    protected_mask: Optional[np.ndarray] = None,
    start_instance_id: int = 1,
    progress_cb: ProgressCallback = None,
) -> SegmentationOutput:
    """Segment trees via CHM pit-filling + treetop local maxima + marker-controlled watershed."""
    cfg = params or WatershedChmParams()
    n = cloud.num_points
    if n == 0:
        return SegmentationOutput(np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.ones(0, dtype=np.float32), 0, "点云为空")

    _emit(progress_cb, 10, "构建 DTM 与冠层高度模型 (CHM)...")
    if cloud.ground_z is not None and cloud.ground_z.size == n:
        agl = (cloud.xyz[:, 2] - cloud.ground_z).astype(np.float32)
    else:
        dtm = build_dtm(cloud.xyz, cell_size=1.5)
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

    out_free = free_mask & outlier_mask
    if np.any(out_free):
        out_inst[out_free] = 0
        out_sem[out_free] = cfg.noise_semantic_id
        out_conf[out_free] = 0.9

    g_free = free_mask & (~outlier_mask) & (agl < cfg.ground_threshold_m)
    if np.any(g_free):
        out_inst[g_free] = 0
        out_sem[g_free] = cfg.ground_semantic_id
        out_conf[g_free] = 0.95

    veg_mask = free_mask & (~outlier_mask) & (agl >= cfg.ground_threshold_m)
    veg_idx = np.flatnonzero(veg_mask)
    if veg_idx.size < cfg.min_tree_points:
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "CHM 分水岭：非地面点数不足")

    v_xy = cloud.xyz[veg_idx, :2]
    v_agl = agl[veg_idx]

    res = max(0.15, float(cfg.chm_resolution_m))
    x0, y0 = float(v_xy[:, 0].min()), float(v_xy[:, 1].min())
    nx = max(3, int(np.floor((float(v_xy[:, 0].max()) - x0) / res)) + 1)
    ny = max(3, int(np.floor((float(v_xy[:, 1].max()) - y0) / res)) + 1)
    if nx * ny > 2_000_000:
        res *= float(np.sqrt((nx * ny) / 1_200_000.0))
        nx = max(3, int(np.floor((float(v_xy[:, 0].max()) - x0) / res)) + 1)
        ny = max(3, int(np.floor((float(v_xy[:, 1].max()) - y0) / res)) + 1)

    ix = np.clip(((v_xy[:, 0] - x0) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((v_xy[:, 1] - y0) / res).astype(np.int32), 0, ny - 1)
    cell = iy * nx + ix

    chm_flat = np.zeros(nx * ny, dtype=np.float32)
    np.maximum.at(chm_flat, cell, v_agl)
    chm = chm_flat.reshape(ny, nx)

    _emit(progress_cb, 35, "冠层空洞填充、平滑并检测树顶点...")
    chm_closed = grey_closing(chm, size=(3, 3))
    chm_smooth = gaussian_filter(chm_closed, sigma=max(0.4, float(cfg.smooth_sigma_cells)))
    canopy_mask = chm_smooth >= max(cfg.ground_threshold_m, 1.2)

    win = max(3, int(round(cfg.treetop_window_m / res)) * 2 + 1)
    local_max = maximum_filter(chm_smooth, size=win, mode="constant")
    is_top = (chm_smooth == local_max) & (chm_smooth >= cfg.min_treetop_height_m) & canopy_mask

    ty, tx = np.nonzero(is_top)
    if len(tx) == 0:
        _emit(progress_cb, 100, "CHM 未检测到符合高度阈值的树顶点")
        return SegmentationOutput(out_inst, out_sem, out_conf, 0, "CHM 分水岭未检测到单木")

    # NMS on treetop pixels to ensure no twin peaks inside window
    order = np.argsort(-chm_smooth[ty, tx])
    min_d2 = (cfg.treetop_window_m * 0.7 / res) ** 2
    markers = np.zeros((ny, nx), dtype=np.int32)
    kept_tops: list[tuple[int, int]] = []
    for i in order:
        y_i, x_i = int(ty[i]), int(tx[i])
        if any((y_i - py) ** 2 + (x_i - px) ** 2 < min_d2 for py, px in kept_tops):
            continue
        kept_tops.append((y_i, x_i))
        markers[y_i, x_i] = len(kept_tops)

    _emit(progress_cb, 62, f"检测到 {len(kept_tops)} 个树顶点，执行标记分水岭分割...")
    basin_grid = _marker_watershed_2d(chm_smooth, markers, canopy_mask)
    pt_basin = basin_grid[iy, ix]

    _emit(progress_cb, 86, "反投影至三维点云并过滤小实例...")
    counts = np.bincount(pt_basin, minlength=len(kept_tops) + 1)
    max_h = np.zeros(len(kept_tops) + 1, dtype=np.float32)
    np.maximum.at(max_h, pt_basin, v_agl)

    remap = np.zeros(len(kept_tops) + 1, dtype=np.int32)
    nid = max(1, int(start_instance_id))
    kept = 0
    for b in range(1, len(kept_tops) + 1):
        if counts[b] >= cfg.min_tree_points and max_h[b] >= cfg.min_treetop_height_m:
            remap[b] = nid
            nid += 1
            kept += 1

    final_inst = remap[pt_basin]
    got = final_inst > 0
    out_inst[veg_idx[got]] = final_inst[got]
    out_sem[veg_idx[got]] = cfg.tree_semantic_id
    out_conf[veg_idx[got]] = 0.85

    ratio = 100.0 * float(np.sum(out_inst > 0)) / max(1, n)
    summary = f"CHM 分水岭完成：分割 {kept} 棵单木（树点占比 {ratio:.1f}%）"
    _emit(progress_cb, 100, summary)
    return SegmentationOutput(out_inst, out_sem, out_conf, kept, summary)
