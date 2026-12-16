"""SelectAnyTree-Style Promptable 3D Forest Instance Segmentation Engine (arXiv:2606.27491).

Local proposals inspired by the paper; this is not the official network or weights.
The workstation applies ordered refinements in prompt_session.py.
1. Single-Pass Reusable Scene Representation (`SceneFeatureCache`):
   - Runs the local Quadro P4000 TreeLearn Sparse 3D U-Net encoder ONCE per forest plot and
     caches per-voxel 32-dim deep backbone features, 3D trunk-center offset vectors, semantic
     tree probabilities, and PCA verticality.
   - Falls back seamlessly to a fast built-in geometric + CHM representation before GPU encoding.
2. Forestry Domain Prior — Automatic CHM Treetop Pairing (`detect_chm_treetops` & `pair_click_with_chm_treetop`):
   - Extracts canopy local maxima from a pit-filled geometry-derived Canopy Height Model (CHM).
   - Pairs each user click (trunk or crown edge) with its corresponding CHM treetop peak as a
     complimentary automatic initial positive prompt.
3. Lightweight Click-to-Query Prompt Decoder with Iterative Mask Feedback (`SelectAnyTreeEngine`):
   - Decodes positive/negative 3D clicks + paired CHM treetop + previous iteration mask into a
     single-tree 3D mask without re-running the scene encoder.
   - Strictly respects `protected_mask` (already confirmed instances are never stolen).
   - Also defines `PromptableServerSession` (JSON-lines stdin/stdout IPC) as a drop-in adapter
     for the official `thanhhff/SelectAnyTree` 19.4M checkpoint once released.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.click_segmenter import ClickSegmentParams, ClickSegmenter
from pclabeler.segmentation.dtm import build_dtm, detect_high_altitude_outliers
from pclabeler.segmentation.model_registry import detect_local_treelearn_command

ProgressCallback = Optional[Callable[[int, str], None]]


@dataclass
class SceneFeatureCache:
    """Reusable single-pass scene encoding cache (CHM treetops + optional GPU 32D deep embeddings)."""

    num_points: int
    agl: np.ndarray  # (N,) float32 height above ground
    chm_grid: np.ndarray  # (ny, nx) float32 smoothed pit-filled CHM
    chm_origin_xy: Tuple[float, float]
    chm_cell_size: float
    chm_peaks_xyz: np.ndarray  # (K, 3) float32 exact 3D treetop coordinates in cloud local frame
    chm_peak_point_indices: np.ndarray  # (K,) int32 point indices in cloud.xyz

    # Optional deep single-pass GPU voxel features (populated by `encode_scene_gpu`)
    has_deep_features: bool = False
    encoder_name: str = "几何 + CHM 树顶先验 (内置)"
    voxel_size: float = 0.10
    vox_xyz: Optional[np.ndarray] = None  # (M, 3) float32
    vox_inv: Optional[np.ndarray] = None  # (N,) int32 mapping point -> voxel
    backbone_feat: Optional[np.ndarray] = None  # (M, 32) float32 L2-normalized
    offsets: Optional[np.ndarray] = None  # (M, 3) float32 trunk-center offset vectors
    shifted_xyz: Optional[np.ndarray] = None  # (M, 3) float32 vox_xyz + offsets
    tree_prob: Optional[np.ndarray] = None  # (M,) float32
    verticality: Optional[np.ndarray] = None  # (M,) float32
    _vox_kdtree: Optional[cKDTree] = field(default=None, repr=False)
    chm_peak_centers_xy: Optional[np.ndarray] = None  # (K, 2) float32 predicted trunk centers for CHM peaks
    vote_proposals: Optional[np.ndarray] = None
    vox_proto_id: Optional[np.ndarray] = None  # (M,) int32 canonical deep trunk-core prototype ID (0 = non-tree)
    core_centers_xy: Optional[np.ndarray] = (
        None  # (P, 2) float32 trunk-core XY centers (1-indexed via proto_id - 1)
    )

    def get_vox_kdtree(self) -> Optional[cKDTree]:
        if not self.has_deep_features or self.vox_xyz is None:
            return None
        if self._vox_kdtree is None:
            self._vox_kdtree = cKDTree(self.vox_xyz)
        return self._vox_kdtree


@dataclass
class SelectAnyTreeResult:
    """Output of a single SelectAnyTree promptable segmentation iteration."""

    mask: np.ndarray  # (N,) bool
    paired_chm_peak_xyz: Optional[np.ndarray]  # (3,) float32 or None
    paired_chm_peak_index: int  # -1 if none
    iteration: int
    elapsed_ms: float
    used_deep_cache: bool
    confidence_mean: float
    message: str


def detect_chm_treetops(
    xyz: np.ndarray,
    agl: np.ndarray,
    cell_size: float = 0.35,
    min_tree_height: float = 2.2,
    min_peak_distance_m: float = 2.0,
) -> Tuple[np.ndarray, Tuple[float, float], float, np.ndarray, np.ndarray]:
    """Compute pit-filled geometry-derived CHM and extract 3D treetop local peaks.

    Returns:
        (chm_smooth, (x0, y0), cell_size, peaks_xyz (K, 3), peak_point_indices (K,))
    """
    n = len(xyz)
    if n == 0:
        return (
            np.zeros((1, 1), dtype=np.float32),
            (0.0, 0.0),
            cell_size,
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    outliers, _ = detect_high_altitude_outliers(xyz, agl)
    valid = (~outliers) & (agl >= 0.0)
    if not np.any(valid):
        valid = np.ones(n, dtype=bool)

    x0 = float(xyz[valid, 0].min())
    y0 = float(xyz[valid, 1].min())
    x1 = float(xyz[valid, 0].max())
    y1 = float(xyz[valid, 1].max())

    nx = max(3, int(np.ceil((x1 - x0) / cell_size)) + 1)
    ny = max(3, int(np.ceil((y1 - y0) / cell_size)) + 1)

    # A stray point kilometres from the plot must not allocate a multi-gigabyte raster.
    while nx * ny > 5_000_000:
        cell_size *= max(1.25, np.sqrt(nx * ny / 4_000_000))
        nx = max(3, int(np.ceil((x1 - x0) / cell_size)) + 1)
        ny = max(3, int(np.ceil((y1 - y0) / cell_size)) + 1)
    v_idx = np.flatnonzero(valid)
    gx = np.clip(np.floor((xyz[v_idx, 0] - x0) / cell_size).astype(np.int32), 0, nx - 1)
    gy = np.clip(np.floor((xyz[v_idx, 1] - y0) / cell_size).astype(np.int32), 0, ny - 1)

    # Raw CHM (max AGL per cell) and exact highest-point index per cell
    chm = np.full((ny, nx), -1.0, dtype=np.float32)
    cell_flat = gy * nx + gx
    order = np.argsort(agl[v_idx], kind="mergesort")  # ascending so last write is highest point
    sorted_cells = cell_flat[order]
    sorted_pts = v_idx[order]

    chm_flat = chm.ravel()
    best_pt_flat = np.full(ny * nx, -1, dtype=np.int32)
    chm_flat[sorted_cells] = agl[sorted_pts]
    best_pt_flat[sorted_cells] = sorted_pts
    chm = chm_flat.reshape(ny, nx)
    best_pt = best_pt_flat.reshape(ny, nx)

    # Pit-filling: replace small canopy gaps (<0) with local neighborhood max when surrounded by canopy
    empty = chm < 0.0
    chm_zero = np.where(empty, 0.0, chm)
    chm_filled = np.where(empty, gaussian_filter(chm_zero, sigma=1.0), chm_zero)
    chm_smooth = gaussian_filter(chm_filled, sigma=0.95).astype(np.float32)

    win = max(3, int(round(min_peak_distance_m / cell_size)) * 2 + 1)
    local_max = (chm_smooth == maximum_filter(chm_smooth, size=win)) & (chm_smooth >= min_tree_height)
    # Require real canopy points near the peak (not pure interpolation)
    py_arr, px_arr = np.nonzero(local_max)
    if len(px_arr) == 0:
        return (
            chm_smooth,
            (x0, y0),
            cell_size,
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    # Sort peaks by height descending and greedily enforce min_peak_distance_m in continuous XY
    peak_heights = chm_smooth[py_arr, px_arr]
    p_order = np.argsort(-peak_heights)
    peaks_xyz_list: List[np.ndarray] = []
    peak_idx_list: List[int] = []
    min_d2 = float(min_peak_distance_m**2)

    for k in p_order:
        cy, cx = int(py_arr[k]), int(px_arr[k])
        # Search 3x3 cell neighborhood for the true highest point in cloud.xyz
        y_lo, y_hi = max(0, cy - 1), min(ny, cy + 2)
        x_lo, x_hi = max(0, cx - 1), min(nx, cx + 2)
        patch_pts = best_pt[y_lo:y_hi, x_lo:x_hi].ravel()
        patch_pts = patch_pts[patch_pts >= 0]
        if len(patch_pts) == 0:
            continue
        top_pt = int(patch_pts[np.argmax(agl[patch_pts])])
        if agl[top_pt] < min_tree_height:
            continue
        p3 = xyz[top_pt]
        too_close = False
        for prev in peaks_xyz_list:
            dx = float(p3[0] - prev[0])
            dy = float(p3[1] - prev[1])
            if dx * dx + dy * dy < min_d2:
                too_close = True
                break
        if not too_close:
            peaks_xyz_list.append(p3.astype(np.float32))
            peak_idx_list.append(top_pt)

    if not peaks_xyz_list:
        return (
            chm_smooth,
            (x0, y0),
            cell_size,
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    return (
        chm_smooth,
        (x0, y0),
        cell_size,
        np.vstack(peaks_xyz_list).astype(np.float32),
        np.asarray(peak_idx_list, dtype=np.int32),
    )


def build_geometric_scene_cache(cloud: PointCloudData) -> SceneFeatureCache:
    """Fast (<0.4s) scene preprocessing: DTM/AGL + pit-filled CHM + treetop peak extraction."""
    dtm = build_dtm(cloud.xyz, cell_size=1.2)
    agl = dtm.agl.astype(np.float32)
    chm, origin_xy, cell_size, peaks_xyz, peak_indices = detect_chm_treetops(cloud.xyz, agl)
    return SceneFeatureCache(
        num_points=cloud.num_points,
        agl=agl,
        chm_grid=chm,
        chm_origin_xy=origin_xy,
        chm_cell_size=cell_size,
        chm_peaks_xyz=peaks_xyz,
        chm_peak_point_indices=peak_indices,
    )


def attach_deep_cache_from_npz(cache: SceneFeatureCache, npz_path: Path) -> SceneFeatureCache:
    """Populate a SceneFeatureCache with single-pass GPU voxel embeddings from `.npz`."""
    data = np.load(str(npz_path), allow_pickle=False)
    vox_xyz = np.asarray(data["vox_xyz"], dtype=np.float32)
    vox_inv = np.asarray(data["vox_inv"], dtype=np.int32)
    if len(vox_inv) != cache.num_points:
        raise ValueError(f"Scene cache point count mismatch: {len(vox_inv)} != {cache.num_points}")

    backbone_feat = np.asarray(data["backbone_feat"], dtype=np.float32)
    offsets = np.asarray(data["offsets"], dtype=np.float32)
    tree_prob = np.asarray(data["tree_prob"], dtype=np.float32)
    verticality = np.asarray(data["verticality"], dtype=np.float32)
    voxel_size = float(data["voxel_size"][0]) if "voxel_size" in data else 0.10
    enc_name = str(data["encoder_name"][0]) if "encoder_name" in data else "TreeLearn Sparse 3D U-Net (GPU)"

    cache.has_deep_features = True
    cache.encoder_name = enc_name
    cache.voxel_size = voxel_size
    cache.vox_xyz = vox_xyz
    cache.vox_inv = vox_inv
    cache.backbone_feat = backbone_feat
    cache.offsets = offsets
    cache.shifted_xyz = (vox_xyz + offsets).astype(np.float32)
    cache.tree_prob = tree_prob
    cache.verticality = verticality
    cache._vox_kdtree = cKDTree(vox_xyz)

    # Precompute canonical deep trunk-core prototypes once (~0.08s) in pure SciPy
    # This gives every tree voxel its competition-aware prototype in offset-shifted 3D space
    # without penalizing tall crowns along Z!
    from scipy.ndimage import label as _nd_label

    n_vox = len(vox_xyz)
    vox_proto = np.zeros(n_vox, dtype=np.int32)
    core_centers: List[np.ndarray] = []

    core_mask = (tree_prob >= 0.50) & (verticality >= 0.50) & (np.abs(offsets[:, 2]) <= 4.5)
    core_idx = np.flatnonzero(core_mask)
    if core_idx.size >= 25:
        cxy = cache.shifted_xyz[core_idx, :2]
        cell = 0.28
        cx0, cy0 = float(cxy[:, 0].min()), float(cxy[:, 1].min())
        gx = np.floor((cxy[:, 0] - cx0) / cell).astype(np.int32)
        gy = np.floor((cxy[:, 1] - cy0) / cell).astype(np.int32)
        nx = int(gx.max()) + 3
        ny = int(gy.max()) + 3
        occ = np.zeros((ny, nx), dtype=np.int32)
        np.add.at(occ, (gy + 1, gx + 1), 1)
        # Require dense trunk-core cells (>= 2 core voxels) to avoid bridging adjacent stems
        comp, n_comp = _nd_label(occ >= 2, structure=np.ones((3, 3), dtype=np.int8))
        raw_labels = comp[gy + 1, gx + 1]
        if n_comp > 0:
            counts = np.bincount(raw_labels, minlength=n_comp + 1)
            counts[0] = 0
            keep_ids = np.flatnonzero(counts >= 25)
            remap = np.zeros(n_comp + 1, dtype=np.int32)
            for new_id, old_id in enumerate(keep_ids, start=1):
                remap[old_id] = new_id
            mapped = remap[raw_labels]
            good = mapped > 0
            if np.any(good):
                vox_proto[core_idx[good]] = mapped[good]
                for pid in range(1, len(keep_ids) + 1):
                    core_centers.append(np.median(cxy[mapped == pid], axis=0).astype(np.float32))

                # Propagate trunk-core prototype IDs to all semantic tree voxels via NN in shifted_xyz
                # (matching TreeLearn's official NN propagation without chopping off tall 18m crowns!)
                labeled_idx = np.flatnonzero(vox_proto > 0)
                unlabeled_tree = np.flatnonzero((tree_prob >= 0.42) & (vox_proto == 0))
                if labeled_idx.size > 0 and unlabeled_tree.size > 0:
                    nn_kd = cKDTree(cache.shifted_xyz[labeled_idx])
                    _dists, nn = nn_kd.query(cache.shifted_xyz[unlabeled_tree], k=1, workers=-1)
                    # Guard only against wild horizontal leaps (> 10m XY from matched trunk core)
                    xy_dist = np.linalg.norm(
                        cache.vox_xyz[unlabeled_tree, :2] - cache.vox_xyz[labeled_idx[nn], :2],
                        axis=1,
                    )
                    valid_nn = xy_dist <= 10.0
                    vox_proto[unlabeled_tree[valid_nn]] = vox_proto[labeled_idx[nn[valid_nn]]]

    from .offset_vote import offset_vote_proposals

    cache.vote_proposals = offset_vote_proposals(cache)
    cache.vox_proto_id = vox_proto
    cache.core_centers_xy = (
        np.vstack(core_centers).astype(np.float32) if core_centers else np.zeros((0, 2), dtype=np.float32)
    )

    # Precompute robust predicted trunk centers for every CHM treetop peak
    if len(cache.chm_peaks_xyz) > 0:
        peak_centers = np.zeros((len(cache.chm_peaks_xyz), 2), dtype=np.float32)
        for i, p_xyz in enumerate(cache.chm_peaks_xyz):
            nbrs = cache._vox_kdtree.query_ball_point(p_xyz, r=0.85)
            if not nbrs:
                _, idx = cache._vox_kdtree.query(p_xyz, k=1)
                nbrs = [int(idx)]
            nbrs_arr = np.asarray(nbrs, dtype=np.int32)
            t_nbrs = nbrs_arr[tree_prob[nbrs_arr] >= 0.45]
            use = t_nbrs if len(t_nbrs) >= 3 else nbrs_arr
            peak_centers[i] = np.median(cache.shifted_xyz[use, :2], axis=0)
        cache.chm_peak_centers_xy = peak_centers
    else:
        cache.chm_peak_centers_xy = np.zeros((0, 2), dtype=np.float32)

    return cache


def encode_scene_with_local_treelearn(
    cloud: PointCloudData,
    base_cache: Optional[SceneFeatureCache] = None,
    tile_size_m: float = 28.0,
    voxel_size_m: float = 0.10,
    progress_cb: ProgressCallback = None,
    tls: bool = False,
) -> SceneFeatureCache:
    """Run single-pass Quadro P4000 TreeLearn GPU encoding to populate `SceneFeatureCache`."""
    if progress_cb:
        progress_cb(5, "构建地形高度 (AGL) 与 CHM 树顶先验...")
    cache = (
        base_cache
        if (base_cache is not None and base_cache.num_points == cloud.num_points)
        else build_geometric_scene_cache(cloud)
    )

    detected = detect_local_treelearn_command(tls=tls)
    if detected is None:
        raise RuntimeError(
            "未检测到本地 TreeLearn GPU 编码器环境（.venv_treelearn + treelearn_infer_laz.py + 权重 .pth）。"
        )

    # Parse python exe, script, and weights path from detected command template
    import shlex

    cmd_template, cwd = detected
    tokens = shlex.split(cmd_template, posix=False)
    tokens = [t.strip('"') for t in tokens]
    py_exe = tokens[0]
    script_path = tokens[1]
    weights_path = ""
    for i, tok in enumerate(tokens):
        if tok == "--weights" and i + 1 < len(tokens):
            weights_path = tokens[i + 1]
            break
    if not weights_path:
        raise RuntimeError("TreeLearn 命令模板中缺少 --weights 路径。")

    with tempfile.TemporaryDirectory(prefix="psam_scene_") as td:
        td_path = Path(td)
        in_npy = td_path / "scene_xyz.npy"
        out_npz = td_path / "scene_cache.npz"
        params_json = td_path / "params.json"

        if progress_cb:
            progress_cb(15, "写入临时坐标缓存并启动 GPU 单次场景编码...")
        np.save(str(in_npy), cloud.xyz.astype(np.float32))
        params_json.write_text(
            json.dumps({"tile_size_m": tile_size_m, "voxel_size_m": voxel_size_m}),
            encoding="utf-8",
        )

        cmd = [
            py_exe,
            script_path,
            "--input",
            str(in_npy),
            "--encode-cache",
            str(out_npz),
            "--weights",
            weights_path,
            "--params",
            str(params_json),
        ]
        if progress_cb:
            progress_cb(30, "GPU 正在编码全场景三维特征…")

        proc = subprocess.run(
            cmd,
            cwd=cwd or None,
            capture_output=True,
            text=True,
            timeout=1800,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-900:]
            raise RuntimeError(f"TreeLearn 场景 GPU 编码失败（退出码 {proc.returncode}）：\n{err}")
        if not out_npz.exists():
            raise RuntimeError("GPU 场景编码器未生成预期的特征缓存文件 (.npz)。")

        if progress_cb:
            progress_cb(90, "加载 32D 深度体素特征并关联 CHM 树顶中心...")
        attach_deep_cache_from_npz(cache, out_npz)

    if progress_cb:
        progress_cb(
            100,
            f"场景编码完成：{len(cache.vox_xyz):,} 体素 + {len(cache.chm_peaks_xyz)} 个 CHM 树顶已缓存（后续点击毫秒级响应）",
        )
    return cache


class SelectAnyTreeEngine:
    """Interactive promptable single-tree segmentation engine following SelectAnyTree (arXiv:2606.27491)."""

    def __init__(self, cloud: PointCloudData, cache: Optional[SceneFeatureCache] = None) -> None:
        self.cloud = cloud
        self.cache = cache if cache is not None else build_geometric_scene_cache(cloud)
        self._geom_segmenter = ClickSegmenter(cloud)

    def set_cache(self, cache: SceneFeatureCache) -> None:
        self.cache = cache

    def pair_click_with_chm_treetop(
        self,
        click_xyz: np.ndarray,
        max_xy_radius: float = 4.5,
    ) -> Tuple[Optional[np.ndarray], int]:
        """Pair a user click with its matching CHM treetop prior (SelectAnyTree §3.3).

        Returns:
            (peak_xyz, peak_idx) or (None, -1) if no suitable CHM treetop matches.
        """
        peaks = self.cache.chm_peaks_xyz
        if len(peaks) == 0:
            return None, -1

        p = np.asarray(click_xyz, dtype=np.float32)

        # Case 1: Deep GPU cache available -> match in offset-shifted trunk-center space!
        if self.cache.has_deep_features and self.cache.chm_peak_centers_xy is not None:
            kd = self.cache.get_vox_kdtree()
            assert kd is not None and self.cache.shifted_xyz is not None and self.cache.tree_prob is not None
            nbrs = kd.query_ball_point(p, r=0.55)
            if not nbrs:
                _, idx = kd.query(p, k=min(8, len(self.cache.vox_xyz)))
                nbrs = np.atleast_1d(idx).tolist()
            nbrs_arr = np.asarray(nbrs, dtype=np.int32)
            t_nbrs = nbrs_arr[self.cache.tree_prob[nbrs_arr] >= 0.40]
            use = t_nbrs if len(t_nbrs) >= 2 else nbrs_arr
            click_center_xy = np.median(self.cache.shifted_xyz[use, :2], axis=0)

            d_center = np.linalg.norm(self.cache.chm_peak_centers_xy - click_center_xy[None, :], axis=1)
            d_xy = np.linalg.norm(peaks[:, :2] - p[None, :2], axis=1)
            # Combine predicted trunk-center match (primary) with plausible horizontal crown span
            score = d_center + 0.12 * d_xy
            valid = (d_center <= 2.8) & (d_xy <= max(max_xy_radius, 6.5)) & (peaks[:, 2] >= p[2] - 1.5)
            if np.any(valid):
                cand = np.flatnonzero(valid)
                best = int(cand[np.argmin(score[cand])])
                return peaks[best].copy(), best

        # Case 2: Geometric-only mode -> match nearest CHM treetop connected along canopy ridge
        d_xy = np.linalg.norm(peaks[:, :2] - p[None, :2], axis=1)
        valid = (d_xy <= max_xy_radius) & (peaks[:, 2] >= p[2] - 1.2)
        if not np.any(valid):
            return None, -1

        chm = self.cache.chm_grid
        x0, y0 = self.cache.chm_origin_xy
        cs = self.cache.chm_cell_size
        ny, nx = chm.shape

        cand_indices = np.flatnonzero(valid)
        best_idx = -1
        best_cost = 1e9
        for ci in cand_indices:
            pk = peaks[ci]
            dist = float(d_xy[ci])
            # Sample 8 points along XY segment from click to treetop to penalize crossing a canopy valley
            ts = np.linspace(0.15, 0.85, 8)
            sx = p[0] + ts * (pk[0] - p[0])
            sy = p[1] + ts * (pk[1] - p[1])
            gx = np.clip(np.floor((sx - x0) / cs).astype(np.int32), 0, nx - 1)
            gy = np.clip(np.floor((sy - y0) / cs).astype(np.int32), 0, ny - 1)
            ridge_min = float(chm[gy, gx].min())
            valley_pen = 0.0 if ridge_min >= 1.2 else 3.0 * (1.2 - ridge_min)
            cost = dist + valley_pen
            if cost < best_cost:
                best_cost = cost
                best_idx = int(ci)

        if best_idx >= 0 and best_cost <= max_xy_radius + 1.2:
            return peaks[best_idx].copy(), best_idx
        return None, -1

    def _query_from_point(self, point_xyz: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        """Convert a 3D click into (shifted_center_xy, shifted_center_z, L2-normed 32D feature)."""
        kd = self.cache.get_vox_kdtree()
        assert (
            kd is not None
            and self.cache.vox_xyz is not None
            and self.cache.shifted_xyz is not None
            and self.cache.backbone_feat is not None
            and self.cache.tree_prob is not None
        )
        nbrs = kd.query_ball_point(point_xyz, r=0.45)
        if len(nbrs) < 3:
            k = min(12, len(self.cache.vox_xyz))
            _, idx = kd.query(point_xyz, k=k)
            nbrs = np.atleast_1d(idx).tolist()
        nbrs_arr = np.asarray(nbrs, dtype=np.int32)
        t_nbrs = nbrs_arr[self.cache.tree_prob[nbrs_arr] >= 0.42]
        use = t_nbrs if len(t_nbrs) >= 2 else nbrs_arr

        c_xy = np.median(self.cache.shifted_xyz[use, :2], axis=0).astype(np.float32)
        c_z = float(np.median(self.cache.shifted_xyz[use, 2]))
        feat = self.cache.backbone_feat[use].mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        if norm > 1e-6:
            feat /= norm
        return c_xy, c_z, feat

    @staticmethod
    def _keep_connected_voxels(
        vox_xyz: np.ndarray,
        mask_vox: np.ndarray,
        seed_points: List[np.ndarray],
        grid_step: float = 0.65,
    ) -> np.ndarray:
        """Keep only 3D connected voxel clusters (26-connected at `grid_step`) touching any positive seed."""
        active = np.flatnonzero(mask_vox)
        if active.size == 0 or not seed_points:
            return mask_vox

        pts = vox_xyz[active]
        p_min = pts.min(axis=0)
        q = np.floor((pts - p_min) / grid_step).astype(np.int32)

        # Map 3D grid cells to list of active indices using compact dictionary BFS
        cell_to_pts: dict[tuple[int, int, int], list[int]] = {}
        for local_i, (gx, gy, gz) in enumerate(q):
            key = (int(gx), int(gy), int(gz))
            cell_to_pts.setdefault(key, []).append(local_i)

        # Find seed cells nearest to each positive seed point
        seed_cells: set[tuple[int, int, int]] = set()
        for sp in seed_points:
            sq = np.floor((np.asarray(sp, dtype=np.float32) - p_min) / grid_step).astype(np.int32)
            skey = (int(sq[0]), int(sq[1]), int(sq[2]))
            if skey in cell_to_pts:
                seed_cells.add(skey)
            else:
                # Fallback to nearest active voxel within 1.5m
                d2 = np.sum((pts - sp[None, :]) ** 2, axis=1)
                j = int(np.argmin(d2))
                if d2[j] <= 2.25:
                    seed_cells.add((int(q[j, 0]), int(q[j, 1]), int(q[j, 2])))

        if not seed_cells:
            return mask_vox

        # 26-neighbor BFS over occupied coarse cells
        visited = set(seed_cells)
        queue = list(seed_cells)
        offsets_26 = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]
        while queue:
            cx, cy, cz = queue.pop()
            for dx, dy, dz in offsets_26:
                nk = (cx + dx, cy + dy, cz + dz)
                if nk in cell_to_pts and nk not in visited:
                    visited.add(nk)
                    queue.append(nk)

        keep = np.zeros_like(mask_vox)
        for key in visited:
            for local_i in cell_to_pts[key]:
                keep[active[local_i]] = True
        return keep

    def predict_mask(
        self,
        positive_clicks: List[np.ndarray],
        negative_clicks: Optional[List[np.ndarray]] = None,
        use_chm_prior: bool = True,
        prev_mask: Optional[np.ndarray] = None,
        protected_mask: Optional[np.ndarray] = None,
        params: Optional[ClickSegmentParams] = None,
        iteration: int = 1,
        primary_index: Optional[int] = None,
    ) -> SelectAnyTreeResult:
        """Predict or iteratively refine a single-tree 3D instance mask from clicks (<100ms when cached)."""
        t0 = time.perf_counter()
        neg_list = list(negative_clicks or [])
        cfg = params or ClickSegmentParams()
        n = self.cloud.num_points
        prot = protected_mask if protected_mask is not None else np.zeros(n, dtype=bool)

        if not positive_clicks:
            return SelectAnyTreeResult(
                mask=np.zeros(n, dtype=bool),
                paired_chm_peak_xyz=None,
                paired_chm_peak_index=-1,
                iteration=iteration,
                elapsed_ms=0.0,
                used_deep_cache=self.cache.has_deep_features,
                confidence_mean=0.0,
                message="无正提示点",
            )

        # Step 1: CHM Treetop Prior Auto-Pairing on the primary click (for tree/auto mode)
        paired_peak: Optional[np.ndarray] = None
        paired_peak_idx = -1
        if use_chm_prior and cfg.mode != "general":
            paired_peak, paired_peak_idx = self.pair_click_with_chm_treetop(positive_clicks[0])

        # Step 2: If deep GPU scene cache is loaded AND mode is forest/auto -> fast voxel query decoder!
        if self.cache.has_deep_features and cfg.mode != "general":
            mask, conf_mean = self._decode_with_deep_cache(
                positive_clicks=positive_clicks,
                negative_clicks=neg_list,
                paired_chm_peak=paired_peak,
                prev_mask=prev_mask,
                protected_mask=prot,
                sensitivity_m=cfg.connect_radius_m,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            peak_tag = " + ★CHM树顶先验" if paired_peak is not None else ""
            msg = (
                f"TreeLearn 特征 轮次 #{iteration} | "
                f"+{len(positive_clicks)} 正点 / -{len(neg_list)} 负点{peak_tag} | "
                f"{int(mask.sum()):,} 点 | {dt_ms:.0f} ms"
            )
            return SelectAnyTreeResult(
                mask=mask,
                paired_chm_peak_xyz=paired_peak,
                paired_chm_peak_index=paired_peak_idx,
                iteration=iteration,
                elapsed_ms=dt_ms,
                used_deep_cache=True,
                confidence_mean=conf_mean,
                message=msg,
            )

        # Step 3: Fast geometric + CHM treetop fallback (before GPU encoding or in General mode)
        # Map 3D clicks to nearest point indices in cloud.xyz for ClickSegmenter
        # Direct UI picks already carry an exact working point index. Avoid
        # building a full-scene tree and losing identity at coincident returns.
        eff_pos_idx = [
            int(primary_index)
            if j == 0 and primary_index is not None
            else int(self._geom_segmenter.kdtree.query(p, k=1)[1])
            for j, p in enumerate(positive_clicks)
        ]
        eff_neg_idx = [int(self._geom_segmenter.kdtree.query(p, k=1)[1]) for p in neg_list]
        peak_index = None
        if paired_peak is not None and paired_peak_idx >= 0:
            pk = int(self.cache.chm_peak_point_indices[paired_peak_idx])
            if not prot[pk]:
                peak_index = pk
            else:
                paired_peak, paired_peak_idx = None, -1

        res = self._geom_segmenter.segment_from_clicks(
            eff_pos_idx,
            eff_neg_idx,
            params=cfg,
            protected_mask=prot,
            treetop_index=peak_index,
        )
        mask = np.zeros(n, dtype=bool)
        if res.point_indices.size > 0:
            mask[res.point_indices] = True
        mask &= ~prot
        if peak_index is not None and not mask[peak_index]:
            paired_peak, paired_peak_idx = None, -1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        peak_tag = " + ★CHM树顶先验" if paired_peak is not None else ""
        msg = (
            f"局部连通 轮次 #{iteration} | "
            f"+{len(positive_clicks)} 正点 / -{len(neg_list)} 负点{peak_tag} | "
            f"{int(mask.sum()):,} 点 | {dt_ms:.0f} ms"
        )
        return SelectAnyTreeResult(
            mask=mask,
            paired_chm_peak_xyz=paired_peak,
            paired_chm_peak_index=paired_peak_idx,
            iteration=iteration,
            elapsed_ms=dt_ms,
            used_deep_cache=False,
            confidence_mean=0.80 if mask.any() else 0.0,
            message=msg,
        )

    def _proto_from_point(self, point_xyz: np.ndarray) -> int:
        """Majority-vote canonical trunk-core prototype ID around a 3D click (0 if none)."""
        if self.cache.vox_proto_id is None:
            return 0
        kd = self.cache.get_vox_kdtree()
        assert kd is not None and self.cache.vox_xyz is not None
        nbrs = kd.query_ball_point(point_xyz, r=0.60)
        if not nbrs:
            _, idx = kd.query(point_xyz, k=min(8, len(self.cache.vox_xyz)))
            nbrs = np.atleast_1d(idx).tolist()
        pids = self.cache.vox_proto_id[np.asarray(nbrs, dtype=np.int32)]
        pids = pids[pids > 0]
        if pids.size == 0:
            return 0
        vals, cnts = np.unique(pids, return_counts=True)
        return int(vals[np.argmax(cnts)])

    def _decode_with_deep_cache(
        self,
        positive_clicks: List[np.ndarray],
        negative_clicks: List[np.ndarray],
        paired_chm_peak: Optional[np.ndarray],
        prev_mask: Optional[np.ndarray],
        protected_mask: np.ndarray,
        sensitivity_m: float = 0.55,
    ) -> Tuple[np.ndarray, float]:
        """Sub-100ms prototype-competitive click-to-query decoder over cached 32D Sparse U-Net features."""
        assert (
            self.cache.vox_xyz is not None
            and self.cache.vox_inv is not None
            and self.cache.shifted_xyz is not None
            and self.cache.backbone_feat is not None
            and self.cache.tree_prob is not None
        )
        vox_xyz = self.cache.vox_xyz
        shifted_xyz = self.cache.shifted_xyz
        feats = self.cache.backbone_feat
        tree_prob = self.cache.tree_prob
        vox_proto = self.cache.vox_proto_id
        n_vox = len(vox_xyz)

        # Sensitivity scale: default slider 0.55m -> 1.0x
        sens_scale = float(np.clip(sensitivity_m / 0.55, 0.55, 1.85))
        sigma_off_xy = 0.90 * sens_scale

        # Build positive queries (user clicks + optional auto-paired CHM treetop)
        pos_queries: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        pos_protos: set[int] = set()
        for p in positive_clicks:
            p3 = np.asarray(p, dtype=np.float32)
            c_xy, _c_z, qf = self._query_from_point(p3)
            pos_queries.append((c_xy, qf, p3, 1.0))
            pid = self._proto_from_point(p3)
            if pid > 0:
                pos_protos.add(pid)

        if paired_chm_peak is not None:
            pk = np.asarray(paired_chm_peak, dtype=np.float32)
            pk_xy, _pk_z, pk_f = self._query_from_point(pk)
            primary_xy = pos_queries[0][0]
            pk_pid = self._proto_from_point(pk)
            if float(np.linalg.norm(pk_xy - primary_xy)) <= 2.4 or (pk_pid > 0 and pk_pid in pos_protos):
                pos_queries.append((pk_xy, pk_f, pk, 0.85))
                if not pos_protos and pk_pid > 0:
                    pos_protos.add(pk_pid)

        # Vectorized positive affinity over all M voxels (2D XY offset space: no Z cutoff on tall crowns!)
        pos_score = np.zeros(n_vox, dtype=np.float32)
        min_pos_xyz_d2 = np.full(n_vox, 1e9, dtype=np.float32)
        sh_xy = shifted_xyz[:, :2]
        inv_2s_xy = 0.5 / (sigma_off_xy * sigma_off_xy)

        for c_xy, qf, p3, w in pos_queries:
            dxy2 = np.sum((sh_xy - c_xy[None, :]) ** 2, axis=1)
            off_aff = np.exp(-(dxy2 * inv_2s_xy))
            cos_sim = np.clip(feats @ qf, 0.0, 1.0)
            p_d2 = np.sum((vox_xyz - p3[None, :]) ** 2, axis=1)
            min_pos_xyz_d2 = np.minimum(min_pos_xyz_d2, p_d2)
            local_rescue = np.exp(-0.5 * p_d2 / ((1.10 * sens_scale) ** 2))
            q_score = w * (0.55 * off_aff * (0.85 + 0.20 * cos_sim) + 0.55 * local_rescue)
            pos_score = np.maximum(pos_score, q_score)

        # Prototype-competitive prior: unites full trunk + 18m crown belonging to clicked tree core,
        # while suppressing competing neighboring tree cores!
        if vox_proto is not None and pos_protos:
            in_target_proto = np.isin(vox_proto, list(pos_protos))
            other_proto = (vox_proto > 0) & (~in_target_proto)
            pos_score = np.where(in_target_proto, np.maximum(pos_score, 0.72), pos_score)
            # Competing tree core suppression (unless user explicitly clicked directly onto it!)
            pos_score = np.where(other_proto & (min_pos_xyz_d2 > 0.90 * 0.90), pos_score * 0.35, pos_score)

        # Vectorized negative repulsion (carves out neighboring tree prototype OR local 3D neighborhood)
        neg_score = np.zeros(n_vox, dtype=np.float32)
        for n_pt in negative_clicks:
            n3 = np.asarray(n_pt, dtype=np.float32)
            n_xy, _n_z, nf = self._query_from_point(n3)
            n_pid = self._proto_from_point(n3)
            min_pos_center_dist = min(float(np.linalg.norm(n_xy - q[0])) for q in pos_queries)
            n_d2 = np.sum((vox_xyz - n3[None, :]) ** 2, axis=1)
            n_cos = np.clip(feats @ nf, 0.0, 1.0)
            local_cut = np.exp(-0.5 * n_d2 / (1.25 * 1.25)) * (0.75 + 0.30 * n_cos)

            if n_pid > 0 and n_pid not in pos_protos:
                # Carve out entire neighboring tree prototype cleanly!
                cur_neg = np.where(vox_proto == n_pid, 1.0, local_cut).astype(np.float32)
            elif min_pos_center_dist > 1.1:
                ndxy2 = np.sum((sh_xy - n_xy[None, :]) ** 2, axis=1)
                n_off_aff = np.exp(-(ndxy2 / (2.0 * 1.05 * 1.05)))
                cur_neg = np.maximum(n_off_aff * (0.85 + 0.15 * n_cos), local_cut)
            else:
                cur_neg = local_cut
            neg_score = np.maximum(neg_score, cur_neg)

        net_score = pos_score - 1.20 * neg_score

        # Iterative Mask Feedback (SelectAnyTree §3.2): softly condition on prior iteration mask
        if prev_mask is not None and len(prev_mask) == len(self.cache.vox_inv) and np.any(prev_mask):
            prev_vox = np.zeros(n_vox, dtype=bool)
            prev_vox[self.cache.vox_inv[prev_mask]] = True
            net_score = net_score + np.where(prev_vox & (neg_score < 0.25), 0.14, 0.0).astype(np.float32)

        # Tree probability gate (allows local manual rescue near a positive click even on low-prob points)
        tree_gate = (tree_prob >= 0.42) | (min_pos_xyz_d2 <= 0.75 * 0.75)
        mask_vox = tree_gate & (net_score >= 0.46)

        # Exclude voxels fully occupied by protected (already confirmed) instances
        if np.any(protected_mask):
            prot_vox = np.zeros(n_vox, dtype=bool)
            unprot_vox = np.zeros(n_vox, dtype=bool)
            prot_vox[self.cache.vox_inv[protected_mask]] = True
            unprot_vox[self.cache.vox_inv[~protected_mask]] = True
            fully_prot_vox = prot_vox & (~unprot_vox)
            mask_vox &= ~fully_prot_vox

        # Connected-component pruning anchored at user positive clicks (+ paired CHM peak)
        seeds = [np.asarray(p, dtype=np.float32) for p in positive_clicks]
        if paired_chm_peak is not None:
            seeds.append(np.asarray(paired_chm_peak, dtype=np.float32))
        mask_vox = self._keep_connected_voxels(vox_xyz, mask_vox, seeds, grid_step=1.15)

        # Map voxel mask back to all N original points & enforce strict protected_mask
        mask_pts = mask_vox[self.cache.vox_inv] & (~protected_mask)
        conf_mean = float(tree_prob[mask_vox].mean()) if np.any(mask_vox) else 0.0
        return mask_pts, conf_mean


class PromptableServerSession:
    """Drop-in persistent JSON-lines IPC client for future official SelectAnyTree 19.4M weights.

    Protocol (one JSON object per line on stdin/stdout):
      -> {"op": "encode_scene", "xyz_npy": "/path/to/xyz.npy", "chm_peaks": [[x,y,z], ...]}
      <- {"ok": true, "num_voxels": 93176, "elapsed_ms": 1420.5}
      -> {"op": "predict", "pos_clicks": [[x,y,z]], "neg_clicks": [], "prev_mask_npy": "..."}
      <- {"ok": true, "mask_npy": "/path/to/mask.npy", "elapsed_ms": 35.2}
      -> {"op": "close"}
    """

    def __init__(self, command: List[str], cwd: Optional[str] = None) -> None:
        self._command = command
        self._cwd = cwd
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            self._command,
            cwd=self._cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def send_request(self, payload: dict) -> dict:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("SelectAnyTree 常驻推理进程未启动或已退出。")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = (self._proc.stderr.read() if self._proc.stderr else "").strip()[-500:]
            raise RuntimeError(f"SelectAnyTree 常驻进程未返回响应：{err}")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(str(resp.get("error", "SelectAnyTree 预测失败")))
        return resp

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(json.dumps({"op": "close"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
        self._proc = None
