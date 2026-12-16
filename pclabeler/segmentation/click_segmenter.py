"""Interactive Click-to-Segment 3D engine (like X-AnyLabeling / SAM for 3D Point Clouds).

Features:
- Click ANY part of a tree (trunk OR crown) or ANY 3D object (vehicle, building, pole, shrub, etc.)
  to immediately segment that whole object into a highlighted preview.
- Supports three interactive modes:
  * `auto`    : Automatically picks Tree mode when clicking tall vertical tree-like structures,
                or Universal Object mode for general 3D objects.
  * `tree`    : Dedicated single-tree click segmenter (trunk-click & crown-click downward trace,
                neighbor-trunk boundary awareness, height-adaptive crown envelope).
  * `general` : Universal 3D object region-growing segmenter (works on any non-ground object).
- Supports interactive multi-point refinement prompts:
  * Positive prompts (Left-click / Shift+Left-click): add regions / bridge scan gaps.
  * Negative prompts (Alt+Left-click): carve away over-segmented neighbors or background.
- Strictly protects already-labeled points (`protected_mask`) so existing annotations are never stolen (§6.3).
- Also provides `split_instance_points` for splitting an instance into two (§6.3).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.dtm import build_dtm


@dataclass
class ClickSegmentParams:
    mode: str = "auto"  # "auto" | "tree" | "general"
    ground_threshold_m: float = 0.35
    # Sensitivity / connectivity radius (higher = more inclusive, lower = tighter)
    connect_radius_m: float = 0.55
    max_object_radius_m: float = 8.0
    crown_base_radius_m: float = 1.8
    crown_radius_per_height: float = 0.24
    neighbor_trunk_nms_m: float = 1.4
    min_points: int = 8


@dataclass
class ClickSegmentResult:
    point_indices: np.ndarray  # (K,) int32 indices into cloud.xyz
    mode_used: str  # "tree" or "general"
    anchor_xyz: np.ndarray  # (3,) float32 local coords
    message: str


class ClickSegmenter:
    """Stateful spatial-indexed interactive click segmenter bound to a PointCloudData."""

    def __init__(self, cloud: PointCloudData) -> None:
        self.cloud = cloud
        self._kdtree: Optional[cKDTree] = None
        self._agl: Optional[np.ndarray] = None
        self._ensure_ready()

    def _ensure_ready(self) -> None:
        n = self.cloud.num_points
        if n == 0:
            self._kdtree = None
            self._agl = np.zeros(0, dtype=np.float32)
            return
        if self.cloud.ground_z is None or self.cloud.ground_z.size != n:
            dtm = build_dtm(self.cloud.xyz, cell_size=1.5)
            self.cloud.ground_z = dtm.ground_z
        self._agl = (self.cloud.xyz[:, 2] - self.cloud.ground_z).astype(np.float32)

    @property
    def kdtree(self) -> cKDTree:
        if self._kdtree is None:
            self._kdtree = cKDTree(self.cloud.xyz)
        return self._kdtree

    @property
    def agl(self) -> np.ndarray:
        assert self._agl is not None
        return self._agl

    def segment_from_clicks(
        self,
        positive_indices: Sequence[int],
        negative_indices: Sequence[int] = (),
        params: Optional[ClickSegmentParams] = None,
        protected_mask: Optional[np.ndarray] = None,
        treetop_index: Optional[int] = None,
    ) -> ClickSegmentResult:
        """Segment one 3D object from positive (and optional negative) clicked point indices."""
        cfg = params or ClickSegmentParams()
        n = self.cloud.num_points
        if n == 0 or not positive_indices:
            return ClickSegmentResult(np.zeros(0, dtype=np.int32), cfg.mode, np.zeros(3, dtype=np.float32), "无有效点击点")

        pos_idx = [int(i) for i in positive_indices if 0 <= int(i) < n]
        neg_idx = [int(i) for i in negative_indices if 0 <= int(i) < n]
        if not pos_idx:
            return ClickSegmentResult(np.zeros(0, dtype=np.int32), cfg.mode, np.zeros(3, dtype=np.float32), "点击索引越界")

        # Protected mask: never steal already-labeled points (§6.3)
        if protected_mask is None:
            prot = self.cloud.instance_id > 0
        else:
            prot = protected_mask

        outlier = self.cloud.outlier_mask if self.cloud.outlier_mask is not None else np.zeros(n, dtype=bool)
        allowed = (~prot) & (~outlier)

        primary = pos_idx[0]
        anchor = self.cloud.xyz[primary].copy()
        mode = cfg.mode.lower()
        if mode == "auto":
            mode = self._infer_mode(primary, allowed, cfg)

        if mode == "tree":
            sel_idx = self._segment_tree_click(pos_idx, neg_idx, allowed, cfg, treetop_index)
            # If tree mode found very few points (e.g. user clicked a non-tree object), fall back to general
            if len(sel_idx) < max(cfg.min_points, 12):
                gen_idx = self._segment_general_click(pos_idx, neg_idx, allowed, cfg)
                if len(gen_idx) > len(sel_idx):
                    sel_idx = gen_idx
                    mode = "general"
        else:
            sel_idx = self._segment_general_click(pos_idx, neg_idx, allowed, cfg)

        # Final protection guarantee
        if sel_idx.size > 0:
            sel_idx = sel_idx[allowed[sel_idx]]

        mode_label = "树木单棵分割" if mode == "tree" else "通用物体分割"
        msg = f"{mode_label}预览：选中 {len(sel_idx):,} 点（Enter 确认 / Esc 取消）"
        return ClickSegmentResult(sel_idx.astype(np.int32), mode, anchor, msg)

    def _infer_mode(self, seed_idx: int, allowed: np.ndarray, cfg: ClickSegmentParams) -> str:
        """Heuristically decide whether the clicked structure looks like a tree or general object."""
        xyz = self.cloud.xyz
        agl = self.agl
        seed = xyz[seed_idx]
        seed_agl = float(agl[seed_idx])

        # Extract a local vertical cylinder (radius 2.2m) around clicked XY
        dx = xyz[:, 0] - seed[0]
        dy = xyz[:, 1] - seed[1]
        in_cyl = allowed & ((dx * dx + dy * dy) <= 2.2 * 2.2) & (agl >= cfg.ground_threshold_m)
        if not np.any(in_cyl):
            return "general"

        cyl_agl = agl[in_cyl]
        max_h = float(np.percentile(cyl_agl, 99.0)) if cyl_agl.size > 20 else float(cyl_agl.max())
        has_trunk_band = int(np.sum((cyl_agl >= 0.4) & (cyl_agl <= 2.5))) >= 10
        has_upper_canopy = int(np.sum(cyl_agl >= 3.0)) >= 15

        if max_h >= 3.2 and (has_trunk_band or (seed_agl >= 3.0 and has_upper_canopy)):
            return "tree"
        return "general"

    def _find_local_trunk_centers(
        self,
        center_xy: np.ndarray,
        search_r: float,
        allowed: np.ndarray,
        cfg: ClickSegmentParams,
    ) -> np.ndarray:
        """Find trunk centers in 0.4–2.6m AGL within `search_r` of `center_xy`."""
        xyz = self.cloud.xyz
        agl = self.agl
        dx = xyz[:, 0] - center_xy[0]
        dy = xyz[:, 1] - center_xy[1]
        d2 = dx * dx + dy * dy
        mask = (
            allowed
            & (d2 <= search_r * search_r)
            & (agl >= 0.4)
            & (agl <= 2.6)
        )
        pts = xyz[mask]
        p_agl = agl[mask]
        if len(pts) < 6:
            return np.zeros((0, 2), dtype=np.float32)

        cs = 0.25
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        nx = max(1, int(np.floor((float(pts[:, 0].max()) - x0) / cs)) + 1)
        ny = max(1, int(np.floor((float(pts[:, 1].max()) - y0) / cs)) + 1)
        ix = np.clip(((pts[:, 0] - x0) / cs).astype(np.int32), 0, nx - 1)
        iy = np.clip(((pts[:, 1] - y0) / cs).astype(np.int32), 0, ny - 1)
        cid = iy * nx + ix

        counts = np.bincount(cid, minlength=nx * ny)
        # Vertical occupancy across 0.35m slices
        n_sl = 6
        iz = np.clip(((p_agl - 0.4) / 2.2 * n_sl).astype(np.int32), 0, n_sl - 1)
        sl = np.zeros((n_sl, nx * ny), dtype=np.uint8)
        sl[iz, cid] = 1
        occ = sl.sum(axis=0)
        score = np.where((occ >= 2) & (counts >= 3), occ * np.log1p(counts), 0.0)

        active = np.flatnonzero(score > 0.0)
        if active.size == 0:
            return np.zeros((0, 2), dtype=np.float32)

        order = active[np.argsort(-score[active])]
        nms_r2 = float(cfg.neighbor_trunk_nms_m) ** 2
        trunks: List[np.ndarray] = []
        pts_xy = pts[:, :2]
        tree_t = cKDTree(pts_xy)

        for c in order:
            cy_i, cx_i = divmod(int(c), nx)
            cand = np.array([x0 + (cx_i + 0.5) * cs, y0 + (cy_i + 0.5) * cs], dtype=np.float32)
            if any(float(np.sum((t - cand) ** 2)) < nms_r2 for t in trunks):
                continue
            nbrs = tree_t.query_ball_point(cand, r=0.45)
            if len(nbrs) >= 4:
                refined = np.median(pts_xy[nbrs], axis=0).astype(np.float32)
                if not any(float(np.sum((t - refined) ** 2)) < nms_r2 for t in trunks):
                    trunks.append(refined)

        return np.asarray(trunks, dtype=np.float32) if trunks else np.zeros((0, 2), dtype=np.float32)

    def _segment_tree_click(
        self,
        pos_idx: List[int],
        neg_idx: List[int],
        allowed: np.ndarray,
        cfg: ClickSegmentParams,
        treetop_index: Optional[int] = None,
    ) -> np.ndarray:
        """Segment a single tree whether the user clicked its trunk or its crown."""
        xyz = self.cloud.xyz
        agl = self.agl

        primary = pos_idx[0]
        seed = xyz[primary]
        seed_agl = float(agl[primary])

        # Search for nearby trunks around the clicked point
        # If clicked high in the crown, search wider horizontally to find the supporting trunk
        search_r = max(6.5, min(14.0, 4.5 + 0.35 * max(0.0, seed_agl)))
        trunks = self._find_local_trunk_centers(seed[:2], search_r=search_r, allowed=allowed, cfg=cfg)

        if len(trunks) > 0:
            d_trunks = np.hypot(trunks[:, 0] - seed[0], trunks[:, 1] - seed[1])
            best_i = int(np.argmin(d_trunks))
            # If user clicked trunk or within plausible crown radius of best trunk, lock onto that trunk
            max_link_r = 2.0 if seed_agl < 3.0 else max(3.5, min(6.0, 1.5 + 0.25 * seed_agl))
            if float(d_trunks[best_i]) <= max_link_r:
                target_trunk = trunks[best_i]
                other_trunks = np.delete(trunks, best_i, axis=0)
            else:
                target_trunk = seed[:2].astype(np.float32)
                other_trunks = trunks
        else:
            target_trunk = seed[:2].astype(np.float32)
            other_trunks = np.zeros((0, 2), dtype=np.float32)

        # Estimate height of this tree within 2.0m of target_trunk
        dx_t = xyz[:, 0] - target_trunk[0]
        dy_t = xyz[:, 1] - target_trunk[1]
        d_xy = np.hypot(dx_t, dy_t)

        core_mask = allowed & (agl >= cfg.ground_threshold_m) & (d_xy <= 2.2)
        if not np.any(core_mask):
            est_h = max(seed_agl, 4.0)
        else:
            est_h = max(seed_agl, float(np.percentile(agl[core_mask], 99.0)))

        # Adaptive crown radius scales with estimated tree height & user connect_radius sensitivity
        sens_scale = float(np.clip(cfg.connect_radius_m / 0.55, 0.55, 1.8))
        crown_r = float(
            np.clip(
                (cfg.crown_base_radius_m + cfg.crown_radius_per_height * est_h) * sens_scale,
                1.5,
                cfg.max_object_radius_m,
            )
        )

        # Candidate points in cylinder around target trunk
        cand_mask = allowed & (agl >= cfg.ground_threshold_m) & (d_xy <= crown_r)
        # Tighter radius in lower trunk band (< 2.2m AGL) to avoid picking up neighboring shrubs
        cand_mask &= (agl >= 2.2) | (d_xy <= min(1.4 * sens_scale, crown_r))

        cand_idx = np.flatnonzero(cand_mask)
        if cand_idx.size == 0:
            return np.zeros(0, dtype=np.int32)

        cand_xyz = xyz[cand_idx]
        cand_d_target = d_xy[cand_idx]

        # Enforce Voronoi competition against neighboring trunks (prevents bleeding into adjacent trees)
        keep = np.ones(len(cand_idx), dtype=bool)
        if len(other_trunks) > 0:
            other_tree = cKDTree(other_trunks)
            d_other, _ = other_tree.query(cand_xyz[:, :2], k=1)
            # Keep points closer to target trunk (with tiny bias if user added extra positive clicks there)
            keep &= cand_d_target <= d_other * 1.02

        # Keep only 3D connected component(s) touching the target trunk / positive seed(s)
        kept_idx = cand_idx[keep]
        if kept_idx.size == 0:
            return np.zeros(0, dtype=np.int32)

        # Add extra positive prompts if user Shift+clicked points outside initial cylinder
        extra_pos = [p for p in pos_idx[1:] if allowed[p]]
        if extra_pos:
            extra_union = self._segment_general_click(extra_pos, neg_idx, allowed, cfg)
            kept_idx = np.unique(np.concatenate([kept_idx, extra_union]))
            cand_xyz = xyz[kept_idx]
        else:
            cand_xyz = xyz[kept_idx]

        # Connected-component pruning so isolated floating branches of neighboring trees are excluded
        vox_r = max(0.35, float(cfg.connect_radius_m) * 1.25)
        # A CHM maximum is a soft anchor, never an explicit request to grow
        # an unrestricted connected component through the neighboring canopy.
        anchors = list(pos_idx)
        if treetop_index is not None and treetop_index in kept_idx:
            anchors.append(treetop_index)
        kept_idx = self._connected_component_filter(kept_idx, anchors, vox_r)

        # Apply negative prompt carving (Alt+Click)
        if neg_idx and kept_idx.size > 0:
            kept_idx = self._apply_negative_carving(kept_idx, pos_idx, neg_idx)

        return kept_idx

    def _segment_general_click(
        self,
        pos_idx: List[int],
        neg_idx: List[int],
        allowed: np.ndarray,
        cfg: ClickSegmentParams,
    ) -> np.ndarray:
        """Universal 3D object click segmenter: voxel-graph BFS region growing around clicked seed(s)."""
        xyz = self.cloud.xyz
        agl = self.agl

        primary = pos_idx[0]
        seed_agl = float(agl[primary])

        # Determine if user intentionally clicked on ground (< ground_threshold)
        clicked_ground = seed_agl < cfg.ground_threshold_m

        # Pre-filter candidate points within max_object_radius of any positive seed
        max_r = max(1.5, float(cfg.max_object_radius_m))
        in_roi = np.zeros(self.cloud.num_points, dtype=bool)
        for p in pos_idx:
            sp = xyz[p]
            d2 = np.sum((xyz - sp) ** 2, axis=1)
            in_roi |= d2 <= max_r * max_r

        if clicked_ground:
            cand_mask = allowed & in_roi & (np.abs(agl - seed_agl) <= 0.6)
        else:
            cand_mask = allowed & in_roi & (agl >= cfg.ground_threshold_m)

        # Ensure positive seeds themselves are included if allowed
        for p in pos_idx:
            if allowed[p]:
                cand_mask[p] = True

        cand_idx = np.flatnonzero(cand_mask)
        if cand_idx.size == 0:
            return np.zeros(0, dtype=np.int32)

        step_r = max(0.12, float(cfg.connect_radius_m))
        selected = self._connected_component_filter(cand_idx, pos_idx, step_r)

        if neg_idx and selected.size > 0:
            selected = self._apply_negative_carving(selected, pos_idx, neg_idx)

        return selected

    def _connected_component_filter(
        self,
        cand_idx: np.ndarray,
        seed_indices: Sequence[int],
        connect_radius: float,
    ) -> np.ndarray:
        """Keep voxels in `cand_idx` reachable from `seed_indices` within `connect_radius`."""
        if cand_idx.size == 0:
            return cand_idx
        xyz = self.cloud.xyz
        c_xyz = xyz[cand_idx]

        # Quantize into voxels of size connect_radius * 0.55 for fast graph BFS
        vox = max(0.06, float(connect_radius) * 0.55)
        q = np.floor(c_xyz / vox).astype(np.int64) + 500_000
        keys = (
            (np.clip(q[:, 0], 0, (1 << 21) - 1).astype(np.uint64) << np.uint64(42))
            | (np.clip(q[:, 1], 0, (1 << 21) - 1).astype(np.uint64) << np.uint64(21))
            | np.clip(q[:, 2], 0, (1 << 21) - 1).astype(np.uint64)
        )
        _, first_local, inv = np.unique(keys, return_index=True, return_inverse=True)
        vox_xyz = c_xyz[first_local]
        m = len(vox_xyz)
        if m == 0:
            return np.zeros(0, dtype=np.int32)

        vtree = cKDTree(vox_xyz)

        # Find starting voxel(s) nearest to each positive seed
        start_voxels = set()
        for s in seed_indices:
            d, vi = vtree.query(xyz[s], k=1)
            if float(d) <= max(connect_radius * 2.5, 1.5):
                start_voxels.add(int(vi))
        if not start_voxels:
            return cand_idx

        # BFS over voxel adjacency graph
        visited = np.zeros(m, dtype=bool)
        queue: deque[int] = deque()
        for sv in start_voxels:
            visited[sv] = True
            queue.append(sv)

        adj_r = float(connect_radius) * 1.15
        while queue:
            u = queue.popleft()
            nbrs = vtree.query_ball_point(vox_xyz[u], r=adj_r)
            for nb in nbrs:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)

        keep_pts = visited[inv]
        return cand_idx[keep_pts]

    def _apply_negative_carving(
        self,
        selected_idx: np.ndarray,
        pos_idx: Sequence[int],
        neg_idx: Sequence[int],
    ) -> np.ndarray:
        """Carve out points closer to any negative prompt than to the positive prompts (with local radius guard)."""
        xyz = self.cloud.xyz
        pts = xyz[selected_idx]
        pos_pts = xyz[list(pos_idx)]
        neg_pts = xyz[list(neg_idx)]

        d_pos = np.min(np.linalg.norm(pts[:, None, :] - pos_pts[None, :, :], axis=2), axis=1)
        d_neg = np.min(np.linalg.norm(pts[:, None, :] - neg_pts[None, :, :], axis=2), axis=1)

        # Remove points significantly closer to a negative click (biased slightly in favor of positive seeds)
        keep = d_pos <= d_neg * 1.05
        return selected_idx[keep]


def split_instance_points(
    xyz: np.ndarray,
    instance_indices: np.ndarray,
    seed_a: Optional[np.ndarray] = None,
    seed_b: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split an instance's point indices into two clean sub-instances (§6.3).

    If `seed_a` and `seed_b` (3D local coords) are provided, splits by nearest seed (XY+0.35*Z metric).
    Otherwise, performs 2-means clustering initialized along the horizontal principal axis (ideal for
    separating two merged trees or two adjacent objects!).
    """
    idx = np.asarray(instance_indices, dtype=np.int32).ravel()
    if idx.size < 4:
        return idx, np.zeros(0, dtype=np.int32)

    pts = xyz[idx]
    if seed_a is not None and seed_b is not None:
        w = np.array([1.0, 1.0, 0.35], dtype=np.float32)
        da = np.sum(((pts - seed_a) * w) ** 2, axis=1)
        db = np.sum(((pts - seed_b) * w) ** 2, axis=1)
        mask_a = da <= db
        return idx[mask_a], idx[~mask_a]

    # Automatic split along horizontal principal component (XY) using 2-means
    xy = pts[:, :2].astype(np.float64)
    mean_xy = xy.mean(axis=0)
    centered = xy - mean_xy
    cov = np.cov(centered.T) if len(xy) > 2 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ principal
    c1 = xy[proj <= np.median(proj)].mean(axis=0)
    c2 = xy[proj > np.median(proj)].mean(axis=0)

    # 12 iterations of 2-means in XY
    for _ in range(12):
        d1 = np.sum((xy - c1) ** 2, axis=1)
        d2 = np.sum((xy - c2) ** 2, axis=1)
        m1 = d1 <= d2
        if np.all(m1) or not np.any(m1):
            break
        new_c1 = xy[m1].mean(axis=0)
        new_c2 = xy[~m1].mean(axis=0)
        if np.allclose(new_c1, c1, atol=1e-4) and np.allclose(new_c2, c2, atol=1e-4):
            break
        c1, c2 = new_c1, new_c2

    d1 = np.sum((xy - c1) ** 2, axis=1)
    d2 = np.sum((xy - c2) ** 2, axis=1)
    mask_a = d1 <= d2
    return idx[mask_a], idx[~mask_a]
