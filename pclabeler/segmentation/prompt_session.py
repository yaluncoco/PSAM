"""Ordered, reversible point prompts for one uncommitted 3-D instance.

The first click proposes a tree (or loads an existing instance). Corrections
operate on the *difference* from that proposal: a positive prompt only grows
into unselected points, a negative one only travels inside the current mask.
No label or confidence array is mutated during a session.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .click_segmenter import ClickSegmentParams
from .forest_baseline import ForestBaselineParams, detect_trunk_seeds
from .voxel_graph import _voxel_centers

if TYPE_CHECKING:
    from .select_any_tree import SelectAnyTreeEngine


@dataclass(frozen=True)
class Prompt:
    index: int
    positive: bool
    reach: float  # 0 = adaptive competition; otherwise a physical cap in metres


def _reachable(xyz, root, reach, link, prototypes=None, *, adaptive=False):
    """Local geodesic brush. Gaps cost more than paths along occupied branches."""
    cell = float(np.clip(reach / 11.0, 0.055, 0.22))
    centers, inv, _ = _voxel_centers(xyz, cell)
    n = len(centers)
    if n == 1:
        return np.ones(len(xyz), bool)
    # Fixed degree bounds memory even on very dense TLS data. Use centroids, not
    # a dense 3-D grid: long, isolated branches cannot allocate empty space.
    max_edge = min(float(link), max(0.16, 2.35 * cell))
    # A sparse neural mask may have dropped real returns between two parts of
    # one crown. Allow a longer link *only* for an otherwise isolated sample
    # and only if both voxels vote for the same nonzero TreeLearn trunk core.
    probe = max_edge
    if adaptive and prototypes is not None:
        probe = max(probe, min(1.15, 2.1 * link))
    dist, near = cKDTree(centers).query(centers, k=min(19, n), distance_upper_bound=probe)
    row, col = np.nonzero(near[:, 1:] < n)
    dst = near[row, col + 1]
    length = dist[row, col + 1]
    cost = length * (1.0 + 0.28 * np.maximum(0, length / cell - 1.2) ** 2)
    if prototypes is not None:
        pid = np.zeros(n, np.int32)
        np.maximum.at(pid, inv, prototypes)
        crossing = (pid[row] != pid[dst]) & (pid[row] > 0) & (pid[dst] > 0)
        cost[crossing] += reach * 0.65
        if probe > max_edge:
            bridge = (dist[row, 1] > max_edge) & (pid[row] > 0) & (pid[row] == pid[dst])
            valid = (length <= max_edge) | bridge
            cost[bridge] = 1.35 * length[bridge]
            row, dst, cost = row[valid], dst[valid], cost[valid]
    graph = csr_matrix((cost, (row, dst)), shape=(n, n))
    path = dijkstra(graph, directed=False, indices=int(inv[root]), limit=reach * 1.28)
    keep = np.isfinite(path)
    if adaptive:
        # The stable outer shell competes with the click in path distance.
        # A separated tuft can be taken whole; a continuous canopy is cut at
        # the cheaper frontier instead of punching a sphere through a branch.
        edge = np.linalg.norm(centers - xyz[root], axis=1) >= reach * 0.88
        boundary = np.flatnonzero(edge & keep)
        if boundary.size:
            rival = dijkstra(graph, directed=False, indices=boundary, min_only=True, limit=reach * 1.5)
            keep &= path <= rival + 0.12
            keep[inv[root]] = True
    return keep[inv]


def _neighbor_tree(xyz, agl, rows, click, positives):
    """An over-merged tree can extend far beyond a local correction radius.

    Only separate entire competing stems when the clicked stem is unambiguous,
    vertically supported, and no positive prompt votes for that stem.
    """
    local, heights = xyz[rows], agl[rows]
    stems = detect_trunk_seeds(local, heights, np.ones(len(rows), bool), ForestBaselineParams())
    if len(stems) < 2:
        return None
    index = cKDTree(stems)
    dist, candidates = index.query(xyz[click, :2], k=2)
    if dist[0] > 1.3 or dist[0] > 0.55 * dist[1]:
        return None
    rival = candidates[0]
    if np.any(index.query(xyz[positives, :2])[1] == rival):
        return None
    group = index.query(local[:, :2])[1] == rival
    # Confirm a real second vertical structure, not just low understory.
    if not np.any(group & (heights >= 3.0)) or not np.any(~group & (heights >= 3.0)):
        return None
    return rows[group]


def _region(engine, mask, protected, prompt, opposite, params):
    """Return just the connected change, bounded by other explicit prompts."""
    cloud = engine.cloud
    xyz = cloud.xyz
    i, positive, reach = prompt.index, prompt.positive, prompt.reach
    if bool(mask[i]) == positive:
        # An interior + or exterior - is a keep-out constraint for later edits.
        return np.empty(0, np.int32)
    seed = xyz[i]
    adaptive = reach == 0
    if adaptive:
        reach = 3.4
    if positive:
        # Restrict before gathering XYZ: do not build a full-scene KD tree for
        # every click or visit other instances to bridge two sparse fragments.
        rows = np.flatnonzero((~mask) & (~protected) & (np.abs(xyz[:, 0] - seed[0]) <= reach))
        agl = engine.cache.agl
        if params.mode != "general" and agl[i] >= params.ground_threshold_m:
            rows = rows[agl[rows] >= min(0.18, params.ground_threshold_m)]
    else:
        rows = np.flatnonzero(mask & ~protected)
        if adaptive and params.mode == "tree":
            neighbor = _neighbor_tree(xyz, engine.cache.agl, rows, i, opposite)
            if neighbor is not None:
                return neighbor
    delta = xyz[rows] - seed
    d2 = np.einsum("ij,ij->i", delta, delta)
    inside = d2 <= reach**2
    rows, d2 = rows[inside], d2[inside]
    if opposite:
        rivals = xyz[opposite]
        rivals = rivals[np.linalg.norm(rivals - seed, axis=1) <= 2.05 * reach]
        if len(rivals):
            # Competing hard seeds define a local Voronoi boundary *before*
            # propagation, so the brush cannot cross a protected prompt.
            nearest, _ = cKDTree(rivals).query(xyz[rows])
            rows = rows[(d2 < nearest**2) | (rows == i)]
    cache = engine.cache
    proto = None
    if params.mode != "general" and cache.has_deep_features and cache.vox_proto_id is not None:
        proto = cache.vox_proto_id[cache.vox_inv[rows]]
    root = int(np.searchsorted(rows, i))
    keep = _reachable(xyz[rows], root, reach, params.connect_radius_m, proto, adaptive=adaptive)
    return rows[keep]


class PromptSession:
    """History is independent of project undo; evicted snapshots can be replayed."""

    _CACHE_BYTES = 32 * 1024**2

    def __init__(
        self,
        engine: SelectAnyTreeEngine,
        first: int,
        params: ClickSegmentParams,
        use_chm: bool,
        proposal_ids: np.ndarray | None = None,
    ):
        if not 0 <= first < engine.cloud.num_points:
            raise ValueError("起点超出点云范围。")
        self.engine = engine
        self.params = params
        self.use_chm = use_chm
        self.proposal_ids = proposal_ids
        self.used_proposal = False
        cloud = engine.cloud
        self.instance_id = max(0, int(cloud.instance_id[first]))
        self.semantic_id = int(cloud.semantic_id[first])
        self.protected = cloud.labeled_mask() & (cloud.instance_id != self.instance_id)
        self.protected |= cloud.outlier_mask
        if self.protected[first]:
            raise ValueError("离群点不能作为起点，请点击树干或树冠。")
        self.peak = None
        self.initial_count = 0
        self.steps: list[Prompt] = [Prompt(first, True, 0)]
        self.cursor = 0
        self.mask = np.zeros(cloud.num_points, bool)
        self._snapshots: OrderedDict[int, np.ndarray] = OrderedDict()
        self._capacity = max(1, self._CACHE_BYTES // max(1, (cloud.num_points + 7) // 8))
        self.move(1)

    def _first_mask(self):
        cloud = self.engine.cloud
        first = self.steps[0].index
        if self.instance_id:
            # An edit starts from the exact stored mask, not a re-detection.
            original = cloud.instance_id == self.instance_id
            ids, counts = np.unique(cloud.semantic_id[original], return_counts=True)
            self.semantic_id = int(ids[counts.argmax()])
            self.initial_count = int(original.sum())
            return original
        if self.proposal_ids is not None and self.proposal_ids[first] > 0:
            # The candidate map contains no annotations. Only the clicked tree
            # is copied, and protection is evaluated against the live project.
            mask = (self.proposal_ids == self.proposal_ids[first]) & ~self.protected
            if np.count_nonzero(mask) >= self.params.min_points:
                self.used_proposal = True
                return mask
        result = self.engine.predict_mask(
            [cloud.xyz[first]],
            primary_index=first,
            protected_mask=self.protected,
            params=self.params,
            use_chm_prior=self.use_chm,
        )
        self.peak = result.paired_chm_peak_xyz
        mask = result.mask & ~self.protected
        mask[first] = True
        return mask

    def prompts(self, end=None):
        # Reversing a point supersedes its old sign; undo restores the old one.
        signs = {s.index: s.positive for s in self.steps[: self.cursor if end is None else end]}
        return [i for i in signs if signs[i]], [i for i in signs if not signs[i]]

    @property
    def can_redo(self):
        return self.cursor < len(self.steps)

    def _calculate(self, previous, step, position):
        pos, neg = self.prompts(position)
        changes = _region(self.engine, previous, self.protected, step, neg if step.positive else pos, self.params)
        mask = previous.copy()
        mask[changes] = step.positive
        return mask

    def _remember(self):
        self._snapshots[self.cursor] = np.packbits(self.mask)
        if len(self._snapshots) > self._capacity:
            self._snapshots.popitem(last=False)

    def move(self, target: int):
        if not 0 <= target <= len(self.steps):
            return
        start = max((s for s in self._snapshots if s <= target), default=0)
        if start:
            mask = np.unpackbits(self._snapshots[start], count=len(self.mask)).view(bool)
        else:
            mask = np.zeros_like(self.mask)
        for j in range(start, target):
            mask = self._first_mask() if j == 0 else self._calculate(mask, self.steps[j], j + 1)
        self.cursor, self.mask = target, mask
        if start != target:
            self._remember()

    def add(self, index: int, positive: bool, reach: float):
        if not self.cursor:
            raise ValueError("请先左键选择一棵树。")
        if not 0 <= index < len(self.mask):
            raise ValueError("提示点超出点云范围。")
        if self.protected[index]:
            raise ValueError("该点是离群点或属于其他实例，已保护。")
        if not positive and index == self.steps[0].index:
            raise ValueError("起点用于锁定目标。请在多选部分点右键，或按 Esc 重选。")
        if not np.isfinite(reach) or (reach != 0 and not 0.1 <= reach <= 5):
            raise ValueError("修正范围应在 0.1 到 5 米之间。")
        pos, neg = self.prompts()
        if index in (pos if positive else neg):
            raise ValueError("这里已有同类提示，请点击另一处。")
        step = Prompt(int(index), bool(positive), float(reach))
        # Calculate before branching history: failed clicks must not destroy redo.
        opposite = neg if positive else pos
        changes = _region(
            self.engine, self.mask, self.protected, step, [p for p in opposite if p != index], self.params
        )
        for key in list(self._snapshots):
            if key > self.cursor:
                del self._snapshots[key]
        self.steps[self.cursor :] = [step]
        self.cursor += 1
        self.mask = self.mask.copy()
        self.mask[changes] = positive
        self._remember()

    def reconfigured(self, params, use_chm):
        """Recompute proposal and replay signed corrections with their own extents."""
        updated = PromptSession(self.engine, self.steps[0].index, params, use_chm, self.proposal_ids)
        updated.steps = self.steps.copy()
        updated.move(self.cursor)
        return updated
