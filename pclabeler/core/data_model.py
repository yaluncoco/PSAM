"""Core data structures: PointCloudData, CategoryDef, InstanceRecord, ProjectState, UndoStack."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class CategoryDef:
    """Semantic category definition with configurable RGB color."""

    semantic_id: int
    name: str
    display_name: str
    color: Tuple[int, int, int]  # 0-255 RGB
    is_instance_class: bool = True  # True for countable objects (Tree, Vehicle, Object...)

    def to_dict(self) -> dict:
        return {
            "semantic_id": int(self.semantic_id),
            "name": self.name,
            "display_name": self.display_name,
            "color": list(self.color),
            "is_instance_class": bool(self.is_instance_class),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CategoryDef":
        c = data.get("color", [180, 180, 180])
        return cls(
            semantic_id=int(data["semantic_id"]),
            name=str(data["name"]),
            display_name=str(data.get("display_name", data["name"])),
            color=(int(c[0]), int(c[1]), int(c[2])),
            is_instance_class=bool(data.get("is_instance_class", True)),
        )


def default_forest_categories() -> List[CategoryDef]:
    """Default categories per spec §6.5, with extensible slots for components/species."""
    return [
        CategoryDef(0, "Unlabeled", "未标注", (145, 152, 165), is_instance_class=False),
        CategoryDef(1, "Tree", "树木 (Tree)", (46, 204, 113), is_instance_class=True),
        CategoryDef(2, "Ground", "地面 (Ground)", (166, 124, 82), is_instance_class=False),
        CategoryDef(3, "Low vegetation", "低矮植被 (Low veg)", (154, 205, 50), is_instance_class=False),
        CategoryDef(4, "Shrub", "灌木 (Shrub)", (230, 184, 0), is_instance_class=True),
        CategoryDef(5, "Trunk", "树干 (Trunk)", (180, 95, 6), is_instance_class=True),
        CategoryDef(6, "Noise", "噪点 (Noise)", (231, 76, 60), is_instance_class=False),
    ]


def default_general_categories() -> List[CategoryDef]:
    """General-purpose 3D point cloud annotation categories."""
    return [
        CategoryDef(0, "Unlabeled", "未标注", (145, 152, 165), is_instance_class=False),
        CategoryDef(1, "Object", "目标物体 (Object)", (52, 152, 219), is_instance_class=True),
        CategoryDef(2, "Tree", "树木 (Tree)", (46, 204, 113), is_instance_class=True),
        CategoryDef(3, "Building", "建筑 (Building)", (230, 126, 34), is_instance_class=True),
        CategoryDef(4, "Vehicle", "车辆 (Vehicle)", (155, 89, 182), is_instance_class=True),
        CategoryDef(5, "Pole", "杆状物 (Pole)", (241, 196, 15), is_instance_class=True),
        CategoryDef(6, "Ground", "地面 (Ground)", (166, 124, 82), is_instance_class=False),
        CategoryDef(7, "Noise", "噪点 (Noise)", (231, 76, 60), is_instance_class=False),
    ]


@dataclass
class ImportSummary:
    """Metadata reported when loading a point cloud (§3.3)."""

    source_path: str
    file_format: str
    original_point_count: int
    retained_point_count: int
    voxel_size: float
    outlier_count: int
    origin: Tuple[float, float, float]
    world_min: Tuple[float, float, float]
    world_max: Tuple[float, float, float]
    has_rgb: bool
    has_intensity: bool


@dataclass
class InstanceRecord:
    """Computed metrics & metadata for one labeled object / single tree instance."""

    instance_id: int
    semantic_id: int
    point_count: int
    x: float  # world X
    y: float  # world Y
    z_ground: float  # world Z base / ground
    z_top: float  # world Z top (outlier-resistant)
    height_m: float
    crown_diameter_m: float
    crown_area_m2: float
    dbh_cm: float
    confidence: float = 1.0
    species: str = ""
    qc_flag: str = ""  # e.g., "疑似双干", "低置信度", "含高空离群点"
    note: str = ""
    score_kind: str = ""  # Per-instance interpretation of the original confidence values.


# One interleaved byte layout for the optional native-resolution LAS display buffer.
# It is not part of the label arrays, project archive, or model input.
SCAN_VERTEX = np.dtype(
    [
        ("xyz", np.float32, 3),
        ("rgb", np.uint8, 3),
        ("padding", np.uint8),
        ("intensity", np.float32),
        ("agl", np.float32),
    ]
)


@dataclass
class PointCloudData:
    """In-memory working point cloud (local float32 coordinates + world float64 origin)."""

    xyz: np.ndarray  # (N, 3) float32 local coords = world - origin
    origin: np.ndarray  # (3,) float64 world offset
    rgb: Optional[np.ndarray] = None  # (N, 3) uint8
    intensity: Optional[np.ndarray] = None  # (N,) float32 normalized 0..1 or raw uint16
    gps_time: Optional[np.ndarray] = None  # (N,) float64
    source_path: str = ""
    original_point_count: int = 0
    voxel_size: float = 0.0
    outlier_mask: Optional[np.ndarray] = None  # (N,) bool True = high-altitude outlier

    # Per-point annotation arrays (always aligned with xyz)
    instance_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    semantic_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    confidence: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.float32))

    # Optional cached ground DTM height at each point (local Z)
    ground_z: Optional[np.ndarray] = None

    scan_vertices: Optional[np.ndarray] = field(default=None, repr=False)
    scan_cutoff: float = float("inf")
    source_rows: Optional[np.ndarray] = field(default=None, repr=False)
    # Only for decimated, prelabelled sources: distinguish edited representatives
    # from untouched ones when writing back into a mixed-label voxel.
    source_labels: Optional[np.ndarray] = field(default=None, repr=False)
    source_digest: str = ""
    source_schema: str = ""
    parent_rows: Optional[np.ndarray] = field(default=None, repr=False)
    train_mask: Optional[np.ndarray] = field(default=None, repr=False)
    source_categories: Optional[List[CategoryDef]] = field(default=None, repr=False)
    # A confirmed full rerun supersedes hidden labels in mixed source voxels, too.
    replace_source_labels: bool = False

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        n = len(self.xyz)
        for attr, dtype in (
            ("source_rows", np.int64),
            ("parent_rows", np.int64),
            ("train_mask", np.bool_),
            ("source_labels", np.int32),
        ):
            value = getattr(self, attr)
            if value is None:
                continue
            value = np.asarray(value, dtype=dtype)
            if value.shape != ((n, 2) if attr == "source_labels" else (n,)):
                raise ValueError(f"{attr} 与工作点行数不一致，请核对工程文件。")
            setattr(self, attr, value)
        if self.original_point_count <= 0:
            self.original_point_count = n
        if self.instance_id.size != n:
            self.instance_id = np.zeros(n, dtype=np.int32)
        else:
            self.instance_id = np.asarray(self.instance_id, dtype=np.int32)
        if self.semantic_id.size != n:
            self.semantic_id = np.zeros(n, dtype=np.int32)
        else:
            self.semantic_id = np.asarray(self.semantic_id, dtype=np.int32)
        if self.confidence.size != n:
            self.confidence = np.ones(n, dtype=np.float32)
        else:
            self.confidence = np.asarray(self.confidence, dtype=np.float32)
        if self.outlier_mask is None or self.outlier_mask.size != n:
            self.outlier_mask = np.zeros(n, dtype=bool)

    @property
    def num_points(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def world_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.num_points == 0:
            return self.origin.copy(), self.origin.copy()
        lo = self.xyz.min(axis=0).astype(np.float64) + self.origin
        hi = self.xyz.max(axis=0).astype(np.float64) + self.origin
        return lo, hi

    def next_instance_id(self) -> int:
        if self.num_points == 0:
            return 1
        mx = int(self.instance_id.max())
        return mx + 1 if mx >= 0 else 1

    def labeled_mask(self) -> np.ndarray:
        """Protect existing instances; unassigned ground points remain editable."""
        return self.instance_id > 0


@dataclass
class LabelDelta:
    """Memory-compact delta snapshot for Undo/Redo (stores only changed point indices)."""

    description: str
    indices: np.ndarray  # (K,) int32
    old_instance_id: np.ndarray  # (K,) int32
    new_instance_id: np.ndarray  # (K,) int32
    old_semantic_id: np.ndarray  # (K,) int32
    new_semantic_id: np.ndarray  # (K,) int32
    old_confidence: np.ndarray  # (K,) float32
    new_confidence: np.ndarray  # (K,) float32
    before: int
    after: int


class UndoRedoStack:
    """Delta-based Undo/Redo manager supporting >= 50 steps (spec requires >= 20)."""

    def __init__(self, max_steps: int = 60) -> None:
        self.max_steps = max(25, int(max_steps))
        self._undo: List[LabelDelta] = []
        self._redo: List[LabelDelta] = []
        self.revision = self._next = 0

    def clear(self) -> None:
        self.revision = self._next = 0
        self._undo.clear()
        self._redo.clear()

    @property
    def can_undo(self) -> bool:
        return len(self._undo) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo) > 0

    @property
    def undo_count(self) -> int:
        return len(self._undo)

    @property
    def redo_count(self) -> int:
        return len(self._redo)

    @property
    def reachable_revisions(self) -> set[int]:
        """Snapshots referenced by the current history, excluding discarded redo branches."""
        return {self.revision, *(d.before for d in self._undo), *(d.after for d in self._redo)}

    @property
    def last_change_size(self) -> int:
        return len(self._undo[-1].indices) if self._undo else 0

    def apply_change(
        self,
        cloud: PointCloudData,
        indices: np.ndarray | None,
        new_instance_id: np.ndarray | int,
        new_semantic_id: np.ndarray | int,
        new_confidence: Optional[np.ndarray | float] = None,
        description: str = "修改标注",
    ) -> bool:
        """Push a compact delta. None means all working rows, already in acquisition order."""
        take = None
        if indices is None:
            # A batch rerun only needs to allocate the rows that actually changed.
            # Views are safe: the delta below copies both sides before any write.
            idx = None
            size = cloud.num_points
            old_inst, old_sem, old_conf = cloud.instance_id, cloud.semantic_id, cloud.confidence
        else:
            idx = np.asarray(indices, dtype=np.int32).ravel()
            if not idx.size:
                return False
            if np.any(idx[1:] <= idx[:-1]):
                unique, rev = np.unique(idx[::-1], return_index=True)
                take = len(idx) - 1 - rev
                idx = unique
            size = idx.size
            old_inst, old_sem, old_conf = cloud.instance_id[idx], cloud.semantic_id[idx], cloud.confidence[idx]

        if np.ndim(new_instance_id) == 0:
            n_inst = np.full(size, int(new_instance_id), dtype=np.int32)
        else:
            n_inst = np.asarray(new_instance_id, dtype=np.int32).ravel()

        if np.ndim(new_semantic_id) == 0:
            n_sem = np.full(size, int(new_semantic_id), dtype=np.int32)
        else:
            n_sem = np.asarray(new_semantic_id, dtype=np.int32).ravel()

        if new_confidence is None:
            n_conf = old_conf.copy()
        elif np.ndim(new_confidence) == 0:
            n_conf = np.full(size, float(new_confidence), dtype=np.float32)
        else:
            n_conf = np.asarray(new_confidence, dtype=np.float32).ravel()

        if take is not None:
            if np.ndim(new_instance_id):
                n_inst = n_inst[take]
            if np.ndim(new_semantic_id):
                n_sem = n_sem[take]
            if new_confidence is not None and np.ndim(new_confidence):
                n_conf = n_conf[take]
        # Keep only actually modified points
        changed = (old_inst != n_inst) | (old_sem != n_sem) | (old_conf != n_conf)
        if not np.any(changed):
            return False

        idx = np.flatnonzero(changed).astype(np.int32) if idx is None else idx[changed]
        self._next += 1
        delta = LabelDelta(
            before=self.revision,
            after=self._next,
            description=description,
            indices=idx,
            old_instance_id=old_inst[changed],
            new_instance_id=n_inst[changed],
            old_semantic_id=old_sem[changed],
            new_semantic_id=n_sem[changed],
            old_confidence=old_conf[changed],
            new_confidence=n_conf[changed],
        )

        cloud.instance_id[idx] = delta.new_instance_id
        cloud.semantic_id[idx] = delta.new_semantic_id
        cloud.confidence[idx] = delta.new_confidence

        self.revision = delta.after
        self._undo.append(delta)
        if len(self._undo) > self.max_steps:
            self._undo.pop(0)
        self._redo.clear()
        return True

    def undo(self, cloud: PointCloudData) -> Optional[str]:
        if not self._undo:
            return None
        delta = self._undo.pop()
        cloud.instance_id[delta.indices] = delta.old_instance_id
        cloud.semantic_id[delta.indices] = delta.old_semantic_id
        cloud.confidence[delta.indices] = delta.old_confidence
        self.revision = delta.before
        self._redo.append(delta)
        return delta.description

    def redo(self, cloud: PointCloudData) -> Optional[str]:
        if not self._redo:
            return None
        delta = self._redo.pop()
        cloud.instance_id[delta.indices] = delta.new_instance_id
        cloud.semantic_id[delta.indices] = delta.new_semantic_id
        cloud.confidence[delta.indices] = delta.new_confidence
        self.revision = delta.after
        self._undo.append(delta)
        return delta.description


def instance_palette_color(instance_id: int) -> Tuple[int, int, int]:
    """Deterministic high-contrast color for an instance ID (1-based)."""
    if instance_id <= 0:
        return (135, 142, 155)
    # Golden-angle hue distribution in HSV -> RGB
    hue = (instance_id * 0.618033988749895) % 1.0
    sat = 0.54 + 0.17 * ((instance_id * 37) % 3) / 2.0
    val = 0.89 + 0.10 * ((instance_id * 17) % 3) / 2.0
    h6 = hue * 6.0
    i = int(h6) % 6
    f = h6 - int(h6)
    p = val * (1.0 - sat)
    q = val * (1.0 - f * sat)
    t = val * (1.0 - (1.0 - f) * sat)
    if i == 0:
        r, g, b = val, t, p
    elif i == 1:
        r, g, b = q, val, p
    elif i == 2:
        r, g, b = p, val, t
    elif i == 3:
        r, g, b = p, q, val
    elif i == 4:
        r, g, b = t, p, val
    else:
        r, g, b = val, p, q
    return (int(r * 255), int(g * 255), int(b * 255))
