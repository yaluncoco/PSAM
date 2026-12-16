"""Project save/load (.pclproj zip archive: manifest.json + compressed arrays.npz)."""

from __future__ import annotations

import io
import json
import zipfile
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pclabeler import APP_VERSION
from pclabeler.core.data_model import CategoryDef, PointCloudData, default_forest_categories
from .scores import CROWN_MARGIN, SCORE_KINDS, STEM_MARGIN


# Older projects stored the actual run name separately from the user's next model choice.
_LEGACY_SCORES = {
    "SLAM 单木 · 档案法": STEM_MARGIN,
    "树干检测 · NMS": CROWN_MARGIN,
    "分层树轴": CROWN_MARGIN,
    "坡地单木 · CSF": CROWN_MARGIN,
}


def save_project(
    project_path: str | Path,
    cloud: PointCloudData,
    categories: List[CategoryDef],
    active_model_id: str = "geometric_forest",
    model_configs: Optional[Dict[str, dict]] = None,
    species_map: Optional[Dict[int, str]] = None,
    note_map: Optional[Dict[int, str]] = None,
    analysis_context: Optional[dict] = None,
) -> Path:
    """Save full working point cloud, labels, categories, and metadata to a `.pclproj` archive."""
    out = Path(project_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema_version": 1,
        "app_version": APP_VERSION,
        "source_path": cloud.source_path,
        "source_digest": cloud.source_digest,
        "source_schema": cloud.source_schema,
        "replace_source_labels": cloud.replace_source_labels,
        "original_point_count": int(cloud.original_point_count),
        "voxel_size": float(cloud.voxel_size),
        "origin": [float(v) for v in cloud.origin],
        "active_model_id": active_model_id,
        "categories": [c.to_dict() for c in categories],
        "model_configs": model_configs or {},
        "species_map": {str(k): v for k, v in (species_map or {}).items()},
        "note_map": {str(k): v for k, v in (note_map or {}).items()},
        "has_rgb": cloud.rgb is not None,
        "has_intensity": cloud.intensity is not None,
        "has_gps_time": cloud.gps_time is not None,
        "has_ground_z": cloud.ground_z is not None,
    }

    arrays: Dict[str, np.ndarray] = {
        "xyz": cloud.xyz.astype(np.float32),
        "instance_id": cloud.instance_id.astype(np.int32),
        "semantic_id": cloud.semantic_id.astype(np.int32),
        "confidence": cloud.confidence.astype(np.float32),
        "outlier_mask": (
            cloud.outlier_mask.astype(np.bool_)
            if cloud.outlier_mask is not None
            else np.zeros(cloud.num_points, dtype=np.bool_)
        ),
    }
    if cloud.source_labels is not None:
        arrays["source_labels"] = cloud.source_labels
    if cloud.parent_rows is not None:
        arrays["parent_rows"] = cloud.parent_rows
    if cloud.train_mask is not None:
        arrays["train_mask"] = cloud.train_mask
    if cloud.source_rows is not None:
        arrays["source_rows"] = cloud.source_rows
    if cloud.rgb is not None:
        arrays["rgb"] = cloud.rgb.astype(np.uint8)
    if cloud.intensity is not None:
        arrays["intensity"] = cloud.intensity.astype(np.float32)
    if cloud.gps_time is not None:
        arrays["gps_time"] = cloud.gps_time.astype(np.float64)
    if cloud.ground_z is not None:
        arrays["ground_z"] = cloud.ground_z.astype(np.float32)

    if analysis_context:
        manifest["slice_thickness"] = analysis_context.get("slice_thickness", 0.1)
        manifest["segmentation_method"] = analysis_context.get("method", "已有标注")
        if "score_kinds" in analysis_context:
            manifest["score_kinds"] = analysis_context["score_kinds"]
        if analysis_context.get("analysis_ground") is not None:
            arrays["analysis_ground"] = np.asarray(analysis_context["analysis_ground"], np.float64)
            manifest["stem_hints"] = analysis_context.get("stem_hints") or {}
            manifest["terrain_label"] = analysis_context.get("terrain_label", "SLAM 独立地形")
    npz_buf = io.BytesIO()
    np.savez_compressed(npz_buf, **arrays)

    # Never truncate an existing project if writing fails partway through.
    with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(temp_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
            zf.writestr("arrays.npz", npz_buf.getvalue())
        temp_path.replace(out)
    finally:
        temp_path.unlink(missing_ok=True)

    return out


def load_project(
    project_path: str | Path,
) -> Tuple[PointCloudData, List[CategoryDef], dict]:
    """Load a `.pclproj` archive without losing any instance/semantic/confidence labels."""
    path = Path(project_path)
    if not path.exists():
        raise FileNotFoundError(f"工程文件不存在：{path}")

    with zipfile.ZipFile(path, mode="r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        npz_bytes = zf.read("arrays.npz")

    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as data:
        source_labels = data["source_labels"] if "source_labels" in data else None
        parent_rows = data["parent_rows"].astype(np.int64) if "parent_rows" in data else None
        train_mask = data["train_mask"].astype(bool) if "train_mask" in data else None
        rows = data["source_rows"].astype(np.int64) if "source_rows" in data else None
        xyz = data["xyz"].astype(np.float32)
        inst = data["instance_id"].astype(np.int32)
        sem = data["semantic_id"].astype(np.int32)
        conf = data["confidence"].astype(np.float32)
        outlier = data["outlier_mask"].astype(bool) if "outlier_mask" in data else np.zeros(len(xyz), dtype=bool)
        rgb = data["rgb"].astype(np.uint8) if "rgb" in data else None
        intensity = data["intensity"].astype(np.float32) if "intensity" in data else None
        gps_time = data["gps_time"].astype(np.float64) if "gps_time" in data else None
        ground_z = data["ground_z"].astype(np.float32) if "ground_z" in data else None

        context = {"method": str(manifest.get("segmentation_method", "已有标注"))[:100]}
        if "score_kinds" in manifest:
            kinds = manifest["score_kinds"]
            if not isinstance(kinds, dict) or any(
                not k.isdecimal() or not isinstance(v, str) or v not in SCORE_KINDS for k, v in kinds.items()
            ):
                raise ValueError("工程中的实例评分类型无效。")
            context["score_kinds"] = {int(k): v for k, v in kinds.items()}
        elif kind := _LEGACY_SCORES.get(context["method"]):
            # Only unambiguous, whole-scene historical runs. A mixed scene cannot be inferred by name.
            context["score_kinds"] = {int(i): kind for i in np.unique(inst) if i > 0}
        thickness = float(manifest.get("slice_thickness", 0.1))
        if not 0.02 <= thickness <= 1:
            raise ValueError("工程中的切片厚度无效。")
        context["slice_thickness"] = thickness
        if "analysis_ground" in data:
            terrain = data["analysis_ground"].astype(np.float64)
            if terrain.shape != (len(xyz),) or not np.isfinite(terrain[~outlier]).all():
                raise ValueError("工程中的单木地形数据无效。")
            hints = {}
            for key, hint in manifest.get("stem_hints", {}).items():
                seed = np.asarray(hint["seed"], float)
                fit = hint.get("fit")
                if seed.shape != (2,) or not np.isfinite(seed).all():
                    raise ValueError("工程中的树干坐标无效。")
                if fit is not None:
                    vals = [
                        fit["diameter"],
                        fit["inlier"],
                        fit["error"],
                        fit["n"],
                        fit["rmse"] if fit["rmse"] is not None else 0,
                    ]
                    if (
                        not all(type(v) in (int, float) and np.isfinite(v) and v >= 0 for v in vals)
                        or not 0 < fit["diameter"] <= 2
                        or fit["inlier"] > 1
                        or fit["method"] not in ("RANSAC", "中位半径")
                    ):
                        raise ValueError("工程中的胸径候选无效。")
                hints[int(key)] = dict(seed=seed.tolist(), fit=fit)
            context.update(
                analysis_ground=terrain,
                stem_hints=hints,
                terrain_label=str(manifest.get("terrain_label", "SLAM 独立地形"))[:50],
            )

    origin = np.asarray(manifest.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
    cloud = PointCloudData(
        xyz=xyz,
        origin=origin,
        rgb=rgb,
        intensity=intensity,
        gps_time=gps_time,
        source_labels=source_labels,
        replace_source_labels=manifest.get("replace_source_labels") is True,
        parent_rows=parent_rows,
        train_mask=train_mask,
        source_rows=rows,
        source_digest=str(manifest.get("source_digest", "")),
        source_schema=str(manifest.get("source_schema", "")),
        source_path=str(manifest.get("source_path", "")),
        original_point_count=int(manifest.get("original_point_count", len(xyz))),
        voxel_size=float(manifest.get("voxel_size", 0.0)),
        outlier_mask=outlier,
        instance_id=inst,
        semantic_id=sem,
        confidence=conf,
        ground_z=ground_z,
    )

    raw_cats = manifest.get("categories")
    if raw_cats:
        categories = [CategoryDef.from_dict(c) for c in raw_cats]
    else:
        categories = default_forest_categories()

    meta = {
        "analysis_context": context,
        "active_model_id": str(manifest.get("active_model_id", "geometric_forest")),
        "model_configs": dict(manifest.get("model_configs", {})),
        "species_map": {int(k): v for k, v in manifest.get("species_map", {}).items()},
        "note_map": {int(k): v for k, v in manifest.get("note_map", {}).items()},
    }
    return cloud, categories, meta
