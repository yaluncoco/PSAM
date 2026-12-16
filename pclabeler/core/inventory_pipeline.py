"""One post-segmentation path for built-ins, external predictors and the desktop diagnostics."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import numpy as np
from .stand import analyze_stand
from .scores import prediction_scores
from .data_model import default_general_categories
from ..segmentation.forest_baseline import SegmentationOutput
from ..segmentation.model_registry import run_model_inference


@dataclass
class MeasuredScene:
    segmentation: SegmentationOutput
    context: dict
    analysis: tuple | None
    error: str = ""


def validate_prediction(cloud, out, protected=None):
    """Validate all three aligned arrays before measurement or any undo transaction."""
    shape = (cloud.num_points,)
    if protected is not None and protected.shape != shape:
        raise ValueError("保护范围与工作点数不一致。")
    for field in ("instance_id", "semantic_id", "confidence"):
        values = np.asarray(getattr(out, field))
        if values.shape != shape:
            raise ValueError(f"{field} 数量与工作点数不一致。")
        if field == "confidence":
            if (
                values.dtype.kind not in "fiu"
                or not np.isfinite(values).all()
                or np.any(np.abs(values) > np.finfo(np.float32).max)
            ):
                raise ValueError("模型返回了无效置信度。")
        elif (
            values.dtype.kind not in "iu"
            or values.min(initial=0) < 0
            or values.max(initial=0) > np.iinfo(np.int32).max
        ):
            raise ValueError(f"{field} 必须是有效的非负整数编号。")
        values = values.astype(np.float32 if field == "confidence" else np.int32, copy=False)
        setattr(out, field, values)
        if protected is not None and np.any(protected & (values != getattr(cloud, field))):
            raise ValueError("模型修改了受保护的标注，已拒绝本次结果。")


def prepare_labels(spec, cloud, out, protected, general, prior=None):
    """Map predictions into the active schema before analysis and before the single undo transaction."""
    validate_prediction(cloud, out, protected)
    has_prior = protected is not None and bool(protected.any())
    if general and spec.model_id.startswith(("treelearn", "treex_", "segmentanytree")):
        free = ~protected if has_prior else slice(None)
        out.semantic_id[free] = np.where(out.instance_id[free] > 0, 2, np.where(out.semantic_id[free] == 2, 6, 0))
    ctx = {"method": spec.name + (" + 保留标注" if has_prior else "")}
    ctx["score_kinds"] = prediction_scores(
        spec.model_id, out.instance_id, protected if has_prior else None, (prior or {}).get("score_kinds")
    )
    terrain = out.analysis_ground
    hints = dict(out.stem_hints or {})
    if has_prior:
        prior = prior or {}
        previous = prior.get("analysis_ground")
        if previous is None:
            previous = cloud.ground_z
        if previous is not None and (terrain is not None or prior.get("analysis_ground") is not None):
            current = terrain if terrain is not None else cloud.ground_z
            if current is not None:
                terrain = np.where(protected, previous, current)
        hints.update(prior.get("stem_hints") or {})
    if terrain is not None:
        terrain_label = "坡地 CSF 独立地形" if spec.model_id == "csf_voronoi_forest" else "SLAM 独立地形"
        ctx.update(
            analysis_ground=terrain, stem_hints=hints, terrain_label="补标混合地形" if has_prior else terrain_label
        )
    return ctx


def segment_and_measure(
    spec,
    cloud,
    *,
    categories=None,
    param_values=None,
    protected_mask=None,
    general=False,
    prior=None,
    assumptions=None,
    progress_cb=None,
):
    def phase(base, scale):
        return (lambda pct, msg: progress_cb(base + int(pct * scale), msg)) if progress_cb else None

    if general and categories is None:
        categories = default_general_categories()
    if general and spec.is_builtin:
        param_values = {
            **(param_values or {}),
            "tree_semantic_id": 2,
            "ground_semantic_id": 6,
            "noise_semantic_id": 7,
        }
    if protected_mask is not None:
        protected_mask = np.asarray(protected_mask, bool)
    out = run_model_inference(spec, cloud, param_values, protected_mask, phase(0, 0.72))
    ctx = prepare_labels(spec, cloud, out, protected_mask, general, prior)
    if spec.model_id == "slam_forest":
        ctx["slice_thickness"] = float((param_values or {}).get("slice_thickness", 0.1))
    work = copy(cloud)
    work.instance_id, work.semantic_id, work.confidence = out.instance_id, out.semantic_id, out.confidence
    try:
        result = analyze_stand(work, categories, context=ctx, assumptions=assumptions, progress_cb=phase(72, 0.28))
    except Exception as error:
        # An unavailable measurement never discards successful inference or invents a zero.
        return MeasuredScene(out, ctx, None, str(error))
    return MeasuredScene(out, ctx, result)
