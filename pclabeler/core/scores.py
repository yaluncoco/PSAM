"""Interpret the shared confidence channel by instance, not by the next model selected in the UI."""

from __future__ import annotations

import numpy as np


STEM_MARGIN = "stem_margin"  # SLAM: 1 - nearest / second-nearest stem distance
CROWN_MARGIN = "crown_margin"  # Relative separation plus distance to the crown limit
MIXED = "mixed"
MODEL_SCORES = {
    "slam_forest": STEM_MARGIN,
    "geometric_forest": CROWN_MARGIN,
    "axis_forest": CROWN_MARGIN,
    "csf_voronoi_forest": CROWN_MARGIN,
}
SCORE_KINDS = frozenset((*MODEL_SCORES.values(), MIXED))
LOW_CONFIDENCE = 0.55


def is_low_confidence(value: float, kind: str, threshold: float = LOW_CONFIDENCE) -> bool:
    # Geometric margins and averages across unlike fields have no probability cutoff.
    return kind not in SCORE_KINDS and value < threshold


def prediction_scores(model_id, ids, protected=None, previous=None):
    """Full runs start clean; a supplement only inherits provenance for protected IDs."""
    kind = MODEL_SCORES.get(model_id)
    if protected is None:
        return {int(i): kind for i in np.unique(ids) if i > 0} if kind else {}
    previous = previous or {}
    kept = {int(i) for i in np.unique(ids[protected]) if i > 0}
    result = {i: previous[i] for i in kept if i in previous}
    if kind or result:
        for i in np.unique(ids[~protected]):
            if i <= 0:
                continue
            if i in kept and kind != result.get(i):
                result[int(i)] = MIXED
            elif kind:
                result[int(i)] = kind
    return result
