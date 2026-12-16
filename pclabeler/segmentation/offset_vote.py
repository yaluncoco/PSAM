"""Decode TreeLearn offsets by voting for distinct stems rather than chaining adjacent cores."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter
from scipy.spatial import cKDTree


def offset_vote_proposals(cache):
    """One working-row candidate map per encoded plot. Zero means no reliable vote."""
    xyz = cache.shifted_xyz
    prob = cache.tree_prob
    votes = (prob > 0.50) & (np.abs(cache.offsets[:, 2]) < 4.0) & (cache.verticality > 0.50)
    core = xyz[votes, :2]
    empty = np.zeros(cache.num_points, np.int32)
    if len(core) < 25 or not np.isfinite(core).all():
        return empty
    # 15 cm bins, ~19 cm smoothing. Maxima stay separate even when a line
    # of scattered high-verticality branches connects two neighbouring stems.
    origin = core.min(axis=0) - 0.25
    step = 0.15
    if np.prod(np.ceil((core.max(axis=0) - origin) / step) + 3) > 8_000_000:
        return empty
    cell = np.floor((core - origin) / step).astype(np.int32)
    grid = np.zeros(cell.max(axis=0) + 3, np.float32)
    np.add.at(grid, tuple(cell.T), 1.0)
    smoothed = gaussian_filter(grid, 1.25)
    maxima = (smoothed == maximum_filter(smoothed, size=13)) & (smoothed >= 6.0)
    components, n = label(maxima, np.ones((3, 3), np.uint8))
    if not n:
        return empty
    coords = np.argwhere(maxima)
    unique = np.unique(components[maxima], return_index=True)[1]
    centers = origin + (coords[unique] + 0.5) * step
    index = cKDTree(centers)
    vox = np.zeros(len(xyz), np.int32)
    for start in range(0, len(xyz), 250000):
        rows = np.flatnonzero(prob[start : start + 250000] > 0.45) + start
        if not len(rows):
            continue
        distance, ids = index.query(xyz[rows, :2], distance_upper_bound=3.0, workers=4)
        ok = np.isfinite(distance)
        vox[rows[ok]] = ids[ok] + 1
    return vox[cache.vox_inv]


def stem_proposals(cache, first):
    """Stem votes describe low cores. High clicks use the feature decoder and CHM instead."""
    return cache.vote_proposals if 0.35 <= cache.agl[first] <= 4.0 else None
