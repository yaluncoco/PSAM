"""Robust multi-height stem tracking. No existing annotations enter the fit."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _sections(xy, height, seed):
    # One vote per height band, not per laser return. Dense passes should not
    # overpower the upper stem. Use trimmed circle fits to handle partial arcs.
    h = np.floor((height - 0.5) / 0.45).astype(int)
    rings = []
    for band in range(9):
        sub = xy[h == band] - seed
        if len(sub) < 6:
            continue
        if len(sub) > 400:
            sub = sub[:: (len(sub) + 399) // 400]
        center = np.median(sub, axis=0)
        radius = np.median(np.linalg.norm(sub - center, axis=1))
        for _ in range(3):
            d = np.linalg.norm(sub - center, axis=1)
            keep = np.abs(d - radius) <= max(0.04, np.percentile(np.abs(d - radius), 68))
            if keep.sum() < 5:
                break
            a, b = sub[keep].T
            sol, _, rank, _ = np.linalg.lstsq(
                np.column_stack((2 * a, 2 * b, np.ones_like(a))), a * a + b * b, rcond=None
            )
            if rank < 3:
                break
            center = sol[:2]
            radius = np.sqrt(max(0, sol[2] + center @ center))
        if not 0.025 < radius < 0.49 or np.linalg.norm(center) > 0.59:
            continue
        residual = np.abs(np.linalg.norm(sub - center, axis=1) - radius)
        support = (residual < max(0.043, 0.21 * radius)).mean()
        if support >= 0.42:
            rings.append((0.725 + band * 0.45, *center, radius, support))
    if len(rings) < 4:
        return None
    z, x, y, r, q = np.array(rings).T
    points = np.column_stack((x, y))
    a, b = np.triu_indices(len(z), k=1)
    slope = np.median((points[b] - points[a]) / (z[b] - z[a])[:, None], axis=0)
    intercept = np.median(points - (z[:, None] - 1.35) * slope, axis=0)
    err = np.linalg.norm(points - intercept - (z[:, None] - 1.35) * slope, axis=1)
    keep = (err < 0.108) & (np.abs(r - np.median(r)) < 0.085)
    if keep.sum() < 4 or np.ptp(z[keep]) < 1.34 or np.linalg.norm(slope) > 0.33:
        return None
    base, slope = np.linalg.lstsq(np.column_stack((np.ones(keep.sum()), z[keep] - 1.35)), points[keep], rcond=None)[
        0
    ]
    score = q[keep].sum()
    if score < 2.7:
        return None
    # Suppress extrapolation of jitter on near-vertical stems.
    if score < 4.2 or np.linalg.norm(slope) < 0.095 or np.ptp(z[keep]) < 2.6:
        return None
    slope *= min(1.0, score / 5.0)
    return seed + base, slope, score


def track_stems(xy, height, seeds):
    low = (height >= 0.5) & (height < 4.55)
    pts = xy[low]
    heights = height[low]
    index = cKDTree(pts)
    candidates = []
    for seed in seeds:
        rows = index.query_ball_point(seed, 0.61)
        result = _sections(pts[rows].astype(np.float64), heights[rows], seed) if len(rows) >= 24 else None
        # A missing ring is not evidence that the tree is absent. Occluded
        # stems keep their stable vertical baseline instead of donating an
        # entire crown to their nearest neighbour.
        if result is None:
            candidates.append((seed, np.zeros(2), 0))
        else:
            candidates.append(result)
    bases, slopes, _ = zip(*candidates)
    return np.asarray(bases, dtype=np.float32), np.asarray(slopes, dtype=np.float32)


def assign_by_height(xy, heights, seeds, slopes, strength):
    """Bound extrapolation in high crowns; batch each layer for a bounded memory footprint."""
    level = np.floor(np.clip(heights, 0, 25) * 2).astype(np.int32)
    order = np.argsort(level, kind="stable")
    bins = np.bincount(level)
    d1 = np.empty(len(xy), np.float32)
    d2 = np.full(len(xy), 999.0, np.float32)
    nearest = np.zeros(len(xy), np.int32)
    offset = 0
    for k, size in enumerate(bins):
        if not size:
            continue
        rows = order[offset : offset + size]
        offset += size
        delta = (k * 0.5 + 0.25 - 1.35) * slopes * strength
        delta *= np.minimum(1, 2 / np.maximum(0.0001, np.linalg.norm(delta, axis=1)))[:, None]
        centers = seeds + delta
        if len(centers) == 1:
            d1[rows] = np.linalg.norm(xy[rows] - centers[0], axis=1)
        else:
            d, ids = cKDTree(centers).query(xy[rows], k=2, workers=1 if size < 50000 else 4)
            d1[rows], d2[rows] = d.T
            nearest[rows] = ids[:, 0]
    return d1, d2, nearest
