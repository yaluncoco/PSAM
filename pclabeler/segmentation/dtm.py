"""Digital Terrain Model (DTM) estimation, AGL heights, and high-altitude outlier filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter


@dataclass
class DTMResult:
    """Grid-based DTM model and per-point Above-Ground Level (AGL) heights."""

    grid_z: np.ndarray  # (ny, nx) float32 ground elevation in local Z
    x_min: float
    y_min: float
    cell_size: float
    ground_z: np.ndarray  # (N,) float32 interpolated ground elevation per point
    agl: np.ndarray  # (N,) float32 z - ground_z


def build_dtm(
    xyz: np.ndarray,
    cell_size: float = 1.5,
    smooth_size: int = 3,
    low_percentile_guard: bool = True,
) -> DTMResult:
    """Build a robust grid-minimum DTM from local float32 xyz coordinates.

    Handles sparse/empty grid cells via nearest-neighbor Euclidean fill and
    removes single-point low-Z pit noise via median filtering.
    """
    n = len(xyz)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return DTMResult(np.zeros((1, 1), dtype=np.float32), 0.0, 0.0, cell_size, empty, empty)

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    x_min = float(x.min())
    y_min = float(y.min())
    x_max = float(x.max())
    y_max = float(y.max())

    cs = max(0.25, float(cell_size))
    nx = max(1, int(np.floor((x_max - x_min) / cs)) + 1)
    ny = max(1, int(np.floor((y_max - y_min) / cs)) + 1)
    # Guard against extreme aspect / huge sparse outlier extent
    if nx * ny > 4_000_000:
        scale = np.sqrt((nx * ny) / 2_000_000.0)
        cs *= float(scale)
        nx = max(1, int(np.floor((x_max - x_min) / cs)) + 1)
        ny = max(1, int(np.floor((y_max - y_min) / cs)) + 1)

    ix = np.clip(((x - x_min) / cs).astype(np.int32), 0, nx - 1)
    iy = np.clip(((y - y_min) / cs).astype(np.int32), 0, ny - 1)
    cell_idx = iy * nx + ix

    # Ignore extreme low-Z outliers below 0.1st percentile when computing cell minimum
    if low_percentile_guard and n > 1000:
        z_floor = float(np.percentile(z, 0.1)) - 1.5
        valid_mask = z >= z_floor
    else:
        valid_mask = np.ones(n, dtype=bool)

    grid_flat = np.full(nx * ny, np.inf, dtype=np.float32)
    np.minimum.at(grid_flat, cell_idx[valid_mask], z[valid_mask])
    grid = grid_flat.reshape(ny, nx)

    missing = ~np.isfinite(grid)
    if np.all(missing):
        grid.fill(float(np.min(z)))
    elif np.any(missing):
        # Fill empty cells from nearest valid ground cell
        _, nearest_indices = distance_transform_edt(missing, return_indices=True)
        grid = grid[nearest_indices[0], nearest_indices[1]]

    if smooth_size >= 3 and min(nx, ny) >= 3:
        grid = median_filter(grid, size=smooth_size, mode="nearest").astype(np.float32)

    # Bilinear interpolation at point locations
    fx = np.clip((x - x_min) / cs, 0.0, max(0.0, nx - 1.0001))
    fy = np.clip((y - y_min) / cs, 0.0, max(0.0, ny - 1.0001))
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    wx = fx - x0
    wy = fy - y0

    z00 = grid[y0, x0]
    z10 = grid[y0, x1]
    z01 = grid[y1, x0]
    z11 = grid[y1, x1]

    ground_z = (
        z00 * (1.0 - wx) * (1.0 - wy)
        + z10 * wx * (1.0 - wy)
        + z01 * (1.0 - wx) * wy
        + z11 * wx * wy
    ).astype(np.float32)

    agl = (z - ground_z).astype(np.float32)
    return DTMResult(
        grid_z=grid,
        x_min=x_min,
        y_min=y_min,
        cell_size=cs,
        ground_z=ground_z,
        agl=agl,
    )


def detect_high_altitude_outliers(
    xyz: np.ndarray,
    agl: np.ndarray | None = None,
    bin_size_m: float = 1.0,
    empty_gap_m: float = 4.0,
    max_agl_cap_m: float = 60.0,
) -> Tuple[np.ndarray, float]:
    """Detect stray high-altitude noise points above the main canopy/scene.

    In handheld SLAM scans (e.g., GoSLAM T100i), sparse high-altitude sky/ghost
    points appear well above the canopy (e.g., 77.6m vs 51m canopy) and corrupt
    single-tree height computation.

    Strategy:
    1. Build 1m vertical histogram of AGL (or Z - Z_p01).
    2. Above the 98.5th percentile height, find the first vertical gap of
       `empty_gap_m` consecutive sparse/empty bins (< 0.015% of points per bin).
    3. Flag points above that gap OR above `max_agl_cap_m` (if scene 99th pct is much lower).

    Returns:
        (outlier_mask, detected_z_cutoff_agl)
    """
    n = len(xyz)
    if n < 100:
        return np.zeros(n, dtype=bool), float("inf")

    if agl is None:
        h = (xyz[:, 2] - float(np.percentile(xyz[:, 2], 1.0))).astype(np.float32)
    else:
        h = agl

    p985 = float(np.percentile(h, 98.5))
    p999 = float(np.percentile(h, 99.9))
    h_max = float(h.max())

    # If top tail is tight, no obvious high-altitude outliers
    if h_max - p985 < empty_gap_m and h_max < max_agl_cap_m:
        return np.zeros(n, dtype=bool), h_max + 1.0

    b_min = max(0.0, float(np.floor(min(0.0, float(h.min())))))
    b_max = float(np.ceil(h_max)) + bin_size_m
    nbins = max(4, int(np.ceil((b_max - b_min) / bin_size_m)))
    if nbins > 5000:
        bin_size_m = (b_max - b_min) / 2000.0
        nbins = 2000

    counts, edges = np.histogram(h, bins=nbins, range=(b_min, b_max))
    # Sparse threshold: at most 0.01% of total points (and at least 3 points)
    sparse_thresh = max(3, int(n * 0.0001))
    start_bin = int(np.searchsorted(edges, max(p985, 3.0)))
    gap_bins = max(2, int(np.ceil(empty_gap_m / bin_size_m)))

    cutoff = float("inf")
    consec = 0
    for i in range(start_bin, len(counts)):
        if counts[i] <= sparse_thresh:
            consec += 1
            if consec >= gap_bins:
                cutoff = float(edges[i - gap_bins + 1])
                break
        else:
            consec = 0

    # Also protect against sparse isolated extreme points far above p999
    if np.isinf(cutoff) and p999 < max_agl_cap_m and h_max > max(max_agl_cap_m, p999 + 8.0):
        cutoff = max(max_agl_cap_m, p999 + 5.0)

    if np.isinf(cutoff):
        return np.zeros(n, dtype=bool), h_max + 1.0

    mask = h > cutoff
    # Safety check: never flag more than 2% of the entire scene as high-altitude outliers
    if mask.sum() > n * 0.02:
        return np.zeros(n, dtype=bool), h_max + 1.0

    return mask, cutoff
