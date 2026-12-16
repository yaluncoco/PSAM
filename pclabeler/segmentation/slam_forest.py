"""Standalone port of the forestry archive's CSF / stem verification / grid assignment.

This is the numerical pipeline from 03_林业参数提取/forest_params.py, not the
workstation's adaptive crown-radius CSF model. No reference installation needed.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
from .forest_baseline import SegmentationOutput, _emit


def _grid_shape(xy, cell, limit):
    sx, sy = np.ptp(xy, axis=0)
    nx = max(2, math.ceil(sx / cell) + 1)
    ny = max(2, math.ceil(sy / cell) + 1)
    if nx * ny > limit:
        raise ValueError(f"请求的格网超过 {limit:,} 格，请增大分辨率或按样地分块。")
    return ny, nx


def cloth_terrain(xyz, res=0.30, threshold=0.30, iterations=500, progress=None):
    """Collision surface, four-neighbour springs, bilinear sampling and two mean passes."""
    ny, nx = _grid_shape(xyz[:, :2], res, 3_000_000)
    x, y, z = xyz.T
    x0 = x.min()
    y0 = y.min()
    fx = (x - x0) / res
    fy = (y - y0) / res
    ix = fx.astype(np.int32)
    iy = fy.astype(np.int32)
    key = iy * nx + ix
    base = np.full(nx * ny, np.inf)
    np.minimum.at(base, key, z)
    base = base.reshape(ny, nx)
    valid = np.isfinite(base)
    top = float(z.max())
    for _ in range(4):
        finite = np.isfinite(base)
        if finite.all():
            break
        p = np.pad(np.where(finite, base, 0), 1, mode="edge")
        f = np.pad(finite, 1, mode="edge")
        total = np.zeros_like(base)
        n = np.zeros_like(base, dtype=np.uint8)
        for i, j in ((0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (0, 2), (2, 0), (2, 2)):
            total += p[i : i + ny, j : j + nx]
            n += f[i : i + ny, j : j + nx]
        np.divide(total, n, out=base, where=~finite & (n > 0))
    base[~np.isfinite(base)] = top
    cloth = np.where(valid, top, base)
    free = valid.copy()
    fall = max(res * 0.02, max(0.001, top - base.min()) / iterations * 1.2)
    padded = np.empty((ny + 2, nx + 2))
    padded[1:-1, 1:-1] = cloth
    cloth = padded[1:-1, 1:-1]
    for i in range(iterations):
        np.subtract(cloth, fall, out=cloth, where=free)
        free &= cloth >= base
        np.maximum(cloth, base, out=cloth)
        if not free.any():
            break
        padded[0, 1:-1] = cloth[0]
        padded[-1, 1:-1] = cloth[-1]
        padded[1:-1, 0] = cloth[:, 0]
        padded[1:-1, -1] = cloth[:, -1]
        mean = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) * 0.25
        np.add(cloth, 0.5 * (mean - cloth), out=cloth, where=free)
        np.maximum(cloth, base, out=cloth)
        if i % 40 == 0:
            _emit(progress, 4 + int(i * 26 / iterations), "SLAM  ·  布料下落与碰撞约束")
    ix = np.minimum(ix, nx - 2)
    iy = np.minimum(iy, ny - 2)
    fx -= ix
    fy -= iy

    def sample(a):
        return (a[iy, ix] * (1 - fx) + a[iy, ix + 1] * fx) * (1 - fy) + (
            a[iy + 1, ix] * (1 - fx) + a[iy + 1, ix + 1] * fx
        ) * fy

    ground = np.abs(z - sample(cloth)) <= threshold
    n = np.bincount(key[ground], minlength=nx * ny)
    sums = np.bincount(key[ground], weights=z[ground], minlength=nx * ny)
    grid = cloth.copy()
    np.divide(sums, n, out=grid.ravel(), where=n > 0)
    # Preserve the source's accumulation order: top points can lie exactly on a slice boundary.
    for _ in range(2):
        p = np.pad(grid, 1, mode="edge")
        grid = sum(p[i : i + ny, j : j + nx] for i in range(3) for j in range(3)) / 9
    return sample(grid)


def _components(occupied):
    # Preserve the archive's traversal order (also determines ties in the seed ranking).
    y, x = np.where(occupied)
    m = len(x)
    ids = np.full(occupied.shape, -1, np.int32)
    ids[y, x] = np.arange(m)
    parent = np.arange(m, dtype=np.int32)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for dy, dx in [(0, 1), (1, -1), (1, 0), (1, 1)]:
        xx = x + dx
        yy = y + dy
        idx = np.flatnonzero((xx >= 0) & (xx < occupied.shape[1]) & (yy < occupied.shape[0]))
        targets = ids[yy[idx], xx[idx]]
        connected = targets >= 0
        for a, b in zip(idx[connected], targets[connected]):
            parent[root(b)] = root(a)
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    return x, y, np.unique(parent, return_inverse=True)[1]


def detect_stems(xyzn, low=0.30, high=2.30, voxel=0.04, iterations=5):
    band = xyzn[(xyzn[:, 2] >= low) & (xyzn[:, 2] <= high)]
    if len(band) < 100:
        return np.empty((0, 2))
    cell = max(voxel * 4, 0.12)
    xy = band[:, :2]
    origin = xy.min(0) - 1e-6
    ny, nx = _grid_shape(xy, cell, 8_000_000)
    ix, iy = ((xy - origin) / cell).astype(np.int32).T
    nx = max(nx, int(ix.max()) + 1)
    ny = max(ny, int(iy.max()) + 1)
    keys = iy * nx + ix
    total = nx * ny
    counts = np.bincount(keys, minlength=total)
    lo = np.full(total, np.inf)
    hi = np.full(total, -np.inf)
    np.minimum.at(lo, keys, band[:, 2])
    np.maximum.at(hi, keys, band[:, 2])
    span = hi - lo
    minimum = int(np.clip(np.median(counts[counts > 0]) * 0.5, 2, 40))
    fraction = 0.60
    for _ in range(iterations):
        keep = (span >= fraction * (high - low)) & (counts >= minimum)
        if keep.sum() >= 6:
            break
        fraction = max(0.30, fraction - 0.05)
        minimum = max(5, int(minimum * 0.85))
    else:
        return np.empty((0, 2))
    x, y, groups = _components(keep.reshape(ny, nx))
    weight = counts[y * nx + x]
    mass = np.bincount(groups, weights=weight).astype(np.int64)
    centers = origin + cell * np.column_stack(
        [np.bincount(groups, weights=(v + 0.5) * weight) / mass for v in (x, y)]
    )
    if len(centers) > 100_000:
        raise ValueError("树干候选过多，请提高树干体素大小或分块处理。")
    index = cKDTree(centers)
    taken = np.zeros(len(mass), bool)
    merged = []
    for i in np.argsort(-mass):
        if taken[i]:
            continue
        ids = np.asarray(index.query_ball_point(centers[i], r=np.nextafter(0.35, 0)), dtype=int)
        ids = ids[~taken[ids]]
        taken[ids] = True
        merged.append(np.average(centers[ids], weights=mass[ids], axis=0))
    return np.asarray(merged)


def dual_section(xy, seed, *, min_r=0.03, max_r=0.30, accuracy=0.05, rng=None):
    """The archive's median-radius and RANSAC dual estimate; not a certified DBH."""
    delta = xy.astype(np.float64) - seed
    d = np.linalg.norm(delta, axis=1)
    pick = d <= min(1.8 * max_r, 0.60)
    delta = delta[pick]
    d = d[pick]
    if len(d) < 6:
        return None
    med = float(np.median(d))
    if not min_r <= med <= max_r:
        return None
    rng = rng if rng is not None else np.random.default_rng(7)
    # Same draws as the reference. Compute all circle candidates in one vectorized batch.
    idx = np.array([rng.choice(len(d), 3, replace=False) for _ in range(250)])
    a, b, c = delta[idx.T]
    u = b - a
    v = c - a
    det = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    good = np.abs(det) >= 1e-9
    u, v, a, det = u[good], v[good], a[good], det[good]
    uu = (u * u).sum(1)
    vv = (v * v).sum(1)
    vec = np.column_stack([v[:, 1] * uu - u[:, 1] * vv, u[:, 0] * vv - v[:, 0] * uu]) / det[:, None]
    radius = np.linalg.norm(vec, axis=1)
    good = (radius >= min_r) & (radius <= max_r)
    centers = (a + vec)[good]
    radius = radius[good]
    if len(radius):
        votes = np.zeros(len(radius), dtype=np.int64)
        for start in range(0, len(d), 2048):
            q = delta[start : start + 2048]
            residual = np.abs(
                np.hypot(centers[:, 0, None] - q[:, 0], centers[:, 1, None] - q[:, 1]) - radius[:, None]
            )
            votes += (residual <= accuracy).sum(1)
        best = votes.argmax()
        r = float(radius[best])
        center = centers[best]
        inlier = np.abs(np.linalg.norm(delta - center, axis=1) - r) <= accuracy
        pts = delta[inlier]
        if len(pts) >= 6:
            A = np.column_stack([2 * pts, np.ones(len(pts))])
            s, _, rank, _ = np.linalg.lstsq(A, (pts**2).sum(1), rcond=None)
            rr = math.sqrt(max(0, float(s[2] + s[:2] @ s[:2])))
            if rank == 3 and min_r <= rr <= max_r:
                center = s[:2]
                r = rr
        err = np.abs(np.linalg.norm(pts - center, axis=1) - r)
        if len(err) and np.linalg.norm(center) <= 0.18 and 0.6 * med <= r <= 1.6 * med:
            return dict(
                diameter=2 * r,
                inlier=float(inlier.mean()),
                error=float(err.mean()),
                rmse=float(np.sqrt(np.mean(err**2))),
                method="RANSAC",
                n=len(d),
            )
    err = np.abs(d - med)
    ok = err <= max(accuracy, 0.03)
    return dict(
        diameter=2 * med,
        inlier=float(ok.mean()),
        error=float(np.median(err)),
        rmse=float(np.sqrt(np.mean(err[ok] ** 2))) if ok.any() else None,
        method="中位半径",
        n=len(d),
    )


def verify_seeds(xyzn, seeds, cfg, progress=None):
    xy = xyzn[np.abs(xyzn[:, 2] - 1.30) <= 0.12, :2]
    index = cKDTree(xy)
    rng = np.random.default_rng(7)
    fits = []
    passed = []
    for i, seed in enumerate(seeds):
        if i % max(1, len(seeds) // 25) == 0:
            _emit(progress, 44 + int(30 * i / len(seeds)), f"SLAM  ·  验证树干截面 {i + 1} / {len(seeds)}")
        rows = index.query_ball_point(seed, min(1.8 * cfg["max_radius"], 0.60), return_sorted=True)
        fit = dual_section(
            xy[rows], seed, min_r=cfg["min_radius"], max_r=cfg["max_radius"], accuracy=cfg["fit_accuracy"], rng=rng
        )
        fits.append(fit)
        if fit and fit["inlier"] >= cfg["min_inlier"] and fit["error"] <= max(cfg["fit_accuracy"] * 1.5, 0.02):
            passed.append(i)
    if cfg["verify_dbh"] and len(passed) >= 3:
        return seeds[passed], [fits[i] for i in passed], len(passed)
    return seeds, fits, len(passed)


def grid_assign(xy, seeds, cell):
    """Voronoi grid. Radius from the median nearest-trunk spacing, never an unbounded assignment."""
    tree = cKDTree(seeds)
    radius = 8.0
    if len(seeds) >= 4:
        radius = float(np.clip(np.median(tree.query(seeds, k=2)[0][:, 1]) * 1.6, 3, 25))
    origin = xy.min(0)
    ij = ((xy - origin) / cell).astype(np.int64)
    nx = ij[:, 0].max() + 1
    occupied, inverse = np.unique(ij[:, 1] * nx + ij[:, 0], return_inverse=True)
    centers = origin + (np.c_[occupied % nx, occupied // nx] + 0.5) * cell
    dist, nearest = tree.query(centers, k=2, workers=-1)
    selected = np.where(dist[:, 0] <= radius, nearest[:, 0], -1)
    conf = 1 - dist[:, 0] / np.maximum(dist[:, 1], 1e-8)
    return selected[inverse], conf[inverse]


def run_slam_forest(cloud, cfg, protected_mask=None, progress_cb=None):
    if cfg["stem_low"] >= cfg["stem_high"] or cfg["min_radius"] >= cfg["max_radius"]:
        raise ValueError("树干带上限和最大半径必须大于各自下限。")
    for name in (
        "cloth_res",
        "iterations",
        "stem_voxel",
        "stem_iter",
        "min_radius",
        "max_radius",
        "fit_accuracy",
        "ground_threshold",
        "stem_low",
        "stem_high",
        "assign_cell",
        "min_points",
    ):
        if not np.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError("无效的 SLAM 参数：" + name)
    if not 0.02 <= cfg.get("slice_thickness", 0.1) <= 1:
        raise ValueError("冠体积分层须在 0.02–1.0 m 之间。")
    if not 0 < cfg["min_inlier"] <= 1:
        raise ValueError("最低内点率须在 (0, 1]。")
    for key in ("iterations", "stem_iter", "min_points"):
        if not float(cfg[key]).is_integer():
            raise ValueError("迭代数与点数必须为正整数。")
    n = cloud.num_points
    protected = np.zeros(n, bool) if protected_mask is None else np.asarray(protected_mask, bool)
    if protected.shape != (n,):
        raise ValueError("保护掩码维度错误。")
    valid = np.isfinite(cloud.xyz).all(1) & ~cloud.outlier_mask
    ids = np.where(protected, cloud.instance_id, 0).astype(np.int32)
    sem = np.where(protected, cloud.semantic_id, 0).astype(np.int32)
    conf = np.where(protected, cloud.confidence, 0).astype(np.float32)
    noise = ~valid & ~protected
    sem[noise] = cfg.get("noise_semantic_id", 6)

    def empty(reason):
        _emit(progress_cb, 100, reason)
        return SegmentationOutput(ids, sem, conf, 0, reason)

    if not np.any(valid & ~protected):
        return empty("SLAM  ·  没有待分割的有效点")
    _emit(progress_cb, 2, "SLAM  ·  估计地面")
    rows = np.flatnonzero(valid)
    xyz = cloud.xyz[rows].astype(np.float64)
    ground = np.full(n, np.nan, np.float64)
    terrain = (
        xyz[:, 2].min()
        if cfg["normalized"]
        else cloth_terrain(xyz, cfg["cloth_res"], cfg["ground_threshold"], int(cfg["iterations"]), progress_cb)
    )
    ground[rows] = terrain
    xyz[:, 2] -= terrain
    active = ~protected[rows]
    low = rows[active & (xyz[:, 2] <= 0.3)]
    sem[low] = cfg.get("ground_semantic_id", 2)
    conf[low] = 0.9
    _emit(progress_cb, 36, "SLAM  ·  高度跨度与八邻域树干聚类")
    free = xyz[active] if protected_mask is not None else xyz
    seeds = detect_stems(free, cfg["stem_low"], cfg["stem_high"], cfg["stem_voxel"], int(cfg["stem_iter"]))
    if not len(seeds):
        return empty("SLAM  ·  没有足够的竖向树干回波，请检查切片高度")
    candidates = len(seeds)
    seeds, fits, passed = verify_seeds(free, seeds, cfg, progress_cb)
    _emit(progress_cb, 79, "SLAM  ·  最近树干网格分配")
    use = active & (xyz[:, 2] > 0.3)
    idx = rows[use]
    if not len(idx):
        return empty("SLAM  ·  没有离地 0.3 m 以上的有效点")
    assignment, quality = grid_assign(xyz[use, :2], seeds, cfg["assign_cell"])
    ok = assignment >= 0
    count = np.bincount(assignment[ok], minlength=len(seeds))
    keep = count >= cfg["min_points"]
    start = cloud.next_instance_id() if protected.any() else 1
    if int(keep.sum()) + start - 1 > np.iinfo(np.int32).max:
        raise ValueError("实例编号已超限。")
    remap = np.zeros(len(seeds), np.int32)
    remap[keep] = np.arange(keep.sum()) + start
    selected = idx[ok]
    ids[selected] = remap[assignment[ok]]
    tag = ids[selected] > 0
    sem[selected[tag]] = cfg.get("tree_semantic_id", 1)
    conf[selected[tag]] = quality[ok][tag]
    hints = {int(remap[i]): dict(seed=seeds[i].tolist(), fit=fits[i]) for i in np.flatnonzero(keep)}
    msg = f"SLAM 单木  ·  {len(hints)} 株，树干验证 {passed}/{candidates}"
    if cfg["verify_dbh"] and passed < 3:
        msg += "，按档案保留未验证候选"
    _emit(progress_cb, 100, msg)
    return SegmentationOutput(ids, sem, conf, len(hints), msg, analysis_ground=ground, stem_hints=hints)
