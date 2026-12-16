"""Synthetic MLS forest & general 3D scene generator (for built-in 1-click demo and automated tests)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.dtm import build_dtm, detect_high_altitude_outliers


def generate_synthetic_forest_scene(
    num_trees: int = 12,
    seed: int = 42,
    include_high_outliers: bool = True,
    world_origin: Tuple[float, float, float] = (500120.0, 4425600.0, 34.7),
) -> Tuple[PointCloudData, np.ndarray]:
    """Generate a realistic synthetic MLS forest plot (12 trees + shrubs + undulating ground + optional high outliers).

    Returns:
        (cloud, gt_instance_id) where gt_instance_id has ground-truth tree IDs 1..num_trees (0 for ground/shrub/outlier).
    """
    rng = np.random.default_rng(seed)

    xyz_list = []
    rgb_list = []
    gt_list = []

    # 1. Undulating terrain ground (36m x 36m)
    n_ground = 30_000
    gx = rng.uniform(0.0, 36.0, n_ground)
    gy = rng.uniform(0.0, 36.0, n_ground)
    gz = 0.45 * np.sin(gx * 0.14) + 0.35 * np.cos(gy * 0.12) + rng.normal(0.0, 0.04, n_ground)
    xyz_list.append(np.column_stack([gx, gy, gz]))
    g_rgb = np.column_stack(
        [
            rng.integers(105, 145, n_ground),
            rng.integers(85, 118, n_ground),
            rng.integers(55, 85, n_ground),
        ]
    ).astype(np.uint8)
    rgb_list.append(g_rgb)
    gt_list.append(np.zeros(n_ground, dtype=np.int32))

    # 2. Place well-spaced trees on a jittered grid
    cols = int(np.ceil(np.sqrt(num_trees)))
    rows = int(np.ceil(num_trees / cols))
    tree_centers = []
    tid = 0
    for r in range(rows):
        for c in range(cols):
            if tid >= num_trees:
                break
            tid += 1
            tx = 4.5 + c * (27.0 / max(1, cols - 1)) + rng.uniform(-1.1, 1.1)
            ty = 4.5 + r * (27.0 / max(1, rows - 1)) + rng.uniform(-1.1, 1.1)
            tree_centers.append((tx, ty))
            tz0 = 0.45 * np.sin(tx * 0.14) + 0.35 * np.cos(ty * 0.12)

            tree_h = float(rng.uniform(11.0, 19.5))
            trunk_r = float(rng.uniform(0.14, 0.28))
            crown_base_h = tree_h * float(rng.uniform(0.32, 0.44))
            crown_r = float(rng.uniform(1.8, 3.1))

            # Trunk cylinder points (dense, realistic handheld MLS trunk returns)
            n_trunk = 1600
            th = rng.uniform(0.0, 2.0 * np.pi, n_trunk)
            zh = rng.uniform(0.15, crown_base_h + 2.5, n_trunk)
            taper = trunk_r * (1.0 - 0.45 * (zh / max(tree_h, 1.0)))
            rr = taper + rng.normal(0.0, 0.025, n_trunk)
            tx_pts = tx + rr * np.cos(th)
            ty_pts = ty + rr * np.sin(th)
            tz_pts = tz0 + zh
            xyz_list.append(np.column_stack([tx_pts, ty_pts, tz_pts]))
            t_rgb = np.column_stack(
                [
                    rng.integers(95, 135, n_trunk),
                    rng.integers(68, 96, n_trunk),
                    rng.integers(45, 70, n_trunk),
                ]
            ).astype(np.uint8)
            rgb_list.append(t_rgb)
            gt_list.append(np.full(n_trunk, tid, dtype=np.int32))

            # Ellipsoidal / conical crown points
            n_crown = 4500
            u = rng.uniform(-1.0, 1.0, n_crown)
            phi = rng.uniform(0.0, 2.0 * np.pi, n_crown)
            rad_scale = rng.uniform(0.35, 1.0, n_crown) ** 0.5
            horiz = np.sqrt(np.maximum(0.0, 1.0 - u * u)) * rad_scale
            crown_mid_z = 0.5 * (crown_base_h + tree_h)
            crown_half_h = 0.5 * (tree_h - crown_base_h)
            cx_pts = tx + crown_r * horiz * np.cos(phi) + rng.normal(0.0, 0.12, n_crown)
            cy_pts = ty + crown_r * horiz * np.sin(phi) + rng.normal(0.0, 0.12, n_crown)
            cz_pts = tz0 + crown_mid_z + crown_half_h * u + rng.normal(0.0, 0.12, n_crown)
            xyz_list.append(np.column_stack([cx_pts, cy_pts, cz_pts]))
            c_rgb = np.column_stack(
                [
                    rng.integers(32, 78, n_crown),
                    rng.integers(105, 175, n_crown),
                    rng.integers(32, 74, n_crown),
                ]
            ).astype(np.uint8)
            rgb_list.append(c_rgb)
            gt_list.append(np.full(n_crown, tid, dtype=np.int32))

    # 3. Low shrubs between trees (< 1.5m height)
    for _ in range(8):
        sx = rng.uniform(2.0, 34.0)
        sy = rng.uniform(2.0, 34.0)
        if any(np.hypot(sx - tx, sy - ty) < 2.4 for tx, ty in tree_centers):
            continue
        sz0 = 0.45 * np.sin(sx * 0.14) + 0.35 * np.cos(sy * 0.12)
        ns = 350
        s_xyz = np.column_stack(
            [
                sx + rng.normal(0.0, 0.45, ns),
                sy + rng.normal(0.0, 0.45, ns),
                sz0 + rng.uniform(0.25, 1.35, ns),
            ]
        )
        xyz_list.append(s_xyz)
        s_rgb = np.column_stack(
            [
                rng.integers(85, 130, ns),
                rng.integers(135, 185, ns),
                rng.integers(40, 75, ns),
            ]
        ).astype(np.uint8)
        rgb_list.append(s_rgb)
        gt_list.append(np.zeros(ns, dtype=np.int32))

    # 4. Optional high-altitude SLAM outliers (mimicking 77.6m points above 51m canopy)
    if include_high_outliers:
        n_out = 25
        ox = rng.uniform(5.0, 31.0, n_out)
        oy = rng.uniform(5.0, 31.0, n_out)
        oz = rng.uniform(35.0, 44.0, n_out)
        xyz_list.append(np.column_stack([ox, oy, oz]))
        rgb_list.append(np.full((n_out, 3), 210, dtype=np.uint8))
        gt_list.append(np.zeros(n_out, dtype=np.int32))

    xyz = np.vstack(xyz_list).astype(np.float32)
    rgb = np.vstack(rgb_list).astype(np.uint8)
    gt = np.concatenate(gt_list).astype(np.int32)

    dtm = build_dtm(xyz, cell_size=1.5)
    outlier_mask, _ = detect_high_altitude_outliers(xyz, agl=dtm.agl)

    cloud = PointCloudData(
        xyz=xyz,
        origin=np.array(world_origin, dtype=np.float64),
        rgb=rgb,
        source_path="demo://synthetic_mls_forest_12trees",
        original_point_count=len(xyz),
        voxel_size=0.0,
        outlier_mask=outlier_mask,
        ground_z=dtm.ground_z,
    )
    return cloud, gt
