"""Single-tree and general 3D object geometric metrics & SLAM quality-control checks."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.spatial import cKDTree

from pclabeler.core.data_model import InstanceRecord, PointCloudData
from .scores import LOW_CONFIDENCE, is_low_confidence


def estimate_dbh_cm(local_xy: np.ndarray, agl: np.ndarray) -> float:
    """Estimate Diameter at Breast Height (DBH at 1.15–1.50m AGL) in centimeters.

    Uses robust circle fit (Taubin / algebraic least squares with radial IQR outlier
    rejection) on trunk points near 1.3m AGL, falling back to robust XY spread.
    Returns 0.0 if insufficient trunk points exist.
    """
    band = (agl >= 1.10) & (agl <= 1.55)
    pts = local_xy[band]
    if len(pts) < 6:
        band = (agl >= 0.80) & (agl <= 2.00)
        pts = local_xy[band]
    if len(pts) < 6:
        return 0.0

    # Center around median to reject branches/noise
    cx, cy = np.median(pts[:, 0]), np.median(pts[:, 1])
    d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    # Keep trunk core within 0.65m of trunk center
    core = pts[d <= min(0.65, float(np.percentile(d, 85)) + 0.08)]
    if len(core) < 5:
        core = pts

    # Kasa / algebraic circle fit: x^2 + y^2 = 2*a*x + 2*b*y + c
    x = core[:, 0] - float(np.mean(core[:, 0]))
    y = core[:, 1] - float(np.mean(core[:, 1]))
    if len(core) >= 8:
        A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
        b = x * x + y * y
        try:
            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            a_c, b_c, c_c = float(sol[0]), float(sol[1]), float(sol[2])
            r2 = a_c * a_c + b_c * b_c + c_c
            if r2 > 1e-6:
                r = float(np.sqrt(r2))
                # Sanity check: radius between 2cm and 120cm
                if 0.02 <= r <= 1.20:
                    # Verify residuals aren't wildly larger than radius
                    radii = np.hypot(x - a_c, y - b_c)
                    if float(np.median(np.abs(radii - r))) < max(0.12, r * 0.6):
                        return round(2.0 * r * 100.0, 1)
        except Exception:
            pass

    # Fallback: robust span of core points
    span_x = float(np.percentile(core[:, 0], 92) - np.percentile(core[:, 0], 8))
    span_y = float(np.percentile(core[:, 1], 92) - np.percentile(core[:, 1], 8))
    est_m = 0.5 * (span_x + span_y)
    est_cm = float(np.clip(est_m * 100.0, 0.0, 220.0))
    return round(est_cm, 1)


def compute_instance_records(
    cloud: PointCloudData,
    double_trunk_dist_m: float = 0.95,
    low_conf_threshold: float = LOW_CONFIDENCE,
    species_map: Optional[Dict[int, str]] = None,
    note_map: Optional[Dict[int, str]] = None,
    score_kinds: Optional[Dict[int, str]] = None,
) -> List[InstanceRecord]:
    """Compute geometric attributes & QC flags for every instance (instance_id > 0).

    Uses outlier-resistant top height (excludes points marked in `cloud.outlier_mask`
    and uses 99.5th percentile guard when extreme sparse tip points exist) per §3.3 & §7.
    Also detects potential SLAM double-trunk artifacts (pairs of very close trunks).
    """
    if cloud.num_points == 0:
        return []

    inst_ids = cloud.instance_id
    pos_mask = inst_ids > 0
    if not np.any(pos_mask):
        return []

    pos_indices = np.flatnonzero(pos_mask)
    pos_ids = inst_ids[pos_indices]
    order = np.argsort(pos_ids, kind="mergesort")
    sorted_ids = pos_ids[order]
    sorted_idx = pos_indices[order]

    unique_ids, starts, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    origin = cloud.origin
    ground_z = cloud.ground_z
    outlier_mask = cloud.outlier_mask if cloud.outlier_mask is not None else np.zeros(cloud.num_points, dtype=bool)

    records: List[InstanceRecord] = []
    for uid, start, cnt in zip(unique_ids, starts, counts):
        idx = sorted_idx[start : start + cnt]
        pts = cloud.xyz[idx]
        sem_vals = cloud.semantic_id[idx]
        # Majority semantic id
        if sem_vals.size > 0:
            vals, scounts = np.unique(sem_vals, return_counts=True)
            sem_id = int(vals[np.argmax(scounts)])
        else:
            sem_id = 1

        conf_mean = float(np.mean(cloud.confidence[idx])) if idx.size > 0 else 1.0
        has_outliers = bool(np.any(outlier_mask[idx]))
        clean_pts = pts[~outlier_mask[idx]]
        if len(clean_pts) < 3:
            clean_pts = pts

        # Ground reference for this instance
        if ground_z is not None and ground_z.size == cloud.num_points:
            z_g_local = float(np.median(ground_z[idx]))
        else:
            z_g_local = float(np.percentile(clean_pts[:, 2], 2.0))

        agl = clean_pts[:, 2] - z_g_local
        # Tree/object top height (p99.5 resists stray single high points)
        if len(clean_pts) >= 40:
            z_top_local = float(np.percentile(clean_pts[:, 2], 99.5))
        else:
            z_top_local = float(clean_pts[:, 2].max())

        height_m = max(0.0, z_top_local - z_g_local)

        # Anchor XY: use lower trunk band (0.3-3.0m AGL) if present, else median XY
        trunk_band = (agl >= 0.3) & (agl <= 3.0)
        if np.sum(trunk_band) >= 5:
            cx_local = float(np.median(clean_pts[trunk_band, 0]))
            cy_local = float(np.median(clean_pts[trunk_band, 1]))
        else:
            cx_local = float(np.median(clean_pts[:, 0]))
            cy_local = float(np.median(clean_pts[:, 1]))

        # Crown / object horizontal extent
        if len(clean_pts) >= 10:
            dx = float(np.percentile(clean_pts[:, 0], 98) - np.percentile(clean_pts[:, 0], 2))
            dy = float(np.percentile(clean_pts[:, 1], 98) - np.percentile(clean_pts[:, 1], 2))
        else:
            dx = float(clean_pts[:, 0].max() - clean_pts[:, 0].min())
            dy = float(clean_pts[:, 1].max() - clean_pts[:, 1].min())
        crown_d = max(0.0, 0.5 * (dx + dy))
        crown_area = float(np.pi * (0.5 * dx) * (0.5 * dy))

        dbh_cm = estimate_dbh_cm(clean_pts[:, :2], agl)

        qc_flags: List[str] = []
        score_kind = (score_kinds or {}).get(int(uid), "")
        if is_low_confidence(conf_mean, score_kind, low_conf_threshold):
            qc_flags.append("低置信度")
        if has_outliers:
            qc_flags.append("含高空离群点")
        if height_m > 0.5 and crown_d > max(12.0, height_m * 1.4):
            qc_flags.append("疑似欠分割/粘连")

        uid_int = int(uid)
        records.append(
            InstanceRecord(
                instance_id=uid_int,
                semantic_id=sem_id,
                point_count=int(cnt),
                x=round(cx_local + float(origin[0]), 3),
                y=round(cy_local + float(origin[1]), 3),
                z_ground=round(z_g_local + float(origin[2]), 3),
                z_top=round(z_top_local + float(origin[2]), 3),
                height_m=round(height_m, 2),
                crown_diameter_m=round(crown_d, 2),
                crown_area_m2=round(crown_area, 2),
                dbh_cm=dbh_cm,
                confidence=round(conf_mean, 3),
                score_kind=score_kind,
                species=(species_map or {}).get(uid_int, ""),
                qc_flag="、".join(qc_flags),
                note=(note_map or {}).get(uid_int, ""),
            )
        )

    # SLAM double-trunk artifact detection (§3.3): pairs of tall instances whose trunk bases are abnormally close
    if len(records) >= 2 and double_trunk_dist_m > 0:
        coords_xy = np.array([[r.x, r.y] for r in records], dtype=np.float64)
        tree = cKDTree(coords_xy)
        pairs = tree.query_pairs(r=double_trunk_dist_m)
        for i, j in pairs:
            ri, rj = records[i], records[j]
            if ri.height_m >= 3.0 and rj.height_m >= 3.0:
                tag_i = f"疑似双干(#{rj.instance_id})"
                tag_j = f"疑似双干(#{ri.instance_id})"
                ri.qc_flag = f"{ri.qc_flag}、{tag_i}".strip("、")
                rj.qc_flag = f"{rj.qc_flag}、{tag_j}".strip("、")

    return records
