"""Geometry from labelled returns. Keep archival estimates separate from quality-controlled values."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from shapely import Point, Polygon, box, union_all, from_wkb, intersects_xy
from ..segmentation.slam_forest import dual_section


@dataclass(frozen=True)
class Assumptions:
    form_factor: float = 0.5
    density_kg_m3: float | None = None
    bef: float | None = None
    carbon_fraction: float | None = None
    allow_candidates: bool = False

    def __post_init__(self):
        for label, value, low, high in [
            ("干形系数", self.form_factor, 0.001, 1),
            ("木材基本密度", self.density_kg_m3, 1, 2000),
            ("地上扩展系数", self.bef, 1, 20),
            ("碳质量分数", self.carbon_fraction, 0.001, 1),
        ]:
            if value is None and label != "干形系数":
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{label}应在 {low:g}–{high:g} 之间。")
        if type(self.allow_candidates) is not bool:
            raise ValueError("候选胸径开关无效。")


# The old program calls its residual column RMSE, although it actually stores MAE or MAD.
ARCHIVE = {
    "TreeID": "id",
    "X": "seed_x_m",
    "Y": "seed_y_m",
    "Height_m": "max_height_m",
    "ClearBole_m": "clear_bole_m",
    "CrownBase_m": "crown_base_m",
    "CrownLength_m": "crown_length_m",
    "CrownRatio": "crown_ratio",
    "DBH_cm": "candidate_dbh_cm",
    "DBH_fit_inlier": "candidate_inlier",
    "DBH_fit_rmse_m": "candidate_error_m",
    "CrownEW_m": "crown_ew_m",
    "CrownNS_m": "crown_ns_m",
    "CrownDiameter_m": "crown_diameter_m",
    "CrownArea_m2": "archive_area_m2",
    "CrownVolume_m3": "archive_volume_m3",
    "StemVolume_m3": "archive_stem_m3",
    "NPoints": "points",
}

TREE_FIELDS = {
    "id": "树号",
    "points": "有效树点数",
    "x_m": "基部定位X (m)",
    "y_m": "基部定位Y (m)",
    "ground_m": "基部地面高程 (m)",
    "height_m": "稳健树高 (m)",
    "max_height_m": "最大离地高 (m)",
    "dbh_cm": "严检胸径 (cm)",
    "dbh_source": "严检来源",
    "candidate_dbh_cm": "档案候选胸径 (cm)",
    "candidate_ok": "候选通过初筛",
    "clear_bole_m": "估计枝下高 (m)",
    "crown_base_m": "冠点下界 (m)",
    "crown_length_m": "冠长 (m)",
    "crown_ratio": "冠长率",
    "crown_ew_m": "X向冠幅 (m)",
    "crown_ns_m": "Y向冠幅 (m)",
    "crown_diameter_m": "平均冠幅 (m)",
    "crown_area_m2": "冠投影凸包 (m²)",
    "crown_volume_m3": "树冠占据体积 (m³)",
    "crown_ellipsoid_m3": "树冠椭球体积 (m³)",
    "crown_points": "冠点数",
    "upper_width_m": "上部稳健宽 (m)",
    "neighbor_m": "最近基部距 (m)",
    "basal_area_m2": "严检胸高断面积 (m²)",
    "slenderness": "高径比",
    "volume_basis": "材积依据",
    "stem_volume_m3": "干材积估计 (m³)",
    "stem_dry_kg": "干材干质量 (kg)",
    "biomass_kg": "地上生物量估计 (kg)",
    "carbon_kg": "地上碳量估计 (kg C)",
    "archive_stem_m3": "档案候选材积 (m³)",
    "section_points": "严检截面点数",
    "fit_points": "严检拟合点数",
    "fit_inlier": "严检内点率",
    "arc_deg": "覆盖弧度 (°)",
    "rmse_mm": "严检RMSE (mm)",
    "candidate_method": "候选方法",
    "candidate_inlier": "候选内点率",
    "candidate_error_m": "档案误差 (m)",
    "candidate_rmse_m": "候选RMSE (m)",
    "flags": "复核提示",
}

TOTALS = {
    "basal_area_m2": ("严检胸高断面积", "m²"),
    "crown_area_m2": ("单木冠面积之和（含重叠）", "m²"),
    "crown_volume_m3": ("树冠占据体积", "m³"),
    "crown_ellipsoid_m3": ("树冠椭球体积", "m³"),
    "archive_stem_m3": ("档案候选材积", "m³"),
    "stem_volume_m3": ("干材积估计", "m³"),
    "stem_dry_kg": ("干材干质量", "kg"),
    "biomass_kg": ("地上生物量估计", "kg"),
    "carbon_kg": ("地上碳量估计", "kg C"),
}


def _hull(xy):
    try:
        hull = ConvexHull(xy)
    except (ValueError, QhullError):
        return None
    return xy[hull.vertices]


def _archive_area(xy):
    if len(xy) > 400:
        delta = xy - xy.mean(0)
        rad = np.hypot(*delta.T)
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        b = np.minimum(127, ((angle + np.pi) / (2 * np.pi) * 128).astype(int))
        far = np.full(128, -1.0)
        np.maximum.at(far, b, rad)
        ids = np.flatnonzero(rad >= far[b] - 1e-12)
        xy = xy[ids[np.unique(b[ids], return_index=True)[1]]]
    vertices = _hull(xy)
    return 0.0 if vertices is None else float(Polygon(vertices).area)


def _crown_cut(xy, z):
    """First of two consecutive 25 cm bands at least half the maximum width; no dense Z array."""
    z0 = float(z.min())
    levels, g, count = np.unique(((z - z0) / 0.25).astype(np.int64), return_inverse=True, return_counts=True)
    lo = np.full((len(levels), 2), np.inf)
    hi = -lo
    np.minimum.at(lo, g, xy)
    np.maximum.at(hi, g, xy)
    w = (hi - lo).mean(1)
    w[count < 3] = 0
    wide = (w >= w.max() * 0.5) & (w > 0)
    pairs = np.flatnonzero(wide[:-1] & wide[1:] & (np.diff(levels) == 1))
    return z0 + 0.125 + (0.25 * int(levels[pairs[0]]) if len(pairs) else 0), bool(len(pairs))


def slice_volumes(xy, z, cell=0.08, thickness=0.1):
    """Corrected occupied volume and backwards-compatible archive volume, both in m³."""
    start = float(z.min())
    span = max(1e-6, float(z.max()) - start)
    thick = max(thickness, span / 60)
    n = min(60, math.ceil(span / thickness))
    layer = np.searchsorted(start + np.arange(n + 1) * thick, z, side="right") - 1
    x, y = np.floor((xy - xy.min(0)) / cell).astype(np.int64).T

    def count(k, stride):
        ok = (k < n) & (np.bincount(k, minlength=n + 1)[k] >= 3)
        # Sparse indexing: never allocate the bounding cuboid or alias long X rows.
        if int(stride) * (int(y.max()) + 1) * n + int(x.max()) >= 2**63:
            raise ValueError("冠层坐标范围异常，请核对米制单位。")
        return np.unique(((k[ok] * (y.max() + 1) + y[ok]) * stride + x[ok])).size

    # Deliberately isolate the original Y-stride and open upper edge in the compatibility table.
    legacy_stride = y.max() + 1
    per_layer = int(y.max()) * int(legacy_stride) + int(x.max()) + 1
    ok = (layer < n) & (np.bincount(layer, minlength=n + 1)[layer] >= 3)
    if per_layer * n >= 2**63:
        raise ValueError("冠层坐标范围异常，请核对米制单位。")
    legacy = np.unique(layer[ok] * per_layer + y[ok] * legacy_stride + x[ok])
    legacy_vol = sum(int(cnt) * cell**2 * thick for cnt in np.bincount(legacy // per_layer))
    return count(np.minimum(n - 1, layer), x.max() + 1) * cell**2 * thick, legacy_vol


def geometry(t, xy, h, origin, full, hint, thickness=0.1):
    """Augment a single record, returning only the small crown polygon in survey coordinates."""
    xy = xy.astype(np.float64, copy=False)
    h = h.astype(np.float64, copy=False)
    seed = np.asarray(hint["seed"]) if hint else np.array([t["x_m"], t["y_m"]]) - origin[:2]
    fit = hint["fit"] if hint else dual_section(xy[np.abs(h - 1.3) <= 0.12], seed) if t["stem_anchor"] else None
    t.update(
        seed_x_m=round(float(seed[0] + origin[0]), 3),
        seed_y_m=round(float(seed[1] + origin[1]), 3),
        candidate_dbh_cm=None,
        candidate_inlier=None,
        candidate_error_m=None,
        candidate_rmse_m=None,
        candidate_method="",
        candidate_points=0,
        candidate_ok=False,
        max_height_m=None,
        clear_bole_m=None,
        crown_base_m=None,
        crown_length_m=None,
        crown_ratio=None,
        crown_ew_m=None,
        crown_ns_m=None,
        crown_diameter_m=None,
        crown_area_m2=None,
        crown_volume_m3=None,
        crown_ellipsoid_m3=None,
        crown_points=0,
        archive_area_m2=None,
        archive_volume_m3=None,
        archive_cylinder_m3=None,
    )
    if fit:
        t.update(
            candidate_dbh_cm=round(fit["diameter"] * 100, 2),
            candidate_inlier=round(fit["inlier"], 3),
            candidate_error_m=round(fit["error"], 4),
            candidate_rmse_m=round(fit["rmse"], 5) if fit["rmse"] is not None else None,
            candidate_method=fit["method"],
            candidate_points=fit["n"],
            candidate_ok=bool(fit["inlier"] >= 0.4 and fit["error"] <= 0.075),
        )
    top = float(h.max())
    if not full or len(h) < 30 or top <= 0:
        return None
    cut, found = _crown_cut(xy, h)
    crown = h >= cut
    if crown.sum() < 20:
        crown[:] = True
        found = False
    if not found:
        t["flags"] = (t["flags"] + "、冠底回退").strip("、")
    p = xy[crown]
    z = h[crown]
    bole = min(top, max(0.0, cut))
    length = top - bole
    ew, ns = map(float, np.ptp(p, axis=0))
    dia = (ew + ns) * 0.5
    t.update(
        max_height_m=round(top, 3),
        clear_bole_m=round(bole, 3),
        crown_base_m=round(float(z.min()), 3),
        crown_length_m=round(length, 3),
        crown_ratio=round(length / top, 3),
        crown_points=len(z),
        crown_ew_m=round(ew, 3),
        crown_ns_m=round(ns, 3),
        crown_diameter_m=round(dia, 3),
    )
    if fit:
        t["archive_cylinder_m3"] = math.pi * (fit["diameter"] / 2) ** 2 * top
    vertices = _hull(p)
    if vertices is None:
        t["flags"] = (t["flags"] + "、冠点退化").strip("、")
        return None
    poly = Polygon(vertices + origin[:2])
    vol, legacy = slice_volumes(p, z, thickness=thickness)
    t.update(
        crown_area_m2=round(poly.area, 4),
        archive_area_m2=round(_archive_area(p), 3),
        archive_volume_m3=round(legacy, 3),
    )
    if length > 0 and np.ptp(z) > 0:
        t.update(
            crown_volume_m3=round(vol, 5) if vol > 0 else None,
            crown_ellipsoid_m3=round(math.pi / 6 * ew * ns * length, 4),
        )
    return poly


def crown_union(polygons):
    if not polygons:
        return dict(crown_polygons={}, crown_union_m2=None, crown_union_wkb=None)
    union = union_all(list(polygons.values()))
    return dict(
        crown_polygons={str(i): np.round(p.exterior.coords, 6).tolist() for i, p in polygons.items()},
        crown_union_m2=round(union.area, 4),
        crown_union_wkb=union.wkb_hex,
    )


def recalculate(report, assumptions):
    """Re-evaluate model parameters without touching labels, repeating fits or mutating a previous report."""
    a = assumptions
    trees = []
    for row in report["trees"]:
        t = row.copy()
        d = t["dbh_cm"]
        h = t["height_m"]
        ref = t["archive_cylinder_m3"]
        basal = math.pi * (d / 200) ** 2 if d else None
        t.update(
            basal_area_m2=round(basal, 7) if basal else None,
            slenderness=round(100 * h / d, 2) if h and d else None,
            archive_stem_m3=round(ref * a.form_factor, 4) if ref else None,
        )
        candidate = not d and a.allow_candidates and t["candidate_ok"] and not t["section_conflict"]
        if candidate:
            basal = math.pi * (t["candidate_dbh_cm"] / 200) ** 2
        volume = basal * h * a.form_factor if basal and h and h > 1.3 else None
        dry = volume * a.density_kg_m3 if volume and a.density_kg_m3 else None
        mass = dry * a.bef if dry and a.bef else None
        carbon = mass * a.carbon_fraction if mass and a.carbon_fraction else None
        t.update(
            volume_basis=("档案候选" if candidate else "严检") if volume else "",
            stem_volume_m3=round(volume, 7) if volume else None,
            stem_dry_kg=round(dry, 4) if dry else None,
            biomass_kg=round(mass, 4) if mass else None,
            carbon_kg=round(carbon, 4) if carbon else None,
        )
        trees.append(t)
    totals = {}
    for k in TOTALS:
        vals = [t[k] for t in trees if t[k] is not None]
        totals[k] = dict(n=len(vals), sum=round(math.fsum(vals), 6) if vals else None)
    return dict(
        report,
        trees=trees,
        assumptions=asdict(a),
        totals=totals,
        candidate_used=sum(t["volume_basis"] == "档案候选" for t in trees),
    )


def boundary(plot):
    shape = plot["shape"]
    x = plot["x"]
    y = plot["y"]
    w = plot["size"]
    h = plot.get("height", w)
    if not all(math.isfinite(v) and abs(v) <= 1e10 for v in (x, y, w, h)) or min(w, h) <= 0:
        raise ValueError("样地坐标或尺寸无效。")
    if shape == "circle":
        return Point(x, y).buffer(w, quad_segs=512)
    if shape == "rectangle":
        return box(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    raise ValueError("请选择圆形或矩形样地。")


def per_hectare(report, area_m2=None, confirmed=False, *, plot=None):
    out = dict(
        area_m2=None,
        inventory_confirmed=False,
        plot=plot,
        in_plot=None,
        trees_per_ha=None,
        basal_area_m2_per_ha=None,
        volume_m3_per_ha=None,
        biomass_t_per_ha=None,
        carbon_t_per_ha=None,
        observed_cover_m2=None,
        canopy_cover=None,
    )
    trees = report["trees"]
    if not trees or report["synthetic"]:
        return out
    missing_anchor = False
    if plot:
        geom = boundary(plot)
        area_m2 = math.pi * plot["size"] ** 2 if plot["shape"] == "circle" else geom.area
        mask = intersects_xy(geom, [t["x_m"] for t in trees], [t["y_m"] for t in trees])
        missing_anchor = any(not t["stem_anchor"] for t in trees)
        trees = [t for t, ok in zip(trees, mask) if ok and t["stem_anchor"]]
        if report["crown_polygons"]:
            union = (
                from_wkb(report["crown_union_wkb"])
                if report.get("crown_union_wkb")
                else union_all([Polygon(r) for r in report["crown_polygons"].values()])
            )
            area = geom.intersection(union).area
            out.update(observed_cover_m2=round(area, 4))
            if (
                confirmed
                and not report["untagged_tree_points"]
                and len(report["crown_polygons"]) == report["tree_ids"]
            ):
                out["canopy_cover"] = round(min(1.0, area / geom.area), 6)
    if (
        not confirmed
        or not area_m2
        or not math.isfinite(area_m2)
        or area_m2 <= 0
        or report["untagged_tree_points"]
        or missing_anchor
    ):
        return out
    scale = 10000 / area_m2
    out.update(
        area_m2=round(float(area_m2), 6),
        inventory_confirmed=True,
        in_plot=len(trees),
        trees_per_ha=round(len(trees) * scale, 2),
    )
    if trees and all(t["dbh_cm"] for t in trees):
        out["basal_area_m2_per_ha"] = round(math.fsum(math.pi * (t["dbh_cm"] / 200) ** 2 for t in trees) * scale, 3)
        for src, key, mul in [
            ("stem_volume_m3", "volume_m3_per_ha", 1),
            ("biomass_kg", "biomass_t_per_ha", 0.001),
            ("carbon_kg", "carbon_t_per_ha", 0.001),
        ]:
            if all(t[src] is not None for t in trees):
                out[key] = round(math.fsum(t[src] for t in trees) * scale * mul, 4)
    return out
