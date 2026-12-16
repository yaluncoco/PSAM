"""Read-only point structure and tagged-tree stand diagnostics, in metres."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import laspy
import numpy as np
from scipy.spatial import cKDTree

from .data_model import default_forest_categories
from .exchange import _classes, atomic_output, source_hash
from .io_engine import _emit
from .scores import is_low_confidence
from .forestry import ARCHIVE, TREE_FIELDS, TOTALS, Assumptions, geometry, crown_union, per_hectare, recalculate
from ..segmentation.dtm import build_dtm


LAYERS = ["< 0.5", "0.5–2", "2–5", "5–10", "10–20", "≥ 20"]
HEIGHTS = ["< 5", "5–10", "10–15", "15–20", "20–25", "≥ 25"]
DIAMETERS = ["< 10", "10–20", "20–30", "30–40", "40–50", "≥ 50"]


def _summary(values):
    v = [x for x in values if x is not None]
    result = {"n": len(v), "mean": None, "median": None, "p95": None, "min": None, "max": None}
    if v:
        result.update(
            mean=round(float(np.mean(v)), 3),
            min=min(v),
            max=max(v),
            median=round(float(np.median(v)), 3),
            p95=round(float(np.percentile(v, 95)), 3),
        )
    return result


def _dist(values, edges, labels):
    hist = np.histogram([v for v in values if v is not None], [-np.inf, *edges, np.inf])[0]
    return dict(zip(labels, hist.tolist()))


def _fit_section(xy):
    """Deterministic trimmed circle fit. Reject short arcs, lines, diffuse clusters and multi-stems."""
    if len(xy) < 16:
        return None
    xy = xy.astype(np.float64)
    if len(xy) > 5000:
        xy = xy[np.linspace(0, len(xy) - 1, 5000, dtype=int)]
    mid = np.median(xy, axis=0)
    xy -= mid
    # Pick a consensus circle rather than letting a few branches determine a least-squares fit.
    rng = np.random.default_rng(130)
    a, b, c = xy[rng.integers(len(xy), size=(3, 80))]
    u = b - a
    v = c - a
    det = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    good = np.abs(det) > 1e-6
    if not good.any():
        return None
    u, v, a, det = u[good], v[good], a[good], det[good]
    uu = (u * u).sum(1)
    vv = (v * v).sum(1)
    delta = np.column_stack([v[:, 1] * uu - u[:, 1] * vv, u[:, 0] * vv - v[:, 0] * uu]) / det[:, None]
    centers = a + delta
    radii = np.linalg.norm(delta, axis=1)
    keep = (radii >= 0.025) & (radii <= 0.9)
    if not keep.any():
        return None
    centers = centers[keep]
    radii = radii[keep]
    sample = xy[:: max(1, len(xy) // 400)]
    error = np.abs(
        np.hypot(centers[:, 0, None] - sample[:, 0], centers[:, 1, None] - sample[:, 1]) - radii[:, None]
    )
    best = np.argmin(np.median(error, axis=1))
    center = centers[best]
    r = radii[best]
    for _ in range(3):
        err = np.abs(np.linalg.norm(xy - center, axis=1) - r)
        mask = err <= min(0.035, max(0.009, 0.16 * r))
        pts = xy[mask]
        if len(pts) < 16 or len(pts) < len(xy) * 0.65:
            return None
        coeff, _, rank, _ = np.linalg.lstsq(
            np.column_stack((pts * 2, np.ones(len(pts)))), (pts**2).sum(1), rcond=None
        )
        center = coeff[:2]
        r2 = float(center @ center + coeff[2])
        if rank < 3 or not 0.025**2 <= r2 <= 0.9**2:
            return None
        r = math.sqrt(r2)
    d = pts - center
    angles = np.sort(np.arctan2(d[:, 1], d[:, 0]))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    arc = 360 - np.degrees(gaps.max())
    sectors = np.unique(np.floor((angles + np.pi) * 6 / np.pi)).size
    rmse = math.sqrt(float(np.mean((np.linalg.norm(d, axis=1) - r) ** 2)))
    if arc < 200 or sectors < 7 or rmse > min(0.022, max(0.006, 0.10 * r)):
        return None
    return center + mid, dict(
        dbh_cm=round(200 * r, 1),
        fit_points=len(pts),
        fit_inlier=round(len(pts) / len(xy), 4),
        arc_deg=round(float(arc), 1),
        rmse_mm=round(1000 * rmse, 1),
    )


def _grid(xy, h, origin):
    """Bound memory by coarsening only for very large survey extents."""
    lo = xy.min(0).astype(np.float64)
    side = max(1, math.ceil(float(np.ptp(xy, axis=0).max()) / 400))
    ix, iy = np.floor((xy - lo) / side).astype(np.int32).T
    grid = np.full((int(iy.max()) + 1, int(ix.max()) + 1), -np.inf, np.float32)
    np.maximum.at(grid, (iy, ix), h)
    valid = np.isfinite(grid)
    high = grid >= 2
    return dict(
        cell_m=side,
        world_xy=(lo + origin[:2]).tolist(),
        occupied=int(valid.sum()),
        above_2m=int(high.sum()),
        ratio=float(high.sum() / valid.sum()),
        rows=int(grid.shape[0]),
        cols=int(grid.shape[1]),
    ), grid


def _one_tree(c, idx, ground, agl, tree_id, tree_class, score_kind):
    pts = c.xyz[idx]
    h = agl[idx]
    band = (h >= 0.6) & (h <= 2.0)
    stem = bool(band.sum() >= 5)
    anchor = np.median(pts[band if stem else slice(None), :2], axis=0).astype(np.float64)
    base = float(np.median(ground[idx][band if stem else slice(None)]))
    z = pts[:, 2] - base
    section = pts[np.abs(z - 1.3) <= 0.15, :2]
    fit = _fit_section(section) if stem else None
    dbh = dict(dbh_cm=None, fit_points=0, fit_inlier=None, arc_deg=None, rmse_mm=None)
    if fit is not None:
        anchor, dbh = fit
    full = bool(np.isin(c.semantic_id[idx], tree_class).any())
    height = None
    width = None
    flags = []
    if not full:
        flags.append("仅树干")
    elif len(idx) < 30:
        flags.append("点数不足")
    else:
        top = float(np.percentile(z, 99.5))
        if top > 0:
            height = round(top, 2)
        if height is not None:
            crown = pts[z >= 0.5 * height, :2]
            if len(crown) >= 20:
                span = np.diff(np.percentile(crown, [2, 98], axis=0), axis=0)[0]
                width = round(float(span.mean()), 2)
    if not stem:
        flags.append("缺基部")
    if height is not None and (not stem or (width is not None and width > max(12, height * 1.4))):
        flags.append("核对分割")
    if is_low_confidence(float(np.mean(c.confidence[idx])), score_kind):
        flags.append("低置信度")
    return dict(
        id=int(tree_id),
        points=len(idx),
        x_m=round(float(anchor[0] + c.origin[0]), 4),
        y_m=round(float(anchor[1] + c.origin[1]), 4),
        ground_m=round(float(base + c.origin[2]), 4),
        height_m=height,
        upper_width_m=width,
        stem_anchor=stem,
        whole_tree=full,
        section_conflict=False,
        section_points=len(section),
        **dbh,
        dbh_source="工作点" if fit else "",
        neighbor_m=None,
        flags="、".join(flags),
    )


def _native_sections(c, trees, progress_cb):
    """Revisit only isolated breast-height neighborhoods; no propagation of labels into the scan."""
    src = Path(c.source_path)
    if not c.source_digest or src.suffix.lower() not in (".las", ".laz") or not src.is_file():
        raise ValueError("找不到可验证的原始 LAS / LAZ，请保留工作点结果。")
    candidates = [t for t in trees if t["stem_anchor"]]
    if not candidates:
        raise ValueError("没有可定位的树干基部，无法复测。")
    centers = np.array([[t["x_m"], t["y_m"], t["ground_m"] + 1.3] for t in candidates]) - c.origin
    kd = cKDTree(centers[:, :2])
    chunks = [[] for _ in candidates]
    distances = kd.query(centers[:, :2], k=2)[0][:, 1]
    radius = np.minimum(0.7, distances * 0.45)
    count = 0
    with laspy.open(src) as reader:
        if reader.header.point_count != c.original_point_count:
            raise ValueError("原始扫描点数已变化，无法复测。")
        digest = source_hash(reader.header)
        for chunk in reader.chunk_iterator(350000):
            digest.update(chunk.array.tobytes())
            count += len(chunk)
            z = np.asarray(chunk.z) - c.origin[2]
            m = (z >= centers[:, 2].min() - 0.15) & (z <= centers[:, 2].max() + 0.15)
            xy = np.column_stack((np.asarray(chunk.x)[m], np.asarray(chunk.y)[m])) - c.origin[:2]
            d, which = kd.query(xy, distance_upper_bound=0.70, workers=-1)
            which = np.minimum(which, len(centers) - 1)
            ok = (d < radius[which]) & (np.abs(z[m] - centers[which, 2]) <= 0.15)
            rows = np.flatnonzero(ok)
            rows = rows[np.argsort(which[rows])]
            keys, start, sizes = np.unique(which[rows], return_index=True, return_counts=True)
            for i, k, n in zip(keys, start, sizes):
                chunks[i].append(xy[rows[k : k + n]].astype(np.float32))
            _emit(
                progress_cb,
                55 + int(35 * count / c.original_point_count),
                f"校验原扫描并提取胸高截面  ·  {count:,} 点",
            )
        if count != c.original_point_count or digest.hexdigest() != c.source_digest:
            raise ValueError("原始扫描哈希已变化，拒绝使用不匹配的截面。")
    for i, (t, parts) in enumerate(zip(candidates, chunks)):
        if not parts:
            continue
        pts = np.concatenate(parts)
        fit = _fit_section(pts)
        if fit is None:
            continue
        center, stats = fit
        # Do not accept clipped circles, an unrelated adjacent object or a conflicting result.
        shift = float(np.linalg.norm(center - centers[i, :2]))
        if shift > 0.24 or shift + stats["dbh_cm"] / 200 > radius[i]:
            continue
        if t["dbh_cm"] and abs(t["dbh_cm"] - stats["dbh_cm"]) > max(3, t["dbh_cm"] * 0.2):
            t.update(
                dbh_cm=None,
                fit_points=0,
                fit_inlier=None,
                arc_deg=None,
                rmse_mm=None,
                dbh_source="",
                section_conflict=True,
                flags=(t["flags"] + "、截面冲突").strip("、"),
            )
            continue
        t.update(
            **stats,
            section_points=len(pts),
            dbh_source="原扫描",
            x_m=round(float(center[0] + c.origin[0]), 4),
            y_m=round(float(center[1] + c.origin[1]), 4),
        )


def analyze_stand(cloud, categories=None, *, native=False, assumptions=None, context=None, progress_cb=None):
    context = context or {}
    hints = context.get("stem_hints") or {}
    scores = context.get("score_kinds") or {}
    thickness = context.get("slice_thickness", 0.1)
    if not 0.02 <= thickness <= 1:
        raise ValueError("冠体积分层须在 0.02–1.0 m 之间。")
    c = cloud
    cats = categories or c.source_categories or default_forest_categories()
    _emit(progress_cb, 3, "排除噪点，读取当前工作点与地形…")
    valid = np.isfinite(c.xyz).all(1) & ~c.outlier_mask & ~np.isin(c.semantic_id, _classes(cats, "noise"))
    if not valid.any() or not np.isfinite(c.origin).all():
        raise ValueError("没有可用于分析的有效点，或坐标原点无效。")
    ground = context.get("analysis_ground")
    if ground is None:
        ground = c.ground_z
    if ground is None:
        ground = np.full(c.num_points, np.nan, np.float32)
        ground[valid] = build_dtm(c.xyz[valid]).ground_z
    valid &= np.isfinite(ground)
    if not valid.any():
        raise ValueError("地形参考缺失，无法计算离地高度。")
    agl = c.xyz[:, 2] - ground
    h = agl[valid]
    _emit(progress_cb, 12, "统计垂直分层与有回波网格…")
    grids, grid = _grid(c.xyz[valid, :2], h, c.origin)
    pc = np.percentile(h, [50, 95, 99])
    tree_class = _classes(cats, "tree")
    istree = np.isin(c.semantic_id, tree_class + _classes(cats, "trunk")) & valid
    pos = np.flatnonzero(istree & (c.instance_id > 0))
    pos = pos[np.argsort(c.instance_id[pos], kind="stable")]
    ids, start, sizes = np.unique(c.instance_id[pos], return_index=True, return_counts=True)
    trees = []
    polygons = {}
    for i, (uid, k, n) in enumerate(zip(ids, start, sizes)):
        if i % max(1, len(ids) // 25) == 0:
            _emit(progress_cb, 20 + int(34 * i / len(ids)), f"测量树高、胸径和冠层  ·  {i + 1}/{len(ids)}")
        idx = pos[k : k + n]
        row = _one_tree(c, idx, ground, agl, uid, tree_class, scores.get(int(uid), ""))
        polygon = geometry(
            row, c.xyz[idx, :2], agl[idx], c.origin, row["whole_tree"], hints.get(int(uid)), thickness
        )
        if polygon is not None:
            polygons[int(uid)] = polygon
        trees.append(row)
    if native:
        _native_sections(c, trees, progress_cb)
    anchors = [t for t in trees if t["stem_anchor"]]
    if len(anchors) > 1:
        xy = np.array([[t["x_m"], t["y_m"]] for t in anchors])
        d = cKDTree(xy).query(xy, k=2)[0][:, 1]
        for t, v in zip(anchors, d):
            t["neighbor_m"] = round(float(v), 3)
            if v < 0.65:
                t["flags"] = (t["flags"] + "、近邻过密").strip("、")
    _emit(progress_cb, 95, "汇总有充分依据的单木指标…")
    heights = [t["height_m"] for t in trees]
    diameters = [t["dbh_cm"] for t in trees]
    report = dict(
        schema="psam-stand-2",
        segmentation=context.get("method", "已有标注"),
        terrain=context.get("terrain_label", "SLAM 独立地形")
        if context.get("analysis_ground") is not None
        else "工作点地形",
        slice_thickness_m=thickness,
        **crown_union(polygons),
        source=Path(c.source_path).name,
        synthetic=c.source_path.startswith("demo:"),
        original_points=int(c.original_point_count),
        working_points=c.num_points,
        voxel_m=float(c.voxel_size),
        valid_points=len(h),
        excluded_points=c.num_points - len(h),
        below_minus_05m=int((h < -0.5).sum()),
        untagged_tree_points=int((istree & (c.instance_id <= 0)).sum()),
        return_height_m=dict(zip(("p50", "p95", "p99"), np.round(pc, 3).tolist())),
        layers_m=_dist(h, [0.5, 2, 5, 10, 20], LAYERS),
        grid=grids,
        tree_ids=len(trees),
        height_m=_summary(heights),
        upper_width_m=_summary([t["upper_width_m"] for t in trees]),
        dbh_cm=_summary(diameters),
        neighbor_m=_summary([t["neighbor_m"] for t in trees]),
        height_classes_m=_dist(heights, [5, 10, 15, 20, 25], HEIGHTS),
        dbh_classes_cm=_dist(diameters, [10, 20, 30, 40, 50], DIAMETERS),
        native_checked=native,
        native_fits=sum(t["dbh_source"] == "原扫描" for t in trees),
        quadratic_dbh_cm=round(math.sqrt(np.mean([d * d for d in diameters if d])), 3) if any(diameters) else None,
        candidate_passed=sum(t["candidate_ok"] for t in trees),
        notes=[
            "仅统计当前工作点，非全量清查。单位假定为米、Z 向上。地面模型与标注误差会传入结果。",
            "网格比为最高回波 ≥2 m 的有点格占比，不代表郁闭度或样地面积。无数据格留空。",
            "Tree / Trunk 正实例去重；树高为 Z 的 P99.5 减基部地形，水平宽度为上半部 XY 的 P98−P2 均值，非实测冠幅。",
            "胸径为距估计地面 1.30±0.15 m 水平截面圆拟合；不合格留空。原扫描复测仅在已有基部附近进行。",
            "档案表保留最大逐点离地高、0.25 m 双层半峰冠宽枝下高、128 扇区近似凸包和原切片索引。X/Y 已恢复为世界坐标，方向按坐标轴，不校正真北。",
            "档案胸径为 1.30±0.12 m 候选（双估计），原名 DBH_fit_rmse_m 实为平均或中位绝对误差；真正的均方根另列。初筛：内点率≥0.4，误差≤0.075 m。",
            f"主表冠面积取所有冠点二维凸包；冠体积为 0.08 m 水平格、{thickness:g} m 层厚（最多60层）的占据体积，修正了矩形格网行距和顶点归属。椭球体积为 π×两轴冠幅×冠长/6。二者均不是木材材积。",
            "干材积=π×(胸径米/2)²×稳健树高×干形系数。档案候选材积改用候选胸径和最大离地高。候选仅供复核，不作公顷材积外推。",
            "地上干生物量 kg=干材积 m³×基本密度 kg/m³×地上扩展系数 BEF；地上碳量另乘碳分数。使用全干材积口径的适用系数，未设时缺测。小计仅包含有效样本。",
            "郁闭度为边界内单木冠层凸包并集面积占比，包含界外伸入冠幅，凸包可能填平空隙；仅在确认完整、边界已知且各树均有投影时输出。株数、材积按基部入界。",
        ],
        trees=trees,
    )
    for key in [
        "max_height_m",
        "clear_bole_m",
        "crown_base_m",
        "crown_length_m",
        "crown_ratio",
        "crown_diameter_m",
        "crown_area_m2",
        "crown_volume_m3",
        "candidate_dbh_cm",
    ]:
        report[key] = _summary([t[key] for t in trees])
    report = recalculate(report, assumptions or Assumptions())
    _emit(progress_cb, 100, "林分分析完成")
    return report, grid


def export_report(path, report, grid, area_m2=None, confirmed=False, *, sources=(), plot=None):
    if Path(path).suffix.lower() != ".zip":
        raise ValueError("报告请保存为 .zip。")
    data = dict(report, inventory=per_hectare(report, area_m2, confirmed, plot=plot))
    data.pop("crown_union_wkb", None)
    with atomic_output(path, *sources) as tmp, ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=5) as z:
        z.writestr("stand.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))

        def table(file, rows):
            stream = io.StringIO(newline="")
            writer = csv.writer(stream)

            def safe(value):
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    return "'" + value
                return value

            writer.writerows([safe(x) for x in row] for row in rows)
            z.writestr(file, stream.getvalue().encode("utf-8-sig"))

        # One two-column-friendly sheet for users who do not inspect JSON.
        inv = data["inventory"]
        rows = [
            ["指标", "结果", "单位", "范围或分母"],
            ["分割来源", data["segmentation"], "", data["terrain"]],
            ["工作点", data["working_points"], "点", "不含被抽稀的额外回波"],
            ["有效工作点", data["valid_points"], "点", "剔除噪声、离群和无效点"],
            ["已标树木实例", data["tree_ids"] or None, "个", "按 Tree / Trunk 正编号去重，非清查总数"],
            [
                "有高回波的网格占比",
                round(data["grid"]["ratio"] * 100, 2),
                "%",
                f"{data['grid']['above_2m']} / {data['grid']['occupied']} 个有回波网格；非郁闭度",
            ],
            ["实测样地面积", inv["area_m2"], "m²", "需要确认清查完整"],
            ["每公顷株数", inv["trees_per_ha"], "株/ha", "不使用扫描外包框面积"],
            ["每公顷胸高断面积", inv["basal_area_m2_per_ha"], "m²/ha", "要求所有样木均有合格胸径"],
        ]
        a = data["assumptions"]
        rows.extend(
            [
                ["干形系数", a["form_factor"], "", "默认 0.5，需校准"],
                ["基本密度", a["density_kg_m3"], "kg/m³", "用户输入"],
                ["地上扩展系数 BEF", a["bef"], "", "用户输入"],
                ["碳质量分数", a["carbon_fraction"], "", "用户输入"],
                ["材积采用档案候选", data["candidate_used"], "株", "仅限开启候选补充时"],
                ["二次平均胸径", data["quadratic_dbh_cm"], "cm", "严检样本"],
                ["冠层投影并集", data["crown_union_m2"], "m²", "全部可测树冠，重叠只计一次"],
                ["样地内观测冠投影", inv["observed_cover_m2"], "m²", "按实际边界裁剪"],
                ["郁闭度估计", inv["canopy_cover"], "0–1", "仅确认完整、几何边界已知时"],
                ["样地株数", inv["in_plot"], "株", "以基部为准"],
                ["每公顷材积", inv["volume_m3_per_ha"], "m³/ha", "全样地严检合格"],
                ["每公顷地上生物量", inv["biomass_t_per_ha"], "t/ha", "全样地均可估计"],
                ["每公顷地上碳量", inv["carbon_t_per_ha"], "t C/ha", "全样地均可估计"],
            ]
        )
        for key, (name, unit) in TOTALS.items():
            total = data["totals"][key]
            rows.append([name + "小计", total["sum"], unit, f"{total['n']} / {data['tree_ids']} 株；不补缺失"])
        rows.extend(["离地回波 " + k.upper(), v, "m", "有效工作点"] for k, v in data["return_height_m"].items())
        for key, name, unit in [
            ("height_m", "估计树高", "m"),
            ("upper_width_m", "上半部水平宽度", "m"),
            ("max_height_m", "最大离地高", "m"),
            ("clear_bole_m", "枝下高", "m"),
            ("crown_diameter_m", "冠幅", "m"),
            ("crown_ratio", "冠长率", "0–1"),
            ("crown_area_m2", "冠面积", "m²"),
            ("candidate_dbh_cm", "候选胸径", "cm"),
            ("neighbor_m", "最近基部距离", "m"),
            ("dbh_cm", "胸径合格样本", "cm"),
        ]:
            for stat, title in [("mean", "均值"), ("median", "中位数"), ("p95", "P95")]:
                rows.append([name + title, data[key][stat], unit, f"{data[key]['n']} 个有效样本；不含缺测"])
        table("summary.csv", rows)
        if data["trees"]:
            keys = list(data["trees"][0])
            table("trees.csv", [keys, *([t[k] for k in keys] for t in data["trees"])])
            table(
                "单木参数.csv", [list(TREE_FIELDS.values()), *([t[k] for k in TREE_FIELDS] for t in data["trees"])]
            )
            table(
                "archive_18.csv",
                [
                    list(ARCHIVE),
                    *([t[k] for k in ARCHIVE.values()] for t in data["trees"] if t["max_height_m"] is not None),
                ],
            )
            features = [
                dict(
                    type="Feature", properties={"id": int(uid)}, geometry={"type": "Polygon", "coordinates": [ring]}
                )
                for uid, ring in data["crown_polygons"].items()
            ]
            z.writestr(
                "crowns.json",
                json.dumps(
                    dict(
                        type="FeatureCollection", features=features, coordinate_system="source XY metres, not WGS84"
                    ),
                    allow_nan=False,
                ),
            )
        rows = [["项目", "区间", "数量", "单位"]]
        for k, name, unit in [
            ("layers_m", "离地高度 m", "点"),
            ("height_classes_m", "树高 m", "株"),
            ("dbh_classes_cm", "胸径 cm", "株"),
        ]:
            rows.extend((name, b, v, unit) for b, v in data[k].items())
        table("distribution.csv", rows)
        g = data["grid"]
        x, y = g["world_xy"]
        rows = [["center_x_m", "center_y_m", "max_height_m"]]
        for j, i in zip(*np.where(np.isfinite(grid))):
            rows.append([x + (i + 0.5) * g["cell_m"], y + (j + 0.5) * g["cell_m"], round(float(grid[j, i]), 3)])
        table("height_grid.csv", rows)
        z.writestr(
            "说明.txt",
            "\n".join(
                data["notes"]
                + [
                    "单木参数.csv：中文主表。archive_18.csv：档案18列（至少30点的整树），候选不等于严检。crowns.json：原始米制坐标冠层轮廓，非经纬度。",
                    "summary.csv：汇总，空白表示缺测或条件不足。stand.json：统计与口径。trees.csv：有单木时生成，空白表示缺测。distribution.csv：分层、树高与径级，区间左闭右开。height_grid.csv：非空格中心世界坐标和最高离地回波。",
                ]
            ),
        )
    return Path(path)
