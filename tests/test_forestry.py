"""Analytic geometry, missingness, projection clipping, report and settings regression tests."""

from __future__ import annotations

import csv
import io
import json
import math
from zipfile import ZipFile
import numpy as np
import pytest
from pclabeler.core.data_model import PointCloudData, default_forest_categories
from pclabeler.core.forestry import ARCHIVE, Assumptions, recalculate, slice_volumes
from pclabeler.core.stand import analyze_stand, export_report, per_hectare
from pclabeler.core.metrics import compute_instance_records
from pclabeler.core.io_engine import export_instances_csv


def two_crowns(n=80):
    # Two 2×2 m squares offset by 1 m. Ring radii 15 and 10 cm, true stem height 10 m.
    angle = np.arange(n) * 2 * np.pi / n
    x, y = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 6))
    xy = np.c_[x.ravel(), y.ravel()]
    crown = np.vstack([np.c_[xy, np.full(len(xy), z)] for z in (4.15, 4.4, 4.65, 7.2, 10.0)])

    def tree(radius, dx):
        return np.vstack((np.c_[radius * np.cos(angle), radius * np.sin(angle), np.full(n, 1.3)], crown)) + [
            dx,
            0,
            0,
        ]

    xyz = np.vstack([tree(0.15, 0), tree(0.10, 1)])
    return PointCloudData(
        xyz,
        np.array([500000.0, 4100000.0, 100.0]),
        ground_z=np.zeros(len(xyz)),
        semantic_id=np.ones(len(xyz)),
        instance_id=np.repeat([7, 1098765432], len(xyz) // 2),
    )


RECT = {"shape": "rectangle", "x": 500000.5, "y": 4100000.0, "size": 4.0, "height": 4.0}


def test_known_geometry_and_model_are_independent():
    cloud = two_crowns()
    before = cloud.instance_id.copy()
    r, _ = analyze_stand(cloud)
    t = r["trees"][0]
    assert t["height_m"] == t["max_height_m"] == 10
    assert t["crown_ew_m"] == t["crown_ns_m"] == t["crown_diameter_m"] == 2
    assert t["clear_bole_m"] == pytest.approx(4.175) and t["crown_base_m"] == 4.4
    assert t["crown_length_m"] == pytest.approx(5.825) and t["crown_ratio"] == pytest.approx(0.583, abs=0.001)
    assert t["dbh_cm"] == 30 and t["fit_inlier"] == 1 and t["candidate_dbh_cm"] == 30
    assert t["crown_area_m2"] == 4 and t["crown_ellipsoid_m3"] == pytest.approx(math.pi * 4 * 5.825 / 6, abs=0.0001)
    assert t["stem_volume_m3"] == pytest.approx(math.pi * 0.15**2 * 10 * 0.5) and t["biomass_kg"] is None
    a = Assumptions(0.45, 550, 1.3, 0.47)
    custom = recalculate(r, a)
    u = custom["trees"][0]
    mass = math.pi * 0.15**2 * 10 * 0.45 * 550
    assert u["stem_dry_kg"] == pytest.approx(mass) and u["biomass_kg"] == pytest.approx(mass * 1.3)
    assert u["carbon_kg"] == pytest.approx(mass * 1.3 * 0.47) and custom["candidate_used"] == 0
    assert r["trees"][0]["carbon_kg"] is None and np.array_equal(before, cloud.instance_id)
    assert r["totals"]["biomass_kg"] == {"n": 0, "sum": None}


def test_projection_union_not_bbox_or_echo_grid():
    r, _ = analyze_stand(two_crowns(), assumptions=Assumptions(0.5, 500, 1.25, 0.47))
    assert r["crown_union_m2"] == 6 and r["totals"]["crown_area_m2"]["sum"] == 8
    assert per_hectare(r, 16, True)["canopy_cover"] is None
    assert per_hectare(r, plot=RECT)["canopy_cover"] is None
    inv = per_hectare(r, confirmed=True, plot=RECT)
    assert inv["canopy_cover"] == 0.375 and inv["trees_per_ha"] == 1250 and inv["in_plot"] == 2
    assert inv["biomass_t_per_ha"] == pytest.approx(
        math.pi * (0.15**2 + 0.10**2) * 5 * 500 * 1.25 / 1000 * 625, abs=0.001
    )
    # The second crown extends into this plot even though its centre is outside it.
    cut = dict(RECT, x=500000.0, size=1.5, height=3.0)
    inv = per_hectare(r, confirmed=True, plot=cut)
    assert inv["in_plot"] == 1 and inv["observed_cover_m2"] == 3
    assert inv["canopy_cover"] == pytest.approx(2 / 3, abs=0.000001)
    circle = dict(shape="circle", x=500000.0, y=4100000.0, size=0.6)
    inv = per_hectare(r, confirmed=True, plot=circle)
    assert inv["canopy_cover"] == 1 and inv["in_plot"] == 1 and inv["area_m2"] == pytest.approx(math.pi * 0.6**2)
    with pytest.raises(ValueError):
        per_hectare(r, confirmed=True, plot=dict(RECT, size=-1))
    with pytest.raises(ValueError):
        per_hectare(r, confirmed=True, plot=dict(RECT, x=float("nan")))


def test_trim_and_quality_gates():
    c = two_crowns(12)
    r, _ = analyze_stand(c)
    assert r["candidate_passed"] == 2 and not r["dbh_cm"]["n"] and not r["totals"]["stem_volume_m3"]["n"]
    x = recalculate(r, Assumptions(0.5, 400, 1.3, allow_candidates=True))
    assert x["candidate_used"] == 2
    assert x["trees"][1]["volume_basis"] == "档案候选" and x["totals"]["biomass_kg"]["n"] == 2
    assert per_hectare(x, confirmed=True, plot=RECT)["biomass_t_per_ha"] is None
    c.semantic_id[c.instance_id == 7] = 5
    r, _ = analyze_stand(c)
    t = r["trees"][0]
    assert not t["whole_tree"] and t["crown_area_m2"] is None and t["height_m"] is None
    assert per_hectare(r, confirmed=True, plot=RECT)["canopy_cover"] is None
    c.semantic_id[:] = 1
    c.instance_id[0] = 0
    r, _ = analyze_stand(c)
    assert per_hectare(r, confirmed=True, plot=RECT)["canopy_cover"] is None
    c.semantic_id[:] = 4
    r, _ = analyze_stand(c)
    assert not r["tree_ids"] and not r["crown_polygons"]


@pytest.mark.parametrize(
    "changes",
    [
        dict(form_factor=0),
        dict(bef=0.5),
        dict(carbon_fraction=2),
        dict(density_kg_m3=-1),
        dict(bef=float("inf")),
        dict(form_factor=float("nan")),
        dict(allow_candidates="false"),
    ],
)
def test_invalid_assumptions(changes):
    with pytest.raises(ValueError):
        Assumptions(**changes)


def test_slices_do_not_alias_rectangular_rows_or_drop_top():
    xy = np.array([[0.0, 0.0], [0.161, 0], [0.001, 0.081], [0.8, 0.081], [0.48, 0], [0.28, 0]])
    corrected, legacy = slice_volumes(xy, np.full(len(xy), 1.0))
    assert corrected == pytest.approx(6 * 0.08**2 * 0.1) and legacy == pytest.approx(5 * 0.08**2 * 0.1)
    top, _ = slice_volumes(xy, np.r_[np.zeros(5), 0.10])
    assert top == corrected
    thick, _ = slice_volumes(xy, np.zeros(6), thickness=0.2)
    assert thick == 2 * corrected


def test_report_and_exported_instance_rows(tmp_path):
    cloud = two_crowns()
    r, g = analyze_stand(cloud, assumptions=Assumptions(0.5, 600, 1.35, 0.45))
    with ZipFile(export_report(tmp_path / "trees.zip", r, g, confirmed=True, plot=RECT)) as z:
        report = json.loads(z.read("stand.json"))
        assert report["inventory"]["canopy_cover"] == 0.375
        assert per_hectare(report, plot=RECT, confirmed=True)["canopy_cover"] == 0.375
        assert len(json.loads(z.read("crowns.json"))["features"]) == 2
        rows = list(csv.reader(io.StringIO(z.read("archive_18.csv").decode("utf-8-sig"))))
        assert rows[0] == list(ARCHIVE) and len(rows) == 3 and len(rows[1]) == 18
        assert "地上生物量" in z.read("单木参数.csv").decode("utf-8-sig") and "郁闭度估计,0.375" in z.read(
            "summary.csv"
        ).decode("utf-8-sig")
    out = tmp_path / "inventory.csv"
    recs = compute_instance_records(cloud)
    recs[0].note = "=1+1"
    cats = {t.semantic_id: t for t in default_forest_categories()}
    export_instances_csv(recs, cats, out, report=r)
    rows = list(csv.DictReader(io.StringIO(out.read_text(encoding="utf-8-sig"))))
    assert rows[0]["note"] == "'=1+1" and float(rows[0]["dbh_cm"]) == 30
    assert float(rows[1]["biomass_kg"]) == r["trees"][1]["biomass_kg"]
    with pytest.raises(ValueError):
        export_instances_csv(recs, cats, out, report=r, sources=(out,))
