"""Known circles, slope, class templates, sparse sections and report guards."""

import json
import math
from zipfile import ZipFile

import numpy as np
import pytest
import laspy

from pclabeler.core.data_model import PointCloudData, default_general_categories
from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.core.io_engine import load_point_cloud
from pclabeler.core.stand import analyze_stand, export_report, per_hectare, _fit_section


def stem(x, base, r=0.15, top=9):
    angle = np.linspace(0, 2 * math.pi, 80, endpoint=False)
    z = np.r_[np.full(80, 1.3), np.full(80, top)]
    return np.c_[x + np.tile(r * np.cos(angle), 2), np.tile(r * np.sin(angle), 2), base + z]


def known():
    coords = np.vstack([stem(0, 0), stem(4, 3, 0.10, 7), [0, 0, 150], [0, 0, 210]])
    c = PointCloudData(
        coords,
        np.array([500001.0, 4100004.0, 22.0]),
        ground_z=np.repeat([0.0, 3.0, 0.0], [160, 160, 2]),
        instance_id=np.repeat([19, 705, 19], [160, 160, 2]),
        semantic_id=np.ones(322),
    )
    c.semantic_id[:80] = 5
    c.outlier_mask[-2] = True
    c.semantic_id[-1] = 6
    return c


def test_known_stand_and_confirmed_area(tmp_path):
    c = known()
    before = c.xyz.copy()
    r, g = analyze_stand(c)
    assert r["valid_points"] == 320 and r["excluded_points"] == 2 and r["tree_ids"] == 2
    assert r["height_m"]["mean"] == 8 and r["neighbor_m"]["median"] == 4 and r["dbh_cm"]["mean"] == 25
    assert r["grid"]["occupied"] == 2 and r["grid"]["ratio"] == 1 and sum(r["layers_m"].values()) == 320
    assert [t["dbh_cm"] for t in r["trees"]] == [30.0, 20.0] and r["trees"][1]["ground_m"] == 25
    assert per_hectare(r, 400)["trees_per_ha"] is None and per_hectare(r, float("inf"), True)["area_m2"] is None
    inv = per_hectare(r, 400, True)
    assert inv["trees_per_ha"] == 50 and inv["basal_area_m2_per_ha"] == pytest.approx(
        25 * math.pi * (0.15**2 + 0.1**2), abs=0.001
    )
    path = export_report(tmp_path / "r.zip", r, g, 400, True)
    with ZipFile(path) as z:
        assert "每公顷株数,50.0" in z.read("summary.csv").decode("utf-8-sig")
        assert json.loads(z.read("stand.json"))["inventory"] == inv and len(z.read("trees.csv").splitlines()) == 3
        assert len(z.read("height_grid.csv").splitlines()) == 3
    assert np.array_equal(c.xyz, before) and "inventory" not in r


def test_no_species_guesses_and_partial_inventory():
    c = known()
    c.semantic_id[:160] = 4
    c.semantic_id[160:320] = 2
    c.semantic_id[-1] = 7
    r, _ = analyze_stand(c, default_general_categories())
    assert r["tree_ids"] == 1 and r["trees"][0]["id"] == 705
    c.semantic_id[:160] = 5
    c.semantic_id[160:320] = 1
    c.semantic_id[-1] = 6
    c.instance_id[221] = 0
    r, _ = analyze_stand(c)
    assert r["height_m"]["n"] == 1 and r["untagged_tree_points"] == 1
    assert per_hectare(r, 400, True)["trees_per_ha"] is None
    c.instance_id[221] = 705
    c.xyz[:80, 2] = 1.7
    r, _ = analyze_stand(c)
    assert r["dbh_cm"]["n"] == 1 and per_hectare(r, 400, True)["basal_area_m2_per_ha"] is None


def test_reject_sparse_partial_arc_and_scatter():
    assert _fit_section(stem(0, 0)[:8, :2]) is None and _fit_section(stem(0, 0)[:30, :2]) is None
    assert _fit_section(np.zeros((100, 2))) is None
    assert _fit_section(np.random.default_rng(58).normal(size=(1500, 2))) is None
    xy = np.vstack([stem(0, 0)[:80, :2], np.ones((8, 2))])
    assert _fit_section(xy)[1]["dbh_cm"] == 30


def test_demo_and_no_ground_tags(tmp_path):
    c, truth = generate_synthetic_forest_scene()
    c.ground_z = None
    r, g = analyze_stand(c)
    assert r["tree_ids"] == 0 and r["synthetic"] and r["return_height_m"]["p95"] > 0 and c.ground_z is None
    assert sum(r["layers_m"].values()) == r["valid_points"]
    with ZipFile(export_report(tmp_path / "no.zip", r, g)) as z:
        assert "trees.csv" not in z.namelist()
    c.instance_id[:] = truth
    c.semantic_id[truth > 0] = 1
    r, _ = analyze_stand(c)
    assert r["tree_ids"] == 12 and per_hectare(r, 400, True)["trees_per_ha"] is None
    c.outlier_mask[:] = True
    with pytest.raises(ValueError, match="有效点"):
        analyze_stand(c)


def test_native_scan_digest_guard(tmp_path):
    p = tmp_path / "stem.las"
    pts = stem(1, 0)
    las = laspy.create()
    las.header.scales = np.full(3, 0.0001)
    las.x, las.y, las.z = pts.T
    las.write(p)
    c, _ = load_point_cloud(p)
    c.ground_z = np.full(c.num_points, -c.origin[2])
    c.instance_id[:] = 7
    c.semantic_id[:] = 1
    r, _ = analyze_stand(c, native=True)
    assert r["native_fits"] == 1 and r["trees"][0]["dbh_cm"] == 30
    las.intensity[0] = 99
    las.write(p)
    with pytest.raises(ValueError, match="哈希"):
        analyze_stand(c, native=True)
