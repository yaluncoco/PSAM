"""Independent archive algorithm, all-model hook, project replay and label protection."""

from __future__ import annotations
from copy import copy
import numpy as np
import pytest
from pclabeler.core.data_model import PointCloudData, default_forest_categories
from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.core.inventory_pipeline import segment_and_measure
from pclabeler.core.project_io import save_project, load_project
from pclabeler.core.stand import analyze_stand
from pclabeler.segmentation.model_registry import build_default_model_registry, run_model_inference
from pclabeler.segmentation.slam_forest import cloth_terrain, grid_assign, dual_section


@pytest.mark.parametrize("mid", [k for k, v in build_default_model_registry().items() if v.is_builtin])
def test_every_builtin_runs_postprocessing_without_mutation(mid):
    c, _ = generate_synthetic_forest_scene()
    old = c.ground_z.copy()
    steps = []
    m = build_default_model_registry()[mid]
    measured = segment_and_measure(m, c, progress_cb=lambda pct, msg: steps.append(pct))
    assert not measured.error and not c.labeled_mask().any() and np.array_equal(c.ground_z, old)
    r, g = measured.analysis
    out = measured.segmentation
    assert steps[-1] == 100 and r["segmentation"] == m.name
    tagged = (out.instance_id > 0) & np.isin(out.semantic_id, [1, 5]) & ~c.outlier_mask
    assert r["tree_ids"] == np.unique(out.instance_id[tagged]).size and len(g) > 0
    if mid not in ("geometric_general", "voxel_dbscan"):
        assert r["tree_ids"] > 0 and r["height_m"]["n"] and r["crown_diameter_m"]["n"]
        assert all("biomass_kg" in t and "archive_stem_m3" in t for t in r["trees"])


def test_reference_and_saved_context(tmp_path):
    c, _ = generate_synthetic_forest_scene()
    m = build_default_model_registry()["slam_forest"]
    scene = segment_and_measure(m, c)
    o = scene.segmentation
    r = scene.analysis[0]
    t = r["trees"][0]
    # Seed 42, default GUI archive settings, evaluated on valid PSAM working rows. Not a truth count.
    assert r["tree_ids"] == r["candidate_passed"] == 19 and t["points"] == 3763
    assert [
        t[k]
        for k in [
            "max_height_m",
            "clear_bole_m",
            "candidate_dbh_cm",
            "crown_diameter_m",
            "archive_area_m2",
            "archive_volume_m3",
            "archive_stem_m3",
        ]
    ] == [11.692, 0.429, 46.27, 4.7, 16.723, 3.954, 0.9828]
    work = copy(c)
    work.instance_id = o.instance_id
    work.confidence = o.confidence
    work.semantic_id = o.semantic_id
    path = save_project(
        tmp_path / "archive.pclproj",
        work,
        default_forest_categories(),
        active_model_id="axis_forest",
        analysis_context=scene.context,
    )
    reopened, cats, meta = load_project(path)
    r2, _ = analyze_stand(reopened, cats, context=meta["analysis_context"])
    assert (
        r2["trees"] == r["trees"] and r2["segmentation"] == m.name and np.array_equal(reopened.ground_z, c.ground_z)
    )
    s = segment_and_measure(m, c, param_values={"slice_thickness": 0.23})
    assert s.analysis[0]["slice_thickness_m"] == 0.23
    assert s.analysis[0]["totals"]["crown_volume_m3"] != r["totals"]["crown_volume_m3"] and np.array_equal(
        s.segmentation.instance_id, o.instance_id
    )


def test_archive_protection_and_general_schema():
    c, truth = generate_synthetic_forest_scene()
    p = truth == 1
    c.instance_id[p] = 101
    c.semantic_id[p] = 4
    c.confidence[p] = 0.614
    m = build_default_model_registry()["slam_forest"]
    scene = segment_and_measure(m, c, protected_mask=p, general=True)
    o = scene.segmentation
    assert (
        not scene.error
        and np.all(o.instance_id[p] == 101)
        and np.all(o.semantic_id[p] == 4)
        and np.all(o.confidence[p] == c.confidence[p])
    )
    new = (o.instance_id > 0) & ~p
    assert new.any() and o.instance_id[new].min() == 102 and (o.semantic_id[new] == 2).all()
    assert np.all(o.semantic_id[c.outlier_mask] == 7) and scene.analysis[0]["tree_ids"] == len(o.stem_hints)
    locked = run_model_inference(m, c, protected_mask=np.ones(len(truth), bool))
    assert np.array_equal(locked.instance_id, c.instance_id)
    flat = PointCloudData(np.zeros((300, 3)), np.zeros(3))
    assert not run_model_inference(m, flat).num_instances
    with pytest.raises(ValueError):
        run_model_inference(m, c, {"stem_high": 0.2})
    with pytest.raises(ValueError):
        run_model_inference(m, c, {"min_inlier": np.nan})
    with pytest.raises(ValueError):
        run_model_inference(m, c, {"assign_cell": -1})
    with pytest.raises(ValueError):
        cloth_terrain(np.array([[0.0, 0.0, 0.0], [1e5, 1e5, 1.0]]))


def test_subset_and_missing_slice():
    assert dual_section(np.zeros((5, 2)), np.zeros(2)) is None
    a = np.arange(48) * 2 * np.pi / 48
    fit = dual_section(0.125 * np.c_[np.cos(a), np.sin(a)], np.zeros(2))
    assert fit["diameter"] == pytest.approx(0.25) and fit["inlier"] == 1
    labels, conf = grid_assign(np.array([[0.0, 0.0], [0.05, 0.05], [20, 10.0]]), np.zeros((1, 2)), 0.15)
    assert labels.tolist() == [0, 0, -1] and np.isfinite(conf).all()
