"""Tests for chunked LAZ/PCD I/O, voxel downsampling, world-coord export, and full-res back-mapping."""

from __future__ import annotations

import csv
from pathlib import Path

import laspy
import numpy as np

from pclabeler.core.data_model import default_forest_categories
from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.core.io_engine import (
    export_instances_csv,
    export_laz,
    export_laz_full_resolution,
    load_point_cloud,
)
from pclabeler.core.metrics import compute_instance_records


def test_laz_world_coords_and_full_res_backmapping(tmp_path: Path) -> None:
    # 1. Create a synthetic world-coordinate LAZ (projected UTM-like coordinates)
    origin = (512345.67, 4432109.12, 34.70)
    cloud, gt = generate_synthetic_forest_scene(num_trees=6, seed=7, include_high_outliers=True, world_origin=origin)
    raw_laz = tmp_path / "raw_plot.laz"
    export_laz(cloud, raw_laz)
    assert raw_laz.exists()

    # 2. Load with voxel downsampling (0.25m) via chunked reader
    down_cloud, summary = load_point_cloud(raw_laz, voxel_size=0.25, chunk_size=15_000)
    assert summary.original_point_count == cloud.num_points
    assert 0 < down_cloud.num_points < cloud.num_points
    assert summary.voxel_size == 0.25
    assert summary.outlier_count > 0  # High-altitude outliers detected

    # Label half the points with synthetic IDs
    down_cloud.instance_id[:] = np.where(down_cloud.xyz[:, 0] < 18.0, 1, 2).astype(np.int32)
    down_cloud.semantic_id[:] = 1
    down_cloud.confidence[:] = 0.88

    # 3. Export working cloud LAZ and verify exact world coordinate restoration & extra dims
    work_laz = tmp_path / "working_labeled.laz"
    export_laz(down_cloud, work_laz)
    las_w = laspy.read(str(work_laz))
    assert len(las_w.points) == down_cloud.num_points
    assert abs(float(las_w.x.min()) - origin[0]) < 1.5
    assert abs(float(las_w.y.min()) - origin[1]) < 1.5
    assert set(las_w.point_format.dimension_names) >= {"tree_id", "semantic_id", "confidence"}
    assert np.array_equal(np.asarray(las_w["tree_id"]), down_cloud.instance_id)

    # 4. Full-resolution back-mapping onto original raw_laz
    full_laz = tmp_path / "full_res_labeled.laz"
    _, n_full = export_laz_full_resolution(down_cloud, raw_laz, full_laz, chunk_size=20_000)
    assert n_full == cloud.num_points
    las_f = laspy.read(str(full_laz))
    assert len(las_f.points) == cloud.num_points
    tree_ids = np.asarray(las_f["tree_id"])
    assert np.all(np.isin(tree_ids, [1, 2]))
    # Check spatial consistency: points far left (local x < 16) should map to instance 1
    local_x = np.asarray(las_f.x) - down_cloud.origin[0]
    assert np.mean(tree_ids[local_x < 15.0] == 1) > 0.99
    assert np.mean(tree_ids[local_x > 21.0] == 2) > 0.99


def test_pcd_ascii_and_csv_export(tmp_path: Path) -> None:
    pcd = tmp_path / "sample.pcd"
    pts = np.array(
        [
            [10.0, 20.0, 0.0],
            [10.1, 20.1, 1.3],
            [10.2, 20.0, 1.3],
            [9.9, 20.0, 1.3],
            [10.0, 19.9, 1.3],
            [10.0, 20.2, 1.3],
            [10.0, 20.0, 8.5],
        ],
        dtype=np.float64,
    )
    lines = [
        "# .PCD v0.7",
        "VERSION 0.7",
        "FIELDS x y z",
        "SIZE 4 4 4",
        "TYPE F F F",
        "COUNT 1 1 1",
        f"WIDTH {len(pts)}",
        "HEIGHT 1",
        "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {len(pts)}",
        "DATA ascii",
    ] + [f"{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" for p in pts]
    pcd.write_text("\n".join(lines), encoding="utf-8")

    cloud, summary = load_point_cloud(pcd, voxel_size=0.0)
    assert summary.file_format == "PCD"
    assert cloud.num_points == len(pts)

    cloud.instance_id[:] = 1
    cloud.semantic_id[:] = 1
    records = compute_instance_records(cloud)
    assert len(records) == 1
    assert records[0].height_m > 7.5

    csv_path = tmp_path / "trees.csv"
    cats = {c.semantic_id: c for c in default_forest_categories()}
    export_instances_csv(records, cats, csv_path)
    with open(csv_path, encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 1
    assert rows[0]["category"] == "Tree"
    assert float(rows[0]["height_m"]) > 7.5
    assert "dbh_cm" in rows[0] and "crown_diameter_m" in rows[0]


def test_ply_ascii_import(tmp_path: Path) -> None:
    ply = tmp_path / "cloud.ply"
    ply.write_text(
        "\n".join([
            "ply",
            "format ascii 1.0",
            "element vertex 4",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
            "0.0 0.0 0.0 100 150 200",
            "1.0 0.0 2.0 110 160 210",
            "0.0 1.0 3.0 120 170 220",
            "1.0 1.0 4.0 130 180 230",
        ]),
        encoding="ascii",
    )
    cloud, summary = load_point_cloud(ply, voxel_size=0.0)
    assert summary.file_format == "PLY"
    assert cloud.num_points == 4
    assert cloud.rgb is not None and int(cloud.rgb[0, 2]) == 200
