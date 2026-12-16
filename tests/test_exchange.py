"""Round-trip, acquisition metadata and training-format regressions for PSAM."""

import io
import json
from zipfile import ZipFile

import laspy
import numpy as np
import pytest

from pclabeler.core.data_model import default_forest_categories, default_general_categories
from pclabeler.core.io_engine import load_point_cloud, export_laz, export_laz_full_resolution
from pclabeler.core.exchange import export_training
from pclabeler.core.project_io import save_project, load_project


def source(path, n=53, patch=False):
    las = laspy.create(point_format=7, file_version="1.4")
    las.header.scales = np.array([0.0001, 0.0001, 0.0001])
    las.header.offsets = np.array([533399.0, 4138900.0, 53.0])
    for field, kind in (
        [
            ("instance_id", "i8"),
            ("semantic_id", "i4"),
            ("train_mask", "u1"),
            ("source_index", "i8"),
            ("review_status", "u1"),
        ]
        if patch
        else [("treeID", "u4"), ("survey", "u2")]
    ):
        las.add_extra_dim(laspy.ExtraBytesParams(name=field, type=kind))
    rows = np.arange(n)
    las.X = (rows // 2) * 234
    las.Y = (rows // 2) * 151
    las.Z = (rows // 2) * 871
    las.gps_time = rows * 1.520431
    las.red = (rows * 73) % 65535
    las.green = (rows * 63) % 65535
    las.intensity = (rows * 91) % 65535
    las.classification = (rows % 9).astype("uint8")
    las.return_number = (rows % 5 + 1).astype("uint8")
    las.header.vlrs.append(
        laspy.VLR(user_id="test_crs", record_id=999, description="preserve", record_data=b"custom metadata")
    )
    if patch:
        las.instance_id = np.where(rows % 2 == 0, 91, 0)
        las.semantic_id = np.where(rows % 2 == 0, 2, 1)
        las.train_mask = (rows > 2).astype("u1")
        las.source_index = rows * 77 + 2**34
        las.review_status = (rows % 3).astype("u1")
        (path.parent.parent / "patch_project.json").write_text(
            json.dumps(
                {"schema": "forest-patches-1", "laz_semantic_mapping": {"0": "unknown", "1": "ground", "2": "tree"}}
            )
        )
    else:
        las.treeID = np.where(rows % 2 == 0, 4, 7).astype("u4")
        las.survey = (rows * 5).astype("u2")
    las.write(path)
    return las


def test_duplicate_returns_precision_and_project_identity(tmp_path):
    path = tmp_path / "input.laz"
    orig = source(path)
    c, _ = load_point_cloud(path, chunk_size=7)
    assert c.instance_id[:4].tolist() == [4, 7, 4, 7]
    c.instance_id[:] = np.arange(c.num_points) + 10
    save_project(tmp_path / "edit.pclproj", c, default_forest_categories())
    restored, _, _ = load_project(tmp_path / "edit.pclproj")
    assert restored.source_digest == c.source_digest and np.array_equal(restored.source_rows, c.source_rows)
    out = tmp_path / "aligned.las"
    export_laz_full_resolution(restored, path, out, chunk_size=9, categories=default_forest_categories())
    a = laspy.read(out)
    assert np.array_equal(a.treeID, c.instance_id) and np.array_equal(a.tree_id, c.instance_id)
    assert np.array_equal(a.header.scales, orig.header.scales) and np.array_equal(
        a.header.offsets, orig.header.offsets
    )
    for field in orig.points.array.dtype.names:
        if field != "treeID":
            np.testing.assert_array_equal(a.points.array[field], orig.points.array[field])
    assert any(v.user_id == "test_crs" and v.record_data_bytes() == b"custom metadata" for v in a.vlrs)
    again, _ = load_point_cloud(out)
    assert again.source_categories == default_forest_categories()
    assert np.array_equal(again.instance_id, c.instance_id)


def test_source_changed_identical_xyz_no_output_damage(tmp_path):
    p = tmp_path / "raw.laz"
    data = source(p)
    c, _ = load_point_cloud(p)
    data.points.array[[0, 1]] = data.points.array[[1, 0]]
    data.write(p)
    out = tmp_path / "result.laz"
    out.write_bytes(b"previous")
    with pytest.raises(ValueError, match="点序"):
        export_laz_full_resolution(c, p, out, chunk_size=7)
    assert out.read_bytes() == b"previous" and not list(tmp_path.glob(".psam-*"))
    with pytest.raises(ValueError):
        export_training(c, p, "kitti")


def test_repeated_decimation_and_source_selection(tmp_path):
    p = tmp_path / "raw.las"
    original = source(p, 500)
    c, _ = load_point_cloud(p, voxel_size=0.025, max_points=42, target_points=28, chunk_size=31)
    assert c.voxel_size > 0.025 and c.num_points <= 42
    c.instance_id[:] = np.arange(c.num_points) + 12
    for subset in (False, True):
        out = tmp_path / f"{subset}.laz"
        _, written = export_laz_full_resolution(c, p, out, chunk_size=17, working_only=subset)
        data = laspy.read(out)
        rows = np.arange(c.num_points) if subset else c.source_rows
        assert written == (c.num_points if subset else len(original.points))
        np.testing.assert_array_equal(data.treeID[rows], c.instance_id)
        np.testing.assert_array_equal(data.gps_time[rows], original.gps_time[c.source_rows])


def test_forest_patch_exchange_and_train_mask(tmp_path):
    directory = tmp_path / "0040"
    directory.mkdir()
    p = directory / "points.laz"
    old = source(p, patch=True)
    c, _ = load_point_cloud(p, chunk_size=11)
    assert c.semantic_id[:4].tolist() == [1, 2, 1, 2]
    c.instance_id[3:6] = [25, 0, 77]
    c.semantic_id[3:6] = [1, 2, 4]
    save_project(tmp_path / "work.pclproj", c, default_forest_categories())
    c, _, _ = load_project(tmp_path / "work.pclproj")
    assert np.array_equal(c.parent_rows, old.source_index)
    out = tmp_path / "separate.laz"
    export_laz_full_resolution(c, p, out, chunk_size=9)
    data = laspy.read(out)
    assert data.semantic_id[:6].tolist() == [2, 1, 2, 2, 1, 0] and data.instance_id[3:6].tolist() == [25, 0, 0]
    assert data.train_mask[:6].tolist() == [0, 0, 0, 1, 1, 0]
    assert np.array_equal(data.source_index, old.source_index) and np.array_equal(
        data.review_status, old.review_status
    )
    reloaded, _ = load_point_cloud(out)
    assert np.array_equal(reloaded.instance_id, c.instance_id) and np.array_equal(
        reloaded.semantic_id, c.semantic_id
    )
    with ZipFile(export_training(c, tmp_path / "forest.zip", "treelearn")) as z:
        points = np.load(io.BytesIO(z.read("forests/plot.npy")))
        assert points[:6, 3].tolist() == [-1, -1, -1, 1, 0, 0]
        np.testing.assert_array_equal(points[:, :3], c.xyz)
        np.testing.assert_array_equal(np.load(io.BytesIO(z.read("source_index.npy"))), old.source_index)
        assert json.loads(z.read("manifest.json"))["instance_map"] == {"1": 25, "2": 91}


def test_general_schema_training_and_id_overflow(tmp_path):
    p = tmp_path / "raw.laz"
    source(p)
    c, _ = load_point_cloud(p)
    c.semantic_id[:6] = [1, 2, 4, 6, 7, 0]
    c.instance_id[:6] = [4, 21, 82, 0, 0, 0]
    cats = default_general_categories()
    with ZipFile(export_training(c, tmp_path / "tree.zip", "treelearn", cats)) as z:
        a = np.load(io.BytesIO(z.read("forests/plot.npy")))
        assert a[:6, 3].tolist() == [-1, 1, 0, 0, -1, -1]
    with ZipFile(export_training(c, tmp_path / "road.zip", "kitti", cats)) as z:
        xyzr = np.frombuffer(z.read("sequences/00/velodyne/000000.bin"), "<f4").reshape(-1, 4)
        packed = np.frombuffer(z.read("sequences/00/labels/000000.label"), "<u4")
        np.testing.assert_array_equal(xyzr[:, :3], c.xyz)
        np.testing.assert_array_equal(xyzr[:, 3], c.intensity)
        np.testing.assert_array_equal(packed & 65535, c.semantic_id)
        np.testing.assert_array_equal(packed >> 16, c.instance_id)
        assert json.loads(z.read("manifest.json"))["world_origin"] == list(c.origin)
    c.instance_id[0] = 65536
    with pytest.raises(ValueError, match="65535"):
        export_training(c, tmp_path / "road.zip", "kitti")
    with ZipFile(tmp_path / "road.zip") as z:
        assert z.testzip() is None
    compact = export_laz(c, tmp_path / "small.laz", categories=cats)
    assert load_point_cloud(compact)[0].source_categories == cats


def test_protect_other_prelabels_in_mixed_voxels(tmp_path):
    src = tmp_path / "coincident.laz"
    origin = source(src, 180)
    c, _ = load_point_cloud(src, voxel_size=0.05, chunk_size=13)
    assert c.num_points == 90 and c.source_labels.shape == (90, 2)
    c.instance_id[0] = 123
    project = tmp_path / "edited.pclproj"
    save_project(project, c, default_forest_categories())
    saved, _, _ = load_project(project)
    out = tmp_path / "aligned.laz"
    export_laz_full_resolution(saved, src, out, chunk_size=9)
    labelled = laspy.read(out)
    assert labelled.treeID[0] == 123
    np.testing.assert_array_equal(labelled.treeID[1:], origin.treeID[1:])
    np.testing.assert_array_equal(labelled.tree_id, labelled.treeID)
    assert np.all(labelled.semantic_id == 1)


def test_voxel_overflow_does_not_collapse_distinct_points():
    from pclabeler.core.io_engine import _pack_voxel_keys

    with pytest.raises(ValueError, match="体素索引范围"):
        _pack_voxel_keys(np.array([[0, 0, 0], [2000000, 0, 0], [2100000, 0, 0]], np.float32), 1.0)


def test_satv2_prediction_import_edited_output_and_training_codes(tmp_path):
    p = tmp_path / "stand_segmented.laz"
    las = laspy.create(point_format=3, file_version="1.2")
    for key, dtype in [("PredInstance", "i4"), ("PredSemantic", "u1")]:
        las.add_extra_dim(laspy.ExtraBytesParams(name=key, type=dtype))
    vals = np.arange(180)
    las.X = vals
    las.Y = vals // 4
    las.Z = vals % 20
    las.PredInstance = np.tile([0, 71, 71, 71, 92, 0], 30)
    las.PredSemantic = np.tile([0, 1, 2, 1, 2, 0], 30)
    las.write(p)
    c, _ = load_point_cloud(p, chunk_size=13)
    assert c.source_schema == "satv2" and c.semantic_id[:6].tolist() == [2, 1, 1, 1, 1, 2]
    c.instance_id[1] = 23
    c.semantic_id[1] = 5
    c.train_mask = np.ones(c.num_points, bool)
    c.train_mask[2] = False
    out = tmp_path / "checked.laz"
    export_laz_full_resolution(c, p, out, categories=default_forest_categories())
    edited = laspy.read(out)
    np.testing.assert_array_equal(edited.PredInstance, las.PredInstance)
    np.testing.assert_array_equal(edited.PredSemantic, las.PredSemantic)
    assert edited.tree_id[1] == 23
    again, _ = load_point_cloud(out)
    np.testing.assert_array_equal(again.instance_id, c.instance_id)
    with ZipFile(export_training(c, tmp_path / "sat.zip", "satv2")) as z:

        def read(field):
            return np.load(io.BytesIO(z.read("data/PSAM/train/plot/" + field + ".npy")), allow_pickle=False)

        np.testing.assert_array_equal(read("coord"), c.xyz)
        seg, inst = read("segment"), read("instance")
        assert seg.dtype == inst.dtype == np.int32
        assert seg[:6].tolist() == [1, 2, 0, 3, 3, 1] and inst[:6].tolist() == [0, 1, 0, 2, 3, 0]
        assert json.loads(z.read("manifest.json"))["coarse_tree_proxy"] is True
    las.PredSemantic[1] = 10
    las.write(p)
    with pytest.raises(ValueError, match="PredSemantic"):
        load_point_cloud(p)


def test_full_rerun_mixed_voxels_do_not_resurrect_old_instance_ids(tmp_path):
    original = tmp_path / "coincident.laz"
    source(original, 180)
    cloud, _ = load_point_cloud(original, voxel_size=0.05, chunk_size=13)
    assert cloud.source_labels.shape == (90, 2)
    cloud.instance_id[:] = 56
    cloud.semantic_id[:] = 1
    cloud.confidence[:] = 0.5
    cloud.replace_source_labels = True
    project = save_project(tmp_path / "rerun.pclproj", cloud, default_forest_categories())
    saved, _, _ = load_project(project)
    assert saved.replace_source_labels and np.array_equal(saved.source_labels, cloud.source_labels)
    output = tmp_path / "all.laz"
    export_laz_full_resolution(saved, original, output, chunk_size=9)
    las = laspy.read(output)
    assert len(las.points) == 180 and (las.tree_id == 56).all() and (las.treeID == 56).all()
    assert (las.confidence == 0.5).all() and set(laspy.read(original).treeID) == {4, 7}
