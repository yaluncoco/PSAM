"""Test individual payloads independently of the training pack's own reader."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import sys
from zipfile import ZipFile

import h5py
import numpy as np
import pytest

from pclabeler.core.data_model import PointCloudData, CategoryDef, default_forest_categories
from pclabeler.core.exchange import export_training
from pclabeler.core.training import valid_scene, prepare_labels
from pclabeler.core.io_engine import load_point_cloud
from tests.test_exchange import source


def sample(n=4109, channels=True):
    i = np.arange(n)
    c = PointCloudData(
        np.c_[i * 0.001, i % 9, i * 0],
        np.array([431111.0, 4444444.0, 90.0]),
        semantic_id=np.ones(n),
        instance_id=np.full(n, 83),
        parent_rows=2**54 + i,
        source_rows=i * 2,
        original_point_count=2 * n,
        train_mask=np.ones(n, bool),
    )
    if channels:
        c.rgb = np.column_stack((i % 255, i % 76, i % 250)).astype("u1")
        c.intensity = i.astype("f4")
    c.semantic_id[:8] = [0, 6, 1, 2, 1, 5, 1, 4]
    c.instance_id[:8] = [0, 0, 95, 77, 0, 83, 90, 200]
    c.train_mask[2] = False
    c.outlier_mask[6] = True
    return c


def test_multi_format_custom_validation_and_reader(tmp_path):
    c = sample()
    before = c.instance_id.copy()
    old_mask = c.train_mask.copy()
    path = export_training(
        c,
        tmp_path / "mix.zip",
        ["npz", "pointcept", "h5", "csv", "ply", "satv2", "kitti", "treelearn"],
        scene="site_A",
        split="val",
        safe_kitti=True,
    )
    with ZipFile(path) as z:
        assert z.testzip() is None
        m = json.loads(z.read("manifest.json"))
        assert m["num_classes"] == 5 and m["valid_rows"] == c.num_points - 4
        assert m["instance_map"] == {"0": 83, "1": 200} and m["files"]["treelearn"]["instance_map"] == {"1": 83}
        with np.load(io.BytesIO(z.read("npz/val/site_A.npz")), allow_pickle=False) as a:
            assert a["segment"][:8].tolist() == [-1, -1, -1, 1, 0, 4, -1, 3]
            assert a["instance"][:8].tolist() == [-1, -1, -1, -1, -1, 0, -1, 1]
            assert np.array_equal(a["valid"], a["segment"] >= 0) and np.array_equal(a["instance_id"], before)
            assert np.array_equal(a["source_index"], c.parent_rows)
            assert np.array_equal(a["origin"], c.origin)
            for key in ("coord", "color", "strength", "instance", "segment"):
                v = np.load(io.BytesIO(z.read("pointcept/val/site_A/" + key + ".npy")))
                assert np.array_equal(v.reshape(a[key].shape), a[key])
            labels = np.frombuffer(z.read("sequences/08/labels/000000.label"), "<u4")
            assert not labels[~a["valid"]].any()
            assert np.array_equal(labels[a["valid"]] & 65535, c.semantic_id[a["valid"]])
            rows = list(csv.DictReader(io.StringIO(z.read("csv/val/site_A.csv").decode())))
            assert int(rows[1]["source_index"]) == 2**54 + 1 and int(rows[3]["segment"]) == 1
            ply = z.read("ply/val/site_A.ply")
            header, body = ply.split(b"end_header\n")
            dtype = {"float": "<f4", "int": "<i4", "uchar": "u1"}
            cols = [line.split()[1:] for line in header.decode().splitlines() if line.startswith("property ")]
            points = np.frombuffer(body, dtype=[(key, dtype[k]) for k, key in cols])
            assert np.array_equal(points["instance"], a["instance"]) and np.array_equal(points["red"], c.rgb[:, 0])
            with h5py.File(io.BytesIO(z.read("h5/val/site_A.h5")), "r") as h:
                assert h["data"].shape == (2, 4096, 9) and h["label"].dtype == np.uint8
                mask = h["mask"][:]
                ids = h["working_row"][:][mask]
                assert np.array_equal(np.sort(ids), np.flatnonzero(a["valid"]))
                assert np.array_equal(h["label"][:][mask], a["segment"][ids])
                assert np.isfinite(h["data"][:]).all()
                assert np.allclose(
                    (h["data"][:, :, :3] + h["block_origin"][:][:, None, :])[mask], c.xyz[ids], atol=1e-5
                )
        z.extractall(tmp_path)
    out = subprocess.run([sys.executable, str(tmp_path / "read_training.py")], check=True, capture_output=True)
    assert (
        out.stdout.count(b"OK ") == 8
        and np.array_equal(before, c.instance_id)
        and np.array_equal(old_mask, c.train_mask)
    )


def test_custom_sparse_labels_constant_geometry_and_missing_channels(tmp_path):
    c = sample(8, False)
    c.xyz[:] = 1
    c.semantic_id[:] = [100, 2, 2, 100, 100, 5, 2, 0]
    cats = default_forest_categories() + [CategoryDef(100, "Spruce", "云杉", (2, 3, 4))]
    a = prepare_labels(c, cats)
    b = prepare_labels(c, cats, True)
    assert a.segment.tolist() == [5, 1, -1, 5, 5, 4, -1, -1] and b.segment.tolist() == [2, 0, -1, 2, 2, 1, -1, -1]
    with ZipFile(
        export_training(c, tmp_path / "mono.zip", ["pointcept", "h5", "npz"], cats, only_present=True)
    ) as z:
        cfg = json.loads(z.read("pointcept_config.json"))
        assert cfg["names"] == ["Ground", "Trunk", "Spruce"] and cfg["features"] == ["coord"]
        with h5py.File(io.BytesIO(z.read("h5/train/plot.h5")), "r") as h:
            assert h["data"].shape == (1, 4096, 3) and h["mask"][:].sum() == 5 and (h["data"][:] == 0).all()


def test_never_publish_partial_pack_and_invalid_names(tmp_path):
    c = sample(20)
    path = tmp_path / "old.zip"
    path.write_bytes(b"old")
    c.instance_id[:] = 0
    with pytest.raises(ValueError, match="树木"):
        export_training(c, path, ["npz", "treelearn"])
    assert not list(tmp_path.glob(".psam-*")) and path.read_bytes() == b"old"
    assert all(not valid_scene(k) for k in ("../plot", "/", ".:", "NUL", "com1", "aux", "中文", "x" * 65))
    with pytest.raises(ValueError):
        export_training(c, path, "csv", scene="../escape")
    with pytest.raises(ValueError):
        export_training(c, path, "npz", project_path=path)
    c.train_mask[:] = False
    with pytest.raises(ValueError, match="可训练"):
        export_training(c, path, "pointcept")
    assert path.read_bytes() == b"old"


def test_original_patch_preserves_sensor_and_review_rejects_changed_file(tmp_path):
    p = tmp_path / "0091"
    p.mkdir()
    f = p / "points.laz"
    old = source(f, patch=True)
    rows = np.arange(len(old.points))
    pts = np.column_stack([old.x, old.y, old.z, old.intensity, old.red, old.green, old.blue]).astype("f8")
    labels = np.column_stack(
        (old.semantic_id - 1, old.instance_id, old.train_mask, old.review_status, old.source_index, rows % 2)
    ).astype("i8")
    np.save(p / "points.npy", pts)
    np.save(p / "labels.npy", labels)
    doc = tmp_path / "patch_project.json"
    meta = json.loads(doc.read_text())
    meta.update(
        coordinate_unit="m",
        point_columns=["x_m", "y_m", "z_m", "intensity", "red", "green", "blue"],
        label_columns=["semantic", "instance", "train_mask", "review", "source_index", "seg_flagged"],
        semantic_mapping={"-1": "unknown", "0": "ground", "1": "tree"},
        patches=[
            dict(
                id="0091",
                point_count=len(rows),
                hashes={q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in p.iterdir()},
            )
        ],
    )
    doc.write_text(json.dumps(meta))
    c, _ = load_point_cloud(f)
    c.instance_id[4] = 702
    c.semantic_id[5] = 4
    c.train_mask[8] = False
    out = tmp_path / "patch.zip"
    export_training(c, out, "patch", scene="0091")
    with ZipFile(out) as z:
        new = np.load(io.BytesIO(z.read("patches/train/0091/labels.npy")))
        points = np.load(io.BytesIO(z.read("patches/train/0091/points.npy")))
        assert np.array_equal(points, pts) and np.array_equal(new[:, 3:], labels[:, 3:])
        assert not new[:3, 2].any() and new[4, 1] == 702
        assert new[5, :3].tolist() == [-1, 0, 0] and new[8, 2] == 0
    before = out.read_bytes()
    (p / "points.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="校验"):
        export_training(c, out, "patch")
    assert out.read_bytes() == before
