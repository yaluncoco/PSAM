"""Lossless source-row alignment and explicit, reversible training data adapters."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import laspy
import numpy as np
from scipy.spatial import cKDTree

from .data_model import default_forest_categories, CategoryDef


def set_label_schema(header, categories):
    if not categories:
        return
    payload = json.dumps(
        {"version": 1, "categories": [c.to_dict() for c in categories]}, ensure_ascii=False
    ).encode("utf8")
    if len(payload) > 65535:
        raise ValueError("类别表超出 LAS VLR 容量，请保存工程文件。")
    for item in list(header.vlrs):
        if item.user_id == "PSAM" and item.record_id == 1:
            header.vlrs.remove(item)
    header.vlrs.append(
        laspy.VLR(user_id="PSAM", record_id=1, description="PSAM category schema", record_data=payload)
    )


def get_label_schema(header):
    for v in header.vlrs:
        if v.user_id != "PSAM" or v.record_id != 1:
            continue
        data = json.loads(v.record_data_bytes())
        if data.get("version") != 1:
            continue
        cats = [CategoryDef.from_dict(c) for c in data["categories"]]
        if (
            not cats
            or len(set(c.semantic_id for c in cats)) != len(cats)
            or any(not 0 <= c.semantic_id <= 65535 or any(not 0 <= ch <= 255 for ch in c.color) for c in cats)
        ):
            raise ValueError("文件中的 PSAM 类别定义无效。")
        return cats
    return None


def source_hash(header):
    # Hash the uncompressed records in file order (including GPS/intensity and
    # extra fields, so a swap of coincident returns is detected as well).
    h = hashlib.blake2b(digest_size=20)
    for array in (header.scales, header.offsets):
        h.update(np.asarray(array, dtype="<f8").tobytes())
    h.update(str(header.point_format.dtype().descr).encode())
    for v in [*header.vlrs, *(header.evlrs or [])]:
        if v.user_id == "LASF_Projection":
            h.update(v.record_data_bytes())
    return h


@contextmanager
def atomic_output(out, *sources):
    out = Path(out)
    for src in sources:
        if src and (
            Path(src).resolve() == out.resolve() or (out.exists() and Path(src).exists() and out.samefile(src))
        ):
            raise ValueError("导出不能覆盖原始点云。")
    out.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=out.parent, prefix=".psam-", suffix=out.suffix, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def _classes(categories, *names):
    return [c.semantic_id for c in (categories or default_forest_categories()) if c.name.casefold() in names]


def _safe_set(record, key, values):
    dtype = record.array.dtype[key]
    if np.issubdtype(dtype, np.integer):
        bounds = np.iinfo(dtype)
        if (
            values.min(initial=0) < bounds.min
            or values.max(initial=0) > bounds.max
            or (values.dtype.kind == "f" and not np.all(values == np.trunc(values)))
        ):
            raise ValueError(f"原字段 {key} ({dtype}) 无法无损存放标注，请选用工作点导出。")
    elif dtype.kind != "f" or (values.dtype.kind in "iu" and not np.array_equal(values, values.astype(dtype))):
        raise ValueError(f"原字段 {key} 的类型与标注不兼容。")
    record[key] = values


def satv2_labels(points):
    """Decode upstream prediction codes (not the 1-based training codes)."""
    raw = np.asarray(points["PredInstance"])
    part = np.asarray(points["PredSemantic"])
    if raw.size and (
        raw.min() < 0 or raw.max() > np.iinfo(np.int32).max or not np.all(raw == raw.astype(np.int32))
    ):
        raise ValueError("SegmentAnyTreeV2 实例编号无效。")
    if not np.isin(part, (0, 1, 2)).all():
        raise ValueError("PredSemantic 应为 0 地面、1 木质部或 2 叶片。")
    # A predicted instance has priority over the independent semantic head.
    return raw.astype(np.int32), np.where((raw > 0) | (part > 0), 1, 2).astype(np.int32)


def _preserve_source_labels(chunk, baseline, rows, missing, local, patch, inst, sem, conf):
    """Do not homogenise unedited, pre-labelled returns in the same voxel."""
    names = chunk.array.dtype.names
    key = next((k for k in ("psam_instance", "tree_id", "instance_id", "TreeID", "treeID") if k in names), None)
    original = np.maximum(0, np.asarray(chunk[key], np.int32)) if key else np.zeros(len(rows), np.int32)
    if key is None and {"PredInstance", "PredSemantic"} <= set(names):
        original, classes = satv2_labels(chunk)
    elif patch and "psam_class" in names:
        classes = np.asarray(chunk["psam_class"])
    elif "semantic_id" in names:
        classes = np.asarray(chunk["semantic_id"])
        if patch:
            classes = np.where(classes == 1, 2, np.where(classes == 2, 1, classes))
    elif key in ("treeID", "tree_id", "TreeID"):
        classes = (original > 0).astype(np.int32)
    else:
        classes = np.zeros(len(rows), np.int32)
    before = baseline[rows]
    unchanged = (before[:, 0] == inst) & (before[:, 1] == sem)
    # An edit should not overwrite another previously confirmed object hidden
    # behind the representative, even when both returns have identical XYZ.
    keep = missing | unchanged | ((original > 0) & (original != before[:, 0]))
    keep[local] = False
    inst[keep] = original[keep]
    sem[keep] = classes[keep]
    if "confidence" in names:
        conf[keep] = np.asarray(chunk["confidence"])[keep]
    else:
        conf[keep] = 1.0


def _write_labels(pts, cloud, indices, patch, categories, original=None, local=None):
    missing = indices < 0
    rows = np.maximum(indices, 0)
    inst = np.where(missing, 0, cloud.instance_id[rows])
    sem = np.where(missing, 0, cloud.semantic_id[rows])
    conf = np.where(missing, 0.0, cloud.confidence[rows])
    if original is not None and cloud.source_labels is not None and not cloud.replace_source_labels:
        _preserve_source_labels(original, cloud.source_labels, rows, missing, local, patch, inst, sem, conf)
    names = pts.array.dtype.names
    if patch:
        trees = np.isin(sem, _classes(categories, "tree", "trunk"))
        ground = np.isin(sem, _classes(categories, "ground"))
        # Preserve rich classes in a separate namespace. Never silently exchange
        # the patch convention (1=ground) and PSAM's forest preset (1=tree).
        _safe_set(pts, "psam_class", sem)
        _safe_set(pts, "psam_instance", inst)
        sem = np.where(ground, 1, np.where(trees, 2, 0))
        inst = np.where(trees, inst, 0)
        # A human exclusion is never turned into a positive training example.
        pts["train_mask"] = np.where(ground | (trees & (inst > 0)), pts["train_mask"], 0)
    for key in ("instance_id", "TreeID", "treeID", "tree_id"):
        if key in names:
            _safe_set(pts, key, inst)
    _safe_set(pts, "semantic_id", sem)
    _safe_set(pts, "confidence", conf)


def export_source(
    cloud, source_laz_path, out_path, chunk_size=1_000_000, progress_cb=None, *, categories=None, working_only=False
):
    """Copy records by row, optionally propagating labels to non-representatives."""
    from .io_engine import _pack_voxel_keys, _emit

    src = Path(source_laz_path)
    out = Path(out_path)
    if not cloud.num_points:
        raise ValueError("没有可以导出的点。")
    subset = cloud.original_point_count != cloud.num_points
    rows = cloud.source_rows
    if rows is None:
        if subset:
            raise ValueError("旧工程未记录抽稀前行号。请导出工作点，或重新打开原始 LAS / LAZ。")
        rows = np.arange(cloud.num_points, dtype=np.int64)
    if (
        len(rows) != cloud.num_points
        or rows[0] < 0
        or rows[-1] >= cloud.original_point_count
        or np.any(np.diff(rows) <= 0)
    ):
        raise ValueError("工程中的原始行号损坏，已停止导出。")
    if subset and cloud.voxel_size <= 0:
        raise ValueError("缺少原始体素尺寸，无法安全回填。")
    _emit(progress_cb, 2, "校验点序并准备标签…")
    if subset and not working_only:
        keys = _pack_voxel_keys(cloud.xyz, cloud.voxel_size)
        order = np.argsort(keys)
        keys = keys[order]
        index = None
    count = 0
    written = 0
    categories = categories or cloud.source_categories
    with atomic_output(out, src, cloud.source_path) as tmp, laspy.open(src) as reader:
        head = reader.header.copy()
        total = head.point_count
        digest = source_hash(head)
        if total != cloud.original_point_count:
            raise ValueError("原始点数变化，无法安全回填。")
        if head.point_format.id in (4, 5, 9, 10) or any(v.user_id == "copc" for v in head.vlrs):
            raise ValueError("波形或 COPC 索引文件不能直接重写，请选择工作点导出。")
        patch = cloud.source_schema == "forest-patches-1"
        set_label_schema(head, categories or cloud.source_categories)
        fields = {"confidence": np.float32, "semantic_id": np.int32}
        if patch:
            fields.update(psam_class=np.int32, psam_instance=np.int32)
        else:
            fields["tree_id"] = np.int32
        for name, dtype in fields.items():
            if name not in head.point_format.dimension_names:
                head.add_extra_dim(laspy.ExtraBytesParams(name=name, type=dtype))
        with laspy.open(tmp, mode="w", header=head) as writer:
            for chunk in reader.chunk_iterator(chunk_size):
                digest.update(chunk.array.tobytes())
                end = count + len(chunk)
                i, j = np.searchsorted(rows, [count, end])
                local = rows[i:j] - count
                xyz = np.column_stack(
                    [
                        (np.asarray(a) - o).astype(np.float32)
                        for a, o in zip((chunk.x, chunk.y, chunk.z), cloud.origin)
                    ]
                )
                if not np.array_equal(xyz[local], cloud.xyz[i:j]):
                    raise ValueError("原始点坐标或点序变化，已停止导出。")
                if working_only or not subset:
                    mapping = np.arange(i, j)
                    if subset:
                        chunk = chunk[local]
                else:
                    q = _pack_voxel_keys(xyz, cloud.voxel_size)
                    pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
                    mapping = order[pos]
                    unmatched = keys[pos] != q
                    if unmatched.any():
                        if index is None:
                            index = cKDTree(cloud.xyz)
                        d, idx = index.query(
                            xyz[unmatched], distance_upper_bound=cloud.voxel_size * 1.733, workers=-1
                        )
                        mapping[unmatched] = np.where(np.isfinite(d), idx, -1)
                    # Even when voxels are refined several times, each representative
                    # owns its source return. Identical XYZs never cause row swaps.
                    mapping[local] = np.arange(i, j)
                if len(chunk):
                    pts = laspy.ScaleAwarePointRecord.zeros(len(chunk), header=head)
                    for field in chunk.array.dtype.names:
                        pts.array[field] = chunk.array[field]
                    _write_labels(
                        pts,
                        cloud,
                        mapping,
                        patch,
                        categories,
                        chunk if subset and not working_only else None,
                        local,
                    )
                    writer.write_points(pts)
                    written += len(pts)
                count = end
                _emit(progress_cb, 5 + int(89 * end / total), f"按原始点序输出  {end:,} / {total:,}")
            if head.evlrs:
                writer.write_evlrs(head.evlrs)
        if (
            count != total
            or written != (cloud.num_points if working_only else total)
            or (cloud.source_digest and digest.hexdigest() != cloud.source_digest)
        ):
            raise ValueError("原始记录或点序已变化，未替换任何输出。请核对源文件。")
    _emit(progress_cb, 100, "点序校验通过，导出完成。")
    return out, written


def export_training(cloud, out_path, profile, categories=None, progress_cb=None, **options):
    """Backwards-compatible API. One profile or a sequence of profiles per archive."""
    from .training import write_bundle

    return write_bundle(cloud, out_path, profile, categories, progress_cb, **options)
