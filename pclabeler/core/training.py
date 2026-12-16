"""Point-aligned, atomic dataset writers. No Torch dependency in the workstation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .data_model import default_forest_categories
from .exchange import atomic_output, _classes
from .io_engine import _emit


# Short descriptions are shared by the dialog and the per-export instructions.
FORMATS = {
    "npz": (
        "NumPy / PyTorch",
        "NPZ",
        "局部坐标、原标签、连续类别、实例、置信度和有效掩码。附 PyTorch 分块读取器。",
    ),
    "pointcept": (
        "Pointcept",
        "NPY 目录",
        "DefaultDataset 目录。按已有通道写入坐标、颜色、强度、语义与实例，忽略码 −1。",
    ),
    "h5": (
        "PointNet 分块",
        "HDF5",
        "按空间邻近排列，每块 4096 点。只用有效点，尾块补位由 mask 标出。含 RGB 时为 9 通道，否则为 XYZ。",
    ),
    "ply": ("带标签点云", "PLY", "二进制小端。保留工程语义与实例、连续训练码、有效掩码和已有传感器通道。"),
    "csv": ("逐点标签表", "CSV", "每个工作点一行，含局部坐标、原标签、训练码及可用的源行号。大点云写入较慢。"),
    "treelearn": ("TreeLearn", "NPY", "单木训练：树号从 1 连续排列，已知非树为 0，未分类、禁训或无编号的树为 −1。"),
    "satv2": (
        "SegmentAnyTreeV2",
        "NPY 目录",
        "地面 1、树干 2、叶片或整树代理 3，其余 0。整树代理不是逐点叶片真值。",
    ),
    "kitti": (
        "SemanticKITTI 布局",
        "BIN + LABEL",
        "高 16 位是实例，低 16 位是工程类别，不套用道路类表。界面导出将无效点置 0。",
    ),
    "patch": (
        "原生林业切块",
        "双 NPY",
        "仅用于能验证原文件的 forest-patches-1 切块。保留原坐标、16 位颜色、复核状态和父点号。",
    ),
}


def suggest_scene(cloud):
    f = Path(cloud.source_path)
    name = f.parent.name if f.stem.lower() == "points" else f.stem
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_-")[:64]
    return clean if valid_scene(clean) else "scene_" + hashlib.sha256(cloud.source_path.encode()).hexdigest()[:8]


def valid_scene(name):
    return bool(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
        and not re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", name)
    )


def training_classes(categories):
    return sorted(
        (
            c
            for c in categories
            if c.semantic_id > 0
            and c.name.strip().casefold() not in {"noise", "unlabeled", "unlabelled", "unknown", "ignore", "void"}
        ),
        key=lambda c: c.semantic_id,
    )


def eligible(cloud):
    ok = ~np.asarray(cloud.outlier_mask, dtype=bool)
    if cloud.train_mask is not None:
        ok &= cloud.train_mask
    return ok


def _remap(ids, mask, base=0):
    keys, inverse = np.unique(ids[mask], return_inverse=True)
    result = np.full(len(ids), base - 1, dtype="<i4")
    result[mask] = inverse + base
    return result, {str(i + base): int(v) for i, v in enumerate(keys)}


@dataclass
class Labels:
    classes: list
    segment: np.ndarray
    instance: np.ndarray
    instance_map: dict
    valid: np.ndarray


def prepare_labels(cloud, categories, only_present=False):
    choices = training_classes(categories)
    if len({c.semantic_id for c in categories}) != len(categories):
        raise ValueError("类别表含重复编号，不能建立唯一映射。")
    ok = eligible(cloud)
    segment = np.full(cloud.num_points, -1, "<i4")
    table = []
    for c in choices:
        mask = ok & (cloud.semantic_id == c.semantic_id)
        count = int(mask.sum())
        if only_present and not count:
            continue
        segment[mask] = len(table)
        table.append(dict(index=len(table), count=count, **c.to_dict()))
    valid = segment >= 0
    instanced = np.isin(cloud.semantic_id, [c.semantic_id for c in choices if c.is_instance_class])
    instances, lookup = _remap(cloud.instance_id, valid & instanced & (cloud.instance_id > 0))
    return Labels(table, segment, instances, lookup, valid)


def _array(z, name, array):
    with z.open(name, "w", force_zip64=True) as f:
        np.lib.format.write_array(f, np.asarray(array), allow_pickle=False)


def _fields(c, l):
    data = {
        "coord": c.xyz,
        "semantic_id": c.semantic_id,
        "instance_id": c.instance_id,
        "segment": l.segment,
        "instance": l.instance,
        "valid": l.valid,
        "confidence": c.confidence,
        "outlier": c.outlier_mask,
    }
    for key, arr in [
        ("color", c.rgb),
        ("strength", c.intensity),
        ("source_rows", c.source_rows),
        ("source_index", c.parent_rows),
        ("train_mask", c.train_mask),
    ]:
        if arr is not None:
            data[key] = np.asarray(arr, dtype="<f4") if key == "strength" else arr
    return data


def _table(z, path, data, binary):
    columns = {}
    for k, v in data.items():
        if k == "coord":
            columns.update(zip(("x", "y", "z"), v.T))
        elif k == "color":
            columns.update(zip(("red", "green", "blue"), v.T))
        elif k in ("source_rows", "source_index") and binary:
            continue  # no standard int64 scalar in PLY
        else:
            columns["intensity" if k == "strength" else k] = v
    types = {"f": ("<f4", "float"), "b": ("u1", "uchar"), "u": ("u1", "uchar"), "i": ("<i4", "int")}
    with z.open(path, "w", force_zip64=True) as f:
        if binary:
            header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data['coord'])}"]
            header.extend(f"property {types[v.dtype.kind][1]} {k}" for k, v in columns.items())
            f.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        else:
            f.write((",".join(columns) + "\n").encode("ascii"))
        dtype = [(k, types[v.dtype.kind][0] if binary else v.dtype) for k, v in columns.items()]
        fmt = ",".join("%.9g" if v.dtype.kind == "f" else "%d" for v in columns.values()) + "\n"
        for start in range(0, len(data["coord"]), 65536):
            rows = np.empty(min(65536, len(data["coord"]) - start), dtype=dtype)
            for k, v in columns.items():
                rows[k] = v[start : start + len(rows)]
            if binary:
                f.write(rows.tobytes())
            else:
                f.write("".join(fmt % tuple(r) for r in rows.tolist()).encode("ascii"))
    return dict(path=path, columns=list(columns), rows=len(data["coord"]))


def _spatial_order(xy):
    """Morton order on the valid footprint, using a common scale for both axes."""
    xy = xy.astype(np.float64)
    xy -= xy.min(0)
    xy = (xy * (65535 / max(float(xy.max()), 1e-9))).astype(np.uint32)
    for shift, mask in ((8, 0x00FF00FF), (4, 0x0F0F0F0F), (2, 0x33333333), (1, 0x55555555)):
        xy = (xy | (xy << shift)) & mask
    return np.argsort(xy[:, 0] | (xy[:, 1] << 1), kind="stable")


def _hdf(z, path, c, l):
    import h5py

    size = 4096
    if len(l.classes) > 256:
        raise ValueError("HDF5 的 uint8 标签最多支持 256 个训练类，请改用 NPZ。")
    rows = np.flatnonzero(l.valid)
    rows = rows[_spatial_order(c.xyz[rows, :2])]
    count = (len(rows) + size - 1) // size
    channels = ["block_x", "block_y", "z_above_scene_min"]
    if c.rgb is not None:
        channels += ["r_01", "g_01", "b_01", "scene_x_01", "scene_y_01", "scene_z_01"]
    low = c.xyz[rows].min(0)
    span = c.xyz[rows].max(0) - low
    span[span == 0] = 1
    with TemporaryDirectory(prefix="psam-h5-") as folder:
        file = Path(folder) / "blocks.h5"
        with h5py.File(file, "w") as h:
            h.attrs["channels"] = ",".join(channels)
            h.attrs["origin"] = c.origin
            h.attrs["num_classes"] = len(l.classes)
            h.create_dataset("data", (count, size, len(channels)), dtype="<f4")
            h.create_dataset("block_origin", (count, 3), dtype="<f4")
            for key, dt in [("label", "u1"), ("instance", "<i4"), ("mask", "?"), ("working_row", "<i8")]:
                h.create_dataset(key, (count, size), dtype=dt)
            for i in range(count):
                ids = rows[i * size : (i + 1) * size]
                good = np.arange(size) < len(ids)
                ids = np.resize(ids, size)
                xyz = c.xyz[ids]
                offset = xyz[good].mean(0, dtype=np.float64).astype("<f4")
                offset[2] = low[2]
                h["block_origin"][i] = offset
                a = xyz - offset
                if c.rgb is not None:
                    a = np.column_stack([a, c.rgb[ids].astype(np.float32) / 255, (xyz - low) / span])
                h["data"][i] = a
                h["label"][i] = l.segment[ids]
                h["mask"][i] = good
                h["instance"][i] = l.instance[ids]
                h["working_row"][i] = ids
        z.write(file, path)
    return dict(
        path=path,
        channels=channels,
        blocks=count,
        size=size,
        rows=len(rows),
        padding="cyclic repeat, mask=false; exclude from loss",
        order="XY Morton order",
    )


def _digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _patch(z, prefix, c, cats, l):
    src = Path(c.source_path)
    p = src.parent
    if c.source_schema != "forest-patches-1" or c.parent_rows is None or src.name.lower() != "points.laz":
        raise ValueError("原生双 NPY 需要从 forest-patches-1 的 points.laz 打开，其他点云请用通用 NPZ。")
    doc = json.loads((p.parent / "patch_project.json").read_text(encoding="utf-8-sig"))
    patch = next((item for item in doc.get("patches", []) if item["id"] == p.name), None)
    if (
        not patch
        or doc.get("schema") != "forest-patches-1"
        or doc.get("coordinate_unit") != "m"
        or doc.get("point_columns") != ["x_m", "y_m", "z_m", "intensity", "red", "green", "blue"]
        or doc.get("label_columns")
        != ["semantic", "instance", "train_mask", "review", "source_index", "seg_flagged"]
        or doc.get("semantic_mapping") != {"-1": "unknown", "0": "ground", "1": "tree"}
    ):
        raise ValueError("原切块清单或字段定义不符，未写出。")
    for name in ("points.laz", "points.npy", "labels.npy"):
        if _digest(p / name) != patch["hashes"].get(name):
            raise ValueError(f"{name} 与原清单校验值不符，未写出。")
    rows = c.source_rows
    if rows is None and c.original_point_count == c.num_points:
        rows = np.arange(c.num_points)
    if rows is None or rows.min() < 0 or rows.max() >= patch["point_count"] or np.any(np.diff(rows) <= 0):
        raise ValueError("缺少有效原始行号。")
    points = np.load(p / "points.npy", allow_pickle=False, mmap_mode="r")[rows]
    labels = np.load(p / "labels.npy", allow_pickle=False, mmap_mode="r")[rows]
    if (
        points.shape != (len(rows), 7)
        or labels.shape != (len(rows), 6)
        or labels.dtype != np.int64
        or points.dtype != np.float64
        or not np.array_equal(labels[:, 4], c.parent_rows)
        or not np.allclose(points[:, :3] - c.origin, c.xyz, atol=0.001, rtol=0)
    ):
        raise ValueError("切块与工程坐标或父点号不一致，未写出。")
    tree = np.isin(c.semantic_id, _classes(cats, "tree", "trunk"))
    ground = np.isin(c.semantic_id, _classes(cats, "ground"))
    labels[:, 0] = np.where(tree, 1, np.where(ground, 0, -1))
    labels[:, 1] = np.where(tree, c.instance_id, 0)
    labels[:, 2] = (labels[:, 2] == 1) & l.valid & (ground | (tree & (c.instance_id > 0)))
    if not labels[:, 2].any():
        raise ValueError("切块中没有可训练的地面或带编号树木。")
    _array(z, prefix + "points.npy", points)
    _array(z, prefix + "labels.npy", labels)
    return dict(
        path=prefix,
        coordinates="world_m",
        point_columns=doc["point_columns"],
        label_columns=doc["label_columns"],
        label_map=doc["semantic_mapping"],
        valid_rows=int(labels[:, 2].sum()),
        review="source metadata, not a verification of edits",
    )


def _specific(z, profile, c, cats, l, scene, split, safe_kitti):
    ids, sem = c.instance_id, c.semantic_id
    if profile == "treelearn":
        trees = l.valid & np.isin(sem, _classes(cats, "tree", "trunk")) & (ids > 0)
        background = l.valid & np.isin(
            sem, _classes(cats, "ground", "low vegetation", "shrub", "building", "vehicle", "pole")
        )
        if not trees.any():
            raise ValueError("没有带实例编号的树木。请先标注树木或树干，再导出 TreeLearn。")
        labels, lookup = _remap(ids, trees, 1)
        labels[~(trees | background)] = -1
        if len(lookup) > 2**24:
            raise ValueError("TreeLearn float32 无法无损表示所有树号。")
        path = f"forests/{scene}.npy"
        data = np.empty((len(ids), 4), "<f4")
        data[:, :3] = c.xyz
        data[:, 3] = labels
        _array(z, path, data)
        return dict(
            path=path,
            label_map={"-1": "ignore", "0": "non-tree", "1+": "tree"},
            instance_map=lookup,
            valid_rows=int((labels >= 0).sum()),
        )
    if profile == "satv2":
        parts = np.zeros(len(ids), "<i4")
        for i, names in enumerate([("ground",), ("trunk", "wood"), ("tree", "leaf")], 1):
            parts[l.valid & np.isin(sem, _classes(cats, *names))] = i
        keep = (parts >= 2) & (ids > 0)
        if not keep.any():
            raise ValueError("没有带实例编号的有效树木，请先确认树木标注。")
        instances, lookup = _remap(ids, keep, 1)
        prefix = f"data/PSAM/{split}/{scene}/"
        for name, arr in [("coord", c.xyz), ("segment", parts), ("instance", instances)]:
            _array(z, prefix + name + ".npy", arr)
        return dict(
            path=prefix,
            label_map={"0": "unlabelled", "1": "ground", "2": "wood (trunk)", "3": "leaf or coarse tree proxy"},
            coarse_tree_proxy=True,
            instance_map=lookup,
            valid_rows=int((parts > 0).sum()),
        )
    if profile == "patch":
        return _patch(z, f"patches/{split}/{scene}/", c, cats, l)
    if any(a.min(initial=0) < 0 or a.max(initial=0) > 65535 for a in (ids, sem)):
        raise ValueError("SemanticKITTI 二进制只支持 0–65535 的语义与实例编号；未截断或写入。")
    packed = (ids.astype("<u4") << 16) | sem.astype("<u4")
    if safe_kitti:
        packed[~l.valid] = 0
    points = np.zeros((len(ids), 4), "<f4")
    points[:, :3] = c.xyz
    if c.intensity is not None:
        points[:, 3] = c.intensity
    seq = {"train": "00", "val": "08", "test": "11"}[split]
    prefix = f"sequences/{seq}/"
    z.writestr(prefix + "velodyne/000000.bin", points.tobytes())
    z.writestr(prefix + "labels/000000.label", packed.tobytes())
    _array(z, "valid_mask.npy", l.valid)
    return dict(
        path=prefix,
        semantics="PSAM category IDs, not official road classes",
        layout="uint32 LE: instance << 16 | semantic",
        invalid_zeroed=bool(safe_kitti),
        intensity="raw" if c.intensity is not None else "missing: zero",
    )


def write_bundle(
    cloud,
    out_path,
    profile,
    categories=None,
    progress_cb=None,
    *,
    scene="plot",
    split="train",
    only_present=False,
    safe_kitti=False,
    project_path=None,
):
    c = cloud
    profiles = [profile] if isinstance(profile, str) else list(dict.fromkeys(profile))
    if not profiles or any(p not in FORMATS for p in profiles):
        raise ValueError("未知的训练格式")
    if not valid_scene(scene) or split not in ("train", "val", "test"):
        raise ValueError("场景名或数据划分无效。")
    cats = categories or c.source_categories or default_forest_categories()
    if not c.num_points or not np.isfinite(c.xyz).all() or not np.isfinite(c.origin).all():
        raise ValueError("点云为空或包含非有限坐标。")
    if c.intensity is not None and (c.intensity.shape != (c.num_points,) or not np.isfinite(c.intensity).all()):
        raise ValueError("强度列无效。")
    if c.rgb is not None and (c.rgb.shape != (c.num_points, 3) or c.rgb.dtype != np.uint8):
        raise ValueError("RGB 需要三列 uint8。")
    if c.instance_id.min() < 0:
        raise ValueError("工程实例编号不能为负。")
    if not np.isfinite(c.confidence).all():
        raise ValueError("置信度包含非有限值。")
    _emit(progress_cb, 3, "检查类别、禁训区域与点序…")
    l = prepare_labels(c, cats, only_present)
    if not l.valid.any() and (profiles != ["kitti"] or safe_kitti):
        raise ValueError("没有可训练的点。请检查标注、类别、禁训区域和离群点。")
    data = _fields(c, l)
    files = {}
    info = dict(
        schema="psam-training-2",
        format=profiles[0] if len(profiles) == 1 else "multi",
        scene=scene,
        split=split,
        coordinates="local_xyz_m",
        world_origin=c.origin.tolist(),
        rows=c.num_points,
        original_rows=int(c.original_point_count),
        order="working",
        source=Path(c.source_path).name,
        source_record_digest=c.source_digest,
        categories=[k.to_dict() for k in cats],
        synthetic=c.source_path.startswith("demo:"),
        voxel_size_m=float(c.voxel_size),
        training_classes=l.classes,
        num_classes=len(l.classes),
        ignore_index=-1,
        valid_rows=int(l.valid.sum()),
        instance_map=l.instance_map,
        present_only=bool(only_present),
        files=files,
        source_rows="source_rows.npy"
        if c.source_rows is not None
        else ("identity" if c.num_points == c.original_point_count else "unavailable"),
        train_mask="source eligibility only; use valid or the selected format mask for training",
    )
    out = Path(out_path)
    if out.suffix.lower() != ".zip":
        raise ValueError("训练包请保存为 .zip，不能覆盖原始文件。")
    with (
        atomic_output(out, c.source_path, project_path) as tmp,
        ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=3) as z,
    ):
        for key in ("source_rows", "source_index", "train_mask"):
            if key in data:
                _array(z, key + ".npy", data[key])
        for i, p in enumerate(profiles):
            _emit(
                progress_cb,
                8 + int(86 * i / len(profiles)),
                f"正在写入 {FORMATS[p][0]}  ·  {i + 1}/{len(profiles)}",
            )
            path = f"{p}/{split}/{scene}.{p}"
            if p == "npz":
                with z.open(path, "w", force_zip64=True) as f:
                    np.savez(f, **data, origin=c.origin)
                item = dict(path=path, keys=list(data) + ["origin"])
            elif p == "pointcept":
                prefix = f"pointcept/{split}/{scene}/"
                keys = []
                for k in ("coord", "color", "strength", "segment", "instance"):
                    if k in data:
                        _array(z, prefix + k + ".npy", data[k].reshape(-1, 1) if k == "strength" else data[k])
                        keys.append(k)
                item = dict(
                    path=prefix,
                    keys=keys,
                    data_root="pointcept",
                    type="DefaultDataset",
                    split=split,
                    ignore_index=-1,
                )
                config = dict(
                    dataset=dict(type="DefaultDataset", data_root="pointcept", split=split, ignore_index=-1),
                    num_classes=len(l.classes),
                    names=[cls["name"] for cls in l.classes],
                    ignore_index=-1,
                    features=[k for k in keys if k not in ("segment", "instance")],
                )
                z.writestr("pointcept_config.json", json.dumps(config, ensure_ascii=False, indent=2))
            elif p == "h5":
                item = _hdf(z, path, c, l)
            elif p in ("csv", "ply"):
                item = _table(z, path, data, p == "ply")
            else:
                item = _specific(z, p, c, cats, l, scene, split, safe_kitti)
            files[p] = item
            if len(profiles) == 1 and p in ("treelearn", "kitti", "satv2"):
                info.update({k: v for k, v in item.items() if k != "valid_rows"})
        _emit(progress_cb, 96, "写入读取脚本、坐标原点与标签映射…")
        z.writestr("manifest.json", json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
        z.write(Path(__file__).with_name("read_training.py"), "read_training.py")
        notes = [
            f"PSAM  ·  {scene} / {split}",
            f"工作点 {c.num_points:,} / 源点 {c.original_point_count:,}。通用语义有效 {info['valid_rows']:,}。",
            "解压，在该目录运行 python read_training.py （依赖 numpy；HDF5 另需 h5py）。读取器无需安装 PSAM。",
            f"已有 PyTorch 时可运行 python read_training.py --train-step {profiles[0]} 试跑一次语义训练。将末项换为以下任一格式：{', '.join(profiles)}。",
            "read(kind) 返回各格式原码；Blocks(kind) 供 PyTorch DataLoader 使用，输出类别顺序见 dataset.class_names，补位标签 −1。",
            "通用训练码 segment 从 0 开始，−1 忽略，instance 从 0 开始，−1 无实例；semantic_id / instance_id 是工程原码。",
            "坐标为局部米，加 manifest.json 的 world_origin 还原。原生林业切块为世界米，HDF5 先加 block_origin。",
            "训练、验证、测试应按独立地块分开，避免相邻重叠样地泄漏。预标注不等于人工真值。",
            "语义训练码 → 工程号：",
        ]
        notes.extend(f"{t['index']} → {t['semantic_id']}   {t['name']}   {t['count']:,} 点" for t in l.classes)
        notes += ["", "各格式的路径和专用映射以 manifest.json 的 files 为准。"]
        for p in profiles:
            notes.append(f"{FORMATS[p][0]}   {files[p]['path']}   {FORMATS[p][2]}")
            if p == "kitti":
                notes.append("使用 valid_mask.npy，请为不同场景分配独立序列目录或重新编号帧，勿覆盖 000000。")
        if sum(t["count"] > 0 for t in l.classes) == 1:
            notes.append("注意：只有一个有效语义类，不能单独学到类间差异。")
        z.writestr("README.txt", "\n".join(notes) + "\n")
    _emit(progress_cb, 100, "训练包导出完成")
    return out
