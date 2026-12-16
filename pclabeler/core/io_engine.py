"""Point cloud chunked I/O, automatic voxel downsampling, world-coord export, and full-res back-mapping.

Supports:
- Reading: LAZ, LAS (chunked streaming for 25M+ points), PCD (ASCII & binary), PLY, XYZ/TXT
- Auto voxel downsampling: targets ~2.55–2.73M points, hard cap 3.0M (§3.3)
- Float32 local origin shift on load; float64 world coordinate restoration on export (§3.3)
- High-altitude outlier detection (§3.3, §7)
- Export: LAZ with tree_id / semantic_id / confidence, full-resolution back-mapped LAZ, CSV inventory
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import laspy
import numpy as np
from scipy.ndimage import map_coordinates
from .exchange import atomic_output, source_hash, export_source, get_label_schema, set_label_schema, satv2_labels

from pclabeler.core.data_model import CategoryDef, ImportSummary, InstanceRecord, PointCloudData, SCAN_VERTEX
from pclabeler.segmentation.dtm import build_dtm, detect_high_altitude_outliers

ProgressCallback = Optional[Callable[[int, str], None]]


def _emit(cb: ProgressCallback, pct: int, msg: str) -> None:
    if cb is not None:
        cb(int(np.clip(pct, 0, 100)), msg)


def estimate_auto_voxel_size(
    num_points: int,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    target_points: int = 2_650_000,
) -> float:
    """Estimate voxel size (meters) to downsample large forest/outdoor point clouds to ~2.55–2.73M pts.

    For the reference 25.18M-point plot (120.7 x 146.4 x 65.9 m, canopy height ~18m):
    effective occupied surface/canopy area scales with area_xy * effective_layers,
    yielding ~0.21–0.24m voxel size.
    """
    if num_points <= target_points:
        return 0.0
    extent = np.maximum(bbox_max - bbox_min, 0.1)
    area_xy = float(extent[0] * extent[1])
    # Forest/outdoor MLS scans occupy an effective canopy/trunk thickness of ~min(extent_z, 22m)
    eff_z = min(float(extent[2]), 24.0)
    # Empirical occupancy ratio (~0.18 of bounding volume for MLS forest)
    eff_vol = max(1.0, area_xy * max(eff_z, 1.0) * 0.14)
    est_v = (eff_vol / float(target_points)) ** (1.0 / 3.0)
    # Also bound by point-count ratio cube-root heuristic
    ratio_v = 0.05 * ((num_points / float(target_points)) ** 0.68)
    voxel = float(np.clip(0.5 * (est_v + ratio_v), 0.05, 1.0))
    return round(voxel, 3)


def _pack_voxel_keys(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    """Pack integer 3D voxel indices into collision-free uint64 keys (21 bits per axis; reject overflow rather than saturating)."""
    inv_v = 1.0 / float(voxel_size)
    # Shift by +500_000 so negative local coords stay non-negative (21 bits per axis = up to 2M voxels)
    cells = np.floor(xyz * inv_v)
    if (
        not np.isfinite(cells).all()
        or cells.min(initial=0) < -500_000
        or cells.max(initial=0) >= (1 << 21) - 500_000
    ):
        raise ValueError("坐标超出体素索引范围，请增大体素或分块处理，避免不同位置被合并。")
    q = (cells.astype(np.int64) + 500_000).astype(np.uint64)
    return (q[:, 0] << np.uint64(42)) | (q[:, 1] << np.uint64(21)) | q[:, 2]


def voxel_downsample_arrays(
    xyz: np.ndarray,
    voxel_size: float,
    rgb: Optional[np.ndarray] = None,
    intensity: Optional[np.ndarray] = None,
    gps_time: Optional[np.ndarray] = None,
    instance_id: Optional[np.ndarray] = None,
    semantic_id: Optional[np.ndarray] = None,
    confidence: Optional[np.ndarray] = None,
) -> Tuple[
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """Deduplicate points by keeping one representative per 3D voxel."""
    if voxel_size <= 0.0 or len(xyz) == 0:
        return xyz, rgb, intensity, gps_time, instance_id, semantic_id, confidence
    keys = _pack_voxel_keys(xyz, voxel_size)
    _, keep_idx = np.unique(keys, return_index=True)
    keep_idx.sort()
    return (
        xyz[keep_idx],
        rgb[keep_idx] if rgb is not None else None,
        intensity[keep_idx] if intensity is not None else None,
        gps_time[keep_idx] if gps_time is not None else None,
        instance_id[keep_idx] if instance_id is not None else None,
        semantic_id[keep_idx] if semantic_id is not None else None,
        confidence[keep_idx] if confidence is not None else None,
    )


def _normalize_las_rgb(chunk) -> Optional[np.ndarray]:
    dims = set(chunk.point_format.dimension_names)
    if not {"red", "green", "blue"}.issubset(dims):
        return None
    r = np.asarray(chunk.red)
    g = np.asarray(chunk.green)
    b = np.asarray(chunk.blue)
    # Standard LAS stores 16-bit color (0..65535); some tools write 8-bit (0..255)
    mx = int(max(r.max(initial=0), g.max(initial=0), b.max(initial=0)))
    if mx > 255:
        rgb = np.column_stack([(r >> 8), (g >> 8), (b >> 8)]).astype(np.uint8)
    else:
        rgb = np.column_stack([r, g, b]).astype(np.uint8)
    return rgb


def _forest_patch_labels(path: Path, dims: set[str]) -> bool:
    """Only translate explicitly documented forest patch IDs, never infer from colors or counts."""
    if (
        "tree_id" in dims
        or path.name.lower() != "points.laz"
        or not {"semantic_id", "instance_id", "source_index", "train_mask"} <= dims
    ):
        return False
    manifest = path.parent.parent / "patch_project.json"
    try:
        with manifest.open(encoding="utf-8-sig") as fp:
            doc = json.load(fp)
    except (OSError, ValueError):
        return False
    return (
        isinstance(doc, dict)
        and doc.get("schema") == "forest-patches-1"
        and doc.get("laz_semantic_mapping") == {"0": "unknown", "1": "ground", "2": "tree"}
    )


def _read_las_laz(
    path: Path,
    voxel_size: Optional[float],
    target_points: int,
    max_points: int,
    chunk_size: int,
    progress_cb: ProgressCallback,
    keep_scan: bool,
) -> Tuple[PointCloudData, ImportSummary]:
    _emit(progress_cb, 2, f"正在打开点云文件：{path.name}")
    with laspy.open(str(path)) as reader:
        header = reader.header
        digest = source_hash(header)
        row_parts = []
        parents = []
        validity = []
        source_categories = get_label_schema(header)
        total_pts = int(header.point_count)
        bbox_min = np.array([header.x_min, header.y_min, header.z_min], dtype=np.float64)
        bbox_max = np.array([header.x_max, header.y_max, header.z_max], dtype=np.float64)
        origin = bbox_min.copy()

        if voxel_size is None:
            vsize = estimate_auto_voxel_size(total_pts, bbox_min, bbox_max, target_points=target_points)
        else:
            vsize = max(0.0, float(voxel_size))

        # LAS is already being decoded here. Keep its real samples in one bounded,
        # display-only stream rather than re-reading the file or inflating the ML input.
        scan = None
        if keep_scan and vsize > 0 and total_pts <= 32_000_000:
            try:
                scan = np.empty(total_pts, dtype=SCAN_VERTEX)
            except MemoryError:
                pass  # The editable voxel cloud remains fully functional.

        dims = set(header.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"}.issubset(dims)
        has_intensity = "intensity" in dims
        has_gps = "gps_time" in dims
        tree_dim = next((name for name in ("tree_id", "instance_id", "TreeID", "treeID") if name in dims), None)
        restored_patch = {"psam_instance", "psam_class", "train_mask", "source_index", "instance_id"} <= dims
        if restored_patch:
            tree_dim = "psam_instance"
        is_patch = not restored_patch and _forest_patch_labels(path, dims)
        has_sem_id = "semantic_id" in dims
        is_satv2 = tree_dim is None and not has_sem_id and {"PredInstance", "PredSemantic"} <= dims
        has_conf = "confidence" in dims

        xyz_parts: List[np.ndarray] = []
        rgb_parts: List[np.ndarray] = []
        int_parts: List[np.ndarray] = []
        gps_parts: List[np.ndarray] = []
        inst_parts: List[np.ndarray] = []
        sem_parts: List[np.ndarray] = []
        conf_parts: List[np.ndarray] = []

        seen_keys: Optional[np.ndarray] = None
        processed = 0
        chunk_idx = 0

        for chunk in reader.chunk_iterator(chunk_size):
            chunk_idx += 1
            n_c = len(chunk)
            digest.update(chunk.array.tobytes())
            if n_c == 0:
                continue

            lx = (np.asarray(chunk.x, dtype=np.float64) - origin[0]).astype(np.float32)
            ly = (np.asarray(chunk.y, dtype=np.float64) - origin[1]).astype(np.float32)
            lz = (np.asarray(chunk.z, dtype=np.float64) - origin[2]).astype(np.float32)
            xyz_c = np.column_stack([lx, ly, lz])
            rgb_c = _normalize_las_rgb(chunk) if has_rgb else None
            if scan is not None:
                block = scan[processed : processed + n_c]
                block["xyz"] = xyz_c
                block["rgb"] = rgb_c if rgb_c is not None else 220
                block["padding"] = 0
                block["intensity"] = chunk.intensity if has_intensity else 0

            if vsize > 0.0:
                keys_c = _pack_voxel_keys(xyz_c, vsize)
                uniq_keys, keep_local = np.unique(keys_c, return_index=True)
                if seen_keys is not None and seen_keys.size > 0:
                    # Drop voxels already seen in previous chunks
                    is_new = ~np.isin(uniq_keys, seen_keys, assume_unique=True)
                    keep_local = keep_local[is_new]
                    new_keys = uniq_keys[is_new]
                    if new_keys.size > 0:
                        seen_keys = np.concatenate([seen_keys, new_keys])
                else:
                    seen_keys = uniq_keys
                keep_local.sort()
                xyz_c = xyz_c[keep_local]
            else:
                keep_local = None

            if len(xyz_c) > 0:
                row_parts.append(
                    processed + (keep_local if keep_local is not None else np.arange(n_c, dtype=np.int64))
                )
                if is_patch or restored_patch:
                    take = slice(None) if keep_local is None else keep_local
                    parents.append(np.asarray(chunk["source_index"][take], np.int64).copy())
                    validity.append(np.asarray(chunk["train_mask"][take], bool).copy())
                xyz_parts.append(xyz_c)
                if rgb_c is not None:
                    rgb_parts.append(rgb_c[keep_local] if keep_local is not None else rgb_c)
                if has_intensity:
                    ic = np.asarray(chunk.intensity, dtype=np.float32)
                    int_parts.append(ic[keep_local] if keep_local is not None else ic)
                if has_gps:
                    gc = np.asarray(chunk.gps_time, dtype=np.float64)
                    gps_parts.append(gc[keep_local] if keep_local is not None else gc)
                if is_satv2:
                    pred, classes = satv2_labels(chunk)
                    take = slice(None) if keep_local is None else keep_local
                    inst_parts.append(pred[take])
                    sem_parts.append(classes[take])
                if tree_dim is not None:
                    raw = np.asarray(chunk[tree_dim])
                    if raw.size and (
                        raw.max() > np.iinfo(np.int32).max
                        or raw.min() < -1
                        or not np.all(raw == raw.astype(np.int32))
                    ):
                        raise ValueError(f"实例字段 {tree_dim} 超出整数范围，不能安全导入。")
                    tc = np.maximum(0, raw.astype(np.int32))
                    inst_parts.append(tc[keep_local] if keep_local is not None else tc)
                if has_sem_id:
                    raw_sem = np.asarray(chunk["psam_class" if restored_patch else "semantic_id"])
                    if raw_sem.size and (
                        raw_sem.min() < 0
                        or raw_sem.max() > np.iinfo(np.int32).max
                        or not np.all(raw_sem == raw_sem.astype(np.int32))
                    ):
                        raise ValueError("语义标签必须是有效的非负整数，已停止导入。")
                    sc = raw_sem.astype(np.int32)
                    sem_parts.append(sc[keep_local] if keep_local is not None else sc)
                if has_conf:
                    cc = np.asarray(chunk["confidence"], dtype=np.float32)
                    conf_parts.append(cc[keep_local] if keep_local is not None else cc)

            processed += n_c
            pct = 5 + int(70 * processed / max(1, total_pts))
            _emit(progress_cb, pct, f"分块读取中：{processed:,} / {total_pts:,} 点 (体素 {vsize:.3f}m)")

    if processed != total_pts:
        raise ValueError("文件记录不完整，点数与文件头不一致。")
    if not xyz_parts:
        xyz = np.zeros((0, 3), dtype=np.float32)
        rgb = None
        intensity = None
        gps_time = None
        inst_arr = np.zeros(0, dtype=np.int32)
        sem_arr = np.zeros(0, dtype=np.int32)
        conf_arr = np.ones(0, dtype=np.float32)
    else:
        xyz = np.vstack(xyz_parts)
        rgb = np.vstack(rgb_parts) if rgb_parts else None
        intensity = np.concatenate(int_parts) if int_parts else None
        gps_time = np.concatenate(gps_parts) if gps_parts else None
        inst_arr = np.concatenate(inst_parts) if inst_parts else np.zeros(len(xyz), dtype=np.int32)
        sem_arr = np.concatenate(sem_parts) if sem_parts else np.zeros(len(xyz), dtype=np.int32)
        conf_arr = np.concatenate(conf_parts) if conf_parts else np.ones(len(xyz), dtype=np.float32)

    parent_rows = np.concatenate(parents) if parents else None
    train_mask = np.concatenate(validity) if validity else None
    source_rows = np.concatenate(row_parts) if row_parts else np.zeros(0, np.int64)
    if is_patch:
        # Forest-patches LAZ uses 1=ground/2=tree; the workstation uses 1=tree/2=ground.
        sem_arr = np.where(sem_arr == 1, 2, np.where(sem_arr == 2, 1, sem_arr)).astype(np.int32)
    elif not has_sem_id and tree_dim in ("tree_id", "TreeID", "treeID"):
        sem_arr[inst_arr > 0] = 1

    # Strictly enforce max_points cap (default 3,000,000) by refining voxel size if needed
    refine_iter = 0
    while len(xyz) > max_points and refine_iter < 6:
        refine_iter += 1
        scale = (len(xyz) / float(target_points)) ** (1.0 / 2.2)
        vsize = round(max(vsize * scale, vsize + 0.02, 0.05), 3)
        _emit(progress_cb, 78 + refine_iter * 2, f"点云超过上限，自动细化体素至 {vsize:.3f}m...")
        keep = np.sort(np.unique(_pack_voxel_keys(xyz, vsize), return_index=True)[1])
        xyz, rgb, intensity, gps_time, inst_arr, sem_arr, conf_arr, parent_rows, train_mask, source_rows = (
            a[keep] if a is not None else None
            for a in (
                xyz,
                rgb,
                intensity,
                gps_time,
                inst_arr,
                sem_arr,
                conf_arr,
                parent_rows,
                train_mask,
                source_rows,
            )
        )

    _emit(progress_cb, 90, "构建地面 DTM 并检测高空离群点...")
    dtm = build_dtm(xyz, cell_size=1.5)
    outlier_mask, cutoff = detect_high_altitude_outliers(xyz, agl=dtm.agl)
    if scan is not None and (processed != total_pts or len(xyz) >= total_pts):
        scan = None
    if scan is not None:
        _emit(progress_cb, 95, "准备原始扫描图层…")
        for start in range(0, total_pts, chunk_size):
            block = scan[start : start + chunk_size]
            x, y, z = block["xyz"].T
            uv = [(y - dtm.y_min) / dtm.cell_size, (x - dtm.x_min) / dtm.cell_size]
            block["agl"] = z - map_coordinates(dtm.grid_z, uv, order=1, mode="nearest")
        scan.flags.writeable = False

    cloud = PointCloudData(
        source_labels=np.column_stack((inst_arr, sem_arr))
        if len(xyz) < total_pts and (has_sem_id or tree_dim or is_satv2)
        else None,
        source_categories=source_categories,
        parent_rows=parent_rows,
        train_mask=train_mask,
        scan_vertices=scan,
        source_rows=source_rows,
        source_digest=digest.hexdigest(),
        source_schema="forest-patches-1" if is_patch or restored_patch else "satv2" if is_satv2 else "las",
        scan_cutoff=cutoff if np.any(outlier_mask) else float("inf"),
        xyz=xyz,
        origin=origin,
        rgb=rgb,
        intensity=intensity,
        gps_time=gps_time,
        source_path=str(path),
        original_point_count=total_pts,
        voxel_size=vsize,
        outlier_mask=outlier_mask,
        instance_id=inst_arr if inst_arr is not None else np.zeros(len(xyz), dtype=np.int32),
        semantic_id=sem_arr if sem_arr is not None else np.zeros(len(xyz), dtype=np.int32),
        confidence=conf_arr if conf_arr is not None else np.ones(len(xyz), dtype=np.float32),
        ground_z=dtm.ground_z,
    )
    w_min, w_max = cloud.world_bounds
    summary = ImportSummary(
        source_path=str(path),
        file_format=path.suffix.lstrip(".").upper(),
        original_point_count=total_pts,
        retained_point_count=cloud.num_points,
        voxel_size=vsize,
        outlier_count=int(outlier_mask.sum()),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        world_min=(float(w_min[0]), float(w_min[1]), float(w_min[2])),
        world_max=(float(w_max[0]), float(w_max[1]), float(w_max[2])),
        has_rgb=rgb is not None,
        has_intensity=intensity is not None,
    )
    _emit(progress_cb, 100, "点云加载完成")
    return cloud, summary


def _read_pcd(
    path: Path,
    voxel_size: Optional[float],
    target_points: int,
    max_points: int,
    progress_cb: ProgressCallback,
) -> Tuple[PointCloudData, ImportSummary]:
    """Read ASCII or uncompressed binary PCD files."""
    _emit(progress_cb, 5, f"正在解析 PCD 文件：{path.name}")
    header_lines: List[str] = []
    with open(path, "rb") as fp:
        while True:
            raw = fp.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line.upper().startswith("DATA "):
                data_offset = fp.tell()
                break
        else:
            raise ValueError("无效的 PCD 文件：缺少 DATA 头部")

        meta: Dict[str, List[str]] = {}
        for line in header_lines:
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            meta[parts[0].upper()] = parts[1:]

        fields = [f.lower() for f in meta.get("FIELDS", [])]
        sizes = [int(s) for s in meta.get("SIZE", [])]
        types = [t.upper() for t in meta.get("TYPE", [])]
        counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
        n_pts = int(meta.get("POINTS", ["0"])[0])
        data_fmt = meta.get("DATA", ["ascii"])[0].lower()

        if "x" not in fields or "y" not in fields or "z" not in fields:
            raise ValueError("PCD 文件缺少 x/y/z 字段")

        fp.seek(data_offset)
        if data_fmt == "ascii":
            arr = np.loadtxt(fp, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            xi, yi, zi = fields.index("x"), fields.index("y"), fields.index("z")
            xyz64 = arr[:, [xi, yi, zi]]
            rgb = None
            if "rgb" in fields or "rgba" in fields:
                ci = fields.index("rgb") if "rgb" in fields else fields.index("rgba")
                packed = arr[:, ci].astype(np.float32).view(np.uint32)
                r = ((packed >> 16) & 0xFF).astype(np.uint8)
                g = ((packed >> 8) & 0xFF).astype(np.uint8)
                b = (packed & 0xFF).astype(np.uint8)
                rgb = np.column_stack([r, g, b])
            elif {"r", "g", "b"}.issubset(fields):
                rgb = np.column_stack(
                    [arr[:, fields.index("r")], arr[:, fields.index("g")], arr[:, fields.index("b")]]
                ).astype(np.uint8)
            intensity = arr[:, fields.index("intensity")].astype(np.float32) if "intensity" in fields else None
        elif data_fmt == "binary":
            dt_fields = []
            type_map = {
                ("F", 4): "<f4",
                ("F", 8): "<f8",
                ("I", 1): "<i1",
                ("I", 2): "<i2",
                ("I", 4): "<i4",
                ("U", 1): "<u1",
                ("U", 2): "<u2",
                ("U", 4): "<u4",
            }
            for fname, sz, tp, cnt in zip(fields, sizes, types, counts):
                code = type_map.get((tp, sz), f"V{sz}")
                if cnt == 1:
                    dt_fields.append((fname, code))
                else:
                    dt_fields.append((fname, code, (cnt,)))
            dtype = np.dtype(dt_fields)
            raw_bytes = fp.read(n_pts * dtype.itemsize)
            rec = np.frombuffer(raw_bytes, dtype=dtype, count=min(n_pts, len(raw_bytes) // dtype.itemsize))
            xyz64 = np.column_stack(
                [rec["x"].astype(np.float64), rec["y"].astype(np.float64), rec["z"].astype(np.float64)]
            )
            rgb = None
            if "rgb" in fields or "rgba" in fields:
                cname = "rgb" if "rgb" in fields else "rgba"
                raw_c = rec[cname]
                if raw_c.dtype == np.float32:
                    packed = raw_c.view(np.uint32)
                else:
                    packed = raw_c.astype(np.uint32)
                rgb = np.column_stack(
                    [
                        ((packed >> 16) & 0xFF).astype(np.uint8),
                        ((packed >> 8) & 0xFF).astype(np.uint8),
                        (packed & 0xFF).astype(np.uint8),
                    ]
                )
            intensity = rec["intensity"].astype(np.float32) if "intensity" in fields else None
        else:
            raise ValueError(f"暂不支持压缩 PCD 格式 ({data_fmt})，请转换为未压缩 PCD 或 LAZ/LAS。")

    return _finalize_array_cloud(
        path=path,
        fmt="PCD",
        xyz64=xyz64,
        rgb=rgb,
        intensity=intensity,
        voxel_size=voxel_size,
        target_points=target_points,
        max_points=max_points,
        progress_cb=progress_cb,
    )


def _read_xyz_txt(
    path: Path,
    voxel_size: Optional[float],
    target_points: int,
    max_points: int,
    progress_cb: ProgressCallback,
) -> Tuple[PointCloudData, ImportSummary]:
    _emit(progress_cb, 10, f"正在解析文本点云：{path.name}")
    delimiter = "," if path.suffix.lower() == ".csv" else None
    arr = np.loadtxt(str(path), dtype=np.float64, delimiter=delimiter)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 3:
        raise ValueError("文本点云至少需要 X, Y, Z 三列")
    xyz64 = arr[:, :3]
    rgb = None
    if arr.shape[1] >= 6:
        c = arr[:, 3:6]
        if c.max() <= 1.0:
            c = c * 255.0
        rgb = np.clip(c, 0, 255).astype(np.uint8)
    intensity = arr[:, 3].astype(np.float32) if arr.shape[1] == 4 else None
    return _finalize_array_cloud(
        path=path,
        fmt=path.suffix.lstrip(".").upper(),
        xyz64=xyz64,
        rgb=rgb,
        intensity=intensity,
        voxel_size=voxel_size,
        target_points=target_points,
        max_points=max_points,
        progress_cb=progress_cb,
    )


def _finalize_array_cloud(
    path: Path,
    fmt: str,
    xyz64: np.ndarray,
    rgb: Optional[np.ndarray],
    intensity: Optional[np.ndarray],
    voxel_size: Optional[float],
    target_points: int,
    max_points: int,
    progress_cb: ProgressCallback,
) -> Tuple[PointCloudData, ImportSummary]:
    total_pts = len(xyz64)
    if total_pts == 0:
        origin = np.zeros(3, dtype=np.float64)
        xyz = np.zeros((0, 3), dtype=np.float32)
        vsize = 0.0
    else:
        valid = np.all(np.isfinite(xyz64), axis=1)
        xyz64 = xyz64[valid]
        if rgb is not None:
            rgb = rgb[valid]
        if intensity is not None:
            intensity = intensity[valid]
        total_pts = len(xyz64)
        bbox_min = xyz64.min(axis=0)
        bbox_max = xyz64.max(axis=0)
        origin = bbox_min.copy()
        xyz = (xyz64 - origin).astype(np.float32)
        vsize = (
            estimate_auto_voxel_size(total_pts, bbox_min, bbox_max, target_points=target_points)
            if voxel_size is None
            else max(0.0, float(voxel_size))
        )
        if vsize > 0.0:
            _emit(progress_cb, 65, f"体素抽稀中 (体素 {vsize:.3f}m)...")
            xyz, rgb, intensity, _, _, _, _ = voxel_downsample_arrays(xyz, vsize, rgb, intensity)
        refine = 0
        while len(xyz) > max_points and refine < 6:
            refine += 1
            vsize = round(max(vsize * 1.25, vsize + 0.02, 0.05), 3)
            xyz, rgb, intensity, _, _, _, _ = voxel_downsample_arrays(xyz, vsize, rgb, intensity)

    _emit(progress_cb, 88, "构建地面 DTM 并检测高空离群点...")
    dtm = build_dtm(xyz, cell_size=1.5)
    outlier_mask, _ = detect_high_altitude_outliers(xyz, agl=dtm.agl)

    cloud = PointCloudData(
        xyz=xyz,
        origin=origin,
        rgb=rgb,
        intensity=intensity,
        source_path=str(path),
        original_point_count=total_pts,
        voxel_size=vsize,
        outlier_mask=outlier_mask,
        ground_z=dtm.ground_z,
    )
    w_min, w_max = cloud.world_bounds
    summary = ImportSummary(
        source_path=str(path),
        file_format=fmt,
        original_point_count=total_pts,
        retained_point_count=cloud.num_points,
        voxel_size=vsize,
        outlier_count=int(outlier_mask.sum()),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        world_min=(float(w_min[0]), float(w_min[1]), float(w_min[2])),
        world_max=(float(w_max[0]), float(w_max[1]), float(w_max[2])),
        has_rgb=rgb is not None,
        has_intensity=intensity is not None,
    )
    _emit(progress_cb, 100, "点云加载完成")
    return cloud, summary


def _read_ply(
    path: Path,
    voxel_size: Optional[float],
    target_points: int,
    max_points: int,
    progress_cb: ProgressCallback,
) -> Tuple[PointCloudData, ImportSummary]:
    """Read ASCII or binary little-endian PLY point clouds (e.g. CloudCompare / 3DGS exports)."""
    _emit(progress_cb, 5, f"正在解析 PLY 文件：{path.name}")
    header_lines: List[str] = []
    with open(path, "rb") as fp:
        while True:
            raw = fp.readline()
            if not raw:
                raise ValueError("无效的 PLY 文件：缺少 end_header")
            line = raw.decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line == "end_header":
                break

        fmt = "ascii"
        n_verts = 0
        in_vertex = False
        props: List[Tuple[str, str]] = []  # (type_name, prop_name)
        for line in header_lines:
            toks = line.split()
            if not toks:
                continue
            if toks[0] == "format" and len(toks) >= 2:
                fmt = toks[1].lower()
            elif toks[0] == "element" and len(toks) >= 3:
                in_vertex = toks[1].lower() == "vertex"
                if in_vertex:
                    n_verts = int(toks[2])
            elif toks[0] == "property" and in_vertex and len(toks) >= 3 and toks[1] != "list":
                props.append((toks[1].lower(), toks[-1].lower()))

        names = [p[1] for p in props]
        if not {"x", "y", "z"}.issubset(names):
            raise ValueError("PLY 文件缺少 x/y/z 顶点属性")

        if fmt == "ascii":
            arr = np.loadtxt(fp, dtype=np.float64, max_rows=n_verts, ndmin=2)
            xyz64 = arr[:, [names.index("x"), names.index("y"), names.index("z")]]
            rgb = None
            if {"red", "green", "blue"}.issubset(names):
                c = arr[:, [names.index("red"), names.index("green"), names.index("blue")]]
                if c.max() <= 1.0:
                    c = c * 255.0
                rgb = np.clip(c, 0, 255).astype(np.uint8)
            intensity = arr[:, names.index("intensity")].astype(np.float32) if "intensity" in names else None
        else:
            endian = ">" if "big_endian" in fmt else "<"
            tmap = {
                "float": "f4",
                "float32": "f4",
                "double": "f8",
                "float64": "f8",
                "uchar": "u1",
                "uint8": "u1",
                "char": "i1",
                "int8": "i1",
                "short": "i2",
                "int16": "i2",
                "ushort": "u2",
                "uint16": "u2",
                "int": "i4",
                "int32": "i4",
                "uint": "u4",
                "uint32": "u4",
            }
            dt = np.dtype([(pname, endian + tmap.get(ptype, "f4")) for ptype, pname in props])
            raw_bytes = fp.read(n_verts * dt.itemsize)
            rec = np.frombuffer(raw_bytes, dtype=dt, count=min(n_verts, len(raw_bytes) // dt.itemsize))
            xyz64 = np.column_stack(
                [rec["x"].astype(np.float64), rec["y"].astype(np.float64), rec["z"].astype(np.float64)]
            )
            rgb = None
            if {"red", "green", "blue"}.issubset(names):
                c = np.column_stack([rec["red"], rec["green"], rec["blue"]]).astype(np.float32)
                if c.max() <= 1.0:
                    c = c * 255.0
                rgb = np.clip(c, 0, 255).astype(np.uint8)
            elif {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
                # 3DGS PLY SH DC color conversion: rgb = 0.5 + C0 * f_dc
                c0 = 0.28209479177387814
                c = np.column_stack([rec["f_dc_0"], rec["f_dc_1"], rec["f_dc_2"]]).astype(np.float32)
                rgb = np.clip((0.5 + c0 * c) * 255.0, 0, 255).astype(np.uint8)
            intensity = rec["intensity"].astype(np.float32) if "intensity" in names else None

    return _finalize_array_cloud(
        path=path,
        fmt="PLY",
        xyz64=xyz64,
        rgb=rgb,
        intensity=intensity,
        voxel_size=voxel_size,
        target_points=target_points,
        max_points=max_points,
        progress_cb=progress_cb,
    )


def load_point_cloud(
    file_path: str | Path,
    voxel_size: Optional[float] = None,
    target_points: int = 2_650_000,
    max_points: int = 3_000_000,
    chunk_size: int = 1_000_000,
    progress_cb: ProgressCallback = None,
    *,
    keep_scan: bool = False,
) -> Tuple[PointCloudData, ImportSummary]:
    """Load LAZ / LAS / PCD / PLY / XYZ / TXT point cloud with automatic voxel downsampling."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"点云文件不存在：{path}")
    ext = path.suffix.lower()
    if ext in (".laz", ".las"):
        return _read_las_laz(path, voxel_size, target_points, max_points, chunk_size, progress_cb, keep_scan)
    if ext == ".pcd":
        return _read_pcd(path, voxel_size, target_points, max_points, progress_cb)
    if ext == ".ply":
        return _read_ply(path, voxel_size, target_points, max_points, progress_cb)
    if ext in (".xyz", ".txt", ".csv"):
        return _read_xyz_txt(path, voxel_size, target_points, max_points, progress_cb)
    raise ValueError(f"不支持的点云格式：{ext}（支持 LAZ / LAS / PCD / PLY / XYZ / TXT）")


def export_laz(
    cloud: PointCloudData,
    out_path: str | Path,
    progress_cb: ProgressCallback = None,
    *,
    categories=None,
    plugin_rows=False,
) -> Path:
    """Export current working point cloud to LAZ/LAS in world coordinates with tree_id, semantic_id, confidence."""
    out = Path(out_path)
    if cloud.source_path and out.resolve() == Path(cloud.source_path).resolve():
        raise ValueError("导出不能覆盖原始点云。")
    out.parent.mkdir(parents=True, exist_ok=True)
    _emit(progress_cb, 10, f"准备导出世界坐标点云：{out.name}")

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = cloud.origin.astype(np.float64)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)
    header.add_extra_dim(laspy.ExtraBytesParams(name="tree_id", type=np.int32, description="Instance / Tree ID"))
    header.add_extra_dim(laspy.ExtraBytesParams(name="semantic_id", type=np.int32, description="Semantic Class ID"))
    header.add_extra_dim(
        laspy.ExtraBytesParams(name="confidence", type=np.float32, description="Prediction Confidence")
    )

    if plugin_rows:
        header.add_extra_dim(laspy.ExtraBytesParams(name="psam_row", type=np.uint32))
    set_label_schema(header, categories or cloud.source_categories)
    las = laspy.LasData(header)
    world_xyz = cloud.xyz.astype(np.float64) + cloud.origin.reshape(1, 3)
    las.x = world_xyz[:, 0]
    las.y = world_xyz[:, 1]
    las.z = world_xyz[:, 2]

    if cloud.rgb is not None and len(cloud.rgb) == cloud.num_points:
        las.red = cloud.rgb[:, 0].astype(np.uint16) * 257
        las.green = cloud.rgb[:, 1].astype(np.uint16) * 257
        las.blue = cloud.rgb[:, 2].astype(np.uint16) * 257
    if cloud.intensity is not None and len(cloud.intensity) == cloud.num_points:
        las.intensity = np.clip(cloud.intensity, 0, 65535).astype(np.uint16)
    if cloud.gps_time is not None and len(cloud.gps_time) == cloud.num_points:
        las.gps_time = cloud.gps_time

    if plugin_rows:
        las["psam_row"] = np.arange(cloud.num_points, dtype=np.uint32)
    las["tree_id"] = cloud.instance_id.astype(np.int32)
    las["semantic_id"] = cloud.semantic_id.astype(np.int32)
    las["confidence"] = cloud.confidence.astype(np.float32)

    _emit(progress_cb, 70, "正在压缩写入 LAZ 文件...")
    with atomic_output(out, cloud.source_path) as tmp:
        las.write(str(tmp))
    _emit(progress_cb, 100, f"已导出：{out.name}")
    return out


export_laz_full_resolution = export_source


def export_instances_csv(
    records: List[InstanceRecord],
    categories: Dict[int, CategoryDef],
    out_path: str | Path,
    *,
    report=None,
    sources=(),
) -> Path:
    """Export single-tree / object inventory CSV with UTF-8 BOM for Chinese Excel."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "instance_id",
        "category",
        "semantic_id",
        "point_count",
        "x",
        "y",
        "z_ground",
        "z_top",
        "height_m",
        "crown_diameter_m",
        "crown_area_m2",
        "dbh_cm",
        "confidence",
        "species",
        "qc_flag",
        "note",
    ]
    from .exchange import atomic_output
    from .forestry import TREE_FIELDS

    trees = {t["id"]: t for t in report["trees"]} if report else {}
    extras = [k for k in TREE_FIELDS if k not in fieldnames and k != "id"] if report else []
    settings = report["assumptions"] if report else {}
    fieldnames.extend(extras + list(settings) + ["score_kind"])

    def safe(v):
        return "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v

    with atomic_output(out, *sources) as tmp, open(tmp, "w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            cat = categories.get(r.semantic_id)
            cat_name = cat.name if cat is not None else f"Class_{r.semantic_id}"
            row = {
                "instance_id": r.instance_id,
                "category": cat_name,
                "semantic_id": r.semantic_id,
                "point_count": r.point_count,
                "x": f"{r.x:.3f}",
                "y": f"{r.y:.3f}",
                "z_ground": f"{r.z_ground:.3f}",
                "z_top": f"{r.z_top:.3f}",
                "height_m": f"{r.height_m:.2f}",
                "crown_diameter_m": f"{r.crown_diameter_m:.2f}",
                "crown_area_m2": f"{r.crown_area_m2:.2f}",
                "dbh_cm": f"{r.dbh_cm:.1f}",
                "confidence": f"{r.confidence:.3f}",
                "species": r.species,
                "qc_flag": r.qc_flag,
                "score_kind": r.score_kind,
                "note": r.note,
            }
            if report:
                t = trees.get(r.instance_id)
                if t:
                    row.update(
                        {k: t[k] for k in ["height_m", "dbh_cm", "crown_diameter_m", "crown_area_m2", *extras]}
                    )
                    row.update(
                        x=t["x_m"],
                        y=t["y_m"],
                        z_ground=t["ground_m"],
                        z_top=round(t["height_m"] + t["ground_m"], 4) if t["height_m"] is not None else None,
                        **settings,
                    )
                else:
                    row.update(crown_diameter_m=None, crown_area_m2=None, dbh_cm=None)
            writer.writerow({k: safe(v) for k, v in row.items()})
    return out
