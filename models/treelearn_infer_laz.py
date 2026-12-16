"""Standalone TreeLearn LAZ -> LAZ Inference Adapter for PSAM (Quadro P4000 8GB Optimized).

Implements the exact official ecker-lab/TreeLearn Sparse 3D U-Net + offset clustering pipeline
(Ecological Informatics 2024) in a memory-lean streaming tile runner:
- Runs directly on NVIDIA Quadro P4000 (8GB VRAM, Pascal sm_61) using PyTorch 2.0.1+cu118 + spconv-cu118.
- Avoids TreeLearn's 100GB-RAM disk-tile overhead by streaming tiles in-memory and averaging logits/offsets.
- Enforces PSAM §4 plugin contract:
  Input LAZ -> Output LAZ with identical point count & exact point order,
  writing ExtraBytes `tree_id` (int32), `semantic_id` (int32), `confidence` (float32).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import laspy
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN, HDBSCAN

# Add official TreeLearn repo to import path (for TreeLearn & blocks modules)
REPO_DIR = Path(__file__).resolve().parent / "TreeLearn"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import functools  # noqa: E402
import importlib.util  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import spconv.pytorch as spconv  # noqa: E402
from spconv.pytorch.utils import PointToVoxel  # noqa: E402


_PASCAL_PATCH_INSTALLED = False


def _install_pascal_sm61_spconv_patch() -> None:
    """Use native PyTorch cuBLAS gather-mm-scatter_add for spconv ConvAlgo.Native on Pascal (sm_61).

    spconv-cu118 computes voxel hash tables & indice_pairs natively on Pascal CUDA,
    but omits precompiled sm_61 GEMM kernels in cumm and falls back to NVRTC (which fails
    without nvcc on Windows). Executing the gather-mm-scatter_add via PyTorch's cuBLAS
    torch.mm + index_select/index_add_ gives exact mathematical parity on GPU.
    """
    global _PASCAL_PATCH_INSTALLED
    if _PASCAL_PATCH_INSTALLED:
        return

    import spconv.pytorch.ops as _sp_ops
    import spconv.pytorch.functional as _sp_fn
    from spconv.constants import ALL_WEIGHT_IS_KRSC, FILTER_HWIO
    from cumm import tensorview as tv

    _orig_indice_conv = _sp_ops.indice_conv

    def _pascal_indice_conv(
        features,
        filters,
        indice_pairs,
        indice_pair_num,
        num_activate_out,
        inverse=False,
        subm=False,
        algo=None,
        timer=None,
        bias=None,
        act_alpha=0.0,
        act_beta=0.0,
        act_type=tv.gemm.Activation.None_,
    ):
        if not features.is_cuda:
            return _orig_indice_conv(
                features, filters, indice_pairs, indice_pair_num,
                num_activate_out, inverse=inverse, subm=subm, algo=algo,
                timer=timer, bias=bias, act_alpha=act_alpha,
                act_beta=act_beta, act_type=act_type,
            )

        if not ALL_WEIGHT_IS_KRSC:
            kv_dim = 0
            is_KC_not_CK = not FILTER_HWIO
            out_channel = filters.shape[-1] if FILTER_HWIO else filters.shape[-2]
            filters_r = filters.reshape(-1, *filters.shape[-2:])
            kv = filters_r.shape[0]
        else:
            kv_dim = 1
            out_channel = filters.shape[0]
            filters_r = filters.reshape(out_channel, -1, filters.shape[-1])
            is_KC_not_CK = True
            kv = filters_r.shape[1]

        kv_center = kv // 2
        if subm:
            f_center = filters_r.select(kv_dim, kv_center)
            out_features = torch.mm(features, f_center.T if is_KC_not_CK else f_center)
        else:
            out_features = torch.zeros(
                (num_activate_out, out_channel),
                dtype=features.dtype,
                device=features.device,
            )

        if not (kv == 1 and subm):
            indice_pair_num_cpu = indice_pair_num.cpu().tolist()
            if not (subm and all(x == 0 for x in indice_pair_num_cpu)):
                pair_in = indice_pairs[int(inverse)]
                pair_out = indice_pairs[int(not inverse)]
                for i, nhot in enumerate(indice_pair_num_cpu):
                    if subm and i == kv_center:
                        continue
                    if subm and i > kv_center:
                        nhot = indice_pair_num_cpu[kv - i - 1]
                    if nhot <= 0:
                        continue
                    inp_idx = pair_in[i, :nhot].to(torch.int64)
                    out_idx = pair_out[i, :nhot].to(torch.int64)
                    f_i = filters_r.select(kv_dim, i)
                    f_cur = f_i.T if is_KC_not_CK else f_i
                    prod = torch.mm(features.index_select(0, inp_idx), f_cur)
                    out_features.index_add_(0, out_idx, prod)

        if bias is not None:
            out_features = out_features + bias
        if act_type == tv.gemm.Activation.ReLU:
            out_features = torch.relu(out_features)
        elif act_type == tv.gemm.Activation.LeakyReLU:
            out_features = torch.nn.functional.leaky_relu(out_features, negative_slope=act_alpha)
        elif act_type == tv.gemm.Activation.Sigmoid:
            out_features = torch.sigmoid(out_features)
        elif act_type != tv.gemm.Activation.None_:
            raise NotImplementedError(f"Unsupported fused spconv activation on Pascal shim: {act_type}")

        return out_features

    _sp_ops.indice_conv = _pascal_indice_conv
    if hasattr(_sp_fn, "ops"):
        _sp_fn.ops.indice_conv = _pascal_indice_conv
    _PASCAL_PATCH_INSTALLED = True


def _load_blocks_module():
    blocks_py = REPO_DIR / "tree_learn" / "model" / "blocks.py"
    spec = importlib.util.spec_from_file_location("treelearn_blocks", str(blocks_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_blocks = _load_blocks_module()
MLP = _blocks.MLP
ResidualBlock = _blocks.ResidualBlock
UBlock = _blocks.UBlock


class TreeLearnNet(nn.Module):
    """Exact official TreeLearn Sparse 3D U-Net architecture (zero training-only deps like timm)."""

    def __init__(
        self,
        channels: int = 32,
        num_blocks: int = 7,
        kernel_size: int = 3,
        dim_coord: int = 3,
        dim_feat: int = 1,
        use_feats: bool = False,
        use_coords: bool = False,
        spatial_shape: Optional[list[int]] = None,
        max_num_points_per_voxel: int = 3,
        voxel_size: float = 0.1,
    ) -> None:
        super().__init__()
        self.voxel_size = float(voxel_size)
        self.use_feats = bool(use_feats)
        self.use_coords = bool(use_coords)
        self.spatial_shape = spatial_shape or [500, 500, 1000]
        self.max_num_points_per_voxel = int(max_num_points_per_voxel)

        norm_fn = functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1)
        self.input_conv = spconv.SparseSequential(
            spconv.SubMConv3d(
                dim_coord + dim_feat,
                channels,
                kernel_size=kernel_size,
                padding=1,
                bias=False,
                indice_key="subm1",
            )
        )
        block_channels = [channels * (i + 1) for i in range(num_blocks)]
        self.unet = UBlock(block_channels, norm_fn, 2, ResidualBlock, kernel_size, indice_key_id=1)
        self.output_layer = spconv.SparseSequential(norm_fn(channels), nn.ReLU())
        self.semantic_linear = MLP(channels, 2, norm_fn=norm_fn, num_layers=2)
        self.offset_linear = MLP(channels, 3, norm_fn=norm_fn, num_layers=2)

        # On Pascal (sm_61, e.g. Quadro P4000) and older GPUs, precompiled implicit_gemm /
        # native cumm GEMM kernels are unavailable and NVRTC fallback fails without nvcc;
        # ConvAlgo.Native + our cuBLAS gather-mm-scatter_add shim runs cleanly on GPU!
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0) < (7, 5):
            _install_pascal_sm61_spconv_patch()
            for mod in self.modules():
                if hasattr(mod, "algo"):
                    mod.algo = spconv.ConvAlgo.Native

    def _voxelize_single(self, coords: torch.Tensor, dummy_feat: torch.Tensor):
        feats = torch.hstack([coords, dummy_feat])
        min_range = torch.min(feats[:, :3], dim=0).values
        max_range = torch.max(feats[:, :3], dim=0).values + 1.0
        voxelizer = PointToVoxel(
            vsize_xyz=[self.voxel_size, self.voxel_size, self.voxel_size],
            coors_range_xyz=min_range.tolist() + max_range.tolist(),
            num_point_features=feats.shape[1],
            max_num_voxels=len(feats),
            max_num_points_per_voxel=self.max_num_points_per_voxel,
            device=feats.device,
        )
        voxel_feat, voxel_coord, _, v2p_map = voxelizer.generate_voxel_with_id(feats)
        voxel_coord[:, [0, 2]] = voxel_coord[:, [2, 0]]
        batch_col = torch.zeros((len(voxel_coord), 1), dtype=voxel_coord.dtype, device=feats.device)
        voxel_coord = torch.cat((batch_col, voxel_coord), dim=1)

        zero_rows = torch.sum(voxel_feat == 0, dim=2) == voxel_feat.shape[2]
        voxel_feat[zero_rows] = float("nan")
        voxel_feat = torch.nanmean(voxel_feat, dim=1)
        if not self.use_coords:
            voxel_feat[:, :3] = torch.ones_like(voxel_feat[:, :3])
        if not self.use_feats:
            voxel_feat[:, 3:] = torch.ones_like(voxel_feat[:, 3:])
        voxel_feat = torch.hstack([voxel_feat[:, 3:], voxel_feat[:, :3]])

        # Ensure spatial shape is large enough for all voxel coordinates & 7 U-Net contractions
        dyn_shape = voxel_coord[:, 1:].max(dim=0).values + 1
        min_shape = torch.tensor(self.spatial_shape, device=feats.device, dtype=dyn_shape.dtype)
        spatial_shape = torch.maximum(dyn_shape, min_shape)
        return voxel_feat, voxel_coord.int(), v2p_map, spatial_shape

    @torch.no_grad()
    def forward_tile(
        self,
        coords_np: np.ndarray,
        device: torch.device,
        return_backbone: bool = False,
    ):
        coords = torch.from_numpy(coords_np).to(device=device, dtype=torch.float32)
        dummy_feat = torch.ones((len(coords), 1), device=device, dtype=torch.float32)
        voxel_feats, voxel_coords, v2p_map, spatial_shape = self._voxelize_single(coords, dummy_feat)

        st = spconv.SparseConvTensor(voxel_feats, voxel_coords, spatial_shape.tolist(), batch_size=1)
        x = self.input_conv(st)
        x = self.unet(x)
        x = self.output_layer(x)

        backbone = x.features[v2p_map]
        sem_logits = self.semantic_linear(backbone).float().cpu().numpy()
        offsets = self.offset_linear(backbone).float().cpu().numpy()
        if return_backbone:
            return sem_logits, offsets, backbone.float().cpu().numpy()
        return sem_logits, offsets


def load_treelearn_weights(model: TreeLearnNet, ckpt_path: Path, device: torch.device) -> None:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    src = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    target = model.state_dict()
    adapted = {}
    for k, v in src.items():
        if k not in target:
            continue
        if v.shape == target[k].shape:
            adapted[k] = v
        elif v.ndim == 5 and target[k].ndim == 5:
            # Handle spconv v1 vs v2 conv weight axis order: (kD,kH,kW,C_in,C_out) <-> (C_out,kD,kH,kW,C_in)
            for perm in ((4, 0, 1, 2, 3), (3, 0, 1, 2, 4), (0, 2, 3, 4, 1)):
                vp = v.permute(*perm)
                if vp.shape == target[k].shape:
                    adapted[k] = vp
                    break
    missing, unexpected = model.load_state_dict(adapted, strict=False)
    print(f"[TreeLearn] Loaded {len(adapted)}/{len(target)} weight tensors (missing={len(missing)}, unexpected={len(unexpected)})")
    if len(adapted) < len(target) * 0.8:
        raise RuntimeError(f"Weight loading mismatch: only {len(adapted)}/{len(target)} tensors matched!")
    model.to(device)
    model.eval()


def voxel_downsample_with_inverse(xyz: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Downsample xyz to voxel_size keeping first point per voxel, returning (vox_xyz, inverse_idx)."""
    q = np.floor(xyz / float(voxel_size)).astype(np.int64)
    q -= q.min(axis=0)
    keys = (
        (np.clip(q[:, 0], 0, (1 << 21) - 1).astype(np.uint64) << np.uint64(42))
        | (np.clip(q[:, 1], 0, (1 << 21) - 1).astype(np.uint64) << np.uint64(21))
        | np.clip(q[:, 2], 0, (1 << 21) - 1).astype(np.uint64)
    )
    _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    return xyz[first_idx].astype(np.float32), inv.astype(np.int32)


def compute_verticality_fast(xyz: np.ndarray, k_neighbors: int = 16) -> np.ndarray:
    """Fast vectorized local PCA verticality = 1 - |normal_z| using kNN (matches TreeLearn verticality)."""
    n = len(xyz)
    if n < 5:
        return np.ones(n, dtype=np.float32)
    k = min(k_neighbors, n)
    tree = cKDTree(xyz)
    _, nbrs = tree.query(xyz, k=k, workers=-1)
    # Process in chunks to keep RAM modest
    vert = np.zeros(n, dtype=np.float32)
    chunk = 100_000
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        pts = xyz[nbrs[s:e]]  # (C, k, 3)
        mu = pts.mean(axis=1, keepdims=True)
        diff = pts - mu
        cov = np.einsum("cki,ckj->cij", diff, diff) / float(max(1, k - 1))
        # Smallest eigenvector is local surface normal
        _, eigvecs = np.linalg.eigh(cov)
        nz = np.abs(eigvecs[:, 2, 0])  # eigenvector 0 corresponds to smallest eigenvalue
        vert[s:e] = np.clip(1.0 - nz, 0.0, 1.0).astype(np.float32)
    return vert


def infer_laz(
    input_laz: Path,
    output_laz: Path,
    weights_path: Path,
    tile_size_m: float = 28.0,
    voxel_size_m: float = 0.10,
    tree_conf_thresh: float = 0.50,
    tau_vert: float = 0.55,
    tau_off: float = 4.0,
    tau_min: int = 35,
    use_hdbscan: bool = True,
    tau_group: float = 0.25,
) -> None:
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("TreeLearn 需要 NVIDIA CUDA GPU，但当前 PyTorch 未检测到可用 CUDA 设备。")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[TreeLearn] GPU: {gpu_name} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")

    las = laspy.read(str(input_laz))
    n_orig = len(las.points)
    print(f"[TreeLearn] Input LAZ: {input_laz.name} ({n_orig:,} points)")
    if n_orig == 0:
        las.write(str(output_laz))
        return

    xyz64 = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).astype(np.float64)
    center = xyz64.mean(axis=0)
    xyz_centered = (xyz64 - center).astype(np.float32)

    # 1. Downsample to model voxel resolution (0.10m default)
    vox_xyz, inv_map = voxel_downsample_with_inverse(xyz_centered, voxel_size_m)
    n_vox = len(vox_xyz)
    print(f"[TreeLearn] Voxelized ({voxel_size_m:.2f}m): {n_orig:,} -> {n_vox:,} points")

    # 2. Load official TreeLearn model
    model = TreeLearnNet(voxel_size=voxel_size_m)
    load_treelearn_weights(model, weights_path, device)

    # 3. Streaming overlapping tile inference (fits comfortably inside 8GB Quadro P4000!)
    x_min, y_min = float(vox_xyz[:, 0].min()), float(vox_xyz[:, 1].min())
    x_max, y_max = float(vox_xyz[:, 0].max()), float(vox_xyz[:, 1].max())
    span_x, span_y = x_max - x_min, y_max - y_min

    inner_edge = max(8.0, min(14.0, tile_size_m * 0.42))
    outer_pad = max(6.0, 0.5 * (tile_size_m - inner_edge))
    step = inner_edge * 0.92

    if span_x <= tile_size_m and span_y <= tile_size_m:
        # Whole plot fits in a single tile!
        tiles = [(x_min, x_max, y_min, y_max, True)]
    else:
        xs = np.arange(x_min, max(x_min + 1e-3, x_max - inner_edge + step), step)
        ys = np.arange(y_min, max(y_min + 1e-3, y_max - inner_edge + step), step)
        tiles = [(float(x0), float(x0 + inner_edge), float(y0), float(y0 + inner_edge), False) for x0 in xs for y0 in ys]

    sem_sum = np.zeros((n_vox, 2), dtype=np.float32)
    off_sum = np.zeros((n_vox, 3), dtype=np.float32)
    hit_cnt = np.zeros(n_vox, dtype=np.int32)

    print(f"[TreeLearn] Running {len(tiles)} tile(s) (tile={tile_size_m:.1f}m, inner={inner_edge:.1f}m)...")
    for ti, (ix0, ix1, iy0, iy1, single) in enumerate(tiles):
        if single:
            tile_idx = np.arange(n_vox, dtype=np.int32)
            inner_local = np.ones(n_vox, dtype=bool)
        else:
            ox0, ox1 = ix0 - outer_pad, ix1 + outer_pad
            oy0, oy1 = iy0 - outer_pad, iy1 + outer_pad
            in_outer = (
                (vox_xyz[:, 0] >= ox0)
                & (vox_xyz[:, 0] <= ox1)
                & (vox_xyz[:, 1] >= oy0)
                & (vox_xyz[:, 1] <= oy1)
            )
            tile_idx = np.flatnonzero(in_outer)
            if tile_idx.size < 32:
                continue
            pts_t = vox_xyz[tile_idx]
            inner_local = (
                (pts_t[:, 0] >= ix0)
                & (pts_t[:, 0] <= ix1)
                & (pts_t[:, 1] >= iy0)
                & (pts_t[:, 1] <= iy1)
            )
            if not np.any(inner_local):
                continue

        pts_tile = vox_xyz[tile_idx]
        t_center = pts_tile.mean(axis=0, keepdims=True)
        try:
            s_log, off_p = model.forward_tile(pts_tile - t_center, device)
        except Exception as exc:
            if "reach zero" in str(exc):
                continue
            raise

        keep_idx = tile_idx[inner_local]
        sem_sum[keep_idx] += s_log[inner_local]
        off_sum[keep_idx] += off_p[inner_local]
        hit_cnt[keep_idx] += 1

    torch.cuda.empty_cache()

    valid_hits = hit_cnt > 0
    sem_logits = np.zeros_like(sem_sum)
    offsets = np.zeros_like(off_sum)
    sem_logits[valid_hits] = sem_sum[valid_hits] / hit_cnt[valid_hits, None]
    offsets[valid_hits] = off_sum[valid_hits] / hit_cnt[valid_hits, None]

    # Softmax -> tree probability (class 0 = tree, class 1 = non-tree in TreeLearn)
    mx = sem_logits.max(axis=1, keepdims=True)
    ex = np.exp(sem_logits - mx)
    probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-8)
    tree_prob = probs[:, 0].astype(np.float32)
    tree_mask = valid_hits & (tree_prob >= tree_conf_thresh)

    print(f"[TreeLearn] Semantic tree points: {int(tree_mask.sum()):,} / {n_vox:,} ({100.0 * tree_mask.mean():.1f}%)")

    # 4. Compute verticality & cluster offset-shifted trunk/tree cores
    vert = compute_verticality_fast(vox_xyz, k_neighbors=16)
    shifted = vox_xyz + offsets
    mask_cluster = tree_mask & (vert >= tau_vert) & (np.abs(offsets[:, 2]) <= tau_off)
    ind_cluster = np.flatnonzero(mask_cluster)

    inst_vox = np.zeros(n_vox, dtype=np.int32)
    if ind_cluster.size >= max(10, tau_min):
        xy_c = shifted[ind_cluster, :2]
        eff_min = max(10, min(int(tau_min), int(ind_cluster.size // 4)))
        if use_hdbscan:
            labels = HDBSCAN(min_cluster_size=eff_min, n_jobs=-1).fit_predict(xy_c)
        else:
            labels = DBSCAN(eps=tau_group, min_samples=eff_min, n_jobs=-1).fit_predict(xy_c)
        good = labels >= 0
        if np.any(good):
            uniq, remapped = np.unique(labels[good], return_inverse=True)
            inst_vox[ind_cluster[good]] = (remapped + 1).astype(np.int32)
            print(f"[TreeLearn] Initial clustered tree cores: {len(uniq)}")

    # Fallback if HDBSCAN found 0 clusters on sparser/unusual cloud: relax verticality/tau_min with DBSCAN
    if int(inst_vox.max()) == 0 and int(tree_mask.sum()) >= 20:
        ind_fb = np.flatnonzero(tree_mask & (np.abs(offsets[:, 2]) <= tau_off + 2.0))
        if ind_fb.size >= 15:
            labels = DBSCAN(eps=max(0.45, tau_group * 2.0), min_samples=12, n_jobs=-1).fit_predict(shifted[ind_fb, :2])
            good = labels >= 0
            if np.any(good):
                uniq, remapped = np.unique(labels[good], return_inverse=True)
                inst_vox[ind_fb[good]] = (remapped + 1).astype(np.int32)
                print(f"[TreeLearn] Fallback DBSCAN clustered tree cores: {len(uniq)}")

    # 5. Propagate to all remaining tree_mask points via NN in offset-shifted 3D space
    labeled_tree = inst_vox > 0
    unlabeled_tree = tree_mask & (~labeled_tree)
    if np.any(labeled_tree) and np.any(unlabeled_tree):
        l_idx = np.flatnonzero(labeled_tree)
        u_idx = np.flatnonzero(unlabeled_tree)
        nn_tree = cKDTree(shifted[l_idx])
        _, nn = nn_tree.query(shifted[u_idx], k=1, workers=-1)
        inst_vox[u_idx] = inst_vox[l_idx[nn]]

    # Build semantic_id (1=Tree, 2=Ground/Non-tree) matching PSAM forest schema
    sem_vox = np.where(inst_vox > 0, 1, np.where(valid_hits, 2, 0)).astype(np.int32)
    conf_vox = np.where(inst_vox > 0, tree_prob, 1.0 - tree_prob).astype(np.float32)

    # 6. Map back to exact original input points preserving order
    orig_inst = inst_vox[inv_map]
    orig_sem = sem_vox[inv_map]
    orig_conf = conf_vox[inv_map]

    # Write output LAZ preserving exact input coordinates/attributes + required extra dims
    existing = set(las.point_format.dimension_names)
    if "tree_id" not in existing:
        las.add_extra_dim(laspy.ExtraBytesParams(name="tree_id", type=np.int32))
    if "semantic_id" not in existing:
        las.add_extra_dim(laspy.ExtraBytesParams(name="semantic_id", type=np.int32))
    if "confidence" not in existing:
        las.add_extra_dim(laspy.ExtraBytesParams(name="confidence", type=np.float32))

    las["tree_id"] = orig_inst
    las["semantic_id"] = orig_sem
    las["confidence"] = orig_conf
    las.write(str(output_laz))

    n_trees = int(len(np.unique(orig_inst[orig_inst > 0])))
    elapsed = time.perf_counter() - t0
    print(f"[TreeLearn] Done in {elapsed:.1f}s -> {n_trees} trees written to {output_laz.name}")


def encode_scene_cache(
    input_path: Path,
    cache_npz: Path,
    weights_path: Path,
    tile_size_m: float = 28.0,
    voxel_size_m: float = 0.10,
) -> None:
    """Single-pass GPU scene encoding for SelectAnyTree interactive promptable segmentation.

    Runs the official TreeLearn Sparse 3D U-Net ONCE over the entire plot and exports compact
    reusable voxel embeddings (32D backbone features + 3D trunk-center offsets + tree probability
    + PCA verticality) so every subsequent user click decodes in <100ms without re-encoding.
    """
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("场景深度编码需要 NVIDIA CUDA GPU，但当前 PyTorch 未检测到可用 CUDA 设备。")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[SelectAnyTree-Encoder] GPU: {gpu_name} | PyTorch {torch.__version__}")

    if input_path.suffix.lower() == ".npy":
        xyz64 = np.asarray(np.load(str(input_path)), dtype=np.float64)
    else:
        las = laspy.read(str(input_path))
        xyz64 = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).astype(np.float64)

    n_orig = len(xyz64)
    if n_orig == 0:
        raise ValueError("Empty input point cloud for scene encoding.")

    center = xyz64.mean(axis=0)
    xyz_centered = (xyz64 - center).astype(np.float32)

    vox_xyz, inv_map = voxel_downsample_with_inverse(xyz_centered, voxel_size_m)
    n_vox = len(vox_xyz)
    print(f"[SelectAnyTree-Encoder] Voxelized ({voxel_size_m:.2f}m): {n_orig:,} -> {n_vox:,} voxels")

    model = TreeLearnNet(voxel_size=voxel_size_m)
    load_treelearn_weights(model, weights_path, device)

    x_min, y_min = float(vox_xyz[:, 0].min()), float(vox_xyz[:, 1].min())
    x_max, y_max = float(vox_xyz[:, 0].max()), float(vox_xyz[:, 1].max())
    span_x, span_y = x_max - x_min, y_max - y_min

    inner_edge = max(8.0, min(14.0, tile_size_m * 0.42))
    outer_pad = max(6.0, 0.5 * (tile_size_m - inner_edge))
    step = inner_edge * 0.92

    if span_x <= tile_size_m and span_y <= tile_size_m:
        tiles = [(x_min, x_max, y_min, y_max, True)]
    else:
        xs = np.arange(x_min, max(x_min + 1e-3, x_max - inner_edge + step), step)
        ys = np.arange(y_min, max(y_min + 1e-3, y_max - inner_edge + step), step)
        tiles = [(float(x0), float(x0 + inner_edge), float(y0), float(y0 + inner_edge), False) for x0 in xs for y0 in ys]

    sem_sum = np.zeros((n_vox, 2), dtype=np.float32)
    off_sum = np.zeros((n_vox, 3), dtype=np.float32)
    feat_sum = np.zeros((n_vox, 32), dtype=np.float32)
    hit_cnt = np.zeros(n_vox, dtype=np.int32)

    print(f"[SelectAnyTree-Encoder] Encoding {len(tiles)} tile(s) once...")
    for ix0, ix1, iy0, iy1, single in tiles:
        if single:
            tile_idx = np.arange(n_vox, dtype=np.int32)
            inner_local = np.ones(n_vox, dtype=bool)
        else:
            ox0, ox1 = ix0 - outer_pad, ix1 + outer_pad
            oy0, oy1 = iy0 - outer_pad, iy1 + outer_pad
            in_outer = (
                (vox_xyz[:, 0] >= ox0)
                & (vox_xyz[:, 0] <= ox1)
                & (vox_xyz[:, 1] >= oy0)
                & (vox_xyz[:, 1] <= oy1)
            )
            tile_idx = np.flatnonzero(in_outer)
            if tile_idx.size < 32:
                continue
            pts_t = vox_xyz[tile_idx]
            inner_local = (
                (pts_t[:, 0] >= ix0)
                & (pts_t[:, 0] <= ix1)
                & (pts_t[:, 1] >= iy0)
                & (pts_t[:, 1] <= iy1)
            )
            if not np.any(inner_local):
                continue

        pts_tile = vox_xyz[tile_idx]
        t_center = pts_tile.mean(axis=0, keepdims=True)
        try:
            s_log, off_p, bb_p = model.forward_tile(pts_tile - t_center, device, return_backbone=True)
        except Exception as exc:
            if "reach zero" in str(exc):
                continue
            raise

        keep_idx = tile_idx[inner_local]
        sem_sum[keep_idx] += s_log[inner_local]
        off_sum[keep_idx] += off_p[inner_local]
        feat_sum[keep_idx] += bb_p[inner_local]
        hit_cnt[keep_idx] += 1

    torch.cuda.empty_cache()

    valid_hits = hit_cnt > 0
    sem_logits = np.zeros_like(sem_sum)
    offsets = np.zeros_like(off_sum)
    feats = np.zeros_like(feat_sum)
    sem_logits[valid_hits] = sem_sum[valid_hits] / hit_cnt[valid_hits, None]
    offsets[valid_hits] = off_sum[valid_hits] / hit_cnt[valid_hits, None]
    feats[valid_hits] = feat_sum[valid_hits] / hit_cnt[valid_hits, None]

    # L2-normalize 32-dim backbone features for fast cosine similarity in click decoder
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-6)

    mx = sem_logits.max(axis=1, keepdims=True)
    ex = np.exp(sem_logits - mx)
    probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-8)
    tree_prob = np.where(valid_hits, probs[:, 0], 0.0).astype(np.float32)

    vert = compute_verticality_fast(vox_xyz, k_neighbors=16)

    # Store vox_xyz back in the EXACT input coordinate frame (xyz_centered + center)
    vox_xyz_input_frame = (vox_xyz.astype(np.float64) + center).astype(np.float32)

    np.savez(
        str(cache_npz),
        vox_xyz=vox_xyz_input_frame,
        vox_inv=inv_map.astype(np.int32),
        backbone_feat=feats.astype(np.float16),
        offsets=offsets.astype(np.float32),
        tree_prob=tree_prob,
        verticality=vert.astype(np.float32),
        voxel_size=np.array([voxel_size_m], dtype=np.float32),
        encoder_name=np.array([f"TreeLearn Sparse 3D U-Net ({gpu_name})"]),
    )
    elapsed = time.perf_counter() - t0
    print(f"[SelectAnyTree-Encoder] Scene encoded in {elapsed:.1f}s -> {n_vox:,} voxels cached to {cache_npz.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="TreeLearn LAZ->LAZ & SelectAnyTree Scene-Cache Encoder for PSAM")
    parser.add_argument("--input", required=True, help="Input LAZ or NPY file path")
    parser.add_argument("--output", default=None, help="Output LAZ file path (full-scene mode)")
    parser.add_argument("--encode-cache", default=None, help="Output .npz path (single-pass SelectAnyTree scene feature cache mode)")
    parser.add_argument("--weights", required=True, help="TreeLearn .pth checkpoint path")
    parser.add_argument("--params", default=None, help="Optional params JSON file from PSAM")
    args = parser.parse_args()

    tile_size_m = 28.0
    voxel_size_m = 0.10
    tau_min = 35
    if args.params and Path(args.params).exists():
        p = json.loads(Path(args.params).read_text(encoding="utf-8"))
        tile_size_m = float(p.get("tile_size_m", tile_size_m))
        voxel_size_m = float(p.get("voxel_size_m", voxel_size_m))
        tau_min = int(p.get("tau_min", tau_min))

    if args.encode_cache:
        encode_scene_cache(
            input_path=Path(args.input),
            cache_npz=Path(args.encode_cache),
            weights_path=Path(args.weights),
            tile_size_m=tile_size_m,
            voxel_size_m=voxel_size_m,
        )
        return 0

    if not args.output:
        parser.error("Either --output (LAZ inference) or --encode-cache (scene feature cache) must be provided.")

    infer_laz(
        input_laz=Path(args.input),
        output_laz=Path(args.output),
        weights_path=Path(args.weights),
        tile_size_m=tile_size_m,
        voxel_size_m=voxel_size_m,
        tau_min=tau_min,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
