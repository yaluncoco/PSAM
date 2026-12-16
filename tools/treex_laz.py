"""PSAM adapter for the upstream PointTree TreeX algorithm (isolated environment)."""

from pathlib import Path
import os
import sys
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preset", choices=["tls", "uls", "mls"], default="mls")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        raise ValueError("Source cannot be overwritten")
    omp = Path(sys.prefix) / "llvm"
    if os.name == "nt" and omp.is_dir():
        handle = os.add_dll_directory(str(omp))
    # Parallel region growing can break equal-distance ties differently on
    # repeated runs. Limit only the isolated adapter, not the UI or other models.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import laspy
    import numpy as np
    from pointtree.instance_segmentation import TreeXAlgorithm, TreeXPresetTLS, TreeXPresetULS

    scan = laspy.read(args.source)
    xyz = scan.xyz.copy()
    xyz -= np.min(xyz, axis=0)
    intensities = np.asarray(scan.intensity, dtype=np.float64)
    options = dict(TreeXPresetTLS() if args.preset == "tls" else TreeXPresetULS())
    options.update(num_workers=1, random_seed=42)
    # Min. intensity=6000 is sensor-dependent (the working data also includes
    # 8-bit sensors). Never apply that cutoff to a different intensity scale.
    options.update(stem_search_min_cluster_intensity=None)
    if args.preset == "mls":
        options.update(
            stem_search_dbscan_2d_eps=0.065,
            stem_search_dbscan_2d_min_points=14,
            stem_search_dbscan_3d_eps=0.16,
            stem_search_dbscan_3d_min_points=4,
            stem_search_min_cluster_points=45,
            stem_search_circle_fitting_layer_height=0.48,
            stem_search_circle_fitting_layer_overlap=0.18,
            stem_search_circle_fitting_num_layers=9,
            stem_search_circle_fitting_min_points=10,
            stem_search_circle_fitting_min_fitting_score=7.0,
            stem_search_circle_fitting_max_std_diameter=0.06,
            stem_search_circle_fitting_bandwidth=0.02,
            stem_search_circle_fitting_std_num_layers=4,
            tree_seg_voxel_size=0.08,
        )
    # Never pass any existing semantic or instance labels to the estimator.
    ids, _, _ = TreeXAlgorithm(**options)(xyz, intensities=intensities if np.ptp(intensities) > 0 else None)
    if ids.shape != (len(xyz),):
        raise ValueError("TreeX row count changed")
    keep = ids >= 0
    assigned = np.zeros(len(ids), np.int32)
    assigned[keep] = np.unique(ids[keep], return_inverse=True)[1] + 1
    print(f"TreeX {args.preset}: {assigned.max(initial=0)} trees, {keep.sum()}/{len(ids)} returns", flush=True)
    for key, dtype in [("tree_id", np.int32), ("semantic_id", np.int32), ("confidence", np.float32)]:
        if key not in scan.point_format.dimension_names:
            scan.add_extra_dim(laspy.ExtraBytesParams(name=key, type=dtype))
    scan["tree_id"] = assigned
    scan["semantic_id"] = keep.astype(np.int32)
    # TreeX returns hard assignments, not per-return calibrated probabilities.
    scan["confidence"] = keep.astype(np.float32)
    scan.write(args.output)
    if os.name == "nt" and omp.is_dir():
        handle.close()


if __name__ == "__main__":
    main()
