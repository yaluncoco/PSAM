"""Non-destructive, paired first-click comparison on reference-labelled trees.

Run from the project root: python -m tools.benchmark_tree_prompts [labelled.laz] [--gpu]
A LAZ file's IDs are a comparison reference, not assumed to be human ground truth.
"""

from __future__ import annotations

import argparse
from copy import copy
from pclabeler.segmentation.offset_vote import stem_proposals
from pathlib import Path
from time import perf_counter

import numpy as np

from pclabeler.core.demo_scene import generate_synthetic_forest_scene
from pclabeler.core.io_engine import load_point_cloud
from pclabeler.segmentation.click_segmenter import ClickSegmentParams
from pclabeler.segmentation.model_registry import (
    build_default_model_registry,
    load_user_and_detected_model_configs,
    run_model_inference,
)
from pclabeler.segmentation.prompt_session import PromptSession
from pclabeler.segmentation.select_any_tree import (
    SelectAnyTreeEngine,
    build_geometric_scene_cache,
    encode_scene_with_local_treelearn,
)


def apply_lean(cloud, reference, seed):
    # Generate a physical stress test, never move any real data. Keep the
    # radius of each trunk/crown while moving adjacent stems closer.
    rng = np.random.default_rng(seed + 109)
    for k in np.unique(reference[reference > 0]):
        rows = reference == k
        h = cloud.xyz[rows, 2] - cloud.ground_z[rows]
        xy = cloud.xyz[rows, :2]
        center = np.median(xy[h < 3], axis=0)
        phi = rng.uniform(0, 2 * np.pi)
        drift = rng.uniform(0.12, 0.18) * np.array([np.cos(phi), np.sin(phi)])
        cloud.xyz[rows, :2] += (18 - center) * 0.39 + h[:, None] * drift


def _targets(xyz, agl, reference):
    for iid in np.unique(reference[reference > 0]):
        rows = np.flatnonzero(reference == iid)
        heights = agl[rows]
        trunks = rows[(heights > 0.9) & (heights < 1.7)]
        low, high = np.percentile(heights, [85, 96])
        tops = rows[(heights >= low) & (heights <= high)]
        if not len(trunks) or not len(tops):
            continue
        xy = xyz[tops, :2]
        crown = tops[np.linalg.norm(xy - np.median(xy, axis=0), axis=1).argmin()]
        yield int(iid), int(trunks[len(trunks) // 2]), int(crown)


def evaluate(path, gpu, limit, treex=False, lean=False, seed=42, compact=False):
    if path:
        cloud, _ = load_point_cloud(path, keep_scan=False)
        reference = cloud.instance_id.copy()
        cloud.instance_id.fill(0)
        cloud.semantic_id.fill(0)
        cloud.confidence.fill(1.0)
    else:
        cloud, reference = generate_synthetic_forest_scene(num_trees=12, seed=seed, include_high_outliers=True)
        if lean:
            apply_lean(cloud, reference, seed)
    geo = build_geometric_scene_cache(cloud)
    if cloud.ground_z is None:
        cloud.ground_z = cloud.xyz[:, 2] - geo.agl
    samples = list(_targets(cloud.xyz, geo.agl, reference))[:limit]
    if not samples:
        raise ValueError("Need reference tree IDs with lower stems and upper canopies")
    print(
        f"{cloud.num_points:,} working points / {len(samples)} eligible reference trees / "
        f"{'prelabels (NOT accuracy)' if path else 'synthetic ground truth'}",
        flush=True,
    )
    models = build_default_model_registry()
    if treex:
        load_user_and_detected_model_configs(models)
    methods = ["geometric_forest", "axis_forest", "stem_paths", "watershed_chm_forest", "local"]
    if compact:
        methods = methods[:2]
    if treex:
        methods.extend(["treex_mls", "treex_uls"])
    if gpu:
        methods.extend(["treelearn", "treelearn_vote", "treelearn_tls", "treelearn_tls_vote"])
    print(
        "backend                 trunk IoU   crown IoU   preparation(s)   median click(ms)    fallbacks", flush=True
    )
    last_encoding = None
    for method in methods:
        proposals = None
        cache = geo
        started = perf_counter()
        if method.endswith("_vote"):
            assert last_encoding is not None
            cache = last_encoding
            proposals = cache.vote_proposals
        elif method.startswith("treelearn"):
            last_encoding = None
            cache = encode_scene_with_local_treelearn(cloud, base_cache=copy(geo), tls=method == "treelearn_tls")
            last_encoding = cache
        elif method != "local":
            proposals = run_model_inference(models[method], copy(cloud)).instance_id
        engine = SelectAnyTreeEngine(cloud, cache)
        prep = perf_counter() - started
        scores = [[], []]
        times = []
        fallback = 0
        for iid, trunk, crown in samples:
            target = reference == iid
            for channel, idx in enumerate((trunk, crown)):
                start = perf_counter()
                chosen = stem_proposals(cache, idx) if method.endswith("_vote") else proposals
                s = PromptSession(engine, idx, ClickSegmentParams(mode="tree"), True, chosen)
                times.append((perf_counter() - start) * 1000)
                scores[channel].append(np.count_nonzero(s.mask & target) / np.count_nonzero(s.mask | target))
                fallback += int(chosen is not None and not s.used_proposal)
        display_name = method.replace("_vote", "_hybrid")
        print(
            f"{display_name:24} {np.mean(scores[0]):.4f}      {np.mean(scores[1]):.4f}       {prep:7.3f}             {np.median(times):7.2f}          {fallback}",
            flush=True,
        )
        del engine, cache, s
    if cloud.labeled_mask().any():
        raise RuntimeError("A preview modified the input label arrays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", nargs="?", type=Path, help="Labelled reference cloud; default: seeded demo forest")
    parser.add_argument("--gpu", action="store_true", help="Also run both local TreeLearn checkpoints")
    parser.add_argument("--limit", type=int, default=64, help="Maximum number of eligible reference trees")
    parser.add_argument("--treex", action="store_true", help="Test both local PointTree profiles")
    parser.add_argument("--lean", action="store_true", help="Synthetic inclined stems with encroaching crowns")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    evaluate(args.cloud, args.gpu, args.limit, args.treex, args.lean, args.seed, args.compact)
