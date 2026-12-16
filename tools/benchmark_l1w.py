"""Paired click evaluation; not the official full-scene detection metric.

Run l1w_windows first. Only manually enumerated evaluation trees with a lower-stem
return >=2m from the window edge are eligible. Keep all neighbouring points.
"""

from pathlib import Path
from pclabeler.segmentation.offset_vote import stem_proposals
import argparse
import json
from copy import copy
from time import perf_counter
import numpy as np
from .benchmark_tree_prompts import (
    _targets,
    load_point_cloud,
    build_geometric_scene_cache,
    build_default_model_registry,
    run_model_inference,
    SelectAnyTreeEngine,
    PromptSession,
    ClickSegmentParams,
    encode_scene_with_local_treelearn,
)


def evaluate(folder, tree_list, gpu=True, output=None):
    detail = []
    eligible = np.loadtxt(tree_list, skiprows=1, dtype=np.int32)
    results = {}
    for name in ["center", "west", "east"]:
        cloud, _ = load_point_cloud(folder / (name + ".laz"), keep_scan=False)
        truth = cloud.instance_id.copy()
        cloud.instance_id.fill(0)
        cloud.semantic_id.fill(0)
        cloud.confidence.fill(1.0)
        geo = build_geometric_scene_cache(cloud)
        samples = [
            (i, t, h)
            for i, t, h in _targets(cloud.xyz, geo.agl, truth)
            if i in eligible and np.all((cloud.xyz[t, :2] >= 2) & (cloud.xyz[t, :2] < 28))
        ]
        print(name, cloud.num_points, len(samples), [i for i, _, _ in samples], flush=True)

        def score(method, cache, ids):
            engine = SelectAnyTreeEngine(cloud, cache)
            values = []
            misses = 0
            for iid, t, h in samples:
                truth_mask = truth == iid
                row = []
                for click in (t, h):
                    proposal = stem_proposals(cache, click) if method == "MLS-hybrid" else ids
                    session = PromptSession(engine, click, ClickSegmentParams(mode="tree"), True, proposal)
                    mask = session.mask
                    misses += int(proposal is not None and not session.used_proposal)
                    row.append(np.sum(mask & truth_mask) / np.sum(mask | truth_mask))
                values.append(row)
                detail.append(
                    dict(
                        window=name,
                        tree=int(iid),
                        method=method,
                        trunk=float(row[0]),
                        crown=float(row[1]),
                        stem_row=int(t),
                        crown_row=int(h),
                    )
                )
            results.setdefault(method, []).extend(values)
            print(method, np.round(np.mean(values, 0), 4), "fallbacks", misses, flush=True)

        registry = build_default_model_registry()
        for method in ["geometric_forest", "axis_forest"]:
            score(method, geo, run_model_inference(registry[method], copy(cloud)).instance_id)
        if gpu:
            start = perf_counter()
            cache = encode_scene_with_local_treelearn(cloud, base_cache=copy(geo))
            print("encode", round(perf_counter() - start, 2), flush=True)
            score("MLS-feature", cache, None)
            score("MLS-vote", cache, cache.vote_proposals)
            score("MLS-hybrid", cache, None)
            del cache
        assert not cloud.labeled_mask().any()
    if output:
        output.write_text(json.dumps(detail, indent=2), encoding="utf-8")
    for key, values in results.items():
        print("mean", key, len(values), np.mean(values, 0).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("trees", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--json", type=Path, help="Per-tree paired scores and exact zero-based click rows")
    args = parser.parse_args()
    evaluate(args.folder, args.trees, not args.cpu, args.json)
