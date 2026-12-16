"""Summarize paired L1W JSON outputs. Tree bootstrap is descriptive, not a between-forest CI."""

from pathlib import Path
import argparse
import json
import numpy as np


def summarize(files):
    samples = {}
    locations = {}
    for path in files:
        for record in json.loads(path.read_text(encoding="utf8")):
            tree = record["tree"]
            key = (path.name, record["window"], record["stem_row"], record["crown_row"])
            if locations.setdefault(tree, key) != key:
                raise ValueError(f"Tree {tree} occurs at multiple locations")
            group = samples.setdefault(record["method"], {})
            if tree in group:
                raise ValueError(f"Duplicate tree {tree} in method {record['method']}")
            group[tree] = (record["trunk"], record["crown"])
    ids = sorted(locations)
    if not ids or not all(sorted(group) == ids for group in samples.values()):
        raise ValueError("All methods must share the same nonempty set of trees")
    scores = {key: np.array([group[i] for i in ids]) for key, group in samples.items()}
    print("Unique reference IDs:", len(ids), "[stem, crown]")
    for method, values in scores.items():
        print(
            method,
            "mean",
            values.mean(0).round(6),
            "median",
            np.median(values, 0).round(5),
            "IoU>=.8",
            (values >= 0.8).sum(0),
        )
    for a, b in [("MLS-hybrid", "MLS-feature"), ("MLS-vote", "MLS-feature"), ("axis_forest", "geometric_forest")]:
        if a not in scores or b not in scores:
            continue
        diff = scores[a] - scores[b]
        print(
            a,
            "-",
            b,
            "mean difference",
            diff.mean(0).round(6),
            "wins",
            (diff > 0).sum(0),
            "ties",
            (diff == 0).sum(0),
            "losses",
            (diff < 0).sum(0),
        )
        indices = np.random.default_rng(310).integers(0, len(ids), size=(10000, len(ids)))
        print(
            "Descriptive tree-paired bootstrap, 2.5/97.5 percentiles:",
            np.percentile(diff[indices].mean(1), [2.5, 97.5], axis=0).round(6),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    summarize(parser.parse_args().files)
