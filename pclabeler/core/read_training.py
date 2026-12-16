"""PSAM training pack: run `python read_training.py` from any directory.

    from read_training import Blocks, META
    from torch.utils.data import DataLoader
    for batch in DataLoader(Blocks('npz'), batch_size=4, shuffle=True):
        xyz, target = batch['coord'], batch['segment']  # [B,4096,3], [B,4096]
        # CrossEntropyLoss(ignore_index=-1); set output width to META['num_classes'].

Blocks is a map-style PyTorch dataset, importing torch only in __getitem__.
Use read(kind) for native targets. Blocks normalizes every layout for semantic
training; inspect dataset.class_names for the actual output order.
`python read_training.py --train-step npz` tests one batch (requires torch).
"""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "manifest.json").read_text(encoding="utf8")) if (ROOT / "manifest.json").exists() else {}


def _ply(path):
    with path.open("rb") as f:
        fields = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Incomplete binary PLY")
            if line.startswith(b"element vertex "):
                count = int(line.split()[-1])
            if line.startswith(b"property "):
                _, typ, key = line.decode().split()
                fields.append((key, {"float": "<f4", "int": "<i4", "uchar": "u1"}[typ]))
            if line.strip() == b"end_header":
                break
        return np.fromfile(f, dtype=fields, count=count)


def read(kind="npz"):
    """Return the native label codes, not guessed classes. H5 is unpadded and restored to working order."""
    entry = META["files"][kind]
    path = ROOT / entry["path"]
    if kind == "npz":
        with np.load(path, allow_pickle=False) as z:
            return dict(z)
    if kind in ("pointcept", "satv2"):
        return {f.stem: np.load(f, allow_pickle=False) for f in path.glob("*.npy")}
    if kind == "treelearn":
        a = np.load(path, allow_pickle=False)
        return dict(coord=a[:, :3], tree_label=a[:, 3].astype("i4"))
    if kind == "patch":
        a = np.load(path / "points.npy", allow_pickle=False)
        b = np.load(path / "labels.npy", allow_pickle=False)
        return dict(
            coord=(a[:, :3] - META["world_origin"]).astype("f4"), points=a, labels=b, valid=b[:, 2].astype(bool)
        )
    if kind == "kitti":
        a = np.fromfile(path / "velodyne/000000.bin", "<f4").reshape(-1, 4)
        packed = np.fromfile(path / "labels/000000.label", "<u4")
        return dict(
            coord=a[:, :3],
            strength=a[:, 3],
            semantic_id=packed & 65535,
            instance_id=packed >> 16,
            valid=np.load(ROOT / "valid_mask.npy", allow_pickle=False),
        )
    if kind == "h5":
        import h5py

        with h5py.File(path, "r") as h:
            mask = h["mask"][:]
            rows = h["working_row"][:][mask]
            order = rows.argsort()
            data = h["data"][:]
            coord = data[:, :, :3] + h["block_origin"][:][:, None, :]
            d = dict(
                coord=coord[mask][order],
                segment=h["label"][:][mask][order].astype("i4"),
                instance=h["instance"][:][mask][order],
                working_row=rows[order],
            )
            if data.shape[2] == 9:
                d["color"] = np.rint(data[:, :, 3:6][mask][order] * 255).astype("u1")
            return d
    if kind == "csv":
        with path.open(encoding="ascii") as f:
            keys = f.readline().strip().split(",")
        floats = {"x", "y", "z", "confidence", "intensity"}
        a = np.loadtxt(
            path, delimiter=",", skiprows=1, ndmin=1, dtype=[(k, "f4" if k in floats else "i8") for k in keys]
        )
    elif kind == "ply":
        a = _ply(path)
    else:
        raise KeyError(kind)
    d = {key: a[key] for key in a.dtype.names}
    d["coord"] = np.column_stack([d.pop(k) for k in "xyz"])
    if "red" in d:
        d["color"] = np.column_stack([d.pop(k) for k in ("red", "green", "blue")]).astype("u1")
    if "intensity" in d:
        d["strength"] = d.pop("intensity")
    d["valid"] = d["valid"].astype(bool)
    return d


class Blocks:
    """Map-style semantic training set. Every eligible row once; padding target -1."""

    def __init__(self, kind="npz", size=4096):
        if size < 1:
            raise ValueError("Block size must be positive.")
        self.d = d = read(kind)
        self.size = size
        self.class_names = [c["name"] for c in META["training_classes"]]
        if kind == "treelearn":
            self.class_names = ["non-tree", "tree"]
            d["segment"] = np.sign(d["tree_label"])
            d["instance"] = np.maximum(-1, d["tree_label"] - 1)
        elif kind == "satv2":
            self.class_names = ["ground", "wood", "leaf_or_tree_proxy"]
            d["segment"] = d["segment"] - 1
            d["instance"] = d["instance"] - 1
        elif kind in ("patch", "kitti"):
            if kind == "patch":
                self.class_names = ["ground", "tree"]
                d["segment"] = np.where(d["valid"], d["labels"][:, 0], -1)
                ids = d["labels"][:, 1]
                instanced = ids > 0
            else:
                d["segment"] = np.full(len(d["coord"]), -1, np.int32)
                ids = d["instance_id"]
                instanced = np.zeros(len(ids), bool)
                for c in META["training_classes"]:
                    mask = d["valid"] & (d["semantic_id"] == c["semantic_id"])
                    d["segment"][mask] = c["index"]
                    if c["is_instance_class"]:
                        instanced |= mask & (ids > 0)
            keep = d["valid"] & instanced
            d["instance"] = np.full(len(ids), -1, np.int32)
            d["instance"][keep] = np.unique(ids[keep], return_inverse=True)[1]
        self.num_classes = len(self.class_names)
        rows = np.flatnonzero(d["segment"] >= 0)
        if not len(rows):
            raise ValueError("No eligible labels.")
        xy = self.d["coord"][rows, :2]
        self.rows = rows[np.lexsort((xy[:, 1], np.floor(xy[:, 0] / 3)))]

    def __len__(self):
        return (len(self.rows) + self.size - 1) // self.size

    def __getitem__(self, i):
        import torch

        if not 0 <= i < len(self):
            raise IndexError(i)
        ids = self.rows[i * self.size : (i + 1) * self.size]
        n = len(ids)
        ids = np.resize(ids, self.size)
        out = {}
        for k in ("coord", "color", "strength", "segment", "instance"):
            if k not in self.d:
                continue
            v = self.d[k][ids].astype(np.int64 if k in ("segment", "instance") else np.float32)
            if k == "color":
                v /= 255
            if k in ("segment", "instance"):
                v[n:] = -1
            if k == "strength":
                v = v.reshape(-1, 1)
            out[k] = torch.from_numpy(v)
        out["mask"] = torch.arange(self.size) < n
        out["working_row"] = torch.from_numpy(
            self.d["working_row"][ids] if "working_row" in self.d else ids.astype("i8")
        )
        return out


def validate():
    for kind in META["files"]:
        d = read(kind)
        n = META["valid_rows"] if kind == "h5" else META["rows"]
        assert d["coord"].shape == (n, 3) and np.isfinite(d["coord"]).all()
        assert all(len(v) == n for k, v in d.items() if k != "origin")
        if "segment" in d and kind != "satv2":
            s = d["segment"]
            assert s.min() >= -1 and s.max() < META["num_classes"] and (s >= 0).sum() == META["valid_rows"]
            if "valid" in d:
                assert np.array_equal(s >= 0, d["valid"])
        if kind == "h5":
            assert np.all(np.diff(d["working_row"]) > 0) and d["working_row"].max() < META["rows"]
        if kind == "treelearn":
            assert (d["tree_label"] > 0).any()
        if kind == "satv2":
            assert np.isin(d["segment"], [0, 1, 2, 3]).all() and (d["instance"] > 0).any()
        if kind == "patch":
            assert d["valid"].sum() == META["files"][kind]["valid_rows"]
        if kind == "kitti":
            assert d["valid"].sum() == META["valid_rows"]
        print("OK", kind, n, "rows")
        del d


def train_step(kind):
    """One CPU optimization step for I/O verification, not a research baseline."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    dataset = Blocks(kind)
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    xyz = batch["coord"]
    target = batch["segment"]
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, dataset.num_classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    logits = model(xyz - xyz.mean(dim=1, keepdim=True))
    loss = nn.functional.cross_entropy(logits.transpose(1, 2), target, ignore_index=-1)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("OK", kind, "classes:", dataset.class_names, "shape:", tuple(logits.shape), "loss:", float(loss.detach()))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate a PSAM pack or check one PyTorch training step.")
    parser.add_argument("--train-step", choices=list(META["files"]))
    args = parser.parse_args()
    if args.train_step:
        train_step(args.train_step)
    else:
        validate()
