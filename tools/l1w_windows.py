"""Extract fixed, non-overlapping 30 m L1W windows for paired prompt tests."""

from pathlib import Path
import laspy
import numpy as np


def extract(source, folder, y0=-15):
    folder.mkdir(exist_ok=True, parents=True)
    with laspy.open(source) as raw:
        subsets = [[], [], []]
        for pts in raw.chunk_iterator(500_000):
            x = np.asarray(pts.x)
            y = np.asarray(pts.y)
            for left, parts in zip((-45, -15, 15), subsets):
                mask = (x >= left) & (x < left + 30) & (y >= y0) & (y < y0 + 30)
                if mask.any():
                    parts.append(pts.array[mask])
        for name, parts in zip(("west", "center", "east"), subsets):
            arr = np.concatenate(parts)
            head = raw.header.copy()
            las = laspy.LasData(
                head, laspy.ScaleAwarePointRecord(arr, head.point_format, head.scales, head.offsets)
            )
            las.write(folder / (name + ".laz"))
            print(name, len(arr), len(np.unique(arr["treeID"])), flush=True)


if __name__ == "__main__":
    import sys

    extract(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else -15)
