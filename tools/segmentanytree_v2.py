"""Launch the official SegmentAnyTreeV2 CLI inside its own Linux or WSL environment.

Run with the upstream environment's interpreter. This adapter contains neither
network code nor weights. PSAM validates the output and decodes its Pred* fields.
"""

from pathlib import Path, PureWindowsPath
import argparse
import os
import subprocess
import sys
from tempfile import TemporaryDirectory


def native_path(text):
    if os.name != "nt" and PureWindowsPath(text).drive:
        text = subprocess.check_output(["wslpath", "-u", text], text=True).strip()
    return Path(text).expanduser().resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--tta", action="store_true")
    args = parser.parse_args()
    source = native_path(args.input)
    target = native_path(args.output)
    repo = native_path(args.repo)
    if not source.is_file() or source.suffix.casefold() not in (".las", ".laz"):
        parser.error("Specify an existing LAS/LAZ input")
    if target.exists() or target.suffix.casefold() != ".laz":
        parser.error("Output must be a new .laz file")
    if not (repo / "segmentanytreev2/predict.py").is_file():
        parser.error("Specify the root of the official repository")
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="psam-sat-", dir=target.parent) as tmp:
        cmd = [sys.executable, "-m", "segmentanytreev2.predict", str(source), "--format", "laz", "--out", tmp]
        if args.weights:
            cmd.extend(["--weights", str(native_path(args.weights))])
        if args.tta:
            cmd.append("--tta")
        subprocess.run(cmd, cwd=repo, check=True)
        prediction = Path(tmp) / (source.stem + "_segmented.laz")
        if not prediction.is_file():
            raise RuntimeError("The upstream CLI did not produce a segmented LAZ")
        prediction.replace(target)


if __name__ == "__main__":
    main()
