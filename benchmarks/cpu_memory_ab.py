"""Public CPU calls before and after the cache tiles and the direct writes.

Compares this checkout with an earlier commit through the public functions,
defaults and allocation included. Each version runs in its own processes, in
alternating order, so that idle threads of one never slow the other.

    python benchmarks/cpu_memory_ab.py --commit 41f67aa --output raw.json
"""

import argparse
import json
import subprocess
import sys
import tarfile
import time
from io import BytesIO
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BOX = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
CROSS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
WIDE = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
FILTERS = {"box": BOX, "cross": CROSS, "wide": WIDE}
CASES = [
    *(("box", side, steps) for side in (64, 512, 1024) for steps in (1, 16)),
    *(("box", side, steps) for side in (2048, 4096) for steps in (1, 4, 16)),
    ("box", 8192, 16),
    ("cross", 2048, 16),
    ("wide", 2048, 16),
    *(("slope", side, 1) for side in (64, 512, 1024, 2048, 4096, 8192)),
    *(("chain", 1 << power, 6) for power in (16, 20, 21, 23, 24)),
]


def prepare(name, size, steps):
    from vega_compute import fused_chain, fused_slope, fused_stencil

    rng = np.random.default_rng(size)
    if name == "chain":
        x, y = rng.random(size, np.float32), rng.random(size, np.float32)
        return lambda: fused_chain(x, y, steps)
    grid = rng.random((size, size), np.float32)
    if name == "slope":
        return lambda: fused_slope(grid, 10.0)
    offsets = np.array(FILTERS[name])
    weights = np.full(len(offsets), 1 / len(offsets), np.float32)
    return lambda: fused_stencil(grid, offsets, weights, steps=steps)


def worker(source):
    sys.path.insert(0, source)
    import vega_compute

    assert Path(vega_compute.__file__).is_relative_to(source)
    rows = {}
    for name, size, steps in CASES:
        call = prepare(name, size, steps)
        checksum = float(np.float64(call()).sum())
        call()
        samples, end = [], time.perf_counter() + 0.35
        while len(samples) < 5 or (time.perf_counter() < end and len(samples) < 200):
            start = time.perf_counter_ns()
            call()
            samples.append(time.perf_counter_ns() - start)
        rows[f"{name} {size} x{steps}"] = {"ns": samples, "sum": checksum}
    print(json.dumps(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default="41f67aa")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    archive = subprocess.run(
        ["git", "archive", args.commit, "src"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    runs = []
    with TemporaryDirectory(prefix="vega-before-") as folder:
        with tarfile.open(fileobj=BytesIO(archive)) as tar:
            tar.extractall(folder, filter="data")
        sources = {"before": Path(folder).resolve() / "src", "after": ROOT / "src"}
        for index in range(args.rounds):
            for version in sorted(sources, reverse=index % 2 == 0):
                output = subprocess.run(
                    [sys.executable, __file__, "--worker", str(sources[version])],
                    check=True,
                    text=True,
                    stdout=subprocess.PIPE,
                ).stdout
                runs.append({"version": version, "cases": json.loads(output)})
    print(f"{'case':18}{'before ms':>11}{'after ms':>11}   ratio, one per round")
    for case in runs[0]["cases"]:
        by = {v: [r["cases"][case] for r in runs if r["version"] == v] for v in sources}
        if len({row["sum"] for rows in by.values() for row in rows}) != 1:
            raise RuntimeError(f"Different results: {case}")
        ms = {v: [median(row["ns"]) / 1e6 for row in rows] for v, rows in by.items()}
        ratios = [b / a for b, a in zip(ms["before"], ms["after"], strict=True)]
        print(
            f"{case:18}{median(ms['before']):11.3f}{median(ms['after']):11.3f}   "
            + " ".join(f"{r:.2f}x" for r in ratios)
        )
    if args.output:
        document = {"schema": 1, "before_commit": args.commit, "runs": runs}
        args.output.write_text(json.dumps(document), encoding="utf8")


if __name__ == "__main__":
    main()
