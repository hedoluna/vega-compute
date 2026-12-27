"""Calibrate the thread policies of this machine and write a policy file.

Runs the two validated sweeps in rotation on this machine — 1D chains and the
2D slope stencil — picks the best thread count of each and writes a policy
file that the kernels read (``vega_compute.policy``). The measurement protocol
is the same as the calibration sessions in the repository history: medians in
rotation, one in-process sweep per shape.

Example: ``python -m vega_compute.calibrate --output policy.json``
"""

import argparse
import json
import platform
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np

from .policy import path as default_policy_path
from .threads import sweep as sweep_1d
from .threads import thread_limit


def choose(medians_ms: dict[str, dict], prefix: str = "parallel_") -> int:
    """Best thread count from a sweep result, ties toward fewer threads."""
    candidates = {
        int(name[len(prefix) :]): stats["median_ns"]
        for name, stats in medians_ms.items()
        if name.startswith(prefix) and name[len(prefix) :].isdigit()
    }
    if not candidates:
        raise ValueError("No thread-count runners in the sweep result")
    return min(candidates, key=lambda count: (candidates[count], count))


def numpy_slope(grid: np.ndarray, cell: np.float32) -> np.ndarray:
    """The NumPy chain the kernel replaces, computed fresh on every call."""
    gy, gx = np.gradient(grid, cell)
    return np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)


def sweep_2d(grid: np.ndarray, counts: list[int], reps: int) -> dict[str, dict]:
    """Slope sweep in rotation: the fused kernel against every count."""
    from .probe import measure
    from .slope import fused_slope

    cell = np.float32(1.0)
    reference = numpy_slope(grid, cell)
    runners = {"numpy": partial(numpy_slope, grid, cell)}
    for count in counts:
        runners[f"parallel_{count}"] = partial(fused_slope, grid, cell, threads=count)
    return measure(reference, runners, reps)


def build_policy(machine: str, best_1d: int, best_2d: int, reps: int) -> dict:
    """Policy document with the two calibrated policies."""
    return {
        "machine": machine,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "reps": reps,
        "policies": {"chain_1d": int(best_1d), "stencil_2d": int(best_2d)},
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--size-1d", type=int, default=8388608)
    parser.add_argument("--steps-1d", type=int, default=6)
    parser.add_argument("--grid-2d", type=int, default=1024)
    parser.add_argument(
        "--counts", type=int, nargs="+", help="Thread counts; default 1..16"
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    limit = thread_limit()
    counts = args.counts or [t for t in (1, 2, 4, 6, 8, 12, 16) if t <= limit]
    from .threads import validate

    try:
        validate(counts, limit)
    except ValueError as exc:
        parser.error(str(exc))

    rng = np.random.default_rng(42)
    grid = np.ascontiguousarray(
        rng.standard_normal((args.grid_2d, args.grid_2d)) * 100.0, dtype=np.float32
    )

    if not args.quiet:
        print(f"Calibrating on {platform.processor()} (limit {limit} threads)")
        print(f"1D chain: {args.size_1d} elements, {args.steps_1d} steps...")
    one_d = sweep_1d(args.size_1d, args.steps_1d, counts, args.reps)
    best_1d = choose(one_d)

    if not args.quiet:
        print(f"2D stencil: {args.grid_2d}x{args.grid_2d} grid...")
    two_d = sweep_2d(grid, counts, args.reps)
    best_2d = choose(two_d)

    document = build_policy(platform.processor(), best_1d, best_2d, args.reps)
    document["detail"] = {"chain_1d": one_d, "stencil_2d": two_d}
    output = args.output or default_policy_path()
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    if not args.quiet:
        print(f"chain_1d -> {best_1d} threads, stencil_2d -> {best_2d} threads")
        print(f"Policy written to {output}")


if __name__ == "__main__":
    main()
