"""Alternate CPU thread counts for the stencil and slope kernels in one process.

Usage: python benchmarks/threads_ab.py OUTPUT.json [--reverse]

Counts are compared in alternated blocks of back-to-back calls. Before each block
the process sleeps, so workers spinning after the previous count do not disturb
it, and the first calls of a block are discarded.
"""

import json
import platform
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns, sleep

import numpy as np
from numba.np.ufunc.parallel import threading_layer

from vega_compute.monitor import power_status
from vega_compute.slope import fused_slope
from vega_compute.stencil import fused_stencil

COUNTS = (4, 6, 8, 12, 16)
SIDES = (256, 1024, 2048, 4096, 8192)
DISCARDED = 2
PAUSE_S = 0.3


def filters():
    rng = np.random.default_rng(7)
    tap_sets = {
        "cross5": [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
        "box9": [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)],
        "box25": [(r, c) for r in range(-2, 3) for c in range(-2, 3)],
    }
    return {
        name: (np.array(taps), rng.random(len(taps), dtype=np.float32) - 0.3)
        for name, taps in tap_sets.items()
    }


def workloads(grid):
    """Public CPU entry points, so allocation and pool handling are included."""
    calls = {
        name: partial(fused_stencil, grid, offsets, weights)
        for name, (offsets, weights) in filters().items()
    }
    calls["slope"] = partial(fused_slope, grid, 1.0)
    return calls


def alternate(call, rounds, block, reverse):
    samples = {count: [] for count in COUNTS}
    for count in COUNTS:
        call(threads=count)
    for index in range(rounds):
        order = list(COUNTS[::-1] if reverse else COUNTS)
        shift = index % len(order)
        for count in order[shift:] + order[:shift]:
            sleep(PAUSE_S)
            for position in range(DISCARDED + block):
                start = perf_counter_ns()
                call(threads=count)
                if position >= DISCARDED:
                    samples[count].append(perf_counter_ns() - start)
    return samples


def main(output, *flags):
    reverse = "--reverse" in flags
    report = {
        "machine": platform.processor(),
        "reverse": reverse,
        "counts": COUNTS,
        "power_start": power_status(),
        "results": [],
    }
    if not report["power_start"]["ac_line"]:
        raise SystemExit("On battery: connect the charger before measuring")
    for side in SIDES:
        grid = np.random.default_rng(42).random((side, side), dtype=np.float32)
        rounds, block = (5, 10) if side <= 2048 else (5, 5)
        for name, call in workloads(grid).items():
            samples = alternate(call, rounds, block, reverse)
            report["results"].append({"side": side, "kernel": name, "ns": samples})
            times = {count: median(values) for count, values in samples.items()}
            gains = {count: round(times[16] / t, 2) for count, t in times.items()}
            print(f"{side} {name}: 16 threads {times[16] / 1e6:.3f} ms; {gains}")
    report["threading_layer"] = threading_layer()
    report["power_end"] = power_status()
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
