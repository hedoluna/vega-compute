"""CPU calls with a new output grid, with ``out=``, and the kernel alone.

Usage: python benchmarks/output_allocation.py OUTPUT.json
"""

import json
import sys
from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter

import numba as nb
import numpy as np
from numba import njit, prange

from vega_compute.monitor import power_status
from vega_compute.stencil_gpu import box_filter

# The package exports functions with the names of these modules.
slope = import_module("vega_compute.slope")
stencil = import_module("vega_compute.stencil")


@njit(parallel=True)
def first_touch(grid):
    for i in prange(grid.shape[0]):
        grid[i, ::1024] = 0  # one write per 4 KB page


def main(output):
    nb.set_num_threads(16)
    cell = np.float32(1)
    offsets, weights = box_filter()
    slope_kernel, stencil_kernel = slope._slope_kernel(), stencil._stencil_kernel()
    report = {"power_start": power_status(), "threads": 16, "sizes": {}}
    for side in (512, 1024, 2048, 4096):
        grid = np.random.default_rng(42).random((side, side), dtype=np.float32)
        out = np.empty_like(grid)
        cases = {
            "slope_kernel_ready_output": lambda g=grid, o=out: slope_kernel(g, o, cell),
            "fused_slope": lambda g=grid: slope.fused_slope(g, 1.0, threads=16),
            "fused_slope_out": lambda g=grid, o=out: slope.fused_slope(
                g, 1.0, threads=16, out=o
            ),
            "stencil_kernel_ready_output": lambda g=grid, o=out: stencil_kernel(
                g, o, offsets, weights
            ),
            "fused_stencil": lambda g=grid: stencil.fused_stencil(
                g, offsets, weights, threads=16
            ),
            "fused_stencil_out": lambda g=grid, o=out: stencil.fused_stencil(
                g, offsets, weights, threads=16, out=o
            ),
            "allocate_and_touch": lambda g=grid: first_touch(np.empty_like(g)),
        }
        names = list(cases)
        samples = {name: [] for name in names}
        for call in cases.values():
            call()
        for rep in range(98):
            for name in names[rep % 7 :] + names[: rep % 7]:
                start = perf_counter()
                cases[name]()
                samples[name].append((perf_counter() - start) * 1000)
        print(side, {k: round(median(v), 2) for k, v in samples.items()}, flush=True)
        report["sizes"][side] = samples
    report["power_end"] = power_status()
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1])
