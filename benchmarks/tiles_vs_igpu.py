"""3x3 box filter through ``stencil``: CPU tiles against Vulkan, new output grids.

Each backend runs alone after a pause, because CPU threads that are still
waiting for work slow a Vulkan call.
"""

import json
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

from vega_compute import stencil
from vega_compute.monitor import power_status

OFFSETS = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
WEIGHTS = np.full(9, 1 / 9, np.float32)
CASES = [(1024, 16), (2048, 16), (4096, 4), (4096, 16), (4096, 64), (8192, 16)]

rng = np.random.default_rng(0)
rows = []
for side, steps in CASES:
    grid = rng.random((side, side), np.float32)
    results, medians = {}, {}
    for backend in ("vulkan", "cpu"):
        options = {"steps": steps, "backend": backend}
        results[backend] = stencil(grid, OFFSETS, WEIGHTS, **options)
        stencil(grid, OFFSETS, WEIGHTS, **options)
        time.sleep(0.5)
        samples = []
        for _ in range(5 if side == 8192 else 9):
            start = time.perf_counter_ns()
            stencil(grid, OFFSETS, WEIGHTS, **options)
            samples.append(time.perf_counter_ns() - start)
        medians[backend] = median(samples) / 1e6
        rows.append({"side": side, "steps": steps, "backend": backend, "ns": samples})
    np.testing.assert_allclose(results["cpu"], results["vulkan"], rtol=1e-5)
    ratio = medians["vulkan"] / medians["cpu"]
    print(side, steps, {k: round(v, 1) for k, v in medians.items()}, f"{ratio:.2f}x")
if len(sys.argv) > 1:
    document = {"ac": (power_status() or {}).get("ac_line"), "rows": rows}
    Path(sys.argv[1]).write_text(json.dumps(document), encoding="utf8")
