"""Vulkan filters before and after tiled passes and mapped copies, and the CPU.

``python benchmarks/stencil_gpu_ab.py check`` compares the package bit by bit
with the CPU kernel. ``... out.json [reverse]`` alternates complete calls (host
grid in, host grid out), with and without ``out=``; about a minute.
"""

import json
import subprocess
import sys
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from vega_compute import fused_stencil, stencil
from vega_compute.gpu import adapter
from vega_compute.monitor import power_status
from vega_compute.stencil_gpu import box_filter

REVISION = "b09a5f1"  # last commit with one dispatch per step


@lru_cache(maxsize=1)
def previous_stencil_gpu():
    """The ``stencil_gpu`` module of ``REVISION``."""
    source = subprocess.check_output(
        ["git", "show", f"{REVISION}:src/vega_compute/stencil_gpu.py"], text=True
    )
    with TemporaryDirectory() as folder:
        file = Path(folder) / "previous_stencil_gpu.py"
        file.write_text(source, encoding="utf8")
        spec = spec_from_file_location("vega_compute._previous_stencil_gpu", file)
        assert spec is not None and spec.loader is not None
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def check():
    rng = np.random.default_rng(1)
    box, equal = box_filter()
    plus = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)])
    wide = np.array([(0, 0), (-2, 1), (2, -2), (1, 2), (0, -1)])
    total = 0
    for offsets, weights in (
        (box, equal),
        (box, rng.random(9, np.float32) / 5),
        (plus, np.full(5, 0.2, np.float32)),
        (wide, rng.random(5, np.float32) / 3),
    ):
        for shape in ((1, 1), (1, 200), (3, 57), (56, 56), (57, 113), (300, 257)):
            grid = rng.random(shape, np.float32)
            for steps in (1, 3, 4, 7, 8, 13, 16):
                got = stencil(grid, offsets, weights, steps=steps, backend="vulkan")
                want = fused_stencil(grid, offsets, weights, steps=steps)
                if not np.array_equal(got, want):
                    raise RuntimeError(f"Differs: {shape}, {steps} steps")
                total += 1
    return total


def measure(side, steps, reps):
    offsets, weights = box_filter()
    grid = np.random.default_rng(0).random((side, side), np.float32)
    out = np.empty_like(grid)
    old = previous_stencil_gpu().from_host

    def call(backend, target=None):
        return stencil(grid, offsets, weights, steps=steps, backend=backend, out=target)

    cases = {
        "cpu": lambda: call("cpu"),
        "cpu_out": lambda: call("cpu", out),
        "gpu_before": lambda: old(grid, offsets, weights, steps),
        "gpu": lambda: call("vulkan"),
        "gpu_out": lambda: call("vulkan", out),
    }
    want = call("cpu")
    for name, case in cases.items():
        case()
        if not np.array_equal(case(), want):
            raise RuntimeError(f"{name} differs at {side}, {steps}")
    names = list(cases)
    samples = {name: [] for name in names}
    for i in range(reps):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            start = perf_counter()
            cases[name]()
            samples[name].append((perf_counter() - start) * 1000)
    print(side, steps, {k: round(median(v), 2) for k, v in samples.items()}, flush=True)
    return {"side": side, "steps": steps, "ms": samples}


def main(output, order="forward"):
    if output == "check":
        print(check(), "bit-identical cases")
        return
    plan = [
        (side, steps, reps)
        for side, reps in ((512, 20), (1024, 20), (2048, 15), (4096, 10), (8192, 5))
        for steps in (1, 4, 8, 16)
    ]
    if order == "reverse":
        plan.reverse()
    report = {
        "driver": adapter().info["description"],
        "previous_revision": REVISION,
        "order": order,
        "power_start": power_status(),
        "rows": [measure(*case) for case in plan],
    }
    report["power_end"] = power_status()
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
