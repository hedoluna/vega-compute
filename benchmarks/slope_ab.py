"""Alternate the previous and current slope kernels in one process.

Usage: python benchmarks/slope_ab.py OUTPUT.json [REVISION]
REVISION (default 38ff6ac) holds the previous ``slope.py``.
"""

import json
import platform
import subprocess
import sys
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from vega_compute import slope
from vega_compute.monitor import power_status


def previous_kernel(revision):
    source = subprocess.check_output(
        ["git", "show", f"{revision}:src/vega_compute/slope.py"], text=True
    )
    with TemporaryDirectory() as folder:
        file = Path(folder) / "previous_slope.py"
        # No on-disk cache: the temporary file is removed after loading.
        file.write_text(source.replace("cache=True", "cache=False"), encoding="utf8")
        spec = spec_from_file_location("vega_compute._previous_slope", file)
        assert spec is not None and spec.loader is not None
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.fused_slope


def main(output, revision="38ff6ac"):
    runners = {"previous": previous_kernel(revision), "current": slope.fused_slope}
    report = {
        "previous_revision": revision,
        "machine": platform.processor(),
        "power_start": power_status(),
        "threads": 16,
        "sizes": {},
    }
    for side in (512, 1024, 2048, 4096):
        grid = np.random.default_rng(42).random((side, side), dtype=np.float32)
        calls = {k: partial(f, grid, 1.0, threads=16) for k, f in runners.items()}
        samples = {name: [] for name in calls}
        for call in calls.values():
            call()
        for rep in range(100):
            for name in list(calls)[:: 1 if rep % 2 == 0 else -1]:
                start = perf_counter_ns()
                calls[name]()
                samples[name].append(perf_counter_ns() - start)
        report["sizes"][side] = samples
        old, new = (median(samples[k]) for k in ("previous", "current"))
        print(f"{side}: {old / 1e6:.3f} -> {new / 1e6:.3f} ms, {old / new:.2f}x")
    report["power_end"] = power_status()
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
