"""Do idle CPU threads slow the integrated GPU, and what does avoiding it cost?

``python benchmarks/wait_policy.py out.json [reverse]`` runs one process per
setting (default, ``OMP_WAIT_POLICY=PASSIVE``, Numba's workqueue layer). Each
measures public ``stencil`` calls with ``out=``: CPU and Vulkan one after the
other in long runs, Vulkan right after CPU work, and CPU calls after a pause.
About four minutes for the two sessions.
"""

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import numpy as np

SETTINGS = {
    "default": {},
    "passive": {"OMP_WAIT_POLICY": "PASSIVE"},
    "workqueue": {"NUMBA_THREADING_LAYER": "workqueue"},
}
CASES = ((512, 4), (1024, 4), (1024, 16), (2048, 4), (2048, 16), (4096, 4), (4096, 16))


def timed(call):
    start = perf_counter()
    call()
    return (perf_counter() - start) * 1000


def sustained(call, skip=0.3, seconds=0.9):
    """Samples of back-to-back calls, without the first ``skip`` seconds."""
    begin, samples = perf_counter(), []
    while (now := perf_counter() - begin) < seconds or len(samples) < 5:
        value = timed(call)
        if now >= skip:
            samples.append(value)
    return samples


def after(first, second, reps, seconds):
    samples = []
    for _ in range(reps):
        end = perf_counter() + seconds
        while perf_counter() < end:
            first()
        samples.append(timed(second))
    return samples


def paused(call, pause, reps):
    samples = []
    for _ in range(reps):
        sleep(pause)
        samples.append(timed(call))
    return samples


def child():
    from numba.np.ufunc.parallel import threading_layer

    from vega_compute import stencil
    from vega_compute.stencil_gpu import box_filter

    offsets, weights = box_filter()
    rows = []
    for side, steps in CASES:
        grid = np.random.default_rng(0).random((side, side), np.float32)
        out, want = np.empty_like(grid), np.empty_like(grid)
        cpu, gpu = (
            partial(stencil, grid, offsets, weights, steps=steps, backend=b, out=out)
            for b in ("cpu", "vulkan")
        )
        cpu()
        want[:] = out
        gpu()
        if not np.array_equal(out, want):
            raise RuntimeError(f"CPU and Vulkan differ at {side}, {steps}")
        ms = {
            "cpu": sustained(cpu),
            "gpu": sustained(gpu),
            "gpu_after_cpu": after(cpu, gpu, 7, 0.25),
            "cpu_after_20ms": paused(cpu, 0.02, 15),
        }
        rows.append({"side": side, "steps": steps, "ms": ms})
    print(json.dumps({"layer": threading_layer(), "rows": rows}))


def main(output, order="forward"):
    from vega_compute.monitor import power_status

    names = list(SETTINGS)[:: -1 if order == "reverse" else 1]
    report = {"order": order, "power_start": power_status(), "settings": {}}
    for name in names:
        clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("OMP_", "KMP_", "NUMBA_THREADING"))
        }
        text = subprocess.check_output(
            [sys.executable, __file__, "child"],
            env={**clean, **SETTINGS[name]},
            text=True,
        )
        result = json.loads(text.splitlines()[-1])
        report["settings"][name] = result
        print(name, result["layer"], flush=True)
        for row in result["rows"]:
            shown = {k: round(median(v), 2) for k, v in row["ms"].items()}
            print("  ", row["side"], row["steps"], shown, flush=True)
    report["power_end"] = power_status()
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child()
    else:
        main(*sys.argv[1:])
