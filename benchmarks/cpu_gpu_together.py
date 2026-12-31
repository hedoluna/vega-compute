"""Do the CPU and the integrated GPU get more done together?

``python benchmarks/cpu_gpu_together.py out.json [reverse]``, about a minute.

- ``same``: both repeat the same 4096x4096 filter in two processes during the
  same time window. No coordination, no copies: the upper limit for a program
  that would split one filter between them.
- ``different``: one process runs filters on Vulkan and block bootstraps on one
  CPU thread, one after the other and then at the same time.
- ``bootstrap``: the same bootstraps shared among Python threads.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from vega_compute import bootstrap_indices, stencil
from vega_compute.stencil_gpu import box_filter

WARM, WINDOW, SIDE = 1.0, 2.5, 4096
THREADS = (2, 4, 8, 16)


def filter_call(backend):
    grid = np.random.default_rng(0).random((SIDE, SIDE), np.float32)
    offsets, weights = box_filter()
    return partial(
        stencil, grid, offsets, weights, backend=backend, out=np.empty_like(grid)
    )


def worker(backend):
    call = filter_call(backend)
    for steps in (4, 16, 4, 16):
        call(steps=steps)
    print("ready", flush=True)
    for line in sys.stdin:
        steps, threads, start = json.loads(line)
        extra = {"threads": threads} if backend == "cpu" else {}
        low, high, units = start + WARM, start + WARM + WINDOW, 0.0
        time.sleep(max(0, start - time.time()))
        while (begin := time.time()) < high:
            call(steps=steps, **extra)
            end = time.time()
            units += max(0, min(end, high) - max(begin, low)) / (end - begin)
        print(units / WINDOW, flush=True)


def ask(pairs, steps):
    start = time.time() + 0.2
    for process, threads in pairs:
        process.stdin.write(json.dumps([steps, threads, start]) + "\n")
        process.stdin.flush()
    return [float(process.stdout.readline()) for process, _ in pairs]


def same(reverse):
    # Idle OpenMP threads would slow the GPU: see the wait_policy benchmark.
    env = {**os.environ, "NUMBA_THREADING_LAYER": "workqueue"}
    cpu, gpu = (
        subprocess.Popen(
            [sys.executable, __file__, "worker", backend],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        for backend in ("cpu", "vulkan")
    )
    for process in (cpu, gpu):
        assert process.stdout is not None
        if process.stdout.readline() != "ready\n":
            raise RuntimeError("A worker did not start")
    rows = []
    for steps in (16, 4) if reverse else (4, 16):
        plan = {"gpu": [(gpu, 0)]}
        for t in THREADS:
            plan[f"cpu {t}"] = [(cpu, t)]
            plan[f"both {t}"] = [(cpu, t), (gpu, 0)]
        names = list(plan)[::-1] if reverse else list(plan)
        rate = {name: ask(plan[name], steps) for name in names}
        best = max(sum(v) for k, v in rate.items() if not k.startswith("both"))
        for t in THREADS:
            print(
                f"same, {steps} steps, {t} threads: {sum(rate[f'both {t}']) / best:.2f}x"
            )
        rows.append({"steps": steps, "calls_per_second": rate})
    for process in (cpu, gpu):
        process.communicate()
    return rows


def seconds(call):
    begin = time.perf_counter()
    call()
    return time.perf_counter() - begin


def bootstraps(count, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        bootstrap_indices(2520, 2520, 2000, 20, rng)


def different(reps=5):
    call = filter_call("vulkan")

    def filters():
        for _ in range(16):
            call(steps=16)

    filters()
    bootstraps(1)
    result = {"filters": [], "bootstraps": [], "together": []}
    with ThreadPoolExecutor(1) as pool:

        def together():
            job = pool.submit(bootstraps, 20)
            filters()
            job.result()

        for _ in range(reps):
            result["filters"].append(seconds(filters))
            result["bootstraps"].append(seconds(partial(bootstraps, 20)))
            result["together"].append(seconds(together))
    a, b, c = (median(v) for v in result.values())
    print(
        f"different: {a:.2f} + {b:.2f} s in turn, {c:.2f} s together: {(a + b) / c:.2f}x"
    )
    return result


def shared(reps=5):
    result = {}
    for threads in (1, 2, 4, 8, 16):
        with ThreadPoolExecutor(threads) as pool:
            work = partial(pool.map, bootstraps, [1] * 32, range(32))
            result[threads] = [seconds(lambda w=work: list(w())) for _ in range(reps)]
        gain = median(result[1]) / median(result[threads])
        print(f"bootstrap, {threads} threads: {gain:.2f}x")
    return result


def main(output, order="forward"):
    from vega_compute.monitor import power_status

    report = {"order": order, "power_start": power_status()}
    report["same"] = same(order == "reverse")
    report["different_seconds"] = different()
    report["bootstrap_seconds"] = shared()
    report["power_end"] = power_status()
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2])
    else:
        main(*sys.argv[1:])
