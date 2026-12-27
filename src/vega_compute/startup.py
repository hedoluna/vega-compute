"""Avvio JIT con cache disabilitata, vuota e popolata in processi distinti."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def break_even(first: int, hot: int, base: int):
    """Primo totale di chiamate per cui first + (N-1)*hot < N*base."""
    if first < base:
        return 1
    if hot >= base:
        return None
    return max(1, (first - hot) // (base - hot) + 1)


def worker(n, steps, persistent):
    import numpy as np

    from . import cpu_fusion
    from .chain import cpu

    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    ref = cpu(x, y, steps)

    def jit():
        return cpu_fusion.run(x, y, steps, parallel=True, persistent=persistent)

    def timed(fn):
        start = perf_counter_ns()
        out = fn()
        elapsed = perf_counter_ns() - start
        np.testing.assert_array_equal(out, ref)
        return elapsed

    first = timed(jit)
    import numba

    hot = []
    baseline = []

    def numpy_run():
        return cpu(x, y, steps)

    for i in range(5):
        pair = [(jit, hot), (numpy_run, baseline)]
        for fn, samples in pair if i % 2 == 0 else reversed(pair):
            samples.append(timed(fn))
    return {
        "first_ns": first,
        "hot_ns": hot,
        "numpy_ns": baseline,
        "break_even_calls": break_even(first, median(hot), median(baseline)),
        "cache": cpu_fusion.cache_counts(steps, parallel=True) if persistent else None,
        "threads": numba.get_num_threads(),
        "numba": numba.__version__,
        "numpy": np.__version__,
    }


def trial(n, steps, threads, index):
    results = {}
    with TemporaryDirectory(prefix="vega-jit-") as folder:
        env = {
            **os.environ,
            "NUMBA_NUM_THREADS": str(threads),
            "NUMBA_CACHE_DIR": folder,
            "NUMBA_DEBUG_CACHE": "0",
        }
        modes = ["populate", "reuse"]
        modes.insert(index % 3, "disabled")
        for mode in modes:
            code = (
                "import json;from vega_compute.startup import worker;"
                f"print(json.dumps(worker({n},{steps},{mode != 'disabled'})))"
            )
            output = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            row = json.loads(output.stdout)
            expected = {"hits": int(mode == "reuse"), "misses": int(mode == "populate")}
            if mode != "disabled" and row["cache"] != expected:
                raise RuntimeError(f"Cache inattesa per {mode}: {row['cache']}")
            results[mode] = row
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8388608)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (
        not 1 <= args.size <= 2**24
        or not 1 <= args.steps <= 16
        or args.trials < 1
        or not 1 <= args.threads <= (os.cpu_count() or 1)
    ):
        parser.error("Dimensione, passi, numero di prove o thread fuori intervallo")
    report = {
        "size": args.size,
        "steps": args.steps,
        "seed": 42,
        "trials": [
            trial(args.size, args.steps, args.threads, i) for i in range(args.trials)
        ],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
