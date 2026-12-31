"""Block bootstrap indices: compiled loop against the plain NumPy loop.

``python benchmarks/bootstrap_ab.py out.json`` alternates both, for the indices
alone and for a complete use: percentiles of the growth of resampled returns.
About a minute. Synthetic data.
"""

import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from vega_compute import bootstrap_indices
from vega_compute.monitor import power_status

SOURCE, MEAN_BLOCK = 2520, 20.0


def loop(source, horizon, paths, mean_block, rng):
    out = np.empty((paths, horizon), np.int64)
    for path in out:
        index = int(rng.integers(0, source))
        restarts = rng.random(horizon) < 1 / mean_block
        for i in range(horizon):
            if restarts[i]:
                index = int(rng.integers(0, source))
            path[i] = index
            index = (index + 1) % source
    return out


def bands(draw, horizon, paths, seed):
    returns = np.random.default_rng(3).normal(0.0004, 0.011, SOURCE)
    index = draw(SOURCE, horizon, paths, MEAN_BLOCK, np.random.default_rng(seed))
    growth = np.cumprod((1 + returns)[index], axis=1)
    return np.percentile(growth[:, horizon // 6 - 1 :: horizon // 6], [5, 50, 95], 0)


def indices(draw, horizon, paths, seed):
    return draw(SOURCE, horizon, paths, MEAN_BLOCK, np.random.default_rng(seed))


def main(output):
    bootstrap_indices(10, 10, 1, 2, np.random.default_rng(0))  # compile or load
    rows, start = [], power_status()
    for horizon, paths in ((126, 10_000), (2520, 2_000)):
        for use in (indices, bands):
            ms = {"loop": [], "compiled": []}
            for seed in range(6):
                order = [("loop", loop), ("compiled", bootstrap_indices)]
                results = []
                for name, draw in order[:: 1 if seed % 2 else -1]:
                    begin = perf_counter()
                    results.append(use(draw, horizon, paths, seed))
                    ms[name].append((perf_counter() - begin) * 1000)
                if not np.array_equal(*results):
                    raise RuntimeError("Results differ")
            a, b = (median(v) for v in ms.values())
            name = use.__name__
            print(f"{paths} x {horizon} {name}: {a:.0f} -> {b:.1f} ms, {a / b:.1f}x")
            rows.append({"horizon": horizon, "paths": paths, "use": name, "ms": ms})
    report = {"power": [start, power_status()], "source": SOURCE, "rows": rows}
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1])
