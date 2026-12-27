"""Warm CPU calibration, independent of Vulkan."""

import argparse
import json
import platform
from functools import partial
from pathlib import Path

import numpy as np

from .chain import cpu
from .cpu_fusion import run
from .monitor import SessionMonitor, select_sensors
from .probe import measure


def thread_limit() -> int:
    from numba.core import config

    # Numba populates configuration values dynamically.
    return int(vars(config)["NUMBA_NUM_THREADS"])


def validate(counts, limit):
    if (
        not counts
        or len(set(counts)) != len(counts)
        or any(type(t) is not int or not 1 <= t <= limit for t in counts)
    ):
        raise ValueError(f"Specify distinct threads between 1 and {limit}")


def sweep(n, steps, counts, reps, *, reverse=False):
    import numba as nb

    validate(counts, thread_limit())
    original = nb.get_num_threads()
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    runners = {
        "numpy": partial(cpu, x, y, steps),
        "serial": partial(run, x, y, steps, parallel=False),
    }
    masks = {f"parallel_{t}": t for t in counts}
    for name in masks:
        runners[name] = partial(run, x, y, steps, parallel=True)
    if reverse:
        runners = dict(reversed(runners.items()))

    def configure(name):
        if name in masks:
            nb.set_num_threads(masks[name])
            if nb.get_num_threads() != masks[name]:
                raise RuntimeError("Thread count differs from the expected one")

    try:
        return measure(
            cpu(x, y, steps), runners, reps, report_error=True, before_each=configure
        )
    finally:
        nb.set_num_threads(original)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1048576, 8388608])
    parser.add_argument("--steps", type=int, nargs="+", default=[6, 16])
    parser.add_argument("--reps", type=int)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--poll-secs", type=float, default=1.0)
    parser.add_argument("--sensors", choices=("none", "lhm"), default="none")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    import numba as nb
    from numba.np.ufunc.parallel import threading_layer

    limit = thread_limit()
    counts = args.threads or [t for t in (1, 2, 4, 6, 8, 12, 16) if t <= limit]
    try:
        validate(counts, limit)
    except ValueError as exc:
        parser.error(str(exc))
    group = len(counts) + 2
    reps = group if args.reps is None else args.reps
    if (
        reps < group
        or reps % group
        or not all(1 <= n <= 2**24 for n in args.sizes)
        or not all(1 <= k <= 16 for k in args.steps)
    ):
        parser.error(f"Reps multiples of {group}, 1–16 steps and 1–16777216 elements")
    reader = select_sensors(str(args.snapshot)) if args.sensors == "lhm" else None
    monitor = SessionMonitor(
        interval=args.poll_secs,
        reader=reader,
        source="lhm" if reader else "none",
    )
    with monitor:
        sizes = {
            n: {k: sweep(n, k, counts, reps, reverse=args.reverse) for k in args.steps}
            for n in args.sizes
        }
    data = {
        "cpu": platform.processor(),
        "numpy": np.__version__,
        "numba": nb.__version__,
        "limit": limit,
        "threads": counts,
        "reps": reps,
        "reverse": args.reverse,
        "seed": 42,
        "environment": monitor.report(),
        "sizes": sizes,
    }
    data["threading_layer"] = threading_layer()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
