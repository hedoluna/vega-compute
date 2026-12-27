"""Search for the SAXPY kernel thread count with Optuna.

The measurement remains the warm probe.measure one; Optuna chooses the thread
count and report persistence stays separate from the search.
"""

import argparse
import json
import platform
from functools import partial
from pathlib import Path

import numpy as np

from .chain import cpu, validate_steps
from .cpu_fusion import run
from .monitor import SessionMonitor, select_sensors
from .probe import measure
from .threads import thread_limit


def _validate(n, steps, trials, reps):
    validate_steps(steps)
    if steps > 16:
        raise ValueError("Maximum 16 steps")
    if not 1 <= n <= 2**24:
        raise ValueError("1 to 16777216 elements are required")
    if type(trials) is not int or trials < 1:
        raise ValueError("At least one search trial is required")
    if type(reps) is not int or reps < 1:
        raise ValueError("At least one rep per trial is required")


def search(n, steps, trials, reps, *, limit=None, seed=42, sampler=None):
    """Searches for the thread count that minimizes the median of warm timings."""
    _validate(n, steps, trials, reps)
    import numba as nb
    import optuna

    limit = limit or thread_limit()
    original = nb.get_num_threads()
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    reference = cpu(x, y, steps)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = sampler or optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial):
        count = trial.suggest_int("threads", 1, limit)
        nb.set_num_threads(count)
        try:
            runner = partial(run, x, y, steps, parallel=True)
            runner()
            entry = measure(reference, {"parallel": runner}, reps, report_error=True)[
                "parallel"
            ]
        finally:
            nb.set_num_threads(original)
        trial.set_user_attr("median_ns", entry["median_ns"])
        trial.set_user_attr("max_abs_error", entry["max_abs_error"])
        return entry["median_ns"]

    study.optimize(objective, n_trials=trials)
    return {
        "limit": limit,
        "best_threads": study.best_trial.params["threads"],
        "best_median_ns": study.best_value,
        "trials": [
            {"params": t.params, "value_ns": t.value, **t.user_attrs}
            for t in study.trials
            if t.value is not None
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1048576, 8388608])
    parser.add_argument("--steps", type=int, nargs="+", default=[6, 16])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--poll-secs", type=float, default=1.0)
    parser.add_argument("--sensors", choices=("none", "lhm"), default="none")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    import numba as nb
    import optuna

    if (
        args.trials < 1
        or args.reps < 1
        or not all(1 <= n <= 2**24 for n in args.sizes)
        or not all(1 <= k <= 16 for k in args.steps)
    ):
        parser.error("Positive trials and reps, 1–16 steps, 1–16777216 elements")
    reader = select_sensors(str(args.snapshot)) if args.sensors == "lhm" else None
    monitor = SessionMonitor(
        interval=args.poll_secs,
        reader=reader,
        source="lhm" if reader else "none",
    )
    with monitor:
        forms = {
            str(n): {
                str(k): search(n, k, args.trials, args.reps, seed=args.seed)
                for k in args.steps
            }
            for n in args.sizes
        }
    data = {
        "cpu": platform.processor(),
        "numpy": np.__version__,
        "numba": nb.__version__,
        "optuna": optuna.__version__,
        "sampler": "TPESampler",
        "seed": args.seed,
        "trials": args.trials,
        "reps": args.reps,
        "environment": monitor.report(),
        "forms": forms,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
