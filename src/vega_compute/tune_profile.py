"""Search one exact workload. Confirm in a separate invocation before activation."""

import argparse
import json
from functools import partial
from math import prod
from pathlib import Path
from statistics import median

import numpy as np

from . import analysis, profiles
from .probe import measure
from .threads import thread_limit


def _wins(runs, candidate, references):
    timings = runs[candidate]["samples_ns"]
    for name in (candidate, *references):
        stats = analysis.describe(
            runs[name]["samples_ns"], period=len(runs), position=list(runs).index(name)
        )
        if not stats["reliable"]:
            return False
    return all(
        analysis.paired(timings, runs[name]["samples_ns"])["confirmed"]
        for name in references
    )


def decide(first, second):
    """A trial must also beat the incumbent, not just another search result."""
    both = (first, second)
    cpu = all(_wins(r, "cpu", ["default"]) for r in both)
    gpu = all(
        "vulkan" in r and _wins(r, "vulkan", ["cpu", "default", "numpy"]) for r in both
    )
    return cpu, gpu


def _validate(key, vulkan):
    op, shape, steps = key["operation"], key["shape"], key["steps"]
    if op not in ("chain", "slope", "stencil") or (vulkan and op != "stencil"):
        raise ValueError("Vulkan calibration requires a stencil")
    if (
        not isinstance(shape, list)
        or len(shape) != (1 if op == "chain" else 2)
        or any(type(n) is not int or n < (2 if op == "slope" else 1) for n in shape)
        or prod(shape) > 2**24
        or type(steps) is not int
        or not 1 <= steps <= (1 if op == "slope" else 16)
    ):
        raise ValueError(
            "Expected one vector length or two grid dimensions, at most 2^24 elements and 1..16 steps (slope: 1)"
        )
    offsets = weights = None
    if op == "stencil":
        from .stencil import validate_offsets

        offsets, weights = validate_offsets(key["offsets"], key["weights"])
        if not np.isfinite(weights).all() or (vulkan and len(weights) > 16):
            raise ValueError("Expected finite weights and at most 16 taps on Vulkan")
    if profiles.spec(op, shape, steps, offsets, weights) != key:
        raise ValueError("Unsupported or stale workload specification")
    return offsets, weights


def _runners(key, vulkan, seed):
    from . import chain, cpu_fusion, slope
    from .calibrate import numpy_slope
    from .fused_chain import SERIAL_THRESHOLD, fused_chain, resolve_threads
    from .stencil import stencil

    offsets, weights = _validate(key, vulkan)
    op, shape, steps = key["operation"], key["shape"], key["steps"]
    rng = np.random.default_rng(seed)
    data = rng.random(shape, dtype=np.float32)
    gpu = None
    if op == "chain":
        y = rng.random(shape, dtype=np.float32)
        reference = partial(chain.cpu, data, y, steps)
        parallel = partial(fused_chain, data, y, steps)
        default = 0 if data.size < SERIAL_THRESHOLD else resolve_threads()

        def make(count):
            return (
                partial(parallel, threads=count)
                if count
                else partial(cpu_fusion.run, data, y, steps, parallel=False)
            )
    else:
        default = slope.resolve_threads()
        if op == "slope":
            reference = partial(numpy_slope, data, np.float32(1))
            parallel = partial(slope.fused_slope, data, 1.0)
        else:
            apply = partial(stencil, data, offsets, weights, steps=steps)
            reference = partial(apply, backend="numpy")
            parallel = partial(apply, backend="cpu")
            if vulkan:
                gpu = partial(apply, backend="vulkan")

        def make(count):
            return partial(parallel, threads=count)

    return reference, make, default, gpu


def _search(make, reference, trials, op, seed):
    import optuna

    sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=min(5, max(1, trials // 2))
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    raw = []

    def objective(trial):
        count = trial.suggest_int("threads", 0 if op == "chain" else 1, thread_limit())
        row = measure(reference, {"candidate": make(count)}, 3, report_error=True)[
            "candidate"
        ]
        raw.append({"threads": count, **row})
        return row["median_ns"]

    study.optimize(objective, n_trials=trials)
    return study.best_params["threads"], raw


def _session(key, vulkan, trials, reps, seed, previous=None):
    confirming = previous is not None
    if type(reps) is not int or reps < 8 or trials < 1:
        raise ValueError(
            "Use at least one search trial and eight confirmation repetitions"
        )
    start = profiles.power()
    reference, make, default, gpu = _runners(key, vulkan, seed)
    identity = profiles.identity(vulkan)
    expected = reference()
    if previous is None:
        count, raw = _search(make, expected, trials, key["operation"], seed)
    else:
        count = previous["candidate"]
        if (
            type(count) is not int
            or not (0 if key["operation"] == "chain" else 1) <= count <= thread_limit()
        ):
            raise ValueError("Invalid candidate count")
        raw = []
    runners = {"numpy": reference, "default": make(default), "cpu": make(count)}
    if gpu is not None:
        runners["vulkan"] = gpu
    total = ((reps + len(runners) - 1) // len(runners)) * len(runners)
    protocol = analysis.protocol_id(
        {
            "spec": key,
            "identity": identity,
            "reps": total,
            "default": default,
            "candidate": count,
            "vulkan": vulkan,
            "method": "rotation-AB-v1",
        }
    )
    if confirming:
        if previous["stage"] != "search" or previous["protocol_id"] != protocol:
            raise ValueError("Incompatible confirmation protocol or machine")
        runners = dict(reversed(runners.items()))
    runs = measure(expected, runners, total, report_error=True, report_first=True)
    end = profiles.power()
    return {
        "stage": "confirmation" if confirming else "search",
        "spec": key,
        "identity": identity,
        "protocol_id": protocol,
        "reps": total,
        "seed": seed,
        "default": default,
        "candidate": count,
        "vulkan": vulkan,
        "trials": raw,
        "runners": runs,
        "ac_start": start,
        "ac_end": end,
    }


def _confirm(previous, current):
    first, second = previous["runners"], current["runners"]
    if list(first) != list(reversed(second)) or any(
        len(t["samples_ns"]) != current["reps"] for t in first.values()
    ):
        raise ValueError("Incomplete or reordered search measurements")
    if not all(
        s[name] is True for s in (previous, current) for name in ("ac_start", "ac_end")
    ):
        return None, "Both sessions require confirmed AC power"
    cpu, gpu = decide(first, second)
    if not cpu and not gpu:
        return None, "No repeatable advantage over the existing policy"
    count = current["candidate"] if cpu else current["default"]
    # The first measured Vulkan call includes resource creation, not the process launch.
    cold = gpu and all(
        r["vulkan"]["first_ns"]
        < 0.9 * min(median(r[k]["samples_ns"]) for k in ("cpu", "default", "numpy"))
        for r in (first, second)
    )
    return {
        "threads": count,
        "vulkan": gpu,
        "cold": cold,
    }, "Confirmed in two rotations on AC"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--operation", choices=["chain", "slope", "stencil"])
    mode.add_argument(
        "--confirm", type=Path, help="Search JSON from an earlier process"
    )
    parser.add_argument("--shape", type=int, nargs="+")
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--filter", type=Path, help="JSON offsets and weights; default: 3x3 box"
    )
    parser.add_argument("--trials", type=int)
    parser.add_argument("--reps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Merge only a confirmed choice into the local profile",
    )
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.resolve() == profiles.path().resolve():
        parser.error("Choose a new trial file separate from the active profile")
    if args.activate and not args.confirm:
        parser.error("Activation requires --confirm")
    if args.filter and args.operation != "stencil":
        parser.error("--filter requires --operation stencil")
    try:
        if args.confirm:
            if args.vulkan or any(
                v is not None
                for v in (args.steps, args.shape, args.trials, args.reps, args.seed)
            ):
                parser.error("Confirmation inherits all experiment settings")
            previous = json.loads(args.confirm.read_text(encoding="utf8"))
            data = _session(
                previous["spec"],
                previous["vulkan"],
                1,
                previous["reps"],
                previous["seed"] + 1,
                previous,
            )
            choice, reason = _confirm(previous, data)
            data.update(
                status="confirmed" if choice else "inconclusive",
                choice=choice,
                reason=reason,
                search_digest=analysis.protocol_id(previous),
            )
        else:
            if not args.shape:
                parser.error("--operation requires --shape")
            offsets = weights = None
            if args.operation == "stencil":
                from .stencil import validate_offsets
                from .stencil_gpu import box_filter

                if args.filter:
                    taps = json.loads(args.filter.read_text(encoding="utf8"))
                    offsets, weights = validate_offsets(
                        taps["offsets"], taps["weights"]
                    )
                else:
                    offsets, weights = box_filter()
            key = profiles.spec(
                args.operation,
                args.shape,
                1 if args.steps is None else args.steps,
                offsets,
                weights,
            )
            data = _session(
                key,
                args.vulkan,
                12 if args.trials is None else args.trials,
                12 if args.reps is None else args.reps,
                42 if args.seed is None else args.seed,
            )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8") as out:
            json.dump(data, out, allow_nan=False, indent=2)
        print(
            data.get(
                "reason",
                f"Candidate: {data['candidate']} (0 means serial); confirm separately",
            )
        )
        if args.activate:
            if not data["choice"]:
                parser.error("Inconclusive confirmation; no profile changed")
            profiles.activate(data["spec"], **data["choice"])
            print("Confirmed profile activated")
    except (
        OSError,
        ValueError,
        TypeError,
        ImportError,
        RuntimeError,
        KeyError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))
