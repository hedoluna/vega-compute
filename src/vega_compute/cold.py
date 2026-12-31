"""Measure fresh-process, first-call and size-switch costs of the public stencil."""

import argparse
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from .startup import break_even
from .stencil import numpy_stencil, stencil
from .stencil_gpu import box_filter

_BACKENDS = ("numpy", "cpu", "vulkan")
_SEED = 42
_NOTES = [
    "Process to first result includes interpreter launch, imports, input A setup and the first call, not verification or process shutdown.",
    "Calls include validation, output and scratch allocations, and all work to return a host array. First call includes lazy imports and backend initialization.",
    "OS and driver caches are not cleared.",
    "After first A: repeated A, alternating A/B/A, then repeated B after one B priming call. All outputs checked against NumPy outside the timer.",
    "Switch extra is switched minus repeated median at the same destination size. It includes workspace changes, not isolated allocation time; drift can affect it.",
    "Break-even is the first estimated strict win over NumPy for N calls at A: first + (N-1) * warm median on both sides. A one-call win need not persist.",
]


def _error(out, ref):
    if out.shape != ref.shape or out.dtype != ref.dtype:
        raise ArithmeticError("Stencil output shape or dtype differs from NumPy")
    diff = np.subtract(out, ref)
    error = float(np.abs(diff, out=diff).max())
    # The box filter and inputs are bounded by [0, 1]. Reject NaNs as well.
    if not error <= 1e-5:
        raise ArithmeticError("Stencil differs from NumPy by more than 1e-5")
    return error


def _worker(backend, sides, steps, reps, threads, launched):
    rng = np.random.default_rng(_SEED)
    offsets, weights = box_filter()
    a, b = sides
    grid_a = rng.random((a, a), dtype=np.float32)

    def apply(grid):
        return stencil(
            grid, offsets, weights, steps=steps, backend=backend, threads=threads
        )

    # Do not prime NumPy, JIT or the GPU by computing a reference first.
    start = perf_counter_ns()
    out = apply(grid_a)
    end = perf_counter_ns()
    ref_a = numpy_stencil(grid_a, offsets, weights, steps=steps)
    max_error = _error(out, ref_a)
    del out
    grid_b = rng.random((b, b), dtype=np.float32)
    ref_b = numpy_stencil(grid_b, offsets, weights, steps=steps)

    def timed(grid, ref):
        nonlocal max_error
        start = perf_counter_ns()
        result = apply(grid)
        elapsed = perf_counter_ns() - start
        max_error = max(max_error, _error(result, ref))
        return elapsed

    aa = [timed(grid_a, ref_a) for _ in range(reps)]
    ab, ba = [], []
    for _ in range(reps):
        ab.append(timed(grid_b, ref_b))
        ba.append(timed(grid_a, ref_a))
    timed(grid_b, ref_b)  # Only B -> B belongs in the warm B control.
    bb = [timed(grid_b, ref_b) for _ in range(reps)]
    row = {
        "process_setup_ns": start - launched,
        "first_ns": end - start,
        "process_to_first_ns": end - launched,
        "a_to_a_ns": aa,
        "a_to_b_ns": ab,
        "b_to_a_ns": ba,
        "b_to_b_ns": bb,
        "switch_extra_ns": {"a": median(ba) - median(aa), "b": median(ab) - median(bb)},
        "max_abs_error": max_error,
    }
    if backend == "cpu":
        from . import stencil_rows
        from .stencil import _stencil_kernel

        # One pass and several passes use different kernels.
        used = _stencil_kernel().stats, stencil_rows.kernel.stats
        row["cache"] = {
            "hits": sum(sum(s.cache_hits.values()) for s in used),
            "misses": sum(sum(s.cache_misses.values()) for s in used),
        }
    return row


def _fresh(backend, sides, steps, reps, threads=None, env=None):
    code = (
        "import json,sys; from vega_compute.cold import _worker; "
        "print(json.dumps(_worker(*json.loads(sys.argv[1]), int(sys.argv[2])), "
        "allow_nan=False))"
    )
    args = json.dumps([backend, sides, steps, reps, threads])
    cwd = Path(__file__).resolve().parents[1]
    # perf_counter_ns uses the same monotonic clock across processes.
    result = subprocess.run(
        [sys.executable, "-c", code, args, str(perf_counter_ns())],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout)


def _break_even(row, base, key):
    # Shift the baseline's first-call penalty off both sides of the comparison.
    # Doubled nanoseconds keep half-integer medians exact at a strict tie.
    hot = int(2 * median(row["a_to_a_ns"]))
    reference = int(2 * median(base["a_to_a_ns"]))
    return break_even(2 * (row[key] - base[key]) + reference, hot, reference)


def _trial(sides, steps, reps, threads, backends):
    base = _fresh("numpy", sides, steps, reps)
    results = {"numpy": base}
    for backend in backends:
        if backend == "vulkan":
            results[backend] = _fresh(backend, sides, steps, reps)
        elif backend == "cpu":
            with TemporaryDirectory(prefix="vega-stencil-") as folder:
                env = {
                    **os.environ,
                    "NUMBA_CACHE_DIR": folder,
                    "NUMBA_DEBUG_CACHE": "0",
                    "NUMBA_NUM_THREADS": str(threads),
                }
                for mode, used, unused in (
                    ("cpu_empty", "misses", "hits"),
                    ("cpu_populated", "hits", "misses"),
                ):
                    row = _fresh(backend, sides, steps, reps, threads, env)
                    if not row["cache"][used] or row["cache"][unused]:
                        raise RuntimeError(f"Unexpected Numba cache behavior: {mode}")
                    results[mode] = row
    for name, row in results.items():
        if name != "numpy":
            row["break_even_calls"] = _break_even(row, base, "first_ns")
            row["process_break_even_calls"] = _break_even(
                row, base, "process_to_first_ns"
            )
    return results


def run(
    *, sides=(512, 1024), steps=1, reps=8, trials=1, threads=1, backends=("numpy",)
) -> dict:
    """Measure each requested backend and a fresh NumPy baseline per trial."""
    if (
        len(sides) != 2
        or sides[0] == sides[1]
        or any(type(n) is not int or not 1 <= n <= 4096 for n in sides)
    ):
        raise ValueError("Specify two distinct sides in 1..4096")
    if any(type(n) is not int or n < 1 for n in (steps, reps, trials, threads)):
        raise ValueError("Steps, reps, trials and threads must be positive integers")
    if steps > 16 or threads > (os.cpu_count() or 1):
        raise ValueError("Use at most 16 steps and no more threads than logical CPUs")
    if (
        not backends
        or any(name not in _BACKENDS for name in backends)
        or len(set(backends)) != len(backends)
    ):
        raise ValueError("Choose distinct backends from numpy, cpu and vulkan")
    notes = _NOTES.copy()
    if "cpu" in backends:
        if find_spec("numba") is None:
            raise ValueError("Install vega-compute[jit] for cpu measurements")
        notes.append(
            f"CPU: {threads} thread(s), new private Numba disk cache per trial: "
            "empty, then populated in a second process."
        )
    if "vulkan" in backends:
        if find_spec("wgpu") is None:
            raise ValueError("Install vega-compute[vulkan] for vulkan measurements")
        notes.append(
            "Vulkan first call includes device and pipeline creation. "
            "All Vulkan calls include upload and readback."
        )
    return {
        "workload": "3x3 box",
        "seed": _SEED,
        "sides": list(sides),
        "steps": steps,
        "reps": reps,
        "threads": threads if "cpu" in backends else None,
        "trials": [
            _trial(sides, steps, reps, threads, backends) for _ in range(trials)
        ],
        "notes": notes,
    }


def _summary(data):
    a, b = data["sides"]
    print(f"3x3 box: A={a}x{a}, B={b}x{b}, steps={data['steps']}, reps={data['reps']}")
    for i, trial in enumerate(data["trials"], 1):
        print(f"Trial {i} (ms; warm and A/B/A switch costs are medians)")
        for name, row in trial.items():
            extra = row["switch_extra_ns"]
            print(
                f"  {name}: process to first {row['process_to_first_ns'] / 1e6:.4g}, "
                f"first call {row['first_ns'] / 1e6:.4g}, "
                f"warm A {median(row['a_to_a_ns']) / 1e6:.4g}, "
                f"warm B {median(row['b_to_b_ns']) / 1e6:.4g}, "
                f"switch extra A {extra['a'] / 1e6:+.4g}, B {extra['b'] / 1e6:+.4g}"
            )
            if name != "numpy":
                print(
                    "    Estimated break-even vs NumPy (calls at A): "
                    f"API {row['break_even_calls'] or 'never'}, "
                    f"including process launch {row['process_break_even_calls'] or 'never'}"
                )
    print("\n".join(data["notes"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sides", type=int, nargs=2, metavar=("A", "B"), default=(512, 1024)
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--reps", type=int, default=8, help="Samples per transition")
    parser.add_argument("--trials", type=int, default=1, help="Fresh process sets")
    parser.add_argument("--threads", type=int, default=1, help="CPU JIT threads")
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=_BACKENDS,
        default=("numpy",),
        help="NumPy is always the baseline; cpu and vulkan are opt-in",
    )
    parser.add_argument(
        "--output", type=Path, help="Save raw samples to a new JSON file"
    )
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    if output and output.exists():
        parser.error("Output already exists; choose a different --output file")
    try:
        data = run(**args)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError:
        parser.error("Cold measurement failed; see worker error above")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            file.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    _summary(data)
