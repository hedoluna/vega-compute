"""GPU-resident crossover: at which size and depth the shader beats the CPU.

The chain module already measures roundtrip, separate and batched dispatches
against NumPy; this module adds the honest CPU reference — the compiled
parallel chain at its calibrated policy — and extracts the first step count
where the resident GPU path wins. Single process, rotation medians, seed
fixed: the same protocol as the calibration sessions.
"""

import argparse
import json
import platform
from functools import partial
from pathlib import Path

import numpy as np


def validate_grid(sizes: dict[int, dict[int, dict]]) -> None:
    for size, cells in sizes.items():
        steps = list(cells)
        if steps != sorted(steps):
            raise ValueError(f"Steps for {size} must be ascending")


def medians_ns(cell: dict[str, dict], runner: str) -> int:
    if runner not in cell:
        raise ValueError(f"Runner {runner!r} missing from the measured cell")
    return int(cell[runner]["median_ns"])


def crossover_per_size(
    sizes: dict[int, dict[int, dict]],
    *,
    gpu_runner: str = "gpu_batched",
    cpu_runner: str = "cpu_jit",
    base_runner: str = "numpy",
) -> dict[int, dict]:
    """First step count where the GPU runner wins, per size and reference."""
    validate_grid(sizes)
    crossover: dict[int, dict] = {}
    for size, cells in sizes.items():
        entry: dict[str, int | None] = {"vs_cpu_jit": None, "vs_numpy": None}
        for steps in sorted(cells):
            cell = cells[steps]
            gpu_ns = medians_ns(cell, gpu_runner)
            if entry["vs_cpu_jit"] is None and gpu_ns < medians_ns(cell, cpu_runner):
                entry["vs_cpu_jit"] = steps
            if entry["vs_numpy"] is None and gpu_ns < medians_ns(cell, base_runner):
                entry["vs_numpy"] = steps
        crossover[size] = entry
    return crossover


def sweep_cell(job, x, y, steps: int, reps: int) -> dict[str, dict]:
    """One (size, steps) cell: NumPy, the policy CPU chain, the GPU paths.

    The calibrated thread count is resolved once and clamped to the local
    limit, outside the timed region; the rotation sets and restores the Numba
    pool the same way as the calibration sweeps.
    """
    import numba as nb

    from .chain import Chain, cpu
    from .policy import threads_for
    from .probe import measure
    from .threads import thread_limit

    if not isinstance(job, Chain):
        raise TypeError("job must be a Chain bound to the sweep buffers")
    policy_threads = min(threads_for("chain_1d"), thread_limit())

    def configure(name: str) -> None:
        if name == "cpu_jit":
            nb.set_num_threads(policy_threads)
            if nb.get_num_threads() != policy_threads:
                raise RuntimeError("Thread count differs from the expected one")

    from .cpu_fusion import run as compiled

    original = nb.get_num_threads()
    reference = cpu(x, y, steps)
    runners = {
        "numpy": partial(cpu, x, y, steps),
        "cpu_jit": partial(compiled, x, y, steps, parallel=True),
        "gpu_separate": partial(job.separate, steps),
        "gpu_batched": partial(job.batched, steps),
    }
    try:
        return measure(reference, runners, reps, before_each=configure)
    finally:
        nb.set_num_threads(original)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[262144, 1048576, 4194304, 8388608]
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.reps < 4 or min(args.sizes) < 1 or max(args.sizes) > 65535 * 256:
        parser.error("At least 4 reps, up to 16776960 elements")
    if sorted(args.steps) != args.steps or min(args.steps) < 1 or max(args.steps) > 16:
        parser.error("Steps must be ascending and within 1..16")

    from . import compute, gpu
    from .chain import Chain
    from .policy import threads_for

    device = gpu.device()
    info = compute.identity()
    info.pop("host")
    results: dict[int, dict[int, dict]] = {}
    for size in args.sizes:
        rng = np.random.default_rng(42)
        x, y = (rng.standard_normal(size, dtype=np.float32) for _ in range(2))
        job = Chain(device, x, y)
        results[size] = {
            steps: sweep_cell(job, x, y, steps, args.reps) for steps in args.steps
        }

    report = {
        "device": info,
        "machine": platform.processor(),
        "reps": args.reps,
        "seed": 42,
        "cpu_policy_threads": threads_for("chain_1d"),
        "sizes": results,
        "crossover": crossover_per_size(results),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
