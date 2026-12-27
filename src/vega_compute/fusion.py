"""Comparison of multiple dispatches and a SAXPY recurrence fused into a single shader."""

from .chain import validate_steps


def shader(steps):
    validate_steps(steps)
    if steps > 16:
        raise ValueError("Maximum 16 steps")
    return f"""
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> z: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if (i >= arrayLength(&z)) {{ return; }}
    var value = x[i];
    let offset = y[i];
    for (var k = 0u; k < {steps}u; k++) {{
        value = 1.25 * value + offset;
    }}
    z[i] = value;
}}
"""


def benchmark(device, n, steps, reps, *, compare_cpu=False, reverse=False):
    from collections.abc import Callable
    from functools import partial

    import numpy as np

    from .chain import Chain, cpu
    from .probe import measure
    from .saxpy import Saxpy

    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    chain = None if compare_cpu else Chain(device, x, y)

    def run(k):
        fused = Saxpy(device, x, y, shader=shader(k))
        ref = x
        for _ in range(k):
            ref = np.float32(1.25) * ref + y
        runners: dict[str, Callable[[], np.ndarray]] = {"cpu": partial(cpu, x, y, k)}
        if chain is None:
            from .cpu_fusion import run as compiled

            runners["jit_serial"] = partial(compiled, x, y, k, parallel=False)
            runners["jit_parallel"] = partial(compiled, x, y, k, parallel=True)
        else:
            runners["batched_copy"] = partial(chain.batched, k)
            runners["batched_view"] = partial(chain.batched, k, copy=False)
        runners["fused_copy"] = fused.full
        runners["fused_view"] = partial(fused.full, copy=False)
        if reverse:
            runners = dict(reversed(runners.items()))
        return measure(ref, runners, reps, report_error=True)

    return {k: run(k) for k in steps}


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    from . import compute, gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1048576, 8388608])
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 6, 12, 16])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="Compare serial and parallel compiled CPU instead of multiple dispatches",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Reverse the initial order and rotation of the candidates",
    )
    args = parser.parse_args(argv)
    if (
        args.reps < 5
        or args.reps % 5
        or not all(1 <= n <= 65535 * 256 for n in args.sizes)
        or not all(1 <= k <= 16 for k in args.steps)
    ):
        parser.error(
            "Reps positive multiples of 5, 1 to 16776960 elements and 1 to 16 steps"
        )
    info = compute.identity()
    info.pop("host")
    report = {
        "device": info,
        "seed": 42,
        "reps": args.reps,
        "sizes": {
            n: benchmark(
                gpu.device(),
                n,
                args.steps,
                args.reps,
                compare_cpu=args.compare_cpu,
                reverse=args.reverse,
            )
            for n in args.sizes
        },
    }
    if args.compare_cpu:
        import numba
        from numba.np.ufunc.parallel import threading_layer

        report["jit"] = {
            "version": numba.__version__,
            "threads": numba.get_num_threads(),
            "threading_layer": threading_layer(),
            "fastmath": False,
        }
    if args.reverse:
        report["reverse"] = True
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
