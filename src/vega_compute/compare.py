"""Compare FP32 stencils and slope with NumPy, SciPy and OpenCV."""

import argparse
import json
import platform
from functools import partial
from pathlib import Path

import numpy as np

from .probe import measure
from .slope import fused_slope, resolve_threads


def _passes(grid, steps, apply):
    """Include allocation in each call, reusing destinations across passes."""
    first = np.empty_like(grid)
    second = np.empty_like(grid) if steps > 1 else None
    for i in range(steps):
        grid = apply(grid, second if i % 2 else first)
    return grid


def _filters(grid, kernel, steps, threads, vulkan, *, box):
    import cv2
    from scipy import ndimage

    from .stencil import stencil

    offsets = np.array(list(np.ndindex(kernel.shape)), dtype=np.int64) - 1
    run = partial(stencil, grid, offsets, kernel.ravel(), steps=steps)

    def repeat(apply):
        return partial(_passes, grid, steps, apply)

    border = cv2.BORDER_REPLICATE
    runners = {
        "numpy": partial(run, backend="numpy"),
        "cpu": partial(run, backend="cpu", threads=threads),
        "scipy.ndimage.correlate": repeat(
            lambda src, dst: ndimage.correlate(src, kernel, output=dst, mode="nearest")
        ),
        "cv2.filter2D": repeat(
            lambda src, dst: cv2.filter2D(src, -1, kernel, dst=dst, borderType=border)
        ),
    }
    if box:
        runners["scipy.ndimage.uniform_filter"] = repeat(
            lambda src, dst: ndimage.uniform_filter(
                src, size=3, output=dst, mode="nearest"
            )
        )
        runners["cv2.blur"] = repeat(
            lambda src, dst: cv2.blur(src, (3, 3), dst=dst, borderType=border)
        )
    if vulkan:
        runners["vulkan"] = partial(run, backend="vulkan")
    return runners


def _case(runners, reference, reps, *, adaptive, **settings):
    # Each runner occupies each position equally often, excluding the warmup.
    count = len(runners)
    reps = ((reps + count - 1) // count) * count
    results = measure(
        runners[reference](),
        runners,
        reps,
        report_error=True,
        report_first=True,
        adaptive=adaptive,
    )
    return {
        **settings,
        "reps": len(results[reference]["samples_ns"]),
        "runners": results,
    }


def benchmark(
    side: int,
    steps: int,
    reps: int,
    *,
    threads: int,
    vulkan: bool = False,
    adaptive: bool = False,
) -> dict:
    """Return JSON-ready settings, versions, thread limits and three cases.

    ``cases[box|weighted|slope]`` records the actual steps, boundary, balanced
    reps and runners. Each runner has first_ns (warmup, not a cold start),
    samples_ns, median_ns and max_abs_error against the full NumPy result.
    Timings cover application calls, including any upload and final readback.
    OpenCV's thread setting is process-wide; run comparisons in isolation.
    """
    if type(side) is not int or side < 2:
        raise ValueError("An integer side of at least 2 is required")
    if any(type(n) is not int or n < 1 for n in (steps, reps, threads)):
        raise ValueError("Steps, reps and threads must be positive integers")

    import cv2
    import numba
    import scipy

    from .calibrate import numpy_slope

    threads = resolve_threads(threads)
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "scipy": scipy.__version__,
        "opencv": cv2.__version__,
    }
    if vulkan:
        import wgpu

        versions["wgpu"] = wgpu.__version__

    seed = 42
    grid = np.random.default_rng(seed).random((side, side), dtype=np.float32)
    kernels = {
        "box": np.ones((3, 3), dtype=np.float32),
        "weighted": np.arange(1, 10, dtype=np.float32).reshape(3, 3),
    }
    cases = {}
    original = cv2.getNumThreads()
    try:
        cv2.setNumThreads(threads)
        opencv_threads = cv2.getNumThreads()
        for name, kernel in kernels.items():
            kernel /= kernel.sum()
            cases[name] = _case(
                _filters(grid, kernel, steps, threads, vulkan, box=name == "box"),
                "numpy",
                reps,
                steps=steps,
                adaptive=adaptive,
                boundary="replicate",
                kernel=kernel.tolist(),
            )
    finally:
        cv2.setNumThreads(original)

    cell = np.float32(1.0)
    cases["slope"] = _case(
        {
            "numpy.gradient": partial(numpy_slope, grid, cell),
            "cpu": partial(fused_slope, grid, cell, threads=threads),
        },
        "numpy.gradient",
        reps,
        steps=1,
        adaptive=adaptive,
        boundary="one-sided",
        cell_size=float(cell),
    )
    return {
        "side": side,
        "dtype": str(grid.dtype),
        "seed": seed,
        "steps": steps,
        "requested_reps": reps,
        "versions": versions,
        "threads": {"numba": threads, "opencv": opencv_threads},
        "cases": cases,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4, help="Passes per filter")
    parser.add_argument("--reps", type=int, default=6, help="Minimum warm repetitions")
    parser.add_argument("--threads", type=int, help="Numba and OpenCV thread limit")
    parser.add_argument("--vulkan", action="store_true", help="Include Vulkan filters")
    parser.add_argument("--output", type=Path, help="Raw JSON file (default: stdout)")
    args = parser.parse_args(argv)
    try:
        result = benchmark(
            args.side,
            args.steps,
            args.reps,
            threads=resolve_threads(args.threads),
            vulkan=args.vulkan,
        )
    except ImportError as exc:
        extras = "jit,compare,vulkan" if args.vulkan else "jit,compare"
        parser.error(f"{exc}. Install vega-compute[{extras}]")
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    raw = json.dumps(result, indent=2, allow_nan=False)
    if args.output is None:
        print(raw)
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(raw + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
