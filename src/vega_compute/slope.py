"""Fused slope chain: gradient → square → add → sqrt → arctan → degrees.

The same math as ``calculate_slope`` from an external application in a single
parallel pass, as validated on real DEMs (eighth increment): 16 threads is the
default policy for windows ≥ ~0.6M elements, with the count limited by the
available threads. The policy is separate from the computation:
``resolve_threads`` selects, ``fused_slope`` computes and restores the Numba
mask even on error. Numba imports stay in the paths that use the module.
"""

import numpy as np

from . import recycled

DEFAULT_THREADS = 16


def thread_limit() -> int:
    from numba.core import config

    # Numba populates configuration values dynamically.
    return int(vars(config)["NUMBA_NUM_THREADS"])


def resolve_threads(threads=None) -> int:
    """Thread policy, validated against the limit.

    Without an explicit count the calibrated policy applies when a policy file
    exists (``vega_compute.policy``), otherwise the 16-thread default; the
    automatic value is clamped to the limit. Explicit counts outside the
    limits are refused instead of clamped.
    """
    from .threads import thread_limit

    limit = thread_limit()
    if threads is None:
        from .policy import threads_for

        return min(threads_for("stencil_2d"), limit)
    if type(threads) is not int or not 1 <= threads <= limit:
        raise ValueError(f"Specify a number of threads between 1 and {limit}")
    return threads


def _arctan_degrees(x):
    """Arctangent in degrees of a non-negative FP32 value, within 2 ULP.

    Cephes ``atanf`` as selections and one division. The library call it
    replaces ran one element at a time and dominated the kernel.
    """
    f = np.float32
    high, mid = x > f(2.41421356237), x > f(0.41421356237)
    num = f(-1) if high else (x - f(1) if mid else x)
    den = x if high else (x + f(1) if mid else f(1))
    base = f(90) if high else (f(45) if mid else f(0))  # exact in degrees
    t = num / den
    z = t * t
    p = (f(8.05374449538e-2) * z + f(-1.38776856032e-1)) * z
    p = (p + f(1.99777106478e-1)) * z + f(-3.33329491539e-1)
    return base + (p * z * t + t) * f(180 / np.pi)


def _slope_kernel():
    from .slope_rows import kernel

    return kernel


def check_output(out, grid):
    """Refuse a caller's output grid that would need a copy or alias the input."""
    if out is None:
        return
    if (
        not isinstance(out, np.ndarray)
        or out.dtype != np.float32
        or out.shape != grid.shape
        or not out.flags.c_contiguous
        or not out.flags.writeable
    ):
        raise ValueError(
            "out must be a writable contiguous FP32 array with the input's shape"
        )
    if np.may_share_memory(out, grid):
        raise ValueError("out must not share memory with the input")


def _run_passes(passes, grid, threads, out=None):
    """Run ``pass(source, target)`` calls in turn; the last one fills ``out``.

    The caller's input stays read-only and the pool is set once per chain.
    """
    import numba as nb

    count = resolve_threads(threads)
    check_output(out, grid)
    if out is None:
        out = recycled.empty(grid.shape)
    scratch = recycled.empty(grid.shape) if len(passes) > 1 else out
    source, target = grid, out if len(passes) % 2 else scratch
    original = nb.get_num_threads()
    nb.set_num_threads(count)
    try:
        for run in passes:
            run(source, target)
            source, target = target, scratch if target is out else out
        return out
    finally:
        nb.set_num_threads(original)


def _run_stencil(kernel, grid, threads, *args, steps=1, out=None):
    """The same kernel ``steps`` times, extra arguments after the two grids."""
    passes = [lambda source, target: kernel(source, target, *args)] * steps
    return _run_passes(passes, grid, threads, out)


def fused_slope(dem, cell_size, *, threads=None, out=None):
    """Nonlinear gradient stencil with one-sided differences at the edges.

    ``out`` receives the result and is returned; reusing it across calls saves
    the cost of a new grid. See ``check_output`` for what it must be.
    """
    grid = np.ascontiguousarray(dem, dtype=np.float32)
    if grid.ndim != 2 or min(grid.shape) < 2:
        raise ValueError("2D DEMs with at least 2 elements per side are required")
    if threads is None:
        from .profiles import cpu_threads

        threads = cpu_threads("slope", grid.shape, 1)
    from .direct_store import worthwhile

    size, direct = grid.dtype.type(cell_size), worthwhile(grid.nbytes)
    return _run_stencil(_slope_kernel(), grid, threads, size, direct, out=out)
