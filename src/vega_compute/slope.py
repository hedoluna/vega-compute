"""Fused slope chain: gradient → square → add → sqrt → arctan → degrees.

The same math as ``calculate_slope`` from an external application in a single
parallel pass, as validated on real DEMs (eighth increment): 16 threads is the
default policy for windows ≥ ~0.6M elements, with the count limited by the
available threads. The policy is separate from the computation:
``resolve_threads`` selects, ``fused_slope`` computes and restores the Numba
mask even on error. Numba imports stay in the paths that use the module.
"""

import numpy as np

DEFAULT_THREADS = 16

_kernel = None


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
    global _kernel
    if _kernel is None:
        from numba import njit, prange

        arctan_degrees = njit(inline="always", error_model="numpy")(_arctan_degrees)

        # NumPy division semantics: no ZeroDivisionError test per element.
        @njit(parallel=True, fastmath=False, cache=True, error_model="numpy")
        def kernel(dem, out, h):
            n0, n1 = dem.shape
            twice = h + h  # stays FP32, unlike 2 * h
            for i in prange(n0):
                above = max(np.int64(i) - 1, 0)
                below = min(np.int64(i) + 1, n0 - 1)
                dy = twice if below - above == 2 else h
                up, down, row = dem[above], dem[below], dem[i]
                for j, a, b in ((0, 0, 1), (n1 - 1, n1 - 2, n1 - 1)):
                    gy = (down[j] - up[j]) / dy
                    gx = (row[b] - row[a]) / h
                    out[i, j] = arctan_degrees(np.sqrt(gx * gx + gy * gy))
                # Interior columns on slices: no per-element border tests.
                target = out[i, 1 : n1 - 1]
                upper, lower = up[1 : n1 - 1], down[1 : n1 - 1]
                left, right = row[: n1 - 2], row[2:]
                for j in range(target.shape[0]):
                    gy = (lower[j] - upper[j]) / dy
                    gx = (right[j] - left[j]) / twice
                    target[j] = arctan_degrees(np.sqrt(gx * gx + gy * gy))
            return out

        _kernel = kernel
    return _kernel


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


def _run_stencil(kernel, grid, threads, *args, steps=1, out=None):
    """Keep the caller's input read-only and set the pool once per chain."""
    import numba as nb

    count = resolve_threads(threads)
    check_output(out, grid)
    if out is None:
        out = np.empty_like(grid)
    scratch = np.empty_like(grid) if steps > 1 else out
    if steps % 2 == 0:  # the last pass must write to ``out``
        out, scratch = scratch, out
    original = nb.get_num_threads()
    nb.set_num_threads(count)
    try:
        kernel(grid, out, *args)
        for _ in range(1, steps):
            kernel(out, scratch, *args)
            out, scratch = scratch, out
        return out
    finally:
        nb.set_num_threads(original)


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
    return _run_stencil(
        _slope_kernel(), grid, threads, grid.dtype.type(cell_size), out=out
    )
