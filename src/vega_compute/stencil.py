"""Generalized 2D stencil: weighted offsets with edge replication.

The most common NumPy pattern after element-wise chains: every output element
is a weighted sum of neighbor samples, with offsets clamped at the borders
(``np.pad(mode="edge")`` semantics). One compiled parallel pass, the same
contract as ``fused_slope``: allocation included, the calibrated ``stencil_2d``
policy when automatic, strict validation for explicit counts, pool restored.
The slope kernel stays a separate family — its borders use one-sided
differences, not replicated samples.
"""

import warnings
from functools import cache, partial
from importlib.util import find_spec

import numpy as np

from .chain import validate_steps
from .slope import _run_passes, check_output, resolve_threads


def _grid(grid):
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    if grid.ndim != 2 or min(grid.shape) < 1:
        raise ValueError("Non-empty 2D grids are required")
    return grid


def validate_offsets(
    offsets: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous int64 (K, 2) offsets and float32 (K,) weights."""
    offsets = np.asarray(offsets)
    weights = np.asarray(weights, dtype=np.float32)
    if offsets.dtype.kind not in "iu":
        raise ValueError("Offsets must be integer row/column pairs")
    if (
        offsets.ndim != 2
        or offsets.shape[1] != 2
        or weights.ndim != 1
        or offsets.shape[0] != weights.shape[0]
        or offsets.shape[0] == 0
    ):
        raise ValueError(
            "(K, 2) int offsets and matching non-empty float weights are required"
        )
    if np.any(offsets > 2147483647) or np.any(offsets < -2147483648):
        raise ValueError("Offsets must fit signed 32-bit coordinates")
    return np.ascontiguousarray(offsets, dtype=np.int64), np.ascontiguousarray(weights)


def numpy_stencil(
    grid: np.ndarray, offsets: np.ndarray, weights: np.ndarray, *, steps: int = 1
) -> np.ndarray:
    """Vectorized reference: clamped shifted views, the kernel's exact semantics."""
    validate_steps(steps)
    offsets, weights = validate_offsets(offsets, weights)
    grid = _grid(grid)
    height, width = grid.shape
    # Bound padding by the grid size even for far-away taps.
    shifts = np.clip(offsets, (1 - height, 1 - width), (height - 1, width - 1))
    top, left = np.maximum(0, -shifts.min(axis=0))
    bottom, right = np.maximum(0, shifts.max(axis=0))
    for _ in range(steps):
        padded = np.pad(grid, ((top, bottom), (left, right)), mode="edge")
        grid = np.zeros_like(grid)
        for (row, col), weight in zip(shifts, weights, strict=True):
            i, j = top + row, left + col
            grid += weight * padded[i : i + height, j : j + width]
    return grid


def _choice(shape, offsets, weights, steps, threads):
    from .profiles import lookup

    if find_spec("numba") is None:
        if threads is not None:
            raise ValueError("threads requires the compiled CPU backend (extra: jit)")
        return "numpy", None, "Numba is not installed"
    if threads is not None:
        return "cpu", resolve_threads(threads), "Explicit thread count selects CPU"
    entry, reason = lookup("stencil", shape, steps, offsets, weights)
    if entry is None:
        return "cpu", resolve_threads(), reason
    if entry["vulkan"]:
        from .stencil_gpu import warm

        if entry["cold"] or warm(shape, offsets, weights, steps):
            return "vulkan", entry["threads"], reason
        reason = "Confirmed only with a warm Vulkan workspace; CPU until primed"
    return "cpu", entry["threads"], reason


def explain(
    grid, offsets, weights, *, steps: int = 1, threads: int | None = None
) -> dict:
    """Explain auto dispatch without running the filter or priming GPU buffers."""
    validate_steps(steps)
    offsets, weights = validate_offsets(offsets, weights)
    shape = np.shape(grid)
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Non-empty 2D grids are required")
    backend, count, reason = _choice(shape, offsets, weights, steps, threads)
    return {
        "backend": backend,
        "threads": count if backend == "cpu" else None,
        "shape": list(shape),
        "steps": steps,
        "taps": len(weights),
        "reason": reason,
    }


def _deliver(result, out):
    if out is None:
        return result
    np.copyto(out, result)
    return out


def stencil(
    grid,
    offsets,
    weights,
    *,
    steps: int = 1,
    backend: str = "auto",
    threads: int | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a replicated-edge FP32 filter, returning the final host grid.

    Auto needs a compatible confirmed profile to use Vulkan. A thread
    override forces CPU. Explicit Vulkan never silently falls back.
    ``out`` receives the result and is returned; only the NumPy backend needs
    an extra copy to fill it.
    """
    validate_steps(steps)
    grid = _grid(grid)
    check_output(out, grid)
    if backend == "auto":
        offsets, weights = validate_offsets(offsets, weights)
        backend, threads, _ = _choice(grid.shape, offsets, weights, steps, threads)
        if backend == "vulkan":
            from .stencil_gpu import from_host

            try:
                return from_host(grid, offsets, weights, steps, out)
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                warnings.warn(
                    f"Vulkan unavailable; using CPU: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                backend = "cpu"
        if backend == "cpu":
            return _run_cpu(grid, offsets, weights, steps, threads, out)
    if backend == "cpu":
        return fused_stencil(
            grid, offsets, weights, steps=steps, threads=threads, out=out
        )
    if threads is not None:
        raise ValueError("threads requires the compiled CPU backend")
    if backend == "numpy":
        return _deliver(numpy_stencil(grid, offsets, weights, steps=steps), out)
    if backend == "vulkan":
        from .stencil_gpu import from_host

        offsets, weights = validate_offsets(offsets, weights)
        return from_host(grid, offsets, weights, steps, out)
    raise ValueError("backend must be auto, numpy, cpu or vulkan")


def fused_stencil(
    grid: np.ndarray,
    offsets: np.ndarray,
    weights: np.ndarray,
    *,
    steps: int = 1,
    threads=None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply successive CPU passes with at most two output grids.

    ``out`` receives the result and is returned, as in ``fused_slope``.
    """
    validate_steps(steps)
    offsets, weights = validate_offsets(offsets, weights)
    grid = _grid(grid)
    if threads is None:
        from .profiles import cpu_threads

        threads = cpu_threads("stencil", grid.shape, steps, offsets, weights)
    return _run_cpu(grid, offsets, weights, steps, threads, out)


def _run_cpu(grid, offsets, weights, steps, threads, out):
    """Tiles in cache, or the plain kernel where they cannot help."""
    from . import stencil_rows

    radius = int(np.abs(offsets).max())
    if not stencil_rows.useful(radius, steps, grid.nbytes):
        passes = [partial(_stencil_kernel(), offsets=offsets, weights=weights)] * steps
        return _run_passes(passes, grid, threads, out)
    count = resolve_threads(threads)
    passes = [
        partial(
            stencil_rows.sweep,
            offsets=offsets,
            weights=weights,
            radius=radius,
            depth=depth,
            threads=count,
        )
        for depth in stencil_rows.depths(steps, radius)
    ]
    return _run_passes(passes, grid, count, out)


@cache
def _stencil_kernel():
    from numba import njit, prange

    @njit(parallel=True, fastmath=False, cache=True)
    def kernel(grid, out, offsets, weights):
        height, width = grid.shape
        for i in prange(height):
            target = out[i]
            target[:] = 0.0
            # One tap over the whole row, in tap order: the same FP32 sums as a
            # per-element loop, but with an inner loop that can be vectorized.
            for k in range(offsets.shape[0]):
                row = min(max(np.int64(i) + offsets[k, 0], 0), height - 1)
                source = grid[row]
                shift = offsets[k, 1]
                weight = weights[k]
                # Columns [left, right) read inside the row; the rest clamp.
                left = min(max(-shift, 0), width)
                right = max(min(width - shift, width), left)
                for j in range(left):
                    target[j] += weight * source[0]
                inner = target[left:right]
                shifted = source[left + shift : right + shift]
                for j in range(inner.shape[0]):
                    inner[j] += weight * shifted[j]
                for j in range(right, width):
                    target[j] += weight * source[width - 1]

    return kernel
