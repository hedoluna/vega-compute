"""Generalized 2D stencil: weighted offsets with edge replication.

The most common NumPy pattern after element-wise chains: every output element
is a weighted sum of neighbor samples, with offsets clamped at the borders
(``np.pad(mode="edge")`` semantics). One compiled parallel pass, the same
contract as ``fused_slope``: allocation included, the calibrated ``stencil_2d``
policy when automatic, strict validation for explicit counts, pool restored.
The slope kernel stays a separate family — its borders use one-sided
differences, not replicated samples.
"""

from functools import cache
from importlib.util import find_spec

import numpy as np

from .chain import validate_steps
from .slope import _run_stencil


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


def stencil(
    grid,
    offsets,
    weights,
    *,
    steps: int = 1,
    backend: str = "auto",
    threads: int | None = None,
) -> np.ndarray:
    """Apply a replicated-edge FP32 filter, returning the final host grid.

    Auto prefers the compiled CPU when installed. Vulkan is explicit and
    transfers the grid only once in each direction, regardless of pass count.
    """
    validate_steps(steps)
    if backend == "auto":
        backend = "cpu" if find_spec("numba") is not None else "numpy"
    if backend == "cpu":
        return fused_stencil(grid, offsets, weights, steps=steps, threads=threads)
    if threads is not None:
        raise ValueError("threads requires the compiled CPU backend")
    if backend == "numpy":
        return numpy_stencil(grid, offsets, weights, steps=steps)
    if backend == "vulkan":
        from .stencil_gpu import from_host

        offsets, weights = validate_offsets(offsets, weights)
        return from_host(_grid(grid), offsets, weights, steps)
    raise ValueError("backend must be auto, numpy, cpu or vulkan")


def fused_stencil(
    grid: np.ndarray,
    offsets: np.ndarray,
    weights: np.ndarray,
    *,
    steps: int = 1,
    threads=None,
) -> np.ndarray:
    """Apply successive CPU passes with at most two output grids."""
    validate_steps(steps)
    offsets, weights = validate_offsets(offsets, weights)
    return _run_stencil(
        _stencil_kernel(), _grid(grid), threads, offsets, weights, steps=steps
    )


@cache
def _stencil_kernel():
    from numba import njit, prange

    @njit(parallel=True, fastmath=False, cache=True)
    def kernel(grid, out, offsets, weights):
        height, width = grid.shape
        for i in prange(height):
            for j in range(width):
                acc = np.float32(0.0)
                for k in range(offsets.shape[0]):
                    row = min(max(np.int64(i) + offsets[k, 0], 0), height - 1)
                    col = min(max(j + offsets[k, 1], 0), width - 1)
                    acc += weights[k] * grid[row, col]
                out[i, j] = acc

    return kernel
