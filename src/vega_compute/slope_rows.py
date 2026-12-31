"""Compiled slope kernel, at module level so that Numba can cache it on disk.

A kernel that captures other compiled functions in a closure gets a new cache
key in every process and is compiled again each time.
"""

import numpy as np
from numba import njit, prange

from .direct_store import copy_row, fence
from .slope import _arctan_degrees

ROWS_PER_BLOCK = 16
arctan_degrees = njit(inline="always", error_model="numpy")(_arctan_degrees)


# NumPy division semantics: no ZeroDivisionError test per element.
@njit(parallel=True, fastmath=False, cache=True, error_model="numpy")
def kernel(dem, out, h, direct=False):
    n0, n1 = dem.shape
    twice = h + h  # stays FP32, unlike 2 * h
    # Single rows balance the threads best; blocks only save row buffers.
    size = ROWS_PER_BLOCK if direct else 1
    blocks = (n0 + size - 1) // size
    for block in prange(blocks):
        start = np.int64(block) * size
        finished = np.empty(n1 if direct else 0, np.float32)
        for i in range(start, min(start + size, n0)):
            above = max(i - 1, 0)
            below = min(i + 1, n0 - 1)
            dy = twice if below - above == 2 else h
            up, down, row = dem[above], dem[below], dem[i]
            line = finished if direct else out[i]
            for j, a, b in ((0, 0, 1), (n1 - 1, n1 - 2, n1 - 1)):
                gy = (down[j] - up[j]) / dy
                gx = (row[b] - row[a]) / h
                line[j] = arctan_degrees(np.sqrt(gx * gx + gy * gy))
            # Interior columns on slices: no per-element border tests.
            target = line[1 : n1 - 1]
            upper, lower = up[1 : n1 - 1], down[1 : n1 - 1]
            left, right = row[: n1 - 2], row[2:]
            for j in range(target.shape[0]):
                gy = (lower[j] - upper[j]) / dy
                gx = (right[j] - left[j]) / twice
                target[j] = arctan_degrees(np.sqrt(gx * gx + gy * gy))
            if direct:
                copy_row(out[i], finished)
        if direct:
            fence()
    return out
