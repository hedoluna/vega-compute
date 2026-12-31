"""New output grids in memory left over from earlier results.

The system hands out large blocks page by page, on first write, and takes them
back when the array is freed. For one pass over a medium grid that costs more
than the computation, most of all on Windows. Here a freed block is kept for
the next grid of the same size.

A block returns only when no array, view or buffer refers to it: every one of
them keeps its ``_Lease`` alive, because NumPy stores the lease as their base.
"""

from collections import deque
from math import prod

import numpy as np

# Below, the C library already uses freed memory again; above, too much to hold.
MIN_BYTES = 512 << 10
MAX_BYTES = 64 << 20
# A chain of filter passes needs a result and a scratch grid.
KEPT = 2

# Appending and popping are atomic, so a lease may end inside any other call.
_free: deque[np.ndarray] = deque(maxlen=KEPT)


class _Lease:
    def __init__(self, memory):
        self._memory = memory
        self.__array_interface__ = memory.__array_interface__

    def __del__(self, free=_free):
        free.append(self._memory)


def _take(count):
    for _ in range(len(_free)):
        try:
            memory = _free.pop()
        except IndexError:  # another thread took it
            break
        if memory.size == count:
            return memory
        _free.appendleft(memory)
    return np.empty(count, np.float32)


def empty(shape):
    """Uninitialized FP32 array, like ``np.empty``, that does not own its data."""
    count = prod(shape)
    if not MIN_BYTES <= 4 * count <= MAX_BYTES:
        return np.empty(shape, np.float32)
    return np.asarray(_Lease(_take(count))).reshape(shape)


def held_bytes() -> int:
    return sum(memory.nbytes for memory in tuple(_free))


def clear() -> None:
    _free.clear()
