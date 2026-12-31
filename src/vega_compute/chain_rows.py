"""Source of the compiled SAXPY recurrence, one block of elements at a time."""

import numpy as np

from .direct_store import copy_row, fence

BLOCK = 4096  # elements: input, offsets and output of a block stay in cache


def build(compiler, steps, outer):
    """Compile for one number of steps; the direct-write helpers stay global.

    Capturing them here would change Numba's disk cache key in every process.
    """

    # Include the iteration strategy in the on-disk cache key.
    @compiler
    def fused(x, y, direct=False):
        out = np.empty_like(x)
        factor = np.float32(1.25)
        for block in outer((x.size + BLOCK - 1) // BLOCK):
            start = np.int64(block) * BLOCK
            stop = min(start + BLOCK, x.size)
            source, offsets = x[start:stop], y[start:stop]
            finished = np.empty(stop - start if direct else 0, np.float32)
            target = finished if direct else out[start:stop]
            for i in range(target.shape[0]):
                value = source[i]
                offset = offsets[i]
                for _ in range(steps):
                    value = factor * value + offset
                target[i] = value
            if direct:
                copy_row(out[start:stop], finished)
                fence()
        return out

    return fused
