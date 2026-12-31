"""Stationary block bootstrap: resampled positions of a time series.

Blocks of random length keep neighbouring values together, so the resampled
paths keep short-range dependence (Politis and Romano, 1994). The compiled loop
draws from the caller's NumPy generator in the same order as the plain loop:
same seed, same indices.
"""

from functools import lru_cache
from numbers import Integral

import numpy as np


def _draw(source, restart, out, flags, rng):
    paths, horizon = out.shape
    for path in range(paths):
        index = rng.integers(0, source)
        for i in range(horizon):
            flags[i] = rng.random() < restart
        for i in range(horizon):
            if flags[i]:
                index = rng.integers(0, source)
            out[path, i] = index
            index += 1
            if index == source:
                index = 0


@lru_cache(maxsize=1)
def _kernel():
    from numba import njit

    return njit(cache=True, nogil=True)(_draw)


def bootstrap_indices(source_len, horizon, paths, mean_block, rng):
    """Positions to read from a series, as an int64 array (paths, horizon).

    ``series[bootstrap_indices(len(series), horizon, paths, mean_block, rng)]``
    gives the resampled paths. Block lengths are geometric with mean
    ``mean_block``, and blocks wrap around the end of the series; a mean of 1
    draws every position independently. ``rng`` is a ``numpy.random.Generator``,
    advanced by the call.

    Other Python threads can run during the call. Give each its own generator:
    the compiled loop does not take NumPy's lock on ``rng``.
    """
    for size in (source_len, horizon, paths):
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
            raise ValueError("source_len, horizon and paths must be positive integers")
    if not (np.isfinite(mean_block) and mean_block >= 1):
        raise ValueError("mean_block must be finite and at least 1")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    shape = (int(paths), int(horizon))
    if mean_block == 1:
        return rng.integers(0, source_len, size=shape)
    out = np.empty(shape, np.int64)
    flags = np.empty(shape[1], np.bool_)
    _kernel()(int(source_len), 1 / float(mean_block), out, flags, rng)
    return out
