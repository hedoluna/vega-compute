"""SAXPY recurrence compiled on the CPU, specialized by number of steps."""

from functools import lru_cache

import numpy as np

from . import recycled
from .chain import validate_steps


@lru_cache(maxsize=64)
def _kernel(steps: int, parallel: bool, persistent: bool):
    try:
        from numba import njit, prange
    except ImportError as exc:
        raise ImportError(
            "Install vega-compute[jit] for the compiled CPU comparison"
        ) from exc

    from .chain_rows import build

    return build(
        njit(parallel=parallel, fastmath=False, cache=persistent),
        steps,
        prange if parallel else range,
    )


def run(
    x: np.ndarray,
    y: np.ndarray,
    steps: int,
    *,
    parallel: bool,
    persistent: bool = False,
) -> np.ndarray:
    validate_steps(steps)
    if steps > 16:
        raise ValueError("Maximum 16 steps")
    if (
        x.shape != y.shape
        or x.size == 0
        or any(
            v.ndim != 1 or v.dtype != np.float32 or not v.flags.c_contiguous
            for v in (x, y)
        )
    ):
        raise ValueError("FP32 contiguous vectors of equal length are required")
    from .direct_store import worthwhile

    out = recycled.empty(x.shape)
    return _kernel(steps, parallel, persistent)(x, y, out, worthwhile(x.nbytes))


def cache_counts(steps: int, *, parallel: bool):
    stats = _kernel(steps, parallel, True).stats
    return {
        "hits": sum(stats.cache_hits.values()),
        "misses": sum(stats.cache_misses.values()),
    }
