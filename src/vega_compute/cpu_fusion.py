"""Ricorrenza SAXPY compilata su CPU, specializzata per numero di passi."""

from functools import lru_cache

import numpy as np

from .chain import validate_steps


@lru_cache(maxsize=64)
def _kernel(steps: int, parallel: bool, persistent: bool):
    try:
        from numba import njit, prange
    except ImportError as exc:
        raise ImportError(
            "Installare vega-compute[jit] per il confronto CPU compilato"
        ) from exc

    # Include la strategia di iterazione nella chiave della cache su disco.
    outer = prange if parallel else range

    @njit(parallel=parallel, fastmath=False, cache=persistent)
    def fused(x, y):
        out = np.empty_like(x)
        factor = np.float32(1.25)
        for i in outer(x.size):
            value = x[i]
            offset = y[i]
            for _ in range(steps):
                value = factor * value + offset
            out[i] = value
        return out

    return fused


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
        raise ValueError("Massimo 16 passi")
    if (
        x.shape != y.shape
        or x.size == 0
        or any(
            v.ndim != 1 or v.dtype != np.float32 or not v.flags.c_contiguous
            for v in (x, y)
        )
    ):
        raise ValueError("Servono vettori FP32 contigui di pari lunghezza")
    return _kernel(steps, parallel, persistent)(x, y)


def cache_counts(steps: int, *, parallel: bool):
    stats = _kernel(steps, parallel, True).stats
    return {
        "hits": sum(stats.cache_hits.values()),
        "misses": sum(stats.cache_misses.values()),
    }
