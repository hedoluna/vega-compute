"""Public fused 1D chain: the flagship result as an API.

The chain performs ``steps`` dependent updates in one compiled pass, so its
cost is flat in steps (one memory pass): at 8M elements 5.4–5.8 ms from 1 to
16 dependent updates on the reference machine. Below ~1M elements the compiled
serial kernel wins, so the automatic path is serial there. Without an explicit
count the calibrated policy applies (``vega_compute.policy``, written by
``python -m vega_compute.calibrate``); explicit counts keep the strict
validation. The Numba pool is restored even on error.
"""

import numpy as np

SERIAL_THRESHOLD = 1048576


def thread_limit() -> int:
    from .threads import thread_limit

    return thread_limit()


def resolve_threads(threads=None) -> int:
    """Calibrated policy (``chain_1d``) when automatic, strict validation otherwise."""
    from .threads import thread_limit

    limit = thread_limit()
    if threads is None:
        from .policy import threads_for

        return min(threads_for("chain_1d"), limit)
    if type(threads) is not int or not 1 <= threads <= limit:
        raise ValueError(f"Specify a number of threads between 1 and {limit}")
    return threads


def fused_chain(
    x: np.ndarray, y: np.ndarray, steps: int, *, threads=None
) -> np.ndarray:
    """Full application chain: allocation included, pool restored.

    Automatic (``threads=None``): exact confirmed count, otherwise serial
    below ``SERIAL_THRESHOLD`` and the calibrated policy above.
    An explicit count always selects the parallel kernel, whatever the size.
    """
    import numba as nb

    from .cpu_fusion import run

    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)
    if threads is None:
        from .profiles import cpu_threads

        threads = cpu_threads("chain", x.shape, steps)
        if threads == 0 or (threads is None and x.size < SERIAL_THRESHOLD):
            return run(x, y, steps, parallel=False)
    count = resolve_threads(threads)
    original = nb.get_num_threads()
    nb.set_num_threads(count)
    try:
        return run(x, y, steps, parallel=True)
    finally:
        nb.set_num_threads(original)
