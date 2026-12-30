"""Apply a 3x3 box filter eight times. Needs the jit extra.

The GPU part runs only with the vulkan extra and a suitable adapter. Times are
single runs after a warm-up: use `python -m vega_compute report` to decide.
"""

from time import perf_counter

import numpy as np

from vega_compute import stencil

grid = np.random.default_rng(42).random((1024, 1024), dtype=np.float32)
offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
weights = np.full(9, 1 / 9, dtype=np.float32)


def run(backend):
    stencil(grid, offsets, weights, steps=8, backend=backend)  # warm-up
    start = perf_counter()
    out = stencil(grid, offsets, weights, steps=8, backend=backend)
    print(f"{backend}: {(perf_counter() - start) * 1000:.1f} ms")
    return out


expected = run("numpy")
np.testing.assert_allclose(run("cpu"), expected, rtol=1e-5, atol=1e-6)
try:
    on_gpu = run("vulkan")
except Exception as error:  # noqa: BLE001 - no wgpu, no adapter, or a driver problem
    print(f"vulkan: skipped ({error})")
else:
    np.testing.assert_allclose(on_gpu, expected, rtol=1e-5, atol=1e-6)
print("every backend that ran matches NumPy")
