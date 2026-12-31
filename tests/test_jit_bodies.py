"""Run the Python source of the compiled kernels against their references.

Coverage cannot see compiled code, so these execute ``py_func`` as well: the
same statements, interpreted.
"""

import numpy as np
import pytest

from vega_compute import chain, cpu_fusion
from vega_compute.calibrate import numpy_slope
from vega_compute.slope import _slope_kernel
from vega_compute.stencil import _stencil_kernel, numpy_stencil

pytest.importorskip("numba")


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (6, 5)])
def test_stencil_source_matches_numpy(shape):
    rng = np.random.default_rng(3)
    grid = rng.standard_normal(shape, dtype=np.float32)
    offsets = np.array([[0, 0], [-1, 2], [1, -9], [4, 1]], dtype=np.int64)
    weights = rng.standard_normal(4, dtype=np.float32)
    out = np.empty_like(grid)
    _stencil_kernel().py_func(grid, out, offsets, weights)
    np.testing.assert_array_equal(out, numpy_stencil(grid, offsets, weights))


@pytest.mark.parametrize("shape", [(2, 2), (5, 8)])
def test_slope_source_matches_numpy(shape):
    dem = np.random.default_rng(4).random(shape, dtype=np.float32) * 10
    out = np.empty_like(dem)
    _slope_kernel().py_func(dem, out, np.float32(2))
    np.testing.assert_allclose(out, numpy_slope(dem, np.float32(2)), rtol=1e-6)


@pytest.mark.parametrize("parallel", [False, True])
def test_chain_source_matches_numpy(parallel):
    rng = np.random.default_rng(5)
    x, y = (rng.standard_normal(33, dtype=np.float32) for _ in range(2))
    kernel = cpu_fusion._kernel(3, parallel, False)
    result = kernel.py_func(x, y, np.empty_like(x))
    np.testing.assert_allclose(result, chain.cpu(x, y, 3), rtol=1e-6)


def test_missing_numba_names_the_extra(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "numba", None)
    cpu_fusion._kernel.cache_clear()
    with pytest.raises(ImportError, match=r"\[jit\]"):
        cpu_fusion._kernel(1, False, False)
    cpu_fusion._kernel.cache_clear()
