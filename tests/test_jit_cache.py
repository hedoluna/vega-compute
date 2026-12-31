import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_persistent_cache_separates_modes_and_depths(tmp_path):
    pytest.importorskip("numba")
    code = """
import sys
import numpy as np
from vega_compute import cpu_fusion as jit
from vega_compute.chain import cpu
x=np.arange(257,dtype="f")
y=x[::-1].copy()
cached=int(sys.argv[1])
cases=[(2,False),(2,True),(3,True)]
for k,parallel in (cases[::-1] if cached else cases):
    result=jit.run(x,y,k,parallel=parallel,persistent=True)
    np.testing.assert_array_equal(result,cpu(x,y,k))
    stats=jit.cache_counts(k,parallel=parallel)
    assert stats=={"hits":cached,"misses":1-cached},(k,parallel,stats)
"""
    for cached in (0, 1):
        subprocess.run(
            [sys.executable, "-c", code, str(cached)],
            cwd=Path(__file__).resolve().parents[1] / "src",
            env={
                **os.environ,
                "NUMBA_CACHE_DIR": str(tmp_path),
                "NUMBA_NUM_THREADS": "2",
            },
            check=True,
        )


def test_new_processes_reuse_the_slope_and_filter_kernels(tmp_path):
    """Functions captured in a closure would silently defeat Numba's cache."""
    pytest.importorskip("numba")
    code = """
import sys
import numpy as np
from vega_compute import fused_slope, fused_stencil, stencil_rows
from vega_compute.slope import _slope_kernel
grid=np.ones((9,9),dtype="f")
fused_slope(grid,1.0)
fused_stencil(grid,[(0,0),(0,1)],[0.5,0.5],steps=2)
for kernel in (_slope_kernel(),stencil_rows.kernel):
    hits=sum(kernel.stats.cache_hits.values())
    assert hits==int(sys.argv[1]),(kernel,kernel.stats)
"""
    for cached in (0, 1):
        subprocess.run(
            [sys.executable, "-c", code, str(cached)],
            cwd=Path(__file__).resolve().parents[1] / "src",
            env={**os.environ, "NUMBA_CACHE_DIR": str(tmp_path)},
            check=True,
        )
