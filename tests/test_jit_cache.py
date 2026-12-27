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
