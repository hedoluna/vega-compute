"""Run from a clean environment installed with `pip install .`."""

import importlib.util

import numpy as np

from vega_compute import benchmark

OPTIONAL_MODULES = ("numba", "wgpu", "optuna", "scipy", "cv2")
assert all(importlib.util.find_spec(name) is None for name in OPTIONAL_MODULES)

values = np.arange(32, dtype=np.float32)
result = benchmark(
    {
        "reference": lambda array: array * array,
        "candidate": lambda array: np.square(array),
    },
    args=(values,),
    reference="reference",
    repetitions=8,
    workload_id="ci-square-f32-32-v1",
)
assert result.data["cases"]
