"""Compare your own function against a reference. Needs only NumPy.

Replace the two functions with yours. Results are checked for equality within a
tolerance, so a fast but wrong candidate does not pass.
"""

import numpy as np

from vega_compute import benchmark


def reference(x):
    return x * x + 1


def candidate(x):
    out = np.square(x)
    out += 1
    return out


x = np.random.default_rng(42).random(1_000_000, dtype=np.float32)
result = benchmark(
    {"numpy": reference, "candidate": candidate},
    args=(x,),
    reference="numpy",
    repetitions=12,
    workload_id="square-plus-one-f32-1m-v1",
)
print(result.summary())
