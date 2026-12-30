"""Matrix product. Needs only NumPy.

With backend="auto" the GPU is used only if you calibrated this size and it won.
"""

import numpy as np

from vega_compute import compute

rng = np.random.default_rng(42)
a = rng.random((512, 512), dtype=np.float32)
b = rng.random((512, 512), dtype=np.float32)

product = compute.matmul(a, b)
np.testing.assert_allclose(product, a @ b, rtol=1e-5)
print(f"{product.shape[0]}x{product.shape[1]} product matches NumPy")
