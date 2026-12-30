"""Slope of a synthetic terrain model. Needs the jit extra."""

import numpy as np

from vega_compute import fused_slope

y, x = np.mgrid[0:512, 0:512]
terrain = (100 * np.sin(x / 60) * np.cos(y / 45)).astype(np.float32)

slope = fused_slope(terrain, 10.0)  # second argument: cell size
print(f"slope {slope.shape}: min {slope.min():.2f}, max {slope.max():.2f}")
