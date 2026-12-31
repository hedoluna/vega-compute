"""NumPy-first compute kernels with measured CPU/GPU and thread policies."""

from . import compute as compute
from .benchmark import benchmark
from .bootstrap import bootstrap_indices
from .fused_chain import fused_chain
from .slope import fused_slope
from .stencil import explain, fused_stencil, stencil

__all__ = [
    "benchmark",
    "bootstrap_indices",
    "compute",
    "explain",
    "fused_chain",
    "fused_slope",
    "fused_stencil",
    "stencil",
]
