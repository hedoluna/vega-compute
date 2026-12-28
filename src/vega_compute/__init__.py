"""NumPy-first compute kernels with measured CPU/GPU and thread policies."""

from . import compute as compute
from .fused_chain import fused_chain
from .slope import fused_slope
from .stencil import fused_stencil, stencil

__all__ = ["compute", "fused_chain", "fused_slope", "fused_stencil", "stencil"]
