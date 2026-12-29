"""Optionally let the GPU tests run on a software Vulkan adapter (CI)."""

import os
from functools import lru_cache

from vega_compute import gpu


@lru_cache(maxsize=1)
def _software_adapter():
    import wgpu

    for adapter in wgpu.gpu.enumerate_adapters_sync():
        if adapter.info["backend_type"] == "Vulkan":
            return adapter
    raise RuntimeError("No Vulkan adapter available")


# The library itself only accepts hardware adapters; this is for tests alone.
if os.environ.get("VEGA_TEST_SOFTWARE_GPU") == "1":
    gpu.adapter = _software_adapter
