"""Let CI run the GPU tests on a software Vulkan adapter such as lavapipe.

The library only accepts hardware adapters. With this directory on PYTHONPATH,
every Python process of the test run, child processes included, also accepts a
software one. For tests alone; never part of the package.
"""

from functools import lru_cache

from vega_compute import gpu


@lru_cache(maxsize=1)
def adapter():
    import wgpu

    for candidate in wgpu.gpu.enumerate_adapters_sync():
        if candidate.info["backend_type"] == "Vulkan":
            return candidate
    raise RuntimeError("No Vulkan adapter available")


gpu.adapter = adapter
