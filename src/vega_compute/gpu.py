"""Backend Vulkan con un solo set di buffer riutilizzabili."""

import struct
from functools import lru_cache
from typing import cast

import numpy as np

from .kernel import build_matmul_wgsl


@lru_cache(maxsize=1)
def adapter():
    import wgpu

    for a in wgpu.gpu.enumerate_adapters_sync():
        info = a.info
        if info["backend_type"] == "Vulkan" and info["adapter_type"] in (
            "IntegratedGPU",
            "DiscreteGPU",
        ):
            return a
    raise RuntimeError("Nessuna GPU Vulkan disponibile")


@lru_cache(maxsize=1)
def device():
    return adapter().request_device_sync()


@lru_cache(maxsize=2)
def pipeline(tile):
    d = device()
    shader = d.create_shader_module(
        code=build_matmul_wgsl(tile, tile, 16, True, True, False)
    )
    return d.create_compute_pipeline(
        layout="auto", compute={"module": shader, "entry_point": "main"}
    )


@lru_cache(maxsize=1)
def buffers(n):
    from wgpu import BufferUsage as U

    d = device()
    return tuple(
        d.create_buffer(size=n * n * 4, usage=U.STORAGE | flag)
        for flag in (U.COPY_DST | U.COPY_SRC, U.COPY_DST, U.COPY_SRC)
    )


@lru_cache(maxsize=2)
def groups(n, tile, bufs):
    from wgpu import BufferUsage as U

    d = device()
    result = []
    for row in range(0, n, 512):
        params = d.create_buffer_with_data(
            data=struct.pack("<4I", n, row, 0, 0), usage=U.UNIFORM
        )
        bg = d.create_bind_group(
            layout=pipeline(tile).get_bind_group_layout(0),
            entries=[
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                for i, b in enumerate((*bufs, params))
            ],
        )
        result.append((bg, min(512, n - row)))
    return result


def run(a, b, tile, steps):
    n = len(a)
    d = device()
    bufs = buffers(n)
    for buf, data in zip(bufs[:2], (a, b), strict=True):
        d.queue.write_buffer(buf, 0, data)
    block = 16 * tile
    for _ in range(steps):
        for bg, rows in groups(n, tile, bufs):
            enc = d.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipeline(tile))
            cp.set_bind_group(0, bg)
            cp.dispatch_workgroups(n // block, rows // block, 1)
            cp.end()
            d.queue.submit([enc.finish()])
        bufs = (bufs[2], bufs[1], bufs[0])
    return (
        np.frombuffer(cast(memoryview, d.queue.read_buffer(bufs[0])), dtype=np.float32)
        .reshape(n, n)
        .copy()
    )
