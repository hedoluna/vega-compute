"""Prototype: the package's GPU filter with persistent mapped staging buffers.

Runs on the package code that preceded them. ``python benchmarks/stencil_mapped.py out.json``
compares it with the current GPU path, the CPU kernel and OpenCV, alternating
the cases. The shader is the package one; only the copies differ.
"""

import json
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import wgpu
from stencil_gpu_ab import previous_stencil_gpu
from wgpu import BufferUsage as U

from vega_compute.gpu import device
from vega_compute.stencil import fused_stencil

_params_bytes = previous_stencil_gpu()._params_bytes
_Workspace = previous_stencil_gpu()._Workspace
OFFSETS = np.array([(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)], np.int64)
WEIGHTS = np.full(9, 1 / 9, np.float32)


class Mapped:
    """One submit for upload copy, passes and download copy."""

    def __init__(self, workspace):
        self.w, self.d = workspace, workspace.d
        self.size = workspace.height * workspace.width * 4
        self.up = self.d.create_buffer(size=self.size, usage=U.MAP_WRITE | U.COPY_SRC)
        self.down = self.d.create_buffer(size=self.size, usage=U.MAP_READ | U.COPY_DST)

    def __call__(self, grid, steps):
        w = self.w
        self.up.map_sync(wgpu.MapMode.WRITE)
        self.up.write_mapped(grid)
        self.up.unmap()
        enc = self.d.create_command_encoder()
        enc.copy_buffer_to_buffer(self.up, 0, w.buffers[0], 0, self.size)
        cp = enc.begin_compute_pass()
        cp.set_pipeline(w.pipe)
        for i in range(steps):
            cp.set_bind_group(0, w.bindings[i % 2])
            cp.dispatch_workgroups(*w.groups)
        cp.end()
        enc.copy_buffer_to_buffer(w.buffers[steps % 2], 0, self.down, 0, self.size)
        self.d.queue.submit([enc.finish()])
        self.down.map_sync(wgpu.MapMode.READ)
        data = self.down.read_mapped(copy=False)
        out = np.frombuffer(data, np.float32).copy()
        del data
        self.down.unmap()
        return out.reshape(w.height, w.width)


def opencv(grid, steps):
    kernel = WEIGHTS.reshape(3, 3)
    out = [np.empty_like(grid), np.empty_like(grid)]
    for i in range(steps):
        grid = cv2.filter2D(
            grid, -1, kernel, dst=out[i % 2], borderType=cv2.BORDER_REPLICATE
        )
    return grid


def measure(side, steps, rng):
    grids = [rng.random((side, side), np.float32) for _ in range(2)]
    grid = grids[0]
    params = _params_bytes(OFFSETS, WEIGHTS, side, side)
    workspace = _Workspace(device(), grid.shape, params)
    mapped = Mapped(workspace)
    for g in grids + grids:  # changing inputs: stale buffers would show
        expected = workspace.upload_once(steps, g)
        if not np.array_equal(mapped(g, steps), expected):
            raise RuntimeError(f"Mapped copies differ at {side}, {steps}")
    cases = {
        "gpu_queue_copies": lambda: workspace.upload_once(steps, grid),
        "gpu_mapped_copies": lambda: mapped(grid, steps),
        "cpu": lambda: fused_stencil(grid, OFFSETS, WEIGHTS, steps=steps),
        "opencv": lambda: opencv(grid, steps),
    }
    names = list(cases)
    for name in names:
        cases[name]()
        cases[name]()
    samples = {name: [] for name in names}
    for i in range(11):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            start = time.perf_counter()
            cases[name]()
            samples[name].append((time.perf_counter() - start) * 1000)
    median = {k: round(st.median(v), 2) for k, v in samples.items()}
    print(side, steps, median, flush=True)
    return {"side": side, "steps": steps, "ms": samples}


if __name__ == "__main__":
    generator = np.random.default_rng(0)
    rows = [
        measure(side, steps, generator)
        for side in (512, 1024, 2048, 4096, 8192)
        for steps in (1, 4, 16)
    ]
    Path(sys.argv[1]).write_text(json.dumps(rows))
