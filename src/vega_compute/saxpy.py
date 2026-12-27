"""Vulkan diagnostics for z = 1.25*x + y in FP32, in a dedicated process."""

import argparse
import json
import struct
from pathlib import Path
from typing import cast

import numpy as np

from . import compute, gpu
from .probe import measure

SHADER = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> z: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&z)) {
        z[id.x] = 1.25 * x[id.x] + y[id.x];
    }
}
"""


class Saxpy:
    def __init__(self, device, x, y, *, shader=SHADER):
        if (
            any(
                v.ndim != 1 or v.dtype != np.float32 or not v.flags.c_contiguous
                for v in (x, y)
            )
            or x.shape != y.shape
            or not 1 <= len(x) <= 65535 * 256
        ):
            raise ValueError(
                "FP32 contiguous vectors of equal length within dispatch limits are required"
            )
        from wgpu import BufferUsage as U

        self.d = device
        self.x, self.y = x, y
        self.groups = (len(x) + 255) // 256
        self.pipe = device.create_compute_pipeline(
            layout="auto",
            compute={
                "module": device.create_shader_module(code=shader),
                "entry_point": "main",
            },
        )
        self.inputs = [
            device.create_buffer_with_data(data=v, usage=U.STORAGE | U.COPY_DST)
            for v in (x, y)
        ]
        self.output = device.create_buffer(size=x.nbytes, usage=U.STORAGE | U.COPY_SRC)
        self.bind = self.binding(self.inputs[0], self.output)
        self.queries = None
        if "timestamp-query" in device.features:
            self.queries = device.create_query_set(type="timestamp", count=2)
            self.resolved = device.create_buffer(
                size=16, usage=U.QUERY_RESOLVE | U.COPY_SRC
            )

    def binding(self, src, dst):
        return self.d.create_bind_group(
            layout=self.pipe.get_bind_group_layout(0),
            entries=[
                {
                    "binding": i,
                    "resource": {"buffer": buf, "size": buf.size, "offset": 0},
                }
                for i, buf in enumerate([src, self.inputs[1], dst])
            ],
        )

    def dispatch(self, timed=False, *, bindings=None):
        enc = self.d.create_command_encoder()
        writes = (
            {
                "query_set": self.queries,
                "beginning_of_pass_write_index": 0,
                "end_of_pass_write_index": 1,
            }
            if timed
            else None
        )
        cp = enc.begin_compute_pass(timestamp_writes=writes)
        cp.set_pipeline(self.pipe)
        for bind in bindings or (self.bind,):
            cp.set_bind_group(0, bind)
            cp.dispatch_workgroups(self.groups)
        cp.end()
        if timed:
            enc.resolve_query_set(self.queries, 0, 2, self.resolved, 0)
        self.d.queue.submit([enc.finish()])

    def resident(self, *, copy=True):
        self.dispatch()
        return self.read(self.output, copy=copy)

    def read(self, buf, *, copy=True):
        raw = cast(memoryview, self.d.queue.read_buffer(buf))
        if copy:
            return np.frombuffer(raw, dtype=np.float32).copy()
        view = np.frombuffer(raw, dtype=np.float32)
        if not view.flags.writeable:
            raise RuntimeError("The backend does not return a writeable view")
        return view

    def full(self, *, copy=True):
        for buf, arr in zip(self.inputs, (self.x, self.y), strict=True):
            self.d.queue.write_buffer(buf, 0, arr)
        return self.resident(copy=copy)

    def ticks(self):
        if self.queries is None:
            return None
        self.dispatch(True)
        start, end = struct.unpack("<QQ", self.d.queue.read_buffer(self.resolved))
        return end - start if end > start else None


def benchmark(device, n, reps):
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))

    def cpu():
        return np.float32(1.25) * x + y

    job = Saxpy(device, x, y)
    result = measure(
        cpu(), {"cpu": cpu, "full": job.full, "resident": job.resident}, reps
    )
    job.ticks()
    return {**result, "gpu_pass_ns": [job.ticks() for _ in range(reps)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[256, 65536, 1048576, 8388608]
    )
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reps < 3 or min(args.sizes) < 1 or max(args.sizes) > 65535 * 256:
        parser.error("At least 3 reps and 1 to 16776960 elements are required")
    from wgpu.backends.wgpu_native.extras import set_instance_extras

    set_instance_extras(flags=("Default", "AutomaticTimestampNormalization"))
    adapter = gpu.adapter()
    flags = ["timestamp-query"] if "timestamp-query" in adapter.features else []
    device = adapter.request_device_sync(required_features=flags)
    info = compute.identity()
    info.pop("host")
    report = {
        "device": info,
        "timer": bool(flags),
        "reps": args.reps,
        "sizes": {n: benchmark(device, n, args.reps) for n in args.sizes},
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
