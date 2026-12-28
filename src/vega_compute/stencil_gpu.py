"""GPU 2D stencil passes and the dependent-steps crossover against the CPU.

A stencil pass reads the full previous output, so passes cannot be fused into
one dispatch: the depth dimension is sequential dispatches. ``resident`` keeps
the ping-pong buffers on the GPU across all passes and reads once; ``roundtrip``
uploads and reads back on every pass. ``upload_once`` starts from a host grid
and reads only the final result. The crossover answers the same question
as the 1D module on the 2D family: at which size and depth does the integrated
GPU beat the calibrated CPU?
"""

import argparse
import json
import platform
import struct
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock

import numpy as np

from .chain import validate_steps
from .stencil import fused_stencil, numpy_stencil, validate_offsets

MAX_OFFSETS = 16
WORKGROUP_SIDE = 16

SHADER = """
struct Tap {
    offset: vec2<i32>,
    weight: f32,
    _pad: f32,
};
struct Params {
    width: u32,
    height: u32,
    count: u32,
    _pad: u32,
    taps: array<Tap, 16>,
};
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) { return; }
    var acc: f32 = 0.0;
    for (var k = 0u; k < params.count; k = k + 1u) {
        let tap = params.taps[k];
        let sx = clamp(i32(id.x) + tap.offset.y, 0, i32(params.width) - 1);
        let sy = clamp(i32(id.y) + tap.offset.x, 0, i32(params.height) - 1);
        acc = acc + tap.weight * src[u32(sy) * params.width + u32(sx)];
    }
    dst[id.y * params.width + id.x] = acc;
}
"""


def _params_bytes(
    offsets: np.ndarray, weights: np.ndarray, width: int, height: int
) -> bytes:
    count = len(offsets)
    if not 1 <= count <= MAX_OFFSETS:
        raise ValueError(f"1 to {MAX_OFFSETS} offsets are supported on the GPU")
    data = bytearray(16 * (1 + MAX_OFFSETS))
    struct.pack_into("<IIII", data, 0, width, height, count, 0)
    # Clipping large offsets before addition avoids signed overflow in WGSL.
    shifts = np.clip(offsets, (1 - height, 1 - width), (height - 1, width - 1))
    for k, ((row, col), weight) in enumerate(zip(shifts, weights, strict=True), 1):
        struct.pack_into("<iif", data, 16 * k, row, col, weight)
    return bytes(data)


@lru_cache(maxsize=1)
def _pipeline(device):
    return device.create_compute_pipeline(
        layout="auto",
        compute={
            "module": device.create_shader_module(code=SHADER),
            "entry_point": "main",
        },
    )


class _Workspace:
    """Two device buffers; host input is never retained by the cache."""

    def __init__(self, device, shape, params):
        from wgpu import BufferUsage as U

        self.d = device
        self.height, self.width = shape
        size = self.height * self.width * 4
        if max(shape) > device.limits[
            "max-compute-workgroups-per-dimension"
        ] * WORKGROUP_SIDE or size > min(
            device.limits["max-buffer-size"],
            device.limits["max-storage-buffer-binding-size"],
        ):
            raise ValueError("Grid exceeds Vulkan buffer or dispatch limits")
        self.groups = (
            (self.width + WORKGROUP_SIDE - 1) // WORKGROUP_SIDE,
            (self.height + WORKGROUP_SIDE - 1) // WORKGROUP_SIDE,
        )
        self.pipe = _pipeline(device)
        self.buffers = [
            device.create_buffer(size=size, usage=U.STORAGE | U.COPY_DST | U.COPY_SRC)
            for _ in range(2)
        ]
        self.uniform = device.create_buffer_with_data(data=params, usage=U.UNIFORM)
        a, b = self.buffers
        self.bindings = (self._bind(a, b), self._bind(b, a))

    def _bind(self, src, dst):
        return self.d.create_bind_group(
            layout=self.pipe.get_bind_group_layout(0),
            entries=[
                {
                    "binding": i,
                    "resource": {"buffer": buf, "size": buf.size, "offset": 0},
                }
                for i, buf in enumerate((src, dst, self.uniform))
            ],
        )

    def _run(self, steps: int, first_binding) -> np.ndarray:
        enc = self.d.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self.pipe)
        for i in range(steps):
            cp.set_bind_group(0, self.bindings[i % 2] if i else first_binding)
            cp.dispatch_workgroups(*self.groups)
        cp.end()
        self.d.queue.submit([enc.finish()])
        raw = self.d.queue.read_buffer(self.buffers[steps % 2])
        return np.frombuffer(raw, dtype=np.float32).reshape(self.height, self.width)

    def upload_once(self, steps: int, grid: np.ndarray) -> np.ndarray:
        """One input upload and one final host read, with no intermediate copies."""
        validate_steps(steps)
        current = np.ascontiguousarray(grid, dtype=np.float32)
        if current.shape != (self.height, self.width):
            raise ValueError("Grid shape differs from the original input")
        self.d.queue.write_buffer(self.buffers[0], 0, current)
        return self._run(steps, self.bindings[0])


_workspace = lru_cache(maxsize=1)(_Workspace)
_lock = Lock()
_warm_key = None


def warm(shape, offsets, weights):
    """Check the last successful workspace without initializing a device."""
    with _lock:
        return _warm_key == (shape, _params_bytes(offsets, weights, shape[1], shape[0]))


def from_host(grid, offsets, weights, steps):
    """Run validated inputs on the shared, serialized workspace."""
    from .gpu import device

    global _warm_key
    params = _params_bytes(offsets, weights, grid.shape[1], grid.shape[0])
    with _lock:
        _warm_key = None
        result = _workspace(device(), grid.shape, params).upload_once(steps, grid)
        _warm_key = (grid.shape, params)
        return result


class StencilPass(_Workspace):
    """Diagnostics keep an extra immutable input for the resident baseline."""

    def __init__(self, device, grid, offsets, weights):
        from wgpu import BufferUsage as U

        if (
            grid.ndim != 2
            or grid.dtype != np.float32
            or not grid.flags.c_contiguous
            or min(grid.shape) < 1
        ):
            raise ValueError("Non-empty FP32 contiguous 2D grids are required")
        offsets, weights = validate_offsets(offsets, weights)
        params = _params_bytes(offsets, weights, grid.shape[1], grid.shape[0])
        super().__init__(device, grid.shape, params)
        seed = device.create_buffer_with_data(data=grid, usage=U.STORAGE)
        self._resident_binding = self._bind(seed, self.buffers[1])

    def resident(self, steps: int) -> np.ndarray:
        """Start from the immutable device input; read back only the last pass."""
        validate_steps(steps)
        return self._run(steps, self._resident_binding)

    def roundtrip(self, steps: int, grid: np.ndarray) -> np.ndarray:
        """One upload, dispatch and full read per pass."""
        validate_steps(steps)
        for _ in range(steps):
            grid = self.upload_once(1, grid)
        return grid


def box_filter():
    offsets = np.array(
        [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]],
        dtype=np.int64,
    )
    return offsets, np.full(len(offsets), 1 / len(offsets), dtype=np.float32)


def benchmark_2d(
    device,
    side: int,
    steps_list,
    reps: int,
    offsets,
    weights,
    threads: int | None,
    *,
    adaptive=False,
):
    """Host times. Omit Vulkan or JIT runners if device or threads is None."""
    from .probe import measure

    grid = np.random.default_rng(42).random((side, side), dtype=np.float32)
    job = StencilPass(device, grid, offsets, weights) if device is not None else None
    results = {}
    for steps in steps_list:
        validate_steps(steps)
        runners = {"numpy": partial(numpy_stencil, grid, offsets, weights, steps=steps)}
        if threads is not None:
            runners["cpu_stencil"] = partial(
                fused_stencil, grid, offsets, weights, threads=threads, steps=steps
            )
        if job is not None:
            runners.update(
                gpu_resident=partial(job.resident, steps),
                gpu_upload_once=partial(job.upload_once, steps, grid),
                gpu_roundtrip=partial(job.roundtrip, steps, grid),
            )
        results[steps] = measure(
            runners["numpy"](),
            runners,
            reps,
            report_error=True,
            report_first=True,
            adaptive=adaptive,
        )
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sides", type=int, nargs="+", default=[256, 512, 1024, 2048])
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.reps < 5 or args.reps % 5:
        parser.error("Use a positive multiple of five reps for balanced rotation")
    if len(set(args.sides)) != len(args.sides) or not all(
        1 <= n <= 4096 for n in args.sides
    ):
        parser.error("Use distinct sides in 1..4096")
    if (
        sorted(set(args.steps)) != args.steps
        or min(args.steps) < 1
        or max(args.steps) > 16
    ):
        parser.error("Steps must be ascending and within 1..16")

    from . import compute, gpu
    from .crossover import crossover_per_size
    from .monitor import power_status
    from .slope import resolve_threads

    offsets, weights = box_filter()
    threads = resolve_threads()
    power = power_status()
    device = gpu.device()
    info = compute.identity()
    info.pop("host")
    sizes = {
        side * side: benchmark_2d(
            device, side, args.steps, args.reps, offsets, weights, threads
        )
        for side in args.sides
    }
    report = {
        "device": info,
        "machine": platform.processor(),
        "reps": args.reps,
        "seed": 42,
        "stencil": "3x3 box, edge replicated",
        "cpu_policy_threads": threads,
        "power_start": power,
        "power_end": power_status(),
        "offsets": offsets.tolist(),
        "weights": weights.tolist(),
        "sizes": sizes,
        "crossover": crossover_per_size(
            sizes, gpu_runner="gpu_resident", cpu_runner="cpu_stencil"
        ),
        "upload_once_crossover": crossover_per_size(
            sizes, gpu_runner="gpu_upload_once", cpu_runner="cpu_stencil"
        ),
        "roundtrip_crossover": crossover_per_size(
            sizes, gpu_runner="gpu_roundtrip", cpu_runner="cpu_stencil"
        ),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
