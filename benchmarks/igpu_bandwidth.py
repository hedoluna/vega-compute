"""Memory bandwidth of the iGPU and CPU, and Vulkan submission latency.

Needs the ``jit`` and ``vulkan`` extras and a GPU with timestamp queries.
"""

import argparse
import json
import statistics as st
import time
from pathlib import Path

import numpy as np
import wgpu
from numba import njit, prange, set_num_threads
from wgpu.backends.wgpu_native.extras import set_instance_extras

N = 1 << 23  # vec4<f32> elements, 128 MiB
BYTES = N * 16
REPEAT = 32  # dispatches per timed pass
USAGE = wgpu.BufferUsage

HEAD = """
@group(0) @binding(0) var<storage, read_write> s: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> d: array<vec4<f32>>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
let i = g.x;
"""

# name: (body, workgroups, bytes moved per dispatch). The read kernels differ in
# how consecutive threads walk memory, which changes the result a lot.
KERNELS = {
    "read-scattered": (
        (
            "var t = vec4<f32>(0.0); for (var k = 0u; k < 64u; k++)"
            " { t += s[i * 64u + k]; } d[i] = t;"
        ),
        N // 64 // 256,
        BYTES + BYTES // 64,
    ),
    "read-linear": (
        (
            "let b = (i / 256u) * 16384u + (i % 256u); var t = vec4<f32>(0.0);"
            " for (var k = 0u; k < 64u; k++) { t += s[b + k * 256u]; } d[i] = t;"
        ),
        N // 64 // 256,
        BYTES + BYTES // 64,
    ),
    "write": ("d[i] = vec4<f32>(2.0);", N // 256, BYTES),
    "copy": ("d[i] = s[i];", N // 256, 2 * BYTES),
}


@njit(parallel=True, fastmath=True)
def cpu_read(a, threads):
    out = np.zeros(threads, np.float32)
    step = a.size // threads
    for c in prange(threads):
        total = np.float32(0)
        for i in range(c * step, (c + 1) * step):
            total += a[i]
        out[c] = total
    return out


@njit(parallel=True)
def cpu_write(a, threads):
    step = a.size // threads
    for c in prange(threads):
        a[c * step : (c + 1) * step] = 2.0


@njit(parallel=True)
def cpu_copy(a, b, threads):
    step = a.size // threads
    for c in prange(threads):
        b[c * step : (c + 1) * step] = a[c * step : (c + 1) * step]


def open_device():
    set_instance_extras(flags=("Default", "AutomaticTimestampNormalization"))
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync(
        required_features=["timestamp-query"],
        required_limits={
            "max-storage-buffer-binding-size": 1 << 28,
            "max-buffer-size": 1 << 28,
        },
    )
    return adapter, device


def bandwidth(device, rounds):
    src = device.create_buffer(size=BYTES, usage=USAGE.STORAGE | USAGE.COPY_DST)
    dst = device.create_buffer(size=BYTES, usage=USAGE.STORAGE | USAGE.COPY_SRC)
    device.queue.write_buffer(src, 0, np.ones(N * 4, np.float32))
    queries = device.create_query_set(type="timestamp", count=2)
    resolved = device.create_buffer(size=16, usage=USAGE.QUERY_RESOLVE | USAGE.COPY_SRC)

    def make(body):
        module = device.create_shader_module(code=HEAD + body + "}")
        pipeline = device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )
        used = [(0, src)] * ("s[" in body) + [(1, dst)] * ("d[" in body)
        group = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": n, "resource": {"buffer": b}} for n, b in used],
        )
        return pipeline, group

    def gpu(pipeline, group, groups):
        encoder = device.create_command_encoder()
        compute = encoder.begin_compute_pass(
            timestamp_writes={
                "query_set": queries,
                "beginning_of_pass_write_index": 0,
                "end_of_pass_write_index": 1,
            }
        )
        compute.set_pipeline(pipeline)
        compute.set_bind_group(0, group)
        for _ in range(REPEAT):
            compute.dispatch_workgroups(groups)
        compute.end()
        encoder.resolve_query_set(queries, 0, 2, resolved, 0)
        device.queue.submit([encoder.finish()])
        start, end = np.frombuffer(device.queue.read_buffer(resolved), np.uint64)
        return int(end - start)

    a = np.ones(N * 4, np.float32)
    b = np.zeros_like(a)

    def cpu(name, threads):
        set_num_threads(threads)
        start = time.perf_counter_ns()
        for _ in range(8):
            if name.startswith("read"):
                cpu_read(a, threads)
            elif name == "write":
                cpu_write(b, threads)
            else:
                cpu_copy(a, b, threads)
        return time.perf_counter_ns() - start

    pipelines = {name: make(kernel[0]) for name, kernel in KERNELS.items()}
    for name, (_, groups, _) in KERNELS.items():
        if name.startswith("read"):
            gpu(*pipelines[name], groups)
            head = np.frombuffer(device.queue.read_buffer(dst, 0, 64), np.float32)
            assert np.all(head == 64.0), (name, head)
        for threads in (4, 8, 16):
            cpu(name, threads)

    samples = {}
    for round_ in range(rounds + 2):  # the first two rounds warm up
        order = (4, 8, 16) if round_ % 2 == 0 else (16, 8, 4)
        for name, (_, groups, moved) in KERNELS.items():
            values = {"gpu": moved * REPEAT / gpu(*pipelines[name], groups)}
            cpu_bytes = 2 * BYTES if name == "copy" else BYTES
            for threads in order:
                values[f"cpu-{threads}"] = cpu_bytes * 8 / cpu(name, threads)
            if round_ >= 2:
                for runner, value in values.items():
                    samples.setdefault(name, {}).setdefault(runner, []).append(value)
    return samples  # GB/s


def latency(device, repetitions=100):
    module = device.create_shader_module(
        code="@group(0) @binding(0) var<storage, read_write> x: array<u32>;"
        "@compute @workgroup_size(1) fn main() { x[0] = x[0] + 1u; }"
    )
    pipeline = device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "main"}
    )
    x = device.create_buffer(size=4, usage=USAGE.STORAGE | USAGE.COPY_SRC)
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[{"binding": 0, "resource": {"buffer": x}}],
    )

    def chain(dispatches, submits):
        start = time.perf_counter_ns()
        for _ in range(submits):
            encoder = device.create_command_encoder()
            compute = encoder.begin_compute_pass()
            compute.set_pipeline(pipeline)
            compute.set_bind_group(0, group)
            for _ in range(dispatches):
                compute.dispatch_workgroups(1)
            compute.end()
            device.queue.submit([encoder.finish()])
        device.queue.read_buffer(x)
        return (time.perf_counter_ns() - start) / 1000

    results = []
    for dispatches, submits in [(1, 1), (10, 1), (100, 1), (1000, 1), (1, 100)]:
        chain(dispatches, submits)
        values = sorted(chain(dispatches, submits) for _ in range(repetitions))
        results.append(
            {
                "dispatches": dispatches,
                "submits": submits,
                "median_us": st.median(values),
                "p90_us": values[int(0.9 * len(values))],
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    adapter, device = open_device()
    samples = bandwidth(device, args.rounds)
    times = latency(device)
    report = {
        "device": adapter.info["device"],
        "bandwidth_gb_s": samples,
        "latency": times,
    }
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, runners in samples.items():
        for runner, values in runners.items():
            print(f"{name:15} {runner:7} {st.median(values):6.1f} GB/s")
    for row in times:
        print(row)


if __name__ == "__main__":
    main()
