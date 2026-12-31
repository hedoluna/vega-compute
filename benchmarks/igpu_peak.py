"""Achievable FP32 and FP16 multiply-add rate of the GPU, without memory traffic.

Every invocation runs independent ``a = a * m + c`` chains in registers and
stores one sum at the end. The ``fused`` form writes ``fma``, unrolls the loop and
keeps ``m`` and ``c`` in per-invocation registers: AMD's compiler does not fuse
FP16 ``a * m + c``, and one instruction reads at most one shared register, so the
``plain`` form measures extra instructions, not the hardware. Needs the
``vulkan`` extra, ``shader-f16`` and timestamp queries.
"""

import argparse
import json
import statistics as st
from itertools import product
from pathlib import Path
from typing import cast

import numpy as np
import wgpu
from wgpu.backends.wgpu_native.extras import set_instance_extras

GROUPS = 1024
SIZE = 64  # invocations per workgroup
ITERATIONS = 2048
UNROLL = 32  # steps per loop turn in the fused form
USAGE = wgpu.BufferUsage


def shader(kind, width, chains, fused):
    vector = f"vec{width}<{kind}>"
    start = "".join(
        f"var a{n} = {vector}({kind}(f32(g.x % 7u + {n}u) * 0.125));\n"
        for n in range(chains)
    )
    # Always 0, but the compiler cannot know: keeps the constants per invocation.
    zero = "g.x >> 24u" if fused else "0u"
    term = "fma(a{0}, m, c)" if fused else "a{0} * m + c"
    unroll = UNROLL if fused else 1
    step = "".join(f"a{n} = {term.format(n)};\n" for n in range(chains)) * unroll
    # Every lane gets its own addend: with equal lanes the compiler computes one
    # and the reported rate is several times too high.
    addends = ", ".join(f"{kind}(k[z + {n + 1}u])" for n in range(width))
    total = " + ".join(f"a{n}" for n in range(chains))
    enable = "enable f16;" if kind == "f16" else ""
    return f"""{enable}
@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size({SIZE}) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
let z = {zero};
let m = {vector}({kind}(k[z]));
let c = {vector}({addends});
{start}for (var i = 0u; i < {ITERATIONS // unroll}u; i++) {{
{step}}}
out[g.x] = f32(dot({total}, {vector}({kind}(1.0))));
}}"""


def open_device():
    set_instance_extras(flags=("Default", "AutomaticTimestampNormalization"))
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync(
        required_features=["timestamp-query", "shader-f16"]
    )
    return adapter, device


def measure(device, kind, width, chains, fused, repetitions):
    constants = device.create_buffer(size=20, usage=USAGE.STORAGE | USAGE.COPY_DST)
    # a * 0.5 + c converges to 2c; the compiler cannot know any of these numbers.
    values = np.array([0.5, 1.0, 2.0, 3.0, 4.0], np.float32)
    device.queue.write_buffer(constants, 0, values)
    count = GROUPS * SIZE
    output = device.create_buffer(size=count * 4, usage=USAGE.STORAGE | USAGE.COPY_SRC)
    queries = device.create_query_set(type="timestamp", count=2)
    resolved = device.create_buffer(size=16, usage=USAGE.QUERY_RESOLVE | USAGE.COPY_SRC)
    module = device.create_shader_module(code=shader(kind, width, chains, fused))
    pipeline = device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "main"}
    )
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": constants}},
            {"binding": 1, "resource": {"buffer": output}},
        ],
    )
    times = []
    for repetition in range(repetitions + 5):  # five warm-up runs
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
        for _ in range(4):
            compute.dispatch_workgroups(GROUPS)
        compute.end()
        encoder.resolve_query_set(queries, 0, 2, resolved, 0)
        device.queue.submit([encoder.finish()])
        data = cast(memoryview, device.queue.read_buffer(resolved))
        begin, end = np.frombuffer(data, np.uint64)
        if repetition >= 5:
            times.append(int(end - begin) / 4)
    raw = cast(memoryview, device.queue.read_buffer(output))
    result = np.frombuffer(raw, np.float32)
    np.testing.assert_allclose(
        result, 2.0 * values[1 : width + 1].sum() * chains, rtol=1e-3
    )
    operations = 2 * width * chains * ITERATIONS * count
    return [operations / t for t in times]  # GFLOPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    adapter, device = open_device()
    rows = []
    for kind, width in (("f32", 4), ("f16", 4), ("f16", 2)):
        for chains, fused in product((1, 2, 4, 8, 16, 32), (False, True)):
            values = measure(device, kind, width, chains, fused, args.repetitions)
            form = "fused" if fused else "plain"
            row = {"kind": kind, "width": width, "chains": chains, "form": form}
            rows.append({**row, "gflops": values})
            print(
                f"{kind} vec{width} chains={chains:2} {form}: median "
                f"{st.median(values):6.0f}  max {max(values):6.0f} GFLOPS",
                flush=True,
            )
    report = {"device": adapter.info["device"], "results": rows}
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
