"""FP16 multiply-add rate when 4-bit weights must be unpacked, without memory.

Runs the instruction mix of the tiled product in ``igpu_matmul.py`` (``rows`` x
``4 * cols`` outputs per invocation) with every operand held in registers. The
``plain`` variant replaces unpacking by one FP16 addition, as a control. Both run
with separate multiplications and additions and with ``fma``.
Needs the ``vulkan`` extra, ``shader-f16`` and timestamp queries.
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

GROUPS = 256
SIZE = 64  # invocations per workgroup
BLOCKS = 192
SCALE = 0.01
USAGE = wgpu.BufferUsage


def accumulate(total, factor, value, fused):
    if fused:
        return f"{total} = fma(vec4<f16>({factor}), {value}, {total});\n"
    return f"{total} += {factor} * {value};\n"


def shader(rows, cols, unpack, fused):
    tiles = [(r, c) for r in range(rows) for c in range(cols)]
    inputs = [(e, c) for e in range(4) for c in range(cols)]
    declare = "".join(f"var a{r}_{c} = vec4<f16>(0.0h);\n" for r, c in tiles)
    declare += "".join(
        f"let x{e}_{c} = vec4<f16>(vec4<f32>(k[{4 * (e * cols + c) % 64}u], "
        f"k[{(4 * (e * cols + c) + 1) % 64}u], k[{(4 * (e * cols + c) + 2) % 64}u], "
        f"k[{(4 * (e * cols + c) + 3) % 64}u]));\n"
        for e, c in inputs
    )
    declare += "".join(
        f"var bits{r} = seed + vec4<u32>(g.x % 7u + {r}u);\n" for r in range(rows)
    )
    block = "".join(f"var t{r}_{c} = vec4<f16>(0.0h);\n" for r, c in tiles)
    step = ""
    for r in range(rows):
        if unpack:
            step += f"bits{r} = bits{r} ^ flip;\n"
            step += (
                f"let w{r} = vec4<f16>((bits{r} >> vec4<u32>(4u*s)) & vec4<u32>(15u))"
                " - vec4<f16>(8.0h);\n"
            )
        else:
            step += f"v{r} = vec4<f16>(1.0h) - v{r};\nlet w{r} = v{r};\n"
    if not unpack:
        declare += "".join(
            f"var v{r} = vec4<f16>(vec4<f32>(bits{r} & vec4<u32>(3u)));\n"
            for r in range(rows)
        )
    for e, component in enumerate("xyzw"):
        step += "".join(
            accumulate(f"t{r}_{c}", f"w{r}.{component}", f"x{e}_{c}", fused)
            for r, c in tiles
        )
    add = "".join(
        accumulate(f"a{r}_{c}", "scale", f"t{r}_{c}", fused) for r, c in tiles
    )
    total = " + ".join(f"a{r}_{c}" for r, c in tiles)
    return f"""enable f16;
@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read> u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size({SIZE}) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
let seed = vec4<u32>(u[0], u[1], u[2], u[3]);
let flip = vec4<u32>(u[4], u[5], u[6], u[7]);
let scale = f16(k[64]);
{declare}for (var b = 0u; b < {BLOCKS}u; b++) {{
{block}for (var s = 0u; s < 8u; s++) {{
{step}}}
{add}}}
out[g.x] = f32(dot({total}, vec4<f16>(1.0h)));
}}"""


def expected(rows, cols, x, seed, flip):
    """The unpacking variant in NumPy, for the seven distinct invocations."""
    total = np.zeros(7)
    for gid in range(7):
        bits = [seed + np.uint32(gid + r) for r in range(rows)]
        for _ in range(BLOCKS):
            for s in range(8):
                for r in range(rows):
                    bits[r] = bits[r] ^ flip
                    w = ((bits[r] >> np.uint32(4 * s)) & 15).astype(np.float64) - 8
                    for e in range(4):
                        for c in range(cols):
                            at = (4 * (e * cols + c) + np.arange(4)) % 64
                            total[gid] += SCALE * w[e] * x[at].sum()
    return total


def measure(device, rows, cols, unpack, fused, repetitions):
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.1, 0.1, 64).astype(np.float32)
    seed, flip = rng.integers(0, 2**32, (2, 4), dtype=np.uint32)

    def upload(array):
        buffer = device.create_buffer(
            size=array.nbytes, usage=USAGE.STORAGE | USAGE.COPY_DST
        )
        device.queue.write_buffer(buffer, 0, array)
        return buffer

    count = GROUPS * SIZE
    output = device.create_buffer(size=count * 4, usage=USAGE.STORAGE | USAGE.COPY_SRC)
    buffers = (
        upload(np.append(x, np.float32(SCALE)).astype(np.float32)),
        upload(np.concatenate([seed, flip]).astype(np.uint32)),
        output,
    )
    queries = device.create_query_set(type="timestamp", count=2)
    resolved = device.create_buffer(size=16, usage=USAGE.QUERY_RESOLVE | USAGE.COPY_SRC)
    module = device.create_shader_module(code=shader(rows, cols, unpack, fused))
    pipeline = device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "main"}
    )
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": i, "resource": {"buffer": b}} for i, b in enumerate(buffers)
        ],
    )
    times = []
    for repetition in range(repetitions + 3):  # three warm-up runs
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
        compute.dispatch_workgroups(GROUPS)
        compute.end()
        encoder.resolve_query_set(queries, 0, 2, resolved, 0)
        device.queue.submit([encoder.finish()])
        data = cast(memoryview, device.queue.read_buffer(resolved))
        begin, end = np.frombuffer(data, np.uint64)
        if repetition >= 3:
            times.append(int(end - begin))
    if unpack:
        raw = cast(memoryview, device.queue.read_buffer(output))
        result = np.frombuffer(raw, np.float32)[:7]
        want = expected(rows, cols, x.astype(np.float64), seed, flip)
        np.testing.assert_allclose(result, want, rtol=0.05, atol=1.0)
    operations = 2 * rows * cols * 4 * 4 * 8 * BLOCKS * count
    return [operations / t for t in times]  # GFLOPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    set_instance_extras(flags=("Default", "AutomaticTimestampNormalization"))
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync(
        required_features=["timestamp-query", "shader-f16"]
    )
    rows_ = []
    for unpack in (False, True):
        tiles = (4, 1), (4, 2), (8, 2), (4, 4), (8, 4), (4, 8), (2, 8)
        for (rows, cols), fused in product(tiles, (False, True)):
            values = measure(device, rows, cols, unpack, fused, args.repetitions)
            form = "fused" if fused else "separate"
            name = "unpack" if unpack else "plain"
            rows_.append(
                {
                    "variant": name,
                    "form": form,
                    "rows": rows,
                    "cols": cols,
                    "gflops": values,
                }
            )
            print(
                f"{name:6} {form:8} tile=({rows}, {cols}): "
                f"{st.median(values):6.0f} GFLOPS",
                flush=True,
            )
    report = {"device": adapter.info["device"], "results": rows_}
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
