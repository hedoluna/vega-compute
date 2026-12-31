"""Trial shaders for the quantized products that dominate LLM inference.

Times ``W @ x`` (writing a token) and ``W @ X`` with 512 columns (reading a
prompt) on the GPU, where ``W`` holds 4-bit weights in blocks of 32 with one
scale each, close to llama.cpp's Q4_0. Every result is checked against NumPy.
The matrix product is timed as ``t += w * x`` and with ``fma``, which AMD's
compiler needs to emit one FP16 instruction instead of two.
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

M, K, N = 8960, 1536, 512  # a feed-forward layer of Qwen2.5 1.5B
BLOCKS = K // 32
USAGE = wgpu.BufferUsage

BINDINGS = """
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> S: array<f32>;
"""


def unpack(kind, row):
    nibbles = f"(W[({row})*{BLOCKS}u + b] >> vec4<u32>(4u*s)) & vec4<u32>(15u)"
    return f"(vec4<{kind}>({nibbles}) - vec4<{kind}>(8.0))"


def split_vector_shader(share, kind):
    """``share`` invocations split each row and add up in shared memory."""
    per, rows = BLOCKS // share, 64 // share
    size = rows * share
    return (
        f"""{BINDINGS}
@group(0) @binding(2) var<storage, read> X: array<vec4<{kind}>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
var<workgroup> part: array<f32, {size}>;
@compute @workgroup_size({size}) fn main(
  @builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
let row = w.x * {rows}u + li / {share}u; let lane = li % {share}u;
var acc = 0.0;
for (var j = 0u; j < {per}u; j++) {{
  let b = lane + j * {share}u;
  var t = vec4<{kind}>(0.0);
  for (var s = 0u; s < 8u; s++) {{ t += {unpack(kind, "row")} * X[b*8u + s]; }}
  acc += S[row*{BLOCKS}u + b] * f32(dot(t, vec4<{kind}>(1.0)));
}}
part[li] = acc;
workgroupBarrier();
if (lane == 0u) {{
  var sum = 0.0;
  for (var i = 0u; i < {share}u; i++) {{ sum += part[li + i]; }}
  Y[row] = sum;
}}
}}""",
        (M // rows, 1),
    )


def accumulate(kind, total, factor, value, fused):
    if fused:
        return f"{total} = fma(vec4<{kind}>({factor}), {value}, {total});\n"
    return f"{total} += {factor} * {value};\n"


def matrix_shader(rows, cols, kind, fused):
    """``rows`` x ``4 * cols`` output tile per invocation."""
    stride = N // 4
    tiles = [(r, c) for r in range(rows) for c in range(cols)]
    total = "".join(f"var a{r}_{c} = vec4<{kind}>(0.0);\n" for r, c in tiles)
    block = "".join(f"var t{r}_{c} = vec4<{kind}>(0.0);\n" for r, c in tiles)
    scales = "".join(
        f"let k{r} = {kind}(S[(row+{r}u)*{BLOCKS}u + b]);\n" for r in range(rows)
    )
    weights = "".join(f"let w{r} = {unpack(kind, f'row+{r}u')};\n" for r in range(rows))
    steps = ""
    for e, component in enumerate("xyzw"):
        steps += f"{{ let k = b*32u + 4u*s + {e}u;\n"
        steps += "".join(
            f"let x{c} = X[k*{stride}u + col + {c}u];\n" for c in range(cols)
        )
        steps += "".join(
            accumulate(kind, f"t{r}_{c}", f"w{r}.{component}", f"x{c}", fused)
            for r, c in tiles
        )
        steps += "}\n"
    add = "".join(
        accumulate(kind, f"a{r}_{c}", f"k{r}", f"t{r}_{c}", fused) for r, c in tiles
    )
    store = "".join(
        f"Y[(row+{r}u)*{stride}u + col + {c}u] = vec4<f32>(a{r}_{c});\n"
        for r, c in tiles
    )
    return (
        f"""{BINDINGS}
@group(0) @binding(2) var<storage, read> X: array<vec4<{kind}>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
let col = g.x * {cols}u; let row = g.y * {rows}u;
{total}for (var b = 0u; b < {BLOCKS}u; b++) {{
{scales}{block}for (var s = 0u; s < 8u; s++) {{
{weights}{steps}}}
{add}}}
{store}}}""",
        ((stride // cols + 7) // 8, (M // rows + 7) // 8),
    )


class Trial:
    def __init__(self):
        set_instance_extras(flags=("Default", "AutomaticTimestampNormalization"))
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.name = adapter.info["device"]
        self.device = adapter.request_device_sync(
            required_features=["timestamp-query", "shader-f16"],
            required_limits={
                "max-storage-buffer-binding-size": 1 << 28,
                "max-buffer-size": 1 << 28,
            },
        )
        rng = np.random.default_rng(1)
        q = rng.integers(0, 16, (M, BLOCKS, 8, 4), dtype=np.uint32)
        scale = rng.uniform(0.01, 0.02, (M, BLOCKS)).astype(np.float32)
        packed = np.zeros((M, BLOCKS, 4), np.uint32)
        for s in range(8):
            packed |= q[:, :, s, :] << np.uint32(4 * s)
        dense = (q.astype(np.float32) - 8).reshape(M, K)
        dense *= np.repeat(scale, 32, axis=1)
        self.x = rng.standard_normal((K, N), dtype=np.float32) * 0.1
        self.reference = dense @ self.x
        self.weights = self.upload(packed)
        self.scales = self.upload(scale)
        self.weight_bytes = packed.nbytes + scale.nbytes
        self.queries = self.device.create_query_set(type="timestamp", count=2)
        self.resolved = self.device.create_buffer(
            size=16, usage=USAGE.QUERY_RESOLVE | USAGE.COPY_SRC
        )

    def upload(self, array):
        buffer = self.device.create_buffer(
            size=array.nbytes, usage=USAGE.STORAGE | USAGE.COPY_DST
        )
        self.device.queue.write_buffer(buffer, 0, array)
        return buffer

    def run(self, shader, kind, vector, repetitions):
        code, groups = shader
        if kind == "f16":
            code = "enable f16;\n" + code
        x = self.x[:, 0].reshape(-1, 4) if vector else self.x
        x = self.upload(np.ascontiguousarray(x, getattr(np, f"float{kind[1:]}")))
        output = self.device.create_buffer(
            size=M * (1 if vector else N) * 4, usage=USAGE.STORAGE | USAGE.COPY_SRC
        )
        module = self.device.create_shader_module(code=code)
        pipeline = self.device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )
        buffers = (self.weights, self.scales, x, output)
        group = self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": i, "resource": {"buffer": b}} for i, b in enumerate(buffers)
            ],
        )
        inner = 32 if vector else 1
        times = []
        for repetition in range(repetitions + 3):  # three warm-up runs
            encoder = self.device.create_command_encoder()
            compute = encoder.begin_compute_pass(
                timestamp_writes={
                    "query_set": self.queries,
                    "beginning_of_pass_write_index": 0,
                    "end_of_pass_write_index": 1,
                }
            )
            compute.set_pipeline(pipeline)
            compute.set_bind_group(0, group)
            for _ in range(inner):
                compute.dispatch_workgroups(*groups)
            compute.end()
            encoder.resolve_query_set(self.queries, 0, 2, self.resolved, 0)
            self.device.queue.submit([encoder.finish()])
            data = cast(memoryview, self.device.queue.read_buffer(self.resolved))
            start, end = np.frombuffer(data, np.uint64)
            if repetition >= 3:
                times.append(int(end - start) / inner)
        raw = cast(memoryview, self.device.queue.read_buffer(output))
        result = np.frombuffer(raw, np.float32)
        want = self.reference[:, 0] if vector else self.reference
        error = np.linalg.norm(result.reshape(want.shape) - want)
        return times, float(error / np.linalg.norm(want))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trial = Trial()
    rows = []
    for kind in ("f32", "f16"):
        for share in (4, 8, 16):
            times, error = trial.run(split_vector_shader(share, kind), kind, True, 20)
            median = st.median(times)
            rows.append(
                {
                    "operation": "vector",
                    "kind": kind,
                    "share": share,
                    "times_ns": times,
                    "relative_error": error,
                }
            )
            print(
                f"vector share={share:2} {kind}: {median / 1000:6.0f} us "
                f"{trial.weight_bytes / median:5.1f} GB/s err {error:.1e}",
                flush=True,
            )
        tiles = (1, 1), (4, 1), (4, 2), (8, 2), (4, 4), (4, 8), (8, 4)
        for tile, fused in product(tiles, (False, True)):
            shader = matrix_shader(*tile, kind, fused)
            times, error = trial.run(shader, kind, False, 10)
            gflops = 2 * M * N * K / st.median(times)
            rows.append(
                {
                    "operation": "matrix",
                    "kind": kind,
                    "tile": tile,
                    "form": "fused" if fused else "plain",
                    "times_ns": times,
                    "relative_error": error,
                }
            )
            print(
                f"matrix tile={tile} {kind} {'fused' if fused else 'plain'}: "
                f"{gflops:5.0f} GFLOPS err {error:.1e}",
                flush=True,
            )
    report = {"device": trial.name, "shape": [M, K, N], "results": rows}
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
