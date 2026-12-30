"""Prototype of the tiled passes now in ``vega_compute.stencil_tiles``.

Runs on the package code that preceded them. ``python benchmarks/stencil_shared.py check`` compares
results bit by bit with the CPU kernel. ``... out.json [reverse]`` times complete
calls (host grid in, host grid out), alternating the cases; about a minute.

Each 16x16 workgroup loads one tile, advances it ``depth`` steps between
barriers and writes only the cells whose whole neighborhood was available.
"""

import json
import statistics as st
import struct
import sys
import time
from pathlib import Path

import numpy as np
from stencil_gpu_ab import previous_stencil_gpu
from stencil_mapped import OFFSETS, WEIGHTS, Mapped, opencv
from wgpu import BufferUsage as U

from vega_compute.gpu import adapter, device
from vega_compute.monitor import power_status
from vega_compute.stencil import fused_stencil

_params_bytes = previous_stencil_gpu()._params_bytes
_Workspace = previous_stencil_gpu()._Workspace
SIDE = 16  # threads per workgroup side


def build_shader(offsets, depth, tile):
    """WGSL for one tile size; weights stay in the uniform buffer.

    Baked equal weights let the driver factor them out, which changes rounding.
    """
    radius = int(np.abs(offsets).max())
    halo, block = depth * radius, tile // SIDE
    inner = tile - 2 * halo
    if tile % SIDE or inner < 1:
        raise ValueError("The tile must be a multiple of 16 and exceed its halo")
    cells = [(j, i) for j in range(block) for i in range(block)]
    reach = range(-radius, block + radius)
    taps = [(int(row), int(col)) for row, col in offsets]
    reads = sorted({(j + row, i + col) for j, i in cells for row, col in taps})

    def name(j, i):
        return f"{j + radius}_{i + radius}"

    code = [
        "struct Params { width: i32, height: i32, a: i32, b: i32,",
        "                weights: array<vec4<f32>, 4> };",
        "@group(0) @binding(0) var<storage, read> src: array<f32>;",
        "@group(0) @binding(1) var<storage, read_write> dst: array<f32>;",
        "@group(0) @binding(2) var<uniform> p: Params;",
        f"var<workgroup> cell: array<f32, {tile * tile}>;",
        f"@compute @workgroup_size({SIDE}, {SIDE})",
        "fn main(@builtin(local_invocation_id) l: vec3<u32>,",
        "        @builtin(workgroup_id) g: vec3<u32>) {",
        f"let ox = i32(g.x) * {inner} - {halo}; let oy = i32(g.y) * {inner} - {halo};",
        f"let x0 = i32(l.x) * {block}; let y0 = i32(l.y) * {block};",
        f"let left = max(0, -ox); let right = min({tile - 1}, p.width - 1 - ox);",
        f"let top = max(0, -oy); let bottom = min({tile - 1}, p.height - 1 - oy);",
    ]
    code += [
        f"let w{k} = p.weights[{k // 4}].{'xyzw'[k % 4]};" for k in range(len(taps))
    ]
    for j, i in cells:
        code.append(
            f"cell[(y0 + {j}) * {tile} + x0 + {i}] = "
            f"src[clamp(oy + y0 + {j}, 0, p.height - 1) * p.width"
            f" + clamp(ox + x0 + {i}, 0, p.width - 1)];"
        )
    code.append("workgroupBarrier();")
    for k in reach:
        code.append(f"let cx{k + radius} = clamp(x0 + ({k}), left, right);")
        code.append(f"let cy{k + radius} = clamp(y0 + ({k}), top, bottom) * {tile};")
    for step in range(depth):
        code.append("{")
        for j, i in reads:
            code.append(f"let v{name(j, i)} = cell[cy{j + radius} + cx{i + radius}];")
        for j, i in cells:
            total = "0.0"
            for k, (row, col) in enumerate(taps):
                total = f"({total} + w{k} * v{name(j + row, i + col)})"
            code.append(f"let n{j}_{i} = {total};")
        if step < depth - 1:
            code.append("workgroupBarrier();")
            for j, i in cells:
                code.append(f"cell[(y0 + {j}) * {tile} + x0 + {i}] = n{j}_{i};")
            code.append("workgroupBarrier();")
        else:
            for j, i in cells:
                code.append(
                    f"{{ let x = x0 + {i}; let y = y0 + {j};"
                    f" if (x >= {halo} && x < {tile - halo}"
                    f" && y >= {halo} && y < {tile - halo}"
                    " && ox + x < p.width && oy + y < p.height) {"
                    f" dst[(oy + y) * p.width + ox + x] = n{j}_{i}; }} }}"
                )
        code.append("}")
    code.append("}")
    return "\n".join(code), inner


class Shared(_Workspace):
    """The package workspace with the deeper pipeline; a pass is ``depth`` steps."""

    def __init__(self, dev, shape, offsets, weights, depth, tile):
        height, width = shape
        super().__init__(dev, shape, _params_bytes(offsets, weights, width, height))
        code, inner = build_shader(offsets, depth, tile)
        self.pipe = dev.create_compute_pipeline(
            layout="auto",
            compute={
                "module": dev.create_shader_module(code=code),
                "entry_point": "main",
            },
        )
        padded = np.zeros(16, np.float32)
        padded[: len(weights)] = weights
        self.uniform = dev.create_buffer_with_data(
            data=struct.pack("<4i", width, height, 0, 0) + padded.tobytes(),
            usage=U.UNIFORM,
        )
        self.groups = (-(-width // inner), -(-height // inner))
        a, b = self.buffers
        self.bindings = (self._bind(a, b), self._bind(b, a))


def check():
    """Bit-identical to the CPU kernel on odd shapes, taps and weights."""
    rng = np.random.default_rng(1)
    plus = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)], np.int64)
    wide = np.array([(0, 0), (-2, 1), (2, -2), (1, 2), (0, -1)], np.int64)
    total = 0
    for offsets, weights in (
        (OFFSETS, WEIGHTS),
        (OFFSETS, rng.random(9, np.float32) / 5),
        (plus, np.full(5, 0.2, np.float32)),
        (wide, rng.random(5, np.float32) / 3),
    ):
        for shape in ((1, 1), (1, 200), (3, 57), (56, 56), (57, 113), (300, 257)):
            grid = rng.random(shape, np.float32)
            for depth, tile in ((1, 64), (2, 64), (4, 64), (8, 64), (4, 80)):
                shared = Shared(device(), shape, offsets, weights, depth, tile)
                for passes in (1, 3):
                    got = shared.upload_once(passes, grid)
                    want = fused_stencil(grid, offsets, weights, steps=passes * depth)
                    if not np.array_equal(got, want):
                        raise RuntimeError(f"Differs: {shape}, {depth}, {tile}")
                    total += 1
    return total


def measure(side, steps, grid, reps):
    shape = grid.shape
    plain = _Workspace(device(), shape, _params_bytes(OFFSETS, WEIGHTS, side, side))
    cases = {
        "cpu": lambda: fused_stencil(grid, OFFSETS, WEIGHTS, steps=steps),
        "opencv": lambda: opencv(grid, steps),
        "gpu_package": lambda: plain.upload_once(steps, grid),
    }
    passes = steps // 4
    for tile in (64, 80):
        shared = Shared(device(), shape, OFFSETS, WEIGHTS, 4, tile)
        mapped = Mapped(shared)
        cases[f"gpu_shared_{tile}"] = lambda s=shared: s.upload_once(passes, grid)
        cases[f"gpu_shared_{tile}_mapped"] = lambda m=mapped: m(grid, passes)
    want = cases["cpu"]()
    for name, call in cases.items():
        call()
        if name.startswith("gpu") and not np.array_equal(call(), want):
            raise RuntimeError(f"{name} differs at {side}, {steps}")
    names = list(cases)
    samples = {name: [] for name in names}
    for i in range(reps):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            start = time.perf_counter()
            cases[name]()
            samples[name].append((time.perf_counter() - start) * 1000)
    print(side, steps, {k: round(st.median(v), 2) for k, v in samples.items()})
    sys.stdout.flush()
    return {"side": side, "steps": steps, "ms": samples}


def main(output, order="forward"):
    if output == "check":
        print(check(), "bit-identical cases")
        return
    rng = np.random.default_rng(0)
    plan = [
        (side, steps, reps)
        for side, reps in ((512, 15), (1024, 15), (2048, 11), (4096, 9), (8192, 5))
        for steps in (4, 16)
    ]
    if order == "reverse":
        plan.reverse()
    report = {
        "driver": adapter().info["description"],
        "order": order,
        "power_start": power_status(),
        "rows": [
            measure(side, steps, rng.random((side, side), np.float32), reps)
            for side, steps, reps in plan
        ],
    }
    report["power_end"] = power_status()
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
