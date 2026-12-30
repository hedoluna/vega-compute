"""Several filter steps per dispatch, in the memory of a GPU workgroup.

Each 16x16 workgroup loads one 64x64 tile, advances it ``DEPTH`` steps between
barriers and writes only the cells whose whole neighborhood was available. The
grid is read and written once per ``DEPTH`` steps instead of once per step.
"""

DEPTH = 4
TILE = 64  # 16 KiB of cells, the workgroup memory every WebGPU device offers
MAX_RADIUS = 2  # wider filters would discard most of the tile; not measured
WORKGROUP = 16
BLOCK = TILE // WORKGROUP  # cells per thread, along each axis

Taps = tuple[tuple[int, int], ...]


def _radius(taps: Taps) -> int:
    return max(abs(shift) for tap in taps for shift in tap)


def split_steps(steps: int, taps: Taps) -> tuple[int, int]:
    """Tiled dispatches of ``DEPTH`` steps, then passes of one step."""
    return divmod(steps, DEPTH) if _radius(taps) <= MAX_RADIUS else (0, steps)


def build_shader(taps: Taps) -> tuple[str, int]:
    """WGSL for these (row, column) taps and the side each tile writes.

    Weights stay in the uniform buffer: with equal weights written as constants
    the results differed from the CPU in the last digits.
    """
    radius = _radius(taps)
    halo = DEPTH * radius
    inner = TILE - 2 * halo
    cells = [(j, i) for j in range(BLOCK) for i in range(BLOCK)]
    reads = sorted({(j + row, i + col) for j, i in cells for row, col in taps})

    def name(j, i):
        return f"{j + radius}_{i + radius}"

    code = [
        "struct Tap { offset: vec2<i32>, weight: f32, _pad: f32 };",
        "struct Params { width: i32, height: i32, count: i32, _pad: i32,",
        "                taps: array<Tap, 16> };",
        "@group(0) @binding(0) var<storage, read> src: array<f32>;",
        "@group(0) @binding(1) var<storage, read_write> dst: array<f32>;",
        "@group(0) @binding(2) var<uniform> p: Params;",
        f"var<workgroup> cell: array<f32, {TILE * TILE}>;",
        f"@compute @workgroup_size({WORKGROUP}, {WORKGROUP})",
        "fn main(@builtin(local_invocation_id) l: vec3<u32>,",
        "        @builtin(workgroup_id) g: vec3<u32>) {",
        f"let ox = i32(g.x) * {inner} - {halo}; let oy = i32(g.y) * {inner} - {halo};",
        f"let x0 = i32(l.x) * {BLOCK}; let y0 = i32(l.y) * {BLOCK};",
        f"let left = max(0, -ox); let right = min({TILE - 1}, p.width - 1 - ox);",
        f"let top = max(0, -oy); let bottom = min({TILE - 1}, p.height - 1 - oy);",
    ]
    code += [f"let w{k} = p.taps[{k}].weight;" for k in range(len(taps))]
    code += [
        f"cell[(y0 + {j}) * {TILE} + x0 + {i}] = "
        f"src[clamp(oy + y0 + {j}, 0, p.height - 1) * p.width"
        f" + clamp(ox + x0 + {i}, 0, p.width - 1)];"
        for j, i in cells
    ]
    code.append("workgroupBarrier();")
    for k in range(-radius, BLOCK + radius):
        code.append(f"let cx{k + radius} = clamp(x0 + ({k}), left, right);")
        code.append(f"let cy{k + radius} = clamp(y0 + ({k}), top, bottom) * {TILE};")
    for step in range(DEPTH):
        code.append("{")
        code += [
            f"let v{name(j, i)} = cell[cy{j + radius} + cx{i + radius}];"
            for j, i in reads
        ]
        for j, i in cells:
            total = "0.0"
            for k, (row, col) in enumerate(taps):  # same order as the CPU kernel
                total = f"({total} + w{k} * v{name(j + row, i + col)})"
            code.append(f"let n{j}_{i} = {total};")
        if step < DEPTH - 1:
            code.append("workgroupBarrier();")
            code += [
                f"cell[(y0 + {j}) * {TILE} + x0 + {i}] = n{j}_{i};" for j, i in cells
            ]
            code.append("workgroupBarrier();")
        else:
            code += [
                f"{{ let x = x0 + {i}; let y = y0 + {j};"
                f" if (x >= {halo} && x < {TILE - halo}"
                f" && y >= {halo} && y < {TILE - halo}"
                " && ox + x < p.width && oy + y < p.height) {"
                f" dst[(oy + y) * p.width + ox + x] = n{j}_{i}; }} }}"
                for j, i in cells
            ]
        code.append("}")
    code.append("}")
    return "\n".join(code), inner
