"""Alternate the CPU stencil kernel with prototypes that fuse several taps per pass.

Usage: python benchmarks/stencil_taps_ab.py OUTPUT.json
       python benchmarks/stencil_taps_ab.py --check   (equality and assembly only)

The package kernel reads and writes the output row once per tap. A prototype
with group size G accumulates G taps in registers before storing, keeping the
order of the FP32 additions, so results must be bit-identical.
"""

import json
import platform
import re
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from numba import njit, prange

from vega_compute.monitor import power_status
from vega_compute.slope import _run_stencil
from vega_compute.stencil import _stencil_kernel, validate_offsets

GROUPS = (2, 3, 4)
SIDES = (256, 1024, 2048, 4096, 8192)
THREADS = (1, 8, 16)


def _inner_source(group):
    """Source of the fused loop over the columns that need no clamping."""
    lines = [
        "def inner(target, " + ", ".join(f"s{k}, w{k}" for k in range(group)) + "):"
    ]
    lines.append("    for j in range(target.shape[0]):")
    lines.append("        value = target[j]")
    lines += [f"        value += w{k} * s{k}[j]" for k in range(group)]
    lines.append("        target[j] = value")
    return "\n".join(lines) + "\n"


def make_inner(group):
    # Generated so that each group size is a fixed, unrolled loop body.
    scope = {}
    exec(_inner_source(group), scope)  # noqa: S102 - fixed template, integer input
    return njit(fastmath=False, inline="never")(scope["inner"])


@njit(fastmath=False)
def clamped_columns(target, grid, offsets, weights, row, first, taps, start, stop):
    """Per-element path for border columns: taps still added in tap order."""
    height, width = grid.shape
    for j in range(start, stop):
        value = target[j]
        for k in range(first, first + taps):
            source_row = min(max(row + offsets[k, 0], 0), height - 1)
            column = min(max(j + offsets[k, 1], 0), width - 1)
            value += weights[k] * grid[source_row, column]
        target[j] = value


def make_kernel(group):
    inner = make_inner(group)
    # A trailing group smaller than `group` falls back to smaller fused loops.
    smaller = {n: make_inner(n) for n in range(1, group)}
    calls = {**smaller, group: inner}
    body = [
        "def kernel(grid, out, offsets, weights):",
        "    height, width = grid.shape",
        "    count = offsets.shape[0]",
        "    for i in prange(height):",
        "        target = out[i]",
        "        target[:] = 0.0",
        f"        for first in range(0, count, {group}):",
        f"            taps = min({group}, count - first)",
        "            left, right = 0, width",
        "            for k in range(first, first + taps):",
        "                shift = offsets[k, 1]",
        "                left = max(left, min(max(-shift, 0), width))",
        "                right = min(right, max(min(width - shift, width), 0))",
        "            right = max(right, left)",
        "            clamped_columns(target, grid, offsets, weights, i, first, taps, 0, left)",
        "            clamped_columns(target, grid, offsets, weights, i, first, taps, right, width)",
        "            if right == left:",
        "                continue",
    ]
    for taps in sorted(calls, reverse=True):
        body.append(f"            if taps == {taps}:")
        arguments = []
        for k in range(taps):
            body += [
                f"                r{k} = min(max(np.int64(i) + offsets[first + {k}, 0], 0), height - 1)",
                f"                c{k} = offsets[first + {k}, 1]",
                f"                s{k} = grid[r{k}, left + c{k} : right + c{k}]",
            ]
            arguments.append(f"s{k}, weights[first + {k}]")
        body.append(
            f"                inner{taps}(target[left:right], {', '.join(arguments)})"
        )
    scope = {"np": np, "prange": prange, "clamped_columns": clamped_columns}
    scope |= {f"inner{n}": f for n, f in calls.items()}
    exec("\n".join(body) + "\n", scope)  # noqa: S102 - fixed template, integer input
    return njit(parallel=True, fastmath=False)(scope["kernel"])


def filters():
    """Tap sets by name: offsets and weights with no special values."""
    rng = np.random.default_rng(7)
    box3 = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)]
    sets = {
        "cross5": [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
        "box9": box3,
        "box25": [(r, c) for r in range(-2, 3) for c in range(-2, 3)],
    }
    return {
        name: validate_offsets(np.array(o), rng.random(len(o), dtype=np.float32) - 0.3)
        for name, o in sets.items()
    }


def check(kernels):
    """Bit equality with the package kernel on awkward shapes and offsets."""
    rng = np.random.default_rng(11)
    cases = dict(filters())
    cases["far"] = validate_offsets(
        np.array([(0, -9), (3, 4), (-7, 0), (0, 40), (1, 1), (-1, -40), (2, 0)]),
        rng.random(7, dtype=np.float32) - 0.5,
    )
    cases["one"] = validate_offsets(np.array([(1, -1)]), np.array([0.7]))
    checked = 0
    for shape in ((1, 1), (1, 7), (9, 1), (5, 5), (17, 33), (64, 40), (101, 257)):
        grid = (rng.random(shape, dtype=np.float32) - 0.5) * 1000
        for name, (offsets, weights) in cases.items():
            for steps in (1, 3):
                args = (offsets, weights)
                want = _run_stencil(_stencil_kernel(), grid, 8, *args, steps=steps)
                for group, kernel in kernels.items():
                    got = _run_stencil(kernel, grid, 8, *args, steps=steps)
                    if got.tobytes() != want.tobytes():
                        raise AssertionError(f"group {group}, {shape}, {name}, {steps}")
                    checked += 1
    return checked


def assembly_report():
    """Vector register use of each fused inner loop on this machine."""
    report = {}
    for group in (1, *GROUPS):
        inner = make_inner(group)
        row = np.zeros(64, dtype=np.float32)
        inner(row, *[x for _ in range(group) for x in (row.copy(), np.float32(1))])
        asm = inner.inspect_asm(next(iter(inner.signatures)))
        report[group] = {
            op: len(re.findall(rf"\b{op}\b[^\n]*ymm", asm))
            for op in ("vmulps", "vaddps", "vmovups", "vmovaps")
        }
    return report


def measure(kernels):
    runners = {"current": _stencil_kernel(), **{f"g{g}": k for g, k in kernels.items()}}
    results = []
    for side in SIDES:
        grid = np.random.default_rng(42).random((side, side), dtype=np.float32)
        reps = 100 if side <= 2048 else 30
        for name, (offsets, weights) in filters().items():
            for threads in THREADS:
                calls = {
                    label: partial(
                        _run_stencil, kernel, grid, threads, offsets, weights
                    )
                    for label, kernel in runners.items()
                }
                samples = {label: [] for label in calls}
                for call in calls.values():
                    call()
                for rep in range(reps):
                    # Rotate the order so no runner always follows the same one.
                    order = list(calls)
                    shift = rep % len(order)
                    for label in order[shift:] + order[:shift]:
                        start = perf_counter_ns()
                        calls[label]()
                        samples[label].append(perf_counter_ns() - start)
                base = median(samples["current"])
                gains = {k: round(base / median(v), 2) for k, v in samples.items()}
                print(f"{side} {name} threads={threads}: {base / 1e6:.3f} ms {gains}")
                results.append(
                    {"side": side, "filter": name, "threads": threads, "ns": samples}
                )
    return results


def main(argument):
    kernels = {group: make_kernel(group) for group in GROUPS}
    print(f"bit-identical cases: {check(kernels)}")
    print(f"ymm instructions per inner loop: {assembly_report()}")
    if argument == "--check":
        return
    report = {"machine": platform.processor(), "power_start": power_status()}
    if not report["power_start"]["ac_line"]:
        raise SystemExit("On battery: connect the charger before measuring")
    report["results"] = measure(kernels)
    report["power_end"] = power_status()
    Path(argument).parent.mkdir(parents=True, exist_ok=True)
    Path(argument).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
