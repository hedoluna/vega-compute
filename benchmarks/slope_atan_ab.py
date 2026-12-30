"""Slope kernel alone, before and after the vectorizable arctangent.

``python benchmarks/slope_atan_ab.py check`` scans every
finite non-negative FP32 input of arctan-to-degrees against FP64.
``... out.json [reverse]`` alternates the 0.3.4 kernel and the variants,
with the output grid already allocated: complete calls gain less.
``polynomial`` keeps the divisions; ``no_arctan`` skips the arctangent and only
shows how much time it takes. The polynomial is Cephes ``atanf``.
"""

import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numba as nb
import numpy as np
from numba import njit, prange
from slope_ab import previous_kernel

from vega_compute.monitor import power_status

F = np.float32
LOW, HIGH = F(0.41421356237), F(2.41421356237)
QUARTER, HALF = F(np.pi / 4), F(np.pi / 2)
C0, C1 = F(8.05374449538e-2), F(-1.38776856032e-1)
C2, C3 = F(1.99777106478e-1), F(-3.33329491539e-1)
DEGREES = F(180 / np.pi)


@njit(inline="always", error_model="numpy")
def arctan_degrees(x):
    """Non-negative FP32 input, one division, no calls."""
    high, mid = x > HIGH, x > LOW
    num = F(-1) if high else (x - F(1) if mid else x)
    den = x if high else (x + F(1) if mid else F(1))
    base = HALF if high else (QUARTER if mid else F(0))
    t = num / den
    z = t * t
    return (base + ((((C0 * z + C1) * z + C2) * z + C3) * z * t + t)) * DEGREES


def variant(arctan):
    """The package kernel with another arctangent."""

    @njit(parallel=True, error_model="numpy")
    def kernel(dem, out, h):
        n0, n1 = dem.shape
        twice = h + h
        for i in prange(n0):
            above = max(np.int64(i) - 1, 0)
            below = min(np.int64(i) + 1, n0 - 1)
            dy = twice if below - above == 2 else h
            up, down, row = dem[above], dem[below], dem[i]
            for j, a, b in ((0, 0, 1), (n1 - 1, n1 - 2, n1 - 1)):
                gy = (down[j] - up[j]) / dy
                gx = (row[b] - row[a]) / h
                m = np.sqrt(gx * gx + gy * gy)
                out[i, j] = arctan_degrees(m) if arctan else m
            target = out[i, 1 : n1 - 1]
            upper, lower = up[1 : n1 - 1], down[1 : n1 - 1]
            left, right = row[: n1 - 2], row[2:]
            for j in range(target.shape[0]):
                gy = (lower[j] - upper[j]) / dy
                gx = (right[j] - left[j]) / twice
                m = np.sqrt(gx * gx + gy * gy)
                target[j] = arctan_degrees(m) if arctan else m
        return out

    return kernel


@njit(parallel=True, error_model="numpy")
def _scan(first, count, histogram):
    part = count // 64
    for block in prange(64):
        start = first + block * part
        x = np.arange(start, start + part).astype(np.int32).view(np.float32)
        exact = np.degrees(np.arctan(x.astype(np.float64)))
        want = exact.astype(np.float32).view(np.int32)
        got = np.empty((2, part), np.float32)
        for i in range(part):
            got[0, i] = np.degrees(np.arctan(x[i]))
            got[1, i] = arctan_degrees(x[i])
        for k in range(2):
            bits = got[k].view(np.int32)
            for i in range(part):
                ulp = abs(np.int64(bits[i]) - want[i])
                histogram[block, k, min(ulp, 9)] += 1


def check():
    total, size = np.zeros((2, 10), np.int64), 1 << 26
    for first in range(0, 0x7F800000, size):  # up to infinity, excluded
        histogram = np.zeros((64, 2, 10), np.int64)
        _scan(first, size, histogram)
        total += histogram.sum(axis=0)
    print("inputs by ULP error: 0, 1, ... 8, 9 or more")
    print("current   ", total[0].tolist())
    print("polynomial", total[1].tolist())
    assert arctan_degrees(F(np.inf)) == 90 and np.isnan(arctan_degrees(F(np.nan)))


def main(output, order="forward"):
    if output == "check":
        check()
        return
    kernels = {
        "current": previous_kernel("84010c9").__globals__["_slope_kernel"](),
        "polynomial": variant(True),
        "no_arctan": variant(False),
    }
    sides = (512, 1024, 2048, 4096, 8192)
    plan = [(threads, side) for threads in (16, 1) for side in sides]
    if order == "reverse":
        plan.reverse()
    report = {"order": order, "power_start": power_status(), "rows": []}
    for threads, side in plan:
        nb.set_num_threads(threads)
        grid = np.random.default_rng(42).random((side, side), dtype=np.float32)
        out = np.empty_like(grid)
        samples = {name: [] for name in kernels}
        for kernel in kernels.values():
            kernel(grid, out, F(1))
        for rep in range(60 if threads == 16 else 10):
            for name in list(kernels)[:: 1 if rep % 2 == 0 else -1]:
                start = perf_counter()
                kernels[name](grid, out, F(1))
                samples[name].append((perf_counter() - start) * 1000)
        middle = {name: median(values) for name, values in samples.items()}
        text = {
            name: f"{value:.2f} ({middle['current'] / value:.2f}x)"
            for name, value in middle.items()
        }
        print(threads, side, text, flush=True)
        report["rows"].append({"threads": threads, "side": side, "ms": samples})
    report["power_end"] = power_status()
    Path(output).write_text(json.dumps(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
