"""Prototype: several filter passes per row band. Not part of the package.

Usage: NUMBA_NUM_THREADS=8 python benchmarks/filter_blocking.py final 32:2,32:4
(or ``scan``). Writes ``<mode>-<threads>t.json`` in the current directory.
"""

import json
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numba
import numpy as np
from numba import njit, prange

from vega_compute.stencil import fused_stencil, stencil


@njit(fastmath=False)
def one_pass(grid, out, offsets, weights, first, last):
    height, width = grid.shape
    for i in range(first, last):
        target = out[i]
        target[:] = 0.0
        for k in range(offsets.shape[0]):
            row = min(max(i + offsets[k, 0], 0), height - 1)
            source = grid[row]
            shift = offsets[k, 1]
            weight = weights[k]
            left = min(max(-shift, 0), width)
            right = max(min(width - shift, width), left)
            for j in range(left):
                target[j] += weight * source[0]
            inner = target[left:right]
            shifted = source[left + shift : right + shift]
            for j in range(inner.shape[0]):
                inner[j] += weight * shifted[j]
            for j in range(right, width):
                target[j] += weight * source[width - 1]


@njit(fastmath=False)
def one_band(src, dst, offsets, weights, mine, a, band, t, radius):
    height = src.shape[0]
    z = min(a + band, height)
    lo = max(a - t * radius, 0)
    hi = min(z + t * radius, height)
    # first pass reads the grid, last writes the result: no band copies
    x = src[lo:hi]
    for p in range(t):
        rest = (t - 1 - p) * radius
        if p == t - 1:
            y = dst[lo:hi]
        else:
            y = mine[p % 2, : hi - lo]
        one_pass(
            x, y, offsets, weights, max(a - rest, 0) - lo, min(z + rest, height) - lo
        )
        x = y


@njit(parallel=True, fastmath=False)
def sweep(src, dst, offsets, weights, buffers, band, t, radius):
    for b in prange((src.shape[0] + band - 1) // band):
        one_band(
            src,
            dst,
            offsets,
            weights,
            buffers[numba.get_thread_id()],  # pyright: ignore[reportPrivateImportUsage]
            b * band,
            band,
            t,
            radius,
        )


def blocked(grid, offsets, weights, steps, band, depth, radius):
    src = grid.copy()
    dst = np.empty_like(grid)
    rows = band + 2 * depth * radius
    pool = numba.config.NUMBA_NUM_THREADS  # pyright: ignore
    buffers = np.empty((pool, 2, rows, grid.shape[1]), np.float32)
    done = 0
    while done < steps:
        t = min(depth, steps - done)
        sweep(src, dst, offsets, weights, buffers, band, t, radius)
        src, dst = dst, src
        done += t
    return src


off = np.array([(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)], np.int64)
box = np.full(9, 1 / 9, np.float32)
asym = np.arange(1, 10, dtype=np.float32) / 45


def cv(grid, w, steps):
    k = w.reshape(3, 3)
    out = [np.empty_like(grid), np.empty_like(grid)]
    for i in range(steps):
        grid = cv2.filter2D(
            grid, -1, k, dst=out[i % 2], borderType=cv2.BORDER_REPLICATE
        )
    return grid


def check():
    rng = np.random.default_rng(1)
    for shape in [(1, 1), (1, 9), (9, 1), (37, 53), (200, 31)]:
        g = rng.random(shape, np.float32)
        for w in (box, asym):
            for steps in (1, 3, 7):
                ref = fused_stencil(g, off, w, steps=steps)
                for band, depth in [(1, 2), (5, 3), (16, 8), (1000, 16)]:
                    got = blocked(g, off, w, steps, band, depth, 1)
                    assert np.array_equal(got, ref), (shape, steps, band, depth)
    print("bit-identical: ok", flush=True)


def timed(f):
    t = time.perf_counter()
    r = f()
    return (time.perf_counter() - t) * 1000, r


def run(side, steps, configs, reps, gpu):
    g = np.random.default_rng(0).random((side, side), np.float32)
    cases = {
        "current": lambda: fused_stencil(
            g, off, box, steps=steps, threads=numba.get_num_threads()
        )
    }
    for band, depth in configs:
        cases[f"band{band}-depth{depth}"] = lambda b=band, d=depth: blocked(
            g, off, box, steps, b, d, 1
        )
    cases["opencv"] = lambda: cv(g, box, steps)
    if gpu:
        cases["igpu"] = lambda: stencil(g, off, box, steps=steps, backend="vulkan")
    ref = cases["current"]()
    for name in list(cases):
        try:
            r = cases[name]()
        except (ImportError, RuntimeError, OSError, ValueError) as e:
            print(f"skip {name}: {e}")
            del cases[name]
            continue
        if name.startswith("band"):
            assert np.array_equal(r, ref), name
    samples = {n: [] for n in cases}
    names = list(cases)
    for i in range(reps):
        for n in names[i % len(names) :] + names[: i % len(names)]:
            samples[n].append(timed(cases[n])[0])
    print(
        f"{side}^2 x{steps}: "
        + "  ".join(f"{n}={st.median(v):.1f}" for n, v in samples.items()),
        flush=True,
    )
    return {
        "side": side,
        "steps": steps,
        "threads": numba.get_num_threads(),
        "ms": samples,
    }


if __name__ == "__main__":
    check()
    if sys.argv[1] == "scan":
        cfg = [(b, d) for b in (32, 128) for d in (1, 2, 4, 8)]
        out = [run(4096, 16, cfg, 5, False)]
    else:
        cfg = [tuple(map(int, c.split(":"))) for c in sys.argv[2].split(",")]
        out = [run(s, n, cfg, 7, True) for s in (2048, 4096, 8192) for n in (4, 16)]
    target = Path(f"{sys.argv[1]}-{numba.get_num_threads()}t.json")
    target.write_text(json.dumps(out))
