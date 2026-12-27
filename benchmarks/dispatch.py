"""Costo del selettore a caldo, in microsecondi per chiamata."""

from timeit import repeat

import numpy as np

from vega_compute import compute


def measure(n):
    a = np.eye(n, dtype=np.float32)

    def lookup():
        return compute.selected(n, compute.PROFILE)

    def cpu():
        return compute.matmul(a, a, "cpu")

    def auto():
        return compute.matmul(a, a)

    for fn in (lookup, cpu, auto):
        fn()
        times = repeat(fn, number=100, repeat=4)
        print(n, fn.__name__, round(min(times) * 1e4, 2), "us")


if __name__ == "__main__":
    for size in (128, 512):
        measure(size)
