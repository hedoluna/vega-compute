"""Repeated filters on the CPU, several passes per cache-sized tile.

One pass at a time reads the whole grid from memory again for every pass. Here
each thread takes a tile and runs up to ``MAX_HALO`` passes over it, keeping
only the last ``2 * radius + 1`` rows of each pass: that is all the next pass
needs. A tile recomputes the neighbors' margin instead of waiting for them.
Taps are added in the same order as in the plain kernel, so the results are
the same bit for bit.
"""

import numpy as np
from numba import njit, prange

from .direct_store import copy_row, fence, worthwhile

MAX_RADIUS = 4
MAX_HALO = 16
# Half of the 512 KiB L2 cache of a Zen 2 core, which two threads share.
TILE_BYTES = 256 << 10
TILE_ROWS = 256


def depths(steps: int, radius: int) -> list[int]:
    """Passes per sweep: as few sweeps as the halo allows, evenly filled."""
    sweeps = -(-steps // (MAX_HALO // max(radius, 1)))
    small, larger = divmod(steps, sweeps)
    return [small + (i < larger) for i in range(sweeps)]


def layout(shape, radius: int, depth: int, threads: int) -> tuple[int, int]:
    """Row bands and columns: rows in L2, tiles a multiple of the threads."""
    height, width = shape
    halo = 2 * (depth + 1) * radius
    row_bytes = 4 * depth * (2 * radius + 1)
    columns = min(-(-width // (TILE_BYTES // row_bytes - halo)), width)
    bands = max(-(-height // TILE_ROWS), 1)
    while bands * columns % threads:
        bands += 1
    # Short grids: do not let the recomputed margins outweigh the tile.
    return min(bands, max(height // max(2 * depth * radius, 1), 1)), columns


@njit(inline="never", fastmath=False, cache=True, nogil=True)
def _add_four(target, first, a, b, c, d, wa, wb, wc, wd):
    zero = np.float32(0)
    if first:
        for j in range(target.shape[0]):
            s = ((zero + wa * a[j]) + wb * b[j]) + wc * c[j]
            target[j] = s + wd * d[j]
    else:
        for j in range(target.shape[0]):
            s = ((target[j] + wa * a[j]) + wb * b[j]) + wc * c[j]
            target[j] = s + wd * d[j]


@njit(inline="never", fastmath=False, cache=True, nogil=True)
def _add_one(target, a, wa):
    for j in range(target.shape[0]):
        target[j] += wa * a[j]


@njit(fastmath=False, cache=True, nogil=True)
def _filter_row(target, rows, y, height, lo, offsets, weights):
    """Row ``y`` of the next pass from the circular buffer of the previous one."""
    ring, taps, hi = rows.shape[0], offsets.shape[0], lo + target.shape[0]

    def tap(k):
        row = min(max(y + offsets[k, 0], 0), height - 1) % ring
        shift = offsets[k, 1]
        return rows[row, lo + shift : hi + shift]

    k = 0
    if taps < 4:
        target[:] = 0
    while k + 4 <= taps:
        a, b, c, d = tap(k), tap(k + 1), tap(k + 2), tap(k + 3)
        w = weights[k : k + 4]
        _add_four(target, k == 0, a, b, c, d, w[0], w[1], w[2], w[3])
        k += 4
    while k < taps:
        _add_one(target, tap(k), weights[k])
        k += 1


@njit(inline="always")
def _replicate(row, first, last, radius):
    """Repeat the grid's edge samples, where this tile reaches them."""
    for c in range(max(0, first - radius), first):
        row[c] = row[first]
    for c in range(last + 1, min(row.shape[0], last + 1 + radius)):
        row[c] = row[last]


@njit(parallel=True, fastmath=False, cache=True)
def kernel(grid, out, offsets, weights, depth, bands, columns, direct):
    """``depth`` passes from ``grid`` to ``out`` in ``bands * columns`` tiles."""
    height, width = grid.shape
    radius = np.abs(offsets).max()
    ring, halo = 2 * radius + 1, depth * radius
    for tile in prange(bands * columns):
        band, column = np.int64(tile) // columns, np.int64(tile) % columns
        y0, y1 = height * band // bands, height * (band + 1) // bands
        x0, x1 = width * column // columns, width * (column + 1) // columns
        # Buffer column c is grid column c + base. The extra 16 keep rows
        # off multiples of 4096 bytes, which confuse store forwarding.
        base = x0 - halo - radius
        size = (x1 - x0 + 2 * (halo + radius) + 15) // 16 * 16 + 16
        rows = np.empty((depth, ring, size), np.float32)
        final = np.empty(x1 - x0 if direct else 0, np.float32)
        first, last = -base, width - 1 - base
        for newest in range(max(0, y0 - halo), y1 + halo):
            if newest < height:
                row = rows[0, newest % ring]
                lo, hi = max(0, first), min(x1 + halo + radius - base, last + 1)
                row[lo:hi] = grid[newest, lo + base : hi + base]
                _replicate(row, first, last, radius)
            for level in range(1, depth + 1):
                y = newest - level * radius
                margin = (depth - level) * radius
                if y < max(0, y0 - margin) or y >= min(height, y1 + margin):
                    continue
                previous = rows[level - 1]
                if level < depth:
                    lo = max(x0 - margin - base, first)
                    hi = min(x1 + margin - base, last + 1)
                    row = rows[level, y % ring]
                    _filter_row(row[lo:hi], previous, y, height, lo, offsets, weights)
                    _replicate(row, first, last, radius)
                    continue
                target = final if direct else out[y, x0:x1]
                _filter_row(target, previous, y, height, x0 - base, offsets, weights)
                if direct:
                    copy_row(out[y, x0:x1], final)
        if direct:
            fence()


def useful(radius: int, steps: int, nbytes: int) -> bool:
    """Near taps only; a single pass gains only from the direct writes."""
    return radius <= MAX_RADIUS and (steps > 1 or worthwhile(nbytes))


def sweep(grid, out, offsets, weights, radius, depth, threads):
    """One call of the kernel with the layout chosen for this grid."""
    bands, columns = layout(grid.shape, radius, depth, threads)
    direct = worthwhile(out.nbytes)
    kernel(grid, out, offsets, weights, depth, bands, columns, direct)
