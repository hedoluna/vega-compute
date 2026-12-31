"""Filter passes in cache-sized tiles: bit-identical to one pass at a time."""

import numpy as np
import pytest

pytest.importorskip("numba")

from vega_compute import fused_stencil, stencil_rows
from vega_compute.stencil import numpy_stencil

BOX = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
FILTERS = {
    "one": [(0, 0)],
    "shift": [(1, -1)],
    "three": [(0, 0), (-1, 0), (0, 1)],
    "cross": [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
    "box": BOX,
    "radius_2": [(0, 0), (-2, 1), (2, -2), (1, 2), (0, -1), (0, -1)],
    "radius_4": [(4, -4), (-4, 4), (0, 0)],
}
SHAPES = [(1, 1), (1, 90), (90, 1), (3, 57), (33, 40), (70, 131)]


def case(name, shape, seed=0):
    rng = np.random.default_rng(seed)
    offsets = np.array(FILTERS[name], np.int64)
    weights = rng.random(len(offsets), np.float32) - np.float32(0.4)
    return rng.standard_normal(shape, np.float32), offsets, weights


@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("steps", [1, 2, 5, 16, 19])
def test_public_filter_matches_numpy(name, shape, steps):
    grid, offsets, weights = case(name, shape)
    want = numpy_stencil(grid, offsets, weights, steps=steps)
    got = fused_stencil(grid, offsets, weights, steps=steps)
    np.testing.assert_array_equal(got, want, strict=True)


@pytest.mark.parametrize("name", ["cross", "radius_2"])
@pytest.mark.parametrize("layout", [(1, 1), (3, 1), (1, 4), (5, 7)])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("depth", [1, 6])
def test_any_tile_layout_gives_the_same_result(name, layout, direct, depth):
    grid, offsets, weights = case(name, (61, 83))
    out = np.full_like(grid, np.nan)
    bands, columns = layout
    stencil_rows.kernel(grid, out, offsets, weights, depth, bands, columns, direct)
    want = numpy_stencil(grid, offsets, weights, steps=depth)
    np.testing.assert_array_equal(out, want)


def test_uncompiled_kernel_matches():
    grid, offsets, weights = case("cross", (9, 11))
    out = np.empty_like(grid)
    stencil_rows.kernel.py_func(grid, out, offsets, weights, 3, 2, 2, False)
    np.testing.assert_array_equal(out, numpy_stencil(grid, offsets, weights, steps=3))


def test_special_values_spread_as_in_numpy():
    grid, offsets, weights = case("box", (40, 50))
    grid[3, 4], grid[20, 49], grid[39, 0] = np.nan, np.inf, -0.0
    with np.errstate(invalid="ignore"):
        want = numpy_stencil(grid, offsets, weights, steps=4)
    got = fused_stencil(grid, offsets, weights, steps=4)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(want))


@pytest.mark.parametrize("steps", [1, 2, 7, 16, 17, 40])
@pytest.mark.parametrize("radius", [0, 1, 2, 4])
def test_passes_add_up_and_stay_even(steps, radius):
    depths = stencil_rows.depths(steps, radius)
    assert sum(depths) == steps
    assert max(depths) - min(depths) <= 1
    assert max(depths) * max(radius, 1) <= stencil_rows.MAX_HALO


@pytest.mark.parametrize("side", [1, 100, 512, 3000, 8192])
@pytest.mark.parametrize(("radius", "depth"), [(1, 1), (1, 16), (4, 4)])
@pytest.mark.parametrize("threads", [1, 6, 16])
def test_tiles_fit_in_cache_and_fill_the_threads(side, radius, depth, threads):
    bands, columns = stencil_rows.layout((side, side), radius, depth, threads)
    assert 1 <= bands <= side
    assert 1 <= columns <= side
    halo = 2 * (depth + 1) * radius
    rows = depth * (2 * radius + 1)
    assert rows * (side / columns + halo) * 4 <= 1.05 * stencil_rows.TILE_BYTES
    if side >= 3000:
        assert bands * columns % threads == 0


@pytest.mark.parametrize("steps", [1, 3])
def test_grid_larger_than_the_cache(steps):
    grid, offsets, weights = case("box", (1500, 1501))
    np.testing.assert_array_equal(
        fused_stencil(grid, offsets, weights, steps=steps),
        numpy_stencil(grid, offsets, weights, steps=steps),
    )


def test_wide_filters_use_the_plain_kernel(monkeypatch):
    def unexpected(*args):
        raise AssertionError("tiled kernel used")

    monkeypatch.setattr(stencil_rows, "kernel", unexpected)
    grid = np.random.default_rng(1).random((30, 30), np.float32)
    offsets, weights = np.array([(0, 0), (5, -40)]), np.array([0.5, 0.5], np.float32)
    np.testing.assert_array_equal(
        fused_stencil(grid, offsets, weights, steps=3),
        numpy_stencil(grid, offsets, weights, steps=3),
    )
