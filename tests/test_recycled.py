"""Output grids reuse the memory of results nobody can reach any more."""

import gc
import threading

import numpy as np
import pytest

from vega_compute import fused_chain, fused_slope, fused_stencil, recycled, stencil

SHAPE = (512, 640)
OFFSETS = np.array([[0, 0], [-1, 0], [0, 1]])
WEIGHTS = np.array([0.5, 0.3, 0.2], np.float32)


@pytest.fixture(autouse=True)
def empty_store():
    recycled.clear()
    yield
    recycled.clear()


def address(array):
    return array.__array_interface__["data"][0]


def test_grid_is_an_ordinary_writable_fp32_array():
    grid = recycled.empty(SHAPE)
    assert type(grid) is np.ndarray
    assert grid.dtype == np.float32 and grid.shape == SHAPE
    assert grid.flags.c_contiguous and grid.flags.writeable and grid.flags.aligned


def test_memory_is_used_again_once_the_grid_is_gone():
    grid = recycled.empty(SHAPE)
    first = address(grid)
    del grid
    assert address(recycled.empty(SHAPE)) == first


@pytest.mark.parametrize(
    "keep",
    [
        lambda g: g,
        lambda g: g[3],
        lambda g: g[::2, 1:].T,
        lambda g: g.reshape(-1)[5:],
        lambda g: g.view(np.int32),
        lambda g: memoryview(g),
        lambda g: np.frombuffer(g, np.uint8),
        lambda g: g.flat,
        lambda g: np.asarray(g).ctypes,
        lambda g: g.view(np.ma.MaskedArray),
        lambda g: np.lib.stride_tricks.sliding_window_view(g, (3, 3)),
    ],
    ids=[
        "grid",
        "row",
        "strided",
        "flat",
        "view",
        "memoryview",
        "buffer",
        "iterator",
        "ctypes",
        "masked",
        "windows",
    ],
)
def test_memory_still_reachable_is_never_used_again(keep):
    grid = recycled.empty(SHAPE)
    first, kept = address(grid), keep(grid)
    del grid
    gc.collect()
    others = [recycled.empty(SHAPE) for _ in range(4)]
    assert first not in [address(other) for other in others]
    del kept, others


def test_other_sizes_do_not_share_memory():
    grid = recycled.empty(SHAPE)
    del grid
    other = recycled.empty((SHAPE[0] + 1, SHAPE[1]))
    other.fill(1)
    assert other.shape == (SHAPE[0] + 1, SHAPE[1])


def test_same_size_in_another_shape_uses_the_memory_again():
    grid = recycled.empty(SHAPE)
    first = address(grid)
    del grid
    assert address(recycled.empty(SHAPE[::-1])) == first


def test_memory_kept_aside_is_limited():
    grids = [recycled.empty(SHAPE) for _ in range(10)]
    del grids
    assert recycled.held_bytes() == recycled.KEPT * 4 * SHAPE[0] * SHAPE[1]
    recycled.clear()
    assert recycled.held_bytes() == 0


def test_small_and_very_large_grids_are_not_kept():
    small = recycled.empty((8, 8))
    large = recycled.empty((1, recycled.MAX_BYTES // 4 + 1))
    del small, large
    assert recycled.held_bytes() == 0


CALLS = {
    "slope": lambda g: fused_slope(g, 3.0),
    "one_pass": lambda g: fused_stencil(g, OFFSETS, WEIGHTS),
    "two_grids": lambda g: fused_stencil(g, OFFSETS, WEIGHTS, steps=40),
    "chain": lambda g: fused_chain(g.ravel(), g.ravel()[::-1].copy(), 3).reshape(SHAPE),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_results_kept_by_the_caller_do_not_change(call):
    pytest.importorskip("numba")
    rng = np.random.default_rng(0)
    grids = [rng.random(SHAPE, np.float32) for _ in range(5)]
    kept = [call(grid) for grid in grids]
    copies = [result.copy() for result in kept]
    rows = [call(grid)[7] for grid in grids]
    for grid, result, copy, row in zip(grids, kept, copies, rows, strict=True):
        np.testing.assert_array_equal(result, copy)
        np.testing.assert_array_equal(row, copy[7])
        np.testing.assert_array_equal(call(grid), copy)


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_repeated_calls_settle_on_the_same_memory(call):
    pytest.importorskip("numba")
    grid = np.random.default_rng(0).random(SHAPE, np.float32)
    seen = set()
    for _ in range(12):
        result = call(grid)
        seen.add(address(result))
    assert len(seen) <= 3


@pytest.mark.gpu
def test_vulkan_results_use_freed_memory_and_kept_ones_do_not_change():
    pytest.importorskip("wgpu")
    grid = np.random.default_rng(0).random(SHAPE, np.float32)
    kept = stencil(grid, OFFSETS, WEIGHTS, backend="vulkan")
    copy = kept.copy()
    temporary = stencil(grid + 1, OFFSETS, WEIGHTS, backend="vulkan")
    first = address(temporary)
    del temporary
    assert address(stencil(grid + 2, OFFSETS, WEIGHTS, backend="vulkan")) == first
    np.testing.assert_array_equal(kept, copy)


def test_threads_never_receive_the_same_memory():
    failures = []

    def work(value):
        for turn in range(200):
            grid = recycled.empty(SHAPE)
            grid.fill(value + turn)
            if grid.min() != value + turn or grid.max() != value + turn:
                failures.append((value, turn))

    threads = [threading.Thread(target=work, args=(k * 1000,)) for k in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures
