"""Rows written straight to memory hold the same bits as ordinary stores."""

import numpy as np
import pytest

pytest.importorskip("numba")

from vega_compute import chain, chain_rows, cpu_fusion, direct_store
from vega_compute.slope import _slope_kernel


@pytest.mark.parametrize("size", [0, 1, 7, 8, 9, 31, 64, 100])
@pytest.mark.parametrize("target_start", range(9))
@pytest.mark.parametrize("source_start", [0, 3])
def test_copy_fills_exactly_the_target_row(size, target_start, source_start):
    source = np.arange(120, dtype=np.float32)[source_start : source_start + size]
    memory = np.full(120, -1, np.float32)
    direct_store.copy_row(memory[target_start : target_start + size], source)
    want = np.full(120, -1, np.float32)
    want[target_start : target_start + size] = source
    np.testing.assert_array_equal(memory, want)


@pytest.mark.parametrize("shape", [(2, 2), (16, 33), (37, 50)])
def test_slope_is_the_same_with_direct_writes(shape):
    dem = np.random.default_rng(0).random(shape, np.float32) * 50
    usual, direct = np.empty_like(dem), np.empty_like(dem)
    _slope_kernel()(dem, usual, np.float32(3), False)
    _slope_kernel()(dem, direct, np.float32(3), True)
    np.testing.assert_array_equal(direct, usual)


@pytest.mark.parametrize("size", [1, chain_rows.BLOCK, 2 * chain_rows.BLOCK + 5])
@pytest.mark.parametrize("parallel", [False, True])
def test_chain_is_the_same_with_direct_writes(size, parallel):
    rng = np.random.default_rng(1)
    x, y = rng.random(size, np.float32), rng.random(size, np.float32)
    kernel = cpu_fusion._kernel(6, parallel, False)
    direct, usual = kernel(x, y, np.empty_like(x), True), kernel(x, y, np.empty_like(x))
    np.testing.assert_array_equal(direct, usual)
    np.testing.assert_array_equal(direct, chain.cpu(x, y, 6))


def test_only_outputs_larger_than_the_cache_are_written_directly():
    assert not direct_store.worthwhile(1024 * 1024 * 4)
    assert direct_store.worthwhile(2048 * 2048 * 4)
