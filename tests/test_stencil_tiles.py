"""Vulkan filters that advance four steps per dispatch in workgroup memory."""

import numpy as np
import pytest

from vega_compute import stencil, stencil_gpu
from vega_compute.stencil_tiles import DEPTH, TILE, build_shader, split_steps

FILTERS = {
    "center": ([(0, 0)], [0.75]),
    "box": ([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], [1 / 9] * 9),
    "radius_2": ([(0, 0), (-2, 1), (2, -2), (1, 2)], [0.4, 0.3, 0.2, 0.05]),
    "radius_3": ([(0, 0), (-3, 1), (0, 3)], [0.5, 0.25, 0.2]),
    "far": ([(0, 0), (2**31 - 1, -(2**31))], [0.6, 0.3]),
    "repeated": ([(0, 1), (0, 1), (1, 0)], [0.5, 0.25, 0.25]),
}


@pytest.mark.parametrize(
    ("steps", "radius", "expected"),
    [
        (1, 1, (0, 1)),
        (3, 1, (0, 3)),
        (4, 1, (1, 0)),
        (7, 2, (1, 3)),
        (16, 0, (4, 0)),
        (16, 3, (0, 16)),
    ],
)
def test_steps_split_into_tiled_and_single_passes(steps, radius, expected):
    assert split_steps(steps, ((0, 0), (0, -radius))) == expected


def test_tile_fits_the_guaranteed_workgroup_memory():
    assert TILE * TILE * 4 <= 16384  # default WebGPU limit, in bytes
    _, inner = build_shader(((-2, 2),))
    assert inner == TILE - 2 * 2 * DEPTH


def test_narrow_grids_keep_small_taps_distinct():
    """Merged taps rounded differently from the CPU on a one-row grid."""
    offsets = np.array([(-1, 0), (0, 0), (1, 0), (2**31 - 1, -(2**31))])
    params = stencil_gpu._params_bytes(offsets, np.ones(4, np.float32), 200, 1)
    assert stencil_gpu._taps(params) == ((-1, 0), (0, 0), (1, 0), (2, -199))


@pytest.mark.gpu
@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("shape", [(1, 1), (1, 130), (3, 57), (57, 113), (56, 48)])
def test_every_depth_matches_the_numpy_reference(name, shape):
    pytest.importorskip("wgpu")
    offsets, weights = np.array(FILTERS[name][0]), FILTERS[name][1]
    grid = np.random.default_rng(5).random(shape, dtype=np.float32)
    for steps in (1, 4, 5, 8, 11):
        got = stencil(grid, offsets, weights, steps=steps, backend="vulkan")
        want = stencil(grid, offsets, weights, steps=steps, backend="numpy")
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)


@pytest.mark.gpu
def test_results_do_not_leak_between_calls():
    pytest.importorskip("wgpu")
    offsets, weights = FILTERS["box"]
    first, second = np.random.default_rng(6).random((2, 70, 90), dtype=np.float32)
    kept = stencil(first, offsets, weights, steps=8, backend="vulkan")
    copy = kept.copy()
    out = np.full_like(second, np.nan)
    result = stencil(second, offsets, weights, steps=5, backend="vulkan", out=out)
    assert result is out
    np.testing.assert_array_equal(kept, copy)
    np.testing.assert_array_equal(
        out, stencil(second, offsets, weights, steps=5, backend="vulkan")
    )


@pytest.mark.gpu
def test_workspace_is_warm_only_for_pipelines_already_used():
    pytest.importorskip("wgpu")
    offsets, weights = np.array(FILTERS["box"][0]), np.array(FILTERS["box"][1], "f4")
    grid = np.ones((31, 45), np.float32)
    stencil_gpu.from_host(grid, offsets, weights, 1)
    assert stencil_gpu.warm(grid.shape, offsets, weights, 3)
    assert not stencil_gpu.warm(grid.shape, offsets, weights, 4)
    stencil_gpu.from_host(grid, offsets, weights, 4)
    assert stencil_gpu.warm(grid.shape, offsets, weights, 4)
    assert stencil_gpu.warm(grid.shape, offsets, weights, 1)
    assert not stencil_gpu.warm((45, 31), offsets, weights, 1)


@pytest.mark.gpu
def test_failed_call_leaves_no_broken_workspace(monkeypatch):
    pytest.importorskip("wgpu")
    offsets, weights = np.array(FILTERS["box"][0]), np.array(FILTERS["box"][1], "f4")
    grid = np.random.default_rng(8).random((33, 47), dtype=np.float32)
    want = stencil_gpu.from_host(grid, offsets, weights, 4)

    def fail(*args):
        raise RuntimeError("device lost")

    with monkeypatch.context() as patch:
        patch.setattr(stencil_gpu._Workspace, "_encode", fail)
        with pytest.raises(RuntimeError, match="device lost"):
            stencil_gpu.from_host(grid, offsets, weights, 4)
    assert not stencil_gpu.warm(grid.shape, offsets, weights, 4)
    np.testing.assert_array_equal(
        stencil_gpu.from_host(grid, offsets, weights, 4), want
    )
