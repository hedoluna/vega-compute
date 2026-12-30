"""``out=`` on slope and filters: same results, written where the caller asks."""

import numpy as np
import pytest

from vega_compute import fused_slope, fused_stencil, stencil

OFFSETS = np.array([[0, 0], [-1, 0], [0, 1], [2, -1]])
WEIGHTS = np.array([0.4, 0.3, 0.2, 0.1], np.float32)


def grid(shape=(37, 53), seed=3):
    return np.random.default_rng(seed).random(shape, dtype=np.float32)


CALLS = {
    "slope": lambda g, **k: fused_slope(g, 3.0, **k),
    "fused_stencil": lambda g, **k: fused_stencil(g, OFFSETS, WEIGHTS, **k),
    "stencil_auto": lambda g, **k: stencil(g, OFFSETS, WEIGHTS, **k),
    "stencil_numpy": lambda g, **k: stencil(g, OFFSETS, WEIGHTS, backend="numpy", **k),
}
every_call = pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)


@every_call
def test_result_is_written_to_the_given_grid(call):
    source = grid()
    before = source.copy()
    out = np.full_like(source, np.nan)
    assert call(source, out=out) is out
    np.testing.assert_array_equal(out, call(source))
    np.testing.assert_array_equal(source, before)


@pytest.mark.parametrize("steps", [1, 2, 3, 4])
@pytest.mark.parametrize("backend", ["cpu", "numpy", "auto"])
def test_odd_and_even_steps_end_in_the_given_grid(backend, steps):
    source = grid()
    out = np.full_like(source, np.nan)
    options = {"steps": steps, "backend": backend}
    assert stencil(source, OFFSETS, WEIGHTS, out=out, **options) is out
    np.testing.assert_array_equal(out, stencil(source, OFFSETS, WEIGHTS, **options))


@every_call
def test_reused_grid_keeps_nothing_from_the_previous_call(call):
    out = np.empty((37, 53), np.float32)
    call(grid(seed=1), out=out)
    call(grid(seed=2), out=out)
    np.testing.assert_array_equal(out, call(grid(seed=2)))


def read_only(shape):
    out = np.empty(shape, np.float32)
    out.flags.writeable = False
    return out


@every_call
@pytest.mark.parametrize(
    "make",
    [
        lambda g: np.empty((g.shape[0], g.shape[1] + 1), np.float32),
        lambda g: np.empty(g.shape, np.float64),
        lambda g: np.empty((g.shape[0], g.shape[1] * 2), np.float32)[:, ::2],
        lambda g: read_only(g.shape),
        lambda g: g.tolist(),
        lambda g: g,
    ],
    ids=["shape", "dtype", "strides", "read_only", "list", "same_as_input"],
)
def test_unusable_grids_are_refused_before_any_work(call, make):
    source = grid()
    before = source.copy()
    with pytest.raises(ValueError, match="out"):
        call(source, out=make(source))
    np.testing.assert_array_equal(source, before)


@every_call
def test_partly_overlapping_grid_is_refused(call):
    memory = grid((40, 53))
    with pytest.raises(ValueError, match="out"):
        call(memory[:37], out=memory[3:])


@pytest.mark.gpu
@pytest.mark.parametrize("steps", [1, 2])
def test_vulkan_result_is_copied_to_the_given_grid(steps):
    pytest.importorskip("wgpu")
    source = grid()
    out = np.full_like(source, np.nan)
    options = {"steps": steps, "backend": "vulkan"}
    assert stencil(source, OFFSETS, WEIGHTS, out=out, **options) is out
    np.testing.assert_array_equal(out, stencil(source, OFFSETS, WEIGHTS, **options))
