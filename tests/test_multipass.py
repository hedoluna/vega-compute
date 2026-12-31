"""Repeated filters must not overwrite inputs or expose reusable work buffers."""

import numpy as np
import pytest

from vega_compute import fused_stencil, stencil
from vega_compute.stencil import numpy_stencil

OFFSETS = np.array([[-1, 0], [1, -2], [0, 0]])
WEIGHTS = np.array([0.25, 0.25, 0.5], dtype=np.float32)


def reference(grid, steps):
    for _ in range(steps):
        grid = numpy_stencil(grid, OFFSETS, WEIGHTS)
    return grid


@pytest.mark.parametrize("steps", [1, 2, 3, 8])
@pytest.mark.parametrize("backend", ["numpy", "cpu", "auto"])
def test_repeated_shift_preserves_source(steps, backend):
    grid = np.arange(60).reshape(5, 12)[:, ::2]
    saved = grid.copy()
    result = stencil(grid, OFFSETS, WEIGHTS, steps=steps, backend=backend)
    np.testing.assert_array_equal(result, reference(saved, steps), strict=True)
    np.testing.assert_array_equal(grid, saved)


@pytest.mark.parametrize(("steps", "grids"), [(7, 1), (40, 2)])
def test_cpu_uses_at_most_two_grids_and_restores_mask(monkeypatch, steps, grids):
    import numba as nb

    grid = np.arange(12, dtype=np.float32).reshape(3, 4)
    original = grid.copy()
    previous = nb.get_num_threads()
    expected = reference(grid, steps)
    # Warm the JIT before counting just the application's full-size allocations.
    fused_stencil(grid, OFFSETS, WEIGHTS, threads=1)
    allocate = np.empty_like
    allocated = []

    def record(array, *args, **kwargs):
        out = allocate(array, *args, **kwargs)
        if out.shape == grid.shape:
            allocated.append(out)
        return out

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty_like", record)
        result = fused_stencil(grid, OFFSETS, WEIGHTS, steps=steps, threads=1)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(grid, original)
    assert len(allocated) == grids
    assert nb.get_num_threads() == previous


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_invalid_steps_before_device_access(steps):
    with pytest.raises(ValueError, match="steps"):
        stencil([[1]], OFFSETS, WEIGHTS, steps=steps, backend="vulkan")


def test_no_silent_fallback_for_invalid_options():
    with pytest.raises(ValueError, match="backend"):
        stencil([[1]], OFFSETS, WEIGHTS, backend="unknown")
    with pytest.raises(ValueError, match="threads"):
        stencil([[1]], OFFSETS, WEIGHTS, backend="numpy", threads=2)
    with pytest.raises(ValueError, match="offsets"):
        stencil([[1]], np.zeros((17, 2), dtype=int), np.ones(17), backend="vulkan")


@pytest.mark.gpu
def test_host_gpu_odd_even_strides_and_changed_weights():
    pytest.importorskip("wgpu")
    from vega_compute import gpu, stencil_gpu

    grid = np.arange(19 * 66, dtype=np.float32).reshape(19, 66)[:, ::2]
    with pytest.raises(ValueError, match="offsets"):
        stencil_gpu.StencilPass(
            gpu.device(),
            np.ascontiguousarray(grid),
            np.zeros((17, 2), dtype=int),
            np.ones(17),
        )
    job = stencil_gpu.StencilPass(
        gpu.device(), np.ascontiguousarray(grid), OFFSETS, WEIGHTS
    )
    retained = stencil(grid, OFFSETS, WEIGHTS, steps=2, backend="vulkan")
    for steps in (1, 2, 5, 8):
        expected = reference(grid, steps)
        result = stencil(-grid, OFFSETS, WEIGHTS, steps=steps, backend="vulkan")
        np.testing.assert_array_equal(result, -expected)
        np.testing.assert_array_equal(job.upload_once(steps, -grid), -expected)
        np.testing.assert_array_equal(job.resident(steps), expected)
    changed = stencil(grid, OFFSETS, [0.0, 0.0, 1.0], steps=2, backend="vulkan")
    np.testing.assert_array_equal(changed, grid)
    np.testing.assert_array_equal(retained, reference(grid, 2))
