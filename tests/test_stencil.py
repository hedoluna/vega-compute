"""Generalized 2D stencil: weighted offsets, edge-replicated, policy threads."""

import numpy as np
import pytest

from vega_compute import stencil


def sample_grid(side=64, seed=5):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        rng.standard_normal((side, side)) * 100.0, dtype=np.float32
    )


def test_numpy_reference_matches_known_shift():
    grid = sample_grid(8)
    offsets = np.array([[1, 0]], dtype=np.int64)
    weights = np.array([1.0], dtype=np.float32)
    reference = stencil.numpy_stencil(grid, offsets, weights)
    expected = np.empty_like(grid)
    expected[:-1, :] = grid[1:, :]
    expected[-1, :] = grid[-1, :]  # edge replicate
    assert np.array_equal(reference, expected)


def test_parity_with_numpy_random_offsets():
    rng = np.random.default_rng(2)
    grid = sample_grid(48)
    offsets = np.array(
        [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [2, 3]], dtype=np.int64
    )
    weights = rng.standard_normal(len(offsets)).astype(np.float32)
    assert np.array_equal(
        stencil.fused_stencil(grid, offsets, weights, threads=1),
        stencil.numpy_stencil(grid, offsets, weights),
    )


def test_thread_independence():
    grid = sample_grid(32)
    offsets = np.array([[0, 0], [1, 1], [-2, 2]], dtype=np.int64)
    weights = np.array([0.5, 0.25, -0.25], dtype=np.float32)
    one = stencil.fused_stencil(grid, offsets, weights, threads=1)
    auto = stencil.fused_stencil(grid, offsets, weights)
    assert np.array_equal(one, auto)


def test_mask_restored():
    import numba as nb

    grid = sample_grid(32)
    offsets = np.array([[0, 0]], dtype=np.int64)
    before = nb.get_num_threads()
    stencil.fused_stencil(grid, offsets, np.array([1.0], dtype=np.float32), threads=2)
    assert nb.get_num_threads() == before


def test_validation():
    grid = sample_grid(16)
    offsets = np.array([[0, 0]], dtype=np.int64)
    weights = np.array([1.0], dtype=np.float32)
    # Non-contiguous input is coerced, like every slope/stencil entry point.
    sliced = np.ascontiguousarray(grid)[:, :8]
    assert np.array_equal(
        stencil.fused_stencil(sliced, offsets, weights, threads=1),
        stencil.numpy_stencil(sliced, offsets, weights),
    )
    with pytest.raises(ValueError):
        stencil.fused_stencil(grid, offsets[:0], weights[:0])
    with pytest.raises(ValueError):
        stencil.fused_stencil(grid, offsets, weights[:0])
    with pytest.raises(ValueError):
        stencil.fused_stencil(grid, offsets, weights, threads=0)


def test_integer_offsets_are_coerced():
    grid = sample_grid(32)
    offsets = np.array([[0, 0], [1, 1], [-2, 2]], dtype=np.int32)
    weights = np.array([0.5, 0.25, -0.25], dtype=np.float32)
    assert np.array_equal(
        stencil.fused_stencil(grid, offsets, weights, threads=1),
        stencil.numpy_stencil(grid, offsets, weights),
    )


@pytest.mark.gpu
def test_gpu_resident_matches_cpu():
    pytest.importorskip("wgpu")
    from vega_compute import gpu, stencil_gpu

    rng = np.random.default_rng(9)
    grid = np.ascontiguousarray(rng.standard_normal((64, 64)) * 100.0, dtype=np.float32)
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)
    weights = np.array([4.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    device = gpu.device()
    job = stencil_gpu.StencilPass(device, grid, offsets, weights)

    reference = grid
    for _ in range(3):
        reference = stencil.fused_stencil(reference, offsets, weights, threads=1)
    resident = job.resident(3)
    roundtrip = job.roundtrip(3, grid)
    # Iterated fp32 kernels accumulate in different orders on GPU and CPU:
    # relative agreement to ~1e-4 of the local magnitude is the honest bound.
    assert np.allclose(resident, reference, rtol=1e-4, atol=1e-3)
    assert np.allclose(roundtrip, reference, rtol=1e-4, atol=1e-3)


@pytest.mark.gpu
def test_gpu_restarts_after_even_passes_and_roundtrip():
    pytest.importorskip("wgpu")
    from vega_compute import gpu, stencil_gpu

    grid = np.arange(19 * 33, dtype=np.float32).reshape(19, 33)
    offsets = np.array([[1, -2]])
    weights = np.array([1.0], dtype=np.float32)
    job = stencil_gpu.StencilPass(gpu.device(), grid, offsets, weights)
    expected = grid
    for steps in range(1, 5):
        expected = stencil.numpy_stencil(expected, offsets, weights)
        np.testing.assert_array_equal(job.resident(steps), expected)
        np.testing.assert_array_equal(job.roundtrip(steps, -grid), -expected)
        np.testing.assert_array_equal(job.resident(steps), expected)


def test_offsets_must_be_integers():
    with pytest.raises(ValueError, match="integer"):
        stencil.fused_stencil(sample_grid(), np.array([[0.5, 1]]), np.ones(1))


def test_resolve_threads_policy(monkeypatch, tmp_path):
    policy_file = tmp_path / "policy.json"
    policy_file.write_text('{"policies": {"stencil_2d": 3}}', encoding="utf8")
    monkeypatch.setenv("VEGA_COMPUTE_POLICY", str(policy_file))
    grid = sample_grid(32)
    offsets = np.array([[0, 0]])
    weights = np.ones(1)
    np.testing.assert_array_equal(stencil.fused_stencil(grid, offsets, weights), grid)
    policy_file.write_text('{"policies": {"stencil_2d": 0}}', encoding="utf8")
    with pytest.raises(ValueError, match="positive integer"):
        stencil.fused_stencil(grid, offsets, weights)
