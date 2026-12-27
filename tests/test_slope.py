"""Fused slope chain: parity with the NumPy chain and thread policy."""

import numpy as np
import pytest

from vega_compute import slope


def reference(dem, cell_size):
    """The calculate_slope NumPy chain: gradient, square, add, sqrt, arctan."""
    gx, gy = np.gradient(dem, cell_size, cell_size)
    np.square(gx, out=gx)
    np.square(gy, out=gy)
    np.add(gx, gy, out=gx)
    np.sqrt(gx, out=gx)
    np.arctan(gx, out=gx)
    np.degrees(gx, out=gx)
    return gx


def sample_dem(height=64, width=48, seed=42):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.standard_normal((height, width)) * 100.0).astype(
        np.float32
    )


def test_parity_with_numpy_chain():
    dem = sample_dem()
    cell_size = 26.7183544454635
    out = slope.fused_slope(dem, cell_size)
    ref = reference(dem, cell_size)
    assert out.shape == dem.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert np.allclose(out, ref, atol=1e-6, rtol=1e-5)
    assert float(np.max(np.abs(out - ref))) <= 2e-5


def test_non_contiguous_input_made_contiguous():
    base = sample_dem(32, 48)
    view = base[::2, ::4]
    out = slope.fused_slope(view, 10.0)
    ref = reference(np.ascontiguousarray(view), 10.0)
    assert np.allclose(out, ref, atol=1e-6, rtol=1e-5)


def test_degenerate_shapes_rejected():
    with pytest.raises(ValueError):
        slope.fused_slope(np.zeros((2,), dtype=np.float32), 1.0)
    with pytest.raises(ValueError):
        slope.fused_slope(np.zeros((2, 1), dtype=np.float32), 1.0)


def test_thread_resolution(tmp_path, monkeypatch):
    # Isolated environment: the default policy must not depend on the machine.
    monkeypatch.setenv("VEGA_COMPUTE_POLICY", str(tmp_path / "absent.json"))
    limit = slope.thread_limit()
    assert slope.resolve_threads(None) == min(slope.DEFAULT_THREADS, limit)
    assert slope.resolve_threads(1) == 1
    assert slope.resolve_threads(limit) == limit
    with pytest.raises(ValueError):
        slope.resolve_threads(0)
    with pytest.raises(ValueError):
        slope.resolve_threads(limit + 1)
    with pytest.raises(ValueError):
        slope.resolve_threads(2.5)


def test_thread_mask_restored():
    import numba as nb

    before = nb.get_num_threads()
    dem = sample_dem()
    slope.fused_slope(dem, 10.0, threads=1)
    assert nb.get_num_threads() == before


def test_result_independent_of_thread_count():
    dem = sample_dem(seed=7)
    single = slope.fused_slope(dem, 10.0, threads=1)
    every = slope.fused_slope(dem, 10.0)
    assert np.allclose(single, every, rtol=0.0, atol=0.0)
