"""Fused slope chain: parity with the NumPy chain and thread policy."""

import numpy as np
import pytest

from vega_compute import slope
from vega_compute.calibrate import numpy_slope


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


def max_ulp(a, b):
    """Distance in representable FP32 values; NaN positions must already match."""
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    valid = ~np.isnan(a)
    left, right = (x[valid].view(np.int32).astype(np.int64) for x in (a, b))
    return int(np.abs(left - right).max(initial=0))


@pytest.mark.parametrize(
    "shape", [(2, 2), (2, 9), (9, 2), (3, 3), (3, 17), (17, 3), (65, 47)]
)
@pytest.mark.parametrize("cell_size", [0.1, 1.0, 26.7183544454635, -2.0])
def test_every_row_and_column_matches_numpy_gradient(shape, cell_size):
    rng = np.random.default_rng(11)
    for scale in (1e-3, 1.0, 1e6):
        dem = (rng.standard_normal(shape) * scale).astype(np.float32)
        ref = numpy_slope(dem, np.float32(cell_size))
        assert max_ulp(slope.fused_slope(dem, cell_size), ref) <= 4


@pytest.mark.parametrize("cell_size", [0.0, np.inf, np.nan])
def test_degenerate_cell_sizes_follow_numpy(cell_size):
    dem = sample_dem(5, 6)
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = numpy_slope(dem, np.float32(cell_size))
    assert max_ulp(slope.fused_slope(dem, cell_size), ref) <= 4


@pytest.mark.parametrize("position", [(0, 0), (2, 3), (4, 5), (0, 3), (2, 0)])
def test_non_finite_samples_spread_like_numpy(position):
    for value in (np.nan, np.inf):
        dem = sample_dem(5, 6)
        dem[position] = value
        with np.errstate(invalid="ignore"):
            ref = numpy_slope(dem, np.float32(3))
        assert max_ulp(slope.fused_slope(dem, 3.0), ref) <= 4


def test_arctangent_within_three_ulp_of_double_precision():
    """Random FP32 bit patterns cover every magnitude; the ends are explicit."""
    from numba import njit

    bits = np.random.default_rng(7).integers(0, 0x7F800000, 200_000, dtype=np.int32)
    edges = np.array([0.0, 0.41421357, 2.4142137, 3.4e38, np.inf], np.float32)
    x = np.concatenate([bits.view(np.float32), edges])
    arctan = njit(error_model="numpy")(slope._arctan_degrees)
    got = np.array([arctan(value) for value in x], np.float32)
    exact = np.degrees(np.arctan(x.astype(np.float64))).astype(np.float32)
    assert max_ulp(got, exact) <= 3
    assert got[-1] == 90
    assert np.isnan(arctan(np.float32(np.nan)))
