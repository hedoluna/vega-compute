"""Run the public kernels without importing implementation modules."""

import subprocess
import sys
from pathlib import Path

import pytest

import vega_compute


def test_kernels_run_from_top_level():
    import numpy as np

    rng = np.random.default_rng(1)
    dem = np.ascontiguousarray(rng.standard_normal((16, 16)) * 50.0, dtype=np.float32)
    slope = vega_compute.fused_slope(dem, 10.0, threads=1)
    gy, gx = np.gradient(dem, 10.0)
    np.testing.assert_allclose(
        slope, np.degrees(np.arctan(np.hypot(gx, gy))), atol=2e-5
    )
    shifted = vega_compute.fused_stencil(dem, np.array([[0, 1]]), np.ones(1), threads=1)
    np.testing.assert_array_equal(shifted[:, :-1], dem[:, 1:])

    x = np.ascontiguousarray(rng.standard_normal(64).astype(np.float32))
    y = x.copy()
    chained = vega_compute.fused_chain(x, y, 2, threads=1)
    np.testing.assert_array_equal(chained, 1.25 * (1.25 * x + y) + y)


@pytest.mark.parametrize(
    ("command", "required_option"),
    [
        ("cold", "--sides"),
        ("diff", "--fail-on-regression"),
        ("tune-profile", "--confirm"),
    ],
)
def test_cli_subcommands_show_their_own_help(command, required_option):
    result = subprocess.run(
        [sys.executable, "-m", "vega_compute", command, "--help"],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert required_option in result.stdout
