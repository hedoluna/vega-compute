import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vega_compute import cpu_fusion
from vega_compute.chain import cpu


def test_lazy_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from vega_compute import cpu_fusion, fusion; assert 'numba' not in sys.modules and 'wgpu' not in sys.modules",
        ],
        cwd=Path(__file__).resolve().parents[1] / "src",
        check=True,
    )


@pytest.mark.parametrize("steps", [False, 0, 17, 1.5])
def test_bad_depth(steps):
    with pytest.raises(ValueError):
        cpu_fusion.run(
            np.ones(4, dtype="f"), np.ones(4, dtype="f"), steps, parallel=False
        )


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(3, dtype="f"),
        np.ones(4),
        np.ones((2, 2), dtype="f"),
        np.ones(8, dtype="f")[::2],
    ],
)
def test_bad_vectors(bad):
    with pytest.raises(ValueError):
        cpu_fusion.run(np.ones(4, dtype="f"), bad, 2, parallel=True)


@pytest.mark.parametrize("steps", [1, 6, 16])
@pytest.mark.parametrize("parallel", [False, True])
def test_numerics(steps, parallel):
    pytest.importorskip("numba")
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(257, dtype=np.float32) for _ in range(2))
    x[:8] = np.float32(-4 * (1 - 0.8**steps)) * y[:8]
    x[8:16] = -4 * y[8:16]
    original = x.copy(), y.copy()
    expected = cpu(x, y, steps)
    result = cpu_fusion.run(x, y, steps, parallel=parallel)
    assert result.dtype == np.float32 and result.flags.writeable
    assert not np.shares_memory(result, x) and not np.shares_memory(result, y)
    np.testing.assert_array_equal(result, expected)
    result.fill(0)
    np.testing.assert_array_equal(x, original[0])
    np.testing.assert_array_equal(y, original[1])
    np.testing.assert_array_equal(
        cpu_fusion.run(x, y, steps, parallel=parallel), expected
    )


@pytest.mark.gpu
def test_cpu_report(tmp_path):
    import json

    from vega_compute import fusion, gpu

    numba = pytest.importorskip("numba")
    pytest.importorskip("wgpu")
    try:
        gpu.adapter()
    except RuntimeError:
        pytest.skip("Vulkan unavailable")
    path = tmp_path / "report.json"
    threads = numba.get_num_threads()
    fusion.main(
        [
            "--compare-cpu",
            "--reverse",
            "--sizes",
            "257",
            "--steps",
            "6",
            "--reps",
            "5",
            "--output",
            str(path),
        ]
    )
    report = json.loads(path.read_text())
    assert report["jit"]["threads"] == threads == numba.get_num_threads()
    assert report["jit"]["version"] == numba.__version__
    assert report["jit"]["threading_layer"] == numba.threading_layer()
    row = report["sizes"]["257"]["6"]
    assert list(row) == [
        "fused_view",
        "fused_copy",
        "jit_parallel",
        "jit_serial",
        "cpu",
    ]
    for name in ("jit_parallel", "jit_serial"):
        assert len(row[name]["samples_ns"]) == 5
        assert row[name]["max_abs_error"] == 0
