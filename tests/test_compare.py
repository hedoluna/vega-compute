"""Equal-work comparisons, complete rotations and full-grid validation."""

import json
from statistics import median

import numpy as np
import pytest

from vega_compute import compare


@pytest.fixture
def opencv():
    pytest.importorskip("numba")
    pytest.importorskip("scipy.ndimage")
    return pytest.importorskip("cv2")


def test_multipass_comparison_writes_balanced_raw_results(tmp_path, opencv):
    original = opencv.getNumThreads()
    output = tmp_path / "nested" / "comparison.json"
    compare.main(
        [
            "--side",
            "7",
            "--steps",
            "3",
            "--threads",
            "1",
            "--reps",
            "7",
            "--output",
            str(output),
        ]
    )
    assert opencv.getNumThreads() == original
    report = json.loads(output.read_text(encoding="utf8"))
    assert report["versions"]["opencv"] == opencv.__version__
    assert report["threads"]["numba"] == 1
    assert report["dtype"] == "float32"
    cases = report["cases"]
    filters = {"numpy", "cpu", "scipy.ndimage.correlate", "cv2.filter2D"}
    assert set(cases["box"]["runners"]) == filters | {
        "scipy.ndimage.uniform_filter",
        "cv2.blur",
    }
    assert set(cases["weighted"]["runners"]) == filters
    assert set(cases["slope"]["runners"]) == {"numpy.gradient", "cpu"}
    np.testing.assert_allclose(cases["box"]["kernel"], np.full((3, 3), 1 / 9))
    weights = np.array(cases["weighted"]["kernel"])
    assert not np.array_equal(weights, weights[::-1, ::-1])
    assert weights.sum() == pytest.approx(1)
    for name, case in cases.items():
        assert case["steps"] == (1 if name == "slope" else 3)
        n = len(case["runners"])
        assert 7 <= case["reps"] < 7 + n and case["reps"] % n == 0
        for stats in case["runners"].values():
            assert len(stats["samples_ns"]) == case["reps"]
            assert stats["median_ns"] == median(stats["samples_ns"])
            assert stats["first_ns"] >= 0
            assert 0 <= stats["max_abs_error"] <= (2e-5 if name == "slope" else 1e-6)


def test_border_only_error_aborts_and_restores_threads(opencv, monkeypatch):
    original = opencv.getNumThreads()
    monkeypatch.setattr(opencv, "BORDER_REPLICATE", opencv.BORDER_CONSTANT)
    with pytest.raises(ArithmeticError, match="cv2"):
        compare.benchmark(7, 1, 1, threads=1)
    assert opencv.getNumThreads() == original


@pytest.mark.parametrize("args", [(1, 1, 1), (2, 0, 1), (2, 1, 0), (2, True, 1)])
def test_invalid_workloads_rejected_before_loading_extras(args):
    with pytest.raises(ValueError):
        compare.benchmark(*args, threads=1)
