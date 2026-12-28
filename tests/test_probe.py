import numpy as np
import pytest

from vega_compute import probe


def test_paired_samples_exclude_warmup_and_verify_order():
    calls = []

    def runner(name):
        def run():
            calls.append(name)
            return np.ones(3, dtype=np.float32)

        return run

    ticks = iter(range(100))
    report = probe.measure(
        np.ones(3, dtype=np.float32),
        {"cpu": runner("c"), "gpu": runner("g")},
        3,
        lambda: next(ticks),
    )
    assert "".join(calls) == "cgcggccg"
    assert report["cpu"] == {"samples_ns": [1, 1, 1], "median_ns": 1}
    assert report["gpu"] == report["cpu"]


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1, 1, np.nan], dtype="f"),
        np.ones(1, dtype="f"),
        np.ones(3),
        np.array([1, 1, 2], dtype="f"),
    ],
)
def test_bad_result_stops_measurement(bad):
    with pytest.raises(ArithmeticError):
        probe.measure(np.ones(3, dtype="f"), {"bad": lambda: bad}, 3)


def test_first_observation_is_separate_from_warm_samples():
    reference = np.ones(1)
    ticks = iter([0, 100, 110, 115, 120, 127])
    result = probe.measure(
        reference, {"a": lambda: reference}, 2, ticks.__next__, report_first=True
    )
    assert result["a"] == {"first_ns": 100, "median_ns": 6, "samples_ns": [5, 7]}


def test_invalid_reps():
    with pytest.raises(ValueError):
        probe.measure(np.ones(3), {}, 0)
