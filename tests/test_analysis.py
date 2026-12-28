import numpy as np
import pytest

from vega_compute import analysis, probe, report


def test_uncertainty_percentiles_drift_and_order():
    sequence = list(range(1, 21))
    stats = analysis.describe(sequence)
    assert stats["p50_ns"] == 10.5
    assert stats["p90_ns"] == pytest.approx(18.1)
    assert stats["p95_ns"] == pytest.approx(19.05)
    lo, hi = stats["ci95_ns"]
    assert lo < 10.5 < hi and stats["drift_pct"] > 100
    assert not stats["reliable"]
    varied = analysis.describe([10, 20] * 8, period=2, position=1)
    assert varied["order_effect_pct"] > 60 and varied["drift_pct"] == 0
    assert not varied["reliable"]
    assert analysis.describe([15] * 10)["reliable"]
    assert not analysis.describe([0] * 10)["reliable"]
    assert not analysis.describe([1] * 7)["reliable"]


def test_bootstrap_preserves_pairing_and_requires_evidence():
    values = np.arange(10, 50, 2)
    result = analysis.paired(values, values * 2)
    assert result["ci95"] == [2.0, 2.0] and result["confirmed"]
    assert not analysis.paired([9] * 12, [10] * 12)["confirmed"]
    assert not analysis.paired([1] * 4, [10] * 4)["confirmed"]
    assert not analysis.paired([0] * 20, [10] * 20)["confirmed"]
    with pytest.raises(ValueError):
        analysis.paired([10], [10, 20])


def test_inconclusive_win_and_protocol_identity():
    def case(order, seed=3):
        return report.record_case(
            "box",
            "512x512",
            1,
            {
                n: {"samples_ns": [100] * 12 if n == "cpu" else [10] * 6 + [40] * 6}
                for n in order
            },
            protocol={"seed": seed},
            reference="cpu",
        )

    first = case(["gpu", "cpu"])
    assert first["protocol_id"] != case(["cpu", "gpu"])["protocol_id"]
    assert first["protocol_id"] != case(["gpu", "cpu"], 2)["protocol_id"]
    assert not first["runners"]["gpu"]["paired"]["confirmed"]
    assert analysis.protocol_id({"a": 2, "b": 3}) == analysis.protocol_id(
        {"b": 3, "a": 2}
    )


def test_adaptive_checks_complete_rotations_and_reaches_cap_if_noisy():
    x = np.arange(3)

    def sample(times):
        clock = iter(t for elapsed in times for t in (0, elapsed))
        rows = probe.measure(
            x,
            dict.fromkeys(["a", "b", "c"], lambda: x),
            30,
            clock.__next__,
            adaptive=True,
        )
        sizes = {len(row["samples_ns"]) for row in rows.values()}
        assert len(sizes) == 1
        return sizes.pop()

    count = sample([50] * 100)
    assert 8 <= count < 30 and count % 3 == 0
    assert sample([10, 100, 10] * 31) == 30


def test_numeric_validation_never_wraps_unsigned_or_rounds_large_ints():
    with pytest.raises(ArithmeticError):
        probe.measure(
            np.array([2**61], dtype=np.uint64),
            {"a": lambda: np.array([2**61 + 1], dtype=np.uint64)},
            1,
            atol=0,
            rtol=0,
        )
    out = probe.measure(
        np.array([250], dtype="u1"),
        {"a": lambda: np.array([1], dtype="u1")},
        1,
        report_error=True,
        atol=250,
    )
    assert out["a"]["max_abs_error"] == 249
