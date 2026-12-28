"""A report describes only measured choices and never activates its trial policy."""

import json
from statistics import median

import pytest

from vega_compute import report


def timing(*values):
    return {"samples_ns": list(values), "median_ns": median(values)}


def test_gpu_advice_needs_margin_and_paired_wins():
    cpu = timing(100, 100, 100, 100, 100)
    resident = timing(10, 10, 10, 10, 10)
    for host in (timing(90, 90, 90, 90, 90), timing(50, 50, 50, 120, 110)):
        samples = {
            "cpu_stencil": cpu,
            "gpu_resident": resident,
            "gpu_upload_once": host,
        }
        assert not report.convincing_win(samples, "gpu_upload_once", "cpu_stencil")
    assert not report.convincing_win(
        {"cpu": cpu, "gpu": timing(80, 80, 80, 80, 110)}, "gpu", "cpu"
    )
    assert report.convincing_win(
        {"cpu": timing(*[100] * 12), "gpu": timing(*[80] * 12)}, "gpu", "cpu"
    )


def test_first_duration_is_not_part_of_warm_spread():
    row = report.summary({"first_ns": 10000000, **timing(90, 100, 110)})
    assert row["first_ms"] == 10
    assert row["median_ms"] == 0.0001
    assert row["spread_pct"] == 10
    assert row["reps"] == 3


def test_numpy_only_report_does_not_replace_policy(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    policy.write_text("{", encoding="utf-8")
    monkeypatch.setenv("VEGA_COMPUTE_POLICY", str(policy))
    diagnosis = {
        "jit_available": False,
        "vulkan_available": False,
        "compare_available": False,
    }
    monkeypatch.setattr(report.doctor, "diagnose", lambda **kw: diagnosis)
    monkeypatch.setattr(report.doctor, "format_diagnosis", lambda data: "NumPy only")
    out = tmp_path / "machine"
    report.main(["--quick", "--output", str(out)])
    data = json.loads((out / "report.json").read_text(encoding="utf8"))
    assert data["policies"] == {}
    assert {row["backend"] for row in data["rows"]} == {"numpy"}
    assert {row["workload"] for row in data["rows"]} == {"1D chain", "3x3 box"}
    for ext in ("md", "html"):
        text = (out / f"report.{ext}").read_text(encoding="utf8")
        assert "3x3 box" in text and "NumPy only" in text
    assert policy.read_text(encoding="utf-8") == "{"
    with pytest.raises(SystemExit):
        report.main(["--quick", "--full"])
