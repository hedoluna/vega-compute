"""Full report assembly and advice, with the measurements replaced by fixtures."""

import json

import pytest

from vega_compute import compare, report


def samples(ns, count=60):
    return {"samples_ns": [ns] * count, "first_ns": ns}


def install(monkeypatch, *, ac=True, gpu_ns=50, vulkan=True):
    diagnosis = {
        "jit_available": True,
        "vulkan_available": vulkan,
        "compare_available": True,
        "power": {"ac_line": ac},
    }
    monkeypatch.setattr(report.doctor, "diagnose", lambda **kw: diagnosis)
    monkeypatch.setattr(report.doctor, "format_diagnosis", lambda data: "fixture")
    monkeypatch.setattr(report, "power_status", lambda: {"ac_line": ac})
    monkeypatch.setattr(report.gpu, "device", lambda: object())
    monkeypatch.setattr(
        report,
        "_thread_trials",
        lambda full: {"sweeps": {"chain_1d": {}, "stencil_2d": {}}},
    )
    monkeypatch.setattr(report.calibrate, "choose", lambda sweep: 2)

    def chain_runs(n, steps, threads, device, reps, adaptive):
        runs = {"numpy": samples(200), "cpu_jit": samples(100)}
        if device is not None:
            runs["gpu_fused"] = samples(gpu_ns)
        return runs

    def stencil_runs(device, side, depths, *args, **kwargs):
        names = {"numpy": 200, "cpu_stencil": 100}
        if device is not None:
            names |= {"gpu_resident": 10, "gpu_upload_once": gpu_ns}
            names["gpu_roundtrip"] = 300
        return {d: {k: samples(v) for k, v in names.items()} for d in depths}

    monkeypatch.setattr(report, "_chain", chain_runs)
    monkeypatch.setattr(report.stencil_gpu, "benchmark_2d", stencil_runs)
    monkeypatch.setattr(
        report, "_transfers", lambda device, n, reps: {"upload": samples(30)}
    )
    monkeypatch.setattr(
        compare,
        "benchmark",
        lambda *args, **kwargs: {
            "cases": {
                "box": {
                    "steps": 4,
                    "boundary": "replicate",
                    "runners": {"numpy": samples(200), "cpu": samples(100)},
                }
            }
        },
    )


def test_full_report_states_a_confirmed_gpu_gain(monkeypatch):
    install(monkeypatch)
    data = report.generate(full=True)
    workloads = {case["workload"] for case in data["cases"]}
    assert {"1D chain", "3x3 box", "Transfer phases"} <= workloads
    assert "Library comparison: box" in workloads
    assert data["policies"] == {"chain_1d": 2, "stencil_2d": 2}
    assert any("reduced median time by 50.0%" in x for x in data["recommendations"])
    json.dumps(data, allow_nan=False)


def test_report_does_not_claim_a_gain_that_is_not_there(monkeypatch):
    install(monkeypatch, gpu_ns=100)
    data = report.generate(adaptive=True)
    assert any("No confirmed host-input" in x for x in data["recommendations"])
    assert any("Adaptive" in note for note in data["notes"])


def test_report_without_vulkan_or_on_battery_says_so(monkeypatch):
    install(monkeypatch, vulkan=False)
    data = report.generate()
    assert any("No Vulkan measurements" in x for x in data["recommendations"])
    assert any("skipped" in note for note in data["notes"])
    install(monkeypatch, ac=False)
    data = report.generate()
    assert data["recommendations"][0].startswith("Battery")


@pytest.mark.parametrize("threads", [None, 1])
def test_chain_runners_follow_what_is_available(threads):
    if threads is not None:
        pytest.importorskip("numba")
    runs = report._chain(64, 2, threads, None, 4, False)
    assert set(runs) == {"numpy"} | ({"cpu_jit"} if threads else set())


def test_thread_trials_respect_the_local_limit(monkeypatch):
    monkeypatch.setattr(report, "thread_limit", lambda: 2)
    monkeypatch.setattr(report.calibrate, "sweep_1d", lambda *a: {"n": a[0]})
    monkeypatch.setattr(report.calibrate, "sweep_2d", lambda *a: {"side": len(a[0])})
    quick, full = report._thread_trials(False), report._thread_trials(True)
    assert quick["counts"] == [1, 2] and full["counts"] == [1, 2]
    assert full["chain_size"] > quick["chain_size"]


def test_report_refuses_to_overwrite_and_can_write_a_share_file(monkeypatch, tmp_path):
    install(monkeypatch)
    monkeypatch.setattr(report.render, "markdown", lambda data: "md")
    monkeypatch.setattr(report.render, "html", lambda data: "<p>")
    from vega_compute import share

    saved = []
    monkeypatch.setattr(share, "save", lambda data, path: saved.append(path))
    report.main(["--share", "--output", str(tmp_path)])
    assert saved == [tmp_path / "share.json"]
    with pytest.raises(SystemExit):
        report.main(["--output", str(tmp_path)])
