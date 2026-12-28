"""Offline comparisons must not turn missing or dubious evidence into a pass."""

import json
from copy import deepcopy

import pytest

from vega_compute import diff


def report(*samples) -> dict:
    return {
        "mode": "full",
        "version": "0.3.0",
        "diagnosis": {
            "cpu": "Example CPU",
            "logical_cpus": 8,
            "gpu": "Example GPU",
            "driver": "v1",
            "os": "Linux",
            "python": "3.12",
            "thread_limit": None,
            "jit_available": False,
            "vulkan_available": True,
            "power": {"ac_line": True},
            "packages": {"numpy": {"version": "2.3", "status": "available"}},
        },
        "power_end": {"ac_line": True},
        "policies": {},
        "cases": [
            {
                "workload": "filter",
                "shape": "8x8",
                "steps": 4,
                "protocol_id": "a" * 64,
                "runners": {
                    "numpy": {
                        "samples_ns": list(samples) if samples else [100] * 16,
                        "median_ns": 1,
                        "first_ns": 500,
                        "stats": {"reliable": True},
                    }
                },
            }
        ],
    }


def gate(before, after):
    return diff.compare(before, after, fail_on_regression=15)


def test_uses_raw_warm_samples_and_independent_resampling():
    before = report(*([98, 102] * 8))
    after = report(*([98, 102] * 12))
    after["version"] = "0.4.0"
    result = gate(before, after)
    assert result["status"] == "pass"
    row = result["rows"][0]
    assert row["before_ns"] == row["after_ns"] == 100
    assert row["change_pct"] == 0
    low, high = row["ci95_pct"]
    assert low < 0 < high  # paired resampling would give a spurious [0, 0]
    assert gate(before, after) == result
    exact = gate(report(), report(*([115] * 16)))
    assert exact["status"] == "regression"
    uncertain = gate(report(), report(*([113, 117] * 8)))
    assert uncertain["status"] == "inconclusive"
    assert "threshold" in str(uncertain["rows"][0]["reasons"])


def test_rotation_can_disqualify_a_runner_even_if_stored_stats_are_green():
    data = report(*([90, 110] * 8))
    case = data["cases"][0]
    case["runners"]["cpu"] = {"samples_ns": [100] * 16}
    result = gate(data, data)
    assert result["status"] == "inconclusive"
    assert "order" in str(result["rows"]).lower()


def test_fixed_phase_order_is_not_a_rotation_and_missing_samples_are_invalid():
    data = report(*([94, 106] * 8))
    case = data["cases"][0]
    case["rotated"] = False
    case["runners"]["cpu"] = {"samples_ns": [100] * 16}
    assert gate(data, data)["status"] == "pass"
    case["rotated"] = True
    case["runners"]["cpu"]["samples_ns"].pop()
    with pytest.raises(ValueError, match="sample counts"):
        gate(data, data)


def test_alignment_is_by_case_and_backend_not_iteration_order():
    before = report()
    second = deepcopy(before["cases"][0])
    second["steps"] = 1
    second["runners"]["numpy"]["samples_ns"] = [200] * 16
    before["cases"].append(second)
    after = deepcopy(before)
    after["cases"].reverse()
    assert gate(before, after)["status"] == "pass"
    after["cases"][0]["shape"] = "16x16"
    result = gate(before, after)
    assert result["status"] == "inconclusive"
    assert {(r["before_ns"], r["after_ns"]) for r in result["rows"]} == {
        (200, None),
        (None, 200),
        (100, 100),
    }
    after["cases"][1]["runners"]["numpy"]["samples_ns"] = [120] * 16
    assert gate(before, after)["status"] == "regression"


def test_environment_changes_preserve_exploratory_measurements():
    after = report(*([150] * 16))
    diag = after["diagnosis"]
    diag.update(driver="v2", os="Windows", cpu="CPU 2", gpu="GPU 2")
    diag["packages"]["numpy"]["version"] = "2.4"
    after["policies"] = {"chain_1d": 4}
    after["power_end"]["ac_line"] = False
    result = gate(report(), after)
    assert result["status"] == "inconclusive"
    assert result["rows"][0]["change_pct"] == 50
    text = diff.format_diff(result)
    for value in ("CPU 2", "GPU 2", "v2", "Windows", "2.4", "chain_1d", "ac_end"):
        assert value in text


@pytest.mark.parametrize("power", [False, None, 1])
def test_matching_battery_unknown_or_invalid_power_is_not_ac(power):
    data = report()
    data["diagnosis"]["power"]["ac_line"] = power
    assert gate(data, data)["status"] == "inconclusive"


def test_no_gate_for_missing_identity_or_changed_protocol():
    data = report()
    case = data["cases"][0]
    case["protocol_id"] = "b" * 64
    assert gate(report(), data)["status"] == "inconclusive"
    del case["protocol_id"]
    assert gate(data, data)["status"] == "inconclusive"
    case["protocol_id"] = "a" * 64
    data["mode"] = "benchmark"
    assert gate(data, data)["status"] == "inconclusive"
    case["workload_id"] = "corpus-v1"
    assert gate(data, data)["status"] == "pass"
    data["diagnosis"] = {}
    assert gate(data, data)["status"] == "inconclusive"


@pytest.mark.parametrize("bad", [[], [False], [-1], [1.5], [None], [10**100], "100"])
def test_rejects_malformed_samples_even_on_unmatched_rows(bad):
    after = report()
    after["cases"][0]["runners"]["other"] = {"samples_ns": bad}
    with pytest.raises(ValueError, match="samples_ns"):
        gate(report(), after)


def test_rejects_ambiguous_or_malformed_cases():
    bad = report()
    bad["cases"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        gate(report(), bad)
    for key, value in (("protocol_id", "bad"), ("steps", True), ("runners", {})):
        bad = report()
        bad["cases"][0][key] = value
        with pytest.raises(ValueError):
            gate(report(), bad)
    for key, value in (("diagnosis", None),):
        bad = report()
        bad[key] = value
        with pytest.raises(TypeError):
            gate(report(), bad)


def test_cli_exit_codes_json_and_inspection(tmp_path, capsys):
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    paths = [str(left), str(right)]
    args = [*paths, "--fail-on-regression", "15", "--json"]
    left.write_text(json.dumps(report()))
    right.write_text(json.dumps(report(*([130] * 16))))
    assert diff.main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "regression"
    assert result["rows"][0]["ci95_pct"] == pytest.approx([30, 30])
    right.write_text(json.dumps(report(*([105] * 16))))
    assert diff.main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "pass"
    right.write_text(json.dumps(report(101, 100)))
    assert diff.main(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "inconclusive"
    assert diff.main(paths) == 0
    text = capsys.readouterr().out
    assert "inconclusive" in text and "filter" in text and "numpy" in text
    right.write_text(json.dumps({"cases": []}))
    assert diff.main(args) == 2
    right.write_text('{"cases": [], "version": 1e500}')
    assert diff.main(args) == 2
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["status"] == "error"
    with pytest.raises(TypeError, match="cases array"):
        diff.compare({"cases": None}, report())
    right.write_text('{"cases": [], "cases": []}')
    with pytest.raises(SystemExit) as exc:
        diff.main(paths)
    assert exc.value.code == 2


@pytest.mark.parametrize("threshold", [0, -1, float("nan"), float("inf")])
def test_invalid_threshold_never_passes(threshold):
    with pytest.raises(ValueError) as exc:
        diff.compare(report(), report(), fail_on_regression=threshold)
    assert str(exc.value) == "The regression percentage must be finite and positive"
