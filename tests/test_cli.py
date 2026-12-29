"""The calibration command line: recommendation, merging and dispatch."""

import json
import sys

import pytest

from vega_compute import __main__ as cli
from vega_compute import cold, compute, diff, doctor, report, tune_profile


def test_recommendation_needs_a_clear_and_repeated_gain():
    tile, times, wins = cli.recommend({0: [10, 10, 10, 10], 4: [5] * 4, 8: [7] * 4})
    assert tile == 4 and times[8] == 7 and wins == {4: 4, 8: 4}
    assert cli.recommend({0: [10] * 4, 4: [9.5] * 4})[0] == 0  # margin too small
    assert cli.recommend({0: [10] * 4, 4: [5, 5, 11, 11]})[0] == 0  # too few wins


def test_disagreeing_sessions_fall_back_to_the_cpu():
    previous = {"samples_ms": {"0": [10] * 4, "4": [5] * 4}}
    assert cli.combine({"tile": 4}, previous)["tile"] == 4
    assert cli.combine({"tile": 8}, previous) == {"tile": 0, "previous_tile": 4}
    assert cli.combine({"tile": 8}, None) == {"tile": 8}


def test_calibration_checks_every_result(monkeypatch):
    def product(a, b, backend="auto", *, tile=8, steps=1):
        out = a
        for _ in range(steps):
            out = out @ b
        return out

    monkeypatch.setattr(compute, "matmul", product)
    entry = cli.calibrate(16, 3, 2)
    assert set(entry["samples_ms"]) == {0, 4, 8}
    assert all(len(values) == 3 for values in entry["samples_ms"].values())

    def wrong(a, b, backend="auto", *, tile=8, steps=1):
        return product(a, b, steps=steps) * (1.01 if backend == "vulkan" else 1)

    monkeypatch.setattr(compute, "matmul", wrong)
    with pytest.raises(ArithmeticError):
        cli.calibrate(16, 3, 1)


def test_main_keeps_earlier_sizes_of_the_same_machine(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(compute, "identity", lambda: {"gpu": "same"})
    monkeypatch.setattr(
        cli,
        "calibrate",
        lambda n, reps, steps: {"tile": 4, "session_tile": 4, "median_ms": {0: 1.0}},
    )
    output = tmp_path / "deep" / "matmul.json"
    for extra in (["--sizes", "128"], ["--sizes", "256", "--steps", "1", "2"]):
        monkeypatch.setattr(sys, "argv", ["x", *extra, "--output", str(output)])
        cli.main()
    data = json.loads(output.read_text(encoding="utf8"))
    assert set(data["sizes"]) == {"128", "256", "256x2"}
    assert "choice 4" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [["--steps", "0"], ["--reps", "2"], ["--sizes", "100"], ["--sizes", "8192"]],
)
def test_main_rejects_bad_settings(arguments, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", *arguments])
    with pytest.raises(SystemExit):
        cli.main()


@pytest.mark.parametrize(
    ("command", "module"),
    [
        ("doctor", doctor),
        ("report", report),
        ("cold", cold),
        ("diff", diff),
        ("tune-profile", tune_profile),
    ],
)
def test_subcommands_receive_the_remaining_arguments(command, module, monkeypatch):
    seen = []
    monkeypatch.setattr(module, "main", lambda argv: seen.append(argv) or 7)
    monkeypatch.setattr(sys, "argv", ["x", command, "--flag", "1"])
    assert cli.main() == 7
    assert seen == [["--flag", "1"]]
