import json
from statistics import median

import numpy as np
import pytest

from vega_compute import cold


def test_fresh_numpy_and_same_destination_controls(tmp_path, capsys):
    path = tmp_path / "private-directory" / "cold.json"
    cold.main(
        [
            "--sides",
            "1",
            "11",
            "--reps",
            "2",
            "--steps",
            "2",
            "--trials",
            "2",
            "--backends",
            "numpy",
            "--output",
            str(path),
        ]
    )
    text = path.read_text(encoding="utf-8")
    assert "private-directory" not in text
    data = json.loads(text)
    assert data["sides"] == [1, 11]
    assert len(data["trials"]) == 2
    for trial in data["trials"]:
        assert set(trial) == {"numpy"}
        row = trial["numpy"]
        assert row["process_to_first_ns"] > row["first_ns"] > 0
        assert row["max_abs_error"] == 0
        for key in ("a_to_a_ns", "a_to_b_ns", "b_to_a_ns", "b_to_b_ns"):
            assert len(row[key]) == 2
            assert all(ns > 0 for ns in row[key])
        assert row["switch_extra_ns"] == {
            "a": median(row["b_to_a_ns"]) - median(row["a_to_a_ns"]),
            "b": median(row["a_to_b_ns"]) - median(row["b_to_b_ns"]),
        }
    assert "A/B/A" in capsys.readouterr().out


def test_break_even_accounts_for_both_first_calls_and_strict_ties():
    # With a 1.5 ns warm advantage, a 3 ns first-call penalty ties at call 3.
    base = {"first_ns": 40, "process_to_first_ns": 100, "a_to_a_ns": [5, 6]}
    row = {"first_ns": 43, "process_to_first_ns": 99, "a_to_a_ns": [4, 4]}
    assert cold._break_even(row, base, "first_ns") == 4
    assert cold._break_even(row, base, "process_to_first_ns") == 1
    assert cold._break_even(base, row, "process_to_first_ns") is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"sides": (8, 8)}, "Specify two distinct sides in 1..4096"),
        ({"sides": (0, 3)}, "Specify two distinct sides in 1..4096"),
        ({"sides": (3, 4097)}, "Specify two distinct sides in 1..4096"),
        ({"sides": (8,)}, "Specify two distinct sides in 1..4096"),
        ({"steps": 0}, "Steps, reps, trials and threads must be positive integers"),
        ({"reps": 0}, "Steps, reps, trials and threads must be positive integers"),
        ({"trials": 0}, "Steps, reps, trials and threads must be positive integers"),
        (
            {"threads": True},
            "Steps, reps, trials and threads must be positive integers",
        ),
        (
            {"backends": ("auto",)},
            "Choose distinct backends from numpy, cpu and vulkan",
        ),
        (
            {"backends": ("cpu", "cpu")},
            "Choose distinct backends from numpy, cpu and vulkan",
        ),
    ],
)
def test_invalid_experiment(options, message):
    with pytest.raises(ValueError) as exc:
        cold.run(**options)
    assert str(exc.value) == message


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (
            np.full((2, 2), np.nan, dtype=np.float32),
            "Stencil differs from NumPy by more than 1e-5",
        ),
        (
            np.full((2, 2), 0.1, dtype=np.float32),
            "Stencil differs from NumPy by more than 1e-5",
        ),
        (
            np.zeros((1, 2), dtype=np.float32),
            "Stencil output shape or dtype differs from NumPy",
        ),
    ],
)
def test_rejects_wrong_results(bad, message):
    with pytest.raises(ArithmeticError) as exc:
        cold._error(bad, np.zeros((2, 2), dtype=np.float32))
    assert str(exc.value) == message


def test_isolated_cpu_cache_ignores_saved_profile_and_user_cache(tmp_path, monkeypatch):
    pytest.importorskip("numba")
    policy = tmp_path / "private-policy.json"
    policy.write_text('{"policies":{"stencil_2d":0}}', encoding="utf-8")
    user_cache = tmp_path / "private-cache"
    monkeypatch.setenv("VEGA_COMPUTE_POLICY", str(policy))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(user_cache))
    data = cold.run(sides=(7, 3), reps=1, steps=3, threads=1, backends=("cpu",))
    assert not user_cache.exists()
    assert "private-" not in json.dumps(data)
    trial = data["trials"][0]
    assert trial["cpu_empty"]["cache"] == {"hits": 0, "misses": 1}
    assert trial["cpu_populated"]["cache"] == {"hits": 1, "misses": 0}
    for key in ("cpu_empty", "cpu_populated"):
        row = trial[key]
        assert row["max_abs_error"] <= 1e-5
        base = trial["numpy"]
        saving = base["a_to_a_ns"][0] - row["a_to_a_ns"][0]
        penalty = row["first_ns"] - base["first_ns"]
        calls = row["break_even_calls"]
        if calls is None:
            assert penalty >= 0 and saving <= 0
        else:
            assert (calls - 1) * saving > penalty
            assert calls == 1 or (calls - 2) * saving <= penalty


@pytest.mark.gpu
def test_vulkan_size_changes_on_odd_grids():
    pytest.importorskip("wgpu")
    data = cold.run(sides=(17, 33), reps=2, steps=2, backends=("vulkan",))
    row = data["trials"][0]["vulkan"]
    assert row["max_abs_error"] <= 1e-5
    assert len(row["b_to_a_ns"]) == 2
    assert "cache" not in row
