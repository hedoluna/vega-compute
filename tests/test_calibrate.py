"""Calibration of machine-local thread policies."""

import json

import pytest

from vega_compute import calibrate


def medians(**values):
    return {name: {"median_ns": int(value * 1e6)} for name, value in values.items()}


def test_choose_prefers_fastest_count():
    sweep = medians(
        numpy=9.0,
        serial=5.0,
        parallel_4=3.0,
        parallel_6=2.0,
        parallel_8=2.5,
    )
    assert calibrate.choose(sweep) == 6


def test_choose_breaks_ties_toward_fewer_threads():
    sweep = medians(parallel_6=2.0, parallel_8=2.0)
    assert calibrate.choose(sweep) == 6


def test_choose_requires_candidates():
    with pytest.raises(ValueError, match="No thread-count"):
        calibrate.choose(medians(numpy=9.0))


def test_policy_document_is_complete():
    document = calibrate.build_policy(
        "AMD Ryzen 7 PRO 4750U", best_1d=6, best_2d=16, reps=9
    )
    assert document["policies"] == {"chain_1d": 6, "stencil_2d": 16}
    assert document["machine"] == "AMD Ryzen 7 PRO 4750U"
    assert document["reps"] == 9
    assert len(document["generated"]) == 25  # ISO timestamp with offset


def test_sweep_2d_runs_on_small_grid():
    import numpy as np

    rng = np.random.default_rng(0)
    grid = np.ascontiguousarray(rng.standard_normal((64, 64)) * 100.0, dtype=np.float32)
    result = calibrate.sweep_2d(grid, [2], 1)
    assert result["numpy"]["median_ns"] > 0
    assert result["parallel_2"]["median_ns"] > 0
    best = calibrate.choose(result)
    assert best in (2,)


def test_main_writes_policy_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        calibrate,
        "sweep_1d",
        lambda size, steps, counts, reps: medians(
            numpy=9.0, serial=5.0, parallel_6=2.0, parallel_8=2.4
        ),
    )
    monkeypatch.setattr(
        calibrate,
        "sweep_2d",
        lambda grid, counts, reps: medians(
            numpy=20.0, parallel_12=6.0, parallel_16=5.0, parallel_8=6.5
        ),
    )
    output = tmp_path / "nested" / "policy.json"
    calibrate.main(["--output", str(output), "--reps", "9", "--quiet"])
    document = json.loads(output.read_text(encoding="utf8"))
    assert document["policies"] == {"chain_1d": 6, "stencil_2d": 16}
    assert output.parent.exists()


def test_main_respects_thread_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(calibrate, "thread_limit", lambda: 4)
    seen = {}

    def fake_1d(size, steps, counts, reps):
        seen["counts"] = counts
        return medians(numpy=9.0, serial=5.0, parallel_4=2.0)

    monkeypatch.setattr(calibrate, "sweep_1d", fake_1d)
    monkeypatch.setattr(
        calibrate,
        "sweep_2d",
        lambda grid, counts, reps: medians(numpy=20.0, parallel_4=6.0),
    )
    output = tmp_path / "policy.json"
    calibrate.main(["--output", str(output), "--quiet"])
    assert seen["counts"] == [1, 2, 4]
    assert json.loads(output.read_text(encoding="utf8"))["policies"]["chain_1d"] == 4
