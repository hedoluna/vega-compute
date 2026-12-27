"""Prove per la ricerca del numero di thread con Optuna."""

import json

import pytest

from vega_compute import tune

optuna = pytest.importorskip("optuna")


def test_search_rejects_bad_args():
    with pytest.raises(ValueError):
        tune.search(257, 0, 1, 1)
    with pytest.raises(ValueError):
        tune.search(257, 1, 0, 1)
    with pytest.raises(ValueError):
        tune.search(257, 1, 1, 0)
    with pytest.raises(ValueError):
        tune.search(0, 1, 1, 1)
    with pytest.raises(ValueError):
        tune.search(2**25, 1, 1, 1)


def test_search_reports_best_and_restores(tmp_path):
    nb = pytest.importorskip("numba")
    original = nb.get_num_threads()
    output = tmp_path / "tune.json"
    tune.main(
        [
            "--sizes",
            "257",
            "--steps",
            "1",
            "--trials",
            "4",
            "--reps",
            "2",
            "--output",
            str(output),
        ]
    )
    assert nb.get_num_threads() == original
    report = json.loads(output.read_text())
    assert report["sampler"] == "TPESampler"
    assert report["seed"] == 42
    form = report["forms"]["257"]["1"]
    assert len(form["trials"]) == 4
    limit = form["limit"]
    best = form["best_threads"]
    assert isinstance(best, int) and 1 <= best <= limit
    assert form["best_median_ns"] == min(t["value_ns"] for t in form["trials"])
    assert all(1 <= t["params"]["threads"] <= limit for t in form["trials"])


def test_search_restores_mask_on_failure(monkeypatch):
    nb = pytest.importorskip("numba")
    original = nb.get_num_threads()

    def boom(*args, **kwargs):
        raise ArithmeticError

    monkeypatch.setattr(tune, "run", boom)
    with pytest.raises(ArithmeticError):
        tune.search(257, 1, 1, 1)
    assert nb.get_num_threads() == original
