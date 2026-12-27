import json

import numpy as np
import pytest

from vega_compute import probe, threads


def test_setup_excluded():
    events = []

    def clock():
        events.append("clock")
        return len(events)

    x = np.ones(1)
    probe.measure(x, {"x": lambda: x}, 1, clock, before_each=events.append)
    assert events == ["x", "clock", "clock"] * 2


@pytest.mark.parametrize("values", [[0], [True], [-1], [3], [1, 1], []])
def test_bad_threads(values):
    with pytest.raises(ValueError):
        threads.validate(values, 2)


def test_sweep(tmp_path):
    nb = pytest.importorskip("numba")
    original = nb.get_num_threads()
    output = tmp_path / "t.json"
    threads.main(
        [
            "--threads",
            "1",
            "--sizes",
            "257",
            "--steps",
            "6",
            "--reps",
            "3",
            "--output",
            str(output),
        ]
    )
    assert nb.get_num_threads() == original
    report = json.loads(output.read_text())
    row = report["sizes"]["257"]["6"]
    assert list(row) == ["numpy", "serial", "parallel_1"]
    assert all(
        len(s["samples_ns"]) == 3 and s["max_abs_error"] == 0 for s in row.values()
    )
    environment = report["environment"]
    assert environment["sensors"]["source"] == "none"
    assert environment["sensors"]["temperature_c"] is None
    assert environment["ac_line"] is None or isinstance(environment["ac_line"], bool)


def test_restore_on_failure(monkeypatch):
    nb = pytest.importorskip("numba")
    original = nb.get_num_threads()

    def fail(*args, **kwargs):
        kwargs["before_each"]("parallel_1")
        assert nb.get_num_threads() == 1
        raise ArithmeticError

    monkeypatch.setattr(threads, "measure", fail)
    with pytest.raises(ArithmeticError):
        threads.sweep(257, 1, [1], 3)
    assert nb.get_num_threads() == original
