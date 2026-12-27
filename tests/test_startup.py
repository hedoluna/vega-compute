import json

import pytest

from vega_compute import startup


@pytest.mark.parametrize(
    "first,hot,base,expected",
    [
        (100, 10, 40, 4),
        (99, 10, 40, 3),
        (10, 10, 40, 1),
        (10, 40, 40, 1),
        (10, 50, 40, 1),
        (100, 40, 40, None),
        (200, 50, 40, None),
    ],
)
def test_break_even(first, hot, base, expected):
    assert startup.break_even(first, hot, base) == expected


def test_independent_processes(tmp_path):
    pytest.importorskip("numba")
    path = tmp_path / "startup.json"
    startup.main(
        [
            "--size",
            "257",
            "--steps",
            "2",
            "--threads",
            "2",
            "--trials",
            "1",
            "--output",
            str(path),
        ]
    )
    trial = json.loads(path.read_text())["trials"][0]
    assert trial["populate"]["cache"] == {"hits": 0, "misses": 1}
    assert trial["reuse"]["cache"] == {"hits": 1, "misses": 0}
    assert trial["disabled"]["cache"] is None
    for result in trial.values():
        assert result["first_ns"] > 0
        assert len(result["hot_ns"]) == 5
        assert result["threads"] == 2
