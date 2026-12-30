"""Each script in examples/ runs as a user would run it, from any folder."""

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"
CASES = [
    ("time_your_function.py", None, "numpy"),
    ("matrix_product.py", None, "matches NumPy"),
    ("repeated_filter.py", "numba", "matches NumPy"),
    ("terrain_slope.py", "numba", "slope"),
]


@pytest.mark.parametrize(("script", "needs", "expected"), CASES)
def test_example_runs(tmp_path, script, needs, expected):
    if needs:
        pytest.importorskip(needs)
    done = subprocess.run(
        [sys.executable, str(EXAMPLES / script)],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert expected in done.stdout
    assert not list(tmp_path.iterdir()), "examples must not write files"


def test_every_example_is_tested():
    assert {p.name for p in EXAMPLES.glob("*.py")} == {case[0] for case in CASES}
