"""Block bootstrap indices: same draws as the plain NumPy loop."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread

import numpy as np
import pytest

from vega_compute import bootstrap, bootstrap_indices

pytest.importorskip("numba")


def reference(source, horizon, mean_block, rng):
    """One path of the stationary bootstrap (Politis and Romano, 1994)."""
    if mean_block == 1:
        return rng.integers(0, source, size=horizon)
    index = int(rng.integers(0, source))
    restarts = rng.random(horizon) < 1 / mean_block
    path = np.empty(horizon, np.int64)
    for i in range(horizon):
        if restarts[i]:
            index = int(rng.integers(0, source))
        path[i] = index
        index = (index + 1) % source
    return path


CASES = [
    (source, horizon, mean_block)
    for source in (1, 2, 7, 2520)
    for horizon in (1, 2, 126)
    for mean_block in (1, 1.5, 20.0, 1e6)
]


def assert_same_draws(draw, source, horizon, mean_block, bits=np.random.PCG64):
    ours, theirs = (np.random.Generator(bits(5)) for _ in range(2))
    got = draw(source, horizon, 9, mean_block, ours)
    want = [reference(source, horizon, mean_block, theirs) for _ in range(9)]
    np.testing.assert_array_equal(got, want)
    assert got.dtype == np.int64
    # The generator is left where the plain loop leaves it, 32-bit half included.
    assert ours.integers(0, 1000) == theirs.integers(0, 1000)
    assert ours.random() == theirs.random()


@pytest.mark.parametrize(("source", "horizon", "mean_block"), CASES)
def test_compiled_draws_match_the_loop(source, horizon, mean_block):
    assert_same_draws(bootstrap_indices, source, horizon, mean_block)


@pytest.mark.parametrize(
    "bits", [np.random.PCG64DXSM, np.random.Philox, np.random.MT19937]
)
def test_other_bit_generators(bits):
    assert_same_draws(bootstrap_indices, 2520, 126, 20.0, bits)


def test_uncompiled_kernel_matches_the_loop(monkeypatch):
    monkeypatch.setattr(bootstrap, "_kernel", lambda: bootstrap._draw)
    assert_same_draws(bootstrap_indices, 11, 40, 3.0)


def test_one_call_equals_consecutive_calls():
    one, several = np.random.default_rng(8), np.random.default_rng(8)
    whole = bootstrap_indices(100, 30, 6, 5, one)
    parts = [bootstrap_indices(100, 30, n, 5, several) for n in (1, 2, 3)]
    np.testing.assert_array_equal(whole, np.concatenate(parts))


def test_blocks_have_the_requested_mean_length():
    paths = bootstrap_indices(10_000, 1000, 400, 20, np.random.default_rng(1))
    breaks = (np.diff(paths, axis=1) % 10_000 != 1).mean()
    assert breaks == pytest.approx(1 / 20, rel=0.05)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("value", [0, -1, 2.0, True, "3"])
def test_sizes_must_be_positive_integers(position, value):
    sizes = [10, 10, 10]
    sizes[position] = value
    source, horizon, paths = sizes
    with pytest.raises(ValueError, match="positive integer"):
        bootstrap_indices(source, horizon, paths, 5, np.random.default_rng(0))


def test_numpy_integers_are_accepted():
    paths = bootstrap_indices(
        np.int64(10), np.int32(4), 2, np.float64(3), np.random.default_rng(0)
    )
    assert paths.shape == (2, 4)


@pytest.mark.parametrize("mean_block", [0.5, 0, -3, np.nan, np.inf])
def test_mean_block_must_be_finite_and_at_least_one(mean_block):
    with pytest.raises(ValueError, match="mean_block"):
        bootstrap_indices(10, 10, 10, mean_block, np.random.default_rng(0))


@pytest.mark.parametrize("rng", [0, None, np.random.RandomState(0)])
def test_a_numpy_generator_is_required(rng):
    with pytest.raises(TypeError, match="Generator"):
        bootstrap_indices(10, 10, 10, 5, rng)


def test_other_python_threads_run_during_the_loop():
    bootstrap_indices(10, 10, 1, 5, np.random.default_rng(0))  # compiled
    started, finished = Event(), Event()

    def work():
        started.set()
        bootstrap_indices(2520, 2520, 10_000, 20, np.random.default_rng(0))
        finished.set()

    thread = Thread(target=work)
    thread.start()
    started.wait()
    turns = 0
    while not finished.wait(0.001):
        turns += 1
    thread.join()
    assert turns >= 5  # about 200 ms of work; none if the loop held the GIL


def test_threads_with_their_own_generators():
    def draw(rng):
        return bootstrap_indices(300, 50, 200, 5, rng)

    seeds = np.random.SeedSequence(4).spawn(8)
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(draw, map(np.random.default_rng, seeds)))
    want = [draw(np.random.default_rng(seed)) for seed in seeds]
    np.testing.assert_array_equal(got, want)


def test_cached_kernel_works_in_new_processes():
    code = (
        "import numpy as np; from vega_compute import bootstrap_indices as b;"
        "print(b(50, 8, 2, 4, np.random.default_rng(3)).tolist())"
    )
    seen = {
        subprocess.check_output([sys.executable, "-c", code], text=True)
        for _ in range(2)
    }
    want = bootstrap_indices(50, 8, 2, 4, np.random.default_rng(3)).tolist()
    assert seen == {f"{want}\n"}
