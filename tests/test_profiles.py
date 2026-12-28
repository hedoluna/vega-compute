import json
import sys
from functools import partial

import numpy as np
import pytest

from vega_compute import (
    explain,
    fused_chain,
    fused_slope,
    profiles,
    stencil,
    stencil_gpu,
    tune_profile,
)
from vega_compute.stencil import numpy_stencil


def result(tuned=60, gpu=25):
    return {
        name: {"samples_ns": [ns] * 12, "first_ns": ns}
        for name, ns in [
            ("default", 100),
            ("cpu", tuned),
            ("numpy", 150),
            ("vulkan", gpu),
        ]
    }


def test_promotion_needs_both_sessions_and_an_honest_baseline():
    assert tune_profile.decide(result(), result()) == (True, True)
    assert tune_profile.decide(result(), result(95, 99)) == (False, False)
    assert tune_profile.decide(result(), result(60, 55)) == (True, False)
    noisy = result()
    noisy["vulkan"]["samples_ns"] = [10, 10, 10, 40] * 3
    assert tune_profile.decide(result(), noisy) == (True, False)
    slow = result()
    slow["numpy"]["samples_ns"] = [20] * 12
    assert not tune_profile.decide(result(), slow)[1]


@pytest.fixture
def active(monkeypatch, tmp_path):
    monkeypatch.setattr(profiles, "power", lambda: True)
    monkeypatch.setattr(profiles, "identity", lambda gpu: "gpu" if gpu else "cpu")
    path = tmp_path / "active.json"
    monkeypatch.setenv("VEGA_COMPUTE_PROFILES", str(path))
    return path


def test_profile_only_matches_exact_gpu_workload_and_warm_workspace(
    active, monkeypatch
):
    offsets, weights = stencil_gpu.box_filter()
    grid = np.arange(35, dtype=np.float32).reshape(5, 7)
    spec = profiles.spec("stencil", grid.shape, 3, offsets, weights)
    profiles.activate(spec, 1, True, False)
    run = partial(explain, grid, offsets, weights, steps=3)
    assert run()["backend"] == "cpu"
    monkeypatch.setattr(stencil_gpu, "warm", lambda *args: True)
    assert run()["backend"] == "vulkan"
    assert explain(grid, offsets, weights, steps=2)["backend"] == "cpu"
    assert explain(grid.T, offsets, weights, steps=3)["backend"] == "cpu"
    assert explain(grid, offsets, weights[::-1].copy() * 2, steps=3)["backend"] == "cpu"
    assert explain(grid, offsets[::-1], weights, steps=3)["backend"] == "cpu"
    assert run(threads=1)["backend"] == "cpu"
    monkeypatch.setattr(profiles, "power", lambda: False)
    assert run()["backend"] == "cpu" and "power" in run()["reason"].lower()
    monkeypatch.setattr(profiles, "power", lambda: True)
    monkeypatch.setattr(profiles, "identity", lambda gpu: "stale")
    assert run()["backend"] == "cpu"
    active.write_text("{")
    assert run()["backend"] == "cpu"


def test_auto_recovers_device_failure_but_explicit_vulkan_fails(active, monkeypatch):
    offsets, weights = stencil_gpu.box_filter()
    grid = np.arange(21, dtype=np.float32).reshape(7, 3)
    profiles.activate(
        profiles.spec("stencil", grid.shape, 1, offsets, weights), 1, True, True
    )

    def fail(*args):
        raise RuntimeError("device lost")

    monkeypatch.setattr(stencil_gpu, "from_host", fail)
    with pytest.warns(RuntimeWarning, match="Vulkan"):
        out = stencil(grid, offsets, weights)
    np.testing.assert_array_equal(out, numpy_stencil(grid, offsets, weights))
    with pytest.raises(RuntimeError, match="device lost"):
        stencil(grid, offsets, weights, backend="vulkan")


def test_cpu_records_merge_and_never_override_explicit_count(active, monkeypatch):
    import numba

    profiles.activate(profiles.spec("slope", (5, 7), 1), 1, False, False)
    profiles.activate(profiles.spec("chain", (35,), 2), 1, False, False)
    calls = []
    original = numba.set_num_threads

    def record(n):
        calls.append(n)
        original(n)

    monkeypatch.setattr(numba, "set_num_threads", record)
    grid = np.arange(35, dtype=np.float32).reshape(5, 7)
    fused_chain(grid.ravel(), grid.ravel(), 2)
    fused_slope(grid, 1.0)
    fused_chain(grid.ravel(), grid.ravel(), 3)
    fused_slope(grid, 1.0, threads=2)
    assert calls[::2] == [1, 1, 2]
    assert len(json.loads(active.read_text())["entries"]) == 2


def test_battery_never_activates_or_overwrites_a_trial(active, monkeypatch, tmp_path):
    pytest.importorskip("optuna")
    monkeypatch.setattr(profiles, "power", lambda: False)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    tune_profile.main(
        [
            "--operation",
            "stencil",
            "--shape",
            "9",
            "11",
            "--trials",
            "2",
            "--steps",
            "2",
            "--output",
            str(first),
        ]
    )
    raw = first.read_bytes()
    with pytest.raises(SystemExit):
        tune_profile.main(
            ["--confirm", str(first), "--output", str(second), "--activate"]
        )
    assert not active.exists() and raw == first.read_bytes()
    assert json.loads(second.read_text())["status"] == "inconclusive"
    with pytest.raises(SystemExit):
        tune_profile.main(["--confirm", str(first), "--output", str(first)])


def test_threads_without_numba_is_a_clear_error(monkeypatch):
    module = sys.modules[
        numpy_stencil.__module__
    ]  # the package attribute is the function
    monkeypatch.setattr(module, "find_spec", lambda name: None)
    grid = np.ones((4, 4), dtype=np.float32)
    for call in (stencil, explain):
        with pytest.raises(ValueError, match="compiled CPU"):
            call(grid, [(0, 0)], [1.0], threads=2)
