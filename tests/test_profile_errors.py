"""Why a confirmed profile is ignored, and what tuning refuses to do."""

import json

import numpy as np
import pytest

from vega_compute import compute, profiles, stencil_gpu, tune_profile


@pytest.fixture
def active(monkeypatch, tmp_path):
    monkeypatch.setattr(profiles, "power", lambda: True)
    monkeypatch.setattr(profiles, "identity", lambda gpu: "here")
    path = tmp_path / "active.json"
    monkeypatch.setenv("VEGA_COMPUTE_PROFILES", str(path))
    return path


def stored(active, **changes):
    profiles.activate(profiles.spec("chain", (8,), 1), 1, False, False)
    data = json.loads(active.read_text(encoding="utf8"))
    for entry in data["entries"].values():
        entry.update(changes)
    active.write_text(json.dumps(data), encoding="utf8")
    profiles._read.cache_clear()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"confirmed": False}, "No confirmation"),
        ({"threads": 0.5}, "Invalid profile"),
        ({"threads": 10**6}, "Invalid profile"),
        ({"vulkan": True}, "Invalid profile"),
        ({"cold": "yes"}, "Invalid profile"),
        ({"identity": "elsewhere"}, "changed"),
    ],
)
def test_lookup_rejects_edited_entries(active, changes, reason):
    stored(active, **changes)
    entry, why = profiles.lookup("chain", (8,), 1)
    assert entry is None and reason in why


def test_lookup_explains_missing_and_unusable_profiles(active, monkeypatch):
    assert profiles.lookup("chain", (8,), 1)[1] == "No confirmed profile"
    active.write_text('{"schema": 2}', encoding="utf8")
    assert profiles.lookup("chain", (8,), 1)[1] == "Unreadable profile"
    active.unlink()
    stored(active)
    bad = np.array([np.inf], np.float32)
    assert "Non-finite" in profiles.lookup("stencil", (4, 4), 1, None, bad)[1]

    def broken(gpu):
        raise RuntimeError("no adapter")

    monkeypatch.setattr(profiles, "identity", broken)
    assert "unavailable" in profiles.lookup("chain", (8,), 1)[1]


def test_activation_requires_confirmed_ac(active, monkeypatch):
    monkeypatch.setattr(profiles, "power", lambda: None)
    with pytest.raises(ValueError, match="AC power"):
        profiles.activate(profiles.spec("chain", (8,), 1), 1, False, False)
    assert not active.exists()


def test_identity_covers_the_gpu_only_when_asked(monkeypatch):
    pytest.importorskip("numba")
    device = {"wgpu": "1", "gpu": "Vega", "driver": "d", "backend": "Vulkan"}
    monkeypatch.setattr(compute, "identity", lambda: device)
    profiles._machine.cache_clear()
    try:
        assert "gpu" not in profiles._machine(False)
        assert profiles._machine(True)["gpu"] == "Vega"
        assert profiles.identity(False) != profiles.identity(True)
        from numba.core import config

        monkeypatch.setattr(config, "DISABLE_JIT", 1)
        with pytest.raises(RuntimeError, match="disabled"):
            profiles.identity(False)
    finally:
        profiles._machine.cache_clear()


def test_power_reports_the_ac_line(monkeypatch):
    monkeypatch.setattr(profiles, "power_status", lambda: None)
    assert profiles.power() is None
    monkeypatch.setattr(profiles, "power_status", lambda: {"ac_line": False})
    assert profiles.power() is False


def stencil_key():
    offsets, weights = stencil_gpu.box_filter()
    return profiles.spec("stencil", [4, 4], 1, offsets, weights)


@pytest.mark.parametrize(
    ("changes", "vulkan", "message"),
    [
        ({"operation": "matmul"}, False, "requires a stencil"),
        ({"operation": "chain"}, True, "requires a stencil"),
        ({"shape": [4]}, False, "grid dimensions"),
        ({"steps": 17}, False, "grid dimensions"),
        ({"weights": [float("nan")] * 9}, False, "finite"),
        ({"dtype": "float64"}, False, "stale"),
    ],
)
def test_tuning_rejects_unsupported_workloads(changes, vulkan, message):
    with pytest.raises(ValueError, match=message):
        tune_profile._validate({**stencil_key(), **changes}, vulkan)


def session(count, *, ac=True, first_ns=1000):
    runs = {
        name: {"samples_ns": [ns] * 12, "first_ns": first_ns}
        for name, ns in [
            ("numpy", 150),
            ("default", 100),
            ("cpu", 60),
            ("vulkan", 25),
        ]
    }
    return {
        "runners": runs,
        "reps": 12,
        "candidate": count,
        "default": 8,
        "ac_start": ac,
        "ac_end": ac,
    }


def reversed_order(data):
    return {**data, "runners": dict(reversed(data["runners"].items()))}


def test_confirmation_decides_what_to_activate():
    choice, _ = tune_profile._confirm(session(2), reversed_order(session(2)))
    assert choice == {"threads": 2, "vulkan": True, "cold": False}
    quick = session(2, first_ns=1)
    choice, _ = tune_profile._confirm(quick, reversed_order(quick))
    assert choice is not None and choice["cold"] is True
    choice, why = tune_profile._confirm(
        session(2, ac=False), reversed_order(session(2))
    )
    assert choice is None and "AC" in why
    with pytest.raises(ValueError, match="reordered"):
        tune_profile._confirm(session(2), session(2))


@pytest.mark.parametrize(
    "arguments",
    [
        ["--operation", "chain"],
        ["--operation", "chain", "--shape", "8", "--activate"],
        ["--operation", "chain", "--shape", "8", "--filter", "f.json"],
        ["--operation", "chain", "--shape", "8", "--reps", "2"],
    ],
)
def test_tuning_command_rejects_inconsistent_options(arguments, active, tmp_path):
    with pytest.raises(SystemExit):
        tune_profile.main([*arguments, "--output", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("operation", ["chain", "slope", "stencil"])
def test_search_then_confirm_on_each_operation(operation, active, tmp_path, capsys):
    pytest.importorskip("optuna")
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    arguments = ["--operation", operation, "--trials", "2", "--reps", "8"]
    arguments += ["--shape", "64"] if operation == "chain" else ["--shape", "9", "11"]
    if operation == "stencil":
        taps = tmp_path / "taps.json"
        taps.write_text('{"offsets": [[0, 0]], "weights": [1.0]}', encoding="utf8")
        arguments += ["--filter", str(taps)]
    tune_profile.main([*arguments, "--output", str(first)])
    assert "confirm separately" in capsys.readouterr().out
    tune_profile.main(["--confirm", str(first), "--output", str(second)])
    data = json.loads(second.read_text(encoding="utf8"))
    assert data["status"] in ("confirmed", "inconclusive")
    assert not active.exists()
    tampered = json.loads(first.read_text(encoding="utf8"))
    tampered["candidate"] = -5
    first.write_text(json.dumps(tampered), encoding="utf8")
    with pytest.raises(SystemExit):
        tune_profile.main(["--confirm", str(first), "--output", str(tmp_path / "c")])
