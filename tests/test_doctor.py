"""Environment diagnostics without access to real profiles or Vulkan hardware."""

import json
import os
import platform
from types import SimpleNamespace

import numpy as np
import pytest

from vega_compute import compute, doctor, gpu, monitor, policy, threads


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv(policy.ENVIRONMENT_VARIABLE, str(tmp_path / "policy.json"))
    monkeypatch.setattr(compute, "PROFILE", tmp_path / "matmul.json")
    monkeypatch.setattr(platform, "processor", lambda: "CPU")
    monkeypatch.setattr(platform, "node", lambda: "private-host")
    monkeypatch.setattr(monitor, "lhm_reader", lambda: None)
    monkeypatch.setattr(monitor, "power_status", lambda: None)

    def base_only(name):
        if name == "numpy":
            return np
        raise ModuleNotFoundError("private-path", name=name)

    monkeypatch.setattr(doctor, "import_module", base_only)


@pytest.fixture
def accelerated(monkeypatch):
    identity = {
        "schema": 1,
        "host": platform.node(),
        "cpu": platform.processor(),
        "gpu": "Example GPU",
        "driver": "Driver 1",
        "backend": "Vulkan",
        "numpy": np.__version__,
        "wgpu": "0.33.0",
    }
    limits = {
        "max-compute-invocations-per-workgroup": 256,
        "max-compute-workgroup-size-x": 256,
        "max-compute-workgroup-size-y": 256,
        "max-compute-workgroups-per-dimension": 65535,
        "max-buffer-size": 2**28,
        "max-storage-buffer-binding-size": 2**27,
    }
    config = SimpleNamespace(DISABLE_JIT=False)
    modules = {
        "numpy": np,
        "numba": SimpleNamespace(
            __version__="0.68.1", config=config, get_num_threads=lambda: 2
        ),
        "wgpu": SimpleNamespace(__version__="0.33.0", GPUError=RuntimeError),
        "scipy": SimpleNamespace(__version__="1.15"),
        "scipy.ndimage": SimpleNamespace(
            uniform_filter=np.mean, correlate=np.correlate
        ),
        "cv2": SimpleNamespace(__version__="4.11", blur=np.mean, filter2D=np.correlate),
    }

    def load(name):
        if name not in modules:
            raise ModuleNotFoundError(name=name)
        return modules[name]

    info = {"device": identity["gpu"], "description": identity["driver"]}
    monkeypatch.setattr(doctor, "import_module", load)
    monkeypatch.setattr(threads, "thread_limit", lambda: 4)
    monkeypatch.setattr(gpu, "adapter", lambda: SimpleNamespace(info=info))
    monkeypatch.setattr(gpu, "device", lambda: SimpleNamespace(limits=limits))
    monkeypatch.setattr(compute, "identity", lambda: identity)
    return SimpleNamespace(
        identity=identity, limits=limits, config=config, modules=modules
    )


def test_numpy_only_cli_no_writes_or_private_data(tmp_path, capsys):
    doctor.main(["--json"])
    raw = capsys.readouterr().out
    data = json.loads(raw)
    assert data["cpu"] and data["os"] and data["python"] == platform.python_version()
    assert data["packages"]["numpy"]["version"] == np.__version__
    assert data["packages"]["numba"]["status"] == "missing"
    assert data["jit_available"] is data["vulkan_available"] is False
    assert data["compare_available"] is False and data["gpu"] is None
    assert data["power"]["ac_line"] is None
    assert data["sensors"]["status"] == "unavailable"
    assert data["policy"]["status"] == data["matmul"]["status"] == "missing"
    doctor.main([])
    text = capsys.readouterr().out
    assert text.strip() == doctor.format_diagnosis(data).strip()
    for hint in ("[vulkan]", "[jit]", "[compare]", "vega_compute.calibrate"):
        assert hint in text
    assert "private" not in raw + text and tmp_path.name not in raw + text
    assert not list(tmp_path.iterdir())


def test_usable_devices_and_matching_profiles(accelerated, monkeypatch):
    policy.path().write_text('{"machine":"CPU","policies":{"chain_1d":3}}')
    profile = json.dumps(
        {
            "identity": accelerated.identity,
            "sizes": {"128": {"tile": 0}, "512x2": {"tile": 8}},
        }
    )
    compute.PROFILE.write_text(profile)
    power = {"ac_line": False, "battery_percent": 20}
    monkeypatch.setattr(monitor, "power_status", lambda: power)
    data = doctor.diagnose()
    assert data["jit_available"] is data["vulkan_available"] is True
    assert data["compare_available"] is True
    assert data["thread_limit"] == 4
    assert data["gpu"] == "Example GPU" and data["driver"] == "Driver 1"
    assert data["limits"]["max-buffer-size"] == 2**28
    assert data["policy"]["status"] == data["matmul"]["status"] == "valid"
    assert data["power"] == power
    text = doctor.format_diagnosis(data)
    assert "Example GPU" in text and "Driver 1" in text and "20%" in text
    assert "private-host" not in text + json.dumps(data, allow_nan=False)
    assert compute.PROFILE.read_text() == profile


def test_disabled_jit_broken_opencv_and_insufficient_gpu_limits(accelerated):
    accelerated.config.DISABLE_JIT = True
    del accelerated.modules["cv2"].filter2D
    accelerated.limits["max-compute-invocations-per-workgroup"] = 128
    data = doctor.diagnose()
    assert not data["jit_available"] and not data["vulkan_available"]
    assert not data["compare_available"]
    text = doctor.format_diagnosis(data)
    assert "NUMBA_DISABLE_JIT" in text and "[compare]" in text and "limit" in text


def test_adapter_is_not_enough_when_driver_fails(accelerated, monkeypatch):
    def fail():
        raise RuntimeError("private-path")

    monkeypatch.setattr(gpu, "device", fail)
    data = doctor.diagnose()
    assert data["gpu"] == "Example GPU" and not data["vulkan_available"]
    assert "driver" in doctor.format_diagnosis(data).lower()
    assert "private-path" not in json.dumps(data)


@pytest.mark.parametrize(
    "document, status",
    [
        ("{", "invalid"),
        ("[]", "invalid"),
        ('{"policies":{}}', "invalid"),
        ('{"policies":{"chain_1d":true}}', "invalid"),
        ('{"policies":{"chain_1d":5}}', "stale"),
        ('{"machine":"private-cpu","policies":{"chain_1d":1}}', "foreign"),
    ],
)
def test_policy_diagnosis(accelerated, document, status):
    policy.path().write_text(document)
    data = doctor.diagnose()
    assert data["policy"]["status"] == status
    assert "private-cpu" not in json.dumps(data)
    assert policy.path().read_text() == document


@pytest.mark.parametrize(
    "changes, sizes, status",
    [
        ({"host": "private-other"}, {"256": {"tile": 4}}, "foreign"),
        ({"driver": "private-old"}, {"256": {"tile": 4}}, "stale"),
        ({"schema": 0}, {"256": {"tile": 4}}, "stale"),
        ({}, {"256": {"tile": 4.0}}, "invalid"),
        ({}, {"127x2": {"tile": 4}}, "invalid"),
        ({}, {"256x0": {"tile": 4}}, "invalid"),
        ({}, {"256": None}, "invalid"),
        ({}, {}, "invalid"),
    ],
)
def test_matmul_diagnosis(accelerated, changes, sizes, status):
    profile = {"identity": accelerated.identity | changes, "sizes": sizes}
    compute.PROFILE.write_text(json.dumps(profile))
    data = doctor.diagnose()
    assert data["matmul"]["status"] == status
    assert "private" not in json.dumps(data)


def test_snapshot_needs_fresh_finite_readings(tmp_path, capsys):
    path = tmp_path / "private-snapshot.json"
    path.write_text('{"temperature_c":58,"power_w":1e999,"name":"private-host"}')
    doctor.main(["--snapshot", str(path), "--json"])
    raw = capsys.readouterr().out
    sensors = json.loads(raw)["sensors"]
    assert "private" not in raw
    assert sensors["temperature_c"] == 58 and sensors["power_w"] is None
    assert sensors["status"] == "available"
    path.write_text('{"temperature_c":0,"power_w":0}')
    assert doctor.diagnose(snapshot=path)["sensors"]["status"] == "unavailable"
    path.write_text('{"temperature_c":58}')
    os.utime(path, (1, 1))
    assert doctor.diagnose(snapshot=path)["sensors"]["status"] == "unavailable"
