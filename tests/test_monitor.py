"""Tests for power, load and session sensor readings."""

import json
import os

import pytest

from vega_compute import monitor


class _Fixed:
    def __init__(self, value):
        self.value = value

    def sample(self):
        return self.value


def test_power_status_shape():
    status = monitor.power_status()
    if status is None:
        pytest.skip("Power status unavailable on this platform")
    assert status["ac_line"] is None or isinstance(status["ac_line"], bool)
    assert status["battery_percent"] is None or 0 <= status["battery_percent"] <= 100


def test_linux_power_supply(tmp_path):
    mains = tmp_path / "AC"
    battery = tmp_path / "BAT0"
    mains.mkdir()
    battery.mkdir()
    (mains / "type").write_text("Mains\n")
    (mains / "online").write_text("1\n")
    (battery / "type").write_text("Battery\n")
    (battery / "capacity").write_text("57\n")
    assert monitor._linux_power(tmp_path) == {"ac_line": True, "battery_percent": 57}
    (mains / "online").write_text("0")
    (battery / "capacity").write_text("unknown")
    assert monitor._linux_power(tmp_path) == {"ac_line": False, "battery_percent": None}
    assert monitor._linux_power(tmp_path / "absent") is None


def test_linux_load_ignores_guest_and_counts_iowait_as_idle(tmp_path):
    stat = tmp_path / "stat"
    counter = monitor.CpuLoad()
    assert monitor._linux_times(stat) is None
    stat.write_text("cpu  10 0 0 50 0 0 0 0 0 0\ncpu0 1 1 1 1\n")
    first = monitor._linux_times(stat)
    assert first is not None and first == (50, 60)
    assert counter._update(*first) is None
    stat.write_text("cpu  20 0 0 70 10 0 0 0 8 0\n")
    second = monitor._linux_times(stat)
    assert second is not None and second == (80, 100)
    assert counter._update(*second) == 25.0
    assert counter._update(*second) is None


def test_monitor_without_sensors():
    mon = monitor.SessionMonitor(interval=0.0, background=False)
    with mon:
        pass
    assert mon.report()["sensors"] == {
        "source": "none",
        "temperature_c": None,
        "power_w": None,
        "ticks": 0,
        "reader_errors": 0,
    }


def test_monitor_aggregates_readings():
    readings = iter(
        [
            {"temperature_c": 45.0, "power_w": 12.0},
            {"temperature_c": 47.0, "power_w": 16.0},
        ]
    )
    mon = monitor.SessionMonitor(
        interval=0.0,
        background=False,
        reader=lambda: next(readings),
        counter=_Fixed(42.0),
    )
    with mon:
        mon.tick()
        mon.tick()
    report = mon.report()
    assert report["cpu_load_pct"] == {
        "min": 42.0,
        "mean": 42.0,
        "max": 42.0,
        "samples": 2,
    }
    assert report["sensors"]["temperature_c"] == {
        "min": 45.0,
        "mean": 46.0,
        "max": 47.0,
        "samples": 2,
    }
    assert report["sensors"]["power_w"]["max"] == 16.0
    assert report["sensors"]["source"] == "custom"
    assert report["sensors"]["ticks"] == 2
    assert report["sensors"]["reader_errors"] == 0


def test_monitor_discards_non_finite_readings():
    readings = iter(
        [
            {"temperature_c": float("nan"), "power_w": float("inf")},
            {"temperature_c": 50.0, "power_w": 10.0},
        ]
    )
    mon = monitor.SessionMonitor(
        interval=0.0, background=False, reader=lambda: next(readings)
    )
    with mon:
        mon.tick()
        mon.tick()
    sensors = mon.report()["sensors"]
    assert sensors["temperature_c"]["samples"] == 1
    assert sensors["power_w"]["mean"] == 10.0


def test_monitor_survives_reader_failure():
    def bad():
        raise OSError("bus")

    mon = monitor.SessionMonitor(interval=0.0, background=False, reader=bad)
    with mon:
        mon.tick()
        mon.tick()
    sensors = mon.report()["sensors"]
    assert sensors["reader_errors"] == 2
    assert sensors["temperature_c"] is None
    assert sensors["power_w"] is None


def test_monitor_without_load_counter():
    mon = monitor.SessionMonitor(interval=0.0, background=False, counter=_Fixed(None))
    with mon:
        mon.tick()
    assert mon.report()["cpu_load_pct"] is None


def test_lhm_reader_parses_cpu_sensors():
    payload = json.dumps(
        [
            {"Name": "CPU (Tctl/Tdie)", "SensorType": "Temperature", "Value": 52.0},
            {"Name": "CPU Package", "SensorType": "Power", "Value": 11.4},
            {"Name": "GPU Core", "SensorType": "Temperature", "Value": 40.0},
        ]
    )
    read = monitor.lhm_reader(lambda: payload)
    assert read is not None
    assert read() == {"temperature_c": 52.0, "power_w": 11.4}


def test_lhm_reader_unavailable():
    assert monitor.lhm_reader(lambda: "") is None
    assert monitor.lhm_reader(lambda: "not json") is None


def test_lhm_reader_ignores_missing_values():
    payload = json.dumps(
        [{"Name": "CPU Package", "SensorType": "Power", "Value": None}]
    )
    read = monitor.lhm_reader(lambda: payload)
    assert read is not None
    assert read() == {"temperature_c": None, "power_w": None}


def test_snapshot_reader_parses_bom_and_nulls(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text(
        "﻿" + json.dumps({"temperature_c": 61.5, "power_w": None, "ts": "x"}),
        encoding="utf-8",
    )
    reader = monitor.lhm_snapshot_reader(path)
    assert reader() == {"temperature_c": 61.5, "power_w": None}


def test_snapshot_reader_stale_missing_or_error(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text('{"temperature_c": 50.0, "power_w": 10.0}', encoding="utf-8")
    assert monitor.lhm_snapshot_reader(path, max_age=1.0, now=4e9)() is None
    assert monitor.lhm_snapshot_reader(tmp_path / "missing.json")() is None
    path.write_text('{"error": "driver"}', encoding="utf-8")
    assert monitor.lhm_snapshot_reader(path)() is None
    path.write_text("[]", encoding="utf-8")
    assert monitor.lhm_snapshot_reader(path)() is None


def test_select_sensors_prefers_wmi_then_snapshot(tmp_path):
    def wmi():
        return wmi_reader[0]

    wmi_reader: list[object] = [None]
    snapshot = tmp_path / "snap.json"
    assert monitor.select_sensors(snapshot, wmi=wmi) is None
    snapshot.write_text('{"temperature_c": 50.0, "power_w": 10.0}', encoding="utf-8")
    from_snapshot = monitor.select_sensors(snapshot, wmi=wmi)
    assert from_snapshot is not None and from_snapshot() == {
        "temperature_c": 50.0,
        "power_w": 10.0,
    }
    wmi_reader[0] = lambda: {"temperature_c": 60.0, "power_w": None}
    assert monitor.select_sensors(snapshot, wmi=wmi) is wmi_reader[0]


def test_sensor_query_uses_the_system_powershell(monkeypatch):
    import subprocess

    calls = []

    def run(command, **_):
        calls.append(command[0])
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(monitor.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", "system-root")
    monitor.lhm_reader()
    assert calls == [
        os.path.join(
            "system-root", "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
        )
    ]

    monkeypatch.setattr(monitor.sys, "platform", "linux")
    monitor.lhm_reader()
    assert len(calls) == 1
