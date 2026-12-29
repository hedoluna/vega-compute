"""AC power, CPU load and optional sensor readings.

Measurements stay independent of collection: the monitor samples outside the
timed path and the raw samples remain free of private data.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from statistics import fmean
from typing import Protocol

Reader = Callable[[], "Mapping[str, float | None] | None"]


def _read_supply(path: Path):
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def _linux_power(root: Path):
    online = []
    capacities = []
    try:
        for supply in root.iterdir():
            if _read_supply(supply / "scope") == "Device":
                continue
            kind = _read_supply(supply / "type")
            if kind == "Battery":
                value = _read_supply(supply / "capacity")
                if value and value.isdecimal() and 0 <= int(value) <= 100:
                    capacities.append(int(value))
            elif kind in {"Mains", "USB", "USB_C", "USB_PD", "Wireless"}:
                state = _read_supply(supply / "online")
                if state in {"0", "1"}:
                    online.append(state == "1")
    except OSError:
        return None
    if not online and not capacities:
        return None
    return {
        "ac_line": any(online) if online else None,
        # Combining percentages requires each pack's full energy.
        "battery_percent": capacities[0] if len(capacities) == 1 else None,
    }


def _linux_times(path: Path):
    try:
        with path.open(encoding="ascii") as stream:
            fields = stream.readline().split()
        if len(fields) < 5 or fields[0] != "cpu":
            return None
        # The guest columns have already been counted in user and nice.
        times = tuple(map(int, fields[1:9]))
    except (OSError, ValueError):
        return None
    return sum(times[3:5]), sum(times)


def _posix_stats():
    if os.name == "posix":
        try:
            import psutil
        except ImportError:
            return None
        return psutil
    return None


def power_status():
    """External power and battery percentage where the OS exposes them."""
    if sys.platform == "linux":
        return _linux_power(Path("/sys/class/power_supply"))
    if sys.platform != "win32":
        stats = _posix_stats()
        if stats is None or not hasattr(stats, "sensors_battery"):
            return None
        try:
            battery = stats.sensors_battery()
        except (OSError, NotImplementedError):
            return None
        if battery is None:
            return None
        return {"ac_line": battery.power_plugged, "battery_percent": battery.percent}
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [
            # Unsigned: the API's "unknown" is 255, which c_byte reads as -1.
            ("ac_line", ctypes.c_ubyte),
            ("battery_flag", ctypes.c_ubyte),
            ("battery_percent", ctypes.c_ubyte),
            ("system_status_flag", ctypes.c_byte),
            ("battery_life", ctypes.c_ulong),
            ("battery_full_life", ctypes.c_ulong),
        ]

    status = _Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    return {
        "ac_line": None if status.ac_line == 255 else status.ac_line == 1,
        "battery_percent": None
        if status.battery_percent == 255
        else status.battery_percent,
    }


class CpuLoad:
    """CPU utilization percentage between two consecutive calls."""

    def __init__(self):
        self._previous: tuple[float, float] | None = None

    def sample(self) -> float | None:
        if sys.platform == "linux":
            times = _linux_times(Path("/proc/stat"))
            return self._update(*times) if times else None
        if sys.platform != "win32":
            stats = _posix_stats()
            if stats is None:
                return None
            try:
                cpu = stats.cpu_times()
            except (OSError, NotImplementedError):
                return None
            return self._update(cpu.idle, sum(cpu))
        import ctypes

        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return None
        return self._update(idle.value, kernel.value + user.value)

    def _update(self, idle: float, total: float) -> float | None:
        previous = self._previous
        self._previous = idle, total
        if previous is None:
            return None
        idle_delta = idle - previous[0]
        total_delta = total - previous[1]
        if total_delta <= 0 or not 0 <= idle_delta <= total_delta:
            return None
        return 100.0 * (1.0 - idle_delta / total_delta)


class _Counter(Protocol):
    def sample(self) -> float | None: ...


def _stats(values):
    if not values:
        return None
    return {
        "min": min(values),
        "mean": fmean(values),
        "max": max(values),
        "samples": len(values),
    }


class SessionMonitor:
    """Collects power, load and sensors during a session.

    Sampling runs in a separate thread with a fixed interval, or
    synchronously with background=False for deterministic tests.
    """

    def __init__(
        self,
        interval=1.0,
        *,
        reader: Reader | None = None,
        source: str | None = None,
        background=True,
        power=power_status,
        counter: _Counter | None = None,
    ):
        self.interval = interval
        self.background = background
        self.reader = reader
        self._source = source or ("custom" if reader else "none")
        self._power = power
        self._counter: _Counter = counter or CpuLoad()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loads: list[float] = []
        self._temps: list[float] = []
        self._powers: list[float] = []
        self._reader_errors = 0
        self._ticks = 0
        self._status = None
        self._started = False
        self._seconds = 0.0
        self._t0 = 0.0

    def start(self):
        if self._started:
            raise RuntimeError("Monitor already started")
        self._started = True
        self._status = self._power()
        self._counter.sample()
        self._t0 = time.perf_counter()
        if self.background and self.interval > 0:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.tick()

    def tick(self):
        load = self._counter.sample()
        if load is not None:
            self._loads.append(load)
        if self.reader is None:
            return
        try:
            reading = self.reader()
        except (OSError, ValueError):
            self._reader_errors += 1
            return
        if not reading:
            return
        for key, target in (("temperature_c", self._temps), ("power_w", self._powers)):
            value = reading.get(key)
            if value is not None and math.isfinite(value):
                target.append(float(value))
        self._ticks += 1

    def stop(self):
        if not self._started:
            raise RuntimeError("Monitor never started")
        self._seconds = time.perf_counter() - self._t0
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def report(self):
        return {
            "ac_line": self._status["ac_line"] if self._status else None,
            "battery_percent": (
                self._status["battery_percent"] if self._status else None
            ),
            "cpu_load_pct": _stats(self._loads),
            "seconds": round(self._seconds, 3),
            "sensors": {
                "source": self._source,
                "temperature_c": _stats(self._temps),
                "power_w": _stats(self._powers),
                "ticks": self._ticks,
                "reader_errors": self._reader_errors,
            },
        }


LHM_QUERY = (
    "Get-CimInstance -Namespace root/LibreHardwareMonitor -ClassName Sensor "
    "| Where-Object { $_.SensorType -in @('Temperature','Power') "
    "-and $_.Name -match 'CPU' } "
    "| Select-Object Name, SensorType, Value | ConvertTo-Json -Compress"
)


def _default_runner() -> str:
    import subprocess

    if sys.platform != "win32":
        return ""
    # Full path: Windows searches the current folder before System32 for a
    # bare program name.
    powershell = os.path.join(
        os.environ.get("SystemRoot") or r"C:\Windows",
        "System32",
        "WindowsPowerShell",
        "v1.0",
        "powershell.exe",
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-Command", LHM_QUERY],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return result.stdout


def _rows(runner) -> list:
    try:
        rows = json.loads(runner() or "[]")
    except (OSError, ValueError):
        return []
    if isinstance(rows, dict):
        return [rows]
    return rows if isinstance(rows, list) else []


def _pick(rows, kind):
    for row in rows:
        if row.get("SensorType") == kind and "CPU" in str(row.get("Name") or ""):
            value = row.get("Value")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    return None


def lhm_snapshot_reader(path, *, max_age=10.0, now=None) -> Reader:
    """Reads the snapshot file written by benchmarks/lhm_live.ps1.

    The file stays valid for max_age seconds after being written: beyond
    that, the reader reports the absence of the service by returning None.
    """

    def read():
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        current = time.time() if now is None else now
        if current - mtime > max_age:
            return None
        try:
            with open(path, encoding="utf-8-sig") as stream:
                data = json.load(stream)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or "error" in data:
            return None
        temp = data.get("temperature_c")
        power = data.get("power_w")
        return {
            "temperature_c": float(temp)
            if isinstance(temp, (int, float)) and not isinstance(temp, bool)
            else None,
            "power_w": float(power)
            if isinstance(power, (int, float)) and not isinstance(power, bool)
            else None,
        }

    return read


def select_sensors(snapshot=None, wmi=None) -> Reader | None:
    """Sensor reader selection: LibreHardwareMonitor WMI, then file.

    The file existence check happens once, at selection time; the monitor
    chooses at session start.
    """
    reader = (wmi or lhm_reader)()
    if reader is not None:
        return reader
    if snapshot is not None and os.path.exists(snapshot):
        return lhm_snapshot_reader(snapshot)
    return None


def lhm_reader(runner=None) -> Reader | None:
    """Reads LibreHardwareMonitor CPU sensors; None if unavailable.

    The first call probes WMI service availability and stays outside the
    timed path; if the service does not respond there is no reading.
    """
    runner = runner or _default_runner
    if not _rows(runner):
        return None

    def read() -> dict[str, float | None]:
        rows = _rows(runner)
        return {
            "temperature_c": _pick(rows, "Temperature"),
            "power_w": _pick(rows, "Power"),
        }

    return read
