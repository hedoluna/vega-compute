"""Alimentazione, carico della CPU e letture opzionali dei sensori.

Le misure restano indipendenti dalla raccolta: il monitor campiona fuori dal
percorso cronometrato e i campioni grezzi restano privi di dati privati.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from statistics import fmean
from typing import Protocol

Reader = Callable[[], "Mapping[str, float | None] | None"]


def power_status():
    """Alimentazione AC e percentuale di batteria; None fuori da Windows."""
    if sys.platform != "win32":
        return None
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [
            ("ac_line", ctypes.c_byte),
            ("battery_flag", ctypes.c_byte),
            ("battery_percent", ctypes.c_byte),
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
    """Percentuale di occupazione della CPU fra due chiamate consecutive."""

    def __init__(self):
        self._previous: tuple[int, int] | None = None

    def sample(self) -> float | None:
        if sys.platform != "win32":
            return None
        import ctypes

        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return None
        total = kernel.value + user.value
        if self._previous is None:
            self._previous = (idle.value, total)
            return None
        idle_delta = idle.value - self._previous[0]
        total_delta = total - self._previous[1]
        self._previous = (idle.value, total)
        if total_delta <= 0:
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
    """Raccoglie alimentazione, carico e sensori durante una sessione.

    Il fondo dei campioni avviene in un thread separato con intervallo fisso,
    oppure in modo sincrono con background=False per le prove deterministiche.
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
            raise RuntimeError("Monitor già avviato")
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
            raise RuntimeError("Monitor mai avviato")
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

    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", LHM_QUERY],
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
    """Lettura dal file istantaneo scritto da benchmarks/lhm_live.ps1.

    Il file resta valido per max_age secondi dalla scrittura: oltre, il
    lettore segnala l'assenza del servizio restituendo None.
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
    """Scelta del lettore sensori: WMI di LibreHardwareMonitor, poi file.

    La verifica sulla presenza del file avviene una sola volta, alla
    selezione; il monitor sceglie alla partenza della sessione.
    """
    reader = (wmi or lhm_reader)()
    if reader is not None:
        return reader
    if snapshot is not None and os.path.exists(snapshot):
        return lhm_snapshot_reader(snapshot)
    return None


def lhm_reader(runner=None) -> Reader | None:
    """Lettura dei sensori CPU di LibreHardwareMonitor; None se assente.

    La prima chiamata sonda la disponibilità del servizio WMI e resta fuori
    dal percorso cronometrato; se il servizio non risponde non c'è lettura.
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
