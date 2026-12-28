"""Benchmark user callables without discovering or configuring compute devices."""

import json
import os
import platform
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from . import render
from .monitor import power_status
from .probe import measure


@dataclass
class BenchmarkResult:
    """One measured case, including raw timings and report-ready rows."""

    data: dict

    def summary(self) -> str:
        """Return a readable Markdown report."""
        return render.markdown(self.data)

    def save(self, path: str | Path) -> None:
        """Create a .json, .md or .html report without overwriting an existing file."""
        path = Path(path)
        match path.suffix.lower():
            case ".json":
                text = json.dumps(self.data, indent=2, allow_nan=False) + "\n"
            case ".md":
                text = self.summary()
            case ".html":
                text = render.html(self.data)
            case _:
                raise ValueError("Report path must end in .json, .md or .html")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as dest:
            dest.write(text)


def _signature(value):
    """Describe NumPy inputs, including reductions with identical scalar outputs."""
    if isinstance(value, np.ndarray):
        return (value.shape, value.dtype.str, value.strides)
    if isinstance(value, np.generic):
        return (value.shape, value.dtype.str)
    return type(value).__name__


def _environment() -> dict:
    from .doctor import _cpu_name

    return {
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "packages": {"numpy": {"status": "available", "version": np.__version__}},
        "power": power_status() or {"ac_line": None, "battery_percent": None},
    }


def benchmark(
    mapping: Mapping[str, Callable[..., Any]],
    *,
    args: tuple = (),
    kwargs: Mapping[str, Any] | None = None,
    reference: str,
    repetitions: int = 30,
    synchronize: Mapping[str, Callable[[], None]] | None = None,
    adaptive: bool = False,
    atol: float = 1e-6,
    rtol: float = 1e-5,
    workload: str | None = None,
    workload_id: str | None = None,
    steps: int = 1,
) -> BenchmarkResult:
    """Compare numeric array or scalar results against a named reference.

    All functions receive the same arguments; do not mutate inputs. The first
    reference result is copied after synchronization. Every call must match its
    shape and dtype and return finite values within the specified tolerances.
    Supply zero-argument synchronize callbacks by runner name for async work.
    The pre-call drain is untimed; the post-call drain is timed. Conversion to
    NumPy and validation are untimed, so do any required readback in the runner.

    Repetitions exclude one warmup per runner. In adaptive mode use a cap of
    at least eight repetitions divisible by the number of runners. Steps is a
    descriptive label, not a loop count. For CI comparisons set workload_id to
    a stable, public identifier covering input generation, settings, devices
    and dependencies not captured here. Values and implementation source are
    not fingerprinted. Without an ID, comparisons are exploratory only.
    """
    from .report import record_case, rows_for

    if not isinstance(reference, str) or reference not in mapping:
        raise ValueError("reference must name a runner")
    for label in (workload, workload_id):
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("Workload labels must be nonempty strings")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(repetitions) is not int or type(adaptive) is not bool:
        raise ValueError("Expected integer repetitions and boolean adaptive")
    if synchronize is not None and (
        not isinstance(synchronize, Mapping)
        or any(
            name not in mapping or not callable(fn) for name, fn in synchronize.items()
        )
    ):
        raise ValueError("synchronize must map known runner names to callbacks")

    kwargs = kwargs or {}
    runners = {}
    for name, fn in mapping.items():
        if not isinstance(name, str) or not name.strip() or not callable(fn):
            raise ValueError("Expected callable runners with nonempty string names")
        runners[name] = partial(fn, *args, **kwargs) if args or kwargs else fn
    label = workload or workload_id or "User benchmark"
    protocol = {
        "kind": "python-call-v1",
        "workload": label,
        "workload_id": workload_id,
        "steps": steps,
        "reference": reference,
        "order": list(runners),
        "synchronize": sorted(synchronize or ()),
        "repetitions": repetitions,
        "adaptive": adaptive,
        "atol": float(atol),
        "rtol": float(rtol),
        "args": [_signature(x) for x in args],
        "kwargs": {k: _signature(x) for k, x in kwargs.items()},
    }
    diagnosis = _environment()
    timings = measure(
        reference,
        runners,
        repetitions,
        report_first=True,
        report_error=True,
        synchronize=synchronize,
        adaptive=adaptive,
        atol=atol,
        rtol=rtol,
    )
    power_end = power_status()
    output = timings[reference]
    shape = "x".join(map(str, output.pop("shape"))) or "scalar"
    dtype = output.pop("dtype")
    protocol.update(shape=shape, dtype=dtype)
    case = record_case(
        label, shape, steps, timings, protocol=protocol, reference=reference
    )
    case.update(dtype=dtype, reference=reference, workload_id=workload_id)
    notes = [
        f"Reference: {reference}. Output dtype: {dtype}. One warmup per runner.",
        "Timing includes any post-call synchronization, not conversion to NumPy or validation.",
        "No device or driver discovery. Only Python and NumPy versions are checked here.",
    ]
    if workload_id is None:
        notes.append("No workload_id: comparisons are exploratory only, not for CI.")
    if any((p or {}).get("ac_line") is False for p in (diagnosis["power"], power_end)):
        notes.append("Battery power detected. Repeat on AC power for comparisons.")
    cases = [case]
    return BenchmarkResult(
        {
            "mode": "benchmark",
            "generated": datetime.now(UTC).isoformat(timespec="seconds"),
            "version": version("vega-compute"),
            "diagnosis": diagnosis,
            "diagnosis_text": (
                f"{diagnosis['cpu']} · {diagnosis['os']}\n"
                f"Python {diagnosis['python']} · NumPy {np.__version__}"
            ),
            "power_end": power_end,
            "policies": {},
            "cases": cases,
            "rows": rows_for(cases),
            "recommendations": [],
            "notes": notes,
        }
    )
