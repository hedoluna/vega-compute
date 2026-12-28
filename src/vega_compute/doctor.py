"""Check compute backends, power, sensors and local profiles without calibrating."""

import argparse
import json
import math
import os
import platform
import re
import sys
from importlib import import_module
from pathlib import Path
from subprocess import TimeoutExpired

from . import compute, gpu, monitor, policy, threads

_EXTRAS = {
    "numpy": None,
    "numba": "jit",
    "wgpu": "vulkan",
    "scipy": "compare",
    "cv2": "compare",
    "optuna": "tune",
    "psutil": "monitor",
}
# Native extensions can fail at import even with installed package metadata.
_IMPORT_ERRORS = (ImportError, OSError, RuntimeError, ValueError, AttributeError)


def _cpu_name():
    try:
        if sys.platform == "win32":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
                return winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip()
        if sys.platform == "linux":
            with open("/proc/cpuinfo", encoding="utf8") as stream:
                for line in stream:
                    if line.startswith("model name"):
                        return line.partition(":")[2].strip()
    except (OSError, UnicodeError):
        pass
    return platform.processor() or platform.machine() or "unknown"


def _packages():
    packages = {}
    modules = {}
    for name in _EXTRAS:
        version = None
        try:
            module = import_module(name)
            version = module.__version__
            if name == "scipy":
                ndimage = import_module("scipy.ndimage")
                if not (
                    callable(ndimage.uniform_filter) and callable(ndimage.correlate)
                ):
                    raise ImportError
            elif name == "cv2" and not (
                callable(module.blur) and callable(module.filter2D)
            ):
                raise ImportError
        except _IMPORT_ERRORS as exc:
            missing = isinstance(exc, ModuleNotFoundError) and exc.name == name
            status = "missing" if missing else "broken"
        else:
            modules[name] = module
            status = "available"
        packages[name] = {"status": status, "version": version}
    return packages, modules


def _jit(numba):
    if numba is None:
        return None, "Unavailable. Install or repair vega-compute[jit]."
    try:
        if numba.config.DISABLE_JIT:
            return None, "Disabled. Unset NUMBA_DISABLE_JIT to enable compilation."
        limit = threads.thread_limit()
        active = numba.get_num_threads()
    except (*_IMPORT_ERRORS, KeyError):
        return None, "Cannot start Numba threads. Check the threading layer."
    return limit, f"Available, {active} active threads (limit {limit})."


def _vulkan(wgpu):
    result = {"gpu": None, "driver": None, "limits": {}, "vulkan_available": False}
    if wgpu is None:
        result["vulkan_message"] = (
            "Unavailable. Install or repair vega-compute[vulkan]."
        )
        return result
    # The 1D kernels use 256 lanes and stencils use 16 x 16 workgroups.
    required = {
        "max-compute-invocations-per-workgroup": 256,
        "max-compute-workgroup-size-x": 256,
        "max-compute-workgroup-size-y": 16,
        "max-compute-workgroups-per-dimension": 1,
        "max-buffer-size": 4,
        "max-storage-buffer-binding-size": 4,
    }
    try:
        info = gpu.adapter().info
        result.update(gpu=info["device"], driver=info["description"])
        limits = gpu.device().limits
        result["limits"] = {key: limits[key] for key in required}
    except (*_IMPORT_ERRORS, KeyError, wgpu.GPUError):
        result["vulkan_message"] = (
            "Cannot open a compatible integrated or discrete GPU. Check the Vulkan driver."
        )
        return result
    for key, minimum in required.items():
        if limits[key] < minimum:
            result["vulkan_message"] = (
                f"Insufficient device limit: need {key} >= {minimum}."
            )
            return result
    result.update(vulkan_available=True, vulkan_message="Available.")
    return result


def _sensors(snapshot):
    source = "LHM snapshot" if snapshot is not None else "LHM WMI"
    try:
        reader = None
        if snapshot is not None:
            reader = monitor.lhm_snapshot_reader(snapshot)
        elif sys.platform == "win32":
            reader = monitor.lhm_reader()
        sample = reader() if reader else None
    except (OSError, ValueError, OverflowError, TimeoutExpired):
        sample = None
    values = {}
    for field in ("temperature_c", "power_w"):
        value = sample.get(field) if sample else None
        # The LHM helper can return zeroes when its driver is unavailable.
        values[field] = (
            value if value is not None and math.isfinite(value) and value > 0 else None
        )
    available = any(value is not None for value in values.values())
    return {
        "source": source if available or snapshot is not None else None,
        "status": "available" if available else "unavailable",
        **values,
    }


def _policy_status(data, limit):
    counts = data.get("policies")
    machine = data.get("machine", "")
    if (
        not isinstance(machine, str)
        or not isinstance(counts, dict)
        or policy.DEFAULTS.keys().isdisjoint(counts)
        or any(type(n) is not int or n < 1 for n in counts.values())
    ):
        return "invalid", "Expected positive integer thread counts."
    if machine and machine != platform.processor():
        return "foreign", "Calibrated for a different processor."
    if limit and any(counts.get(key, 0) > limit for key in policy.DEFAULTS):
        return "stale", "A calibrated count exceeds the Numba thread limit."
    return "valid", ", ".join(
        f"{k}={counts[k]}" for k in policy.DEFAULTS if k in counts
    )


def _valid_entry(shape, entry):
    # Match the canonical keys used by compute.selected, including repeated products.
    match = re.fullmatch(r"([1-9][0-9]{2,3})(?:x([1-9][0-9]*))?", shape)
    if not match or match[2] == "1" or not isinstance(entry, dict):
        return False
    tile = entry.get("tile")
    return (
        int(match[1]) in range(128, 4097, 128)
        and type(tile) is int
        and tile in (0, 4, 8)
    )


def _matmul_status(data, available):
    identity = data.get("identity")
    sizes = data.get("sizes")
    if (
        not isinstance(identity, dict)
        or type(identity.get("schema")) is not int
        or not all(
            isinstance(identity.get(key), str)
            for key in ("cpu", "host", "gpu", "driver", "backend", "numpy", "wgpu")
        )
        or not isinstance(sizes, dict)
        or not sizes
        or not all(_valid_entry(k, v) for k, v in sizes.items())
    ):
        return "invalid", "Invalid identity, shape or tile."
    # Compare locally only: identity includes the private hostname.
    if identity["host"] != platform.node() or identity["cpu"] != platform.processor():
        return "foreign", "Calibrated on a different machine."
    if not available:
        return "unverified", "Restore Vulkan to check the device and driver."
    current = compute.identity()
    if identity["gpu"] != current["gpu"]:
        return "foreign", "Calibrated on a different GPU."
    if identity != current:
        return "stale", "Driver, backend, schema or package versions have changed."
    return "valid", f"{len(sizes)} calibrated shape(s)."


def _profile(path, check, context, command):
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        if isinstance(data, dict):
            status, message = check(data, context)
        else:
            status, message = "invalid", "Expected a JSON object."
    except FileNotFoundError:
        status, message = "missing", "No local calibration."
    except OSError:
        status, message = "unreadable", "Check file permissions."
    except (ValueError, RecursionError):
        status, message = "invalid", "Cannot decode profile JSON."
    if status in {"missing", "invalid", "foreign", "stale"}:
        message += f" To calibrate separately: python -m {command} --output trial.json"
    return {"status": status, "message": message}


def diagnose(snapshot: Path | str | None = None) -> dict:
    """Return shareable diagnostics. Never expose profile contents or exception text."""
    packages, modules = _packages()
    limit, jit_message = _jit(modules.get("numba"))
    vulkan = _vulkan(modules.get("wgpu"))
    power = monitor.power_status() or {"ac_line": None, "battery_percent": None}
    return {
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "packages": packages,
        "jit_available": limit is not None,
        "jit_message": jit_message,
        "thread_limit": limit,
        "compare_available": "scipy" in modules and "cv2" in modules,
        **vulkan,
        "power": power,
        "sensors": _sensors(snapshot),
        "policy": _profile(
            policy.path(), _policy_status, limit, "vega_compute.calibrate"
        ),
        "matmul": _profile(
            compute.PROFILE, _matmul_status, vulkan["vulkan_available"], "vega_compute"
        ),
    }


def format_diagnosis(data: dict) -> str:
    """Render the same diagnostics for a terminal or a text report."""
    packages = []
    for name, info in data["packages"].items():
        label = "OpenCV" if name == "cv2" else name
        detail = info["version"] or ""
        if info["status"] != "available":
            detail += f" {info['status']} (install vega-compute[{_EXTRAS[name]}])"
        packages.append(f"{label} {detail.strip()}")
    lines = [
        f"CPU: {data['cpu']} ({data['logical_cpus'] or 'unknown'} logical CPUs)",
        f"OS: {data['os']}; Python {data['python']}",
        "Packages: " + ", ".join(packages),
        f"Numba: {data['jit_message']}",
        f"Vulkan: {data['vulkan_message']}",
    ]
    if data["gpu"]:
        lines.append(f"GPU: {data['gpu']}; driver: {data['driver']}")
    if data["limits"]:
        lines.append(
            "Limits: " + ", ".join(f"{k}={v}" for k, v in data["limits"].items())
        )
    power = data["power"]
    supply = {
        True: "AC",
        False: "battery (connect AC before benchmarking)",
        None: "unknown",
    }
    charge = power["battery_percent"]
    lines.append(
        "Power: "
        + supply[power["ac_line"]]
        + (f", {charge}%" if charge is not None else "")
    )
    sensors = data["sensors"]
    if sensors["status"] == "available":
        readings = [
            f"{sensors[key]:g} {unit}"
            for key, unit in (("temperature_c", "C"), ("power_w", "W"))
            if sensors[key] is not None
        ]
        lines.append(f"Sensors ({sensors['source']}): {', '.join(readings)}")
    else:
        lines.append(
            "Sensors: unavailable. Use --snapshot with LHM readings under 10 seconds old."
        )
    for key, label in (("policy", "Thread policy"), ("matmul", "Matmul profile")):
        profile = data[key]
        lines.append(f"{label}: {profile['status']}. {profile['message']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON"
    )
    parser.add_argument("--snapshot", type=Path, help="Read an existing LHM snapshot")
    args = parser.parse_args(argv)
    data = diagnose(snapshot=args.snapshot)
    print(
        json.dumps(data, indent=2, allow_nan=False)
        if args.json
        else format_diagnosis(data)
    )
