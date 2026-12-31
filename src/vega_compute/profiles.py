"""Exact per-operation choices. No sampling or policy edits on the dispatch path."""

import json
import os
import platform
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .analysis import protocol_id
from .monitor import power_status
from .policy import settings_file


def path():
    return settings_file("VEGA_COMPUTE_PROFILES", "confirmed.json")


def power():
    return (power_status() or {}).get("ac_line")


def spec(operation, shape, steps, offsets=None, weights=None):
    key = {
        "operation": operation,
        "shape": list(shape),
        "steps": steps,
        "dtype": "float32",
        "protocol": "fp32-host-v2",
    }
    if operation == "stencil":
        assert offsets is not None and weights is not None
        key.update(
            offsets=offsets.tolist(), weights=weights.tolist(), boundary="replicate"
        )
    return key


@lru_cache(maxsize=2)
def _machine(vulkan):
    import numba
    from numba.np.ufunc.parallel import threading_layer

    from .doctor import _cpu_name
    from .threads import thread_limit

    data = {
        "cpu": _cpu_name(),
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "threads": thread_limit(),
        "layer": threading_layer(),
    }
    if vulkan:
        from .compute import identity as device_identity

        device = device_identity()
        for name in ("wgpu", "gpu", "driver", "backend"):
            data[name] = device[name]
    return data


def identity(vulkan):
    import numba
    from numba.core import config

    if vars(config)["DISABLE_JIT"]:
        raise RuntimeError("Numba is disabled")
    numba.get_num_threads()  # Initialize the threading layer before asking for its name.
    return protocol_id({**_machine(vulkan), "wait": os.getenv("OMP_WAIT_POLICY")})


@lru_cache(maxsize=4)
def _read(file, signature):
    data = json.loads(file.read_text(encoding="utf8"))
    if (
        not isinstance(data, dict)
        or data.get("schema") != 1
        or not isinstance(data.get("entries"), dict)
    ):
        raise ValueError("Not a confirmed Vega Compute profile")
    return data["entries"]


def _entries(file):
    stat = file.stat()
    return _read(file, (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino))


def activate(key, threads, vulkan, cold):
    """Publish a confirmed choice atomically, retaining unrelated shapes."""
    if power() is not True:
        raise ValueError("Confirmed AC power required for activation")
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    entries = dict(_entries(target)) if target.exists() else {}
    entries[protocol_id(key)] = {
        "spec": key,
        "threads": threads,
        "vulkan": vulkan,
        "cold": cold,
        "identity": identity(vulkan),
        "confirmed": True,
    }
    with NamedTemporaryFile("w", dir=target.parent, delete=False, encoding="utf8") as f:
        json.dump({"schema": 1, "entries": entries}, f, indent=2, allow_nan=False)
    tmp = Path(f.name)
    try:
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def lookup(operation, shape, steps, offsets=None, weights=None):
    """Do not import GPU packages for unmatched or CPU-only entries."""
    from .threads import thread_limit

    target = path()
    if not os.path.exists(target):
        return None, "No confirmed profile"
    try:
        entries = _entries(target)
    except FileNotFoundError:
        return None, "No confirmed profile"
    except (OSError, ValueError):
        return None, "Unreadable profile"
    if weights is not None and not np.isfinite(weights).all():
        return None, "Non-finite coefficients"
    key = spec(operation, shape, steps, offsets, weights)
    entry = entries.get(protocol_id(key))
    if (
        not isinstance(entry, dict)
        or entry.get("spec") != key
        or entry.get("confirmed") is not True
    ):
        return None, "No confirmation for this exact workload"
    threads = entry.get("threads")
    vulkan = entry.get("vulkan")
    if (
        type(vulkan) is not bool
        or type(entry.get("cold")) is not bool
        or (vulkan and (operation != "stencil" or offsets is None or len(offsets) > 16))
        or type(threads) is not int
        or not (0 if operation == "chain" else 1) <= threads <= thread_limit()
    ):
        return None, "Invalid profile settings"
    if power() is not True:
        return None, "AC power absent or unknown"
    try:
        if identity(vulkan) != entry.get("identity"):
            return None, "Hardware, driver or runtime changed"
    except (ImportError, RuntimeError, OSError, ValueError):
        return None, "Profile backend unavailable"
    return entry, "Two compatible AC sessions confirmed this workload"


def cpu_threads(operation, shape, steps, offsets=None, weights=None):
    entry, _ = lookup(operation, shape, steps, offsets, weights)
    return entry["threads"] if entry else None
