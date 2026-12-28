"""Local, opt-in exports of built-in machine reports, never custom benchmarks.

This reduces identifying information, not the uniqueness of a machine: hardware,
software versions and timing patterns can still fingerprint it. Review before
sharing. The checksum identifies the exported bytes; it is not a signature.
"""

import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path

_PACKAGES = ("numpy", "numba", "wgpu", "scipy", "cv2", "optuna", "psutil")
_POLICIES = ("chain_1d", "stencil_2d")
_FILTER = {"numpy", "cpu", "scipy.ndimage.correlate", "cv2.filter2D", "vulkan"}
_GRID = r"[1-9][0-9]*x[1-9][0-9]*"
_CASES = {
    "1D chain": (r"[1-9][0-9]*", {"numpy", "cpu_jit", "gpu_fused"}),
    "3x3 box": (
        _GRID,
        {"numpy", "cpu_stencil", "gpu_resident", "gpu_upload_once", "gpu_roundtrip"},
    ),
    "Transfer phases": (
        r"[1-9][0-9]* bytes",
        {"empty", "upload", "read", "copy", "roundtrip"},
    ),
    "Library comparison: box": (
        _GRID,
        _FILTER | {"scipy.ndimage.uniform_filter", "cv2.blur"},
    ),
    "Library comparison: weighted": (_GRID, _FILTER),
    "Library comparison: slope": (_GRID, {"numpy.gradient", "cpu"}),
}

# OS, driver and processor labels come from outside the application. Do not
# treat a vendor prefix, printable characters or absence of slashes as consent
# to publish the rest of the string. Prefer unknown to an unrecognized label.
_VERSION = r"[0-9]+(?:\.[0-9]+){1,4}(?:(?:a|b|rc|\.dev|\.post)[0-9]+)?"
_OS = (
    r"(?:Windows|Linux|Darwin|FreeBSD) [0-9]+(?:\.[0-9]+){0,3}"
    r"(?:-[0-9]+)?(?:-generic|-amd64|-arm64|-microsoft-standard-WSL2)?"
    r" \((?:AMD64|x86_64|x86|i686|aarch64|arm64|ARM64|armv7l|ppc64le|riscv64)\)"
)
_DRIVER = (
    r"(?:(?:Mesa|NVIDIA|Intel|AMD|Driver) )?"
    + _VERSION
    + r"(?: \(AMD proprietary shader compiler\))?"
)
_MODEL_TOKEN = re.compile(
    r"(?:Intel|Core|Xeon|Pentium|Celeron|Iris|Arc|Radeon)(?:\(R\)|\(TM\))?"
    r"|AMD|Ryzen|Threadripper|EPYC|Athlon|NVIDIA|GeForce|Quadro|Apple|Ultra|Max|Pro"
    r"|CPU|GPU|Graphics|Processor|with|PRO|Gold|Silver|Platinum|Gen|Laptop|Mobile"
    r"|HD|UHD|Xe|Vega|RX|XT|XTX|RTX|GTX|GT|Ti|SUPER|Ada|Generation"
    r"|[0-9]{1,2}(?:th|st|nd|rd|-Core)|[0-9](?:\.[0-9]+)?GHz|@"
    r"|(?:i[3579]-|[AMN])?[0-9]{1,5}(?:G[147]|X3D|[HXKUFSGMTP][XKFSU]?)?"
)
_VENDORS = {"AMD", "Intel", "Intel(R)", "NVIDIA", "Apple", "Radeon", "GeForce"}


def _match(value, pattern):
    return value if isinstance(value, str) and re.fullmatch(pattern, value) else None


def _model(value):
    if not isinstance(value, str):
        return None
    words = value.split()
    if (
        words
        and not _VENDORS.isdisjoint(words)
        and all(_MODEL_TOKEN.fullmatch(word) for word in words)
    ):
        return " ".join(words)
    return None


def _numbers(data, keys):
    return {k: data[k] for k in keys if type(data.get(k)) in (int, float)}


def _power(data):
    if not data:
        return None
    ac = data.get("ac_line")
    charge = data.get("battery_percent")
    return {
        "ac_line": ac if type(ac) is bool else None,
        "battery_percent": charge
        if type(charge) in (float, int) and 0 <= charge <= 100
        else None,
    }


def _diagnosis(data):
    packages = {}
    for key in _PACKAGES:
        entry = data.get("packages", {}).get(key)
        if entry:
            packages[key] = {
                "status": _match(entry.get("status"), "available|broken|missing"),
                "version": _match(entry.get("version"), _VERSION),
            }
    result = {
        "cpu": _model(data.get("cpu")),
        "gpu": _model(data.get("gpu")),
        "driver": _match(data.get("driver"), _DRIVER),
        "os": _match(data.get("os"), _OS),
        "python": _match(data.get("python"), _VERSION),
        "packages": packages,
        "power": _power(data.get("power")),
        **_numbers(data, ("logical_cpus", "thread_limit")),
    }
    for key in ("jit_available", "vulkan_available", "compare_available"):
        if type(data.get(key)) is bool:
            result[key] = data[key]
    return result


def _timing(run):
    samples = run["samples_ns"]
    if (
        not isinstance(samples, list)
        or not samples
        or not all(type(t) is int and t >= 0 for t in samples)
    ):
        raise ValueError("Expected raw nanosecond samples")
    result = _numbers(run, ("median_ns", "first_ns", "max_abs_error", "GB_s"))
    result["samples_ns"] = samples
    for key, fields, interval, flag in (
        (
            "stats",
            ("p50_ns", "p90_ns", "p95_ns", "drift_pct", "order_effect_pct"),
            "ci95_ns",
            "reliable",
        ),
        ("paired", ("wins", "speedup"), "ci95", "confirmed"),
    ):
        if key in run:
            stats = run[key]
            subset = _numbers(stats, fields)
            if type(stats.get(flag)) is bool:
                subset[flag] = stats[flag]
            ci = stats.get(interval)
            if (
                isinstance(ci, list)
                and len(ci) == 2
                and all(type(n) in (int, float) for n in ci)
            ):
                subset[interval] = ci
            result[key] = subset
    return result


def _case(case):
    workload, shape, steps = case["workload"], case["shape"], case["steps"]
    runners = case["runners"]
    protocol_id = _match(case.get("protocol_id"), "[0-9a-f]{64}")
    rotated = case.get("rotated", True)
    # Never filter individual runners: doing so would change rotation positions
    # and invalidate both the statistics and the protocol identity.
    if (
        workload not in _CASES
        or not _match(shape, _CASES[workload][0])
        or type(steps) is not int
        or steps < 1
        or not runners
        or not runners.keys() <= _CASES[workload][1]
        or not protocol_id
        or type(rotated) is not bool
    ):
        raise ValueError("Only built-in report cases with a protocol ID can be shared")
    return {
        "workload": workload,
        "shape": shape,
        "steps": steps,
        "protocol_id": protocol_id,
        "rotated": rotated,
        "runners": {name: _timing(run) for name, run in runners.items()},
    }


def _trials(data):
    if not data:
        return {}
    counts = data["counts"]
    if not isinstance(counts, list) or not all(
        type(count) is int and count > 0 for count in counts
    ):
        raise ValueError("Expected positive thread counts")
    allowed = {"numpy", "serial"} | {f"parallel_{n}" for n in counts}
    sweeps = {}
    for key in _POLICIES:
        if key in data["sweeps"]:
            runs = data["sweeps"][key]
            if not runs.keys() <= allowed:
                raise ValueError("Unexpected thread sweep runner")
            sweeps[key] = {name: _timing(run) for name, run in runs.items()}
    return {
        "counts": counts,
        **_numbers(data, ("chain_size", "chain_steps", "slope_side")),
        "sweeps": sweeps,
    }


def _export(data):
    if data.get("mode") not in ("quick", "full"):
        raise ValueError("Sharing is limited to built-in quick and full reports")
    result = {
        "mode": data["mode"],
        "version": _match(data.get("version"), _VERSION),
        **_numbers(data, ("seed",)),
        "diagnosis": _diagnosis(data["diagnosis"]),
        "power_end": _power(data.get("power_end")),
        "policies": _numbers(data.get("policies", {}), _POLICIES),
        "thread_trials": _trials(data.get("thread_trials")),
        "cases": [_case(case) for case in data["cases"]],
    }
    comparison = data.get("comparison")
    if comparison:
        result["comparison"] = {
            **_numbers(comparison, ("side", "seed", "steps", "requested_reps")),
            "threads": _numbers(comparison["threads"], ("numba", "opencv")),
            "dtype": _match(comparison.get("dtype"), "float32"),
        }
    return result


def save(data: dict, path: Path) -> None:
    """Exclusively create the local JSON file and a digest-only .sha256 sidecar."""
    raw = (json.dumps(_export(data), indent=2, allow_nan=False) + "\n").encode("utf-8")
    digest = (hashlib.sha256(raw).hexdigest() + "\n").encode("ascii")
    checksum = path.with_name(path.name + ".sha256")
    with ExitStack() as rollback:
        for destination, content in ((path, raw), (checksum, digest)):
            with destination.open("xb") as stream:
                rollback.callback(destination.unlink, missing_ok=True)
                stream.write(content)
        rollback.pop_all()
