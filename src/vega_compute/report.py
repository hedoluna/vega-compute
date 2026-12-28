"""Measure the local machine without activating profiles or sending data."""

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np

from . import calibrate, chain, doctor, gpu, render, stencil_gpu, transfers
from .fused_chain import fused_chain
from .monitor import power_status
from .probe import measure
from .threads import thread_limit


def summary(result: dict) -> dict:
    samples = result["samples_ns"]
    center = result["median_ns"]
    mad = median(abs(x - center) for x in samples)
    return {
        "median_ms": center / 1e6,
        "first_ms": result["first_ns"] / 1e6 if "first_ns" in result else None,
        "spread_pct": 100 * mad / center if center else 0,
        "reps": len(samples),
    }


def convincing_win(results, candidate, reference):
    """Require both a median margin and repeated paired wins for this case."""
    trial, base = results[candidate], results[reference]
    pairs = zip(trial["samples_ns"], base["samples_ns"], strict=True)
    wins = sum(a < b for a, b in pairs)
    return trial["median_ns"] < 0.9 * base["median_ns"] and wins * 4 >= 3 * len(
        trial["samples_ns"]
    )


def _thread_trials(full):
    """Use the existing rotation calibration, not the user's saved policy."""
    limit = thread_limit()
    candidates = (1, 2, 4, 6, 8, 12, 16) if full else (1, 4, 8, 16)
    counts = sorted({min(limit, t) for t in candidates})
    n, side = (8388608, 1024) if full else (1048576, 256)
    grid = np.random.default_rng(42).standard_normal((side, side), dtype=np.float32)
    sweeps = {
        "chain_1d": calibrate.sweep_1d(n, 6, counts, len(counts) + 2),
        "stencil_2d": calibrate.sweep_2d(grid, counts, len(counts) + 1),
    }
    return {
        "counts": counts,
        "chain_size": n,
        "chain_steps": 6,
        "slope_side": side,
        "sweeps": sweeps,
    }


def _chain(n, steps, threads, device, rotations):
    rng = np.random.default_rng(42)
    x, y = (rng.random(n, dtype=np.float32) for _ in range(2))
    runners: dict[str, Callable[[], np.ndarray]] = {
        "numpy": partial(chain.cpu, x, y, steps)
    }
    if threads is not None:
        runners["cpu_jit"] = partial(fused_chain, x, y, steps, threads=threads)
    if device is not None:
        from .fusion import shader
        from .saxpy import Saxpy

        runners["gpu_fused"] = Saxpy(device, x, y, shader=shader(steps)).full
    return measure(
        runners["numpy"](),
        runners,
        rotations * len(runners),
        report_first=True,
        report_error=True,
    )


def _transfers(device, n, reps):
    from wgpu import BufferUsage as U

    buf = device.create_buffer(size=4 * n, usage=U.COPY_DST | U.COPY_SRC)
    try:
        data = transfers.measure(device.queue, buf, n, reps)
    finally:
        buf.destroy()
    return {name: item for name, item in data.items() if isinstance(item, dict)}


def _advice(cases, policies):
    if policies:
        yield "CPU counts are the fastest parallel candidates in this run for a 1D chain and a slope grid, not a universal optimum. The 2D filter uses the slope count."
    else:
        yield "Install vega-compute[jit] to compare compiled CPU kernels and measure thread counts."
    compared = False
    winner = False
    for case in cases:
        runs = case["runners"]
        for candidate, cpu in (
            ("gpu_fused", "cpu_jit"),
            ("gpu_upload_once", "cpu_stencil"),
        ):
            if candidate not in runs:
                continue
            compared = True
            base = cpu if cpu in runs else "numpy"
            if convincing_win(runs, candidate, base):
                winner = True
                gain = 100 * (
                    1 - runs[candidate]["median_ns"] / runs[base]["median_ns"]
                )
                yield (
                    f"{case['workload']} {case['shape']}, {case['steps']} step(s): "
                    f"{candidate} reduced median time by {gain:.1f}% vs {base} with host inputs."
                )
    if not compared:
        yield "No Vulkan measurements. Check diagnostics before drawing GPU conclusions."
    elif not winner:
        yield "No tested host-input GPU case cleared both thresholds. Keep the CPU baseline for these cases."


def generate(*, full: bool = False, snapshot=None):
    diagnosis = doctor.diagnose(snapshot=snapshot)
    device = gpu.device() if diagnosis["vulkan_available"] else None
    trials = _thread_trials(full) if diagnosis["jit_available"] else {}
    policies = {k: calibrate.choose(v) for k, v in trials.get("sweeps", {}).items()}
    cases = []
    notes = [
        "Synchronized FP32 host times. First is the warmup call, not import, device or whole-process startup. Validation is outside the timer.",
        "Host-input GPU recommendations require >10% lower median and wins in at least 75% of paired repetitions. No extrapolation or profile updates.",
    ]

    def record(workload, shape, steps, runners):
        cases.append(
            {"workload": workload, "shape": shape, "steps": steps, "runners": runners}
        )

    sizes = (1048576, 8388608) if full else (1048576,)
    for n in sizes:
        for depth in (1, 6, 16) if full else (6,):
            record(
                "1D chain",
                str(n),
                depth,
                _chain(n, depth, policies.get("chain_1d"), device, 6 if full else 4),
            )
    sides = (256, 512, 1024, 2048) if full else (256, 512)
    depths = (1, 2, 4, 8) if full else (1, 4)
    offsets, weights = stencil_gpu.box_filter()
    group = 1 + bool(policies) + 3 * (device is not None)
    reps = group * (((10 if full else 5) + group - 1) // group)
    for side in sides:
        results = stencil_gpu.benchmark_2d(
            device, side, depths, reps, offsets, weights, policies.get("stencil_2d")
        )
        for steps, cell in results.items():
            record("3x3 box", f"{side}x{side}", steps, cell)
    if device is not None:
        notes.extend(
            [
                "gpu_fused uploads both vectors. gpu_upload_once transfers the grid once each way. gpu_resident excludes upload. gpu_roundtrip transfers on every pass.",
                "Transfer rows are separate phases, not competing kernels. Upload includes a queue drain. Do not add these times to the filter medians.",
            ]
        )
        for size in sizes:
            record(
                "Transfer phases",
                f"{4 * size} bytes",
                1,
                _transfers(device, size, 12 if full else 5),
            )
    else:
        notes.append(
            "Vulkan measurements were skipped because no usable Vulkan backend was detected."
        )
    comparison = None
    if full and policies and diagnosis["compare_available"]:
        from . import compare

        comparison = compare.benchmark(
            512, 4, 6, threads=policies["stencil_2d"], vulkan=device is not None
        )
        for name, case in comparison.pop("cases").items():
            record(
                f"Library comparison: {name}",
                "512x512",
                case["steps"],
                case.pop("runners"),
            )
            comparison[name] = case
    elif full:
        notes.append(
            "Install vega-compute[jit,compare] to include SciPy and OpenCV controls."
        )
    rows = [
        {
            "workload": c["workload"],
            "shape": c["shape"],
            "steps": c["steps"],
            "backend": name,
            **summary(result),
        }
        for c in cases
        for name, result in c["runners"].items()
    ]
    end_power = power_status()
    if any(
        (status or {}).get("ac_line") is False
        for status in (diagnosis.get("power"), end_power)
    ):
        notes.append(
            "Battery power detected. Repeat on AC power before relying on these results."
        )
    return {
        "mode": "full" if full else "quick",
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": version("vega-compute"),
        "diagnosis": diagnosis,
        "diagnosis_text": doctor.format_diagnosis(diagnosis),
        "power_end": end_power,
        "seed": 42,
        "policies": policies,
        "thread_trials": trials,
        "comparison": comparison,
        "cases": cases,
        "rows": rows,
        "recommendations": list(_advice(cases, policies)),
        "notes": notes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Short diagnostic (default)")
    mode.add_argument(
        "--full", action="store_true", help="More sizes, passes and optional controls"
    )
    parser.add_argument(
        "--snapshot", type=Path, help="Optional sensor snapshot for diagnostics"
    )
    parser.add_argument(
        "--output", type=Path, help="Destination directory for JSON, Markdown and HTML"
    )
    args = parser.parse_args(argv)
    output = args.output or Path("profiles") / datetime.now(UTC).strftime(
        "report-%Y%m%dT%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f"report.{ext}").exists() for ext in ("json", "md", "html")):
        parser.error("Report already exists; choose a different --output directory")
    data = generate(full=args.full, snapshot=args.snapshot)
    md = render.markdown(data)
    for ext, text in (
        ("json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
        ("md", md),
        ("html", render.html(data)),
    ):
        with (output / f"report.{ext}").open("x", encoding="utf-8") as dest:
            dest.write(text)
    print(md)
    print(f"Saved JSON, Markdown and HTML in {output}")


if __name__ == "__main__":
    main()
