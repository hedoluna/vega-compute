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

from . import analysis, calibrate, chain, doctor, gpu, render, stencil_gpu, transfers
from .fused_chain import fused_chain
from .monitor import power_status
from .probe import measure
from .threads import thread_limit


def record_case(
    workload: str,
    shape: str,
    steps: int,
    runners: dict,
    *,
    protocol: dict,
    reference: str | None = None,
    rotated: bool = True,
) -> dict:
    """Identify the experiment, not the machine, timings or winning backend."""
    key = {"workload": workload, "shape": shape, "steps": steps, "rotated": rotated}
    spec = {
        **key,
        "schema": 1,
        "order": list(runners),
        "reference": reference,
        "settings": protocol,
    }
    for i, runner in enumerate(runners.values()):
        stats = analysis.describe(
            runner["samples_ns"],
            period=len(runners) if rotated else 1,
            position=i if rotated else 0,
        )
        runner["stats"] = stats
        runner["median_ns"] = stats["p50_ns"]
    if reference is not None:
        base = runners[reference]
        for name, runner in runners.items():
            if name == reference:
                continue
            if name in ("gpu_resident", "gpu_roundtrip") and workload == "3x3 box":
                continue
            pair = analysis.paired(runner["samples_ns"], base["samples_ns"])
            pair["confirmed"] &= (
                runner["stats"]["reliable"] and base["stats"]["reliable"]
            )
            runner["paired"] = pair
    return {
        **key,
        "runners": runners,
        "reference": reference,
        "protocol": protocol,
        "protocol_id": analysis.protocol_id(spec),
    }


def rows_for(cases):
    return [
        {
            "workload": c["workload"],
            "shape": c["shape"],
            "steps": c["steps"],
            "backend": name,
            "reference": c.get("reference"),
            **summary(result),
        }
        for c in cases
        for name, result in c["runners"].items()
    ]


def summary(result: dict) -> dict:
    samples = result["samples_ns"]
    center = result["median_ns"]
    mad = median(abs(x - center) for x in samples)
    return {
        "median_ms": center / 1e6,
        "first_ms": result["first_ns"] / 1e6 if "first_ns" in result else None,
        "spread_pct": 100 * mad / center if center else 0,
        "reps": len(samples),
        "stats": result.get("stats"),
        "paired": result.get("paired"),
    }


def convincing_win(results, candidate, reference):
    """Only trust stable, paired comparisons, never device-resident vs host."""
    trial, base = results[candidate], results[reference]
    pair = trial.get("paired")
    if pair is not None:
        return pair["confirmed"]
    return analysis.paired(trial["samples_ns"], base["samples_ns"])[
        "confirmed"
    ] and all(analysis.describe(run["samples_ns"])["reliable"] for run in (trial, base))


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


def _chain(n, steps, threads, device, reps, adaptive):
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
        reps,
        adaptive=adaptive,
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
        yield "No confirmed host-input GPU advantage. Inconclusive results are not evidence of a CPU win."


def generate(*, full: bool = False, snapshot=None, adaptive: bool = False):
    diagnosis = doctor.diagnose(snapshot=snapshot)
    device = gpu.device() if diagnosis["vulkan_available"] else None
    trials = _thread_trials(full) if diagnosis["jit_available"] else {}
    policies = {k: calibrate.choose(v) for k, v in trials.get("sweeps", {}).items()}
    cases = []
    notes = [
        "Synchronized FP32 host times. First is the warmup call, not import, device or whole-process startup. Validation is outside the timer.",
        "Host-input GPU evidence requires stable timings, >10% lower median, wins in at least 75% of pairs and a paired 95% speedup interval above 1. No profile updates.",
    ]

    if adaptive:
        notes.append(
            "Adaptive rotation checks can stop early. Intervals are exploratory, not sequential confidence guarantees."
        )
    budget = (60 if full else 30) if adaptive else (16 if full else 10)

    def record(workload, shape, steps, runners, **settings):
        rotated = workload != "Transfer phases"
        reference = (
            next(
                (name for name in ("cpu_jit", "cpu_stencil") if name in runners),
                next(iter(runners)),
            )
            if rotated
            else None
        )
        protocol = {
            "seed": 42,
            "dtype": "float32",
            "warmups": 1,
            "adaptive": adaptive and rotated,
            "mode": "full" if full else "quick",
            "reps": balanced(len(runners)) if rotated else (12 if full else 10),
            **settings,
        }
        cases.append(
            record_case(
                workload,
                shape,
                steps,
                runners,
                protocol=protocol,
                rotated=rotated,
                reference=reference,
            )
        )

    def balanced(count):
        return count * ((budget + count - 1) // count)

    sizes = (1048576, 8388608) if full else (1048576,)
    for n in sizes:
        for depth in (1, 6, 16) if full else (6,):
            record(
                "1D chain",
                str(n),
                depth,
                _chain(
                    n,
                    depth,
                    policies.get("chain_1d"),
                    device,
                    balanced(1 + bool(policies) + (device is not None)),
                    adaptive,
                ),
            )
    sides = (256, 512, 1024, 2048) if full else (256, 512)
    depths = (1, 2, 4, 8) if full else (1, 4)
    offsets, weights = stencil_gpu.box_filter()
    group = 1 + bool(policies) + 3 * (device is not None)
    reps = balanced(group)
    for side in sides:
        results = stencil_gpu.benchmark_2d(
            device,
            side,
            depths,
            reps,
            offsets,
            weights,
            policies.get("stencil_2d"),
            adaptive=adaptive,
        )
        for steps, cell in results.items():
            record(
                "3x3 box",
                f"{side}x{side}",
                steps,
                cell,
                offsets=offsets.tolist(),
                weights=weights.tolist(),
                boundary="replicate",
                workspace="prepared",
            )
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
                _transfers(device, size, 12 if full else 10),
            )
    else:
        notes.append(
            "Vulkan measurements were skipped because no usable Vulkan backend was detected."
        )
    comparison = None
    if full and policies and diagnosis["compare_available"]:
        from . import compare

        comparison = compare.benchmark(
            512,
            4,
            budget,
            threads=policies["stencil_2d"],
            vulkan=device is not None,
            adaptive=adaptive,
        )
        for name, case in comparison.pop("cases").items():
            record(
                f"Library comparison: {name}",
                "512x512",
                case["steps"],
                case.pop("runners"),
                boundary=case["boundary"],
                kernel=case.get("kernel"),
                cell_size=case.get("cell_size"),
            )
            comparison[name] = case
    elif full:
        notes.append(
            "Install vega-compute[jit,compare] to include SciPy and OpenCV controls."
        )
    rows = rows_for(cases)
    end_power = power_status()
    recommendations = list(_advice(cases, policies))
    if any(
        (status or {}).get("ac_line") is False
        for status in (diagnosis.get("power"), end_power)
    ):
        notes.append(
            "Battery power detected. Repeat on AC power before relying on these results."
        )
        recommendations = [
            "Battery measurements are exploratory. Confirm on AC before choosing a backend."
        ]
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
        "recommendations": recommendations,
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
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Stop stable computation cases after complete rotations",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Also write a redacted local JSON and SHA-256. No upload.",
    )
    args = parser.parse_args(argv)
    output = args.output or Path("profiles") / datetime.now(UTC).strftime(
        "report-%Y%m%dT%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=True)
    files = ["report.json", "report.md", "report.html"]
    if args.share:
        files.extend(["share.json", "share.json.sha256"])
    if any((output / name).exists() for name in files):
        parser.error("Report already exists; choose a different --output directory")
    data = generate(full=args.full, snapshot=args.snapshot, adaptive=args.adaptive)
    md = render.markdown(data)
    for ext, text in (
        ("json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
        ("md", md),
        ("html", render.html(data)),
    ):
        with (output / f"report.{ext}").open("x", encoding="utf-8") as dest:
            dest.write(text)
    if args.share:
        from . import share

        share.save(data, output / "share.json")
        print(
            f"Local sharing files: {output / 'share.json'} and its .sha256 checksum. Nothing uploaded."
        )
    print(md)
    print(f"Saved JSON, Markdown and HTML in {output}")


if __name__ == "__main__":
    main()
