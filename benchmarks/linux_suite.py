"""Repeat the iGPU and LLM measurements on Linux, for comparison with Windows.

Usage, on AC power, from the repository root::

    python benchmarks/linux_suite.py --out ../linux-run \
        [--llama DIR_WITH_llama-bench --model MODEL.gguf]

Refuses to run on battery or without a hardware Vulkan GPU. Records no host or
user name, but check the logs for home paths before publishing them.
"""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POWER = Path("/sys/class/power_supply")


def on_ac(root=POWER):
    """True only if a mains supply reports that it is online."""
    for supply in root.glob("*"):
        try:
            kind = (supply / "type").read_text().strip()
            if kind == "Mains" and (supply / "online").read_text().strip() == "1":
                return True
        except OSError:
            continue
    return False


def require_gpu(info):
    if info.get("backend_type") != "Vulkan" or info.get("adapter_type") not in (
        "IntegratedGPU",
        "DiscreteGPU",
    ):
        raise RuntimeError(f"A hardware Vulkan GPU is required, found: {info}")


def commands(out, llama, model):
    """(name, argv) pairs; the llama.cpp ones only with both paths."""

    def script(name, *args):
        return [sys.executable, str(HERE / name), *map(str, args)]

    result = [
        (name, script(f"{name}.py", "--output", out / f"{name}.json"))
        for name in ("igpu_bandwidth", "igpu_matmul", "igpu_peak", "igpu_unpack")
    ]
    result += [
        (name, script(f"{name}.py", out / f"{name}.json"))
        for name in ("fft_local", "stencil_mapped")
    ]
    result += [
        (
            f"compare-{side}-{steps}",
            [sys.executable, "-m", "vega_compute.compare", "--vulkan"]
            + ["--side", str(side), "--steps", str(steps), "--reps", "8"]
            + ["--output", str(out / f"compare-{side}-{steps}.json")],
        )
        for side in (1024, 2048, 4096)
        for steps in (1, 4, 16)
    ]
    if llama and model:
        bench = [str(Path(llama) / "llama-bench"), "-m", str(model)]
        bench += ["-t", "8", "-p", "512", "-n", "128", "-r", "3", "-ngl"]
        result += [
            ("llama-cpu-1", [*bench, "0"]),
            ("llama-gpu", [*bench, "99"]),
            ("llama-cpu-2", [*bench, "0"]),
        ]
    return result


def run_all(commands, out, is_on_ac=on_ac):
    """Run one at a time; keep going after a failure, stop if power is lost."""
    results = []
    for name, argv in commands:
        if not is_on_ac():
            raise RuntimeError(f"Not on AC power before {name}: nothing more measured")
        print(name, flush=True)
        with (out / f"{name}.log").open("w", encoding="utf-8") as log:
            try:
                code = subprocess.run(
                    argv, stdout=log, stderr=subprocess.STDOUT, check=False
                ).returncode
            except OSError as error:
                log.write(str(error))
                code = None
        results.append({"name": name, "exit_code": code, "on_ac_after": is_on_ac()})
        (out / "runs.json").write_text(json.dumps(results, indent=1))
    return results


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def environment():
    from vega_compute.gpu import adapter

    info = dict(adapter().info)
    require_gpu(info)
    try:
        distribution = platform.freedesktop_os_release().get("PRETTY_NAME")
    except OSError:
        distribution = None
    return {
        "kernel": platform.release(),
        "distribution": distribution,
        "python": platform.python_version(),
        "adapter": info,
        "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "platform_profile": _read("/sys/firmware/acpi/platform_profile"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--llama", type=Path, help="folder that holds llama-bench")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if not on_ac():
        raise SystemExit("Connect the charger: battery measurements are not usable.")
    args.out.mkdir(parents=True, exist_ok=False)
    record = environment()
    (args.out / "environment.json").write_text(json.dumps(record, indent=1))
    results = run_all(commands(args.out.resolve(), args.llama, args.model), args.out)
    failed = [r["name"] for r in results if r["exit_code"] != 0]
    print("failed:" if failed else "all runs completed", *failed)


if __name__ == "__main__":
    main()
