"""Compare resident-input OpenCL and Vulkan SAXPY with complete host readback.

Requires PyOpenCL (trial-only), the AMD OpenCL runtime, and the project's
Vulkan extra. Run from the repository root in two separate processes, reversing
order between runs. Device creation, program compilation, input uploads and
warm-up are outside the timed samples. Every timed call dispatches one SAXPY
kernel and returns an owning NumPy array containing the complete result.
"""

import argparse
import importlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from vega_compute import gpu
from vega_compute.monitor import power_status
from vega_compute.probe import measure
from vega_compute.saxpy import Saxpy

OPENCL_SOURCE = """
__kernel void saxpy(__global const float *x, __global const float *y,
                    __global float *out) {
    size_t i = get_global_id(0);
    out[i] = 1.25f * x[i] + y[i];
}
"""


def _opencl_context(cl):
    devices = [
        device
        for platform_info in cl.get_platforms()
        for device in platform_info.get_devices(device_type=cl.device_type.GPU)
    ]
    if not devices:
        raise RuntimeError("No OpenCL GPU device is available")
    device = devices[0]
    context = cl.Context(devices=[device])
    queue = cl.CommandQueue(context)
    return context, queue, device


def run_case(n, reps, reverse, include_transfers=False):
    cl = importlib.import_module("pyopencl")
    context, queue, cl_device = _opencl_context(cl)
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    expected = np.float32(1.25) * x + y

    flags = cl.mem_flags
    x_buffer = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=x)
    y_buffer = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=y)
    output_copy = cl.Buffer(context, flags.WRITE_ONLY, x.nbytes)
    output_mapped = cl.Buffer(
        context, flags.READ_WRITE | flags.ALLOC_HOST_PTR, x.nbytes
    )
    kernel = cl.Program(context, OPENCL_SOURCE).build().saxpy

    def opencl_copy():
        kernel(queue, (n,), None, x_buffer, y_buffer, output_copy)
        result = np.empty_like(x)
        cl.enqueue_copy(queue, result, output_copy, is_blocking=True)
        return result

    def opencl_mapped():
        kernel(queue, (n,), None, x_buffer, y_buffer, output_mapped)
        result, event = cl.enqueue_map_buffer(
            queue,
            output_mapped,
            cl.map_flags.READ,
            0,
            (n,),
            np.float32,
            is_blocking=True,
        )
        event.wait()
        try:
            # Include materialization of the full host result in the timing.
            host_result = result.copy()
        finally:
            result.base.release(queue).wait()
        return host_result

    def upload_inputs():
        cl.enqueue_copy(queue, x_buffer, x, is_blocking=False)
        cl.enqueue_copy(queue, y_buffer, y, is_blocking=False)

    def opencl_copy_full():
        upload_inputs()
        return opencl_copy()

    def opencl_mapped_full():
        upload_inputs()
        return opencl_mapped()

    job = Saxpy(gpu.device(), x, y)
    runners = {
        "numpy": lambda: np.float32(1.25) * x + y,
        "opencl_copy": opencl_copy,
        "opencl_mapped": opencl_mapped,
        "vulkan": job.resident,
    }
    if include_transfers:
        runners.update(
            opencl_copy_full=opencl_copy_full,
            opencl_mapped_full=opencl_mapped_full,
            vulkan_full=job.full,
        )
    if reverse:
        runners = dict(reversed(list(runners.items())))
    measured = measure(expected, runners, reps, report_first=True, report_error=True)
    return {
        "elements": n,
        "bytes_per_array": x.nbytes,
        "order": list(runners),
        "runners": measured,
        "opencl_device": {
            "platform": cl_device.platform.name,
            "device": cl_device.name,
            "driver": cl_device.driver_version,
            "version": cl_device.version,
        },
    }


def _process_worker(backend, n):
    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    expected = np.float32(1.25) * x + y
    if backend == "numpy":
        result = expected
    elif backend == "opencl":
        cl = importlib.import_module("pyopencl")
        context, queue, _ = _opencl_context(cl)
        flags = cl.mem_flags
        x_buffer = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=x)
        y_buffer = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=y)
        output = cl.Buffer(context, flags.WRITE_ONLY, x.nbytes)
        kernel = cl.Program(context, OPENCL_SOURCE).build().saxpy
        kernel(queue, (n,), None, x_buffer, y_buffer, output)
        result = np.empty_like(x)
        cl.enqueue_copy(queue, result, output, is_blocking=True)
    else:
        result = Saxpy(gpu.device(), x, y).resident()
    error = float(np.max(np.abs(result - expected), initial=0))
    return {"elements": n, "max_abs_error": error}


def run_process_case(n, reps, reverse):
    names = ("numpy_process", "opencl_process", "vulkan_process")

    def worker(name):
        backend = name.removesuffix("_process")
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--process-worker",
                backend,
                "--size",
                str(n),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(result.stdout)
        return np.asarray([payload["max_abs_error"]], dtype=np.float64)

    runners = {name: lambda name=name: worker(name) for name in names}
    if reverse:
        runners = dict(reversed(list(runners.items())))
    measured = measure(
        np.zeros(1, dtype=np.float64),
        runners,
        reps,
        report_first=True,
        report_error=True,
    )
    return {
        "elements": n,
        "bytes_per_array": np.dtype(np.float32).itemsize * n,
        "order": list(runners),
        "runners": measured,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1_048_576, 4_194_304, 8_388_608]
    )
    parser.add_argument(
        "--reps", type=int, default=16, help="Must complete runner rotations"
    )
    parser.add_argument(
        "--include-transfers",
        action="store_true",
        help="Add OpenCL/Vulkan paths that upload both inputs during each timed call",
    )
    parser.add_argument(
        "--process-startup",
        action="store_true",
        help="Measure fresh-process launch through one complete result; excludes OS cold caches",
    )
    parser.add_argument(
        "--process-worker",
        choices=("numpy", "opencl", "vulkan"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--size", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--reverse", action="store_true", help="Invert candidate order for session B"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.process_worker:
        if args.size is None or args.output is not None:
            parser.error("Process workers require --size and no --output")
        try:
            print(json.dumps(_process_worker(args.process_worker, args.size)))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        return 0
    if args.output is None:
        parser.error("--output is required")
    if args.process_startup and args.include_transfers:
        parser.error("--process-startup already includes input transfer")
    runner_count = 3 if args.process_startup else (7 if args.include_transfers else 4)
    if args.reps < 8 or args.reps % runner_count:
        parser.error(f"--reps must be at least eight and divisible by {runner_count}")
    if any(size < 1 for size in args.sizes):
        parser.error("--sizes must be positive")
    if args.output.exists():
        parser.error("--output must be a new path")
    try:
        if args.process_startup:
            cases = [
                run_process_case(size, args.reps, args.reverse) for size in args.sizes
            ]
        else:
            cases = [
                run_case(size, args.reps, args.reverse, args.include_transfers)
                for size in args.sizes
            ]
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        parser.error(exc.stderr or str(exc))
    notes = (
        [
            "Each fresh-process sample includes interpreter launch, imports, input generation, backend/device setup, compilation where applicable, input movement, one dispatch and complete result readback.",
            "OS cold file caches are not controlled; process startup is measured from the parent before spawn through JSON result receipt.",
            "Every child validates the full result against the NumPy reference before returning its maximum absolute error.",
        ]
        if args.process_startup
        else [
            "Resident runners exclude input upload; each timed GPU call includes one dispatch and complete host readback.",
            "Full runners include both host-to-device input uploads, one dispatch and complete host readback.",
            "Device/context/program creation and warm-up are excluded; process cold start is not measured.",
            "OpenCL mapped output is copied into an owning NumPy array before stopping the timer.",
            "The NumPy runner is a context baseline; OpenCL and Vulkan comparisons are host-synchronized wall times.",
        ]
    )
    report = {
        "schema": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "wgpu": importlib.import_module("wgpu").__version__,
        "power": power_status(),
        "vulkan_device": gpu.adapter().info["device"],
        "reversed": args.reverse,
        "include_transfers": args.include_transfers or args.process_startup,
        "process_startup": args.process_startup,
        "reps": args.reps,
        "cases": cases,
        "notes": notes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for case in cases:
        print(
            f"{case['elements']:,} elements / {case['bytes_per_array'] / 2**20:.1f} MiB per array"
        )
        for name, result in case["runners"].items():
            print(
                f"  {name:14s} median={result['median_ns'] / 1e6:8.3f} ms "
                f"p95={np.percentile(result['samples_ns'], 95) / 1e6:8.3f} ms "
                f"max_error={result.get('max_abs_error', 0):.3g}"
            )
    print(args.output)


if __name__ == "__main__":
    main()
