"""Tempi host dei trasferimenti Vulkan con verifica esatta dei dati."""

from statistics import median
from time import perf_counter_ns

import numpy as np

from .transfer_checks import check, validate


def measure(queue, buffer, n, reps, *, clock=perf_counter_ns):
    validate(n, reps)
    rng = np.random.default_rng(42)
    a, b = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    samples: dict[str, list[int]] = {
        k: [] for k in ("empty", "upload", "read", "copy", "roundtrip")
    }

    def drain():
        queue.submit([])
        queue.on_submitted_work_done_sync()

    for i in range(-1, reps):
        start = clock()
        drain()
        empty = clock() - start

        start = clock()
        queue.write_buffer(buffer, 0, a)
        drain()
        upload = clock() - start
        check(a, queue.read_buffer(buffer))

        start = clock()
        raw = queue.read_buffer(buffer)
        read = clock() - start
        start = clock()
        out = np.frombuffer(raw, dtype=np.float32).copy()
        copy = clock() - start
        check(a, out)
        del out, raw

        start = clock()
        queue.write_buffer(buffer, 0, b)
        out = np.frombuffer(queue.read_buffer(buffer), dtype=np.float32).copy()
        roundtrip = clock() - start
        check(b, out)
        del out
        if i >= 0:
            for name, value in zip(
                samples, (empty, upload, read, copy, roundtrip), strict=True
            ):
                samples[name].append(value)
    report: dict[str, object] = {"bytes": a.nbytes}
    for name, values in samples.items():
        duration = median(values)
        row: dict[str, object] = {"samples_ns": values, "median_ns": duration}
        if name != "empty" and duration > 0:
            row["GB_s"] = a.nbytes * (2 if name == "roundtrip" else 1) / duration
        report[name] = row
    return report


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    from . import compute, gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[256, 65536, 1048576, 8388608]
    )
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compare-readback", action="store_true", help="Confronta vista e copia NumPy"
    )
    args = parser.parse_args(argv)
    try:
        for n in args.sizes:
            validate(n, args.reps)
    except ValueError as exc:
        parser.error(str(exc))
    from wgpu import BufferUsage as U

    device = gpu.device()
    info = compute.identity()
    info.pop("host")
    sizes = {}
    for n in args.sizes:
        if args.compare_readback:
            from .readback import benchmark

            sizes[n] = benchmark(device, n, args.reps)
            continue
        buf = device.create_buffer(
            size=4 * n, usage=U.STORAGE | U.COPY_DST | U.COPY_SRC
        )
        try:
            sizes[n] = measure(device.queue, buf, n, args.reps)
        finally:
            buf.destroy()
    report = {"device": info, "reps": args.reps, "seed": 42, "sizes": sizes}
    if args.compare_readback:
        report["mode"] = "readback"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
