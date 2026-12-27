"""Confronto fra catene SAXPY dipendenti, con e senza ritorni intermedi alla CPU."""

import numpy as np

from .saxpy import Saxpy


def validate_steps(steps):
    if type(steps) is not int or steps < 1:
        raise ValueError("Il numero di passi deve essere intero positivo")


def cpu(x, y, steps):
    validate_steps(steps)
    out = np.empty_like(x)
    for i in range(steps):
        np.multiply(x if i == 0 else out, np.float32(1.25), out=out)
        np.add(out, y, out=out)
    return out


class Chain:
    def __init__(self, device, x, y):
        self.job = Saxpy(device, x, y)
        from wgpu import BufferUsage as U

        self.second = device.create_buffer(size=x.nbytes, usage=U.STORAGE | U.COPY_SRC)
        self.alternate = (
            self.job.binding(self.job.output, self.second),
            self.job.binding(self.second, self.job.output),
        )

    def _upload(self, x):
        j = self.job
        j.d.queue.write_buffer(j.inputs[0], 0, x)
        j.d.queue.write_buffer(j.inputs[1], 0, j.y)

    def roundtrip(self, steps):
        validate_steps(steps)
        out = self.job.x
        for _ in range(steps):
            self._upload(out)
            out = self.job.resident()
        return out

    def _resident(self, steps, batch, *, copy=True):
        validate_steps(steps)
        j = self.job
        self._upload(j.x)
        bindings = [j.bind] + [self.alternate[i % 2] for i in range(steps - 1)]
        if batch:
            j.dispatch(bindings=bindings)
        else:
            for bind in bindings:
                j.dispatch(bindings=[bind])
        return j.read(j.output if steps % 2 else self.second, copy=copy)

    def separate(self, steps):
        return self._resident(steps, False)

    def batched(self, steps, *, copy=True):
        return self._resident(steps, True, copy=copy)


def benchmark(device, n, steps, reps):
    from functools import partial

    from .probe import measure

    rng = np.random.default_rng(42)
    x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
    job = Chain(device, x, y)

    def run(k):
        ref = x
        for _ in range(k):
            ref = np.float32(1.25) * ref + y
        return measure(
            ref,
            {
                "cpu": partial(cpu, x, y, k),
                "roundtrip": partial(job.roundtrip, k),
                "separate": partial(job.separate, k),
                "batched": partial(job.batched, k),
            },
            reps,
        )

    return {k: run(k) for k in steps}


def main():
    import argparse
    import json
    from pathlib import Path

    from . import compute, gpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[65536, 1048576, 8388608]
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 6])
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.reps < 4
        or min(args.sizes) < 1
        or max(args.sizes) > 65535 * 256
        or min(args.steps) < 1
        or max(args.steps) > 16
    ):
        parser.error("Almeno 4 giri, 1–16 passi e 1–16776960 elementi")
    info = compute.identity()
    info.pop("host")
    report = {
        "device": info,
        "reps": args.reps,
        "seed": 42,
        "sizes": {
            n: benchmark(gpu.device(), n, args.steps, args.reps) for n in args.sizes
        },
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
