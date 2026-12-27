"""Confronto sperimentale fra copia e vista dopo GPUQueue.read_buffer."""

from statistics import median
from time import perf_counter_ns

import numpy as np

from .transfer_checks import check, validate


def as_array(raw):
    """Solo per buffer host indipendenti restituiti da read_buffer."""
    arr = np.frombuffer(raw, dtype=np.float32)
    return arr if arr.flags.writeable else arr.copy()


def transfer(queue, buf, x, copy):
    queue.write_buffer(buf, 0, x)
    raw = queue.read_buffer(buf)
    if copy:
        return np.frombuffer(raw, dtype=np.float32).copy()
    return as_array(raw)


def benchmark(device, n, reps):
    validate(n, reps)
    from wgpu import BufferUsage as U

    rng = np.random.default_rng(42)
    inputs = [rng.standard_normal(n, dtype=np.float32) for _ in range(2)]
    samples: dict[str, list[int]] = {"copy": [], "view": []}
    buf = device.create_buffer(size=n * 4, usage=U.STORAGE | U.COPY_DST | U.COPY_SRC)
    try:
        for i in range(-1, reps):
            order = ("copy", "view") if i % 2 == 0 else ("view", "copy")
            for name, x in zip(order, inputs, strict=True):
                start = perf_counter_ns()
                out = transfer(device.queue, buf, x, name == "copy")
                elapsed = perf_counter_ns() - start
                check(x, out)
                if name == "view" and out.flags.owndata:
                    raise RuntimeError(
                        "Il backend richiede una copia per ottenere un array scrivibile"
                    )
                if i >= 0:
                    samples[name].append(elapsed)
                del out
    finally:
        buf.destroy()
    return {
        name: {"samples_ns": values, "median_ns": median(values)}
        for name, values in samples.items()
    }
