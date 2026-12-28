"""Paired host measurements. Result verification happens outside the timer."""

from collections.abc import Callable, Mapping
from statistics import median
from time import perf_counter_ns

import numpy as np


def measure(
    reference: np.ndarray,
    runners: Mapping[str, Callable[[], np.ndarray]],
    reps: int,
    clock: Callable[[], int] = perf_counter_ns,
    *,
    report_error: bool = False,
    report_first: bool = False,
    before_each: Callable[[str], None] | None = None,
):
    if reps < 1 or not runners:
        raise ValueError("At least one rep and one runner are required")
    samples: dict[str, list[int]] = {name: [] for name in runners}
    errors = dict.fromkeys(runners, 0.0)
    first: dict[str, int] = {}
    names = list(runners)
    for i in range(-1, reps):
        offset = max(0, i) % len(names)
        for name in names[offset:] + names[:offset]:
            run = runners[name]
            if before_each is not None:
                before_each(name)
            start = clock()
            out = run()
            elapsed = clock() - start
            if (
                out.shape != reference.shape
                or out.dtype != reference.dtype
                or not np.isfinite(out).all()
                or not np.allclose(out, reference, atol=1e-6, rtol=1e-5)
            ):
                raise ArithmeticError(f"Invalid result for {name}, rep {i}")
            if i == -1:
                if report_first:
                    first[name] = elapsed
            else:
                samples[name].append(elapsed)
                if report_error:
                    errors[name] = max(
                        errors[name], float(np.max(np.abs(out - reference)))
                    )
            del out
    return {
        key: {
            "samples_ns": values,
            "median_ns": median(values),
            **({"max_abs_error": errors[key]} if report_error else {}),
            **({"first_ns": first[key]} if report_first else {}),
        }
        for key, values in samples.items()
    }
