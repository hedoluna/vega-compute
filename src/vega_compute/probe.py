"""Paired host measurements. Result verification happens outside the timer."""

from collections.abc import Callable, Mapping
from statistics import median
from time import perf_counter_ns

import numpy as np


def _settled(samples):
    from .analysis import describe

    for j, times in enumerate(samples.values()):
        stats = describe(times, period=len(samples), position=j)
        lo, hi = stats["ci95_ns"]
        if not stats["reliable"] or hi - lo > 0.1 * stats["p50_ns"]:
            return False
    return True


def measure(
    reference: np.ndarray | str,
    runners: Mapping[str, Callable[[], object]],
    reps: int,
    clock: Callable[[], int] = perf_counter_ns,
    *,
    report_error: bool = False,
    report_first: bool = False,
    before_each: Callable[[str], None] | None = None,
    synchronize: Mapping[str, Callable[[], None]] | None = None,
    adaptive: bool = False,
    atol: float = 1e-6,
    rtol: float = 1e-5,
):
    if reps < 1 or not runners:
        raise ValueError("At least one rep and one runner are required")
    if adaptive and (reps < 8 or reps % len(runners)):
        raise ValueError(
            "Adaptive sampling needs at least eight reps in complete rotations"
        )
    if min(atol, rtol) < 0 or not np.isfinite([atol, rtol]).all():
        raise ValueError("Tolerances must be finite and non-negative")
    expected = None if isinstance(reference, str) else reference
    if isinstance(reference, str) and reference not in runners:
        raise ValueError("Unknown reference runner")
    samples: dict[str, list[int]] = {name: [] for name in runners}
    errors = dict.fromkeys(runners, 0.0)
    first: dict[str, int] = {}
    names = list(runners)
    warm_start = names.index(reference) if isinstance(reference, str) else 0
    checkpoint = max(2, (8 + len(names) - 1) // len(names)) * len(names)
    for i in range(-1, reps):
        offset = warm_start if i == -1 else i % len(names)
        for name in names[offset:] + names[:offset]:
            run = runners[name]
            if before_each is not None:
                before_each(name)
            sync = synchronize.get(name) if synchronize else None
            if sync is not None:
                sync()
            start = clock()
            result = run()
            if sync is not None:
                sync()
            elapsed = clock() - start
            out = np.asarray(result)
            del result
            if out.dtype.kind not in "biufc":
                raise TypeError(f"Expected a numeric result from {name}")
            if expected is None:
                expected = out.copy()
            if (
                out.shape != expected.shape
                or out.dtype != expected.dtype
                or not np.isfinite(out).all()
                or not (
                    np.array_equal(out, expected)
                    if atol == rtol == 0
                    else np.allclose(out, expected, atol=atol, rtol=rtol)
                )
            ):
                raise ArithmeticError(f"Invalid result for {name}, rep {i}")
            if i == -1:
                if report_first:
                    first[name] = elapsed
            else:
                samples[name].append(elapsed)
                if report_error and out.size:
                    if out.dtype.kind in "biu":
                        # Subtract without wrapping unsigned values or losing int64 bits.
                        error = (
                            0
                            if np.array_equal(out, expected)
                            else max(
                                abs(int(a) - int(b))
                                for a, b in zip(out.flat, expected.flat, strict=True)
                            )
                        )
                    else:
                        error = float(np.max(np.abs(out - expected)))
                    errors[name] = max(errors[name], error)
            del out
        if adaptive and i + 1 == checkpoint and i + 1 < reps:
            if _settled(samples):
                break
            checkpoint *= 2
    assert expected is not None
    return {
        key: {
            "samples_ns": values,
            "median_ns": median(values),
            **({"max_abs_error": errors[key]} if report_error else {}),
            **({"first_ns": first[key]} if report_first else {}),
            **(
                {"shape": list(expected.shape), "dtype": str(expected.dtype)}
                if isinstance(reference, str) and key == reference
                else {}
            ),
        }
        for key, values in samples.items()
    }
