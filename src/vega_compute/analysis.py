"""Deterministic exploratory intervals on warm samples, never on warmups."""

import hashlib
import json

import numpy as np


def protocol_id(spec: dict) -> str:
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _series(samples):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError(
            "Expected a non-empty series of finite, non-negative durations"
        )
    return x


def _interval(x, base=None, *, independent=False):
    # Resample entire pairs, not independently shuffled candidate timings.
    # Bound temporary matrix size for long-running user experiments.
    rng = np.random.default_rng(42)
    draws = np.empty(2000)
    batch = max(1, 200000 // max(len(x), len(base) if base is not None else 0))
    for i in range(0, draws.size, batch):
        part = draws[i : i + batch]
        indices = rng.integers(len(x), size=(len(part), len(x)))
        part[:] = np.median(x[indices], axis=1)
        if base is not None:
            if independent:
                indices = rng.integers(len(base), size=(len(part), len(base)))
                part[:] = 100 * (np.median(base[indices], axis=1) - part) / part
            else:
                part[:] = np.median(base[indices], axis=1) / part
    return np.percentile(draws, (2.5, 97.5)).tolist()


def independent_change_ci(before, after) -> list[float]:
    """Two independent sessions, percentage change in the median duration."""
    x, y = _series(before), _series(after)
    if not x.min() or not y.min():
        raise ValueError("Positive durations required for relative changes")
    return _interval(x, y, independent=True)


def describe(samples, *, period=1, position=0) -> dict:
    """Position is the runner index before left rotation of the first round."""
    x = _series(samples)
    if not 0 <= position < period:
        raise ValueError("Invalid runner position or rotation period")
    n = len(x)
    center, p90, p95 = np.percentile(x, (50, 90, 95)).tolist()
    ci = _interval(x)
    flags = []
    if n < 8:
        flags.append("few samples")
    if not x.min():
        flags.append("timer resolution")
    drift = order = None
    # Compare complete cycles so a position effect does not look like drift.
    half = n // (2 * period) * period
    if half and center:
        start = float(np.median(x[:half]))
        if start:
            end = n // period * period
            drift = 100 * (float(np.median(x[end - half : end])) - start) / start
            if abs(drift) > 10:
                flags.append("drift")
        if period > 1:
            medians = [
                float(np.median(x[(position - j) % period :: period]))
                for j in range(period)
            ]
            order = 100 * (max(medians) - min(medians)) / center
            if order > 10:
                flags.append("order effect")
    elif period > 1:
        flags.append("insufficient rotations")
    if ci[1] - ci[0] > 0.2 * center:
        flags.append("wide interval")
    return {
        "p50_ns": center,
        "p90_ns": p90,
        "p95_ns": p95,
        "ci95_ns": ci,
        "drift_pct": drift,
        "order_effect_pct": order,
        "flags": flags,
        "reliable": not flags,
    }


def paired(candidate, reference) -> dict:
    """Evidence for a speedup within a case. Also check each series' stability."""
    x, y = _series(candidate), _series(reference)
    if x.size != y.size:
        raise ValueError("Paired comparisons need equal sample counts")
    wins = int(np.count_nonzero(x < y))
    speedup = ci = None
    confirmed = False
    if x.min() and y.min():
        speedup = float(np.median(y) / np.median(x))
        ci = _interval(x, y)
        confirmed = (
            len(x) >= 8 and wins * 4 >= len(x) * 3 and speedup > 1 / 0.9 and ci[0] > 1
        )
    return {"wins": wins, "speedup": speedup, "ci95": ci, "confirmed": confirmed}
