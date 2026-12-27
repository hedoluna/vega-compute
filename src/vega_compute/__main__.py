"""Calibrazione locale, con controllo numerico e tempi a regime."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from . import compute


def recommend(samples):
    """Richiede margine sulla mediana e vittorie in almeno 3/4 dei giri."""
    times = {k: median(v) for k, v in samples.items()}
    wins = {
        k: sum(g < c for g, c in zip(values, samples[0], strict=True))
        for k, values in samples.items()
        if k
    }
    eligible = [
        k
        for k, count in wins.items()
        if count * 4 >= 3 * len(samples[0]) and times[k] < 0.9 * times[0]
    ]
    return min(eligible, key=lambda k: times[k], default=0), times, wins


def combine(current, previous):
    """Conserva una sola sessione precedente e confronta le raccomandazioni grezze."""
    if previous and "samples_ms" in previous:
        samples = {int(k): v for k, v in previous["samples_ms"].items()}
        last, _, _ = recommend(samples)
        current["previous_tile"] = last
        if current["tile"] != last:
            current["tile"] = 0
    return current


def calibrate(n, reps, steps):
    rng = np.random.default_rng(42)
    a, b = (rng.standard_normal((n, n), dtype=np.float32) for _ in range(2))
    if steps > 1:
        b /= np.float32(np.sqrt(n))
    ref = compute.matmul(a, b, "cpu", steps=steps)
    samples = {k: [] for k in (0, 4, 8)}
    errors = {}
    for i in range(-1, reps):
        order = [0, 4, 8]
        for k in order[i % 3 :] + order[: i % 3]:
            start = perf_counter()
            out = compute.matmul(a, b, "vulkan" if k else "cpu", tile=k, steps=steps)
            ms = (perf_counter() - start) * 1000
            if i >= 0:
                samples[k].append(round(ms, 4))
            err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
            if not np.isfinite(err) or err > 1e-5:
                raise ArithmeticError((n, k, err))
            errors[k] = max(err, errors.get(k, 0))
    tile, times, wins = recommend(samples)
    return {
        "tile": tile,
        "session_tile": tile,
        "wins": wins,
        "median_ms": times,
        "samples_ms": samples,
        "relative_error": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--output", type=Path, default=compute.PROFILE)
    parser.add_argument("--steps", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    if min(args.steps) < 1:
        parser.error("steps richiede interi positivi")
    if args.reps < 3 or any(n not in range(128, 4097, 128) for n in args.sizes):
        parser.error("Almeno 3 ripetizioni, dimensioni multiple di 128 tra 128 e 4096")
    data = {
        "identity": compute.identity(),
        "sizes": {
            (str(n) if steps == 1 else f"{n}x{steps}"): calibrate(n, args.reps, steps)
            for steps in args.steps
            for n in args.sizes
        },
    }
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    updated = data["sizes"]
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf8"))
        if previous.get("identity") == data["identity"]:
            for key, entry in data["sizes"].items():
                combine(entry, previous["sizes"].get(key))
            data["sizes"] = {**previous["sizes"], **data["sizes"]}
    for key, entry in updated.items():
        print(
            key,
            entry["median_ms"],
            "sessione",
            entry["session_tile"],
            "scelta",
            entry["tile"],
            flush=True,
        )
    with NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf8"
    ) as tmp:
        json.dump(data, tmp, indent=2)
    Path(tmp.name).replace(path)
    print(path)


if __name__ == "__main__":
    main()
