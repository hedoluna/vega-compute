"""Validazione della politica thread sul codice reale di gold-digger.

La funzione `calculate_slope` viene estratta verbatim dal sorgente di
C:/dev/gold-digger (senza eseguire le importazioni del modulo, assenti dal
venv di misura) e misurata con DEM sintetici deterministici. Un kernel Numba
fuso replica la stessa catena in un solo passaggio; il confronto copre la
chiamata applicativa completa e la sola durata del kernel.

Uso: python benchmarks/validate_slope.py --output x.json [--reverse]
Modalita figlio: --child --threads T --shapes 1024 2048 4096
"""

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GOLD_DIGGER = Path("C:/dev/gold-digger/src/processing.py")
CELL_SIZE = 10.0


def extract_real_function(path=GOLD_DIGGER):
    """Estrae calculate_slope verbatim dal sorgente reale."""
    source = path.read_text(encoding="utf8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "calculate_slope":
            segment = ast.get_source_segment(source, node) or ""
            if not segment:
                break
            # Il codice reale deve restare identico all'originale: si compila
            # il solo nodo della funzione, senza le importazioni del modulo.
            namespace = {"np": np}
            exec(compile(segment, str(path), "exec"), namespace)  # noqa: S102
            return namespace["calculate_slope"], segment
    raise ValueError("calculate_slope non trovata nel sorgente reale")


def _blur1d(a, radius, axis):
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    cumulative = np.add.accumulate(a, axis=0)
    cumulative = np.concatenate([np.zeros_like(cumulative[:1]), cumulative], axis=0)
    hi = np.minimum(np.arange(n) + radius + 1, n)
    lo = np.maximum(np.arange(n) - radius, 0)
    out = (cumulative[hi] - cumulative[lo]) / (hi - lo).reshape(-1, 1)
    return np.moveaxis(out, 0, axis)


def terrain(shape, seed=42):
    """DEM sintetico deterministico: rumore bianco smussato, quote O(centinaia)."""
    rng = np.random.default_rng(seed)
    dem = rng.standard_normal(shape).astype(np.float32)
    for radius in (2, 5, 11):
        dem = _blur1d(dem, radius, 0)
        dem = _blur1d(dem, radius, 1)
    dem -= dem.min()
    dem *= np.float32(300.0) / max(float(dem.max()), 1e-6)
    return np.ascontiguousarray(dem, dtype=np.float32)


def make_kernel():
    from numba import njit, prange

    @njit(parallel=True, fastmath=False, cache=True)
    def slope_kernel(dem, out, h):
        n0, n1 = dem.shape
        for i in prange(n0):
            for j in range(n1):
                if i == 0:
                    gy = (dem[1, j] - dem[0, j]) / h
                elif i == n0 - 1:
                    gy = (dem[n0 - 1, j] - dem[n0 - 2, j]) / h
                else:
                    gy = (dem[i + 1, j] - dem[i - 1, j]) / (2 * h)
                if j == 0:
                    gx = (dem[i, 1] - dem[i, 0]) / h
                elif j == n1 - 1:
                    gx = (dem[i, n1 - 1] - dem[i, n1 - 2]) / h
                else:
                    gx = (dem[i, j + 1] - dem[i, j - 1]) / (2 * h)
                out[i, j] = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy)))
        return out

    return slope_kernel


def run_app(kernel, real_slope, dem, cell_size=CELL_SIZE):
    """Chiamata applicativa completa del kernel fuso (allocazione inclusa)."""
    if dem.ndim != 2 or min(dem.shape) < 2:
        raise ValueError("Servono DEM 2D con almeno 2 elementi per lato")
    out = np.empty_like(dem)
    kernel(dem, out, dem.dtype.type(cell_size))
    return out


def measure_shape(kernel, real_slope, shape, reps, seed):
    from vega_compute.probe import measure

    dem = terrain((shape, shape), seed=seed)
    reference = real_slope(dem, cell_size=CELL_SIZE)
    prealloc = np.empty_like(dem)
    kernel(dem, prealloc, dem.dtype.type(CELL_SIZE))
    runners = {
        "numpy": lambda: real_slope(dem, cell_size=CELL_SIZE),
        "jit": lambda: run_app(kernel, real_slope, dem),
        "jit_kernel": lambda: kernel(dem, prealloc, dem.dtype.type(CELL_SIZE)),
    }
    return measure(reference, runners, reps, report_error=True, before_each=None), {
        "shape": [shape, shape],
        "dtype": str(dem.dtype),
    }


def child(args):
    import numba as nb

    from vega_compute.monitor import SessionMonitor

    os.environ.setdefault("NUMBA_NUM_THREADS", str(args.threads))
    real_slope, _ = extract_real_function()
    kernel = make_kernel()
    shapes = {}
    with SessionMonitor(interval=args.poll_secs) as monitor:
        for shape in args.shapes:
            result, meta = measure_shape(kernel, real_slope, shape, args.reps, seed=42)
            shapes[str(shape)] = {**meta, **result}
    data = {
        "threads": args.threads,
        "numba": nb.__version__,
        "numpy": np.__version__,
        "threading_layer": None,
        "reps": args.reps,
        "seed": 42,
        "cell_size": CELL_SIZE,
        "environment": monitor.report(),
        "shapes": shapes,
    }
    try:
        from numba.np.ufunc.parallel import threading_layer

        data["threading_layer"] = threading_layer()
    except (RuntimeError, ValueError):
        data["threading_layer"] = None
    args.output.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def parent(args):
    order = list(args.counts)
    if args.reverse:
        order = order[::-1]
    children = {}
    for count in order:
        part = HERE / f".part-{count}.json"
        env = dict(os.environ, NUMBA_NUM_THREADS=str(count))
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                "--threads",
                str(count),
                "--shapes",
                *map(str, args.shapes),
                "--reps",
                str(args.reps),
                "--poll-secs",
                str(args.poll_secs),
                "--output",
                str(part),
            ],
            env=env,
            check=True,
            cwd=HERE.parent,
        )
        children[str(count)] = json.loads(part.read_text(encoding="utf8"))
        part.unlink()
    data = {
        "gold_digger": args.gold_digger,
        "order": "descending" if args.reverse else "ascending",
        "threads": order,
        "reps": args.reps,
        "seed": 42,
        "cell_size": CELL_SIZE,
        "children": children,
    }
    args.output.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--counts", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12, 16]
    )
    parser.add_argument("--shapes", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--poll-secs", type=float, default=1.0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gold-digger")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.child:
        child(args)
    else:
        if args.gold_digger is None:
            import subprocess as sp

            head = sp.run(
                ["git", "-C", "C:/dev/gold-digger", "log", "-1", "--format=%h"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            args.gold_digger = head or "sconosciuto"
        parent(args)


if __name__ == "__main__":
    main()
