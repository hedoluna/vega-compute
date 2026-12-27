"""Confirmation of the thread policy on the real DEM windows of ``analyze_river``.

The windows are the clips produced by the real production path
``clip_dem_to_bounds`` of the external application (projected EPSG:32632
cache, cell ~26.72 m) on ``piemonte_dem_test.tif``, extracted once by
``benchmarks/extract_real_dem.py`` into
``benchmarks/data/analyze_river_real.npz``.
The fused kernel and the verbatim extraction of ``calculate_slope`` are
identical to ``validate_slope.py``; the cell size comes from each real window.

Difference from the seventh increment protocol: the children inherit
``OMP_WAIT_POLICY=PASSIVE``, to remove the recorded artifact (NumPy baseline
worsening in the 12/16-thread children because of the active wait of the
OpenMP workers between trials).

One process per thread count: session A ascending, session B with
``--reverse``. Environment recorded per child with ``SessionMonitor``; the
LibreHardwareMonitor sensors come from the snapshot file of
``benchmarks/lhm_live.ps1`` with ``--sensors lhm --snapshot``.
The path to the external application source must be provided via
``--app-root`` or the ``VEGA_EXTERNAL_APP`` environment variable.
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
EXTERNAL_APP = Path(os.environ.get("VEGA_EXTERNAL_APP", ""))
META = HERE / "data" / "analyze_river_real.json"


def extract_real_function(path):
    """Extracts calculate_slope verbatim from the real source."""
    source = path.read_text(encoding="utf8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "calculate_slope":
            segment = ast.get_source_segment(source, node) or ""
            if not segment:
                break
            # The real code must stay identical to the original: only the
            # function node is compiled, without the module imports.
            namespace = {"np": np}
            exec(compile(segment, str(path), "exec"), namespace)  # noqa: S102
            return namespace["calculate_slope"], segment
    raise ValueError("calculate_slope not found in the real source")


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


def load_windows(meta_path, names):
    """Real windows from the extract: ordered list of name/dem/cell dicts."""
    meta = json.loads(meta_path.read_text(encoding="utf8"))
    available = list(meta["windows"])
    if names is None:
        names = available
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"Unknown windows: {', '.join(unknown)}")
    with np.load(meta_path.with_suffix(".npz")) as data:
        return [
            {
                "name": name,
                "dem": np.ascontiguousarray(data[name], dtype=np.float32),
                "cell_size": float(meta["windows"][name]["cell_size"]),
            }
            for name in names
        ]


def run_app(kernel, dem, cell_size):
    """Full application call of the fused kernel (allocation included)."""
    if dem.ndim != 2 or min(dem.shape) < 2:
        raise ValueError("2D DEMs with at least 2 elements per side are required")
    out = np.empty_like(dem)
    kernel(dem, out, dem.dtype.type(cell_size))
    return out


def measure_window(kernel, real_slope, window, reps):
    from vega_compute.probe import measure

    dem = window["dem"]
    cell_size = window["cell_size"]
    cell = dem.dtype.type(cell_size)
    reference = real_slope(dem, cell_size=cell_size)
    prealloc = np.empty_like(dem)
    kernel(dem, prealloc, cell)
    runners = {
        "numpy": lambda: real_slope(dem, cell_size=cell_size),
        "jit": lambda: run_app(kernel, dem, cell_size),
        "jit_kernel": lambda: kernel(dem, prealloc, cell),
    }
    return measure(reference, runners, reps, report_error=True), {
        "shape": list(dem.shape),
        "dtype": str(dem.dtype),
        "cell_size": cell_size,
        "elements": int(dem.size),
    }


def child(args, app_root):
    import numba as nb

    from vega_compute.monitor import SessionMonitor, select_sensors

    # Before any OpenMP import: with the "passive" mode the workers sleep
    # between trials, so the NumPy baseline does not pay the active wait of
    # the many-thread children (artifact of the seventh increment);
    # "default" leaves the choice to libgomp, as in production.
    if args.omp_wait == "passive":
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("NUMBA_NUM_THREADS", str(args.threads))
    real_slope, _ = extract_real_function(app_root / "src" / "processing.py")
    kernel = make_kernel()
    windows = load_windows(args.meta, args.windows)
    reader = select_sensors(str(args.snapshot)) if args.sensors == "lhm" else None
    monitor = SessionMonitor(
        interval=args.poll_secs,
        reader=reader,
        source="lhm" if reader else "none",
    )
    results = {}
    with monitor:
        for window in windows:
            result, info = measure_window(kernel, real_slope, window, args.reps)
            results[window["name"]] = {**info, **result}
    data = {
        "threads": args.threads,
        "numba": nb.__version__,
        "numpy": np.__version__,
        "threading_layer": None,
        "reps": args.reps,
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        "environment": monitor.report(),
        "windows": results,
    }
    try:
        from numba.np.ufunc.parallel import threading_layer

        data["threading_layer"] = threading_layer()
    except (RuntimeError, ValueError):
        data["threading_layer"] = None
    args.output.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def parent(args, app_root):
    meta = json.loads(args.meta.read_text(encoding="utf8"))
    available = list(meta["windows"])
    if args.windows is not None:
        unknown = [name for name in args.windows if name not in available]
        if unknown:
            raise SystemExit(f"Unknown windows: {', '.join(unknown)}")
    order = list(args.counts)
    if args.reverse:
        order = order[::-1]
    children = {}
    for count in order:
        part = HERE / f".part-ar-{count}.json"
        env = dict(os.environ, NUMBA_NUM_THREADS=str(count))
        if args.omp_wait == "passive":
            env["OMP_WAIT_POLICY"] = "PASSIVE"
        else:
            env.pop("OMP_WAIT_POLICY", None)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--child",
            "--app-root",
            str(app_root),
            "--threads",
            str(count),
            "--meta",
            str(args.meta),
            "--reps",
            str(args.reps),
            "--poll-secs",
            str(args.poll_secs),
            "--sensors",
            args.sensors,
            "--output",
            str(part),
        ]
        if args.snapshot is not None:
            command += ["--snapshot", str(args.snapshot)]
        if args.windows is not None:
            command += ["--windows", *args.windows]
        subprocess.run(command, env=env, check=True, cwd=HERE.parent)
        children[str(count)] = json.loads(part.read_text(encoding="utf8"))
        part.unlink()
    head = subprocess.run(
        ["git", "-C", str(app_root), "log", "-1", "--format=%h"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    data = {
        "external_app": head or "unknown",
        "data_sha256": meta["output_sha256"],
        "order": "descending" if args.reverse else "ascending",
        "threads": order,
        "reps": args.reps,
        "omp_wait_policy": "PASSIVE" if args.omp_wait == "passive" else "default",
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
        "--counts", type=int, nargs="+", default=[1, 4, 6, 8, 10, 12, 16]
    )
    parser.add_argument("--windows", type=str, nargs="+")
    parser.add_argument("--meta", type=Path, default=META)
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--poll-secs", type=float, default=1.0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--sensors", choices=("none", "lhm"), default="none")
    parser.add_argument("--omp-wait", choices=("passive", "default"), default="passive")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--app-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    app_root = args.app_root if args.app_root is not None else EXTERNAL_APP
    if str(app_root) in ("", "."):
        parser.error(
            "the path to the external application source must be provided "
            "via --app-root or the VEGA_EXTERNAL_APP environment variable"
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.child:
        child(args, app_root)
    else:
        parent(args, app_root)


if __name__ == "__main__":
    main()
