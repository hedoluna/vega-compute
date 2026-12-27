"""Extracts the real DEM windows that ``clip_dem_to_bounds`` produces for
``analyze_river``, to confirm the thread policy on real data.

One-off run in a provisional environment with rasterio and geopandas
(outside the measurement venv, which stays free of geospatial dependencies):

    py -3.12 -m pip install --target <dir> rasterio geopandas
    PYTHONPATH=<dir> .venv/Scripts/python.exe benchmarks/extract_real_dem.py

The imports of the external application, rasterio and geopandas stay dynamic
(``importlib``): the measurement venv does not contain them and a static
import would be reported as unresolved by Pyright.

The path to the external application source must be provided via
``--app-root`` or the ``VEGA_EXTERNAL_APP`` environment variable.

Writes ``benchmarks/data/analyze_river_real.npz`` with the real clips for
every river/area intersecting the DEM coverage, the full projected grid
(real artifact of ``_ensure_projected_dem``) and a ``.json`` metadata file
with the SHA256 of source and extract.
"""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXTERNAL_APP = Path(os.environ.get("VEGA_EXTERNAL_APP", ""))


def sha256(path):
    """Hex SHA256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_targets(regions, rivers):
    """Bounds of rivers and free areas of the default region."""
    out = {}
    for key, value in rivers.PIEMONTE_RIVERS.items():
        out[f"river_{key}"] = tuple(value["bounds"])
    for key, value in regions.get_free_areas().items():
        out[f"area_{key}"] = tuple(value["bounds"])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=HERE / "data" / "analyze_river_real.npz"
    )
    parser.add_argument(
        "--meta", type=Path, default=HERE / "data" / "analyze_river_real.json"
    )
    parser.add_argument("--app-root", type=Path)
    args = parser.parse_args(argv)
    app_root = args.app_root if args.app_root is not None else EXTERNAL_APP
    if str(app_root) in ("", "."):
        parser.error(
            "the path to the external application source must be provided "
            "via --app-root or the VEGA_EXTERNAL_APP environment variable"
        )
    dem = app_root / "data" / "piemonte_dem_test.tif"

    sys.path.insert(0, str(app_root))
    ingestion = importlib.import_module("src.ingestion")
    regions = importlib.import_module("src.regions")
    rivers = importlib.import_module("src.rivers_config")
    rasterio = importlib.import_module("rasterio")

    windows = {}
    for key, bounds in collect_targets(regions, rivers).items():
        data, transform, meta = ingestion.clip_dem_to_bounds(
            dem, bounds, use_cache=True
        )
        if data is None:
            print(f"{key}: outside coverage, skipped")
            continue
        array = np.ascontiguousarray(data, dtype=np.float32)
        windows[key] = {
            "array": array,
            "bounds": list(bounds),
            "cell_size": float(abs(transform.a)),
            "crs": meta["crs"].to_string() if meta.get("crs") is not None else None,
        }
        print(f"{key}: {array.shape[1]}x{array.shape[0]} cell {abs(transform.a):.2f} m")

    projected_path = ingestion._ensure_projected_dem(dem, use_cache=True)
    with rasterio.open(projected_path) as source:
        grid = np.ascontiguousarray(source.read(1), dtype=np.float32)
        grid_crs = source.crs.to_string()
        grid_cell = float(abs(source.transform.a))
    windows["projected_full"] = {
        "array": grid,
        "bounds": None,
        "cell_size": grid_cell,
        "crs": grid_crs,
    }
    print(f"projected_full: {grid.shape[1]}x{grid.shape[0]} cell {grid_cell:.2f} m")

    for key, window in windows.items():
        array = window["array"]
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {key}")
        if array.min() < -100 or array.max() > 5500:
            raise ValueError(
                f"Implausible elevations in {key}: [{array.min()}, {array.max()}]"
            )

    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.output, **{key: window["array"] for key, window in windows.items()})
    head = subprocess.run(
        ["git", "-C", str(app_root), "log", "-1", "--format=%h"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    meta = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "external_app_commit": head or "unknown",
        "dem_path": str(dem),
        "dem_sha256": sha256(dem),
        "output_sha256": sha256(args.output),
        "metric_crs": str(ingestion.CRS_METRIC),
        "windows": {
            key: {
                "bounds": window["bounds"],
                "shape": list(window["array"].shape),
                "cell_size": window["cell_size"],
                "crs": window["crs"],
                "dtype": str(window["array"].dtype),
                "elevation_range": [
                    float(window["array"].min()),
                    float(window["array"].max()),
                ],
            }
            for key, window in windows.items()
        },
    }
    args.meta.write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(f"Wrote {len(windows)} windows to {args.output}")
    print(f"Output SHA256: {meta['output_sha256']}")


if __name__ == "__main__":
    main()
