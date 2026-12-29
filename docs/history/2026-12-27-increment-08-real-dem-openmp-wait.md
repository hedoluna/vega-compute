# Session log — eighth increment (2026-12-27)

Confirmation of the thread policy on real DEMs inside `analyze_river`, per
the "Agreed next steps" of the seventh increment (point 2). All the operator
requests in this session: "check this codebase and its latest changes" and
"proceed with the analyze_river confirmation runs for the 12/16 thread
policy".

## What we meant to do

Verify on real data the candidate policy of the seventh increment (12 threads
up to 4.19M elements, 16 beyond), measuring the slope chain at the shapes
`analyze_river` really produces, before integration into a single caller with
an explicit option.

## Successes

- **Faithful extraction of the real windows.**
  `benchmarks/extract_real_dem.py` calls the external application's
  production `clip_dem_to_bounds` for all 27 configured targets (rivers +
  open areas) and adds the full projected grid. 11 clips intersect the test
  DEM coverage (`piemonte_dem_test.tif`, EPSG:4326, 1800×1800, 1″ ≈ 26.72 m
  after projection, uniform cell); extracted into
  `benchmarks/data/analyze_river_real.npz` (35.3 MB) with metadata and SHA256
  in `analyze_river_real.json`.
- **The geospatial stack already existed.** The plan called for a provisional
  environment with rasterio; the install revealed that global Python 3.12
  already has rasterio 1.4.4 and geopandas 1.1.2, exactly the external
  application's pins. The extractor runs with `py -3.12` and the measurement
  venv stays free of geospatial dependencies. The provisional install was
  removed.
- **Thermal readings came back.** The `lhm_live.ps1` helper started with
  elevation (operator's UAC approval) provided Tctl/Tdie and Package for both
  passive sessions, `reader_errors` zero. When off, the WinRing0 driver
  writes zeros: a snapshot with `temperature_c: 0` must NOT be fed to the
  harness (the monitor would log it as a valid read).
- **The machine diff is clean.** The external application stays untouched
  (only the gitignored `data/cache/` cache); no residual `.part-*` files.

## Failures and fixes

- **First extraction wrong (`projected_full` in degrees).** With
  `use_cache=False`, `_ensure_projected_dem` returns the original path
  without projecting: the "projected grid" was the EPSG:4326 source with a
  0.000277° cell. The metadata `cell_size` field exposed it (0.00 m when
  printed). Fixed by using the production path (`use_cache=True`): the
  second extraction's clips differ slightly (one clip per target read from
  the cached projected grid) and the full grid is now 2102×1501 at 26.72 m.
- **Pyright "28 errors" false alarm.** `python -m pyright` and bare
  `pyright.exe` don't resolve the venv (28 unresolved imports in every
  module). The invocation documented at README:15 is
  `.venv\Scripts\pyright.exe --pythonpath .venv\Scripts\python.exe`:
  0 errors.
- **LZW.** The test DEM is LZW-compressed (tag 259=5): manual GeoTIFF
  reading was rejected as a silent-corruption risk; rasterio via the
  existing stack was chosen.

## Main result: the 12-thread candidate does not hold

On the real windows, in both sessions and under all three measured protocols
(passive OpenMP wait and the libgomp default), **16 threads is best** for
every window ≥ ~0.6M elements, with 12 threads second within 5–10%
(exception: one window in session B, 3.56 vs 3.75 ms, 5% margin).

The isolation shows the cause is the **protocol**, not the shape: the same
synthetic squares as the seventh increment, run with `OMP_WAIT_POLICY=PASSIVE`
(`benchmarks/results/threads/threads-app-p14s-passive.json`), prefer 16 threads too
(1024²: 2.89 vs 3.02 ms; 2048²: 8.01 vs 9.21). The seventh increment's
"12 threads" was therefore an artifact of the OpenMP workers' active wait
between reps, not a property of the workload. Mechanistic hypothesis to
isolate further, not a measurement: with active wait the 16 SMT workers keep
spinning between reps and contend for resources with the next rep; with
passive wait they arrive fresh and the extra parallelism pays off. The
libgomp default (spin-then-sleep) behaves like the passive case on these
shapes.

The baseline-artifact fix worked too: under passive wait the per-child NumPy
baseline stays at 37.1–38.4 ms on `projected_full` (spread < 4%), against
the 13.8 → 22.4 ms degradation recorded in the seventh increment.

## Declared conditions

- AC power connected throughout (`ac_line` true in all children); battery
  90% → 100% charging. The seventh increment's sessions ran on battery,
  discharging (69→66%) or partially charging (76→78%).
- LHM sensors active in the two passive sessions: mean Tctl 85.8 °C
  (max 91.1), mean package power 12.9 W (max 13.7). Hotter than the seventh
  increment (66 °C mean) because the battery pack charges during the runs.
  No evidence of frequency reduction: levels are stable across sessions A
  and B.
- Monitor mean CPU usage 14% in the children (1 s sampling outside the timed
  path, 7 ticks per child).
- The synthetic isolation rep has no sensors: the LHM snapshot had expired
  (900 s window) and the helper was not restarted to avoid repeating the
  elevation.
- JIT `max_abs_error` ≤ 1.5e-05 degrees (FP32, real terrain), NumPy error
  zero; 1e-6/1e-5 tolerances met on every rep.
- Clip elevations have 0.0 minima: resampling fill at the edges of the
  projected grid. Declared, irrelevant to the thread policy (the math does
  not depend on the values).
- End-to-end validation of the full `analyze_river` pipeline: **skipped**,
  declared. The full path needs the entire stack (geopandas, Streamlit,
  sklearn, osmnx, dask, LLM), outside the measurement venv; the confirmation
  covers the JIT chain at the real shapes, the only part sensitive to thread
  count (the external application contains no numba: verified by grep over
  src/ and analyze_river.py).

## Checks

| Check | Result |
|---|---|
| `pytest -q` | 107 passed |
| `ruff check` / `format --check` | clean, 40 files |
| `pyright --pythonpath .venv\Scripts\python.exe` | 0 errors |

## Sources consulted

- [TIFF 6.0 spec](https://download.osgeo.org/libtiff/doc/TIFF6.pdf) for the
  tags read by hand in the header analysis (259 compression, 33550/33922
  georeferencing, 34735 GeoKey).
- `clip_dem_to_bounds` and `_ensure_projected_dem`, read as the primary
  source of the production path (commit b9f49a0, unchanged).

## Agreed next steps

1. Integrate the fused chain into a single caller with an explicit option
   and a way to turn it off, with 16 threads as the policy candidate for
   windows ≥ ~0.6M elements (12 threads acceptable within 5–10%).
2. If a final policy is needed for the 1D chains too: repeat the 1D sweep
   under passive wait and default (today's evidence does not cover it).
3. Still open from PLAN: DirectML OCR profiling on real pages; cold selector
   measurements and shape-switch costs.
