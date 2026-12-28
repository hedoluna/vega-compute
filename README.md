# Vega Compute

[![CI](https://github.com/hedoluna/vega-compute/actions/workflows/ci.yml/badge.svg)](https://github.com/hedoluna/vega-compute/actions/workflows/ci.yml)

Small NumPy-first library — and the full measurement log behind it — answering one question: **on a modest laptop, when does a GPU API actually beat the CPU, and how many threads should you use?**

## Findings (measured, not assumed)

On the reference machine (Lenovo ThinkPad P14s Gen 1, Ryzen 7 PRO 4750U 8C/16T, Radeon Vega iGPU, Windows):

- **For RAM-resident element-wise chains, the iGPU loses.** A numba-parallel fused CPU kernel beats the Vulkan/wgpu path once transfer cost is separated from kernel cost — the GPU "advantage" seen in naive benchmarks disappears when inputs and outputs live in host memory.
- **The optimal thread count is load-shape specific on the same CPU.** 6 threads for 1D streaming chains at ~8M elements; 16 threads for a 2D slope stencil on real windows (4.6–6.2× vs NumPy); below ~1M elements the compiled serial kernel wins — don't parallelize.
- **Measurement protocol silently decides winners.** The 2D "12 threads" optimum was an OpenMP artifact: with active worker spin-wait between reps, 12 wins; under passive wait or the libgomp default, 16 wins in both A/B sessions. Same code, same machine — different "truth".
- **A fused CPU chain is flat in steps.** One memory pass regardless of depth: 5.4–5.8 ms at 8M elements for 1 to 16 dependent updates. The resident iGPU starts ~3 ms above it at every size (dispatch overhead) and never catches the calibrated CPU chain in this range — it only beats NumPy from 8–16 dependent steps at ≥ 4M elements.
- **Repeated neighborhood filters can favor the iGPU.** Eight 3×3 box passes on a 2048² grid took 64.8 ms with input already resident and a single final read, versus 98.2 ms on the 16-thread CPU. Transferring on every pass took 96.2 ms. [Raw measurements](https://github.com/hedoluna/vega-compute/blob/main/benchmarks/crossover-2d-gpu-p14s.json).
- **One-time JIT startup is a real cost.** ~1.2 s per process for the numba runtime; warm calls run 2.9 ms where NumPy takes ~16 ms. That's why the real-application integration behind `fused_slope` is opt-in and off by default.

**These policies are machine- and load-specific.** The value is not "always use 16 threads" — it is the calibration procedure that finds the numbers for *your* machine in ~2 minutes. Everything below is reproducible: raw JSON sessions, SHA256 catalog, and the full decision log (including wrong turns) are in the repo.

MIT licensed.

## Getting Started in PowerShell

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[jit,vulkan,tune,monitor,dev]"
.venv\Scripts\python.exe -m vega_compute --sizes 128 512 1024 2048 4096
.venv\Scripts\python.exe -m vega_compute --steps 6 --sizes 512 1024 2048
.venv\Scripts\python.exe -m vega_compute.calibrate
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check src tests benchmarks
.venv\Scripts\ruff.exe format --check src tests benchmarks
.venv\Scripts\pyright.exe --pythonpath .venv\Scripts\python.exe
```

For the CPU-only path, `pip install -e .` is enough. From another environment the package can be installed with `python -m pip install -e "path\to\vega-compute[vulkan]"`. Repeat the measurements in the target environment.

```python
import numpy as np
from vega_compute import compute

rng = np.random.default_rng(42)
a = rng.standard_normal((2048, 2048), dtype=np.float32)
b = rng.standard_normal(a.shape, dtype=np.float32) / np.float32(np.sqrt(len(a)))
c = compute.matmul(a, b)
d = compute.matmul(a, b, steps=6)  # six successive right multiplications by b
```

## Weighted 2D stencils

Install `.[jit]` to use the compiled kernels. `fused_stencil` sums weighted
samples at integer **(row, column)** offsets. Out-of-bounds samples use the
nearest edge. Inputs are converted to contiguous FP32. Like `fused_slope`,
it reads the `stencil_2d` policy unless you pass `threads=`. This is a
starting point calibrated on slope, not a measured optimum for every filter.

```python
import numpy as np
from vega_compute import fused_chain, fused_slope, fused_stencil

grid = np.arange(20, dtype=np.float32).reshape(4, 5)
offsets = np.array([[0, -1], [0, 0], [0, 1]])
smooth = fused_stencil(grid, offsets, np.array([0.25, 0.5, 0.25]))
slope = fused_slope(smooth, 10.0)
out = fused_chain(smooth.ravel(), slope.ravel(), 3)
```

Slope is a nonlinear stencil with one-sided boundary differences, not a
weighted sum. It shares thread selection and restoration with the linear
kernel. The 2D diagnostic below measures a **3×3 box average**, not slope:

```sh
python -m vega_compute.stencil_gpu --output profiles/stencil.json
```

Install `.[jit,vulkan]` for the diagnostic. Each repetition starts from the
same grid. `gpu_resident` excludes the initial upload and reads back once;
`gpu_roundtrip` includes upload and readback at every step. Both are synchronized
host times, not shader timestamps. `crossover` and `roundtrip_crossover`
report the first **tested** depth at which the median beats each CPU reference,
or `null` if there is none. The shader supports up to 16 taps.

## Criteria and Limits

- `backend="cpu"` uses NumPy. `backend="vulkan"` requires two contiguous FP32 square matrices in C order, with a side that is a multiple of 128 between 128 and 4096. The `tile` parameter accepts 4 or 8. Explicit errors in forced mode.
- `backend="auto"` uses only measurements of the same size and the same number of steps. When no compatible measurements exist or the GPU errors, it falls back to the CPU. FP32 operations may differ by rounding.
- Profile in `%LOCALAPPDATA%\vega-compute\matmul.json`. Sessions update the measured combinations and keep the others as long as machine, device, driver, and NumPy and wgpu versions are unchanged. Use `--output` and `profile=` to separate AC-power or environment profiles. Avoid simultaneous calibrations.
- Median of nine measurements after a warm-up rep. The order of the three candidates is rotated. Upload, execution, and the final copy into NumPy are included. Cold start, profile selection, and numerical verification are excluded. The GPU must reduce the median by more than 10% and beat the CPU in at least 75% of the paired reps. If a previous measurement exists for the same shape, the choice is recomputed on its samples. On disagreement the CPU is used until the next calibration. For the first measurement the rep check alone is enough. These are performance heuristics, to be verified on real workloads. Maximum allowed relative error on the Frobenius norm is 1e-5 on synthetic data. No bit-for-bit identity guarantee.
- The GPU buffers are shared and the calls are serialized. Intermediate results stay on the device. The WGSL generator in `kernel.py` derives from the local benchmark kernel `matmul_kernel.py`. Workgroups have 16×16 threads and each submission processes up to 512 rows.
- To repeat the static inventory run `.venv\Scripts\python.exe benchmarks\inventory.py <target-directory>`. It counts tracked Python files containing recognized imports, with exclusions for tests and dependencies. It does not execute project code.

See [measurements and plan](PLAN.md). The SHA256 catalog of the data and the session log are in [docs/indice.md](docs/indice.md).


## Diagnosing the Automatic Choice

The profile keeps, for each shape, the number of wins per configuration (`wins`), the session's choice (`session_tile`), the previous one when available (`previous_tile`), and the effective choice (`tile`). Zero means the CPU. Old entries are updated when the measurement of the corresponding shape is repeated.

The selector keeps up to eight profiles in memory and checks the file metadata on every call. The atomic replacement updates the cache. The CPU path avoids the lock used to protect the GPU buffers. To measure the selection cost run `.venv\Scripts\python.exe benchmarks\dispatch.py` with an already calibrated profile. The program reports the best average of four series of one hundred warm calls.

## SAXPY Diagnostics

In a PowerShell process run the module with the Vulkan extra installed. Choose a new destination file for each session.

```powershell
.venv\Scripts\python.exe -m vega_compute.saxpy --reps 12 --sizes 256 65536 1048576 8388608 --output profiles\saxpy-local.json
```

For each FP32 vector the program computes z = 1.25x + y. The JSON reports times in nanoseconds. The cpu field measures NumPy, full includes loading both inputs, and resident uses inputs already on the GPU. Both Vulkan paths return a full copy in NumPy. The initial allocations and the compilation stay outside the warm timings. The order rotates on every rep. The verification outside the timer checks shape, dtype, finite values, and the result with absolute tolerance 1e-6 and relative tolerance 1e-5.

The gpu_pass_ns field uses separate submissions with timers normalized inside the diagnostic process. A null value means a missing timer or a non-positive interval. Avoid subtracting these values directly from the host measurements. The command does not change the matmul profile.

## Dependent SAXPY Chains

```powershell
.venv\Scripts\python.exe -m vega_compute.chain --sizes 65536 1048576 8388608 --steps 1 2 4 6 --reps 12 --output profiles\chain-local.json
```

For each size two FP32 vectors are generated with seed 42. At every step the next x is computed as 1.25 × current x + y. Every rep restarts from the same data. The diagnostic mode accepts from 1 to 16 steps. Use a number of reps that is a multiple of four to balance the candidate order.

| JSON field | Timed path for K steps |
|---|---|
| cpu | NumPy with a single reused output vector and out= operations |
| roundtrip | K compute submissions, loading of both inputs, and a full read at every step |
| separate | Two inputs loaded once, K submissions with alternating buffers, and one final read |
| batched | Same transfers as separate, K dispatches grouped into a single compute submission |

The JSON contains host times in nanoseconds for the whole chain. The initial transfers and the final copy into NumPy are included. The Vulkan buffers and the pipeline are prepared before the measurements. Every candidate gets a warm-up rep. Validation compares the full result against a separate NumPy recurrence. The comparison uses the same tolerances as the SAXPY diagnostics. On other architectures the fusing of multiplication and addition can produce rounding differences worth investigating. None of the runs modifies the active profile.

## Transfer Measurements

```powershell
.venv\Scripts\python.exe -m vega_compute.transfers --reps 12 --output profiles\transfers-local.json
```

For each size in FP32 elements the command alternates two deterministic vectors, checks the content bit for bit outside the timer, and discards one warm-up rep. The samples are in ns. The GB_s field divides the useful bytes by the median in ns and counts the vector twice for the full round trip. It represents the effective throughput of the software path. The empty phase submits an empty list and waits for completion, upload includes the same synchronization, read reads data already uploaded, copy measures the NumPy copy of the buffer that was read. The roundtrip phase goes from the write to the final copy with no intermediate explicit wait. The phases run in a fixed order.

### Comparing the Final Copy

```powershell
.venv\Scripts\python.exe -m vega_compute.transfers --compare-readback --reps 30 --output profiles\readback-local.json
```

The readback mode alternates the order of two full round trips. Both include the write and the wgpu read. The copy path adds an explicit NumPy copy, while view keeps alive the independent host buffer returned by read_buffer. The second mode requires a writable view and reports whether the backend forces a copy. Use an even number of repetitions to balance the order. The results contain the samples and the medians in ns. The run does not remove the GPU transfer and does not change the matmul contract.

## Fusing the SAXPY Chains

```powershell
.venv\Scripts\python.exe -m vega_compute.fusion --sizes 1048576 8388608 --steps 1 6 12 16 --reps 10 --output profiles\fusion-local.json
```

The diagnostic compares NumPy with four Vulkan paths. The order rotates among five candidates and the number of repetitions must be a positive multiple of five. Every candidate is warmed up before the measurements. The report contains samples in ns, the median, and the maximum absolute error on the full vector against the FP32 NumPy recurrence.

| Variant | Execution of K steps | Read after wgpu |
|---|---|---|
| batched_copy | K dispatches in one submission and two alternating buffers | NumPy copy |
| batched_view | K dispatches in one submission and two alternating buffers | Writable view |
| fused_copy | One dispatch, K steps per element, and a final write | NumPy copy |
| fused_view | One dispatch, K steps per element, and a final write | Writable view |

All the variants include two uploads and one full read. The view uses the independent host buffer of read_buffer and requires writable memory. The compilation of the K-specific shader, the GPU allocation, and the numerical verification are outside the timer. The test covers contiguous FP32 vectors from 1 to 16,776,960 elements and from 1 to 16 steps. The fusion here exploits the independence between elements and does not automatically extend to filters that read neighboring pixels.

To isolate the benefit of fusion compare batched and fused with the same suffix. To measure the cost of the copy compare copy and view with the same prefix. The automatic matmul profile stays separate.

## Comparison with the Compiled CPU

For the full diagnostic install the extras in the project venv. On this laptop the run uses Python 3.13, NumPy 2.5.5, and Numba 0.68.1. NumPy remains the only mandatory dependency. For the compiled CPU tests alone, the jit and dev extras are enough.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[jit,vulkan,dev]"
$env:NUMBA_NUM_THREADS = "8"
.venv\Scripts\python.exe -m vega_compute.fusion --compare-cpu --steps 1 6 16 --output profiles\cpu-a.json
.venv\Scripts\python.exe -m vega_compute.fusion --compare-cpu --reverse --steps 16 6 1 --sizes 8388608 1048576 --output profiles\cpu-b.json
.venv\Scripts\python.exe -m vega_compute.fusion --compare-cpu --steps 6 16 --sizes 8388608 --reps 30 --output profiles\cpu-confirm.json
```

Set the thread count before starting Python, in a dedicated PowerShell session. The --compare-cpu option replaces the two multi-dispatch GPU variants with jit_serial and jit_parallel. The other candidates are NumPy and fused Vulkan with copy or view. The --reverse option reverses the initial candidate order before the rotations. The report records the configured thread count and the threading runtime. It does not measure core affinity or instantaneous core utilization.

The compiled code specializes the number of steps, allocates a result per invocation, and keeps the FP32 recurrence with fastmath disabled. First-use compilation happens during the warm-up. The cache of the compiled functions lives in the process. For occasional jobs the cost of the first run must be measured too. The comparison requires Vulkan and does not modify the automatic selector.

## CPU Thread Calibration

Requires the jit extra and works without Vulkan too. Use a PowerShell process with no NUMBA_NUM_THREADS limit lower than the number of threads to try.

```powershell
.venv\Scripts\python.exe -m vega_compute.threads --output profiles\threads-a.json
.venv\Scripts\python.exe -m vega_compute.threads --reverse --steps 16 6 --sizes 8388608 1048576 --output profiles\threads-b.json
```

The run compares NumPy, serial JIT, and parallel JIT at 1, 2, 4, 6, 8, 12, and 16 threads, within the configured maximum. To narrow the candidates use for example --threads 4 8. The number of reps must be a multiple of the number of candidates, including NumPy and serial. The Numba mask change precedes the timer. The restoration happens even on error. Verify the best candidates in processes with a single active thread count, because the mask change can affect the following call.

Every report contains an `environment` block: AC line and battery percentage, aggregate session CPU utilization, and sensor readings. With `--sensors lhm` the program first queries the LibreHardwareMonitor CPU sensors via WMI and, if the namespace is not published, reads the snapshot file given with `--snapshot`, written by `benchmarks/lhm_live.ps1` launched with elevation (WinRing0 driver). `--poll-secs` adjusts the monitor interval, which samples outside the timed path; a snapshot file older than ten seconds is treated as absent.

On Linux, power comes from `/sys/class/power_supply` and CPU utilization
from `/proc/stat` (idle includes I/O wait). On other POSIX systems install
`.[monitor]` for `psutil` readings where supported. Missing values are
reported as `null`; temperature and package power still require a sensor reader.

## Searching the Thread Count with Optuna

Requires the tune and jit extras. For every size and step combination the TPE search picks thread counts from 1 to the configured maximum and minimizes the median of the warm reps of the fused kernel.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[jit,tune,dev]"
$env:NUMBA_NUM_THREADS = "16"
.venv\Scripts\python.exe -m vega_compute.tune --trials 30 --reps 5 --seed 42 --output profiles\tune-a.json
.venv\Scripts\python.exe -m vega_compute.tune --trials 30 --reps 5 --seed 7 --output profiles\tune-b.json
```

The report lists, per shape, `best_threads`, `best_median_ns`, and the individual trials with median and maximum error. Every trial restores the Numba mask even on error, and the session monitor records power and load as in the thread calibration. The trials run their reps in a consecutive block per candidate: they measure a dedicated warm regime, not comparable with the medians of the rotation calibration. Repeat the search with a different seed before any decision.

## Validation on a Real Application

```powershell
.venv\Scripts\python.exe benchmarks\validate_slope.py --app-root <path\to\external-app> --output benchmarks\threads-app-a.json
.venv\Scripts\python.exe benchmarks\validate_slope.py --app-root <path\to\external-app> --reverse --output benchmarks\threads-app-b.json
```

The program measures `calculate_slope` from an external application, extracted verbatim from the source via AST without executing the module imports, with deterministic synthetic DEMs (seed 42). It compares the real NumPy code with a fused Numba kernel at 1, 2, 4, 6, 8, 12, and 16 threads, one process per thread count; `--reverse` reverses the candidate order. Every child records `environment` as in the other diagnostics. The extracted function must stay identical to the original source: any change to `calculate_slope` makes the measurements non-comparable.

### Confirmation on the Real DEM Windows of `analyze_river`

```powershell
py -3.12 benchmarks\extract_real_dem.py --app-root <path\to\external-app>
.venv\Scripts\python.exe benchmarks\validate_analyze_river.py --app-root <path\to\external-app> --sensors lhm --snapshot <snapshot.json> --output benchmarks\threads-ar-a.json
.venv\Scripts\python.exe benchmarks\validate_analyze_river.py --app-root <path\to\external-app> --omp-wait default --reverse --output benchmarks\threads-ar-b.json
```

The extractor calls the external application's production path `clip_dem_to_bounds` for all the configured targets and writes the real clips to `benchmarks\data\analyze_river_real.npz`; it requires an environment with rasterio and geopandas (the external application's pins, present in the global Python 3.12: run it with `py -3.12`). The harness measures the same fused chain as `validate_slope.py` on those windows, with the cell of each one; `--windows` limits the windows, `--omp-wait passive` (default) sets `OMP_WAIT_POLICY=PASSIVE` in the children, `default` leaves the choice to libgomp. The result depends on the OpenMP wait protocol: compare only sessions with the same `--omp-wait`.

## The Fused Slope Chain as a Library

`vega_compute.slope` exposes the validated chain to integrators: the external application uses it behind the explicit `--fused-slope` option (only inside
`generate_probability_map`, with a NumPy fallback when the library is not installed).

```python
from vega_compute import fused_slope
from vega_compute.slope import resolve_threads

slope = fused_slope(dem, cell_size)  # 16 threads by default
slope = fused_slope(dem, cell_size, threads=8)
resolve_threads(None)  # calibrated policy file when present, else 16
```

The policy is separate from the computation: without an explicit count,
`resolve_threads` reads the calibrated policy file when present
(`python -m vega_compute.calibrate` writes it; 16 otherwise) and clamps to the
limit; `fused_slope` allocates the output and restores the Numba mask even on
error.
Numba comes with the `jit` extra and is imported only in the paths that use the
module. The first call in a process pays the layer startup (≈1.2 s);
warm calls pick the JIT cache back up from disk (2.9 ms at 1.28M elements
versus ≈16 ms for the NumPy chain).

The 1D chain ships the same contract as `fused_chain`: below ~1M elements the
compiled serial kernel runs automatically (it wins there), above it the
calibrated `chain_1d` policy applies.

```python
from vega_compute import fused_chain

out = fused_chain(x, y, 6)  # auto: serial below 1M, calibrated policy above
out = fused_chain(x, y, 6, threads=8)  # explicit count, strict validation
```

## Related

- [fft](https://github.com/hedoluna/fft) — FFT benchmarks and planning notes (open project).
