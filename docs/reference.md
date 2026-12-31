# Reference

Detailed commands, diagnostics and contracts. Start from the [README](../README.md).

## Install from PyPI

Use Python 3.11 or newer. For NumPy matrix multiplication alone, `python -m pip install vega-compute` installs the [base package](https://pypi.org/project/vega-compute/). For the compiled CPU kernels and thread calibration, install the `jit` extra:

```sh
python -m pip install "vega-compute[jit]"
python -m vega_compute.calibrate
```

Calibration benchmarks a 1D chain and a 2D slope kernel, then writes the selected thread counts to `~/.vega_compute/policy.json`. To try it without replacing your active policy, pass `--output trial.json`.

```python
import numpy as np
from vega_compute import fused_stencil

grid = np.arange(20, dtype=np.float32).reshape(4, 5)
offsets = np.array([[0, -1], [0, 0], [0, 1]])
smooth = fused_stencil(grid, offsets, np.array([0.25, 0.5, 0.25]))
print(smooth[0])  # [0.25 1.   2.   3.   3.75]
```

To reproduce the **2D crossover** on a Vulkan-capable GPU, run:

```sh
python -m pip install "vega-compute[jit,vulkan]"
python -m vega_compute.stencil_gpu --output profiles/stencil.json
```

It compares NumPy, the compiled CPU and three GPU paths, described under
[repeated filters](#repeated-filters).

## Doctor and report

In a virtual environment, with Python 3.11 or newer:

```sh
python -m pip install "vega-compute[jit,vulkan,compare]"
python -m vega_compute doctor
python -m vega_compute report --quick
python -m vega_compute report --full --output profiles/report-full
```

With just `pip install vega-compute`, `doctor` and `report` still work: the
report shows NumPy results and explains which optional comparisons are
unavailable. `doctor --json` checks packages, CPU and Numba limits, the Vulkan
adapter, device limits and driver, power, sensor availability and saved
thread/matmul profiles. `--snapshot FILE` reads an existing LHM sensor
snapshot. No tool starts a sensor service or changes your policy.

`report` defaults to quick mode. It prints Markdown and saves `report.json`
(raw samples and diagnostics), `report.md` and an offline `report.html` in
a new timestamped directory under `profiles/`, or the directory specified
by `--output`. Existing reports are not overwritten.
`--adaptive` stops stable cases early; `--share` also writes a redacted
`share.json` with its SHA-256 (nothing is uploaded).
The full mode adds larger arrays, more passes and repetitions, and optional
SciPy/OpenCV controls.
Run one benchmark at a time, preferably on AC power.

The thread counts come from a fresh rotation of parallel candidates for the
1D chain and slope, not a search for a universal optimum. The 2D filter
borrows the slope count. GPU advice compares **host inputs** only, requiring
a median reduction greater than 10% and wins in at least 75% of paired
observations. The first call is reported separately from the warm medians;
it is not a process cold-start measurement. Transfer phases are timed
independently, not subtracted from the application timings.

### Benchmark your own function

The public `benchmark` API measures callables with the same arguments,
checks shape, dtype and numerical error, and returns raw samples plus a
Markdown summary. For asynchronous APIs, make readback part of the runner
and provide a `synchronize` callback when needed.

```python
import numpy as np
from vega_compute import benchmark

x = np.arange(4096, dtype=np.float32)
result = benchmark(
    {
        "numpy": lambda value: value * value,
        "candidate": lambda value: np.square(value),
    },
    args=(x,),
    reference="numpy",
    repetitions=24,
    workload_id="square-f32-4096-v1",
)
result.save("profiles/square.json")
```

`workload_id` is an explicit, stable identifier for comparing custom
benchmarks; Vega Compute does not fingerprint source code or array contents.
Save a report to a new path only. Compare two JSON reports with:

```sh
python -m vega_compute diff baseline.json candidate.json --fail-on-regression 15 --json
```

The gate returns 0 for pass, 1 for a confirmed regression and 2 for
inconclusive or invalid evidence. It requires compatible protocols and
diagnostics, including stable AC power; it does not make different machines
comparable.

### Cold-start and profile experiments

`cold` launches fresh child processes and reports process-to-first-call,
first-call, warm-call, backend-switch and estimated break-even costs. NumPy
is the baseline; optional backends must be selected explicitly:

```sh
python -m vega_compute cold --sides 64 128 --steps 2 --reps 8 --trials 2 --backends numpy cpu vulkan --threads 2 --output profiles/cold.json
```

`tune-profile` (extras `jit,tune`) searches one exact chain, slope or stencil
workload. Search output is a candidate, not an active policy. Confirm it in a
second process; activation requires two compatible AC sessions and an exact
workload match. Add `--vulkan` to a stencil search to include the GPU:

```sh
python -m vega_compute tune-profile --operation stencil --shape 1024 1024 --steps 4 --trials 30 --reps 12 --output profiles/stencil-trial.json
python -m vega_compute tune-profile --confirm profiles/stencil-trial.json --output profiles/stencil-confirm.json --activate
```

Activated choices are stored in `~/.vega_compute/confirmed.json` (override with
`VEGA_COMPUTE_PROFILES`). `fused_chain`, `fused_slope` and `stencil` use them
only for the same shape, steps and filter on AC power, with unchanged hardware
and runtime. `explain` reports what `stencil(..., backend="auto")` would pick,
and why, without running the filter:

```python
import numpy as np
from vega_compute import explain

grid = np.zeros((1024, 1024), dtype=np.float32)
offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
print(explain(grid, offsets, np.full(9, 1 / 9, dtype=np.float32), steps=4))
```

After `report` creates a JSON file, export a filtered copy locally:

```python
import json
from pathlib import Path
from vega_compute import share

data = json.loads(Path("profiles/report-full/report.json").read_text(encoding="utf-8"))
share.save(data, Path("profiles/report-share.json"))
```

The helper writes a SHA-256 sidecar and refuses to overwrite either file.
The export reduces identifiers but does not make timings or hardware metadata
anonymous; inspect it before sharing.

OpenCL remains experiment-only. The source-tree harness compares both resident
inputs and per-call uploads, with full host readback, and has a fresh-process
mode that includes runtime setup and compilation. On the P14s, mapped OpenCL
beat Vulkan when the inputs were already on the device; with uploads included,
NumPy beat both ([session notes](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-28-opencl-vs-vulkan.md)).
These synthetic SAXPY results
do not establish a real-workload advantage or a general OpenCL dispatch policy.

## Findings (measured, not assumed)

On the reference machine (Lenovo ThinkPad P14s Gen 1, Ryzen 7 PRO 4750U 8C/16T, Radeon Vega iGPU, Windows):

- **For RAM-resident element-wise chains, the iGPU loses.** A numba-parallel fused CPU kernel beats the Vulkan/wgpu path once transfer cost is separated from kernel cost — the GPU "advantage" seen in naive benchmarks disappears when inputs and outputs live in host memory.
- **Thread counts depend on the workload.** The 1D streaming chain favored 6 threads at ~8M elements; below 1,048,576 elements it defaults to serial JIT. For slope and filters no count beat 16 threads by 20% [across the board](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-30-cpu-thread-counts.md).
- **Repeated filters: keeping the work in cache decides.** Since 0.3.6 the CPU runs several passes per cache-sized tile and is [faster than the iGPU in every case compared](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-31-cpu-tiles-and-direct-writes.md). In 0.3.5, with 16 passes of a 3×3 box on 4096×4096 and 8192×8192 grids, the iGPU was [about twice as fast](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-30-igpu-shared-memory-filters.md); before 0.3.5 the CPU won [every case compared](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-29-filters-cpu-vs-igpu.md).
- **Creating the output grid can cost more than the computation.** Reusing it with `out=` made single slope and filter calls [about 2 to 5 times faster](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-30-slope-vectorized-arctangent.md) (since 0.3.5).
- **One-time JIT startup is a real cost:** about 1.2 s per process for the Numba runtime.

**These are measurements on one machine, not universal thresholds.** The repository includes raw JSON sessions, a SHA256 catalog and the decision log.

## Development from a checkout (PowerShell)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[jit,vulkan,tune,monitor,compare,dev]"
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

`fused_stencil` sums weighted samples at integer **(row, column)** offsets.
Out-of-bounds samples use the
nearest edge. Inputs are converted to contiguous FP32. Like `fused_slope`,
it reads the `stencil_2d` policy unless you pass `threads=`. This is a
starting point calibrated on slope, not a measured optimum for every filter.

```python
import numpy as np
from vega_compute import fused_slope, fused_stencil

grid = np.random.default_rng(42).random((512, 512), dtype=np.float32)
offsets = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
smooth = fused_stencil(grid, offsets, np.full(9, 1 / 9, dtype=np.float32))
slope = fused_slope(smooth, 10.0)
```

For repeated calls on grids of the same size, pass `out=` to `fused_slope`,
`fused_stencil` or `stencil` (since 0.3.5): the result is written there and the
same array is returned, which avoids creating a grid each time. Since 0.3.7,
without `out=`, the last two freed results between 512 KiB and 64 MiB are kept
and [used again](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-31-recycled-output-memory.md): at most 128 MiB, never memory still in use.
`vega_compute.recycled.clear()` gives it back.

```python
import numpy as np
from vega_compute import fused_slope

grids = np.random.default_rng(42).random((3, 512, 512), dtype=np.float32)
out = np.empty((512, 512), dtype=np.float32)
steepest = [float(fused_slope(grid, 10.0, out=out).max()) for grid in grids]
```

`out` must be a writable, contiguous FP32 array with the input's shape, sharing no
memory with it; anything else raises `ValueError`. Each call overwrites it.

Slope is a nonlinear stencil with one-sided boundary differences, not a
weighted sum. It shares thread selection and restoration with the linear
kernel. The 2D diagnostic measures a **3×3 box average**, not slope.
Each repetition starts from the same grid.
`gpu_resident` excludes the initial upload and reads back once;
`gpu_roundtrip` includes upload and readback at every step. Both are synchronized
host times, not shader timestamps. `crossover` and `roundtrip_crossover`
report the first **tested** depth at which the median beats each CPU reference,
or `null` if there is none. The shader supports up to 16 taps.

### Repeated filters

```python
import numpy as np
from vega_compute import stencil

grid = np.random.default_rng(42).random((512, 512), dtype=np.float32)
offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
weights = np.full(9, 1 / 9, dtype=np.float32)
cpu = stencil(grid, offsets, weights, steps=8, backend="cpu")
gpu = stencil(grid, offsets, weights, steps=8, backend="vulkan")
np.testing.assert_allclose(gpu, cpu, rtol=1e-5, atol=1e-6)
```

`backend="auto"` uses the compiled CPU if Numba is installed, otherwise
NumPy. It picks Vulkan only for a workload you confirmed with `tune-profile`,
and never guesses a GPU threshold. `numpy` forces the reference;
`cpu` requires `jit` and supports `threads=`. `fused_stencil(..., steps=8)`
uses the same CPU implementation, sets the thread mask once and never modifies
the input. Up to 16 passes of a 3×3 filter need one output grid, more need two.
`vulkan` requires the Vulkan extra and supports up to 16 taps. It uploads
the input grid once, dispatches all passes in sequence and reads back once.
Since 0.3.5, filters with offsets up to 2 cells advance four steps per dispatch,
and the cached workspace holds four grids of device memory instead of two.
A Vulkan call right after CPU kernels can be several times slower, because idle
CPU threads keep running for a moment: [measurements and options](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-31-waiting-cpu-threads-slow-the-igpu.md).
The last device workspace is cached by shape and filter with serialized access.
Explicit backends do not silently fall back. Import the callable with
`from vega_compute import stencil`; import helper functions directly from
`vega_compute.stencil`, not as attributes of the top-level callable.

`python -m vega_compute.stencil_gpu` rotates five runners (`--reps` a
multiple of five, default 15). `gpu_upload_once` and `upload_once_crossover`
start from a host grid, like a call to `stencil`. `gpu_resident` excludes the
upload; `gpu_roundtrip` includes Python submission and full readback per pass.

### Compare with established libraries

```sh
python -m pip install -e ".[jit,compare]"
python -m vega_compute.compare --side 512 --steps 4 --reps 6 --output profiles/compare.json
```

Add `--vulkan` with the Vulkan extra to include the public GPU call. The
normalized 3×3 box includes SciPy `uniform_filter` and OpenCV `blur`. Both
the box and an asymmetric weighted filter include `ndimage.correlate` and
`filter2D` (correlation, not kernel reversal). Inputs and outputs are FP32
with replicated edges. The slope control uses `numpy.gradient` with one-sided
edges, once. All runners are checked against the entire reference grid.
Repetitions round up to complete rotations. The comparison temporarily
sets OpenCV's process-wide thread count and restores it; use an isolated
process. The `compare` extra uses headless OpenCV; avoid installing multiple
OpenCV distributions in one environment.

## Block bootstrap

Resamples a time series in blocks, to keep neighbouring values together. Needs
`jit`; since 0.3.6.

```python
import numpy as np
from vega_compute import bootstrap_indices

rng = np.random.default_rng(0)
series = rng.normal(size=2520)
index = bootstrap_indices(len(series), 126, 10_000, mean_block=20, rng=rng)
paths = series[index]  # 10,000 resampled paths of 126 values
```

Block lengths are geometric (stationary bootstrap, Politis and Romano, 1994) and
wrap around the end. The indices are those of the plain NumPy loop with the same
generator, [about 40 times faster](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-31-cpu-and-igpu-together.md). Python's global lock is released: run
other work meanwhile, or several calls in threads, each with its own generator.

## Criteria and Limits

- `backend="cpu"` uses NumPy. `backend="vulkan"` requires two contiguous FP32 square matrices in C order, with a side that is a multiple of 128 between 128 and 4096. The `tile` parameter accepts 4 or 8. Explicit errors in forced mode.
- `backend="auto"` uses only measurements of the same size and the same number of steps. When no compatible measurements exist or the GPU errors, it falls back to the CPU. FP32 operations may differ by rounding.
- Profile in `%LOCALAPPDATA%\vega-compute\matmul.json`. Sessions update the measured combinations and keep the others as long as machine, device, driver, and NumPy and wgpu versions are unchanged. Use `--output` and `profile=` to separate AC-power or environment profiles. Avoid simultaneous calibrations.
- Median of nine measurements after a warm-up rep. The order of the three candidates is rotated. Upload, execution, and the final copy into NumPy are included. Cold start, profile selection, and numerical verification are excluded. The GPU must reduce the median by more than 10% and beat the CPU in at least 75% of the paired reps. If a previous measurement exists for the same shape, the choice is recomputed on its samples. On disagreement the CPU is used until the next calibration. For the first measurement the rep check alone is enough. These are performance heuristics, to be verified on real workloads. Maximum allowed relative error on the Frobenius norm is 1e-5 on synthetic data. No bit-for-bit identity guarantee.
- The GPU buffers are shared and the calls are serialized. Intermediate results stay on the device. The WGSL generator in `kernel.py` derives from the local benchmark kernel `matmul_kernel.py`. Workgroups have 16×16 threads and each submission processes up to 512 rows.
- To repeat the static inventory run `.venv\Scripts\python.exe benchmarks\inventory.py <target-directory>`. It counts tracked Python files containing recognized imports, with exclusions for tests and dependencies. It does not execute project code.

See [measurements and plan](https://github.com/hedoluna/vega-compute/blob/main/docs/history/plan-and-increment-history.md). The SHA256 catalog of the data and the session log are in [docs/index-and-checksums.md](https://github.com/hedoluna/vega-compute/blob/main/docs/index-and-checksums.md).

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

The example is `analyze_river`, a function in a private project of the author:
a statistical geological search over terrain elevation models. The commands
below need that source code; the recorded results are in `benchmarks/`.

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
import numpy as np
from vega_compute import fused_slope
from vega_compute.slope import resolve_threads

dem = np.random.default_rng(42).random((512, 512), dtype=np.float32)
cell_size = 10.0
slope = fused_slope(dem, cell_size)  # 16 threads by default
slope = fused_slope(dem, cell_size, threads=8)
resolve_threads(None)  # calibrated policy file when present, else 16
```

The policy is separate from the computation: without an explicit count,
`resolve_threads` reads the calibrated policy file when present
(`python -m vega_compute.calibrate` writes it; 16 otherwise) and clamps to the
limit; `fused_slope` allocates the output unless you pass `out=`, and restores
the Numba mask even on error.
Numba comes with the `jit` extra and is imported only in the paths that use the
module. The first call in a process pays the layer startup (≈1.2 s); the
compiled code is cached on disk.

The 1D chain ships the same contract as `fused_chain`: below ~1M elements the
compiled serial kernel runs automatically (it wins there), above it the
calibrated `chain_1d` policy applies.

```python
import numpy as np
from vega_compute import fused_chain

x = np.random.default_rng(42).random(4096, dtype=np.float32)
y = np.ones_like(x)
out = fused_chain(x, y, 6)  # auto: confirmed profile, else serial below 1M
out = fused_chain(x, y, 6, threads=8)  # explicit count, strict validation
```

## Tests, coverage and mutation checks

Install the complete test environment, then run the checks that need no GPU:

```sh
python -m pip install -e ".[jit,vulkan,tune,monitor,compare,dev]"
python -m pytest -q -m "not gpu" --cov --cov-report=term-missing
python -m ruff check
python -m ruff format --check
python -m pyright --pythonpath .venv/Scripts/python.exe
```

Use `.venv/bin/python` as the Pyright `--pythonpath` value on POSIX systems.
Run without `-m "not gpu"` on a machine with the required adapters to include
the hardware tests.

Coverage counts lines and branches in `vega_compute`. CI requires:

| CI job | GPU tests | Minimum | Measured on 2026-12-29 |
|---|---|---:|---:|
| Linux | on [lavapipe](https://docs.mesa3d.org/drivers/llvmpipe.html), a software Vulkan driver | 90% | 93% |
| Windows | excluded | 65% | 78% |

The library accepts only hardware adapters. For the Linux job,
`tests/software_gpu/sitecustomize.py` makes a software one acceptable when that
directory is on `PYTHONPATH`, which must be an absolute path because some tests
start Python in other directories. Lavapipe checks that shaders return correct
results. It says nothing about speed or about the AMD driver, so verify GPU
changes on hardware as well.

[Parrot](https://github.com/ghassan-gaidi/parrot) can audit test changes and
mutation-test the changed production lines:

```sh
parrot check --static-only
parrot diff HEAD --dry-run --max-mutants 10
parrot diff HEAD --max-mutants 3
```

Use Parrot v1.2.1 or newer: earlier releases could write through hard-linked
test files. On Windows, make sure Parrot's `python3` runner resolves to the
project test environment. Mutation survivors need review; equivalent mutants
and intentionally unsupported cases are not automatically test defects.

## Changes by version

### 0.3.7: memory of freed results used again

- Slope, filters and chains reuse the memory of freed results:
  [1.7 to 5 times faster](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-31-recycled-output-memory.md) on Windows for slope and
  one-pass filters from 512×512 to 4096×4096. Results no longer own their data,
  so `ndarray.resize` in place is refused.

### 0.3.6: CPU filters in cache tiles, direct writes, block bootstrap

- `bootstrap_indices`: compiled block bootstrap, same draws as the NumPy loop.
- Repeated CPU filters run in cache-sized tiles, with identical results:
  [2.6 to 4.3 times faster](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-31-cpu-tiles-and-direct-writes.md) for 3×3 filters from 2048×2048.
  The first call after installing compiles for about 5 s.
- Slope, chain and filters write outputs of 8 MiB or more directly to memory.
- Fixed: `fused_slope` was compiled again in every new Python process.
- Profiles saved by `tune-profile` no longer apply, because the CPU side has
  changed: run it again to confirm a Vulkan choice.

### 0.3.5: faster slope, reusable output, tiled GPU filters

- `fused_slope`, `fused_stencil` and `stencil` accept `out=`, a grid to reuse.
- `fused_slope` computes the arctangent with a vectorizable polynomial, within
  2 ULP. Complete calls are 1.16 to 1.45 times faster than in 0.3.4; results can
  differ in the last FP32 digits
  ([measurements](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-30-slope-vectorized-arctangent.md)).
- `stencil(..., backend="vulkan")` advances four steps per dispatch for filters
  with offsets up to 2 cells and copies through mapped buffers. It keeps four
  grids of device memory instead of two
  ([measurements](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-30-igpu-shared-memory-filters.md)).
- If you confirmed a slope or stencil profile with `tune-profile`, search it again.

### 0.3.4: documentation and examples

The package code is the same as 0.3.3. The README was shortened, the details
moved to this page, and runnable scripts were added in `examples/`, which the
source archive now includes.

### 0.3.3: faster slope

`fused_slope` is 1.2 to 1.5 times faster than in 0.3.2 on the P14s
between 512² and 4096²
([measurements](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-29-slope-kernel-speedup.md)).
Results can differ from 0.3.2 in the last FP32 digits. If you confirmed a slope
profile with `tune-profile`, search it again.

### 0.3.2: faster CPU filters

The compiled CPU kernel behind `fused_stencil` and `stencil(..., backend="cpu")`
was rewritten so the compiler can vectorize it. Results are bit-identical. On my
laptop it ran a 3×3 box filter 3 to 7 times faster than before
([numbers and limits](https://github.com/hedoluna/vega-compute/blob/main/docs/experiments/2026-12-29-filters-cpu-vs-igpu.md)).
If you confirmed a stencil profile with `tune-profile`, search it again: it was
measured against the old kernel.

### 0.3.1: security fix

On Windows, 0.2.0 and 0.3.0 could run a `powershell.exe` found in the current
folder when reading sensors (`--sensors lhm`, and in 0.3.0 also `doctor` and
`report`). Upgrade with `python -m pip install --upgrade vega-compute`.
Details are in the [release record](https://github.com/hedoluna/vega-compute/blob/main/docs/releases/2026-12-29-release-0.3.1.md).

### 0.3.0: doctor and report

Added `doctor`, `report`, the `benchmark` API and repeated filters; see
[Doctor and report](#doctor-and-report).
