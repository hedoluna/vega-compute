# Vega Compute on the P14s

**Release checkpoint, 2026-12-29:** [0.3.3 on PyPI](https://pypi.org/project/vega-compute/0.3.3/),
with the faster slope kernel, was published and checked in a clean
environment. Start with the
[0.3.3 record](docs/sessioni/2026-12-29-release-0.3.3.md); the
[0.3.2 record](docs/sessioni/2026-12-29-release-0.3.2.md), the
[0.3.1 record](docs/sessioni/2026-12-29-release-0.3.1.md), the
[0.3.0 record](docs/sessioni/2026-12-28-release-0.3.0.md) and the
[0.2.0 record](docs/sessioni/2026-12-28-release-0.2.0.md) keep the earlier
decisions. References to publication as a pending decision are historical.

After the release, test coverage rose from 83% to 93% on this machine and CI
began running the GPU tests on a software Vulkan driver
([record](docs/sessioni/2026-12-29-test-coverage.md)).

The slope kernel is now 1.2 to 1.5 times faster than in 0.3.2
([record](docs/sessioni/2026-12-29-slope-kernel.md)), released in 0.3.3.

## Proposed Decision

Optimize the total time of the recurring workloads across the local projects. Start from two linked measurements. The first locates where time is lost on the P14s. The second measures how much that cost weighs on a real OCR page. Keep NumPy as the numerical reference and RapidOCR with DirectML as the application reference. Use Vulkan for the experiments and evaluate OpenCL with a contained trial.

The priority of each intervention depends on the minutes saved per week. Estimate the value by multiplying the job frequency by the difference in total time observed on each batch. The usage frequencies are still to be collected.

## Available Evidence

- [Second calibration](benchmarks/p14s-stability.json) with nine warm reps. For six 2048 products the CPU median is 228.51 ms against 170.67 ms on Vulkan with tile 8. The saving is 25.3%. For a single 2048 product the CPU takes 36.49 ms against 43.96 ms. The number of reuses changes the choice.
- On the single 4096 product Vulkan wins 9 reps out of 9, but the margin is barely 10.4%. Repeat cold and under load before extending the choice to other environments.
- The local check with clinfo detects an OpenCL 2.1 platform and an OpenCL 2.0 gfx90c device, 7 compute units, 32 KiB of local memory, at most 256 items per group, and a preferred multiple of 64. Compiler available. The declared unified memory does not guarantee the absence of copies.
- On Vulkan, wgpu allows creating a device with timestamp-query and shader-f16. The library's ordinary device does not enable these options. The declared limits are 32 KiB of shared memory and 1024 invocations per group. Declared limits do not measure the actual occupancy.
- The inventory finds 36 Python files importing the external OCR application inside one private project and 26 importing cv2 inside another. The times of the actual jobs still need to be measured. Always exclude the confirmation pages h001–h020 and keep private images, text, and paths out of the repository.

## Options and Selection Criteria

The estimates indicate working days for a prototype on the P14s, excluding rollout into the applications. The alternatives overlap and the estimates must not be summed.

| Option | Estimated cost | Benefit to verify | Risk and condition for proceeding |
|---|---:|---|---|
| Vulkan and CPU profiling | 0.5–1 d | Attribute costs to submission, computation, copies, and waits | If the GPU timers are unusable, keep synchronized host timings |
| OCR profiling, DirectML and CPU | 1 d | Identify the dominant phase on real data | Use development pages with comparable results |
| Buffer reuse and batched submissions | 1–2 d | Reduce synchronizations and passes through RAM | Keep submissions short on Windows and a measured memory limit |
| OpenCL versus Vulkan | 1–2 d | Verify the mapping cost and the access to shared memory | Stop at the prototype if the advantage disappears when reading the full result |
| OpenCV on CPU and fused Vulkan kernels | 2–3 d | Reduce passes over large images | Proceed only if preprocessing weighs on the total time and the result stays equivalent |
| New WGSL kernels and FP16 | 2–4 d | Increase the useful work per submission and reduce the required bandwidth | FP16 only explicit, with tolerances defined by the project. Keep FP64 where required |
| ROCm on native Linux | To be estimated separately | Verify an alternative path for workloads incompatible with Windows | Requires a separate environment and an application case that justifies the platform change |

## First Work Cycle

### 1. Separate the Costs on the Device

- Reuse submit_overhead.py and tune_matmul.py from the earlier GPU benchmark work. The old synchronization reads only 4 bytes. Add a separate measurement that returns the whole result to NumPy.
- Compare SAXPY on vectors from 256 to 8 million elements and FP32 products with side 512, 1024, and 2048. Use 4096 as a final control. Compare 1, 2, 4, and 6 reuses with resident data and with transfers at every step.
- Record separately process startup, device creation, compilation, allocation, upload, submission, GPU duration, and the final read. Time the complete public call as well. Avoid summing overlapping intervals.
- Produce a repeatable script and a JSON with raw samples. Present, for each size, the first measured number of reuses that makes the GPU worthwhile. Leave unmeasured shapes on the CPU.

### 2. Verify the Weight in the Application

- Select at least 12 development pages, spread across clean prints, degraded scans, and dense pages. If the sample is smaller, classify the result as exploratory.
- Measure rendering, preprocessing, detection, orientation, recognition, and postprocessing. Compare CPU and DirectML in the same environment, keeping model, DPI, and page order fixed. Separate cache reads from real inferences.
- Record time per page, pages per minute, peak memory, and text differences. For purely executional changes require identical text. For precision or model changes measure CER on reliable transcriptions and submit the differences to review.
- Estimate the ceiling of the benefit before writing code. If preprocessing takes 10% of the total, halving its time saves 5% on the batch. In that case prioritize recognition if it dominates the profile.
- For a second case choose a frequently executed NumPy or SciPy function. Detect shapes, dtype, reuse, frequency, and total time. Exclude silent precision conversions.

### 3. Choose a Single Prototype Based on the Results

| Observed result | Next experiment |
|---|---|
| Transfers and reads dominate | Compare resident Vulkan buffers and mapped OpenCL buffers on the same SAXPY |
| Submissions dominate | Batch the dispatches keeping the computation unchanged and verify latency and stability |
| The matrix kernel dominates | Compare 64, 128, and 256 threads with compatible generators. The current generator assumes 16×16 and must be adapted before changing the workgroup |
| OCR recognition dominates | Profile batching and ONNX operators. Review the earlier strategy notes before repeating already unfavorable trials |
| I/O or CPU work dominates | Optimize reads, reuse, and CPU parallelism before introducing another backend |

### 4. Validate and Integrate

1. Repeat the comparison in two independent sessions. Record driver, libraries, BLAS threads, power source, concurrent load, and temperature when available. Separate AC power and battery with distinct profiles.
2. Measure at least nine paired warm reps with alternating order. On a final candidate collect at least 30 observations to evaluate the tail of the distribution and three cold starts in distinct processes.
3. For matmul keep the existing criterion of median reduction above 10%, wins in at least 75% of the reps, and agreement with the previous session when present. The synthetic relative-error threshold of 1e-5 does not replace domain checks.
4. For the first application pilot require at least 10% of total time saved in both sessions, with p95 within 5% regression and unchanged quality. These are provisional project thresholds. If the advantage is limited to long batches, enable only that case.
5. Introduce the integration in a single caller with an explicit option, a CPU comparison, and the ability to disable it. Before widening the release measure errors, memory, and time on an independent batch.

## History

## Measurements of December 27, 2026

Radeon Vega 7, PCI 1002:1636, Vulkan via wgpu 0.33.0. Median times in ms from the latest calibration on synthetic data. The [log](benchmarks/p14s-2026-12-27.json) reports the individual samples, the numerical errors, and the driver. The machine name has been removed.

| Side | Products | NumPy | Vulkan tile 4 | Vulkan tile 8 | Choice |
|---:|---:|---:|---:|---:|---|
|128|1|0.29|1.47|1.73|CPU|
|512|1|2.10|7.71|7.06|CPU|
|1024|1|10.47|26.37|14.70|CPU|
|2048|1|72.10|117.59|90.05|CPU|
|4096|1|558.96|545.30|405.96|GPU|
|512|6|9.89|12.16|8.94|CPU|
|1024|6|55.99|56.93|38.32|GPU|
|2048|6|458.08|344.38|277.91|GPU|

The variability is significant. In a previous session with six 1024 products the CPU won with 111 ms against 168 ms. At 2048 the GPU won in both sessions (639 against 865 ms in the first). Before adopting the profile in real applications, measure under controlled load, with power and temperature recorded. Repeat cold as well.

## Selector Cost and Stability

On the P14s the profile read for 128×128 cost 181 µs before the cache and about 15–16 µs after. For the same product the full automatic path went from 377 to 122–134 µs. The direct CPU also varied from 107 to 86–90 µs. Synthetic warm measurements with the method of `benchmarks/dispatch.py`.

The calibration now checks the wins in the paired reps and the agreement between two consecutive sessions. To understand the effect on real work, the next measurement must include the cold latencies and the cost of moving from one size to the next.

## First Consolidated Increment — FP32 SAXPY

Two distinct processes, 12 reps each after warm-up. Medians in ms with results A / B. Samples [A](benchmarks/saxpy-p14s-a.json) and [B](benchmarks/saxpy-p14s-b.json).

| Elements | NumPy | Full Vulkan | Resident inputs and full read | GPU passes only |
|---:|---:|---:|---:|---:|
|256|0.006 / 0.005|0.882 / 0.808|0.821 / 0.679|0.009 / 0.015|
|65,536|0.036 / 0.042|1.108 / 1.153|0.830 / 0.872|0.020 / 0.020|
|1,048,576|2.531 / 2.149|8.762 / 7.931|5.609 / 5.215|1.100 / 0.354|
|8,388,608|16.451 / 15.708|43.795 / 38.844|24.630 / 23.887|2.975 / 4.203|

For isolated SAXPY with the result in RAM, keep NumPy. The separate timers indicate where to dig deeper, but do not distinguish the read cost from synchronization and host copies. No change to the selector. Power and temperature not recorded, cold start excluded. These are exploratory measurements on the P14s.

Next test to write: a chain of 1, 2, 4, and 6 updates with a real dependency on the previous result. Compare CPU, a read after every step, and two alternating buffers with a single final read. Also verify step-count parity and the full result. Only then decide whether to try OpenCL. OCR profiling and the separation of transfer costs remain open.

Resumption-point check: 23 tests passed including the Vulkan tests. Ruff and Pyright clean. Working method in [AGENTS.md](AGENTS.md). References consulted for [TDD](https://martinfowler.com/bliki/TestDrivenDevelopment.html) and [WebGPU timing](https://webgpufundamentals.org/webgpu/lessons/webgpu-timing.html).

## Second Increment — Dependent Chains

Sessions [A](benchmarks/chain-p14s-a.json) and [B](benchmarks/chain-p14s-b.json) compare four paths over three sizes and 1, 2, 4, and 6 steps. For each combination 12 measured reps were run after warm-up. The CPU medians are lower than the Vulkan ones in every combination of both sessions.

| Six steps, ms A / B | CPU | Intermediate round trips | Separate submissions | One submission |
|---|---:|---:|---:|---:|
|65,536|0.113 / 0.136|5.933 / 4.789|1.970 / 1.530|1.105 / 0.920|
|1,048,576|5.675 / 7.619|38.992 / 57.113|9.936 / 14.698|8.978 / 14.796|
|8,388,608|47.335 / 56.739|266.233 / 296.486|74.571 / 91.671|66.615 / 88.547|

The main advantage among the GPU variants comes from data reuse. On 8,388,608 elements, removing the intermediate copies with separate submissions reduces the time by 72% and 69%. Batching the submissions reduces the time further by about 11% and 3%. The comparison includes the saving on the repeated loading of y and on the synchronizations. The CPU uses a single working vector and therefore has a different comparison basis from the first diagnostic.

Development checks in chronological order. Initial baseline of 23 tests, import failure of the new chain, 29 tests passed. The CLI test then caught the missing report. After the implementation all 30 tests passed, with checks of the results, of the unchanged inputs, and of the number of logical submissions. Ruff, Pyright, and pip check clean.

Technical references consulted for [WebGPU buffer usage scopes](https://gpuweb.github.io/gpuweb/#resource-usages) and [reusing NumPy outputs](https://numpy.org/doc/stable/reference/ufuncs.html).

### Checking the Long Chains

The [exploratory sample](benchmarks/chain-long-p14s.json) of four reps suggested an advantage at 12 and 16 steps. The [confirmation](benchmarks/chain-long-confirm-p14s.json) ran in another process with 12 reps. The table reports only the confirmation.

| Elements | Steps | CPU ms | One Vulkan submission ms | Saving | GPU wins |
|---|---:|---:|---:|---:|---:|
|1,048,576|12|12.654|10.442|17.5%|10/12|
|1,048,576|16|17.037|11.812|30.7%|12/12|
|8,388,608|12|105.352|75.834|28.0%|12/12|
|8,388,608|16|137.356|88.637|35.5%|11/12|

The first favorable case observed is at 12 steps for these two shapes. Measurements between 7 and 11 steps are missing. Temperature, power, and concurrent load were not recorded. No extension of the selector to the synthetic chains. Before introducing a new backend, measure write and read separately and compare a fused kernel against the batched submissions. Keep the FP32 operation order unchanged and include a real application case.

## Third Increment — Isolated Transfers

Two sessions of 12 reps on Vulkan, [A](benchmarks/transfers-p14s-a.json) and [B](benchmarks/transfers-p14s-b.json). For 32 MiB the median times in ms are as follows.

| Path | A | B |
|---|---:|---:|
| Empty submission and wait | 0.475 | 0.503 |
| Write with submission and wait | 12.223 | 12.829 |
| Synchronized wgpu read | 13.487 | 13.452 |
| Explicit NumPy copy | 5.773 | 5.530 |
| Round trip measured directly | 31.949 | 31.303 |

The full path synchronizes at the read. Do not sum the medians of the isolated runs and do not subtract the cost of the empty submission. The measurements also reflect the allocations and the copies of the Python library. The cost of the final copy justifies an experimental check of a NumPy view over the result returned by wgpu. Preserve the semantics of the public results during the comparison.

Checkpoint with 39 tests passed, Ruff and Pyright without errors. The tests verify call order, warm-up exclusion, final bytes, truncations, stale data, and a real Vulkan read. Reference for submission and wait in the [wgpu queue documentation](https://docs.rs/wgpu/latest/wgpu/struct.Queue.html).

### Experiment on the Second Host Copy

Paired comparison in two processes of 30 reps, alternating order. Reports [A](benchmarks/readback-p14s-a.json) and [B](benchmarks/readback-p14s-b.json). Medians for a vector submitted and read back in full. These times are comparable within each session.

| Size | Copy ms A / B | View ms A / B | View wins A / B |
|---|---:|---:|---:|
|1 KiB|0.498 / 0.559|0.494 / 0.523|16 / 16|
|256 KiB|0.675 / 0.719|0.642 / 0.717|20 / 17|
|4 MiB|4.416 / 4.504|3.151 / 3.391|25 / 27|
|32 MiB|28.030 / 26.438|20.926 / 19.853|30 / 30|

At 32 MiB the p95 goes from 33.41 to 25.39 ms in session A and from 33.58 to 24.41 ms in B. On small vectors the saving is inconsistent. The 44 automated tests include the view surviving a second read and the destruction of the GPU buffer, the independence of the results, and writability. Ruff, Pyright, and pip check clean.

Decision: keep the current behavior of the public APIs. A view has OWNDATA false and does not support all the resizing operations of an owning copy. Compare it in the full SAXPY diagnostic before introducing an explicit option. For each application verify cold performance, load, temperature, and data-ownership constraints. These data concern the isolated transfer, without kernels and without thermal measurements.

## Fourth Increment — Fusing the SAXPY Recurrence

Two sessions [A](benchmarks/fusion-p14s-a.json) and [B](benchmarks/fusion-p14s-b.json), 10 measured reps per shape after warm-up. The recurrence applies 1.25 × value + y in the same order as the reference, without a closed formula. The fused kernel keeps a local variable per element. The physical placement of the values in the registers was not measured.

| Elements | Steps | CPU ms A / B | Fusion with view ms A / B | GPU wins out of 20 |
|---|---:|---:|---:|---:|
|1,048,576|1|1.53 / 1.54|5.98 / 7.21|0|
|1,048,576|6|5.36 / 5.59|6.27 / 6.80|4|
|1,048,576|12|10.19 / 10.36|5.69 / 6.58|19|
|1,048,576|16|13.56 / 13.57|7.16 / 7.14|20|
|8,388,608|1|11.10 / 11.08|29.88 / 29.20|0|
|8,388,608|6|47.03 / 45.37|40.74 / 30.30|20|
|8,388,608|12|91.17 / 88.87|30.11 / 31.91|20|
|8,388,608|16|114.55 / 113.10|32.97 / 30.32|20|

For 8,388,608 elements and 16 steps, at equal final copy, fusion reduces the median from 81.40 to 39.21 ms in A and from 79.63 to 37.41 ms in B. Switching to the view after fusion saves a further 6.24 and 7.09 ms. The data do not demonstrate a gain on a single step. The comparison CPU uses NumPy with a reused buffer and two vector operations per step. A compiled and fused CPU kernel is still to be compared.

Both sessions have a maximum observed absolute error of zero. Keep the numerical check on every run. References consulted for the [WGSL floating-point evaluation rules](https://www.w3.org/TR/WGSL/#floating-point-evaluation) and the [view over the NumPy buffer](https://numpy.org/doc/stable/reference/generated/numpy.frombuffer.html).

### Confirmation and Resumption Point

[Third session](benchmarks/fusion-p14s-confirm.json), 30 reps for 8,388,608 elements. Median and p95 in milliseconds.

| Steps | CPU | Batched with copy | Batched with view | Fused with copy | Fused with view |
|---|---:|---:|---:|---:|---:|
|6|45.17 / 48.36|50.76 / 71.12|42.96 / 70.30|34.46 / 46.93|27.24 / 39.15|
|16|117.32 / 134.65|133.42 / 152.18|118.42 / 147.15|58.88 / 60.94|51.92 / 58.65|

At six and sixteen steps fusion with view won 30 and 30 reps respectively, with maximum observed absolute error of zero. The time at 16 steps is noticeably higher than in the first two sessions. Temperature and power were not recorded. The warm measurements describe this synthetic recurrence and do not authorize a general threshold.

Checks completed. From 44 to 56 tests after the kernel, then 58 after the CLI. Included cancellation cases, partial groups, parity, ownership, and array independence. Pyright, Ruff, and pip check clean. No change to the active profile. Next recommended comparison with a fused CPU, then profiling of a real pipeline before evaluating an integration.

## Fifth Increment — Fused CPU versus Fused Vulkan

Decision for SAXPY with inputs and result in RAM: for repeated batches on the P14s prefer the parallel compiled CPU kernel. The previous advantage of Vulkan over NumPy depends on the comparison basis. CPU fusion avoids the memory passes between operations and requires no Vulkan transfers. This result does not evaluate matrices, OCR, or chains with inputs already resident on the GPU.

Optional implementation Numba 0.68.1, llvmlite 0.50.0, NumPy 2.5.5, OpenMP configured with 8 threads on the Ryzen 7 PRO 4750U. The serial and the parallel kernel run the same recurrence as the Vulkan kernel with specialization of the number of steps. The measurements include the CPU output allocation. The warm-up excludes the first compilation. References for [prange and fastmath](https://numba.readthedocs.io/en/stable/user/performance-tips.html) and [threading configuration](https://numba.readthedocs.io/en/stable/user/threading-layer.html).

Sessions [A](benchmarks/cpu-fused-p14s-a.json) and [B](benchmarks/cpu-fused-p14s-b.json) have 10 reps, with candidate order, steps, and sizes inverted between sessions. In all six shapes per session the parallel code beat Vulkan with view in every rep. At 8,388,608 elements and 16 steps the parallel medians are 6.391 and 6.606 ms against 56.852 and 55.701 ms for Vulkan with view.

[Confirmation](benchmarks/cpu-fused-p14s-confirm.json) on 8,388,608 elements, 30 reps. Median and p95 in milliseconds.

| Steps | NumPy | Serial JIT | Parallel JIT | Vulkan copy | Vulkan view |
|---|---:|---:|---:|---:|---:|
|6|47.388 / 54.162|9.087 / 12.699|5.750 / 7.317|40.613 / 47.781|31.900 / 43.315|
|16|117.306 / 142.551|12.759 / 14.843|6.976 / 9.258|46.009 / 64.441|35.224 / 57.173|

The parallel path won all the 60 comparisons of the confirmation against every other path. Maximum observed error zero in the three sessions. Thermal load, power, or affinity were not checked. No change to the automatic selection. Before adopting JIT in an application, measure cold latency and the number of reuses to amortize the startup. For the next GPU choice, profile a real pipeline with consecutive operations that keep data resident.

TDD checks. From 58 to 73 tests with the kernel, then 74 with the paired comparison. Included lazy imports, validation before compiled access, numerical cancellation, and exact FP32 comparison on trial inputs. Pyright, Ruff, and pip check clean.

## Sixth Increment — Thread Sweep and JIT Cache (December 27, 2026)

Added `threads.py` to compare NumPy, serial JIT, and `prange` with 1, 2, 4, 6, 8, 12, and 16 threads. The mask change is outside the timer and is restored with `finally`. Balanced measurements, repeatable in reverse order and without Vulkan.

Initial A/B sessions. On 8,388,608 elements, six steps, the best time shifts between 4 threads (6.09 ms) and 16 (6.92 ms), but eight threads is close (6.25 and 7.44 ms). At 16 steps 8 threads is best in A (12.19 ms) and 12 in B (7.55 ms), with large frequency differences between sessions. For 1,048,576 elements 2–4 threads often suffice. Do not fix a universal value.

Additional runs in processes with fixed threads. Warm medians. With 8 threads, 8,388,608 elements: six steps 5.43 ms, sixteen steps 6.10 ms. With 12 threads 5.47 and 5.83 ms. With 4 threads 6.08 and 7.30 ms. Eight is a good provisional local reference for six steps. Twelve may pay off for sixteen. Collect more reps and record power and load before turning this into a policy.

Numba on-disk cache enabled only on request. The kernel explicitly captures `range` or `prange` in the closure to separate the serial/parallel keys. Tests in two processes verify an initial miss and a later hit for both forms. The Numba documentation warns that caching depends on the function and its signature and that global values may fail to invalidate the code. The parameter is closed over in the specialized function.

TDD tests. Sweep: 9 tests, thread restoration even on exception and hooks outside the timer. Cross-process cache: one test. Break-even: the case first < base but hot >= base was caught by a test and fixed. The startup measurement uses separate processes for disabled cache, population, and reuse. Three runs on 8,388,608 elements and 16 steps: first JIT call 1.09–1.30 s with cache disabled/populated and 0.77–1.09 s from cache. Estimated break-even 7–12 calls against warm NumPy. This estimate includes the first JIT invocation after inputs and reference are already prepared, but not the cost of starting Python or importing the modules. It is not the cold start of an application.

Sources: [Numba caching](https://numba.readthedocs.io/en/stable/developer/caching.html), [threading layer](https://numba.readthedocs.io/en/stable/user/threading-layer.html). Final full check (December 27, 2026, hardware): 92 tests passed including the Vulkan tests, no skips; Ruff check and format --check clean; Pyright 0 errors.

## Seventh Increment — Extended Reps, Session Monitor, and Optuna Search (December 27, 2026)

New tools. `vega_compute.threads` now records an `environment` block per session: AC line and battery percentage via GetSystemPowerStatus, aggregate CPU utilization via GetSystemTimes, and with `--sensors lhm` the LibreHardwareMonitor CPU sensor readings via WMI with the `--poll-secs` interval. New module `vega_compute.tune`: thread-count search with Optuna 5.1.0, TPESampler with seed, `tune` extra; each trial runs a warm-up and `reps` warm reps in a block and restores the Numba mask even on error. Checks: from 92 to 104 tests; Ruff check and format clean; Pyright 0 errors; pip check clean.

Sources consulted: [TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html), [GetSystemPowerStatus](https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-getsystempowerstatus), [GetSystemTimes](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemtimes).

### Declared Conditions

All the sessions ran on battery (AC line absent, 69% → 66%). The ACPI thermal zone exposes no readings and LibreHardwareMonitor was not running: package temperature and power remain without data (`source: none`); the `--sensors lhm` path was exercised and is ready for future sessions. Average CPU utilization of the monitor: sweep A 39% (max 64%), B 29% (42%), tune A 70% (92%), B 57% (92%). Exploratory sessions on battery; no change to the thread policy.

### Calibration at 27 Reps, Full Rotation

Medians in ms for 8,388,608 elements, sessions [A](benchmarks/threads-reps-p14s-a.json) and [B](benchmarks/threads-reps-p14s-b.json) with inverted order.

| Steps | Serial A/B | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
|6|8.84 / 8.83|7.01 / 8.07|5.92 / 7.80|6.44 / 7.15|6.58 / 7.21|6.80 / 7.23|7.38 / 6.86|
|16|12.59 / 12.57|8.90 / 9.07|6.87 / 8.50|6.81 / 7.65|6.83 / 7.34|7.24 / 7.91|7.49 / 8.01|

On 1,048,576 elements the best remain 1–6 threads and the compiled serial is competitive: at six steps the serial does 1.28/1.19 ms against a best parallel of 1.25/1.17 ms; at sixteen 2.33/1.70 ms against 1.35/1.46 ms. Maximum absolute error zero on all the shapes.

On 8,388,608 elements the best changes between sessions (A: 4 threads at six steps, 6 at sixteen; B: 16 and 8) and the absolute levels of B are 10–15% higher. No thread count wins in both sessions.

### Optuna Search, 30 Trials per Shape

Reports [A](benchmarks/threads-tune-p14s-a.json) (seed 42) and [B](benchmarks/threads-tune-p14s-b.json) (seed 7), 5 reps per trial, maximum error zero.

| Shape | Best A | Best B | Second in B |
|---|---|---|---|
|1048576 × 6|7 threads (0.63 ms)|7 (0.64)|6 (0.68)|
|1048576 × 16|6 (0.59)|5 (0.74)|10 (0.77)|
|8388608 × 6|16 (5.31)|7 (4.93)|10 (5.21)|
|8388608 × 16|12 (5.29)|8 (4.88)|12 (4.99)|

The TPE sampled 13–14 of the 16 values in 30 trials. On 8,388,608 elements the best changes between seeds (16 versus 7 at six steps, 12 versus 8 at sixteen), with the runners-up within 4%.

### Comparing the Methods

On the same 8,388,608 × 16 shape of session A, at the same mask: t6 6.81 versus 6.69 ms, t8 6.83 versus 6.42, t12 7.24 versus 5.46, t16 7.49 versus 6.29. The consecutive blocks of the search measure a sustained regime up to 25% faster than the full rotation; the gap grows on the small shapes. The mechanism (active thread pool, sustained frequencies, resident cache) is a hypothesis to isolate, not a measurement. The two methods answer different questions and their medians must not be compared with each other.

Decision: no universal thread count. Provisional candidates for 8,388,608 elements: 4–8 threads with rotation, 7–12 with blocks; for 1,048,576 elements 1–6. Before adopting a policy: repeat with AC power connected, an active sensor, and two independent sessions per method, then isolate the mechanism of the gap between blocks and rotation.

### Confirmation on AC Power with Active Sensors (December 27, 2026)

AC power connected. LibreHardwareMonitor 0.9.6 (winget) started with elevation: the GUI does not publish the expected WMI namespace, so the readings go through the new helper `benchmarks/lhm_live.ps1`, which loads `LibreHardwareMonitorLib.dll` with the WinRing0 driver and writes a JSON snapshot every 2 seconds; `--sensors lhm --snapshot` reads it with a freshness check. Sensors used: "Core (Tctl/Tdie)" for temperature and "Package" for power. Checks: from 104 to 107 tests; Ruff, format, and Pyright clean.

Conditions: battery charging (76% → 78%). Average temperature 66 °C, maximum 75 °C; average package power 10.4–10.5 W, maximum 11 W. Stable levels between sessions: no sign of frequency reduction. Maximum absolute error zero.

Medians in ms for 8,388,608 elements at 27 reps with full rotation, [A](benchmarks/threads-ac-p14s-a.json) and [B](benchmarks/threads-ac-p14s-b.json) with inverted order.

| Steps | Serial A/B | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
|6|8.85 / 8.70|6.71 / 6.33|6.02 / 5.75|5.80 / 5.72|5.91 / 5.92|5.91 / 6.38|6.54 / 6.53|
|16|12.79 / 13.07|8.27 / 8.40|6.51 / 6.47|6.04 / 6.10|6.29 / 6.47|6.31 / 6.80|7.14 / 6.70|

On 8,388,608 elements the 6-thread parallel is the best in both sessions for both shapes, with the runner-up within 4%. On 1,048,576 elements the best are 1–4 threads at six steps (1.16/1.15 ms) and 4–6 at sixteen (1.53/1.46 ms), with the compiled serial close (1.18–2.93 ms).

Optuna search at 30 trials, [A](benchmarks/threads-tune-ac-p14s-a.json) (seed 42) and [B](benchmarks/threads-tune-ac-p14s-b.json) (seed 7): best 7/8 threads at six steps and 10/7 at sixteen for 8,388,608 elements, with the top four candidates within 5%; on 1,048,576 elements 7–8 threads in the block regime. The gap between consecutive blocks and rotation remains (best with blocks 5.0–5.4 ms against 5.7–6.1 ms with rotation) and confirms the two distinct readings of the regime.

Decision: provisional policy candidate of 6 threads for 8,388,608 elements and 1–4 for 1,048,576 elements, to be validated on a real application before adoption. The thermal and power conditions are now recorded in every report; the automatic matmul profile stays separate and unchanged.

### Validation on a Real Application: Slope Computation (December 27, 2026)

`benchmarks/validate_slope.py` measures `calculate_slope` from the external application (commit b9f49a0), the real chain `gradient → square → square → add → sqrt → arctan → degrees` on 2D DEMs. The function is extracted verbatim from the source via AST without executing the module imports (rasterio, shapely, and scipy stay outside the measurement venv); a fused Numba kernel replicates the same math in a single pass with finite differences identical to `np.gradient` (centered inside, one-sided first order at the borders). Deterministic synthetic DEMs (seed 42, elevations O(hundreds of meters), 10 m cell), 15 reps, one process per thread count with ascending order in [A](benchmarks/threads-app-p14s-a.json) and descending in [B](benchmarks/threads-app-p14s-b.json)…

Medians in ms of the full JIT application call (allocation included), sessions A/B; in parentheses the speedup against the real NumPy code of the same process.

| Shape (elements) | Serial | t6 | t8 | t12 | t16 | Best |
|---|---|---|---|---|---|---|
|1024² (1.05M)|12.81 / 12.87|4.14 / 3.26|3.31 / 3.45|**2.51 / 2.62** (8.1× / 8.5×)|3.24 / 3.16|12 threads|
|2048² (4.19M)|49.30 / 49.33|14.94 / 11.22|11.84 / 12.27|**9.78 / 9.20** (7.0× / 7.6×)|10.58 / 10.20|12 threads|
|4096² (16.78M)|201.96 / 194.59|50.93 / 52.16|45.43 / 45.82|35.04 / 34.30|**32.92 / 28.85** (6.5× / 7.2×)|16 threads|

Results. The 6-thread policy found on the 1D chains **does not transfer** to the real workload: the real work prefers 12 threads up to 4.19 million elements and 16 threads at 16.78 million, in both sessions. Hypothesis to isolate, not a measurement: the 2D stencil re-reads three contiguous rows and reuses the per-thread cache longer, while the 1D chain streams three vectors with no reuse and hits the bandwidth wall sooner. The real speedup against NumPy stays 4.5–8.5×.

Recorded measurement artifact: the NumPy baseline of the same process worsens in the 12- and 16-thread children (13.8 → 22.4 ms on 1024², in both sessions), consistent with the active wait of the OpenMP workers between trials; the JIT comparisons remain valid because they are intra-process. In the next measurements, separate the baseline into a process without OpenMP or set OMP_WAIT_POLICY=PASSIVE.

Operationally relevant incident: during the same day the polling of the LibreHardwareMonitor GUI locked the pointing interface (TrackPoint and touchpad dead with healthy PnP devices: the EC lock typical of ThinkPads); the GUI stays banned on this machine and the future thermal readings go only through the CPU-only helper. The recovery reboot is postponed by the operator.

Decision: no universal thread policy. For the real shape of the external application the candidates are 12 threads (up to 4.19M elements) and 16 (16.78M), to be confirmed on real DEMs and inside `analyze_river` before introducing the integration in a single caller with an explicit option and a disable switch, as per the work cycle. The 1D policy (6 threads at 8.39M) remains valid only for 1D chains without reuse.

Narrative session log (requests, decisions, successes, and failures) and SHA256 catalog of the data: [docs/sessioni/2026-12-27-seventh-increment.md](docs/sessioni/2026-12-27-seventh-increment.md) and [docs/indice.md](docs/indice.md).

## Eighth Increment — Confirmation on Real DEMs and OpenMP Protocol Sensitivity (December 27, 2026)

### Extracting the Real Windows

`benchmarks/extract_real_dem.py` calls the external application's production path `clip_dem_to_bounds` (commit b9f49a0, unchanged) for the 27 configured targets and adds the full projected grid: 11 clips intersect the coverage of `piemonte_dem_test.tif` (EPSG:4326, 1800×1800, 1″), extracted from the EPSG:32632 projected cache with a uniform 26.72 m cell into [analyze_river_real.npz](benchmarks/data/analyze_river_real.npz) (35.3 MB) with metadata and SHA256 in [analyze_river_real.json](benchmarks/data/analyze_river_real.json). The geospatial stack is the one of the global Python 3.12 (rasterio 1.4.4, the external application's pins); the measurement venv stays without geospatial dependencies and the extractor's imports are dynamic. First extraction discarded: with `use_cache=False` `_ensure_projected_dem` does not project and the "projected grid" was the source in degrees (0.000277° cell); the `cell_size` field of the metadata exposed the error. The external application stays unchanged.

### Sweep on Real Windows, Passive OpenMP Wait

`benchmarks/validate_analyze_river.py` measures the same fused chain as the seventh increment on the real windows, with the cell of each window, 15 reps, one process per thread count, ascending order in [A](benchmarks/threads-ar-p14s-a.json) and descending in [B](benchmarks/threads-ar-p14s-b.json). Protocol novelty: the children inherit `OMP_WAIT_POLICY=PASSIVE`, as requested by the seventh increment's log for the baseline. Sessions on AC power with active LHM sensors (elevated helper, UAC approved by the operator).

Medians in ms of the full JIT application call, session A (the medians of B are in the sample); speedup against the real NumPy in parentheses.

| Window (elements) | Serial | t6 | t8 | t12 | t16 | Best A/B |
|---|---|---|---|---|---|---|
|river_orco (1.28M)|16.4|3.8|3.8|3.3|**3.1** (5.3×)|16 / 16|
|river_po_torino (1.27M)|15.5|3.6|3.5|3.3|**2.8** (5.5×)|16 / 16|
|river_dora_baltea (1.02M)|12.9|3.2|3.0|2.8|**2.6** (5.0×)|16 / 16|
|river_stura_lanzo (0.92M)|12.1|3.3|2.8|3.0|**2.4** (5.0×)|16 / 16|
|river_dora_riparia (0.67M)|8.3|2.6|2.5|2.2|**1.8** (4.6×)|16 / 16|
|area_torino_dora (0.14M)|1.5|0.9|0.9|0.8|**0.7** (2.1×)|16 / 12|
|projected_full (3.16M)|38.4|7.2|7.8|6.9|**6.2** (6.2×)|16 / 16|

Below ~0.15M elements the choice matters little: the differences between 4 and 16 threads are ≤ 0.1 ms (sesia 0.01M: 4/6; sangone and traversella 0.05M: 4–8; elvo and cervo 0.12–0.15M: 16 in both). Maximum JIT absolute error 1.5e-05 degrees (FP32), NumPy zero. The per-child NumPy baseline stays 37.1–38.4 ms on `projected_full` (spread < 4%): the artifact of the seventh increment (13.8 → 22.4 ms in the many-thread children) is gone with the passive wait.

### Isolation: Protocol, Not Shape

The reversal versus the seventh increment (12 threads on the synthetic squares) could depend on the elongated real shapes or on the protocol. The isolation round on the same synthetic squares with `OMP_WAIT_POLICY=PASSIVE` ([threads-app-p14s-passive.json](benchmarks/threads-app-p14s-passive.json), without sensors: stale snapshot) shows that the cause is the protocol:

| Shape | t12 | t16 |
|---|---|---|
|1024² (1.05M)|3.02|**2.89**|
|2048² (4.19M)|9.21|**8.01**|

The "12 threads" of the seventh increment was therefore an artifact of the active wait of the OpenMP workers between trials, not a property of the workload. Mechanistic hypothesis to isolate further, not a measurement: with active wait the 16 SMT workers keep spinning between reps and contend for resources with the next trial; with passive wait they arrive fresh and the extra parallelism pays off.

### Confirmation with the Production Default

Production uses the libgomp default (spin-then-sleep), not either of the two extremes. Two sessions on the real windows without the variable set ([A](benchmarks/threads-ar-default-p14s-a.json) and [B](benchmarks/threads-ar-default-p14s-b.json), sensors not active): 16 threads remains the best in both for all the windows ≥ 0.6M elements.

| Window | t12 A / B | t16 A / B | Best A/B |
|---|---|---|---|
|river_po_torino|3.85 / 3.75|**2.91 / 3.09**|16 / 16|
|river_dora_baltea|3.22 / 3.33|**2.86 / 2.90**|16 / 16|
|river_orco|3.57 / 3.56|**3.13** / 3.75|16 / 12|
|projected_full|8.08 / 8.50|**7.04 / 7.57**|16 / 16|

### Declared Conditions

AC power connected throughout (`ac_line` true), battery 90% → 100% charging. Average Tctl 85.8 °C (max 91.1), average Package 12.9 W: hotter than the seventh increment because the battery pack charges during the measurements; stable levels between sessions, no sign of frequency reduction. `reader_errors` zero; average monitor CPU utilization 14% in the children (1 s sampling outside the timed path). Elevations with 0.0 minimums on the borders of the clips: resampling fill, irrelevant to the policy. End-to-end validation of the full pipeline skipped, declared: it requires the entire stack (geopandas, Streamlit, sklearn, osmnx, dask, LLM) outside the measurement venv; the external application contains no numba (verified), so the slope chain is the only part sensitive to the thread count.

### Decision

The integration candidate moves to **16 threads** for the slope chain inside `analyze_river` (windows ≥ ~0.6M elements; 12 threads stays within 5–10%, orco in session B within 5%). The "12 threads up to 4.19M" candidate of the seventh increment is superseded: a protocol artifact on square synthetic shapes. The 1D 6-thread policy is not covered by this evidence: if a definitive policy is needed there too, repeat the 1D sweep under passive wait and default. Next step: integration in a single caller with an explicit option and a disable switch, as per the work cycle.

Narrative session log (requests, decisions, successes, and failures) and SHA256 catalog of the data: [docs/sessioni/2026-12-27-eighth-increment.md](docs/sessioni/2026-12-27-eighth-increment.md) and [docs/indice.md](docs/indice.md).

## Ninth Increment — Integration into the External Application with Explicit Opt-In (December 27, 2026)

### Library Module

`vega_compute.slope` exposes the validated chain: verbatim fused kernel (`fastmath=False`, `cache=True`, `prange` over the rows), policy separate from the computation — `resolve_threads` returns `min(16, limit)` with strict validation (integer, 1..limit, bools rejected) and `fused_slope` allocates the output and restores the Numba mask in `finally`. Numba is imported only in the module's paths (the `jit` extra declares it). Six new tests out of 113 total: parity with the NumPy chain (error ≤ 2e-05 degrees), non-contiguous input, degenerate shapes rejected, thread policy, mask restoration, bitwise result independent of the thread count. Checks: 113 passed; Ruff, format, and Pyright clean.

### Integration in a Single Caller

The caller is `generate_probability_map` in the external application's analysis module: its two slope lines (the branch with an incomplete precomputed result and the normal branch) go through the new `_compute_slope` gate; the other five `calculate_slope` sites remain NumPy. The gate reads `config.fused_slope_enabled()` at runtime (an application-specific environment variable set to 1, following the `is_offline` pattern), so the child workers inherit the CLI choice; `analyze_river.py` adds `--fused-slope` with environment restoration in `main()` like the network settings. Without the library the gate warns and falls back to NumPy (the application's convention for optional accelerators). Three new tests in the application's analysis test suite: default bitwise equal to NumPy even with the library present, opt-in that uses the fused chain (fake module in `sys.modules`), noisy fallback without the dependency. External application test suite: 768 passed.

### End-to-End Verification on a Real Window

Reversible installation into the external application's runtime on Windows (`pip install --user -e "<repository>[jit]"`, numpy already satisfied). With the real river_orco window (1212×1060) inside `generate_probability_map` (use_cache=False to avoid reusing the precomputed features): the probability map changes by at most 1.6e-07 between the two paths, no fallback warning with the flag active. Measured one-off per-process cost: Numba import + layer startup ≈1.2 s at the first call; warm call 2.9 ms against ≈16 ms of the NumPy chain on the same window (in line with the medians of the eighth increment). The flag stays opt-in with the default off precisely for this reason: in a single CLI run the startup cost exceeds the saving on the (single) slope call; the gain materializes in processes that already pay for Numba or that invoke the slope multiple times. The external application's WSL venv is untouched: there the flag stays inert (NumPy fallback) until the library is installed there too.

### Declared Conditions

Ruff on the external application: two pre-existing errors in its analysis test file (F401 `pytest`, B905 `zip` without `strict`) already present at HEAD, left in place (the errors introduced by the new files were fixed). No commits in the two repositories, per the rule. The WSL environment described in the application's status notes was not verified with the flag: declared.

Narrative session log and SHA256 catalog updated: [docs/sessioni/2026-12-27-ninth-increment.md](docs/sessioni/2026-12-27-ninth-increment.md) and [docs/indice.md](docs/indice.md).

## Tenth Increment — 1D Sweep under Passive Wait and Default (December 27, 2026)

### Protocol

The 1D policy (6 threads at 8,388,608 elements, SAXPY chains without reuse) had been measured only with active OpenMP wait. Rerun of the rotation calibration (27 reps, sizes 1,048,576 and 8,388,608, steps 6 and 16, thread counts 1–16) with two protocols: passive sessions [A](benchmarks/threads-1d-passive-p14s-a.json)/[B](benchmarks/threads-1d-passive-p14s-b.json) and libgomp-default sessions [A](benchmarks/threads-1d-default-p14s-a.json)/[B](benchmarks/threads-1d-default-p14s-b.json), on AC power with LHM sensors (average Tctl 82 °C, package 13.6 W, battery at 100% charging), ascending/descending order between sessions.

### Result: the 1D Policy Holds with the Production Default

Medians in ms for 8,388,608 elements, session A (B in the sample); in bold the per-session best.

| Protocol | Steps | Serial | t4 | t6 | t8 | t12 | t16 | Best A/B |
|---|---|---|---|---|---|---|---|---|
|active (7th incr)|6|8.85|6.02|**5.80**|5.91|5.91|6.54|6 / 6|
|active (7th incr)|16|12.78|6.51|**6.04**|6.29|6.31|7.14|6 / 6|
|passive|6|9.25|**6.26**|6.33|6.27|6.89|6.96|4 / 16|
|passive|16|12.94|7.22|6.91|6.87|**6.78**|7.19|12 / 16|
|default|6|9.49|6.49|**6.21**|6.23|6.59|6.79|6 / 6|
|default|16|13.15|7.26|**6.14**|6.43|6.40|6.85|6 / 6|

With libgomp's default — the production protocol — **6 threads is the best in both sessions for both step counts**, as with active wait: the 1D policy of 6 threads for 8.39M elements is confirmed for production and the item is closed. Under strictly passive wait the 1D gradient becomes flat and noisy (at 6 steps the top three candidates t4/t6/t8 within 1%, the best changes between sessions; at 16 steps t12/t16 within 6%): there is no universal "passive" 1D policy, but none is needed — production uses the default. The level differences between the tables (passive slower than active, default in between) are between-sessions and must not be compared across protocols, per the discipline of the full-rotation medians.

On 1,048,576 elements the gradient is flat and the low zone is confirmed under all three protocols: the best sit at 1–4 threads at 6 steps (B down to t2) and at 16 steps between t4 and t6, with the exception of default A (t8 1.55 ms against t4/t6 1.56, ≤ 1%: noise). The compiled serial stays competitive (1.29–1.42 ms at 6 steps, 2.31–2.93 at 16).

### Decision

The 1D policy stands: **6 threads for 1D chains at ~8M elements, 1–4 below 1M, under the production default**; no change to integrate. The asymmetry between the workloads (2D slope: default→16; 1D SAXPY: default→6) is an open hypothesis — the 1D chain without reuse hits the bandwidth wall sooner and the extra workers do not change the picture, so the spin-then-sleep default behaves like active. To be isolated only if an explicit passive policy is needed.

Narrative session log and SHA256 catalog updated: [docs/sessioni/2026-12-27-tenth-increment.md](docs/sessioni/2026-12-27-tenth-increment.md) and [docs/indice.md](docs/indice.md).

## Eleventh Increment — Stage-by-Stage OCR Profiling on Real Pages (December 27, 2026)

### Protocol

The dominant OCR phase on real data was the open item left by the work plan. New stage-level tool in the external OCR application's repository (`tools/profile_stages.py`, generic: pages only from the command line): it wraps the three RapidOCR modules with timers leaving the `__call__` flow identical, measures decoding and the complete call, verifies the actual provider of the ONNX sessions before the measurements, and records only hashes and sizes of the documents. The direct call to the engine does not go through the pipeline cache: these are real inferences, not cache reads. Same environment, same model, the same five real scans of historical registers (2384×1686, 36–116 lines, identified by hash), 3 repetitions, median; device verified with the sessions (DirectML active with the native hswish rec model; CPU forced with `OCR_DEVICE=cpu`).

### Result: Recognition Is the Dominant Phase on Both Devices

Medians in seconds over the five pages, CPU and DirectML (same onnxruntime-directml library; speedup = CPU/DirectML).

| Phase | CPU (min–max) | DirectML (min–max) | Gain |
|---|---|---|---|
| decoding | 0.074–0.094 | 0.062–0.078 | ≈1.2× |
| detection (det) | 0.852–0.904 | 0.472–0.498 | 1.7–1.9× |
| orientation (cls) | 0.034–0.126 | 0.038–0.125 | ≈1× |
| recognition (rec) | 1.147–3.126 | 0.881–2.634 | 1.17–1.41× |
| total | 2.035–4.150 | 1.404–3.278 | 1.27–1.51× |

Shares of the total on CPU: rec 56–75%, det 25–42%, cls+decoding+other ≤ 5%. On DirectML the hierarchy does not change (rec 56–71%). The text is byte-identical between the two devices on all pages (SHA256 of the assembled text), same lines and median confidence. The DirectML gain concentrates in the detector (1.8×); recognition improves only by 1.2–1.4× — and remains the dominant phase. This confirms the directive already recorded: the next lever is recognition (batching and ONNX operators), not rendering nor preprocessing, which here are negligible (< 5% combined).

### Declared Conditions

One machine (P14s, integrated Vega), 3 repetitions per page, five pages of the same size: the rec/det ratio on very different pages may change. The rec model rewritten with native HardSwish was active on the DirectML path, as per the production configuration. The complete outputs live outside the repositories (the user benchmark folder): SHA256 `3717ea5dbf40e875f0a1d485cda7d7fd23135dcef305a680ce0ba0e16db200ec` (CPU) and `d995fe1d3e2cc5e9cb7dab6e7e6a3eafa807b2ba75b1e060bae1d27ca73d7de7` (DirectML). No page content in this repository. The host of the application's complete log is documented in its own repository.

Narrative session log and catalog updated: [docs/sessioni/2026-12-27-eleventh-increment.md](docs/sessioni/2026-12-27-eleventh-increment.md) and [docs/indice.md](docs/indice.md).

## Twelfth increment — machine policy, GPU crossover, CI (2026-12-28)

### A. Calibration and policy consumption

`vega_compute.calibrate` runs the two validated sweeps in rotation on the
current machine (1D chain at 8M elements, 2D slope stencil on a 1024×1024
grid), picks the best count of each and writes a policy file
(`vega_compute.policy`: `~/.vega_compute/policy.json`, `VEGA_COMPUTE_POLICY`
overrides). `slope.resolve_threads(None)` now reads the calibrated value
(clamped to the limit) instead of a hardcoded 16; explicit counts keep the
strict validation. Smoke run on the P14s: **chain_1d → 6, stencil_2d → 16 in
~12 s**, reproducing exactly the policies that took the seventh-to-tenth
increments to establish. Tests: 14 for policy + calibrate (defaults, file
merge, env override, malformed values, decision ties, CLI write, limit
filtering).

### B. GPU-resident crossover

`vega_compute.crossover` completes the GPU story with the honest CPU
reference: per (size, steps) cell it measures NumPy, the compiled parallel
chain at the calibrated 1D policy, and the two resident GPU paths (separate
and batched dispatches). First sweep on the Vega iGPU, 12 reps
([crossover-gpu-p14s.json](benchmarks/crossover-gpu-p14s.json)):

| Size | Steps | NumPy | CPU JIT (6t) | GPU batched | GPU separate |
|---|---|---|---|---|---|
| 8,388,608 | 1 | 11.0 | 5.6 | 31.3 | 48.0 |
| 8,388,608 | 8 | 60.4 | 5.5 | 51.2 | 70.5 |
| 8,388,608 | 16 | 117.1 | 5.8 | 73.8 | 96.0 |
| 4,194,304 | 16 | 60.3 | 3.5 | 43.1 | 80.7 |

Two findings. The fused CPU chain is **flat in steps** — one memory pass:
5.4–5.8 ms at 8M for 1 to 16 dependent updates. And the resident iGPU **never
catches the calibrated CPU chain in this range**: it starts ~3 ms above it at
every size (dispatch overhead) and only beats NumPy from 8–16 dependent steps
at ≥ 4M elements. The "when does the GPU help" question now has a measured
answer on this machine.

### C. Continuous integration

GitHub Actions: ubuntu + windows, Python 3.11/3.13, all extras installed so
pyright sees the complete import surface, GPU tests excluded by marker (no
Vulkan adapter on runners), ruff + pyright in the same workflow.

### External reviews

The diff was reviewed by two external CLI agents (Codex, agy) before commit.
Accepted and fixed: the crossover CPU runner resolved the policy file inside
the timed region and did not clamp the count to the local limit (policy file
from a larger machine would have crashed the sweep) — now resolved once,
clamped, and set through the same `before_each` rotation as the calibration
sweeps; the CI pyright step would have failed on unresolved optuna/wgpu
imports — all extras now installed; malformed policy JSON roots raised
`AttributeError` instead of `TypeError` — validated, with parametrized tests;
a smoke test for the 2D calibration sweep added.

### Verification

136 tests (23 new), ruff check + format clean on 52 files, pyright 0 errors.
The crossover JSON is cataloged in [docs/indice.md](docs/indice.md). Session
log: [docs/sessioni/2026-12-28-twelfth-increment.md](docs/sessioni/2026-12-28-twelfth-increment.md).

Registro narrativo e catalogo aggiornati in docs/indice.md.

## Thirteenth increment — public 1D chain API and PyPI metadata (2026-12-28)

### `vega_compute.fused_chain`

The library exposed the slope kernel only: the 1D chain — the flagship
finding — had no consumer API. `fused_chain(x, y, steps, *, threads=None)`
closes the gap with the same contract as `fused_slope`: automatic path reads
the calibrated `chain_1d` policy (clamped to the limit) and runs the compiled
parallel kernel; below `SERIAL_THRESHOLD` (1,048,576 elements, per the tenth
increment) the compiled serial kernel runs and the pool is left untouched; an
explicit count always selects the parallel kernel with strict validation; the
Numba pool is restored even on error. Eight tests: NumPy parity (bitwise),
explicit-versus-serial equality, pool untouched on the serial path, policy
resolution spy (set + restore), validation matrix.

### PyPI metadata

`pyproject.toml` now carries description, readme, keywords, classifiers and
project URLs; `pip wheel` builds `vega_compute-0.1.0-py3-none-any.whl` with
the complete METADATA (verified by inspecting the wheel). Publishing to PyPI
remains an owner decision (account, name, maintenance); once decided it is
`python -m twine upload dist/*` — nothing else is missing.

### Verification

136 + 8 tests green, ruff check + format clean, pyright 0 errors, wheel build
clean. External reviews (Codex, agy) on the diff before commit — results in
the session log. Session log:
[docs/sessioni/2026-12-28-thirteenth-increment.md](docs/sessioni/2026-12-28-thirteenth-increment.md).

## Fourteenth increment — weighted stencils and POSIX monitoring (2026-12-28)

The package exports `fused_chain`, `fused_slope` and `fused_stencil`. The
weighted stencil uses replicated edges; the nonlinear slope specialization
keeps its one-sided differences. Both share the same thread policy and mask
restoration. Linux monitoring uses sysfs and procfs; the optional `monitor`
extra provides psutil on other POSIX systems.

On the P14s, 12 rotated repetitions per cell compared the NumPy reference,
16-thread compiled CPU, resident Vulkan and per-pass roundtrips. The first
resident median below CPU was at 8 passes for 512², 4 for 1024² and 2048²,
and none through 8 for 256². The lead at 2048² and 4 passes was under 1%.
These are synchronized host measurements for one box filter, not GPU kernel
timestamps or an automatic dispatch policy. No temperature series was collected.

Hardware parity and restart tests passed on Vulkan. Ubuntu 24.04 under WSL
returned AC status, battery percentage and CPU load. The [session record](docs/sessioni/2026-12-28-fourteenth-increment.md)
includes the measurement boundaries and data.

## Fifteenth increment — filters, comparisons, report and doctor

- CPU multipass now uses one Numba mask scope and at most two outputs.
  The public `stencil` adds an explicit single-upload Vulkan path; `auto`
  stays CPU-only. No active profile changes.
- Matched FP32 controls include SciPy, OpenCV and NumPy gradient. Quick
  and full reports include synchronized samples, warmup, dispersion,
  temporary thread trials, transfer phases and hardware diagnostics.
- P14s validation on battery (91% to 89%, no temperature or package
  power readings): Vulkan beat the compiled CPU on the large eight-pass
  box, but OpenCV `filter2D` was faster than both in the library run.
  The two Vulkan protocols differed enough to rule out pooling them.
  Repeat on AC before recommending any crossover as a policy.
- 154 targeted tests passed locally, including hardware checks (none
  skipped); Ruff check and format, Pyright and `pip check` passed.
  Also exercised the NumPy-only install, both report modes, offline
  rendering, the legacy CLI and both diagnostics. See the [experiment
  record](docs/sessioni/2026-12-28-fifteenth-increment.md) for raw data,
  measurement boundaries, review findings and API references.
## OpenCL versus Vulkan — resident SAXPY with full readback (2026-12-28)

The contained OpenCL trial ran on the P14s (`gfx90c`, AMD-APP 2.0) against
the integrated Vulkan adapter. Both inputs were uploaded before timing; each
timed call dispatched one FP32 SAXPY and returned the complete result to an
owning NumPy array. OpenCL was tested with both blocking copy and an
`ALLOC_HOST_PTR` output mapped to host and copied; Vulkan used synchronized
full `read_buffer`. Two separate processes used 16 repetitions, with reversed
runner order in session B. AC was connected; no temperature or package-power
snapshot was active.

Median milliseconds A / B:

| Elements | NumPy | OpenCL copy | OpenCL mapped + host copy | Vulkan full readback |
|---:|---:|---:|---:|---:|
|1,048,576|2.921 / 2.252|3.476 / 3.234|3.101 / 2.734|5.603 / 4.684|
|4,194,304|11.781 / 8.013|10.886 / 9.113|8.486 / 6.558|15.852 / 11.467|
|8,388,608|16.106 / 15.849|15.148 / 16.040|11.147 / 11.213|20.814 / 19.640|

Mapped OpenCL was 41.6–46.5% faster than Vulkan in both sessions; maximum
absolute error was zero. NumPy was faster at 1M; mapped OpenCL was faster at
4M and 8M. This supports a further prototype only for the measured
resident-input SAXPY path. It does **not** establish a general backend policy
or physical zero-copy behavior. Keep PyOpenCL experiment-only. Include startup,
input movement, and a real application workload before any integration.
Raw sessions: [A](benchmarks/opencl-vulkan-p14s-2026-12-28-a.json) and
[B](benchmarks/opencl-vulkan-p14s-2026-12-28-b.json); harness:
[benchmarks/opencl_vulkan.py](benchmarks/opencl_vulkan.py); narrative and
measurement limits:
[docs/sessioni/2026-12-28-opencl-vulkan.md](docs/sessioni/2026-12-28-opencl-vulkan.md).
The OpenCL API follows [PyOpenCL's official runtime documentation](https://documen.tician.de/pyopencl/runtime_memory.html).

### OpenCL follow-up — upload and fresh-process paths

Extended the experiment with per-call uploads of both host inputs and full
output readback, plus a separate fresh-process path that includes Python
startup, backend setup/compilation, uploads, dispatch and full readback. Two
AC sessions used reversed order; all results matched NumPy exactly.

Median milliseconds A / B:

| Elements | NumPy full | OpenCL copy full | OpenCL mapped full | Vulkan full |
|---:|---:|---:|---:|---:|
|1,048,576|2.124 / 2.131|5.008 / 5.045|4.798 / 4.848|6.481 / 6.857|
|4,194,304|7.974 / 7.879|17.565 / 15.775|15.047 / 13.935|17.211 / 17.109|
|8,388,608|15.818 / 16.116|28.355 / 29.437|24.255 / 25.160|31.028 / 31.059|

Fresh-process medians, milliseconds A / B:

| Elements | NumPy | OpenCL | Vulkan |
|---:|---:|---:|---:|
|1,048,576|0.384 / 0.382|0.856 / 0.871|1.719 / 1.745|
|8,388,608|0.523 / 0.519|1.054 / 1.056|1.920 / 1.921|

This synthetic SAXPY provides no reason to integrate OpenCL or select it
automatically: NumPy is faster in the per-call full-transfer and fresh-process
comparisons. OpenCL does beat Vulkan here, but the result does not transfer to
a real workload without evidence. Keep the optional prototype and its
PyOpenCL dependency out of the public backend API. Details, commands and
limitations are in the [follow-up session record](docs/sessioni/2026-12-28-opencl-vulkan.md).
The hardware integration test is marked `gpu` and excluded from CI runners
without guaranteed adapters.
