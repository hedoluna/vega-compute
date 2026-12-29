# Fifteenth increment — application filters and machine reports (2026-12-28)

The maintainer selected CPU buffer reuse, public multipass filters, established library comparisons, machine reports and diagnostics, in that order. The checkout uses version 0.3.0; this is not a PyPI publication. Automatic GPU selection based on filter profiles was not requested. `auto` selects a CPU implementation, not a GPU threshold inferred from these numbers.

## What changed

- `fused_stencil` sets the Numba mask once for the whole chain, restores it in `finally` and uses at most two output grids. The source is not an output. A one-step call allocates only one result.
- `from vega_compute import stencil` is now the callable entry point. The Vulkan path uploads a host grid once, alternates two buffers across dispatches, then returns a full grid. The last workspace is cached under a lock. A separate immutable seed is needed only for the resident diagnostic. The five-runner diagnostic requires a multiple of five repetitions; historical four-runner data did not include `gpu_upload_once`.
- `python -m vega_compute.compare` includes specialized box filters and asymmetric correlation. OpenCV's thread setting is restored even on a failed check. The slope control is a separate single operation, not a linear filter.
- `python -m vega_compute report` runs temporary thread trials, checks numerical results, and saves raw JSON, Markdown and offline HTML. `doctor` checks available libraries, hardware, driver limits, power, optional readings and profile validity. Neither command activates a profile. Reports do not include the local hostname from the matmul identity.

## Two separate runs, both on battery

ThinkPad P14s, Ryzen 7 PRO 4750U, Radeon PRO Graphics, Windows 11, driver 26.12.1. Python 3.13.17, NumPy 2.5.5, Numba 0.68.1, wgpu 0.33.0, SciPy 1.18.1, OpenCV 5.1.0. No thermal readings. The starting and ending battery readings below are observations, not energy measurements. No concurrent benchmarks.

### Full report, 91% to 90%

`python -m vega_compute report --full` produced [raw measurements](../../benchmarks/results/machine-report/report-full-p14s-battery-2026-12-28.json): 1,355 warm samples in 122 rows plus 145 thread-trial samples. The archived JSON omits presentation fields, recommendations and local profile diagnostics. The fastest parallel candidates in this run were **4 threads for the 1D trial and 12 for slope**. The box filter used 12, not an independently tuned count. The shorter quick check picked 4 and 4 on smaller workloads. Neither supersedes the earlier AC measurements.

3×3 normalized box, replicated edges, FP32, 2048×2048, eight passes, 10 timed rotations after warmup:

| Path | Median ms | Input and output |
|---|---:|---|
| NumPy | 595.624 | Host to host |
| Compiled CPU | 200.992 | Host to host, two outputs reused |
| Vulkan resident | 93.814 | Preloaded input, final read |
| Vulkan upload once | 96.301 | One grid upload, one final read |
| Vulkan roundtrip | 185.095 | Upload, submission and read on each pass |

These are synchronized host timings with the diagnostic workspace prepared before the loop. The largest observed absolute error in the 2D box sweep was zero on this device. The host-input recommendation requires >10% lower median and wins in at least 75% of paired samples. It excludes the resident and per-pass diagnostics. It does **not** mean Vulkan is the fastest library available. No before/after speedup can be attributed to buffer reuse alone by comparing this battery run with the older AC session.

### Library controls, 90% to 89%

`python -m vega_compute.compare --side 2048 --steps 8 --reps 5 --threads 12 --vulkan --output profiles/compare.json` produced [86 warm samples](../../benchmarks/results/filters/compare-2048-p14s-battery-2026-12-28.json). This separately timed experiment uses the public host-input API and a different set and order of candidates. OpenCV and Numba were set to 12 threads; that setting does not imply each routine actually uses all workers. The box used seven repetitions, weighted five, slope six, to complete every rotation.

| Library / operation | Box ms | Asymmetric weights ms |
|---|---:|---:|
| NumPy | 582.212 | 581.409 |
| Vega CPU | 213.633 | 204.593 |
| Vega Vulkan | 41.300 | 38.700 |
| SciPy correlate | 309.803 | 309.877 |
| SciPy uniform_filter | 833.987 | — |
| OpenCV filter2D | 28.337 | 26.611 |
| OpenCV blur | 60.304 | — |

**OpenCV filter2D was fastest for both filters in this comparison.** The largest absolute filter error was below 2.39e-7. For slope, NumPy gradient took 80.065 ms vs 14.624 ms for Vega CPU, maximum absolute difference 7.63e-6. Numerical checks use the entire grid outside the timer.

The two Vulkan box medians (96.301 and 41.300 ms) differ substantially. Neither timing is a bare shader timestamp. The cause was not isolated. Do not mix samples across the two runs, extrapolate a dispatch threshold or infer that the public API is faster than a prepared workspace. Repeat under stable AC conditions before making a policy decision.

## Verification and review

- 154 targeted tests passed locally, including Vulkan, with no skips. Tested odd and even depths, materialized outputs across later calls, changed grids and weights, non-contiguous inputs, invalid steps, device tap limits, mask restoration and full-grid parity. The five-runner diagnostic also ran on 19² and 64² at depths 1, 2 and 3.
- In a separate NumPy-only environment, `doctor --json`, `stencil` auto and `report --quick` worked without importing accelerators for the filter. With extras, both reports, both doctor formats, the comparison and the original matrix CLI were exercised. `pip check`, Ruff lint and format, and Pyright passed.
- Codex CLI highlighted the different timing boundaries and a missing direct constructor limit test. The report keeps resident samples out of host-input recommendations, and the extra tap-limit case was added. agy raised optional-import concerns: the NumPy-only test confirmed that the compiled kernels import Numba lazily. The original matrix calibration still requires Vulkan, unlike `doctor` and `report`.

References: [SciPy uniform filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.uniform_filter.html), [SciPy correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.correlate.html), [OpenCV image filtering](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html), [NumPy gradient](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html).
