# Status of ideas: next, open, worked, did not work

Authoritative for what to try next and what has already been tried. Numbers live
in the linked records; do not copy them elsewhere. State as of 2026-12-30.

[Index](index-and-checksums.md) · [Plan and history](history/plan-and-increment-history.md)

## Next

Measure on Linux with Mesa RADV, once the owner has a USB drive (expected in the
following days): [kit and steps](linux-measurement-kit.md). Prepared, not run.

## Open, not investigated or not done

| Item | Where it comes from |
|---|---|
| `gpu_resident`, without upload, was sometimes slower than `gpu_upload_once` | [filters](experiments/2026-12-29-filters-cpu-vs-igpu.md) |
| Some CPU LLM runs in the first AC round were far slower; cause unknown | [why](why-this-project-exists.md) |
| `llama-bench` and `llama-server` disagreed on battery; not explained | session of 2026-12-29 |
| Slope reaches 1.2-1.5x, a reciprocal prototype 1.8-1.9x; cause not verified | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Larger models, other quantizations, CPU/GPU layer split | [why](why-this-project-exists.md) |
| A shared-memory kernel for prompt reading | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| Linux drivers, RADV on Windows | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| AMD release notes could not be loaded, so the driver branch rests on a third-party listing | [why](why-this-project-exists.md) |
| Slope and stencil profiles confirmed before the new kernels need a new search | [0.3.3](releases/2026-12-29-release-0.3.3.md) |
| Band filtering with smaller bands or column tiles at 8192² | [band trial](experiments/2026-12-29-filters-temporal-blocking.md) |
| Mapped staging buffers in the package GPU paths: gain on large filter grids, SAXPY and matmul not measured, not integrated | [mapped copies](experiments/2026-12-29-filters-mapped-copies.md) |
| AMD Vega ISA and Zen 2 optimization guide not read; Radeon GPU Analyzer not tried, `gfx90c` support unchecked | session of 2026-12-30 |
| Results from other machines: form published, none received; no script to validate submissions | [form](../.github/ISSUE_TEMPLATE/measurements.yml) |
| New release so that PyPI shows the current README; announcing the project; a CHANGELOG | session of 2026-12-30 |

## Worked

| What | Record |
|---|---|
| Vectorizing the CPU stencil: taps over whole rows, borders apart, bit-identical | [filters](experiments/2026-12-29-filters-cpu-vs-igpu.md) |
| Same idea for slope, keeping FP32 | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Alternating old and new kernel in one process (`benchmarks/slope_ab.py`) to get a stable ratio | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Running GPU tests in CI on lavapipe; running kernels' `py_func` for coverage | [coverage](experiments/2026-12-29-test-coverage-ci-gpu.md) |
| Splitting each row among threads in the matrix-vector shader | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |

## Did not work, or decided against

| What | Outcome | Record |
|---|---|---|
| Custom driver or shader for LLMs | No route to the 20% bar set beforehand | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| iGPU for LLM generation | CPU faster on AC | [why](why-this-project-exists.md) |
| Chunked, vectorizable SAXPY chain (prototype, not kept) | 0.9-1.1x against the current kernel at 2^20 and 2^23 elements, 1, 6 and 16 steps | this table only |
| `vega_compute.compare` before and after, to size the slope gain | Ratios from 1.02 to 2.13; discarded | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Several filter passes per row band, as a general speed-up | Faster only in some 16-pass cases; slower at 8192² | [band trial](experiments/2026-12-29-filters-temporal-blocking.md) |
| Radix-4 FFT shader on the iGPU | Single transforms far slower than the CPU; batches at best on par | [FFT trial](experiments/2026-12-29-fft-igpu-vs-cpu.md) |
| Shared-memory FFT with mapped copies | Beats radix-4; at best ties SciPy | [FFT trial](experiments/2026-12-29-fft-igpu-vs-cpu.md) |
| Integrating OpenCL | Not justified | [OpenCL](experiments/2026-12-28-opencl-vs-vulkan.md) |
| Concluding from a battery run that the GPU beat the CPU on an LLM | Wrong, corrected | [why](why-this-project-exists.md) |

## Traps that cost time

- Battery runs on this laptop vary widely. Measure on AC, or do not measure.
- A peak benchmark with equal values in every vector lane lets the compiler
  compute one lane and report an impossible figure.
- The system Python lacks the extras; use `.venv`.
- PyPI pages link to files on `main` and cannot be edited: before moving a file,
  check the published links and leave a
  [pointer](index-and-checksums.md#pointers-at-old-paths).
- Tests start Python from other directories: a relative `PYTHONPATH` breaks.
- A terminal that sets `NoDefaultCurrentDirectoryInExePath` hides
  current-directory executable flaws.
- The Windows console defaults to cp1252: set `PYTHONIOENCODING=utf-8` before
  printing non-ASCII text from scripts.
