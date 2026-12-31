# Status of ideas: next, open, worked, did not work

Authoritative for what to try next and what has already been tried. Numbers live
in the linked records; do not copy them elsewhere. State as of 2026-12-31.

[Index](index-and-checksums.md) · [Plan and history](history/plan-and-increment-history.md)

## Next

Measure on Linux with Mesa RADV, once the owner has a USB drive (expected in the
following days): [kit and steps](linux-measurement-kit.md). Prepared, not run.

## Open, not investigated or not done

| Item | Where it comes from |
|---|---|
| In one session, 25 taps and slope on 256x256 grids took milliseconds (8 and 16 threads); cause not looked for | [thread counts](experiments/2026-12-30-cpu-thread-counts.md) |
| `gpu_resident`, without upload, was sometimes slower than `gpu_upload_once` | [filters](experiments/2026-12-29-filters-cpu-vs-igpu.md) |
| Some CPU LLM runs in the first AC round were far slower; cause unknown | [why](why-this-project-exists.md) |
| `llama-bench` and `llama-server` disagreed on battery; not explained | session of 2026-12-29 |
| An early slope prototype with reciprocals measured 1.8-1.9x; reciprocals alone later gave at most 1.07x, so that figure stays unexplained | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Tiled iGPU filter at 2048², 16 passes: two sessions differ by up to 2x; GPU clocks not recorded | [shared memory](experiments/2026-12-30-igpu-shared-memory-filters.md) |
| Whether waiting CPU threads affect the choices of `tune-profile` | [waiting threads](experiments/2026-12-31-waiting-cpu-threads-slow-the-igpu.md) |
| Tiled iGPU filter with radius above 2, and timings with other filters | [shared memory](experiments/2026-12-30-igpu-shared-memory-filters.md) |
| Larger models, other quantizations, CPU/GPU layer split | [why](why-this-project-exists.md) |
| The llama.cpp patches on other GPUs and drivers; the outcome of [#36461](https://github.com/ggml-org/llama.cpp/pull/36461), then the larger tile | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| Linux drivers, RADV on Windows | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| AMD release notes could not be loaded, so the driver branch rests on a third-party listing | [why](why-this-project-exists.md) |
| Mapped staging buffers in the other GPU paths (SAXPY, matmul): not measured; filters use them | [mapped copies](experiments/2026-12-29-filters-mapped-copies.md) |
| AMD Vega ISA read only in part (Zen 2 guide: microarchitecture chapter read); Radeon GPU Analyzer not tried, `gfx90c` support unchecked | session of 2026-12-30 |
| Tile size and direct-write limit on Linux and other processors | [tiles](experiments/2026-12-31-cpu-tiles-and-direct-writes.md) |
| Results from other machines: form published, none received; no script to validate submissions | [form](../.github/ISSUE_TEMPLATE/measurements.yml) |
| Announcing the project (a draft exists, not posted); a CHANGELOG | session of 2026-12-30 |

## Worked

| What | Record |
|---|---|
| Reusing the memory of freed results, found by comparing Windows with Linux in WSL2; released in 0.3.7 | [recycled memory](experiments/2026-12-31-recycled-output-memory.md) |
| Repeated CPU filters in cache-sized tiles, direct writes for large outputs, cheaper small calls; released in 0.3.6 | [tiles](experiments/2026-12-31-cpu-tiles-and-direct-writes.md) |
| Compiled block bootstrap with the caller's NumPy generator; released in 0.3.6 | [together](experiments/2026-12-31-cpu-and-igpu-together.md) |
| Different jobs at the same time: Vulkan filters and a single-thread CPU job | [together](experiments/2026-12-31-cpu-and-igpu-together.md) |
| Vectorizing the CPU stencil: taps over whole rows, borders apart, bit-identical | [filters](experiments/2026-12-29-filters-cpu-vs-igpu.md) |
| `out=` on slope and filters, to reuse the output grid; released in 0.3.5 | [arctangent and output grid](experiments/2026-12-30-slope-vectorized-arctangent.md) |
| Four filter steps per dispatch in iGPU shared memory, with mapped copies; released in 0.3.5 | [shared memory](experiments/2026-12-30-igpu-shared-memory-filters.md) |
| Vectorized arctangent in slope, up to 2 ULP; released in 0.3.5 | [arctangent](experiments/2026-12-30-slope-vectorized-arctangent.md) |
| Slope: borders apart, rows as slices, FP32 divisor | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Alternating old and new kernel in one process (`benchmarks/slope_ab.py`) to get a stable ratio | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Running GPU tests in CI on lavapipe; running kernels' `py_func` for coverage | [coverage](experiments/2026-12-29-test-coverage-ci-gpu.md) |
| Whole partial sums in llama.cpp's matrix shader: prompt reading 1.27x (`Q4_0`) and 1.37x (`Q4_K_M`); 1.71x for both with a larger tile; patches, not in the package | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| `fma` in FP16 shaders: 4-bit matrix product from 781 to 1,034 GFLOPS; a trial shader, not in the package | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| Splitting each row among threads in the matrix-vector shader | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |

## Did not work, or decided against

| What | Outcome | Record |
|---|---|---|
| Custom driver for LLMs | No route found to the 20% bar set beforehand | [LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md) |
| iGPU for LLM generation | CPU faster on AC | [why](why-this-project-exists.md) |
| Chunked, vectorizable SAXPY chain (prototype, not kept) | 0.9-1.1x against the current kernel at 2^20 and 2^23 elements, 1, 6 and 16 steps | this table only |
| `vega_compute.compare` before and after, to size the slope gain | Ratios from 1.02 to 2.13; discarded | [slope](experiments/2026-12-29-slope-kernel-speedup.md) |
| Several filter passes per row band, as a general speed-up | Faster only in some 16-pass cases; slower at 8192². Cache-sized tiles later worked: [tiles](experiments/2026-12-31-cpu-tiles-and-direct-writes.md) | [band trial](experiments/2026-12-29-filters-temporal-blocking.md) |
| Radix-4 FFT shader on the iGPU | Single transforms far slower than the CPU; batches at best on par | [FFT trial](experiments/2026-12-29-fft-igpu-vs-cpu.md) |
| Shared-memory FFT with mapped copies | Beats radix-4; at best ties SciPy | [FFT trial](experiments/2026-12-29-fft-igpu-vs-cpu.md) |
| Several stencil taps per pass on the CPU | At most 1.14x with 16 threads; up to 1.44x only with 25 taps, large grids and 1 thread | [taps trial](experiments/2026-12-30-stencil-taps-per-pass.md) |
| A different default than 16 CPU threads for stencil and slope | No count 20% faster across the board; 8 threads slower for slope at sides 4096 and 8192 | [thread counts](experiments/2026-12-30-cpu-thread-counts.md) |
| Splitting one filter between CPU and iGPU | Upper limit 1.06x, often slower | [together](experiments/2026-12-31-cpu-and-igpu-together.md) |
| Integrating OpenCL | Not justified | [OpenCL](experiments/2026-12-28-opencl-vs-vulkan.md) |
| Concluding from a battery run that the GPU beat the CPU on an LLM | Wrong: on AC power the CPU was faster | [why](why-this-project-exists.md) |

## Traps that cost time

- A synthetic peak measures the generated code, not the hardware. The iGPU peak was
  reported at half its value until the machine code was read, and work stopped on it
  ([LLM trials](experiments/2026-12-29-llm-igpu-driver-shader-trials.md)).
- Alternating CPU and Vulkan in one process can slow Vulkan: idle OpenMP threads
  keep running after each CPU call
  ([waiting threads](experiments/2026-12-31-waiting-cpu-threads-slow-the-igpu.md)).
- Time the public call, not only the kernel: a slope kernel 1.5-3.7x faster was
  1.16-1.45x faster as a complete call.
- A numerical limit that barely holds on Windows can fail on Linux: slope against
  NumPy stayed within 4 ULP on one and reached 5 on the other, most likely
  because of NumPy's own FP32 arctangent.
- In a shader, equal weights written as constants, or several taps reading the
  same cell, changed the last digits. Read weights from a buffer.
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
