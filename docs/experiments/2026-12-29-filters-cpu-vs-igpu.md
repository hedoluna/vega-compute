# Repeated filters on AC power — 2026-12-29

[Previous trials](2026-12-29-llm-igpu-driver-shader-trials.md) · [Plan](../history/plan-and-increment-history.md)

> These numbers describe the code up to 0.3.4. The GPU filter was then rewritten:
> see [shared-memory filters](2026-12-30-igpu-shared-memory-filters.md).

Question: where does the Radeon Vega iGPU beat the CPU on repeated 3×3 filters?
All runs on AC power, one machine (Ryzen 7 PRO 4750U).

**Answer: it beat the CPU kernel of that morning on large grids. That kernel was
slow. With the rewritten one the CPU was faster than the iGPU in every case of
the library comparison.** The first two tables below describe the old kernel; see
[the rewrite](#the-cpu-kernel-rewrite).

## Against our compiled CPU kernel

`python -m vega_compute.stencil_gpu --reps 15`, sides 256 to 4096, 1 to 16
passes, run four times alternating 8 and 16 CPU threads (`NUMBA_NUM_THREADS`).
Speed-up of the GPU, input in host memory and one final read
(`gpu_upload_once`), over the better of the two thread counts:

| Grid | 1 pass | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| 256² | 0.17 | 0.24 | 0.34 | 0.47 | 0.61 |
| 512² | 0.30 | 0.47 | 0.61 | 0.75 | 0.82 |
| 1024² | 0.40 | 0.70 | 0.81 | 0.83 | 1.05 |
| 2048² | 0.80 | 1.42 | 2.26 | 3.21 | 4.47 |
| 4096² | 0.97 | 1.72 | 2.70 | 3.87 | 4.86 |

Above 1 the GPU is faster. Raw samples:
[8 threads a](../../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-8a.json),
[16 threads a](../../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-16a.json),
[16 threads b](../../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-16b.json),
[8 threads b](../../benchmarks/results/filters/stencil-p14s-ac-2026-12-29-8b.json).

## Against OpenCV

`python -m vega_compute.compare --vulkan --reps 8`, 16 threads, one run per
case. 3×3 box filter, median milliseconds:

| Grid, passes | iGPU | Our CPU kernel | `cv2.filter2D` |
|---|---:|---:|---:|
| 1024², 1 | 7.6 | 3.8 | 0.9 |
| 1024², 4 | 7.6 | 11.4 | 3.1 |
| 1024², 16 | 13.3 | 40.6 | 9.1 |
| 2048², 1 | 12.4 | 11.1 | 3.5 |
| 2048², 4 | 18.9 | 41.7 | 13.3 |
| 2048², 16 | 39.3 | 160.5 | 42.0 |
| 4096², 1 | 43.0 | 61.3 | 12.8 |
| 4096², 4 | 66.7 | 162.1 | 45.5 |
| 4096², 16 | 141.8 | 643.0 | 148.9 |

With an asymmetric 3×3 filter at 4096² and 16 passes the GPU took 151.7 ms and
OpenCV 146.4. The few GPU wins are within a few percent and count as ties.

Raw samples are the `compare-*-p14s-ac-2026-12-29-steps*.json` files in
[benchmarks](../../benchmarks).

## What follows

- To filter today, use `cv2.filter2D`.
- Our CPU kernel is about 3 to 4 times slower than OpenCV here. That is the next
  thing to improve.
- `gpu_resident`, which excludes the upload, was sometimes slower than
  `gpu_upload_once` (2048², 4 passes: about 49 against 18 ms). The cause has not
  been investigated.

## The CPU kernel rewrite

The old kernel computed one output element at a time and clamped coordinates for
every tap, which kept the inner loop from being vectorized. The new one adds one
tap over a whole row at a time, with the two borders handled apart. The FP32
additions happen in the same order, and the results are bit-identical to NumPy in
the new edge-case tests.

Same comparison tool and settings, 3×3 box filter, median milliseconds:

| Grid, passes | Old kernel | New kernel | `cv2.filter2D` | iGPU |
|---|---:|---:|---:|---:|
| 1024², 1 | 3.8 | 1.1 | 0.9 | 6.8 |
| 1024², 4 | 11.4 | 2.6 | 3.2 | 7.3 |
| 1024², 16 | 40.6 | 5.1 | 8.6 | 14.5 |
| 2048², 1 | 11.1 | 2.9 | 3.6 | 13.1 |
| 2048², 4 | 41.7 | 9.7 | 13.3 | 20.3 |
| 2048², 16 | 160.5 | 31.8 | 41.5 | 40.6 |
| 4096², 1 | 61.3 | 8.2 | 12.7 | 40.2 |
| 4096², 4 | 162.1 | 36.2 | 45.2 | 61.4 |
| 4096², 16 | 643.0 | 122.9 | 146.2 | 138.7 |

The old-kernel column is from the earlier run. Each case is a single run, and the
margins over OpenCV are small enough to be re-checked before relying on them.
Raw samples are the `compare-*-kernel2-steps*.json` files in
[benchmarks](../../benchmarks).

The CPU/GPU crossover tables above and the earlier `stencil_gpu` results use the
old kernel as their CPU reference. Profiles confirmed with `tune-profile` before
this change should be searched again.
