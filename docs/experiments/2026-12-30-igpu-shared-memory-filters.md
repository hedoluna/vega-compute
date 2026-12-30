# Several filter steps in iGPU shared memory — 2026-12-30

[Earlier filter trials](2026-12-29-filters-cpu-vs-igpu.md) · [Roadmap](../roadmap-next-steps-and-results.md)

**Result: with many passes on large grids the iGPU beats the CPU, with
bit-identical results. Now in the package, not released yet: see the last section.**

## Idea

The shader of 0.3.4 reads and writes the whole grid in main memory at every pass.
Here each workgroup loads a 64×64 tile into its shared memory, advances it four
steps there and writes the 56×56 cells that are still valid.
[Script](../../benchmarks/stencil_shared.py).

## Complete calls, host grid in and out

P14s on AC power, 3×3 box filter, medians in ms: CPU kernel / `cv2.filter2D` /
package shader / prototype with mapped copies. The last column is CPU time over
prototype time in sessions a and b; above 1 the iGPU is faster.

| Grid, passes | Session a | Session b (reverse order) | CPU / prototype |
|---|---:|---:|---:|
| 512², 4 | 1.5 / 1.4 / 4.9 / 3.3 | 1.6 / 1.7 / 5.2 / 3.4 | 0.44, 0.47 |
| 512², 16 | 2.6 / 4.4 / 12.8 / 6.5 | 3.1 / 5.4 / 13.7 / 7.4 | 0.40, 0.41 |
| 1024², 4 | 3.7 / 4.5 / 18.8 / 7.9 | 3.9 / 4.3 / 15.7 / 9.0 | 0.47, 0.44 |
| 1024², 16 | 6.0 / 11.1 / 45.2 / 11.3 | 6.8 / 14.2 / 48.7 / 19.3 | 0.53, 0.35 |
| 2048², 4 | 11.1 / 16.3 / 55.2 / 12.0 | 12.0 / 17.0 / 59.5 / 19.9 | 0.93, 0.60 |
| 2048², 16 | 34.2 / 48.6 / 109.6 / 17.2 | 37.3 / 48.4 / 110.2 / 20.4 | 1.99, 1.83 |
| 4096², 4 | 47.4 / 63.3 / 104.4 / 40.4 | 40.1 / 58.8 / 96.8 / 38.2 | 1.17, 1.05 |
| 4096², 16 | 146.2 / 172.0 / 230.5 / 63.8 | 138.9 / 176.2 / 195.7 / 64.6 | 2.29, 2.15 |
| 8192², 4 | 182.5 / 265.7 / 404.5 / 180.1 | 169.8 / 251.6 / 437.6 / 182.5 | 1.01, 0.93 |
| 8192², 16 | 563.3 / 654.8 / 771.9 / 254.0 | 515.0 / 715.7 / 766.2 / 238.1 | 2.22, 2.16 |

Raw samples: [a](../../benchmarks/results/filters/stencil-shared-p14s-ac-2026-12-30-a.json),
[b](../../benchmarks/results/filters/stencil-shared-p14s-ac-2026-12-30-b.json). Session a
ran an earlier version of the script with more variants (two and eight steps per
dispatch) and 8 passes too.

## Limits of the prototype sessions

- The package shader was much slower than on the day before (2048², 16 passes:
  about 110 against 41 ms). GPU clocks were not recorded, so the reason is not
  known. Compare columns within a session only.
- Two sessions, one filter shape for the timings, one machine.
- No gain on grids up to 1024², nor clearly with 4 passes.
- Other tiles (80×80) were close to 64×64, sometimes faster.

## Rounding

240 cases match the CPU kernel bit by bit: four filters, radius 1 and 2, six
shapes including 1×1. A first version with the weights written as constants
differed by up to 1.8e-7 with equal weights, and matched with distinct or
power-of-two ones. Reading the weights from the uniform buffer fixed it, which
fits the driver factoring out equal constants; its output was not inspected.

## In the package

`backend="vulkan"` now advances four steps per dispatch for filters of radius up
to 2, one step per dispatch for the remaining steps and for wider filters. Copies
use mapped buffers, and `out=` is filled directly. This doubles the device memory
kept after a call: four grids instead of two. `auto` is unchanged: it uses Vulkan
only for a workload confirmed with `tune-profile`.

Public calls, 3×3 box, medians in ms: CPU / CPU with `out=` / Vulkan before
(`b09a5f1`) / Vulkan now / Vulkan now with `out=`. The ratios list sessions a
and b; above 1 is better for the new Vulkan code.
[Script](../../benchmarks/stencil_gpu_ab.py).

| Grid, passes | Session a | Session b (reverse order) | CPU / Vulkan, both `out=` | Before / now |
|---|---:|---:|---:|---:|
| 512², 1 | 0.9 / 0.3 / 3.1 / 3.2 / 2.9 | 1.1 / 0.6 / 3.3 / 3.5 / 3.3 | 0.12, 0.18 | 1.0, 0.9 |
| 512², 4 | 1.5 / 1.1 / 5.3 / 3.6 / 3.3 | 1.7 / 1.3 / 5.4 / 3.9 / 3.6 | 0.34, 0.37 | 1.5, 1.4 |
| 512², 8 | 1.6 / 1.2 / 7.6 / 4.6 / 4.3 | 2.1 / 1.5 / 8.1 / 5.1 / 5.5 | 0.28, 0.28 | 1.7, 1.6 |
| 512², 16 | 2.1 / 1.7 / 13.0 / 6.8 / 6.5 | 2.6 / 2.0 / 13.9 / 7.7 / 7.4 | 0.27, 0.27 | 1.9, 1.8 |
| 1024², 1 | 1.6 / 0.8 / 7.5 / 7.6 / 6.9 | 1.8 / 0.9 / 8.0 / 8.2 / 7.5 | 0.11, 0.12 | 1.0, 1.0 |
| 1024², 4 | 2.9 / 2.4 / 15.3 / 8.6 / 7.8 | 3.3 / 2.7 / 16.1 / 9.1 / 8.4 | 0.31, 0.31 | 1.8, 1.8 |
| 1024², 8 | 3.6 / 3.0 / 25.6 / 12.1 / 11.3 | 4.5 / 3.7 / 27.1 / 13.0 / 12.1 | 0.27, 0.30 | 2.1, 2.1 |
| 1024², 16 | 5.6 / 4.1 / 46.5 / 20.2 / 19.0 | 6.5 / 6.0 / 51.1 / 21.1 / 20.4 | 0.22, 0.30 | 2.3, 2.4 |
| 2048², 1 | 3.8 / 2.4 / 24.9 / 25.2 / 22.1 | 4.2 / 2.7 / 25.2 / 25.1 / 23.8 | 0.11, 0.11 | 1.0, 1.0 |
| 2048², 4 | 11.2 / 10.0 / 56.3 / 27.9 / 24.2 | 11.9 / 10.6 / 61.5 / 27.6 / 25.6 | 0.41, 0.42 | 2.0, 2.2 |
| 2048², 8 | 19.6 / 18.6 / 98.4 / 34.7 / 27.9 | 20.7 / 18.7 / 103.5 / 40.2 / 38.8 | 0.66, 0.48 | 2.8, 2.6 |
| 2048², 16 | 33.1 / 32.0 / 124.4 / 18.2 / 14.8 | 37.1 / 35.1 / 138.8 / 35.4 / 23.7 | 2.16, 1.48 | 6.8, 3.9 |
| 4096², 1 | 12.6 / 7.6 / 93.2 / 48.5 / 33.6 | 13.6 / 9.1 / 97.7 / 86.4 / 63.5 | 0.23, 0.14 | 1.9, 1.1 |
| 4096², 4 | 42.0 / 37.8 / 139.1 / 44.7 / 30.5 | 40.9 / 35.7 / 142.2 / 39.4 / 31.3 | 1.24, 1.14 | 3.1, 3.6 |
| 4096², 8 | 68.1 / 64.8 / 166.2 / 53.1 / 38.7 | 76.4 / 72.7 / 191.0 / 59.6 / 47.5 | 1.68, 1.53 | 3.1, 3.2 |
| 4096², 16 | 125.8 / 125.8 / 222.0 / 60.4 / 52.0 | 130.6 / 127.9 / 255.2 / 64.3 / 54.4 | 2.42, 2.35 | 3.7, 4.0 |
| 8192², 1 | 47.2 / 29.9 / 314.0 / 150.0 / 120.2 | 49.3 / 32.5 / 291.3 / 161.7 / 135.4 | 0.25, 0.24 | 2.1, 1.8 |
| 8192², 4 | 152.8 / 148.8 / 404.2 / 161.5 / 123.8 | 164.9 / 154.1 / 422.8 / 152.9 / 122.8 | 1.20, 1.26 | 2.5, 2.8 |
| 8192², 8 | 297.4 / 278.3 / 722.2 / 216.3 / 153.4 | 294.6 / 285.6 / 588.1 / 293.2 / 160.2 | 1.81, 1.78 | 3.3, 2.0 |
| 8192², 16 | 521.7 / 513.6 / 817.7 / 253.6 / 221.2 | 536.7 / 540.4 / 821.9 / 296.8 / 251.0 | 2.32, 2.15 | 3.2, 2.8 |

Raw samples: [a](../../benchmarks/results/filters/stencil-gpu-ab-p14s-ac-2026-12-30-a.json),
[b](../../benchmarks/results/filters/stencil-gpu-ab-p14s-ac-2026-12-30-b.json). They were taken before
the rounding fix below, which does not change the shader for these grids.

- At 2048² with 16 passes the two sessions disagree by about two times on the
  Vulkan side; GPU clocks were not recorded.
- 168 cases match the CPU kernel bit by bit. The check first failed on a one-row
  grid, where clipping turned several taps into the same one; small offsets are no
  longer clipped. A filter that lists the same tap twice can still differ in the
  last digits (1.8e-7 in one case).
- Timings cover one filter shape on one machine.
