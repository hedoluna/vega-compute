# Several filter steps in iGPU shared memory — 2026-12-30

[Earlier filter trials](2026-12-29-filters-cpu-vs-igpu.md) · [Roadmap](../roadmap-next-steps-and-results.md)

**Result: with many passes on large grids the iGPU beats the CPU, with
bit-identical results. Prototype only; the package is unchanged.**

## Idea

The package shader reads and writes the whole grid in main memory at every pass.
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

## Limits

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
