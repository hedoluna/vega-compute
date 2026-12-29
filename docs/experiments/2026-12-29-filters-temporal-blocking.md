# Several filter passes per row band — 2026-12-29

[Repeated filters](2026-12-29-filters-cpu-vs-igpu.md) · [Next steps](../roadmap-next-steps-and-results.md)

Question: on large grids, does running several passes on a band of rows that
stays in cache beat rereading the whole grid at every pass?

**Answer: only in some cases with 16 passes. It was slower with 4 passes at
4096² and in every case at 8192². Not integrated in the package.**

## Method

[`benchmarks/filter_blocking.py`](../../benchmarks/filter_blocking.py): bands of
32 rows with a halo, 2 or 4 passes per band, 3×3 box filter, FP32. AC power,
Ryzen 7 PRO 4750U, "Balanced" power plan. Medians of 7 runs, cases alternated in
one process. Output was bit-identical to the package kernel, also for an
asymmetric filter and small shapes.

Milliseconds; the band column is the better of depth 2 and 4:

| Grid, passes | Threads | Current kernel | Bands | `cv2.filter2D` | iGPU |
|---|---:|---:|---:|---:|---:|
| 2048², 4 | 8 | 9.8 | 10.3 | 15.0 | 35.0 |
| 2048², 4 | 16 | 10.9 | 11.2 | 16.1 | 38.9 |
| 2048², 16 | 8 | 33.7 | 22.8 | 45.5 | 76.9 |
| 2048², 16 | 16 | 35.4 | 26.4 | 48.1 | 65.8 |
| 4096², 4 | 8 | 40.5 | 46.0 | 52.3 | 71.8 |
| 4096², 4 | 16 | 39.5 | 53.4 | 56.3 | 70.2 |
| 4096², 16 | 8 | 138.0 | 113.8 | 164.9 | 167.5 |
| 4096², 16 | 16 | 129.1 | 141.7 | 169.7 | 163.7 |
| 8192², 4 | 8 | 169.8 | 231.2 | 214.7 | 413.8 |
| 8192², 4 | 16 | 165.8 | 242.5 | 212.9 | 421.1 |
| 8192², 16 | 8 | 570.1 | 658.2 | 651.2 | 853.7 |
| 8192², 16 | 16 | 539.4 | 629.0 | 650.7 | 858.5 |

Raw samples: [8 threads](../../benchmarks/results/filters/blocking-p14s-ac-2026-12-29-8t.json),
[16 threads](../../benchmarks/results/filters/blocking-p14s-ac-2026-12-29-16t.json).

## Limits

- One session; differences near 10% are within the noise seen between runs.
- At 8192² a band may no longer fit the L2 cache. This was not verified; smaller
  bands and tiling by columns were not tried at that size.
